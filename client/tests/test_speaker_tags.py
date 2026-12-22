"""Speaker tags: the runs, the helper process and the HTTP routes, against a real child process that speaks the helper's
protocol without its models (``fake_speaker_helper.py``)."""

import base64
import http.client
import json
import os
import signal
import struct
import sys
import threading
import time
from pathlib import Path

import pytest

import voice_api
from speaker_tags import MAX_RUNS, SpeakerError, SpeakerTags

HELPER = [sys.executable, str(Path(__file__).with_name("fake_speaker_helper.py"))]


@pytest.fixture
def speakers():
    tags = SpeakerTags(HELPER, start_timeout_s=10, finish_timeout_s=10)
    yield tags
    tags.shutdown()


def audio(at: int, values: list[int], lines: list[tuple[int, int, int]] = ()) -> dict:
    return {"at": at, "pcm": base64.b64encode(struct.pack(f"<{len(values)}h", *values)).decode(),
            "lines": [{"id": i, "start": s, "end": e} for i, s, e in lines]}


def tags_of(speakers: SpeakerTags, run: str, at: int, count: int) -> list[dict]:
    """Push nothing until ``count`` tags came back (a push without audio gets the last tags again)."""
    got: dict[int, dict] = {}
    deadline = time.monotonic() + 5
    while len(got) < count and time.monotonic() < deadline:
        got |= {tag["id"]: tag for tag in speakers.push(run, audio(at, []))}
        time.sleep(0.01)
    return list(got.values())


def refused(status: int, call, *args) -> str:
    with pytest.raises(SpeakerError) as caught:
        call(*args)
    assert caught.value.status == status
    return str(caught.value)


def test_a_line_gets_the_speaker_of_its_own_span_and_each_tag_comes_once(speakers):
    run = speakers.open()
    speakers.push(run, audio(0, [7, 7, 8, 8], [(1, 0, 2), (2, 2, 4)]))
    assert tags_of(speakers, run, 4, 2) == [{"id": 1, "speaker": 7}, {"id": 2, "speaker": 8}]
    speakers.push(run, audio(4, [9]))
    assert speakers.push(run, audio(5, [])) == []


def test_a_push_sent_again_adds_only_the_new_samples(speakers):
    run = speakers.open()
    speakers.push(run, audio(0, [1, 2, 3]))
    speakers.push(run, audio(1, [2, 3, 4, 5], [(1, 4, 5)]))
    assert tags_of(speakers, run, 5, 1) == [{"id": 1, "speaker": 5}]


def test_missing_audio_is_refused(speakers):
    run = speakers.open()
    speakers.push(run, audio(0, [1]))
    refused(409, speakers.push, run, audio(2, [1]))


@pytest.mark.parametrize("body", [{}, {"at": 0, "pcm": "%%"}, {"at": 0, "pcm": "AA=="}, {"at": -1, "pcm": ""}, {"at": float("inf"), "pcm": ""},
                                  {"at": 0, "pcm": "", "lines": [{"id": 1}]}])
def test_an_unreadable_push_is_a_400_and_the_run_goes_on(speakers, body):
    run = speakers.open()
    refused(400, speakers.push, run, body)
    assert speakers.push(run, audio(0, [1])) == []


def test_finish_answers_the_second_pass_and_ends_the_run(speakers):
    run = speakers.open()
    speakers.push(run, audio(0, [3, 4], [(1, 0, 1), (2, 1, 2)]))
    answer = speakers.finish(run)
    assert answer["refined"] == {"1": 103, "2": 104}
    assert answer["tags"] == [{"id": 1, "speaker": 3}, {"id": 2, "speaker": 4}]
    refused(404, speakers.push, run, audio(2, [1]))


def test_two_runs_do_not_mix(speakers):
    a, b = speakers.open(), speakers.open()
    speakers.push(a, audio(0, [1], [(1, 0, 1)]))
    speakers.push(b, audio(0, [2], [(1, 0, 1)]))
    assert tags_of(speakers, b, 1, 1) == [{"id": 1, "speaker": 2}]
    assert tags_of(speakers, a, 1, 1) == [{"id": 1, "speaker": 1}]


def test_an_abandoned_run_is_closed_in_the_helper_without_another_request():
    speakers = SpeakerTags(HELPER, idle_s=0.2, start_timeout_s=10)
    try:
        gone, kept = speakers.open(), speakers.open()
        deadline = time.monotonic() + 5
        got: list[dict] = []
        while not got and time.monotonic() < deadline:  # `kept` stays in use; the helper reports the close of `gone` to it
            got = speakers.push(kept, audio(0, []))
            time.sleep(0.02)
        assert got == [{"id": 0, "speaker": -1}]
        refused(404, speakers.push, gone, audio(0, [1]))
    finally:
        speakers.shutdown()


def test_the_number_of_runs_is_limited_and_closing_one_makes_room(speakers):
    runs = [speakers.open() for _ in range(MAX_RUNS)]
    refused(503, speakers.open)
    speakers.close(runs[0])
    assert speakers.open() not in runs


def test_a_model_failure_ends_only_its_run(speakers):
    bad, good = speakers.open(), speakers.open()
    speakers.push(bad, audio(0, [555]))
    deadline = time.monotonic() + 5
    message = ""
    while not message and time.monotonic() < deadline:
        try:
            speakers.push(bad, audio(1, []))
        except SpeakerError as exc:
            assert exc.status == 500
            message = str(exc)
    assert message == "no answer"
    speakers.push(good, audio(0, [1]))


def test_a_helper_that_dies_fails_a_waiting_finish_and_the_next_run_starts_a_new_one(speakers):
    run = speakers.open()
    speakers.push(run, audio(0, [666]))
    assert "exit 9" in refused(500, speakers.finish, run)
    fresh = speakers.open()
    speakers.push(fresh, audio(0, [5], [(1, 0, 1)]))
    assert tags_of(speakers, fresh, 1, 1) == [{"id": 1, "speaker": 5}]


def in_thread(call, *args) -> tuple[threading.Thread, list]:
    """Run a call beside the test; the list gets its result or its SpeakerError."""
    out: list = []

    def run():
        try:
            out.append(call(*args))
        except SpeakerError as exc:
            out.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, out


def test_a_helper_that_stops_reading_holds_up_nobody_and_is_replaced():
    speakers = SpeakerTags(HELPER, start_timeout_s=10, write_timeout_s=0.3)
    try:
        run, other = speakers.open(), speakers.open()
        os.kill(speakers._helper.process.pid, signal.SIGSTOP)
        for second in range(5):  # far more than the pipe holds
            thread, _ = in_thread(speakers.push, run, audio(second * 16000, [1] * 16000))
            thread.join(2)
            assert not thread.is_alive(), "a push waits for the helper"
        thread, _ = in_thread(speakers.close, other)
        thread.join(2)
        assert not thread.is_alive(), "DELETE waits for the helper"
        time.sleep(0.4)
        fresh = speakers.open()
        assert "did not answer" in refused(500, speakers.push, run, audio(80000, [1]))
        speakers.push(fresh, audio(0, [5], [(1, 0, 1)]))
        assert tags_of(speakers, fresh, 1, 1) == [{"id": 1, "speaker": 5}]
    finally:
        speakers.shutdown()


def test_a_helper_that_hangs_while_loading_is_replaced_at_the_next_run(tmp_path):
    speakers = SpeakerTags([*HELPER, "--hang-first-start", str(tmp_path / "hung")], start_timeout_s=2)
    try:
        refused(503, speakers.open)
        speakers.push(speakers.open(), audio(0, [1]))
    finally:
        speakers.shutdown()


def test_a_helper_that_never_finishes_a_run_is_replaced():
    speakers = SpeakerTags(HELPER, start_timeout_s=10, finish_timeout_s=0.5)
    try:
        run = speakers.open()
        speakers.push(run, audio(0, [777]))
        stuck = speakers._helper
        refused(504, speakers.finish, run)
        fresh = speakers.open()
        assert speakers._helper is not stuck
        speakers.push(fresh, audio(0, [5], [(1, 0, 1)]))
        assert speakers.finish(fresh)["refined"] == {"1": 105}
    finally:
        speakers.shutdown()


def test_closing_a_run_ends_its_finish_at_once(speakers):
    run = speakers.open()
    speakers.push(run, audio(0, [777]))
    thread, out = in_thread(speakers.finish, run)
    time.sleep(0.1)
    speakers.close(run)
    thread.join(2)
    assert [str(x) for x in out] == ["the run was closed"]


def test_tags_in_a_lost_answer_come_again_with_the_repeated_push(speakers):
    run = speakers.open()
    speakers.push(run, audio(0, [7, 8], [(1, 0, 1)]))
    time.sleep(0.2)
    second = audio(2, [9], [(2, 2, 3)])
    lost = speakers.push(run, second)
    assert lost == [{"id": 1, "speaker": 7}]
    time.sleep(0.2)
    assert speakers.push(run, second) == [{"id": 1, "speaker": 7}, {"id": 2, "speaker": 9}], "line 2 is asked about once"
    assert speakers.push(run, audio(3, [])) == []


def test_tags_in_a_lost_answer_come_again_when_the_push_had_no_audio(speakers):
    run = speakers.open()
    speakers.push(run, audio(0, [7, 8], [(1, 0, 1)]))
    time.sleep(0.2)
    assert speakers.push(run, audio(2, [])) == [{"id": 1, "speaker": 7}]
    assert speakers.push(run, audio(2, [])) == [{"id": 1, "speaker": 7}]
    speakers.push(run, audio(2, [9]))
    assert speakers.push(run, audio(3, [])) == []


@pytest.mark.parametrize("command", [["/nowhere/speaker-tags"], [*HELPER, "--fail-start"]])
def test_no_working_helper_is_a_503(command):
    refused(503, SpeakerTags(command, start_timeout_s=10).open)


@pytest.fixture
def port(speakers):
    server = voice_api.ThreadedHTTPServer(("127.0.0.1", 0), voice_api.VoiceAPIHandler)
    server.speakers = speakers
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_port
    server.shutdown()
    server.server_close()


def call(port: int, method: str, path: str, body: object = None) -> tuple[int, dict]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request(method, path, None if body is None else json.dumps(body))
    answer = connection.getresponse()
    return answer.status, json.loads(answer.read())


def test_the_routes(port):
    root = "/v1/audio/speakers"
    status, opened = call(port, "POST", root)
    assert status == 200
    run = f"{root}/{opened['run']}"
    assert call(port, "POST", run, audio(0, [6], [(1, 0, 1)]))[0] == 200
    assert call(port, "POST", run, [])[0] == 400
    status, answer = call(port, "POST", f"{run}/finish")
    assert (status, answer["refined"]) == (200, {"1": 106})
    status, answer = call(port, "POST", run, audio(1, [6]))
    assert (status, answer) == (404, {"error": {"message": "no such run"}})
    second = f"{root}/{call(port, 'POST', root)[1]['run']}"
    assert call(port, "DELETE", second) == (200, {"ok": True})
    assert call(port, "POST", second, audio(0, [1]))[0] == 404
    assert call(port, "DELETE", root)[0] == 404
    assert call(port, "POST", f"{second}/other")[0] == 404
