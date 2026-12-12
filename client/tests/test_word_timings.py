"""Word timings (``verbose_json``) and warm-up for the Mac voice service.

``POST /v1/audio/transcriptions`` with ``response_format=verbose_json`` and
``timestamp_granularities[]=word`` returns per-word timings; plain requests keep
the plain ``{"text"}`` reply. ``POST /v1/audio/warmup`` loads the ASR model and
the forced aligner on the STT thread.

Three layers, matching the rest of the suite (no mocks, no patching):

  * Contract tests over a REAL ``ThreadedHTTPServer`` on a free port, real
    ``stt_executor`` thread, real multipart bodies and real ffmpeg decode. The
    only stand-in is a hand-written transcriber class, passed in the way
    ``main()`` wires the real one (``server.stt``).
  * Contract tests of ``LocalTranscriber.transcribe_file_words`` with a
    hand-written session object injected as ``_session`` (the seam the class
    already has): segment->word conversion, the alignment-failure fallback.
  * Live tests, run only with ``RUN_MLX_TESTS=1``: the real models, in-process,
    through the real HTTP handler, on English, Chinese and Japanese speech made
    with macOS ``say``.
"""

import json
import os
import shutil
import subprocess
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import voice_api
import voice_client

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg is required to decode uploads")

RUN_MLX = os.environ.get("RUN_MLX_TESTS") == "1"
live_mlx = pytest.mark.skipif(
    not RUN_MLX, reason="real-model test; set RUN_MLX_TESTS=1")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def tone_wav_bytes(seconds: float = 1.0, rate: int = 16000) -> bytes:
    """A real 16 kHz mono 16-bit WAV (a quiet tone) as bytes."""
    t = np.arange(int(seconds * rate)) / rate
    pcm = (0.2 * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2")
    path = f"/tmp/wt_{uuid.uuid4().hex}.wav"
    try:
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(pcm.tobytes())
        with open(path, "rb") as f:
            return f.read()
    finally:
        os.unlink(path)


def multipart(file_field: str, data: bytes, fields: list[tuple[str, str]]):
    """Build a multipart body: plain fields (repeats allowed) plus one file."""
    boundary = f"----wt{uuid.uuid4().hex}"
    parts = []
    for name, value in fields:
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode())
    parts.append(
        (f"--{boundary}\r\n"
         f'Content-Disposition: form-data; name="{file_field}"; filename="a.wav"\r\n'
         f"Content-Type: audio/wav\r\n\r\n").encode() + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


def post(url: str, body: bytes = b"", ctype: str | None = None):
    headers = {"Content-Type": ctype} if ctype else {}
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class ServerHandle:
    def __init__(self, server, thread, executor):
        self.server = server
        self.thread = thread
        self.executor = executor
        self.base = f"http://127.0.0.1:{server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.executor.shutdown()


def start_server(stt) -> ServerHandle:
    """A real voice_api server on a free port; ``stt`` goes where main() puts it."""
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt-infer")
    server = voice_api.ThreadedHTTPServer(("127.0.0.1", 0), voice_api.VoiceAPIHandler)
    server.stt = stt
    server.stt_executor = executor
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return ServerHandle(server, thread, executor)


class StubStt:
    """Hand-written transcriber: records calls and the thread each ran on."""

    def __init__(self, words_result=None, warmup_error: Exception | None = None):
        self.words_result = words_result or {
            "text": "Hello, world.",
            "language": "English",
            "duration": 1.0,
            "words": [{"word": "Hello", "start": 0.0, "end": 0.4},
                      {"word": "world", "start": 0.5, "end": 0.9}],
        }
        self.warmup_error = warmup_error
        self.calls: list[tuple[str, str]] = []

    def transcribe_file(self, path):
        self.calls.append(("plain", threading.current_thread().name))
        return "hello world"

    def transcribe_file_words(self, path):
        self.calls.append(("words", threading.current_thread().name))
        return self.words_result

    def warmup(self):
        self.calls.append(("warmup", threading.current_thread().name))
        if self.warmup_error is not None:
            raise self.warmup_error


@pytest.fixture
def stub_server():
    stub = StubStt()
    handle = start_server(stub)
    try:
        yield handle, stub
    finally:
        handle.close()


# --------------------------------------------------------------------------- #
# Multipart helpers
# --------------------------------------------------------------------------- #
def test_multipart_values_returns_every_repeat_in_order():
    ctype, body = multipart("file", b"RIFF", [
        ("timestamp_granularities[]", "segment"),
        ("timestamp_granularities[]", "word"),
        ("model", "whisper-1")])
    assert voice_api.multipart_values(
        ctype, body, "timestamp_granularities[]") == [b"segment", b"word"]
    assert voice_api.multipart_values(ctype, body, "language") == []
    assert voice_api.multipart_values("text/plain", body, "model") == []


def test_parse_multipart_still_keeps_the_last_value_per_name():
    ctype, body = multipart("file", b"RIFF", [("model", "a"), ("model", "b")])
    fields = voice_api.parse_multipart(ctype, body)
    assert fields["model"] == (None, b"b")
    assert fields["file"] == ("a.wav", b"RIFF")
    assert voice_api.parse_multipart("", body) == {}


@pytest.mark.parametrize("fields,expected", [
    ([("response_format", "verbose_json"), ("timestamp_granularities[]", "word")], True),
    ([("response_format", "verbose_json"), ("timestamp_granularities[]", "segment"),
      ("timestamp_granularities[]", "word")], True),
    ([("response_format", "verbose_json"), ("timestamp_granularities", "word")], True),
    ([("response_format", "verbose_json")], False),
    ([("response_format", "verbose_json"), ("timestamp_granularities[]", "segment")], False),
    ([("response_format", "json"), ("timestamp_granularities[]", "word")], False),
    ([("timestamp_granularities[]", "word")], False),
    ([], False),
])
def test_wants_word_timings_needs_both_fields(fields, expected):
    ctype, body = multipart("file", b"x", fields)
    parsed = voice_api.parse_multipart(ctype, body)
    assert voice_api.wants_word_timings(ctype, body, parsed) is expected


# --------------------------------------------------------------------------- #
# HTTP contract: /v1/audio/transcriptions
# --------------------------------------------------------------------------- #
@needs_ffmpeg
def test_verbose_json_with_word_granularity_returns_the_timed_shape(stub_server):
    handle, stub = stub_server
    ctype, body = multipart("file", tone_wav_bytes(), [
        ("model", "whisper-1"),
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "word")])
    status, raw = post(handle.base + "/v1/audio/transcriptions", body, ctype)
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload == stub.words_result
    assert set(payload) == {"text", "language", "duration", "words"}
    assert set(payload["words"][0]) == {"word", "start", "end"}
    # The timed read ran on the STT executor thread, not the handler thread.
    assert stub.calls == [("words", "stt-infer_0")]


@needs_ffmpeg
def test_word_granularity_among_repeated_values_is_honoured(stub_server):
    handle, stub = stub_server
    ctype, body = multipart("file", tone_wav_bytes(), [
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "word"),
        ("timestamp_granularities[]", "segment")])
    status, raw = post(handle.base + "/v1/audio/transcriptions", body, ctype)
    assert status == 200, raw
    assert "words" in json.loads(raw)
    assert [c[0] for c in stub.calls] == ["words"]


@needs_ffmpeg
@pytest.mark.parametrize("fields", [
    [],
    [("model", "whisper-1"), ("language", "en")],
    [("response_format", "json")],
    [("response_format", "verbose_json")],  # no word granularity requested
    [("response_format", "verbose_json"), ("timestamp_granularities[]", "segment")],
    [("response_format", "text"), ("timestamp_granularities[]", "word")],
])
def test_plain_requests_keep_the_plain_text_reply(stub_server, fields):
    handle, stub = stub_server
    ctype, body = multipart("file", tone_wav_bytes(), fields)
    status, raw = post(handle.base + "/v1/audio/transcriptions", body, ctype)
    assert status == 200, raw
    assert raw == b'{"text": "hello world"}'  # byte-for-byte the old reply
    assert [c[0] for c in stub.calls] == ["plain"]


@needs_ffmpeg
def test_legacy_transcribe_route_ignores_timing_fields(stub_server):
    handle, stub = stub_server
    ctype, body = multipart("audio", tone_wav_bytes(), [
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "word")])
    status, raw = post(handle.base + "/transcribe", body, ctype)
    assert status == 200, raw
    assert raw == b'{"text": "hello world"}'
    assert [c[0] for c in stub.calls] == ["plain"]


@needs_ffmpeg
def test_alignment_warning_reply_passes_through_as_http_200():
    stub = StubStt(words_result={
        "text": "안녕하세요", "language": "Korean", "duration": 1.0, "words": [],
        "warning": "word alignment failed: RuntimeError: no tokenizer"})
    handle = start_server(stub)
    try:
        ctype, body = multipart("file", tone_wav_bytes(), [
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word")])
        status, raw = post(handle.base + "/v1/audio/transcriptions", body, ctype)
    finally:
        handle.close()
    assert status == 200, raw
    payload = json.loads(raw)
    assert payload["words"] == []
    assert payload["warning"].startswith("word alignment failed")
    assert payload["text"] == "안녕하세요"


@needs_ffmpeg
def test_bad_upload_with_timing_fields_is_still_a_400(stub_server):
    handle, stub = stub_server
    ctype, body = multipart("file", b"this is not audio at all", [
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "word")])
    status, raw = post(handle.base + "/v1/audio/transcriptions", body, ctype)
    assert status == 400
    assert "message" in json.loads(raw)["error"]
    assert stub.calls == []


@needs_ffmpeg
def test_a_transcriber_failure_on_the_timed_path_is_a_500_with_openai_error_shape():
    class Failing(StubStt):
        def transcribe_file_words(self, path):
            raise RuntimeError("model fell over")

    handle = start_server(Failing())
    try:
        ctype, body = multipart("file", tone_wav_bytes(), [
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word")])
        status, raw = post(handle.base + "/v1/audio/transcriptions", body, ctype)
    finally:
        handle.close()
    assert status == 500
    assert json.loads(raw) == {"error": {"message": "model fell over"}}


# --------------------------------------------------------------------------- #
# HTTP contract: /v1/audio/warmup
# --------------------------------------------------------------------------- #
def test_warmup_runs_on_the_stt_thread_and_replies_ok(stub_server):
    handle, stub = stub_server
    status, raw = post(handle.base + "/v1/audio/warmup")
    assert status == 200, raw
    assert json.loads(raw) == {"ok": True}
    assert stub.calls == [("warmup", "stt-infer_0")]


def test_warmup_twice_is_fine_and_ignores_a_body(stub_server):
    handle, stub = stub_server
    for _ in range(2):
        status, raw = post(handle.base + "/v1/audio/warmup", b'{"x": 1}',
                           "application/json")
        assert status == 200 and json.loads(raw) == {"ok": True}
    assert len(stub.calls) == 2


def test_warmup_failure_is_a_500_not_ok_true():
    handle = start_server(StubStt(warmup_error=RuntimeError("aligner download failed")))
    try:
        status, raw = post(handle.base + "/v1/audio/warmup")
    finally:
        handle.close()
    assert status == 500
    assert json.loads(raw) == {"error": {"message": "aligner download failed"}}


# --------------------------------------------------------------------------- #
# LocalTranscriber.transcribe_file_words with a hand-written session
# --------------------------------------------------------------------------- #
class Result:
    def __init__(self, text, language, segments=None):
        self.text = text
        self.language = language
        self.segments = segments


class ScriptedSession:
    """Plays the part of mlx_qwen3_asr.Session; records how it was called."""

    def __init__(self, timed=None, plain=None, timed_error: Exception | None = None):
        self.timed = timed
        self.plain = plain
        self.timed_error = timed_error
        self.calls: list[dict] = []

    def transcribe(self, audio, return_timestamps=False, forced_aligner=None, **kw):
        self.calls.append({"timestamps": return_timestamps, "aligner": forced_aligner})
        if return_timestamps:
            if self.timed_error is not None:
                raise self.timed_error
            return self.timed
        return self.plain


def transcriber_with(session) -> voice_client.LocalTranscriber:
    tr = voice_client.LocalTranscriber("test-model")
    tr._session = session  # the seam _ensure_model leaves once loaded
    return tr


@pytest.fixture
def one_second_wav(tmp_path):
    path = tmp_path / "one.wav"
    path.write_bytes(tone_wav_bytes(1.0))
    return str(path)


def test_segments_become_words_with_rounded_times_and_the_file_duration(one_second_wav):
    session = ScriptedSession(timed=Result(" Hi there. ", "English", [
        {"text": "Hi", "start": 0.04, "end": 0.4000001},
        {"text": "there", "start": 0.48, "end": 0.9}]))
    out = transcriber_with(session).transcribe_file_words(one_second_wav)
    assert out == {
        "text": "Hi there.", "language": "English", "duration": 1.0,
        "words": [{"word": "Hi", "start": 0.04, "end": 0.4},
                  {"word": "there", "start": 0.48, "end": 0.9}]}
    assert len(session.calls) == 1 and session.calls[0]["timestamps"] is True


def test_the_same_aligner_object_is_reused_across_reads(one_second_wav):
    session = ScriptedSession(timed=Result("x", "English", [
        {"text": "x", "start": 0.0, "end": 0.1}]))
    tr = transcriber_with(session)
    tr.transcribe_file_words(one_second_wav)
    tr.transcribe_file_words(one_second_wav)
    first, second = (c["aligner"] for c in session.calls)
    assert first is second and first is not None


def test_alignment_exception_falls_back_to_text_with_a_warning(one_second_wav):
    session = ScriptedSession(
        plain=Result("こんにちは。", "Japanese"),
        timed_error=RuntimeError("Japanese tokenization requires nagisa"))
    out = transcriber_with(session).transcribe_file_words(one_second_wav)
    assert out["text"] == "こんにちは。"
    assert out["language"] == "Japanese"
    assert out["words"] == []
    assert out["duration"] == 1.0
    assert "RuntimeError" in out["warning"]
    assert "nagisa" in out["warning"]
    # Timed attempt first, then one plain read.
    assert [c["timestamps"] for c in session.calls] == [True, False]


def test_silence_has_empty_text_and_words_and_no_warning(one_second_wav):
    session = ScriptedSession(timed=Result("", "English", []))
    out = transcriber_with(session).transcribe_file_words(one_second_wav)
    assert out["text"] == "" and out["words"] == []
    assert "warning" not in out


def test_text_without_any_aligned_word_warns(one_second_wav):
    session = ScriptedSession(timed=Result("hello", "English", []))
    out = transcriber_with(session).transcribe_file_words(one_second_wav)
    assert out["words"] == []
    assert out["warning"]


def test_a_failing_plain_read_still_raises_so_the_route_can_500(one_second_wav):
    class Dead(ScriptedSession):
        def transcribe(self, audio, return_timestamps=False, **kw):
            raise ValueError("decoder exploded")

    with pytest.raises(ValueError, match="decoder exploded"):
        transcriber_with(Dead()).transcribe_file_words(one_second_wav)


def test_plain_transcribe_file_is_unchanged(one_second_wav):
    session = ScriptedSession(plain=Result("  plain text ", "English"))
    assert transcriber_with(session).transcribe_file(one_second_wav) == "plain text"
    assert session.calls == [{"timestamps": False, "aligner": None}]


# --------------------------------------------------------------------------- #
# Live: real models, in-process, through the real HTTP handler
# --------------------------------------------------------------------------- #
CLIPS = {
    "en": ("Samantha",
           "We are going to meet tomorrow afternoon at three o'clock to discuss the "
           "hiring plan for next year, and then we will talk about the budget and "
           "the schedule for the new office."),
    "zh": ("Tingting",
           "我们明天下午三点开会，讨论明年的招聘计划，然后再谈一谈预算和新办公室的时间安排，"
           "大家有什么问题可以随时提出来。"),
    "ja": ("Kyoko",
           "明日の午後三時に会議を開いて、来年の採用計画について話し合い、"
           "その後で予算と新しいオフィスの日程についても相談します。"),
}
LANGUAGE_NAME = {"en": "English", "zh": "Chinese", "ja": "Japanese"}


def say_to_wav16k(voice: str, text: str, out_wav) -> None:
    """macOS ``say`` -> AIFF -> 16 kHz mono 16-bit WAV (afconvert)."""
    aiff = str(out_wav) + ".aiff"
    subprocess.run(["say", "-v", voice, "-o", aiff, text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
                    aiff, str(out_wav)], check=True)
    os.unlink(aiff)


def squash(s: str) -> str:
    """Letters and digits only, lower-cased: what the aligner keeps."""
    return "".join(c for c in unicodedata.normalize("NFKC", s).lower() if c.isalnum())


@pytest.fixture(scope="module")
def live_clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("clips")
    out = {}
    for key, (voice, text) in CLIPS.items():
        path = d / f"{key}.wav"
        say_to_wav16k(voice, text, path)
        out[key] = path.read_bytes()
    return out


@pytest.fixture(scope="module")
def live_server():
    """Real LocalTranscriber behind the real handler; nothing loaded yet."""
    handle = start_server(voice_client.LocalTranscriber("Qwen/Qwen3-ASR-0.6B"))
    try:
        yield handle
    finally:
        handle.close()


def timed_read(handle, wav: bytes):
    ctype, body = multipart("file", wav, [
        ("model", "whisper-1"),
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "word")])
    t0 = time.perf_counter()
    status, raw = post(handle.base + "/v1/audio/transcriptions", body, ctype)
    elapsed = time.perf_counter() - t0
    assert status == 200, raw
    return json.loads(raw), elapsed


@live_mlx
@needs_ffmpeg
def test_live_warmup_then_timed_reads_per_language(live_server, live_clips):
    # Warm-up loads ASR + aligner on the STT thread; a second call is cheap.
    t0 = time.perf_counter()
    status, raw = post(live_server.base + "/v1/audio/warmup")
    first = time.perf_counter() - t0
    assert status == 200 and json.loads(raw) == {"ok": True}, raw
    t0 = time.perf_counter()
    status, raw = post(live_server.base + "/v1/audio/warmup")
    second = time.perf_counter() - t0
    assert status == 200 and json.loads(raw) == {"ok": True}, raw
    print(f"\n[live] warmup first={first:.2f}s second={second * 1000:.1f}ms")
    assert second < 0.5

    for key, wav in live_clips.items():
        result, elapsed = timed_read(live_server, wav)
        again, elapsed_again = timed_read(live_server, wav)
        words, duration = result["words"], result["duration"]
        print(f"[live] {key}: duration={duration:.1f}s words={len(words)} "
              f"first-read-after-warmup={elapsed:.2f}s repeat-read={elapsed_again:.2f}s "
              f"language={result['language']}")
        print(f"[live] {key}: text={result['text']!r}")

        assert "warning" not in result, result.get("warning")
        assert result["language"] == LANGUAGE_NAME[key]
        assert result["text"].strip()
        assert words, "aligner returned no words"
        assert duration >= 8.0  # the clip is about 10 s of speech
        # Times: start never goes backwards, each word ends at or after its
        # start, all inside the clip (the aligner steps in 80 ms).
        starts = [w["start"] for w in words]
        assert starts == sorted(starts)
        assert starts[-1] > starts[0]
        assert all(w["end"] >= w["start"] >= 0.0 for w in words)
        assert words[-1]["end"] <= duration + 0.1
        # The words, joined, are the text without punctuation and spaces.
        assert squash("".join(w["word"] for w in words)) == squash(result["text"])
        # A ~10 s clip is read in under 2 s once warm.
        assert elapsed < 2.0, f"{key}: {elapsed:.2f}s"
        assert again["text"] == result["text"]


@live_mlx
@needs_ffmpeg
def test_live_plain_request_on_the_real_model_is_still_text_only(live_server, live_clips):
    ctype, body = multipart("file", live_clips["en"], [("response_format", "json")])
    status, raw = post(live_server.base + "/v1/audio/transcriptions", body, ctype)
    assert status == 200, raw
    payload = json.loads(raw)
    assert set(payload) == {"text"}
    assert "hiring plan" in payload["text"]


@live_mlx
@needs_ffmpeg
def test_live_aligner_that_cannot_load_gives_text_with_a_warning(live_clips, tmp_path):
    """A real alignment failure: the aligner is pointed at a path with no model."""
    from mlx_qwen3_asr import ForcedAligner

    tr = voice_client.LocalTranscriber("Qwen/Qwen3-ASR-0.6B")
    tr._aligner = ForcedAligner(model_path=str(tmp_path / "no-such-aligner"))
    handle = start_server(tr)
    try:
        result, _ = timed_read(handle, live_clips["en"])
    finally:
        handle.close()
    assert result["words"] == []
    assert "word alignment failed" in result["warning"]
    assert "hiring plan" in result["text"]
    assert result["language"] == "English"
    assert result["duration"] >= 8.0
