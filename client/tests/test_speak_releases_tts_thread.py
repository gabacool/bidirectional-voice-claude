"""Option+S must not hold the single TTS inference thread while it plays.

Incident 2026-12-01: an Option+S read was paused and left paused. The engine's
``synthesize_and_play`` ran on the one-worker ``tts_executor`` and only returned
after ``play_t.join()``, so the paused playback held that thread indefinitely.
Every ``/v1/audio/speech`` request (model-management voice chat, morning-ops
mp3) queued behind it and hung with no log line.

Fix: ``synthesize_and_play(..., detach=True)`` returns a ``wait()`` once
generation ends; voice_api waits for playback on its handler thread, still under
``speak_lock`` with ``playing`` set, so pause/resume/seek/stop behave as before.
"""

import json
import threading
import time
import urllib.request

import numpy as np
import pytest


# --------------------------------------------------------------------------
# Engine level: detach returns after generation, before playback ends.
# --------------------------------------------------------------------------

def _engine_cases():
    import breeze_tts_engine
    import fish_tts_engine
    import vireo_tts_engine
    return [
        ("fish", fish_tts_engine, lambda: fish_tts_engine.FishTTS({})),
        ("vireo", vireo_tts_engine,
         lambda: vireo_tts_engine.VireoTTS({"vireo_ref_audio": ""})),
        ("breeze", breeze_tts_engine, lambda: breeze_tts_engine.BreezeTTS({})),
    ]


@pytest.mark.parametrize("case", _engine_cases(), ids=lambda c: c[0])
def test_detach_returns_after_generation_while_playback_still_runs(monkeypatch, case):
    _, module, make = case
    release = threading.Event()
    played = threading.Event()

    def blocking_play(*a, **k):
        release.wait(5)          # stands in for a long or paused playback
        played.set()

    monkeypatch.setattr(module, "_play_tape", blocking_play)
    tts = make()
    gen_thread = []

    def fake_stream(self, text, *a, **k):
        gen_thread.append(threading.get_ident())
        yield np.linspace(-0.1, 0.1, 4800, dtype=np.float32)

    monkeypatch.setattr(type(tts), "synthesize_stream", fake_stream)
    monkeypatch.setattr(type(tts), "_ensure_model", lambda self: None, raising=False)

    t0 = time.monotonic()
    wait = tts.synthesize_and_play("Hello there friend.", detach=True)
    assert time.monotonic() - t0 < 1.0, "detach must not wait for playback"
    assert callable(wait) and not played.is_set()
    assert gen_thread == [threading.get_ident()]   # generation stays on caller thread
    release.set()
    wait()
    assert played.is_set()


@pytest.mark.parametrize("case", _engine_cases(), ids=lambda c: c[0])
def test_detach_wait_reraises_generation_error(monkeypatch, case):
    _, module, make = case
    monkeypatch.setattr(module, "_play_tape", lambda *a, **k: None)
    tts = make()

    def broken_stream(self, text, *a, **k):
        raise RuntimeError("boom")
        yield  # pragma: no cover

    monkeypatch.setattr(type(tts), "synthesize_stream", broken_stream)
    monkeypatch.setattr(type(tts), "_ensure_model", lambda self: None, raising=False)
    wait = tts.synthesize_and_play("Hello there friend.", detach=True)
    with pytest.raises(RuntimeError, match="boom"):
        wait()


# --------------------------------------------------------------------------
# Server level: a real voice_api HTTP server with a fake engine.
# --------------------------------------------------------------------------

class FakeEngine:
    """Honors the detach contract; playback holds until `release` is set."""

    engine = "fake"
    speaker = "fake"

    def __init__(self):
        self.release = threading.Event()

    def _play(self, pause_event, stop_event):
        # Holds like a paused/long playback until released or stopped.
        while not self.release.is_set() and not stop_event.is_set():
            time.sleep(0.02)

    def synthesize_and_play(self, text, stop_event=None, pause_event=None,
                            seek=None, started_event=None, detach=False):
        started_event.set()       # first sound is out: Option+S now toggles pause
        if detach:
            return lambda: self._play(pause_event, stop_event)
        self._play(pause_event, stop_event)
        return None

    def synthesize_stream(self, text, voice=None, streaming_interval=None):
        yield np.zeros(2400, dtype=np.float32)


@pytest.fixture
def api(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import voice_api

    monkeypatch.setattr(voice_api, "maybe_reload_config", lambda server: None)
    server = voice_api.ThreadedHTTPServer(("127.0.0.1", 0), voice_api.VoiceAPIHandler)
    server.tts = FakeEngine()
    server.tts_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-infer")
    server.speak_lock = threading.Lock()
    server.stop_event = threading.Event()
    server.pause_event = threading.Event()
    server.audible = threading.Event()
    server.seek = voice_api.SeekControl()
    server.playing = threading.Event()
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield server, base
    server.tts.release.set()
    server.stop_event.set()
    server.shutdown()
    server.tts_executor.shutdown(wait=True)


def _post(url, data=b"", headers=None, timeout=3.0):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def _start_speak(base):
    out = {}

    def run():
        out["resp"] = _post(base + "/speak", b"Read this aloud.", timeout=10)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, out


def _wait_for(pred, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_paused_option_s_does_not_block_speech_api(api):
    server, base = api
    t, out = _start_speak(base)
    assert _wait_for(server.playing.is_set) and _wait_for(server.audible.is_set)

    assert _post(base + "/speak")[1] == b"paused"     # Option+S pauses
    assert server.pause_event.is_set()

    # The regression: this hung forever while Option+S sat paused.
    status, body = _post(
        base + "/v1/audio/speech",
        json.dumps({"input": "hi", "response_format": "wav"}).encode(),
        {"Content-Type": "application/json"},
    )
    assert status == 200 and body[:4] == b"RIFF"

    # Option+S still owns playback: resume, then finish normally.
    assert _post(base + "/speak")[1] == b"resumed"
    assert server.playing.is_set()
    server.tts.release.set()
    t.join(5)
    assert out["resp"] == (200, b"ok")
    assert not server.playing.is_set()


def test_stop_still_ends_a_paused_option_s(api):
    server, base = api
    t, out = _start_speak(base)
    assert _wait_for(server.audible.is_set)
    assert _post(base + "/speak")[1] == b"paused"
    assert _post(base + "/stop")[1] == b"stopped"
    t.join(5)
    assert out["resp"] == (200, b"ok")
    assert not server.playing.is_set() and not server.pause_event.is_set()


# --------------------------------------------------------------------------
# Qwen (LocalTTS): plays on a side thread when detached; errors must still
# reach wait() so /speak answers 500, not 200 (review finding on PR #32).
# --------------------------------------------------------------------------

class _FakeOut:
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def write(self, x): pass
    def stop(self): pass
    def start(self): pass


@pytest.mark.parametrize("fail_at", ["first-chunk", "mid-gen"])
def test_qwen_detach_wait_reraises_generation_error(monkeypatch, fail_at):
    import tts_client

    class Model:
        def generate_custom_voice(self, **kw):
            if fail_at == "mid-gen":
                yield type("C", (), {"audio": np.ones(4800, dtype=np.float32)})()
            raise RuntimeError("boom")

    monkeypatch.setattr(tts_client.sd, "OutputStream", lambda *a, **k: _FakeOut())
    monkeypatch.setattr(tts_client.sd, "sleep", lambda ms: time.sleep(ms / 50000))
    tts = tts_client.LocalTTS({})
    tts._model = Model()
    monkeypatch.setattr(tts, "_ensure_model", lambda: None)
    wait = tts.synthesize_and_play(
        "Hello there my friend.", stop_event=threading.Event(),
        pause_event=threading.Event(), started_event=threading.Event(), detach=True)
    with pytest.raises(RuntimeError, match="boom"):
        wait()
