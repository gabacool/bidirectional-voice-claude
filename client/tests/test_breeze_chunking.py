"""Long clipboard text must not overflow Breeze's 2048-position window.

Regression: an 18k-char Option+S paste went to Breeze as one generate
(~4,350 prompt positions before the first audio frame) and came back in a
random voice reading unrelated words. No model load, no MLX.
"""

import re
import wave
from pathlib import Path

import numpy as np

from breeze_tts_engine import (
    MAX_PIECE_CHARS,
    PIECE_TOKEN_CEILING,
    BreezeTTS,
    _breeze_text,
    _split_for_breeze,
)

# Synthetic article: paragraphs, a heading with no full stop, an aside with
# "(most?)", an abbreviation, and one 700-char run-on sentence.
_SENTENCE = (
    "Agents make verification cheap to set up, but knowing what good "
    "verification looks like is still the hard part of the job. "
)
_RUN_ON = ", ".join(["and then the agent changed one more default"] * 16) + "."
ARTICLE = (
    "Back in the day, critical thinking was taught slowly. " + _SENTENCE * 6
    + "\n\nOffloading, deferral and surrender\n"
    + "Many (most?) outputs will be well written. Use tools, e.g. tests. "
    + _SENTENCE * 8 + _RUN_ON + " " + _SENTENCE * 5
)


def _write_silence_wav(path: Path, seconds: float = 0.05, sr: int = 24000) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.zeros(int(seconds * sr), dtype=np.int16).tobytes())


class _Chunk:
    def __init__(self, audio):
        self.audio = audio


def test_short_text_is_one_untouched_piece():
    text = "Hello there. This fits in one piece."
    assert _split_for_breeze(text) == [text]


def test_empty_text_has_no_pieces():
    assert _split_for_breeze("   \n ") == []


def test_long_text_pieces_fit_and_keep_every_word_in_order():
    assert len(ARTICLE) > 3 * MAX_PIECE_CHARS
    pieces = _split_for_breeze(ARTICLE)
    assert len(pieces) > 3
    assert all(0 < len(p) <= MAX_PIECE_CHARS for p in pieces)
    assert " ".join(pieces).split() == ARTICLE.split()


def test_pieces_break_at_sentence_ends_not_mid_sentence():
    pieces = _split_for_breeze(ARTICLE)
    for piece in pieces:
        if _RUN_ON[:40] in piece or piece in _RUN_ON:
            continue  # the run-on sentence must be wrapped mid-sentence
        assert re.search(r"[.!?]$", piece), piece
    joined = "\n".join(pieces)
    assert "Many (most?) outputs" in joined
    assert "e.g. tests" in joined
    # The heading keeps its line break: it is not read into the next sentence.
    assert "Offloading, deferral and surrender\nMany (most?)" in joined
    assert "surrender Many" not in joined


def test_overlong_sentence_wraps_at_clause_marks():
    pieces = _split_for_breeze(_RUN_ON)
    assert len(pieces) > 1
    assert all(len(p) <= MAX_PIECE_CHARS for p in pieces)
    assert all(p.endswith((",", ".")) for p in pieces)


def test_unspaced_text_is_hard_cut_within_limit():
    cjk = "我" * (MAX_PIECE_CHARS * 2 + 5)
    pieces = _split_for_breeze(cjk)
    assert "".join(pieces) == cjk
    assert all(len(p) <= MAX_PIECE_CHARS for p in pieces)


def test_long_text_is_one_generate_per_piece_against_the_same_voice(tmp_path, monkeypatch):
    lock = tmp_path / "lock.wav"
    _write_silence_wav(lock)
    calls = []

    class FakeModel:
        def generate(self, **kwargs):
            calls.append(kwargs)
            yield _Chunk(np.full(10, len(calls), dtype=np.float32))

    tts = BreezeTTS({"breeze_lock_audio": str(lock)})
    tts._model = FakeModel()
    monkeypatch.setattr(BreezeTTS, "_ensure_model", lambda self: None)

    chunks = list(tts.synthesize_stream(ARTICLE))

    assert len(calls) == len(_split_for_breeze(ARTICLE)) > 1
    assert [int(c[0]) for c in chunks] == list(range(1, len(calls) + 1))
    for kw in calls:
        assert len(kw["text"]) <= MAX_PIECE_CHARS
        assert kw["ref_audio"] == str(lock)
        assert kw["seed"] == 42
        assert kw["split_pattern"] is None
        assert kw["max_tokens"] <= PIECE_TOKEN_CEILING
    assert " ".join(kw["text"] for kw in calls).split() == _breeze_text(ARTICLE).split()


def test_short_text_is_still_a_single_generate(tmp_path, monkeypatch):
    lock = tmp_path / "lock.wav"
    _write_silence_wav(lock)
    calls = []

    class FakeModel:
        def generate(self, **kwargs):
            calls.append(kwargs)
            yield _Chunk(np.ones(10, dtype=np.float32))

    tts = BreezeTTS({"breeze_lock_audio": str(lock)})
    tts._model = FakeModel()
    monkeypatch.setattr(BreezeTTS, "_ensure_model", lambda self: None)
    list(tts.synthesize_stream("A short note."))
    assert [kw["text"] for kw in calls] == ["A short note."]


def test_stop_between_pieces_stops_generating(tmp_path, monkeypatch):
    """Option+S double-press: once playback stops, no further pieces run."""
    import threading

    lock = tmp_path / "lock.wav"
    _write_silence_wav(lock)
    stop = threading.Event()
    calls = []

    class FakeModel:
        def generate(self, **kwargs):
            calls.append(kwargs)
            stop.set()
            yield _Chunk(np.ones(10, dtype=np.float32))

    tts = BreezeTTS({"breeze_lock_audio": str(lock)})
    tts._model = FakeModel()
    monkeypatch.setattr(BreezeTTS, "_ensure_model", lambda self: None)
    monkeypatch.setattr("breeze_tts_engine._play_tape", lambda *a, **k: None)
    tts.synthesize_and_play(ARTICLE, stop_event=stop)
    assert len(calls) == 1


_ZH = "今天天氣很好，我們一起去公園散步。明天可能會下雨！你覺得呢？"


def test_chinese_splits_at_full_width_sentence_ends():
    """Review finding 1: no space follows 。！？ in Chinese; still a boundary."""
    text = _ZH * 30
    pieces = _split_for_breeze(text)
    assert len(pieces) > 1
    assert "".join(pieces) == text
    assert all(p.endswith(("。", "！", "？")) for p in pieces), pieces


def test_mostly_cjk_text_uses_the_smaller_piece_size():
    """Review finding 3: ~4-5 CJK chars/s, so 400 chars would pass the
    1024-frame (82 s) cap. CJK pieces stay at MAX_PIECE_CHARS_CJK."""
    from breeze_tts_engine import MAX_PIECE_CHARS_CJK

    pieces = _split_for_breeze(_ZH * 30)
    assert max(map(len, pieces)) <= MAX_PIECE_CHARS_CJK < MAX_PIECE_CHARS
    # English with a few CJK words keeps the normal size.
    mixed = ("This sentence mentions 公園 once. " * 40).strip()
    assert max(map(len, _split_for_breeze(mixed))) > MAX_PIECE_CHARS_CJK


def test_lowercase_sentences_wrap_at_sentence_ends():
    """Review finding 2: '. lowercase' is not a boundary in the first pass, so
    the wrap must still prefer a full stop over a bare space."""
    text = " ".join(
        f"i went home late because it was raining number {i}." for i in range(60)
    )
    pieces = _split_for_breeze(text)
    assert len(pieces) > 1
    assert all(p.endswith(".") for p in pieces), pieces
    assert " ".join(pieces).split() == text.split()


def test_config_reload_mid_read_keeps_one_voice(tmp_path, monkeypatch):
    """Option+S pause/resume reloads config.yaml; apply_config resets ref_audio
    until the next read re-locks. Pieces after the reload must keep the voice
    the read started with, not fall back to random design (instruct) voices."""
    lock = tmp_path / "lock.wav"
    _write_silence_wav(lock)
    calls = []
    tts = BreezeTTS({"breeze_lock_audio": str(lock)})

    class FakeModel:
        def generate(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                tts.apply_config({"breeze_lock_audio": str(lock)})  # mid-read reload
            yield _Chunk(np.ones(10, dtype=np.float32))

    tts._model = FakeModel()
    monkeypatch.setattr(BreezeTTS, "_ensure_model", lambda self: None)
    list(tts.synthesize_stream(ARTICLE))
    assert len(calls) > 2
    assert all(kw.get("ref_audio") == str(lock) for kw in calls)
    assert not any("instruct" in kw for kw in calls)
