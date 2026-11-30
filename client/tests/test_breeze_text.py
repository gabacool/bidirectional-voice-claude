"""Line cleanup and abbreviations ported from the Fish engine to Breeze.

Breeze measured 2.3-2.9 s silences at line breaks after unterminated
headings, so text is read as one line of prose. No model load, no MLX.
"""

import wave
from pathlib import Path

import numpy as np

from breeze_tts_engine import BreezeTTS, _breeze_text, _split_for_breeze


def test_heading_gets_a_stop_and_lines_join():
    text = ("It is easy to relax your vigilance.\nOffloading, deferral and surrender\n"
            "When discussing this, I describe it as a spectrum:\nAt the top: offloading.")
    assert _breeze_text(text) == (
        "It is easy to relax your vigilance. Offloading, deferral and surrender. "
        "When discussing this, I describe it as a spectrum: At the top: offloading."
    )


def test_bullets_and_separators_are_dropped():
    text = "Practices\n----\n- write code weekly\n• review the diff\n2) ask what it missed"
    assert _breeze_text(text) == (
        "Practices. write code weekly. review the diff. ask what it missed"
    )


def test_last_line_and_blank_lines():
    assert _breeze_text("\n\nOne line no stop\n\n") == "One line no stop"
    assert _breeze_text("  \n ---- \n") == ""


def test_numbers_and_closers_count_as_terminated():
    text = 'He said "done."\nNext line'
    assert _breeze_text(text) == 'He said "done." Next line'
    # A list number is a bullet only with a space after it: 3.5 stays.
    assert _breeze_text("3.5 is the ratio\nOk") == "3.5 is the ratio. Ok"


def test_cjk_lines_get_a_full_width_stop_and_no_space():
    assert _breeze_text("第一章 開始\n今天天氣很好。") == "第一章 開始。今天天氣很好。"


def test_abbreviation_does_not_end_a_sentence():
    text = ("We met Dr. Jones and Mr. Smith at the U.S. office near St. Mark. " * 12).strip()
    pieces = _split_for_breeze(text)
    assert len(pieces) > 1
    for p in pieces:
        assert not p.endswith(("Dr.", "Mr.", "U.S.", "St.")), p
        assert p.endswith("Mark."), p


def test_spelled_letters_still_end_a_sentence():
    # 15 + 1 + 49 chars > 55, so the pieces split exactly at the sentence end.
    text = "Ticker I R E N. Another sentence follows here with several words."
    assert _split_for_breeze(text, max_chars=55) == [
        "Ticker I R E N.", "Another sentence follows here with several words."]
    # Control: a real abbreviation at the same spot does not end the sentence.
    text = "We met Dr. N. Another sentence follows here with several words."
    assert _split_for_breeze(text, max_chars=55)[0] != "We met Dr. N."


def _write_silence_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(np.zeros(1200, dtype=np.int16).tobytes())


class _Chunk:
    def __init__(self, audio):
        self.audio = audio


def test_model_never_sees_a_line_break(tmp_path, monkeypatch):
    lock = tmp_path / "lock.wav"
    _write_silence_wav(lock)
    calls = []

    class FakeModel:
        def generate(self, **kwargs):
            calls.append(kwargs["text"])
            yield _Chunk(np.ones(10, dtype=np.float32))

    tts = BreezeTTS({"breeze_lock_audio": str(lock)})
    tts._model = FakeModel()
    monkeypatch.setattr(BreezeTTS, "_ensure_model", lambda self: None)
    text = ("Intro sentence here.\nPractices for the everyday\n"
            + "You do not need to do all this rigorously. " * 20)
    list(tts.synthesize_stream(text))
    assert len(calls) > 1
    assert not any("\n" in t for t in calls)
    assert "Practices for the everyday. You do not" in " ".join(calls)


def test_hard_wrapped_lines_join_without_a_stop():
    """Review note: a paragraph copied with hard wraps must not get a stop
    (an audible pause) in the middle of a sentence."""
    text = ("The quick brown fox jumps over the\nlazy dog, then runs to the\n"
            "river. A heading follows\nNext Paragraph starts here.")
    assert _breeze_text(text) == (
        "The quick brown fox jumps over the lazy dog, then runs to the river. "
        "A heading follows. Next Paragraph starts here.")
    assert _breeze_text("well-\nknown fact,\nand more") == "well- known fact, and more"


def test_separator_only_text_loads_nothing(monkeypatch):
    """Review finding: '----' used to load the model (and maybe build the
    voice lock) and then return silence with a 200."""
    loaded = []
    monkeypatch.setattr(BreezeTTS, "_ensure_model", lambda self: loaded.append(1))
    tts = BreezeTTS({})
    for text in ("----", "***\n---", "  \n• \n"):
        assert list(tts.synthesize_stream(text)) == []
    assert loaded == []
