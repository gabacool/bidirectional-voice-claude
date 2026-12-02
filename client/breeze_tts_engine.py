"""Breeze TTS 2 (Gust realtime checkpoint) via mlx-audio — duck-typed to LocalTTS.

Voice *design* samples a new speaker every generate() call, so this engine
locks identity by cloning a short reference clip. Clone calls omit ``instruct``
so CFG does not double the forward pass.

Long text is packed into sentence pieces of at most ``MAX_PIECE_CHARS`` and
each piece is its own generate against the same reference clip (see
``_split_for_breeze``); a short text is one generate. stream=True, proportional
max_tokens per piece (missed-EOS backstop). Silence-squeeze is batch-only.
mlx-audio's default ``split_pattern="\\n"`` is disabled: we split ourselves. Weights:
https://huggingface.co/Shoof/Gust-Breeze-TTS-2-MLX-Realtime
(unofficial, BreezeBlue non-commercial license; backbone bf16 + int8 depth
decoder, the real-time build).
"""

from __future__ import annotations

import re
import threading
import time
import wave
from pathlib import Path
from typing import Iterator

import numpy as np

from tts_client import (
    AudioTape,
    _play_tape,
    _prepare_for_speech,
    _squeeze_silence,
)

DEFAULT_MODEL = "Shoof/Gust-Breeze-TTS-2-MLX-Realtime"
DEFAULT_INSTRUCT = (
    "A warm, thoughtful young American woman with a clear voice "
    "and a sexy, reflective delivery."
)
LOCK_TEXT = (
    "Hello. This is a calm American woman speaking clearly, "
    "like a podcast host."
)
DEFAULT_LOCK_PATH = Path(__file__).resolve().parent / "voices" / "breeze_lock.wav"
SAMPLE_RATE = 24000
MAX_TOKENS_CEILING = 2048
# Same runaway backstop as LocalTTS (Qwen): ~12 codec tokens/sec, 4x a
# generous duration estimate, 8s floor. Breeze's context is 2048.
TOKENS_PER_SECOND = 12
BUDGET_MULTIPLIER = 4
MIN_EST_SECONDS = 8.0
# MLX buffer cache cap, same value the Gust server uses (BREEZE_MLX_CACHE_GB=1).
CACHE_LIMIT_BYTES = 1 << 30


# Breeze's backbone window is 2048 positions (trained on 1024, RoPE-stretched).
# The prompt (reference transcript + reference audio frames + target text) and
# every generated frame share that window. An 18k-char paste was 4,133 text
# tokens + 166 reference frames: ~4,350 positions before the first audio frame,
# so the model lost the clone voice and its place in the text and spoke in a
# random voice about something else. 400 chars is ~80 text tokens and ~30 s of
# speech (~375 frames), well inside the trained 1024.
MAX_PIECE_CHARS = 400
# Per-piece runaway cap: 1024 frames = 82 s of audio, so reference + text +
# a missed-EOS runaway still stays inside 2048 positions.
PIECE_TOKEN_CEILING = 1024
# Mandarin is read at ~4-5 chars/s, so 400 CJK chars (~90 s) would hit the
# 82 s cap above. Mostly-CJK text uses 160-char pieces (~35 s).
MAX_PIECE_CHARS_CJK = 160
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff]")

# A sentence ends at:
# - . ! ? (optional closing quotes/brackets) followed by whitespace and a
#   non-lowercase start ("(most?) outputs" and "e.g. this" stay whole);
# - full-width \u3002\uff01\uff1f (optional closers), with or without whitespace, since
#   Chinese and Japanese put no space after them;
# - a line break (headings, list items).
_SENTENCE_END = re.compile(
    r"(?<=[.!?])[\"')\]\u201d\u2019]*\s+(?=[^a-z])"
    r"|(?<=[\u3002\uff01\uff1f])[\"')\]\u201d\u2019\u300d\u300f\uff09]*\s*"
    r"|\n+"
)
# Inside an over-long "sentence" (e.g. all-lowercase chat text, where the
# lookahead above refuses ". lowercase"), prefer any sentence mark, then a
# clause mark, then a space.
_WRAP_PATTERNS = (
    re.compile(r"(?<=[.!?\u3002\uff01\uff1f])\s*"),
    re.compile(r"(?<=[,;:\u2014\uff0c\uff1b\uff1a\u3001])\s*"),
    re.compile(r"\s+"),
)

# Ported from the Fish Drama 3 engine (_fish_text / _ABBREVIATION), which met
# the same problems. Breeze measured: in an 18k-char article read as 53
# pieces, the only long silences (2.3-2.9 s, pieces 5/47/49) sat at line
# breaks, above all after headings with no full stop ("Practices for the
# everyday"). So text is read as one line of prose: lines are joined with
# spaces, a line without end punctuation (heading, bullet) gets a stop so it
# is still read as its own sentence, and separator lines (----) and bullet
# markers are dropped.
_SEPARATOR_LINE = re.compile(r"^[\s\-_=*~#•·—–]+$")
_BULLET = re.compile(r"^(?:[-•·*–—]+|\d{1,3}[.)])\s+")
_TERMINATED = re.compile(
    r"[.!?;:…。！？；：][\"'”’)\]」』）]*$"
)
# A period after these is not a sentence end, so a piece never ends at
# "Dr." with "Jones" starting the next one.
_ABBREVIATION = re.compile(
    r"(?:^|[\s(])(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|Inc|Ltd|Co|Corp|vs|etc|approx"
    r"|No|Fig|[A-Za-z]|(?:[A-Za-z]\.)+[A-Za-z])\.[\"')\]”’]*$"
)
# Two or more spelled letters then a period ("I R E N.") do end a sentence:
# the lone-letter initial rule above must not swallow them.
_SPELLED_LETTERS = re.compile(r"(?:^|\s)[A-Za-z] [A-Za-z]\.[\"')\]”’]*$")


def _is_cjk(char: str) -> bool:
    """A CJK character or full-width punctuation (。 is outside ``_CJK``)."""
    return bool(_CJK.match(char)) or "　" <= char <= "〿" or "＀" <= char <= "￯"


def _breeze_text(text: str) -> str:
    """One line of prose: no line breaks, headings and bullets end in a stop."""
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s or _SEPARATOR_LINE.match(s):
            continue
        bullet = bool(_BULLET.match(s))
        s = _BULLET.sub("", s).strip()
        if s:
            lines.append((s, bullet))
    out = []
    for i, (s, _) in enumerate(lines):
        nxt, nxt_bullet = lines[i + 1] if i + 1 < len(lines) else ("", False)
        # A hard-wrapped line (next line starts lowercase and is not a bullet
        # item, or this one ends in a comma/hyphen) is the same sentence: join
        # it with no stop.
        wrapped = bool(nxt) and not nxt_bullet and (
            nxt[0].islower() or s.endswith((",", "-", "\u2014")))
        if nxt and not wrapped and not _TERMINATED.search(s):
            s += "\u3002" if _is_cjk(s[-1]) else "."
        out.append(s)
    joined = ""
    for s in out:
        # CJK sentences take no space between them.
        glue = "" if joined and _is_cjk(joined[-1]) and _is_cjk(s[0]) else " "
        joined = f"{joined}{glue}{s}" if joined else s
    return re.sub(r"[ \t]+", " ", joined).strip()


def _hard_wrap(text: str, max_chars: int) -> list[str]:
    """Split an over-long sentence at sentence marks, clause marks, then words."""
    out: list[str] = []
    rest = text.strip()
    while len(rest) > max_chars:
        window = rest[: max_chars + 1]
        cut = -1
        for pattern in _WRAP_PATTERNS:
            spots = [m.start() for m in pattern.finditer(window)
                     if max_chars // 3 <= m.start() <= max_chars]
            if spots:
                cut = spots[-1]
                break
        if cut <= 0:
            cut = max_chars  # unspaced text (e.g. CJK): hard cut
        out.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        out.append(rest)
    return out


def _split_for_breeze(text: str, max_chars: int | None = None) -> list[str]:
    """Pack whole sentences into pieces of at most ``max_chars``, in order.

    Text that already fits is returned as one piece, untouched. Characters are
    never dropped or reordered: joining the pieces with whitespace gives back
    the original words. Default size: ``MAX_PIECE_CHARS``, or
    ``MAX_PIECE_CHARS_CJK`` when at least a third of the text is CJK.
    """
    text = text.strip()
    if not text:
        return []
    if max_chars is None:
        cjk = len(_CJK.findall(text))
        max_chars = MAX_PIECE_CHARS_CJK if cjk * 3 >= len(text) else MAX_PIECE_CHARS
    if len(text) <= max_chars:
        return [text]
    # (sentence, separator after it): a line break stays a line break, so a
    # heading with no full stop is not read into the next sentence.
    sentences: list[tuple[str, str]] = []
    start = 0
    for m in _SENTENCE_END.finditer(text):
        so_far = text[start:m.start()]
        if (_ABBREVIATION.search(so_far.rstrip())
                and not _SPELLED_LETTERS.search(so_far.rstrip())
                and "\n" not in m.group()):
            continue  # "Dr. Jones": the sentence runs on
        gap = m.group()
        sep = "\n" if "\n" in gap else (" " if gap != gap.rstrip() else "")
        sentences.append((text[start:m.end()].strip(), sep))
        start = m.end()
    sentences.append((text[start:].strip(), " "))

    pieces: list[str] = []
    current = ""
    joiner = " "
    for sentence, sep in sentences:
        if not sentence:
            continue
        parts = [sentence] if len(sentence) <= max_chars else _hard_wrap(sentence, max_chars)
        for k, part in enumerate(parts):
            if current and len(current) + 1 + len(part) > max_chars:
                pieces.append(current)
                current = ""
            current = f"{current}{joiner}{part}" if current else part
            joiner = sep if k == len(parts) - 1 else " "
    if current:
        pieces.append(current)
    return pieces


def _token_budget(text: str, ceiling: int = MAX_TOKENS_CEILING) -> int:
    """Cap max_tokens to this utterance so a missed EOS cannot stall the next."""
    est_seconds = max(MIN_EST_SECONDS, len(text) / 6.0)
    return min(int(ceiling), int(TOKENS_PER_SECOND * est_seconds * BUDGET_MULTIPLIER))


def _cache_reference_encoder(model) -> None:
    """Encode the lock clip once. mlx-audio re-encodes ref_audio on every
    generate()/segment, which is a multi-second stall between sentences."""
    orig = model._encode_reference
    cache: dict = {}

    def cached(ref_audio):
        key = str(ref_audio) if isinstance(ref_audio, (str, Path)) else id(ref_audio)
        if key not in cache:
            cache[key] = orig(ref_audio)
        return cache[key]

    model._encode_reference = cached


class BreezeTTS:
    """On-device Breeze TTS 2 (Gust MLX realtime checkpoint)."""

    engine = "breeze"

    def __init__(self, config: dict):
        self._model = None
        self.model_name = None
        self.apply_config(config)

    def apply_config(self, config: dict):
        new_model = config.get("breeze_model", DEFAULT_MODEL)
        if new_model != self.model_name:
            self.model_name = new_model
            self._model = None
        self.instruct = (
            config.get("breeze_instruct")
            or config.get("tts_instruct")
            or DEFAULT_INSTRUCT
        )
        self.cfg_scale = float(config.get("tts_cfg_scale", 4))
        self.seed = int(config.get("tts_seed", 42))
        user_ref = config.get("breeze_ref_audio") or None
        self.ref_audio = user_ref
        self.ref_text = config.get("breeze_ref_text") or None
        self._user_supplied_ref = bool(user_ref)
        self.lock_path = Path(
            config.get("breeze_lock_audio") or DEFAULT_LOCK_PATH
        )
        self.speaker = config.get("tts_speaker") or "breeze-clone"
        self.temperature = config.get("tts_temperature", 0.9)
        self.top_k = config.get("tts_top_k", 50)
        self.top_p = config.get("tts_top_p", 1.0)
        self.repetition_penalty = config.get("tts_repetition_penalty", 1.0)
        self.max_tokens = int(config.get("tts_max_tokens", MAX_TOKENS_CEILING))
        self.streaming_interval = config.get("tts_streaming_interval", 0.1)
        self.speed = config.get("tts_speed", 1.0)
        self.seek_seconds = config.get("tts_seek_seconds", 15)
        self.max_pause = config.get("tts_max_pause_seconds", 0.2)

    def _ensure_model(self):
        if self._model is not None:
            return
        try:
            from mlx_audio.tts.utils import load_model
        except ImportError as e:
            raise RuntimeError(
                "Breeze TTS needs mlx-audio>=0.5.9 (breeze_tts module). "
                "pip install -U 'mlx-audio>=0.5.9'"
            ) from e
        print(f"Loading TTS model: {self.model_name}...", flush=True)
        self._model = load_model(self.model_name)
        if not hasattr(self._model, "generate"):
            raise RuntimeError(
                f"{self.model_name} loaded but has no generate() — "
                "mlx-audio is too old for Breeze TTS 2"
            )
        try:
            import mlx.core as mx

            mx.set_cache_limit(CACHE_LIMIT_BYTES)
        except Exception:
            pass
        print("TTS model loaded", flush=True)
        _cache_reference_encoder(self._model)
        self._ensure_voice_lock()

    def _generation_kwargs(self, text: str, voice: str | None = None,
                           streaming_interval: float | None = None,
                           *, for_lock: bool = False,
                           ref: tuple[str | None, str | None] | None = None,
                           ) -> dict | None:
        """``ref`` = (ref_audio, ref_text) captured at the start of a read, so
        a config reload mid-read cannot change the voice between pieces."""
        ref_audio, ref_text = ref if ref is not None else (self.ref_audio, self.ref_text)
        speech_text = _prepare_for_speech(text)
        if not speech_text:
            return None
        cloning = bool(ref_audio) and not for_lock
        kwargs = dict(
            text=speech_text,
            # Design/lock keeps yaml cfg_scale (4). Clone at 1.0 so CFG does
            # not double the forward pass.
            cfg_scale=1.0 if cloning else self.cfg_scale,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            repetition_penalty=self.repetition_penalty,
            max_tokens=_token_budget(
                speech_text,
                ceiling=min(self.max_tokens, MAX_TOKENS_CEILING, PIECE_TOKEN_CEILING),
            ),
            seed=self.seed,
            stream=True,
            streaming_interval=(
                self.streaming_interval if streaming_interval is None
                else streaming_interval
            ),
            # mlx-audio defaults this to "\\n" plus 600-char pieces that all
            # share one max_tokens. synthesize_stream splits instead
            # (_split_for_breeze), so each piece gets its own budget.
            split_pattern=None,
        )
        if for_lock or not ref_audio:
            kwargs["instruct"] = self.instruct
        else:
            kwargs["ref_audio"] = ref_audio
            if ref_text:
                kwargs["ref_text"] = ref_text
        # Origin chat may send OpenAI names (nova, alloy). mlx-audio hangs or
        # errors on those; keep only Breeze speaker tags (S0, S1, …).
        if voice:
            tag = str(voice).strip()
            if tag[:1].upper() == "S" and tag[1:].isdigit():
                kwargs["voice"] = "S" + tag[1:]
        return kwargs

    def _write_wav(self, path: Path, audio: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pcm = np.clip(audio * 32767.0, -32768, 32767).astype("<i2")
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(pcm.tobytes())

    def _ensure_voice_lock(self) -> None:
        """Clone a stable speaker. Design-only generation changes voice every call."""
        if self._user_supplied_ref and self.ref_audio:
            return
        if self.lock_path.exists() and self.lock_path.stat().st_size > 44:
            self.ref_audio = str(self.lock_path)
            self.ref_text = LOCK_TEXT
            return
        print(f"Creating Breeze voice lock at {self.lock_path}...", flush=True)
        kwargs = self._generation_kwargs(LOCK_TEXT, for_lock=True)
        if kwargs is None:
            return
        chunks = []
        for chunk in self._model.generate(**kwargs):
            audio_np = np.array(chunk.audio, dtype=np.float32).reshape(-1)
            if audio_np.size:
                chunks.append(audio_np)
        if not chunks:
            raise RuntimeError("Breeze voice-lock generation produced no audio")
        self._write_wav(self.lock_path, np.concatenate(chunks))
        self.ref_audio = str(self.lock_path)
        self.ref_text = LOCK_TEXT
        print("Breeze voice lock ready", flush=True)

    def synthesize_stream(self, text: str, voice: str | None = None,
                          streaming_interval: float | None = None
                          ) -> Iterator[np.ndarray]:
        """Yield mono float32 24 kHz chunks as Breeze generates them.

        After the first call, this is voice *clone* against the lock clip.
        Long text is generated piece by piece (``_split_for_breeze``) so every
        prompt stays inside Breeze's position window.
        ``voice`` is an optional Breeze speaker tag (e.g. ``S0``).
        """
        speech_text = _breeze_text(_prepare_for_speech(text))
        if not speech_text:  # empty, or only separators/bullet marks
            return
        self._ensure_model()
        self._ensure_voice_lock()
        # One voice per read: Option+S pause/resume reloads config.yaml, and a
        # reload resets ref_audio until the next read re-locks it. Without this
        # snapshot the remaining pieces would fall back to random design voices.
        ref = (self.ref_audio, self.ref_text)
        pieces = _split_for_breeze(speech_text)
        total = len(pieces)
        for i, piece in enumerate(pieces, 1):
            kwargs = self._generation_kwargs(
                piece, voice=voice, streaming_interval=streaming_interval,
                ref=ref,
            )
            if kwargs is None:
                continue
            print(
                f"[breeze] generate piece {i}/{total} chars={len(kwargs['text'])} "
                f"max_tokens={kwargs['max_tokens']} "
                f"interval={kwargs['streaming_interval']}",
                flush=True,
            )
            t0 = time.monotonic()
            n = 0
            for chunk in self._model.generate(**kwargs):
                audio_np = np.array(chunk.audio, dtype=np.float32).reshape(-1)
                if audio_np.size == 0:
                    continue
                n += 1
                now = time.monotonic()
                dur = audio_np.size / SAMPLE_RATE
                rms = float(np.sqrt(np.mean(np.square(audio_np))))
                print(
                    f"[breeze] piece {i}/{total} chunk#{n} +{dur:.2f}s "
                    f"rms={rms:.4f} wall={now-t0:.1f}s",
                    flush=True,
                )
                t0 = now
                yield audio_np

    def synthesize_to_array(self, text: str) -> np.ndarray:
        chunks = []
        for audio_np in self.synthesize_stream(text):
            if self.speed != 1.0:
                import librosa
                audio_np = librosa.effects.time_stretch(
                    audio_np, rate=self.speed
                ).astype(np.float32)
            chunks.append(audio_np)
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return _squeeze_silence(np.concatenate(chunks), max_gap_s=self.max_pause)

    def synthesize_and_play(self, text: str, stop_event=None, pause_event=None,
                            seek=None, started_event=None, detach=False):
        speech_text = _breeze_text(_prepare_for_speech(text))
        if not speech_text:
            print("No text to speak after cleanup")
            return
        print(f"Speaking: {speech_text[:100]}...")
        tape = AudioTape()
        gen_error: list = [None]
        # Generate on THIS thread (voice_api's TTS infer worker). mlx GPU
        # streams are thread-local; a side-thread producer raises
        # "There is no Stream(gpu, 0) in current thread." Playback owns
        # PortAudio, so it goes on a side thread.
        play_t = threading.Thread(
            target=_play_tape,
            args=(tape, None, gen_error, stop_event, pause_event, seek),
            kwargs={
                "started_event": started_event,
            },
            daemon=True,
        )
        play_t.start()
        try:
            for chunk in self.synthesize_stream(text):
                if stop_event is not None and stop_event.is_set():
                    break
                if chunk.size == 0:
                    continue
                if self.speed != 1.0:
                    import librosa
                    chunk = librosa.effects.time_stretch(
                        chunk, rate=self.speed
                    ).astype(np.float32)
                tape.append(chunk)
        except Exception as e:
            gen_error[0] = e
        finally:
            tape.finish()

        def wait() -> None:
            play_t.join()
            if gen_error[0] is not None and not (
                stop_event is not None and stop_event.is_set()
            ):
                raise gen_error[0]

        if detach:
            # Generation is done: hand playback back to the caller so the TTS
            # infer thread is free while the clip plays (or sits paused).
            return wait
        wait()
