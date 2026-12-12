#!/usr/bin/env python3
"""
Voice input client for Claude Code.
Captures microphone audio, transcribes via Parakeet ASR, and pastes result into terminal.
Supports two backends: "origin" (GPU server via WebSocket) or "local" (Apple Silicon via MLX).
"""

import asyncio
import json
import subprocess
import sys
import signal
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import sounddevice as sd
import yaml

# Final transcription is written here for Hammerspoon to paste (opt-v stop).
TRANSCRIPTION_FILE = "/tmp/parakeet_transcription.txt"

# One second of 16 kHz audio, the warm-up pass through each STT model.
STT_WARMUP_SAMPLES = 16000


class LocalTranscriber:
    """Transcribe audio locally using Qwen3-ASR (mlx-qwen3-asr) on Apple Silicon.

    Multilingual with automatic language detection — English, Mandarin Chinese
    (plus 22 Chinese dialects), and ~28 other languages — so the same recorder
    handles English and Chinese dictation with no mode switch.
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._session = None
        self._aligner = None
        self._warm = False

    def _ensure_model(self):
        """Lazy-load the model on first use."""
        if self._session is not None:
            return
        from mlx_qwen3_asr import Session
        print(f"Loading STT model: {self.model_name}...")
        self._session = Session(model=self.model_name)
        print("STT model loaded")

    def transcribe(self, audio_float32: np.ndarray, sample_rate: int) -> str:
        """Transcribe an audio buffer to text (via a temp WAV file)."""
        self._ensure_model()

        import soundfile as sf
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
            temp_path = f.name
            sf.write(temp_path, audio_float32, sample_rate)

        try:
            return self.transcribe_file(temp_path)
        finally:
            import os
            os.unlink(temp_path)

    def transcribe_file(self, audio_path: str) -> str:
        """Transcribe an audio file already on disk.

        Language is auto-detected, so English and Chinese both work without a
        mode switch. WAV takes a native fast-path (no ffmpeg needed); other
        formats — e.g. the LAN voice API's ffmpeg-decoded uploads — also work.

        An empty string means silence / no speech, so callers get {"text": ""}.
        """
        self._ensure_model()
        result = self._session.transcribe(audio_path)
        return (getattr(result, "text", "") or "").strip()

    def _get_aligner(self):
        """The one ForcedAligner this transcriber reuses (Qwen3-ForcedAligner).

        ``Session.transcribe(return_timestamps=True)`` builds a fresh
        ``ForcedAligner`` per call unless it is handed one; keeping a single
        instance means the aligner model loads once. Like the ASR model it must
        be used on the one STT inference thread (mlx streams are thread-local).
        """
        if self._aligner is None:
            from mlx_qwen3_asr import ForcedAligner
            self._aligner = ForcedAligner()
        return self._aligner

    def transcribe_file_words(self, audio_path: str) -> dict:
        """Transcribe a WAV with per-word timings (OpenAI ``verbose_json`` words).

        Returns ``{"text", "language", "duration", "words": [{"word", "start",
        "end"}]}``. Times are seconds from the start of the file; words come
        from the forced aligner (per character for Chinese; no punctuation, the
        punctuation lives only in ``text``). ``language`` is the model's own
        detection. ``duration`` is the audio length in seconds.

        If alignment raises (e.g. a language whose tokenizer is missing), the
        plain transcript is returned with ``"words": []`` and a ``"warning"``
        naming the reason, so the caller still gets the text.
        """
        self._ensure_model()
        import soundfile as sf
        duration = float(sf.info(audio_path).duration)

        warning = None
        try:
            result = self._session.transcribe(
                audio_path, return_timestamps=True,
                forced_aligner=self._get_aligner())
        except Exception as e:
            warning = f"word alignment failed: {type(e).__name__}: {e}"
            result = self._session.transcribe(audio_path)

        text = (getattr(result, "text", "") or "").strip()
        words = []
        for seg in (getattr(result, "segments", None) or []):
            words.append({
                "word": seg["text"],
                "start": round(float(seg["start"]), 3),
                "end": round(float(seg["end"]), 3),
            })
        if warning is None and text and not words:
            warning = "aligner returned no words for a non-empty transcript"
        out = {
            "text": text,
            "language": getattr(result, "language", "") or "",
            "duration": round(duration, 3),
            "words": words,
        }
        if warning is not None:
            out["warning"] = warning
        return out

    def warmup(self) -> None:
        """Load the ASR model and the aligner, and run each once.

        The aligner otherwise loads only inside the first non-empty read (35 s
        measured, download included), so a latency-sensitive caller warms it
        here first. Must run on the STT inference thread. Idempotent: after the
        first success a call returns at once.
        """
        if self._warm:
            return
        self._ensure_model()
        aligner = self._get_aligner()
        aligner._ensure_loaded()
        # One tiny pass through each model so first-use kernel setup is paid
        # here and not by the first real read. Content is irrelevant.
        silence = np.zeros(STT_WARMUP_SAMPLES, dtype=np.float32)
        self._session.transcribe(silence)
        aligner.align(silence, "hello", "English")
        self._warm = True


class VoiceClient:
    """Manages voice recording, transcription, and terminal paste."""

    def __init__(self, config_path: str = None):
        self.config = self._load_config(config_path)
        self.sample_rate = self.config.get('sample_rate', 16000)
        self.channels = 1
        self.chunk_duration = self.config.get('chunk_duration', 0.1)
        self.chunk_size = int(self.sample_rate * self.chunk_duration)
        self.backend = self.config.get('backend', 'origin')
        # Recording runs until the next Option+V; this is only a backstop for a
        # lost stop signal (e.g. a Hammerspoon reload orphaning the recorder),
        # so it must sit far above any real dictation. It was 120s, which cut
        # long dictations off mid-sentence. 0 or less disables it.
        self.max_record_seconds = self.config.get('max_record_seconds', 7200)
        self.recording = False
        self.transcription = ""

        # Backend-specific init
        if self.backend == 'origin':
            import websockets  # noqa: F401 - verify available
            origin_cfg = self.config.get('origin', {})
            self.server_url = origin_cfg.get('server_url', 'ws://localhost:8087')
            self.websocket = None
        elif self.backend == 'local':
            local_cfg = self.config.get('local', {})
            model_name = local_cfg.get('stt_model', 'Qwen/Qwen3-ASR-0.6B')
            self.local_transcriber = LocalTranscriber(model_name)
            # One dedicated inference thread. mlx (>=0.31) GPU streams are
            # thread-local, so EVERY model call — load and transcribe — must run
            # on this single thread; loading on the main thread and inferring on
            # a pool thread dies with "There is no Stream(gpu, N) in current
            # thread" and pastes nothing. Same convention as voice_api.py.
            self.infer_pool = ThreadPoolExecutor(max_workers=1,
                                                 thread_name_prefix="infer")
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def _load_config(self, config_path: str = None) -> dict:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = Path(__file__).parent / 'config.yaml'

        if Path(config_path).exists():
            with open(config_path, 'r') as f:
                return yaml.safe_load(f) or {}
        return {}

    # --- Origin backend methods ---

    async def _origin_connect(self):
        """Connect to the remote ASR server."""
        import websockets
        print(f"Connecting to {self.server_url}...")
        self.websocket = await websockets.connect(
            self.server_url,
            max_size=10*1024*1024
        )
        print("Connected to ASR server")

    async def _origin_disconnect(self):
        """Disconnect from the remote ASR server."""
        if self.websocket:
            await self.websocket.close()
            self.websocket = None

    async def _origin_record_and_transcribe(self):
        """Record audio and stream to remote ASR server."""
        self.recording = True
        self.transcription = ""
        audio_queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        chunks_sent = [0]

        def audio_callback(indata, frames, time, status):
            if status:
                print(f"Audio status: {status}", file=sys.stderr)
            if self.recording:
                # Stream ALL audio contiguously. Per-chunk energy gating drops
                # quiet speech and breaks the server's continuous-stream
                # end-of-utterance detection.
                audio_int16 = (indata[:, 0] * 32767).astype('<i2')
                loop.call_soon_threadsafe(
                    audio_queue.put_nowait, audio_int16.tobytes()
                )
                chunks_sent[0] += 1
                if chunks_sent[0] % 10 == 0:
                    print(f"\r[Audio chunks sent: {chunks_sent[0]}]", end='', flush=True)

        stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype='float32',
            blocksize=self.chunk_size,
            callback=audio_callback
        )

        receive_task = asyncio.create_task(self._origin_receive_transcriptions())

        try:
            with stream:
                print("Recording... (press Ctrl+C or send SIGUSR1 to stop)")
                start = loop.time()
                while self.recording:
                    if (self.max_record_seconds > 0
                            and loop.time() - start > self.max_record_seconds):
                        print(f"\n[Max record time {self.max_record_seconds}s reached - stopping]")
                        break
                    try:
                        audio_data = await asyncio.wait_for(
                            audio_queue.get(), timeout=0.5
                        )
                        await self.websocket.send(audio_data)
                    except asyncio.TimeoutError:
                        continue
        finally:
            self.recording = False

        print(f"\n[Finalizing... sent {chunks_sent[0]} chunks total]")
        await self.websocket.send(json.dumps({"command": "finalize"}))

        print("[Waiting for transcription...]")
        try:
            for _ in range(20):
                await asyncio.sleep(0.1)
                if self.transcription:
                    break
        finally:
            receive_task.cancel()
            try:
                await receive_task
            except asyncio.CancelledError:
                pass

        print()
        return self.transcription

    async def _origin_receive_transcriptions(self):
        """Receive transcriptions from the remote server."""
        try:
            async for message in self.websocket:
                data = json.loads(message)
                if data.get('type') == 'transcription':
                    text = data.get('text', '')
                    is_final = data.get('is_final', False)
                    if text:
                        self.transcription = text
                        print(f"\rTranscription: {text}", end='', flush=True)
                    if is_final:
                        print()
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"\nError receiving transcription: {e}", file=sys.stderr)

    # --- Local backend methods ---

    async def _local_record_and_transcribe(self):
        """Record audio locally and transcribe via Qwen3-ASR."""
        self.recording = True
        audio_buffer = []
        loop = asyncio.get_running_loop()
        chunks_captured = [0]

        def audio_callback(indata, frames, time, status):
            if status:
                print(f"Audio status: {status}", file=sys.stderr)
            if self.recording:
                # Capture ALL audio contiguously. Do NOT gate per-chunk by energy —
                # that drops quiet consonants/word boundaries and splices
                # non-adjacent audio together, which wrecks recognition. Silence
                # is handled once, on the whole buffer, after recording stops.
                loop.call_soon_threadsafe(
                    audio_buffer.append, indata[:, 0].copy()
                )
                chunks_captured[0] += 1
                if chunks_captured[0] % 10 == 0:
                    print(f"\r[Audio chunks captured: {chunks_captured[0]}]", end='', flush=True)

        stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype='float32',
            blocksize=self.chunk_size,
            callback=audio_callback
        )

        try:
            with stream:
                print("Recording... (press Ctrl+C or send SIGUSR1 to stop)")
                start = loop.time()
                while self.recording:
                    await asyncio.sleep(0.1)
                    if (self.max_record_seconds > 0
                            and loop.time() - start > self.max_record_seconds):
                        print(f"\n[Max record time {self.max_record_seconds}s reached - stopping]")
                        break
        finally:
            self.recording = False

        if not audio_buffer:
            print("\n[No audio captured]")
            return ""

        audio_float32 = np.concatenate(audio_buffer)

        # Anti-hallucination guard: Parakeet invents text on pure silence.
        # Check energy over the WHOLE recording (not per-chunk) so real speech
        # with quiet passages is preserved.
        overall_rms = float(np.sqrt(np.mean(audio_float32 ** 2)))
        if overall_rms < 0.003:
            print(f"\n[Silence detected (RMS {overall_rms:.4f}) - nothing to transcribe]")
            return ""

        print(f"\n[Transcribing {chunks_captured[0]} chunks locally...]")

        # On the dedicated inference thread — the same one that loaded the model
        # (see __init__) — so mlx's thread-local GPU stream is available here.
        transcription = await loop.run_in_executor(
            self.infer_pool, self.local_transcriber.transcribe,
            audio_float32, self.sample_rate
        )

        if transcription:
            print(f"Transcription: {transcription}")
        return transcription

    # --- Public API ---

    async def warm_model(self):
        """Preload the STT model so transcription is fast after stop.

        Runs ON the inference thread, never the caller's: mlx binds the model's
        GPU stream to whichever thread loads it (see __init__).
        """
        if self.backend != 'local':
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self.infer_pool,
                                   self.local_transcriber._ensure_model)

    def close(self):
        """Release the inference thread (no-op for the origin backend)."""
        pool = getattr(self, 'infer_pool', None)
        if pool is not None:
            pool.shutdown(wait=False)

    async def connect(self):
        """Connect to backend (only needed for origin)."""
        if self.backend == 'origin':
            await self._origin_connect()

    async def disconnect(self):
        """Disconnect from backend (only needed for origin)."""
        if self.backend == 'origin':
            await self._origin_disconnect()

    async def record_and_transcribe(self):
        """Record audio and transcribe using configured backend."""
        if self.backend == 'origin':
            return await self._origin_record_and_transcribe()
        else:
            return await self._local_record_and_transcribe()

    def stop_recording(self, signum=None, frame=None):
        """Stop recording (signal handler)."""
        self.recording = False

    @staticmethod
    def write_transcription(text: str):
        """Write the transcription to a temp file for Hammerspoon to paste.

        We intentionally do NOT touch the clipboard — Hammerspoon pastes via a
        save/restore so the user's existing clipboard is preserved.
        """
        with open(TRANSCRIPTION_FILE, 'w') as f:
            f.write(text or "")
        if text:
            print(f"Transcription written: {text}")


async def main():
    """Main entry point for voice client."""
    import argparse
    parser = argparse.ArgumentParser(description="Voice input client")
    parser.add_argument("--config", help="Path to config.yaml")
    parser.add_argument("--server", help="Override server URL (origin backend)")
    parser.add_argument("--backend", choices=["origin", "local"], help="Override backend")
    parser.add_argument("--no-paste", action="store_true", help="Don't paste, just print")
    args = parser.parse_args()

    # Set signal handlers early — before model loading which can take time.
    # SIGUSR1 with default handler terminates the process, so we must
    # install our own handler before any slow init.
    stop_flag = [False]

    def early_stop(signum, frame):
        stop_flag[0] = True

    signal.signal(signal.SIGINT, early_stop)
    signal.signal(signal.SIGUSR1, early_stop)

    client = VoiceClient(config_path=args.config)
    if args.backend:
        client.backend = args.backend
    if args.server and client.backend == 'origin':
        client.server_url = args.server

    print(f"Backend: {client.backend}")

    # Clear any stale transcription so a silent/failed run won't re-paste old text
    try:
        open(TRANSCRIPTION_FILE, 'w').close()
    except OSError:
        pass

    # Now that client exists, point signal handlers at it
    signal.signal(signal.SIGINT, client.stop_recording)
    signal.signal(signal.SIGUSR1, client.stop_recording)

    try:
        # If stop was requested during init, exit cleanly
        if stop_flag[0]:
            print("Stop requested during startup")
            return

        # Load model before recording so transcription is fast after stop
        await client.warm_model()

        if stop_flag[0]:
            print("Stop requested during model load")
            return

        await client.connect()
        transcription = await client.record_and_transcribe()

        if transcription and not args.no_paste:
            client.write_transcription(transcription)
        elif transcription:
            print(f"Transcription: {transcription}")

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    finally:
        await client.disconnect()
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
