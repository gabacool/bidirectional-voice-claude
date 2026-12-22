"""Who is speaking, for live translation: the voice service's side of the ``speaker-tags`` helper.

The helper (``speaker_tags/``, Swift, Core ML) is one long-lived child process, started at the first run. A run is one
live translation: its uncut 16 kHz mono s16le audio, and the sample span of every finished line. Audio is held in memory
only, by the helper, until the run is finished, closed, or idle for ``IDLE_S``.
"""

from __future__ import annotations

import base64
import binascii
import json
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

HOME = Path.home() / ".local/share/voice-api/speaker-tags"
#: The helper's command as ``scripts/install_speaker_tags.sh`` installs it.
COMMAND = [str(HOME / "speaker-tags"), "serve", str(HOME / "nemotron3"), str(HOME / "wespeaker")]
#: A run nobody has pushed to for this long is closed, and its audio dropped.
IDLE_S = 120.0
MAX_RUNS = 4
#: Loading the models takes about a second; the first start after an install compiles them.
START_TIMEOUT_S = 90.0
#: The second pass takes about ten seconds per hour of audio.
FINISH_TIMEOUT_S = 300.0


class SpeakerError(Exception):
    """A request that cannot be served; ``status`` is its HTTP status."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class _Run:
    received: int = 0  # samples
    touched: float = 0.0
    finishing: bool = False
    tags: list[dict] = field(default_factory=list)  # answered, not yet handed out
    refined: dict[str, int] | None = None
    error: str | None = None


class SpeakerTags:
    """The helper process and its runs. Thread-safe: every request has its own thread."""

    def __init__(self, command: list[str] | None = None, *, idle_s: float = IDLE_S,
                 start_timeout_s: float = START_TIMEOUT_S, finish_timeout_s: float = FINISH_TIMEOUT_S,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._command = command or COMMAND
        self._idle_s = idle_s
        self._start_timeout_s = start_timeout_s
        self._finish_timeout_s = finish_timeout_s
        self._clock = clock
        self._changed = threading.Condition()
        self._writing = threading.Lock()
        self._runs: dict[str, _Run] = {}
        self._process: subprocess.Popen | None = None
        self._ready = False

    # -- requests ------------------------------------------------------------------ #

    def open(self) -> str:
        """Start a run (and the helper, when it is not running). Returns the run's id."""
        with self._changed:
            self._drop_idle()
            if len(self._runs) >= MAX_RUNS:
                raise SpeakerError(503, "too many live translations with speaker tags")
            process = self._start()
            waited = self._changed.wait_for(lambda: self._ready or self._process is not process, self._start_timeout_s)
            if not waited or self._process is not process:
                raise SpeakerError(503, "the speaker models did not load")
            run_id = uuid.uuid4().hex
            self._runs[run_id] = _Run(touched=self._clock())
        self._send({"op": "open", "run": run_id})
        return run_id

    def push(self, run_id: str, body: dict) -> list[dict]:
        """The next audio and finished lines of a run; the tags answered since the last push.

        ``at`` is the stream's sample index of the first sample in ``pcm``. Samples received before are skipped, so a
        push whose answer got lost can be sent again; a gap is refused, since every line's span counts from the start.
        """
        try:
            at, pcm = int(body["at"]), base64.b64decode(body["pcm"], validate=True)
            lines = [(int(line["id"]), int(line["start"]), int(line["end"])) for line in body.get("lines", [])]
        except (KeyError, TypeError, ValueError, binascii.Error) as exc:
            raise SpeakerError(400, f"unreadable push: {exc!r}") from exc
        if len(pcm) % 2 or at < 0:
            raise SpeakerError(400, "pcm must be whole 16-bit samples from a sample index of 0 or more")
        with self._changed:
            run = self._get(run_id)
            if at > run.received:
                raise SpeakerError(409, f"audio is missing: have {run.received} samples, got sample {at}")
            fresh = pcm[(run.received - at) * 2:]
            run.received += len(fresh) // 2
            run.touched = self._clock()
            tags, run.tags = run.tags, []
            # Written under the lock: two pushes of one run must reach the helper in order.
            if fresh:
                self._send({"op": "audio", "run": run_id, "pcm": base64.b64encode(fresh).decode()})
            for line, start, end in lines:
                self._send({"op": "line", "run": run_id, "id": line, "start": start, "end": end})
        return tags

    def finish(self, run_id: str) -> dict:
        """End a run: the tags still open, and every line's speaker from the pass over the whole recording."""
        with self._changed:
            run = self._get(run_id)
            run.finishing = True
            self._send({"op": "finish", "run": run_id})
            try:
                if not self._changed.wait_for(lambda: run.refined is not None or run.error is not None,
                                              self._finish_timeout_s):
                    raise SpeakerError(504, "the second pass took too long")
                if run.refined is None:
                    raise SpeakerError(500, run.error or "the speaker models failed")
                return {"tags": run.tags, "refined": run.refined}
            finally:
                self._runs.pop(run_id, None)

    def close(self, run_id: str) -> None:
        """Drop a run and its audio. An unknown run is already closed."""
        with self._changed:
            if self._runs.pop(run_id, None) is not None:
                self._send({"op": "close", "run": run_id})

    def shutdown(self) -> None:
        """Stop the helper."""
        with self._changed:
            process, self._process = self._process, None
        if process is not None:
            process.terminate()
            process.wait(timeout=5)

    # -- with the lock held -------------------------------------------------------- #

    def _get(self, run_id: str) -> _Run:
        run = self._runs.get(run_id)
        if run is None or run.finishing:
            raise SpeakerError(404, "no such run")
        if run.error is not None:
            del self._runs[run_id]
            self._send({"op": "close", "run": run_id})
            raise SpeakerError(500, run.error)
        return run

    def _drop_idle(self) -> None:
        now = self._clock()
        for run_id, run in list(self._runs.items()):
            if not run.finishing and now - run.touched > self._idle_s:
                del self._runs[run_id]
                self._send({"op": "close", "run": run_id})

    def _start(self) -> subprocess.Popen:
        if self._process is not None:
            return self._process
        self._ready = False
        try:
            process = subprocess.Popen(self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        except OSError as exc:
            raise SpeakerError(503, f"speaker tags are not installed: {exc}") from exc
        self._process = process
        threading.Thread(target=self._read, args=(process,), daemon=True, name="speaker-tags").start()
        threading.Thread(target=self._reap, args=(process,), daemon=True, name="speaker-tags-idle").start()
        return process

    # -- the helper's side ----------------------------------------------------------- #

    def _send(self, command: dict) -> None:
        process = self._process
        if process is None or process.stdin is None:
            return  # it ended: `_read` has failed the runs
        with self._writing:
            try:
                process.stdin.write(json.dumps(command).encode() + b"\n")
                process.stdin.flush()
            except (OSError, ValueError):
                pass  # it ended: `_read` sees it too

    def _read(self, process: subprocess.Popen) -> None:
        assert process.stdout is not None
        for line in process.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            with self._changed:
                self._apply(event)
                self._changed.notify_all()
        code = process.wait()
        with self._changed:
            if self._process is process:
                self._process = None
                self._ready = False
            for run in self._runs.values():
                run.error = f"the speaker helper ended (exit {code})"
            self._changed.notify_all()

    def _apply(self, event: dict) -> None:
        kind = event.get("event")
        if kind == "ready":
            self._ready = True
            return
        run = self._runs.get(event.get("run", ""))
        if run is None:
            return
        if kind == "tag":
            run.tags.append({"id": event["id"], "speaker": event["speaker"]})
        elif kind == "refined":
            run.refined = event["tags"]
        elif kind == "failed":
            run.error = event.get("message") or "the speaker models failed"

    def _reap(self, process: subprocess.Popen) -> None:
        """Drop abandoned runs even when no new run is opened: their audio must not stay in memory."""
        while process.poll() is None:
            time.sleep(min(self._idle_s, 30.0))
            with self._changed:
                self._drop_idle()
