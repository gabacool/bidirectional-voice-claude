"""Who is speaking, for live translation: the voice service's side of the ``speaker-tags`` helper.

The helper (``speaker_tags/``, Swift, Core ML) is one long-lived child process, started at the first run. A run is one
live translation: its uncut 16 kHz mono s16le audio, and the sample span of every finished line. Audio is held in memory
only, by the helper, until the run is finished, closed, or idle for ``IDLE_S``.
"""

from __future__ import annotations

import base64
import binascii
import json
import queue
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
#: A helper that has not taken a command for this long hangs.
WRITE_TIMEOUT_S = 30.0


class SpeakerError(Exception):
    """A request that cannot be served; ``status`` is its HTTP status."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class _Helper:
    """One helper process. Commands go through a queue and a thread of their own: a helper that stops reading must
    not hold up a request."""

    def __init__(self, command: list[str], clock: Callable[[], float]) -> None:
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.ready = False
        self._clock = clock
        self._commands: queue.SimpleQueue[dict | None] = queue.SimpleQueue()
        self._writing_since: float | None = None
        threading.Thread(target=self._write, daemon=True, name="speaker-tags-write").start()

    def send(self, command: dict) -> None:
        self._commands.put(command)

    def hangs(self, timeout_s: float) -> bool:
        since = self._writing_since
        return since is not None and self._clock() - since > timeout_s

    def kill(self) -> None:
        self.process.kill()  # SIGKILL: a stopped process ends too

    def ended(self) -> int:
        """Its output is closed: wait for it, and let the writer go."""
        self._commands.put(None)
        return self.process.wait()

    def _write(self) -> None:
        assert self.process.stdin is not None
        while (command := self._commands.get()) is not None:
            self._writing_since = self._clock()
            try:
                self.process.stdin.write(json.dumps(command).encode() + b"\n")
                self.process.stdin.flush()
            except (OSError, ValueError):
                return  # it ended: `SpeakerTags._read` sees it too
            finally:
                self._writing_since = None


@dataclass
class _Run:
    helper: _Helper
    received: int = 0  # samples
    last_at: int = -1  # where the last push started
    touched: float = 0.0
    finishing: bool = False
    tags: list[dict] = field(default_factory=list)  # answered, not yet handed out
    handed: list[dict] = field(default_factory=list)  # in the last push's answer, which may have got lost
    asked: set[int] = field(default_factory=set)  # lines
    refined: dict[str, int] | None = None
    error: str | None = None


class SpeakerTags:
    """The helper process and its runs. Thread-safe: every request has its own thread.

    A helper that ends, does not get ready, does not take its commands or does not finish a run in time is dropped, with
    its runs; the next run starts a new one.
    """

    def __init__(self, command: list[str] | None = None, *, idle_s: float = IDLE_S,
                 start_timeout_s: float = START_TIMEOUT_S, finish_timeout_s: float = FINISH_TIMEOUT_S,
                 write_timeout_s: float = WRITE_TIMEOUT_S, clock: Callable[[], float] = time.monotonic) -> None:
        self._command = command or COMMAND
        self._idle_s = idle_s
        self._start_timeout_s = start_timeout_s
        self._finish_timeout_s = finish_timeout_s
        self._write_timeout_s = write_timeout_s
        self._clock = clock
        self._changed = threading.Condition()
        self._runs: dict[str, _Run] = {}
        self._helper: _Helper | None = None

    # -- requests ------------------------------------------------------------------ #

    def open(self) -> str:
        """Start a run (and the helper, when it is not running). Returns the run's id."""
        with self._changed:
            self._tidy()
            if len(self._runs) >= MAX_RUNS:
                raise SpeakerError(503, "too many live translations with speaker tags")
            helper = self._helper or self._start()
            self._changed.wait_for(lambda: helper.ready or self._helper is not helper, self._start_timeout_s)
            if self._helper is not helper or not helper.ready:
                self._drop(helper, "the speaker models did not load")
                raise SpeakerError(503, "the speaker models did not load")
            run_id = uuid.uuid4().hex
            self._runs[run_id] = _Run(helper, touched=self._clock())
            helper.send({"op": "open", "run": run_id})
        return run_id

    def push(self, run_id: str, body: dict) -> list[dict]:
        """The next audio and finished lines of a run; the tags answered since the last push.

        ``at`` is the stream's sample index of the first sample in ``pcm``. A push whose answer got lost can be sent
        again: its audio and lines are taken once, and the lost tags come again. A gap is refused, since every line's
        span counts from the start.
        """
        try:
            at, pcm = int(body["at"]), base64.b64decode(body["pcm"], validate=True)
            lines = [(int(line["id"]), int(line["start"]), int(line["end"])) for line in body.get("lines", [])]
        except (KeyError, TypeError, ValueError, OverflowError, binascii.Error) as exc:
            raise SpeakerError(400, f"unreadable push: {exc!r}") from exc
        if len(pcm) % 2 or at < 0:
            raise SpeakerError(400, "pcm must be whole 16-bit samples from a sample index of 0 or more")
        with self._changed:
            self._tidy()
            run = self._get(run_id)
            if at > run.received:
                raise SpeakerError(409, f"audio is missing: have {run.received} samples, got sample {at}")
            # The same start again is a repeat, or the next push of a silent stream: a tag sent twice does no harm.
            tags = (run.handed if at < run.received or at == run.last_at else []) + run.tags
            run.last_at = at
            run.handed, run.tags = tags, []
            fresh = pcm[(run.received - at) * 2:]
            run.received += len(fresh) // 2
            run.touched = self._clock()
            # Queued under the lock: two pushes of one run must reach the helper in order.
            if fresh:
                run.helper.send({"op": "audio", "run": run_id, "pcm": base64.b64encode(fresh).decode()})
            for line, start, end in lines:
                if line not in run.asked:
                    run.asked.add(line)
                    run.helper.send({"op": "line", "run": run_id, "id": line, "start": start, "end": end})
        return tags

    def finish(self, run_id: str) -> dict:
        """End a run: the tags still open, and every line's speaker from the pass over the whole recording."""
        with self._changed:
            run = self._get(run_id)
            run.finishing = True
            run.helper.send({"op": "finish", "run": run_id})
            try:
                if not self._changed.wait_for(lambda: run.refined is not None or run.error is not None,
                                              self._finish_timeout_s):
                    self._drop(run.helper, "the speaker helper did not answer")
                    raise SpeakerError(504, "the second pass took too long")
                if run.refined is None:
                    raise SpeakerError(500, run.error or "the speaker models failed")
                return {"tags": run.tags, "refined": run.refined}
            finally:
                self._runs.pop(run_id, None)

    def close(self, run_id: str) -> None:
        """Drop a run and its audio. An unknown run is already closed."""
        with self._changed:
            run = self._runs.pop(run_id, None)
            if run is not None:
                run.error = "the run was closed"  # for a `finish` still waiting
                run.helper.send({"op": "close", "run": run_id})
                self._changed.notify_all()

    def shutdown(self) -> None:
        """Stop the helper."""
        with self._changed:
            helper = self._helper
            if helper is not None:
                self._drop(helper, "the voice service is stopping")
        if helper is not None:
            helper.process.wait(timeout=5)

    # -- with the lock held -------------------------------------------------------- #

    def _get(self, run_id: str) -> _Run:
        run = self._runs.get(run_id)
        if run is None or run.finishing:
            raise SpeakerError(404, "no such run")
        if run.error is not None:
            del self._runs[run_id]
            run.helper.send({"op": "close", "run": run_id})
            raise SpeakerError(500, run.error)
        return run

    def _tidy(self) -> None:
        """Drop a helper that hangs, and the runs nobody uses any more."""
        if self._helper is not None and self._helper.hangs(self._write_timeout_s):
            self._drop(self._helper, "the speaker helper did not answer")
        now = self._clock()
        for run_id, run in list(self._runs.items()):
            if not run.finishing and now - run.touched > self._idle_s:
                del self._runs[run_id]
                run.helper.send({"op": "close", "run": run_id})

    def _start(self) -> _Helper:
        try:
            helper = _Helper(self._command, self._clock)
        except OSError as exc:
            raise SpeakerError(503, f"speaker tags are not installed: {exc}") from exc
        self._helper = helper
        threading.Thread(target=self._read, args=(helper,), daemon=True, name="speaker-tags").start()
        threading.Thread(target=self._watch, args=(helper,), daemon=True, name="speaker-tags-idle").start()
        return helper

    def _drop(self, helper: _Helper, why: str) -> None:
        """End a helper and fail its runs. The next run starts a new one."""
        helper.kill()
        if self._helper is helper:
            self._helper = None
        for run in self._runs.values():
            if run.helper is helper and run.error is None:
                run.error = why
        self._changed.notify_all()

    # -- the helper's side ----------------------------------------------------------- #

    def _read(self, helper: _Helper) -> None:
        assert helper.process.stdout is not None
        for line in helper.process.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            with self._changed:
                self._apply(helper, event)
                self._changed.notify_all()
        code = helper.ended()
        with self._changed:
            self._drop(helper, f"the speaker helper ended (exit {code})")

    def _apply(self, helper: _Helper, event: dict) -> None:
        kind = event.get("event")
        if kind == "ready":
            helper.ready = True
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

    def _watch(self, helper: _Helper) -> None:
        """Tidy without a request: an abandoned run's audio must not stay in memory."""
        while helper.process.poll() is None:
            time.sleep(min(self._idle_s, 30.0))
            with self._changed:
                self._tidy()
