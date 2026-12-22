"""A stand-in for the speaker-tags helper: same line protocol, no models.

A line's speaker is the value of the stream's sample at its start, so a test sees exactly which audio arrived where.
"""

import base64
import json
import os
import struct
import sys
import time

if "--fail-start" in sys.argv:
    sys.exit(3)
runs: dict[str, list[int]] = {}
lines: dict[str, dict[int, int]] = {}


def send(event: dict) -> None:
    print(json.dumps(event), flush=True)


if "--hang-first-start" in sys.argv:
    marker = sys.argv[sys.argv.index("--hang-first-start") + 1]
    if not os.path.exists(marker):
        open(marker, "w").close()
        time.sleep(600)
send({"event": "ready"})
for raw in sys.stdin:
    c = json.loads(raw)
    run = c["run"]
    if c["op"] == "open":
        runs[run], lines[run] = [], {}
    elif c["op"] == "audio":
        pcm = base64.b64decode(c["pcm"])
        runs[run] += struct.unpack(f"<{len(pcm) // 2}h", pcm)
        if 666 in runs[run]:
            os._exit(9)
        if 555 in runs[run]:
            send({"event": "failed", "run": run, "message": "no answer"})
    elif c["op"] == "line":
        lines[run][c["id"]] = c["start"]
        send({"event": "tag", "run": run, "id": c["id"], "speaker": runs[run][c["start"]]})
    elif c["op"] == "finish" and 777 in runs[run]:
        pass  # models that never answer
    elif c["op"] == "finish":
        send({"event": "refined", "run": run, "tags": {str(i): runs[run][s] + 100 for i, s in lines[run].items()}})
    elif c["op"] == "close":
        send({"event": "tag", "run": next((r for r in runs if r != run), ""), "id": 0, "speaker": -1})
        del runs[run]
