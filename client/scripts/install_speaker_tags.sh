#!/bin/bash
# Build the speaker-tags helper and download its two models (about 116 MB) into
# ~/.local/share/voice-api/speaker-tags, where client/speaker_tags.py starts it.
# Safe to run again. A running voice service uses the new helper from its next start.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HOME_DIR="$HOME/.local/share/voice-api/speaker-tags"
PYTHON="${PYTHON:-$ROOT/venv/bin/python}"
mkdir -p "$HOME_DIR"

"$PYTHON" - "$HOME_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download

# Pinned: the thresholds in SpeakerVoices.swift were measured on these files.
for name, repo, revision in (
    ("nemotron3", "aufklarer/Nemotron-3-Diarization-100M-CoreML-INT8", "db823d36c2230d5535a6165c932f8a5369484b7a"),
    ("wespeaker", "aufklarer/WeSpeaker-ResNet34-LM-CoreML", "b358f33f9e268a15aaf4aae0d4e747b82a8499e6"),
):
    print(snapshot_download(repo, revision=revision, local_dir=f"{sys.argv[1]}/{name}"))
PY

cd "$ROOT/speaker_tags"
swift build -c release
# A new file, then a rename: a helper that is running keeps the old one.
cp "$(swift build -c release --show-bin-path)/speaker-tags" "$HOME_DIR/speaker-tags.new"
mv "$HOME_DIR/speaker-tags.new" "$HOME_DIR/speaker-tags"
# macOS compiles the models on their first load (about 20 s): have that done now, not at the first translation.
"$HOME_DIR/speaker-tags" serve "$HOME_DIR/nemotron3" "$HOME_DIR/wespeaker" </dev/null | grep -q '"ready"'
echo "installed: $HOME_DIR/speaker-tags"
