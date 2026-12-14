#!/usr/bin/env bash
# One-time download of the Kokoro-82M TTS model (int8, ~92 MB) and voices (~28 MB).
# faster-whisper downloads its STT model (base.en, ~145 MB) itself on first run.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
BASE=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
for f in kokoro-v1.0.int8.onnx voices-v1.0.bin; do
  [ -f "models/$f" ] && { echo "have models/$f"; continue; }
  curl -fL --progress-bar -o "models/$f" "$BASE/$f"
done
python -c "from faster_whisper import WhisperModel; WhisperModel('base.en', device='cpu', compute_type='int8'); print('stt model ready')"
echo "models ready"
