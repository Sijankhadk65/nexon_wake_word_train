#!/usr/bin/env bash
# Fetch everything openWakeWord's training pipeline needs, into ./piper-sample-generator
# and ./data. Idempotent: each step skips if its output already exists, so it's safe to
# re-run after an interruption. Run from anywhere; it cd's to the project root.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
mkdir -p data

run() { echo "+ $*"; "$@"; }
hf_get() {  # hf_get <repo_id> <repo_type> <dest_dir> [allow_pattern]
  run uv run --no-sync python - "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo_id, repo_type, dest = sys.argv[1:4]
allow = sys.argv[4] if len(sys.argv) > 4 else None
snapshot_download(repo_id=repo_id, repo_type=repo_type, local_dir=dest,
                  allow_patterns=[allow] if allow else None)
print("downloaded", repo_id, "->", dest)
PY
}

# 1. piper-sample-generator — the synthetic-speech engine that says "hey nexon" ----------
if [ ! -d piper-sample-generator ]; then
  # Pin v2.0.0: openWakeWord's train.py imports a top-level `generate_samples.py`, which
  # later piper versions (v3+) removed when they restructured into a package.
  run git clone --depth 1 --branch v2.0.0 https://github.com/rhasspy/piper-sample-generator.git
  # generate_samples.py's Python deps (webrtcvad, piper-phonemize, setuptools<81) live in
  # this project's pyproject.toml, so `uv sync` already installed them — nothing to pip here.
  # torch 2.6+ defaults torch.load(weights_only=True); piper v2.0.0's loader predates it.
  run sed -i 's/model = torch\.load(model_path)/model = torch.load(model_path, weights_only=False)/' \
    piper-sample-generator/generate_samples.py
fi
if [ ! -f piper-sample-generator/models/en_US-libritts_r-medium.pt ]; then
  mkdir -p piper-sample-generator/models
  run curl -L --fail -o piper-sample-generator/models/en_US-libritts_r-medium.pt \
    https://github.com/rhasspy/piper-sample-generator/releases/download/v2.0.0/en_US-libritts_r-medium.pt
fi

# 2. Room impulse responses (reverb augmentation) — MIT survey, 16 kHz ------------------
if [ ! -d data/mit_rirs ] || [ -z "$(ls -A data/mit_rirs 2>/dev/null)" ]; then
  hf_get davidscripka/MIT_environmental_impulse_responses dataset data/mit_rirs_raw "16khz/*"
  mkdir -p data/mit_rirs
  run bash -c 'cp data/mit_rirs_raw/16khz/*.wav data/mit_rirs/'
fi

# 3. Precomputed negative features + FP validation set (the bulk of "not the wake word") -
FEAT=data/openwakeword_features_ACAV100M_2000_hrs_16bit.npy
VAL=data/validation_set_features.npy
[ -f "$FEAT" ] || run curl -L --fail -o "$FEAT" \
  https://huggingface.co/datasets/davidscripka/openwakeword_features/resolve/main/openwakeword_features_ACAV100M_2000_hrs_16bit.npy
[ -f "$VAL" ] || run curl -L --fail -o "$VAL" \
  https://huggingface.co/datasets/davidscripka/openwakeword_features/resolve/main/validation_set_features.npy

# 4. Background noise (mixed into clips) — FMA small, converted to 16 kHz mono wav -------
# Bounded by BACKGROUND_LIMIT so we don't convert all 8000 tracks on CPU (default 1500).
BACKGROUND_LIMIT="${BACKGROUND_LIMIT:-1500}"
if [ ! -d data/background_16k ] || [ -z "$(ls -A data/background_16k 2>/dev/null)" ]; then
  if [ ! -f data/fma_small.zip ]; then
    run curl -L --fail -o data/fma_small.zip https://os.unil.cloud.switch.ch/fma/fma_small.zip
  fi
  run bash -c 'cd data && unzip -q -o fma_small.zip -d fma_small_raw'
  mkdir -p data/background_16k
  echo "+ converting up to $BACKGROUND_LIMIT tracks to 16 kHz mono wav"
  n=0
  while IFS= read -r mp3; do
    ffmpeg -nostdin -loglevel error -y -i "$mp3" -ac 1 -ar 16000 \
      "data/background_16k/$(basename "${mp3%.mp3}").wav" || true
    n=$((n+1)); [ "$n" -ge "$BACKGROUND_LIMIT" ] && break
  done < <(find data/fma_small_raw -name '*.mp3' | sort)
  echo "  converted $n background clips"
fi

echo
echo "Setup complete. Data under $ROOT/data:"
du -sh data/* 2>/dev/null || true
