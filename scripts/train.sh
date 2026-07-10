#!/usr/bin/env bash
# Run openWakeWord's three training stages for "hey nexon", then export the .onnx nexon uses.
# Usage:
#   scripts/train.sh all        # generate -> augment -> train -> export (the whole thing)
#   scripts/train.sh generate   # just synthesize the speech clips
#   scripts/train.sh augment    # just compute augmented features
#   scripts/train.sh model      # just train + export (assumes features exist)
# Long on CPU (hours). Launch under nohup/setsid for an unattended run; it's resumable —
# each stage skips work whose output already exists.
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=configs/hey_nexon.yaml
STAGE="${1:-all}"

owt() { echo; echo "=== $* ==="; }

generate() { owt "generate clips"; run_train --generate_clips; }
augment()  { owt "augment clips";  run_train --augment_clips --overwrite; }
model()    { owt "train model";    run_train --train_model; export_onnx; }
run_train() { uv run --no-sync python -m openwakeword.train --training_config "$CONFIG" "$@"; }

export_onnx() {
  owt "export onnx"
  # train.py writes hey_nexon.onnx into output/hey_nexon/; surface it at output/ for nexon.
  local src=output/hey_nexon/hey_nexon.onnx
  if [ -f "$src" ]; then
    cp "$src" output/hey_nexon.onnx
    echo "Model ready: $(pwd)/output/hey_nexon.onnx"
    echo "Point nexon at it:  export NEXON_WAKE_MODEL=$(pwd)/output/hey_nexon.onnx"
  else
    echo "WARN: expected $src not found — check the training output above." >&2
    exit 1
  fi
}

case "$STAGE" in
  all)      generate; augment; model ;;
  generate) generate ;;
  augment)  augment ;;
  model)    model ;;
  *) echo "unknown stage: $STAGE (use: all|generate|augment|model)" >&2; exit 2 ;;
esac
