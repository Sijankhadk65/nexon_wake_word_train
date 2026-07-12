#!/usr/bin/env bash
# Run openWakeWord's three training stages for "hey nexon", then export the .onnx nexon uses.
# Usage:
#   scripts/train.sh all        # generate -> augment -> train -> export (the whole thing)
#   scripts/train.sh generate   # just synthesize the speech clips
#   scripts/train.sh augment    # just compute augmented features
#   scripts/train.sh model      # just train + export (assumes features exist)
# Hours, even on a GPU (feature computation is CPU-bound via onnxruntime). Launch under
# nohup/setsid for an unattended run; it's resumable — each stage skips work whose output
# already exists. NOTE: that skip is by existence, not count — after raising n_samples you
# must delete output/{positive,negative}_{train,test} or you'll silently reuse the old clips.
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
  # train.py writes <output_dir>/<model_name>.onnx — i.e. flat in output/, no subdirectory.
  local out=output/hey_nexon.onnx
  if [ -f "$out" ]; then
    echo "Model ready: $(pwd)/$out"
    echo "Point nexon at it:  export NEXON_WAKE_MODEL=$(pwd)/$out"
  else
    echo "WARN: expected $out not found — check the training output above." >&2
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
