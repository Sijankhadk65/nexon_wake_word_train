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

# openWakeWord's melspectrogram/embedding ONNX models aren't shipped in the wheel — they're
# downloaded on first use into site-packages/openwakeword/resources/models/. That means they
# vanish whenever the venv is rebuilt, and the feature stage then dies with a bare
# NO_SUCHFILE. Fetch them if they're missing; it's a no-op once they're there.
ensure_base_models() {
  uv run --no-sync python - <<'PY'
import os.path
import openwakeword, openwakeword.utils

models = os.path.join(os.path.dirname(openwakeword.__file__), "resources", "models")
if not os.path.exists(os.path.join(models, "melspectrogram.onnx")):
    print("=== fetching openwakeword base models ===")
    openwakeword.utils.download_models()
PY
}

generate() { owt "generate clips"; run_train --generate_clips; }
augment()  { owt "augment clips";  ensure_base_models; run_train --augment_clips --overwrite; }
model()    { owt "train model";    ensure_base_models; run_train --train_model; export_onnx; }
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
