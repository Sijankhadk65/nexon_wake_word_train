# nexon-wake-training

Trains a custom **"hey nexon"** wake-word model for [openWakeWord](https://github.com/dscripka/openWakeWord),
so nexon answers to its own name instead of the `hey_jarvis` placeholder.

**This is deliberately a separate project from nexon.** Training drags in torch,
speechbrain, audiomentations, and ~10 GB of datasets that have no place in the app's
runtime. The *only* thing that crosses back is the trained file:

```
output/hey_nexon.onnx   ──►   nexon reads it via NEXON_WAKE_MODEL
```

Nothing here imports nexon, and nexon never imports this. You can delete the whole folder
once you've copied the `.onnx` out.

## What it does

openWakeWord trains a tiny classifier on top of a frozen speech-embedding model. It needs:

1. **Positive audio** — thousands of synthetic "hey nexon" clips, spoken by many voices
   ([piper-sample-generator](https://github.com/rhasspy/piper-sample-generator)).
2. **Adversarial negatives** — near-miss phrases piper also speaks, so it learns the edge.
3. **Generic negatives** — precomputed features from ~2000 hrs of unrelated audio.
4. **Augmentation** — room impulse responses (reverb) + background noise, so the model
   works in a real room rather than only on clean TTS.

## Run it

Requires [`uv`](https://docs.astral.sh/uv/), `ffmpeg`, `git`, `curl`, `unzip` (all present
on this machine). No GPU needed — `pyproject.toml` pins CPU-only torch.

```bash
cd nexon-wake-training
uv sync                    # build the isolated venv
bash scripts/setup_data.sh # clone piper + download ~10 GB of data (idempotent)
bash scripts/train.sh all  # generate -> augment -> train -> export  (hours on CPU)
```

Then in nexon:

```bash
export NEXON_WAKE_MODEL=/home/sijan/Development/nexon-wake-training/output/hey_nexon.onnx
```

Restart nexon, enable **⋯ → Hands-free**, and say *"hey nexon"*.

### Long / unattended runs

`scripts/train.sh` is resumable — each stage skips work whose output already exists — so an
interrupted run continues where it left off. For a background run:

```bash
setsid bash scripts/train.sh all > train.log 2>&1 &
tail -f train.log
```

You can also run the stages one at a time: `generate`, `augment`, `model`.

## Tuning

- **Over-triggers** (fires on the wrong words): add confusable phrases to
  `custom_negative_phrases` in `configs/hey_nexon.yaml`, or raise `NEXON_WAKE_THRESHOLD`
  in nexon. **Misses** the phrase: lower the threshold, or train with more `n_samples`.
- **Stronger model:** raise `n_samples` (30000+), `augmentation_rounds` (2), and `steps`
  (50000) in the config. Proportionally more time.
- **Faster/smaller setup:** `BACKGROUND_LIMIT=500 bash scripts/setup_data.sh` converts
  fewer background clips.

## Layout

```
configs/hey_nexon.yaml   training config (phrase, sample counts, paths, hyperparams)
scripts/setup_data.sh    fetch piper + voice model + RIRs + negatives + background
scripts/train.sh         generate | augment | model | all, then export the .onnx
piper-sample-generator/  cloned at setup (gitignored)
data/                    downloaded datasets (gitignored)
output/hey_nexon.onnx    the trained model (gitignored) — copy this into nexon's env
```
