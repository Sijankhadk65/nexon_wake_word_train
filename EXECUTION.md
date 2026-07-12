# Execution procedure — training the "hey nexon" model

Step-by-step runbook for producing `output/hey_nexon.onnx` from a fresh clone. For what
the pipeline does and how to tune it, see [README.md](README.md).

The project is configured for **GPU by default** (CUDA torch). It runs unmodified on:

| Environment            | Works? | Notes                                                        |
|------------------------|--------|--------------------------------------------------------------|
| **Linux + NVIDIA GPU** | ✅ best | Clone, `uv sync`, run. GPU is ~10–50× faster than CPU.       |
| Linux, CPU-only        | ✅      | Works, just slow (hours). Optionally pin CPU torch (below).   |
| Windows (native)       | ❌      | `piper-phonemize` has no Windows wheel — use WSL2 instead.    |
| Windows + WSL2         | ✅      | Same as Linux GPU; NVIDIA's CUDA-on-WSL exposes the GPU.      |

---

## 1. Prerequisites

Install these once (all present on most dev machines):

```bash
sudo apt update && sudo apt install -y git curl unzip ffmpeg build-essential python3-dev
```

Install [`uv`](https://docs.astral.sh/uv/) if you don't have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

For GPU: an **NVIDIA driver recent enough for torch 2.13 (CUDA 13)** must be installed
(`nvidia-smi` should print your GPU). The Windows driver is what matters for WSL2 — do not
install a driver inside WSL.

Disk: budget **~35 GB** peak (a 17 GB negatives file + 7.7 GB background download, plus
generated clips/features). You can reclaim ~15 GB after step 3.

## 2. Clone and build the environment

```bash
git clone git@github.com:Sijankhadk65/nexon_wake_word_train.git
cd nexon_wake_word_train
uv sync
```

**Verify the GPU is visible** (skip if training on CPU):

```bash
uv run --no-sync python -c "import torch; print('GPU:', torch.cuda.is_available())"
# expected:  GPU: True
```

If it prints `False`, see [Troubleshooting](#troubleshooting).

## 3. Download the data

```bash
bash scripts/setup_data.sh
```

Clones piper-sample-generator (v2.0.0) + its voice model, and downloads the RIRs,
precomputed negative features, FP-validation set, and FMA background noise. **Idempotent** —
safe to re-run if it's interrupted; each step skips work already done.

Reclaim space afterwards (optional):

```bash
rm -rf data/fma_small.zip data/fma_small_raw
```

## 4. Train

```bash
bash scripts/train.sh all
```

Runs the three stages in order — **generate** synthetic speech → **augment** + compute
features → **train** + export. Resumable: each stage skips work whose output already exists.

Run the stages individually if you prefer: `bash scripts/train.sh generate | augment | model`.

> **If you change `n_samples` in the config, delete the old clips first.** The generate stage
> skips when clips already exist, so it will happily leave a smaller previous run's clips in
> place and you'll train on the old dataset without noticing:
>
> ```bash
> rm -rf output/positive_train output/positive_test output/negative_train output/negative_test
> ```

### Unattended / long runs

```bash
setsid bash scripts/train.sh all > train.log 2>&1 &
tail -f train.log
```

## 5. Result → use it in nexon

The model lands at:

```
output/hey_nexon.onnx
```

Point nexon at it and restart, then enable **⋯ → Hands-free** and say *"hey nexon"*:

```bash
export NEXON_WAKE_MODEL=/absolute/path/to/nexon_wake_word_train/output/hey_nexon.onnx
```

If nexon runs on a different machine, copy `hey_nexon.onnx` over first. (From Windows/WSL2,
the file is at `\\wsl$\Ubuntu\home\<user>\nexon_wake_word_train\output\`.)

---

## Troubleshooting

**`GPU: False`** — the NVIDIA driver is too old for torch 2.13's CUDA 13. Either update the
driver, or pin an older CUDA build: uncomment the index block in `pyproject.toml`, set the
URL to match your driver (e.g. `https://download.pytorch.org/whl/cu124` for CUDA 12.4), then:

```bash
uv lock && uv sync
```

**Force CPU instead of GPU** — uncomment the same block with the `.../whl/cpu` URL, then
`uv lock && uv sync`.

**Out of disk mid-download** — `setup_data.sh` is idempotent; free space and re-run it.

**Over/under-triggering after deployment** — tune `NEXON_WAKE_THRESHOLD` in nexon, or add
confusable phrases to `custom_negative_phrases` in `configs/hey_nexon.yaml` and retrain.
See [README.md](README.md#tuning).
