# Methodology (Phase 1)

## Scope

Phase 1 delivers the **foundation** of the research codebase: data
loading, segmentation, feature extraction, dataset abstraction, a
preliminary autoencoder, training loop, and evaluation scaffolding — all
covered by tests that run on synthetic audio. It does **not** include
trained models, benchmark comparisons, or research conclusions.

## Reproducibility

- A single seed (`configs/baseline.yaml: seed`) is propagated to Python's
  `random`, NumPy, and PyTorch via `neural_audio.utils.seed.seed_everything`.
- Every training run writes `experiment_metadata.json` alongside its
  checkpoints, recording: UTC timestamp, full resolved config, selected
  device, dataset split sizes, and model parameter count.
- **Determinism caveat**: PyTorch does not currently guarantee bitwise
  deterministic kernels on the Apple MPS backend for all operations used
  here. Seeding controls the RNG state, but exact numerical reproducibility
  across MPS runs, or between MPS and CUDA/CPU, is not claimed.

## Data policy

- No copyrighted audio is included in, downloaded by, or scraped by this
  repository.
- `scripts/prepare_dataset.py` only indexes audio files the user already
  has locally.
- Tests use programmatically generated sine waves
  (`neural_audio.utils.synthetic_audio`), never treated as research data.

## What "results" means here

Phase 1 produces no research results. Any losses/metrics that appear from
running `scripts/train.py` on synthetic or placeholder data are
implementation smoke-test values, not findings, and must not be cited as
such. Real experiments begin only after Phase 1's tests pass and a real,
properly licensed dataset is supplied (see `data/README.md`).
