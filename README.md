# Neural Audio Representation Learning

**Status: 🔬 Research in Progress — Phase 1 (foundation) complete, no
experiments run yet.**

Music-aware neural audio representations for robust and cross-cultural
music understanding.

## Research motivation

Music understanding models often overfit to the production style, culture,
and instrumentation of their training data and generalize poorly outside
it. This project aims to build and study compact neural audio
representations for music that are more robust and more portable across
musical traditions.

## Research question (working, not yet answered)

Do compact, self-supervised convolutional audio representations retain
music-relevant structure under perturbation, and does that structure
transfer across musical styles not seen during training? Phase 1 builds
the infrastructure to eventually study this question — it does **not**
answer it, and no experiments have been run yet.

## Project status

| Area | Status |
|---|---|
| Audio loading / segmentation / features | ✅ Implemented + tested |
| Dataset abstraction | ✅ Implemented + tested |
| Compact CNN autoencoder (64/128/256/512 latent dims) | ✅ Implemented + tested |
| Training loop | ✅ Implemented (not yet run on real data) |
| Evaluation scaffolding | ✅ Implemented (foundational only) |
| Real dataset | ❌ Not included — bring your own |
| Trained models / benchmarks / results | ❌ None — not run yet |
| Cross-cultural / robustness experiments | ❌ Not started |

See `research/technical-report.md` for the fuller status write-up and
`docs/experiments.md` for planned (not started) experiment tracks.

## Architecture

```
audio file → load_audio → segment_waveform → compute_mel_spectrogram
    → AudioSegmentDataset → ConvEncoder → latent vector → ConvDecoder
    → reconstructed Mel spectrogram
```

Full detail in `docs/architecture.md`. The encoder/decoder are a standard,
compact conv/residual autoencoder — **not claimed to be a novel
architecture**.

## Installation

Requires Python 3.11+.

```bash
git clone <this-repo-url>
cd neural-audio-representation-learning
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Device selection is automatic (Apple MPS → CUDA → CPU); nothing to
configure.

## Usage

### Run the tests (no external dataset needed)

```bash
pytest -v
```

### Bring your own dataset

```bash
python scripts/prepare_dataset.py --audio-dir data/raw --output data/metadata.csv
```

This only indexes audio files you already have locally — it never
downloads or scrapes anything. See `data/README.md` for the CSV schema.

### Extract features (optional caching step)

```bash
python scripts/extract_features.py --config configs/baseline.yaml --output-dir data/features
```

### Train the Phase 1 autoencoder

```bash
python scripts/train.py --config configs/baseline.yaml
```

Requires `data/metadata.csv` with at least one `train` row pointing at a
real audio file (synthetic audio is for tests only).

## Dataset requirements

- No audio is bundled with this repository.
- Supported formats: WAV, FLAC, MP3 (subject to your platform's codec
  support).
- You supply a `metadata.csv` (`audio_path,label,split`) — see
  `data/README.md`.
- The dataset loader warns if the same file appears under more than one
  split, to help catch train/test leakage.

## Reproducibility

- Global seeding via `neural_audio.utils.seed.seed_everything` (Python,
  NumPy, PyTorch).
- Every training run writes `experiment_metadata.json` with the timestamp,
  full config, device, dataset sizes, and parameter count.
- **MPS determinism is not guaranteed.** PyTorch's MPS backend does not
  currently provide deterministic kernels for all operations used here;
  treat MPS runs as seed-controlled, not bitwise-reproducible.

## Current limitations

- Phase 1 only. No advanced experiments, robustness studies, or
  cross-cultural evaluation have been implemented or run.
- The decoder reconstructs the Mel-spectrogram representation, not raw
  waveform audio.
- Evaluation utilities (`neural_audio.evaluation`) are foundational —
  a single reconstruction-error function, an embedding extractor, and a
  logistic-regression probe — not a full benchmark suite.
- No results, benchmarks, or citations are included anywhere in this
  repository. Any numbers you see from running the code yourself against
  your own data are your own measurements, not this project's findings.

## Repository layout

See the full tree in the original project brief; top-level:
`configs/`, `data/`, `src/neural_audio/` (preprocessing, datasets, models,
training, evaluation), `scripts/`, `tests/`, `notebooks/`, `experiments/`,
`results/`, `docs/`, `research/`.

## License

MIT — see `LICENSE`.
