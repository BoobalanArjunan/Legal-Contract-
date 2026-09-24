# Data Directory

This directory intentionally contains **no audio files**. This repository
does not download, scrape, or ship copyrighted music.

## Expected layout (user-supplied)

```
data/
├── README.md            (this file)
├── metadata.csv          (you create this — see below)
└── raw/                  (you place your own audio files here; gitignored)
```

## `metadata.csv` schema

The dataset loader (`neural_audio.datasets.audio_dataset`) expects a CSV with
at minimum these columns:

| column       | description                                              |
|--------------|-----------------------------------------------------------|
| `audio_path` | Path to an audio file (WAV/FLAC/MP3), absolute or relative to the repo root |
| `label`      | Optional class label (leave blank for unlabeled/self-supervised use) |
| `split`      | One of `train`, `val`, `test`                              |

Example:

```csv
audio_path,label,split
data/raw/track_001.wav,genre_a,train
data/raw/track_002.wav,genre_b,train
data/raw/track_003.wav,genre_a,val
data/raw/track_004.wav,genre_b,test
```

## Synthetic data for development

You do not need a real dataset to run the tests or exercise the pipeline.
`neural_audio.utils.synthetic_audio` generates sine-wave WAV files on the
fly for tests and quick smoke checks. Synthetic data is for **code
verification only** and must never be treated as, or reported as, research
data.

## Bringing your own data

1. Place your own, properly licensed audio files under `data/raw/`.
2. Build a `metadata.csv` (see `scripts/prepare_dataset.py` for a helper that
   scans a directory and writes train/val/test splits).
3. Point `configs/baseline.yaml -> data.metadata_csv` at your CSV.
