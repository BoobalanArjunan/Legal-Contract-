# Experiments (Phase 1 status)

**No experiments have been run yet.** This file will track experiment
records once Phase 1 passes its full test suite and a real dataset is
available.

## Planned experiment tracks (not started)

1. **baseline/** — Reconstruction quality of the compact autoencoder across
   the supported latent dimensions (64 / 128 / 256 / 512).
2. **representation/** — Downstream linear-probe classification accuracy
   using frozen embeddings, as a proxy for representation quality.
3. **augmentation/** — Robustness of embeddings under simple audio
   perturbations (e.g. noise, gain, time-shift), once such augmentations
   are implemented.

## Recording convention (for future entries)

Each experiment entry in this file should link to:
- The exact `configs/*.yaml` used.
- The `experiment_metadata.json` produced by that run.
- Whether the dataset was real or synthetic (synthetic-data runs must be
  clearly labeled as implementation checks, not results).

No numeric result belongs in this file until it has actually been produced
by running the code in this repository.
