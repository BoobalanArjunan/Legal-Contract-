# Architecture (Phase 1)

## Pipeline overview

```
audio file (wav/flac/mp3)
        │
        ▼
  audio_loader.load_audio        # resample, mono, normalize
        │
        ▼
  segmentation.segment_waveform  # fixed-length clips, configurable hop
        │
        ▼
  features.compute_mel_spectrogram  # log-Mel, configurable n_fft/hop/n_mels
        │
        ▼
  AudioSegmentDataset  ──────────► DataLoader
        │
        ▼
  ConvEncoder ──► latent vector ──► ConvDecoder ──► reconstructed Mel
        │
        ▼
  evaluation.embeddings / reconstruction / classification
```

## Model

`ConvEncoder`:
- Conv2D → BatchNorm → ReLU (stem, stride 1)
- Conv2D → BatchNorm → ReLU (stem, stride 2, downsamples time/mel axes)
- N residual blocks (default 2), each: Conv-BN-ReLU-Conv-BN + skip, ReLU
- Adaptive average pooling to a single spatial location
- Linear projection to `latent_dim`

`latent_dim` is configurable to 64, 128, 256, or 512 purely by changing the
final linear layer's output size — no other architectural change is
required.

`ConvDecoder`:
- Linear projection from `latent_dim` to a small `(hidden_channels, H, W)` feature map
- ConvTranspose2D upsample + Conv2D refine
- Bilinear resize to the exact target `(n_mels, frames)` shape (since input
  clip length can vary)
- Final 1×1-padded Conv2D to output channels

`ConvAutoencoder` wraps both and returns `(reconstruction, latent)`.

## Non-goals for Phase 1

- No waveform-level decoding (vocoder). The decoder reconstructs the Mel
  representation only.
- No claim of architectural novelty — this is a standard compact
  conv/residual autoencoder used as scaffolding for later research.
- No trained checkpoints, benchmark numbers, or comparative results are
  included in this repository.

## Device handling

`neural_audio.utils.device.get_device()` selects, in order: Apple MPS →
CUDA → CPU. No module hard-codes a device; all model/tensor `.to(device)`
calls use the value returned by this function.
