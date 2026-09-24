"""STFT and Mel-spectrogram feature extraction.

All parameters are configurable and read from the caller (typically the
YAML config) rather than hard-coded. Defaults, when not otherwise
specified, match the project brief:

    n_fft = 2048
    hop_length = 512
    n_mels = 128
"""

from __future__ import annotations

import torch
import torchaudio


def compute_stft(
    waveform: torch.Tensor,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    power: float | None = None,
) -> torch.Tensor:
    """Compute the Short-Time Fourier Transform magnitude/power spectrogram.

    Args:
        waveform: Tensor of shape ``(..., num_samples)``, e.g.
            ``(channels, num_samples)`` or ``(batch, channels, num_samples)``.
        n_fft: FFT window size.
        hop_length: Hop size between successive frames.
        win_length: Window length. Defaults to ``n_fft``.
        power: If ``None``, returns the complex STFT. If a float (e.g. 1.0
            for magnitude, 2.0 for power), returns the corresponding real
            spectrogram.

    Returns:
        If ``power is None``: complex tensor of shape ``(..., freq_bins, frames)``.
        Otherwise: real tensor of shape ``(..., freq_bins, frames)``.

    Raises:
        ValueError: For non-positive FFT/hop/window parameters.
    """
    if n_fft <= 0 or hop_length <= 0:
        raise ValueError("n_fft and hop_length must be positive")
    win_length = win_length or n_fft
    if win_length <= 0:
        raise ValueError("win_length must be positive")

    window = torch.hann_window(win_length, device=waveform.device)
    spec = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        return_complex=True,
        center=True,
    )

    if power is None:
        return spec
    return spec.abs().pow(power)


def compute_mel_spectrogram(
    waveform: torch.Tensor,
    sample_rate: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    n_mels: int = 128,
    f_min: float = 0.0,
    f_max: float | None = None,
    power: float = 2.0,
    log_epsilon: float = 1e-6,
) -> torch.Tensor:
    """Compute a log-scaled Mel spectrogram.

    Args:
        waveform: Tensor of shape ``(channels, num_samples)``.
        sample_rate: Sample rate of ``waveform`` in Hz.
        n_fft: FFT window size.
        hop_length: Hop size between frames.
        win_length: Window length. Defaults to ``n_fft``.
        n_mels: Number of Mel filterbank bins.
        f_min: Minimum frequency in Hz.
        f_max: Maximum frequency in Hz. Defaults to ``sample_rate / 2``.
        power: Power of the magnitude spectrogram (2.0 = power spectrogram).
        log_epsilon: Numerical floor added before taking the log, to avoid
            ``log(0)``.

    Returns:
        Tensor of shape ``(channels, n_mels, frames)`` containing the
        natural-log-scaled Mel spectrogram.

    Raises:
        ValueError: For invalid parameter combinations.
    """
    if n_mels <= 0:
        raise ValueError("n_mels must be positive")
    win_length = win_length or n_fft
    f_max = f_max or (sample_rate / 2.0)
    if f_min < 0 or f_max <= f_min:
        raise ValueError(f"Invalid frequency range: f_min={f_min}, f_max={f_max}")

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
        f_min=f_min,
        f_max=f_max,
        power=power,
    ).to(waveform.device)

    mel = mel_transform(waveform)
    log_mel = torch.log(mel.clamp(min=log_epsilon))
    return log_mel
