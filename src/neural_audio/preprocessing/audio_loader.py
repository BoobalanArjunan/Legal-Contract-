"""Robust audio loading.

Loads WAV/FLAC/MP3 (subject to what the installed torchaudio/soundfile
backends support on the host platform), resamples to a configurable target
sample rate, optionally downmixes to mono, optionally peak-normalizes, and
raises clear, specific errors instead of failing silently.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".mp3"}


class AudioLoadError(RuntimeError):
    """Raised when an audio file cannot be loaded or is invalid."""


def load_audio(
    path: str | Path,
    sample_rate: int = 44100,
    mono: bool = True,
    normalize: bool = True,
) -> tuple[torch.Tensor, int]:
    """Load an audio file into a waveform tensor.

    Args:
        path: Path to a WAV, FLAC, or MP3 file.
        sample_rate: Target sample rate in Hz. The waveform is resampled to
            this rate if the source rate differs.
        mono: If True, downmix multi-channel audio to a single channel by
            averaging channels.
        normalize: If True, peak-normalize the waveform to [-1, 1]. Silent
            (all-zero) files are left as zeros rather than divided by zero.

    Returns:
        A tuple ``(waveform, sample_rate)`` where ``waveform`` has shape
        ``(channels, num_samples)`` (``channels == 1`` if ``mono=True``).

    Raises:
        AudioLoadError: If the file does not exist, has an unsupported
            extension, fails to decode, or decodes to an empty/invalid
            signal. Errors are always raised explicitly — this function
            never fails silently or returns a placeholder tensor.
    """
    path = Path(path)

    if not path.exists():
        raise AudioLoadError(f"Audio file does not exist: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise AudioLoadError(
            f"Unsupported audio extension '{path.suffix}' for {path}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    try:
        data, source_sr = sf.read(str(path), always_2d=True, dtype="float32")
    except Exception as exc:
        raise AudioLoadError(f"Failed to decode audio file {path}: {exc}") from exc

    # soundfile returns (num_samples, channels); we use (channels, num_samples).
    waveform = torch.from_numpy(np.ascontiguousarray(data.T))

    if waveform.numel() == 0:
        raise AudioLoadError(f"Decoded audio file is empty: {path}")

    if not torch.isfinite(waveform).all():
        raise AudioLoadError(f"Decoded audio contains NaN/Inf values: {path}")

    if mono and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if source_sr != sample_rate:
        resampler = torchaudio.transforms.Resample(
            orig_freq=source_sr, new_freq=sample_rate
        )
        waveform = resampler(waveform)

    if normalize:
        peak = waveform.abs().max()
        if peak > 0:
            waveform = waveform / peak
        else:
            logger.warning("Audio file is silent (all zeros): %s", path)

    return waveform, sample_rate


def get_duration_seconds(path: str | Path) -> float:
    """Return the duration of an audio file in seconds without full decode.

    Args:
        path: Path to an audio file.

    Returns:
        Duration in seconds.

    Raises:
        AudioLoadError: If metadata cannot be read.
    """
    path = Path(path)
    if not path.exists():
        raise AudioLoadError(f"Audio file does not exist: {path}")
    try:
        info = sf.info(str(path))
    except Exception as exc:
        raise AudioLoadError(f"Failed to read audio metadata for {path}: {exc}") from exc

    if info.frames <= 0 or info.samplerate <= 0:
        raise AudioLoadError(f"Invalid audio metadata for {path}")

    return info.frames / info.samplerate
