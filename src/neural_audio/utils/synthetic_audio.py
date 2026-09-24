"""Synthetic sine-wave audio generation for tests and smoke checks.

This module exists so the repository can be exercised end-to-end (loading,
segmentation, feature extraction, model forward passes) without downloading
or including any real/copyrighted audio. Synthetic sine waves are NOT
research data and must never be used to produce or report research results.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def generate_sine_wave(
    duration_seconds: float = 3.0,
    sample_rate: int = 44100,
    frequency_hz: float = 440.0,
    amplitude: float = 0.5,
    channels: int = 1,
) -> np.ndarray:
    """Generate a sine-wave waveform.

    Args:
        duration_seconds: Length of the signal in seconds.
        sample_rate: Sample rate in Hz.
        frequency_hz: Sine frequency in Hz.
        amplitude: Peak amplitude in [0, 1].
        channels: Number of channels (1 = mono, 2 = stereo).

    Returns:
        A float32 numpy array of shape ``(num_samples,)`` for mono or
        ``(num_samples, channels)`` for multi-channel audio.
    """
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if channels < 1:
        raise ValueError("channels must be >= 1")

    num_samples = int(round(duration_seconds * sample_rate))
    t = np.arange(num_samples, dtype=np.float32) / sample_rate
    tone = (amplitude * np.sin(2 * np.pi * frequency_hz * t)).astype(np.float32)

    if channels == 1:
        return tone
    return np.tile(tone[:, None], (1, channels))


def write_sine_wave_file(
    path: str | Path,
    duration_seconds: float = 3.0,
    sample_rate: int = 44100,
    frequency_hz: float = 440.0,
    amplitude: float = 0.5,
    channels: int = 1,
) -> Path:
    """Generate a sine wave and write it to a WAV file.

    Args:
        path: Output file path (parent directories are created as needed).
        duration_seconds: Length of the signal in seconds.
        sample_rate: Sample rate in Hz.
        frequency_hz: Sine frequency in Hz.
        amplitude: Peak amplitude in [0, 1].
        channels: Number of channels.

    Returns:
        The output path as a ``Path``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    waveform = generate_sine_wave(
        duration_seconds=duration_seconds,
        sample_rate=sample_rate,
        frequency_hz=frequency_hz,
        amplitude=amplitude,
        channels=channels,
    )
    sf.write(str(path), waveform, sample_rate)
    return path
