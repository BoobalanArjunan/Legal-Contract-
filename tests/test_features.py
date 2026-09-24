"""Tests for segmentation and STFT/Mel feature extraction."""

from __future__ import annotations

import pytest
import torch

from neural_audio.preprocessing.features import compute_mel_spectrogram, compute_stft
from neural_audio.preprocessing.segmentation import segment_waveform


def make_waveform(seconds: float, sample_rate: int = 44100, channels: int = 1) -> torch.Tensor:
    num_samples = int(seconds * sample_rate)
    t = torch.arange(num_samples, dtype=torch.float32) / sample_rate
    tone = 0.5 * torch.sin(2 * torch.pi * 440.0 * t)
    return tone.unsqueeze(0).repeat(channels, 1)


def test_segment_waveform_non_overlapping_exact_length():
    waveform = make_waveform(10.0)
    segments = segment_waveform(waveform, sample_rate=44100, clip_duration_seconds=5.0)
    assert segments.shape == (2, 1, 5 * 44100)


def test_segment_waveform_pads_incomplete_final_segment():
    waveform = make_waveform(7.0)
    segments = segment_waveform(
        waveform, sample_rate=44100, clip_duration_seconds=5.0, pad_incomplete=True
    )
    assert segments.shape[0] == 2
    assert segments.shape[-1] == 5 * 44100


def test_segment_waveform_discards_incomplete_final_segment():
    waveform = make_waveform(7.0)
    segments = segment_waveform(
        waveform, sample_rate=44100, clip_duration_seconds=5.0, pad_incomplete=False
    )
    assert segments.shape[0] == 1


def test_segment_waveform_overlapping_hop():
    waveform = make_waveform(10.0)
    segments = segment_waveform(
        waveform,
        sample_rate=44100,
        clip_duration_seconds=5.0,
        hop_duration_seconds=2.5,
        pad_incomplete=False,
    )
    # starts at 0, 2.5, 5.0 all yield a full 5s segment within [0,10);
    # the start at 7.5 would run past the end and is discarded here.
    assert segments.shape[0] == 3


def test_segment_waveform_overlapping_hop_with_padding():
    waveform = make_waveform(10.0)
    segments = segment_waveform(
        waveform,
        sample_rate=44100,
        clip_duration_seconds=5.0,
        hop_duration_seconds=2.5,
        pad_incomplete=True,
    )
    # same 3 full segments, plus one zero-padded trailing segment starting at 7.5s.
    assert segments.shape[0] == 4


def test_segment_waveform_invalid_duration_raises():
    waveform = make_waveform(2.0)
    with pytest.raises(ValueError):
        segment_waveform(waveform, sample_rate=44100, clip_duration_seconds=0.0)


def test_compute_stft_shape():
    waveform = make_waveform(1.0)
    spec = compute_stft(waveform, n_fft=2048, hop_length=512, power=2.0)
    expected_freq_bins = 2048 // 2 + 1
    assert spec.shape[0] == 1
    assert spec.shape[1] == expected_freq_bins


def test_compute_mel_spectrogram_shape():
    waveform = make_waveform(1.0)
    mel = compute_mel_spectrogram(
        waveform, sample_rate=44100, n_fft=2048, hop_length=512, n_mels=128
    )
    assert mel.shape[0] == 1
    assert mel.shape[1] == 128


def test_compute_mel_spectrogram_is_finite():
    waveform = torch.zeros(1, 44100)  # silence -> tests safe log compression
    mel = compute_mel_spectrogram(waveform, sample_rate=44100)
    assert torch.isfinite(mel).all()


def test_compute_mel_spectrogram_invalid_freq_range_raises():
    waveform = make_waveform(1.0)
    with pytest.raises(ValueError):
        compute_mel_spectrogram(waveform, sample_rate=44100, f_min=5000, f_max=1000)
