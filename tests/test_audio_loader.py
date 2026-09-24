"""Tests for neural_audio.preprocessing.audio_loader.

Uses only synthetic sine-wave audio generated on the fly — no external
datasets or real audio files are required.
"""

from __future__ import annotations

import pytest
import torch

from neural_audio.preprocessing.audio_loader import AudioLoadError, get_duration_seconds, load_audio
from neural_audio.utils.synthetic_audio import write_sine_wave_file


def test_load_audio_basic_shape(tmp_path):
    path = write_sine_wave_file(tmp_path / "tone.wav", duration_seconds=2.0, sample_rate=44100)
    waveform, sr = load_audio(path, sample_rate=44100, mono=True, normalize=True)

    assert sr == 44100
    assert waveform.shape[0] == 1  # mono
    assert waveform.shape[1] == pytest.approx(2.0 * 44100, abs=2)


def test_load_audio_resamples(tmp_path):
    path = write_sine_wave_file(tmp_path / "tone.wav", duration_seconds=1.0, sample_rate=44100)
    waveform, sr = load_audio(path, sample_rate=16000, mono=True, normalize=True)

    assert sr == 16000
    assert waveform.shape[1] == pytest.approx(1.0 * 16000, abs=2)


def test_load_audio_stereo_downmix(tmp_path):
    path = write_sine_wave_file(
        tmp_path / "stereo.wav", duration_seconds=1.0, sample_rate=44100, channels=2
    )
    waveform, _ = load_audio(path, sample_rate=44100, mono=True)
    assert waveform.shape[0] == 1


def test_load_audio_normalizes_to_unit_peak(tmp_path):
    path = write_sine_wave_file(
        tmp_path / "quiet.wav", duration_seconds=1.0, sample_rate=44100, amplitude=0.1
    )
    waveform, _ = load_audio(path, sample_rate=44100, normalize=True)
    assert torch.isclose(waveform.abs().max(), torch.tensor(1.0), atol=1e-3)


def test_load_audio_missing_file_raises(tmp_path):
    with pytest.raises(AudioLoadError):
        load_audio(tmp_path / "does_not_exist.wav")


def test_load_audio_unsupported_extension_raises(tmp_path):
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not audio")
    with pytest.raises(AudioLoadError):
        load_audio(bad_file)


def test_get_duration_seconds(tmp_path):
    path = write_sine_wave_file(tmp_path / "tone.wav", duration_seconds=3.0, sample_rate=44100)
    duration = get_duration_seconds(path)
    assert duration == pytest.approx(3.0, abs=0.01)
