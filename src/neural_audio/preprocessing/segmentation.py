"""Fixed-length audio segmentation.

Splits a waveform into fixed-length clips, with configurable overlap
(via hop duration) and configurable handling of the final, incomplete
segment (pad with zeros, or discard).

Behavior:
    - Segments are extracted starting at sample 0, advancing by
      ``hop_duration_seconds * sample_rate`` samples each step.
    - ``hop_duration_seconds == clip_duration_seconds`` (the default)
      produces non-overlapping segments.
    - ``hop_duration_seconds < clip_duration_seconds`` produces overlapping
      segments.
    - If the final segment would run past the end of the waveform:
        * ``pad_incomplete=True`` (default): the segment is zero-padded on
          the right to the full clip length and included.
        * ``pad_incomplete=False``: the segment is discarded.
    - A waveform shorter than one full clip is, depending on
      ``pad_incomplete``, either zero-padded into a single segment or
      returns zero segments.
"""

from __future__ import annotations

import torch


def segment_waveform(
    waveform: torch.Tensor,
    sample_rate: int,
    clip_duration_seconds: float = 5.0,
    hop_duration_seconds: float | None = None,
    pad_incomplete: bool = True,
) -> torch.Tensor:
    """Segment a waveform into fixed-length clips.

    Args:
        waveform: Tensor of shape ``(channels, num_samples)``.
        sample_rate: Sample rate of ``waveform`` in Hz.
        clip_duration_seconds: Length of each segment in seconds.
        hop_duration_seconds: Step between segment starts, in seconds.
            Defaults to ``clip_duration_seconds`` (non-overlapping).
        pad_incomplete: Whether to zero-pad a trailing short segment
            (True) or discard it (False).

    Returns:
        Tensor of shape ``(num_segments, channels, clip_length_samples)``.
        ``num_segments`` may be zero if the waveform is shorter than one
        clip and ``pad_incomplete=False``.

    Raises:
        ValueError: For non-positive durations or malformed input shape.
    """
    if waveform.dim() != 2:
        raise ValueError(
            f"Expected waveform of shape (channels, num_samples), got {tuple(waveform.shape)}"
        )
    if clip_duration_seconds <= 0:
        raise ValueError("clip_duration_seconds must be positive")

    hop_duration_seconds = hop_duration_seconds or clip_duration_seconds
    if hop_duration_seconds <= 0:
        raise ValueError("hop_duration_seconds must be positive")

    channels, num_samples = waveform.shape
    clip_length = int(round(clip_duration_seconds * sample_rate))
    hop_length = int(round(hop_duration_seconds * sample_rate))

    if clip_length <= 0 or hop_length <= 0:
        raise ValueError("Resulting clip/hop length in samples must be positive")

    segments: list[torch.Tensor] = []
    start = 0
    while start < num_samples:
        end = start + clip_length
        if end <= num_samples:
            segments.append(waveform[:, start:end])
        else:
            remainder = waveform[:, start:num_samples]
            if pad_incomplete and remainder.shape[1] > 0:
                pad_amount = clip_length - remainder.shape[1]
                padded = torch.nn.functional.pad(remainder, (0, pad_amount))
                segments.append(padded)
            break
        start += hop_length

    if not segments:
        return torch.empty((0, channels, clip_length), dtype=waveform.dtype)

    return torch.stack(segments, dim=0)
