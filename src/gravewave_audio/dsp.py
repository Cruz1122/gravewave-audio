"""Deterministic DSP helpers shared by synthesis and repair."""

from __future__ import annotations

import numpy as np

from .errors import GravewaveError

DB_FLOOR = -120.0


def db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _apply_magnitude(x: np.ndarray, sample_rate: int, magnitude) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[0] == 0:
        return arr.copy()
    n = arr.shape[0]
    spec = np.fft.rfft(arr, axis=0)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    mag = np.asarray(magnitude(freqs), dtype=np.float64)
    if spec.ndim == 2:
        mag = mag[:, None]
    return np.fft.irfft(spec * mag, n=n, axis=0)


def fft_highpass(x, sample_rate: int, cutoff_hz: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth-magnitude high-pass (DC forced to zero)."""
    if cutoff_hz <= 0.0:
        return np.asarray(x, dtype=np.float64).copy()
    if order < 1:
        raise GravewaveError("filter order must be >= 1")

    def magnitude(freqs):
        ratio = freqs / float(cutoff_hz)
        return (ratio**order) / np.sqrt(1.0 + ratio ** (2 * order))

    def with_dc_zero(freqs):
        mag = magnitude(freqs)
        mag[0] = 0.0
        return mag

    return _apply_magnitude(x, sample_rate, with_dc_zero)


def fft_lowpass(x, sample_rate: int, cutoff_hz: float, order: int = 2) -> np.ndarray:
    """Zero-phase Butterworth-magnitude low-pass."""
    if order < 1:
        raise GravewaveError("filter order must be >= 1")

    def magnitude(freqs):
        ratio = freqs / float(cutoff_hz)
        return 1.0 / np.sqrt(1.0 + ratio ** (2 * order))

    return _apply_magnitude(x, sample_rate, magnitude)


def apply_fade(x, sample_rate: int, fade_in_ms: float, fade_out_ms: float) -> np.ndarray:
    """Apply raised-cosine (sin^2) fades so both boundaries land on zero."""
    arr = np.asarray(x, dtype=np.float64).copy()
    n = arr.shape[0]
    if n == 0:
        return arr
    in_len = int(round(sample_rate * float(fade_in_ms) / 1000.0))
    out_len = int(round(sample_rate * float(fade_out_ms) / 1000.0))
    if in_len > n or out_len > n or in_len + out_len > n:
        raise GravewaveError("fades are longer than the audio buffer")
    if in_len > 0:
        ramp = np.sin(0.5 * np.pi * np.arange(in_len) / float(in_len)) ** 2
        if arr.ndim == 2:
            ramp = ramp[:, None]
        arr[:in_len] *= ramp
    if out_len > 0:
        ramp = np.sin(0.5 * np.pi * np.arange(out_len) / float(out_len)) ** 2
        if arr.ndim == 2:
            ramp = ramp[:, None]
        arr[n - out_len :] *= ramp[::-1]
    return arr
