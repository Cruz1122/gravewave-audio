"""Deterministic, descriptive signal metrics (not a quality score)."""

from __future__ import annotations

import math

import numpy as np

from .io import AudioData

CLIP_THRESHOLD = 0.999
DB_FLOOR = -120.0
TRANSIENT_WINDOW_SECONDS = 0.005
TRANSIENT_HOP_SECONDS = 0.001
TRANSIENT_RISE_DB = 6.0
TRANSIENT_MERGE_SECONDS = 0.025

# Contiguous, non-overlapping bands; the last band runs to Nyquist.
BANDS = (
    ("sub_20_60", 20.0, 60.0),
    ("low_60_250", 60.0, 250.0),
    ("mid_250_2000", 250.0, 2000.0),
    ("high_2000_8000", 2000.0, 8000.0),
    ("air_8000_nyquist", 8000.0, None),
)


def linear_to_db(amplitude: float) -> float:
    if amplitude <= 0.0:
        return DB_FLOOR
    return max(DB_FLOOR, 20.0 * math.log10(amplitude))


def power_to_db(mean_square: float) -> float:
    if mean_square <= 0.0:
        return DB_FLOOR
    return max(DB_FLOOR, 10.0 * math.log10(mean_square))


def count_clipped_samples(samples) -> int:
    arr = np.asarray(samples, dtype=np.float64)
    return int(np.count_nonzero(np.abs(arr) >= CLIP_THRESHOLD))


def count_clip_events(samples) -> int:
    """Count contiguous runs of clipped values in the sample stream."""
    arr = np.asarray(samples, dtype=np.float64)
    mask = (np.abs(arr) >= CLIP_THRESHOLD).reshape(-1)
    if mask.size == 0:
        return 0
    starts = mask & ~np.concatenate(([False], mask[:-1]))
    return int(np.count_nonzero(starts))


def band_energy_dbfs(samples, sample_rate: int) -> dict:
    """Band RMS in dBFS (re full scale), via Parseval on the whole signal."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n, channels = arr.shape
    result = {name: DB_FLOOR for name, _lo, _hi in BANDS}
    if n == 0:
        return result
    nyquist = sample_rate / 2.0
    spec = np.fft.rfft(arr, axis=0)
    power = (spec.real**2 + spec.imag**2).sum(axis=1)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    weights = np.full(freqs.shape, 2.0)
    weights[0] = 1.0
    if n % 2 == 0:
        weights[-1] = 1.0
    weighted = power * weights
    denom = float(n) * float(n) * float(channels)
    for name, lo, hi in BANDS:
        if lo > nyquist:
            continue
        if hi is None or hi >= nyquist:
            mask = (freqs >= lo) & (freqs <= nyquist)
        else:
            mask = (freqs >= lo) & (freqs < hi)
        band_power = float(weighted[mask].sum())
        result[name] = power_to_db(band_power / denom)
    return result


def detect_transients(mono, sample_rate: int) -> dict:
    """Detect attack onsets from a short-time RMS envelope with a rise gate."""
    x = np.asarray(mono, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return {
            "count": 0,
            "onset_times_seconds": [],
            "max_rise_db": 0.0,
            "onset_rate_per_second": 0.0,
        }
    frame = max(8, int(round(TRANSIENT_WINDOW_SECONDS * sample_rate)))
    hop = max(1, int(round(TRANSIENT_HOP_SECONDS * sample_rate)))
    if x.size < frame:
        frame = x.size
        hop = 1
    starts = np.arange(0, x.size - frame + 1, hop)
    sq = np.concatenate(([0.0], np.cumsum(x * x)))
    mean_sq = (sq[starts + frame] - sq[starts]) / float(frame)
    env_db = np.array([power_to_db(float(v)) for v in mean_sq])
    times = (starts + frame / 2.0) / float(sample_rate)
    prev = np.concatenate(([DB_FLOOR], env_db[:-1]))
    rise = env_db - prev
    max_env = float(env_db.max())
    gate = max(DB_FLOOR + 30.0, max_env - 45.0, -60.0)
    candidates = np.where((rise >= TRANSIENT_RISE_DB) & (env_db >= gate))[0]
    onsets: list[float] = []
    rises: list[float] = []
    for idx in candidates:
        t = float(times[idx])
        r = float(rise[idx])
        if onsets and (t - onsets[-1]) < TRANSIENT_MERGE_SECONDS:
            if r > rises[-1]:
                onsets[-1] = t
                rises[-1] = r
            continue
        onsets.append(t)
        rises.append(r)
    duration = x.size / float(sample_rate)
    return {
        "count": len(onsets),
        "onset_times_seconds": [round(t, 4) for t in onsets],
        "max_rise_db": round(max(rises) if rises else 0.0, 3),
        "onset_rate_per_second": round(len(onsets) / duration, 4) if duration > 0 else 0.0,
    }


def analyze(audio: AudioData) -> dict:
    """Return the deterministic metric block for an AudioData object."""
    samples = audio.samples
    n_samples, channels = samples.shape
    sample_rate = audio.sample_rate
    if n_samples:
        peak_lin = float(np.max(np.abs(samples)))
        rms_lin = float(np.sqrt(np.mean(samples * samples)))
        dc = float(np.mean(samples))
        if dc == 0.0:
            dc = 0.0
    else:
        peak_lin = 0.0
        rms_lin = 0.0
        dc = 0.0
    peak_db = linear_to_db(peak_lin)
    rms_db = linear_to_db(rms_lin)
    bands = {
        key: round(value, 4)
        for key, value in band_energy_dbfs(samples, sample_rate).items()
    }
    return {
        "length_samples": int(n_samples),
        "length_seconds": round(n_samples / float(sample_rate), 6),
        "sample_rate": int(sample_rate),
        "channels": int(channels),
        "rms_dbfs": round(rms_db, 4),
        "peak_dbfs": round(peak_db, 4),
        "crest_db": round(peak_db - rms_db, 4),
        "dc_offset": round(dc, 6),
        "clipped_samples": count_clipped_samples(samples),
        "clip_events": count_clip_events(samples),
        "band_energy_dbfs": bands,
        "transients": detect_transients(samples.mean(axis=1), sample_rate),
    }


def metrics_delta(before: dict, after: dict) -> dict:
    """after - before for every scalar metric, with stable rounding."""
    return {
        "length_samples": after["length_samples"] - before["length_samples"],
        "length_seconds": round(
            after["length_seconds"] - before["length_seconds"], 6
        ),
        "rms_dbfs": round(after["rms_dbfs"] - before["rms_dbfs"], 4),
        "peak_dbfs": round(after["peak_dbfs"] - before["peak_dbfs"], 4),
        "crest_db": round(after["crest_db"] - before["crest_db"], 4),
        "clipped_samples": after["clipped_samples"] - before["clipped_samples"],
        "clip_events": after["clip_events"] - before["clip_events"],
        "band_energy_dbfs": {
            band: round(
                after["band_energy_dbfs"][band] - before["band_energy_dbfs"][band], 4
            )
            for band in after["band_energy_dbfs"]
        },
        "transient_count": after["transients"]["count"]
        - before["transients"]["count"],
    }
