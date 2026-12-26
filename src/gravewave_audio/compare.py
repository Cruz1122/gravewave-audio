"""Matched waveform/spectrogram comparison and JSON metrics for two WAV files."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import __version__
from .errors import GravewaveError
from .io import (  # noqa: E402
    AudioData,
    atomic_write_text,
    copy_file_atomic,
    default_file_mode,
    ensure_output_dir,
    guard_not_input,
    read_wav,
    safe_join,
)
from .metrics import analyze, metrics_delta  # noqa: E402

SPECTROGRAM_WINDOW_SECONDS = 0.02
SPECTROGRAM_HOP_FRACTION = 0.25
SPECTROGRAM_DB_RANGE = (-110.0, 0.0)
MAX_DISPLAY_FREQ_HZ = 20000.0
PNG_METADATA = {"Software": "gravewave-audio"}

ARTIFACT_NAMES = (
    "compare.json",
    "waveform.png",
    "spectrogram.png",
    "before.wav",
    "after.wav",
)


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def spectrogram_db(mono, sample_rate: int):
    """Short-time magnitude spectrogram in dBFS (re full-scale sine)."""
    x = np.asarray(mono, dtype=np.float64).reshape(-1)
    if x.size == 0:
        raise GravewaveError("cannot compute a spectrogram of empty audio")
    win_len = max(64, int(round(SPECTROGRAM_WINDOW_SECONDS * sample_rate)))
    n_fft = _next_pow2(win_len)
    hop = max(1, int(round(n_fft * SPECTROGRAM_HOP_FRACTION)))
    window = np.hanning(n_fft + 1)[:-1]
    pad = n_fft // 2
    padded = np.concatenate([np.zeros(pad), x, np.zeros(pad)])
    if padded.size < n_fft:
        padded = np.concatenate([padded, np.zeros(n_fft - padded.size)])
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop]
    spec = np.fft.rfft(frames * window, axis=1).T
    magnitude = np.abs(spec) / (window.sum() / 2.0)
    db = 20.0 * np.log10(np.maximum(magnitude, 1e-12))
    db = np.clip(db, SPECTROGRAM_DB_RANGE[0], SPECTROGRAM_DB_RANGE[1])
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    times = (np.arange(frames.shape[0], dtype=np.float64) * hop) / float(sample_rate)
    return freqs, times, db


def compute_pair_plot_context(before: AudioData, after: AudioData) -> dict:
    """Shared physical scales used by both matched plots."""
    peaks = []
    for audio in (before, after):
        peaks.append(float(np.max(np.abs(audio.mono))) if audio.n_samples else 0.0)
    max_peak = max(peaks)
    amplitude_limit = max(0.01, max_peak * 1.05)
    time_limit = max(before.duration_seconds, after.duration_seconds, 1e-6)
    freq_limit = min(
        MAX_DISPLAY_FREQ_HZ, before.sample_rate / 2.0, after.sample_rate / 2.0
    )
    return {
        "time_limit_s": round(float(time_limit), 6),
        "amplitude_limit_full_scale": round(float(amplitude_limit), 6),
        "frequency_limit_hz": round(float(freq_limit), 3),
        "db_scale_dbfs": list(SPECTROGRAM_DB_RANGE),
        "display": (
            "mono downmix of channels; linear amplitude in full scale "
            "(1.0 = 0 dBFS); spectrogram level in dBFS referenced to a full-scale "
            "sine with a 20 ms analysis window"
        ),
    }


def _save_png(fig, target: Path) -> None:
    fd, tmp_name = tempfile.mkstemp(
        prefix=".tmp-gravewave-", suffix=".png", dir=str(target.parent)
    )
    os.close(fd)
    try:
        os.chmod(tmp_name, default_file_mode())
        fig.savefig(tmp_name, dpi=110, metadata=PNG_METADATA)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _plot_waveform(path: Path, before, after, labels, ctx: dict, title) -> None:
    fig, axes = plt.subplots(
        2, 1, figsize=(10, 5.4), sharex=True, sharey=True, constrained_layout=True
    )
    colors = ("#1f6f8b", "#b23a48")
    for ax, audio, label, color in zip(axes, (before, after), labels, colors):
        mono = audio.mono
        t = np.arange(mono.size, dtype=np.float64) / float(audio.sample_rate)
        ax.plot(t, mono, color=color, linewidth=0.6)
        ax.set_ylim(-ctx["amplitude_limit_full_scale"], ctx["amplitude_limit_full_scale"])
        ax.set_xlim(0.0, ctx["time_limit_s"])
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.set_title(label, fontsize=10, loc="left")
        ax.set_ylabel("Amplitude (full scale)")
    axes[-1].set_xlabel("Time (s)")
    if title:
        fig.suptitle(title, fontsize=11)
    _save_png(fig, path)
    plt.close(fig)


def _plot_spectrogram(path: Path, before, after, labels, ctx: dict, title) -> None:
    fig, axes = plt.subplots(
        2, 1, figsize=(10, 6.2), sharex=True, sharey=True, constrained_layout=True
    )
    vmin, vmax = ctx["db_scale_dbfs"]
    freq_limit = ctx["frequency_limit_hz"]
    mesh = None
    for ax, audio, label in zip(axes, (before, after), labels):
        freqs, times, db = spectrogram_db(audio.mono, audio.sample_rate)
        mask = freqs <= freq_limit + 1e-9
        mesh = ax.pcolormesh(
            times,
            freqs[mask] / 1000.0,
            db[mask],
            shading="auto",
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
            rasterized=True,
        )
        ax.set_ylim(0.0, freq_limit / 1000.0)
        ax.set_xlim(0.0, ctx["time_limit_s"])
        ax.set_ylabel("Frequency (kHz)")
        ax.set_title(label, fontsize=10, loc="left")
    axes[-1].set_xlabel("Time (s)")
    fig.colorbar(
        mesh, ax=list(axes), label="Level (dBFS, re full-scale sine)", shrink=0.9
    )
    if title:
        fig.suptitle(title, fontsize=11)
    _save_png(fig, path)
    plt.close(fig)


def _metrics_block(audio: AudioData, name: str) -> dict:
    return {"name": name, **analyze(audio)}


def compare_files(before_path, after_path, out_dir, *, title=None) -> dict:
    """Write matched plots, JSON metrics and paired playback copies."""
    before_path = Path(before_path)
    after_path = Path(after_path)
    before = read_wav(before_path)
    after = read_wav(after_path)
    ctx = compute_pair_plot_context(before, after)
    base = ensure_output_dir(out_dir)
    targets = {name: safe_join(base, name) for name in ARTIFACT_NAMES}
    for name in ("compare.json", "waveform.png", "spectrogram.png"):
        guard_not_input([before_path, after_path], targets[name])

    for target_name, source in (("before.wav", before_path), ("after.wav", after_path)):
        target = targets[target_name]
        if target == source.resolve():
            continue
        guard_not_input([before_path, after_path], target)
        copy_file_atomic(source, target)

    labels = (f"Before: {before_path.name}", f"After: {after_path.name}")
    _plot_waveform(targets["waveform.png"], before, after, labels, ctx, title)
    _plot_spectrogram(targets["spectrogram.png"], before, after, labels, ctx, title)

    before_metrics = analyze(before)
    after_metrics = analyze(after)
    report = {
        "tool": "gravewave-audio",
        "command": "compare",
        "version": __version__,
        "title": title,
        "paired": ctx,
        "before": {"name": before_path.name, **before_metrics},
        "after": {"name": after_path.name, **after_metrics},
        "delta": metrics_delta(before_metrics, after_metrics),
        "artifacts": {
            "metrics": "compare.json",
            "waveform": "waveform.png",
            "spectrogram": "spectrogram.png",
            "playback_before": "before.wav",
            "playback_after": "after.wav",
        },
    }
    atomic_write_text(targets["compare.json"], json.dumps(report, indent=2) + "\n")
    return report
