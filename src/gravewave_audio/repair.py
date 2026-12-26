"""Deterministic offline repairs: rumble high-pass, clipping prevention, fades."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import __version__
from .dsp import apply_fade, db_to_linear, fft_highpass
from .errors import GravewaveError
from .io import (
    AudioData,
    atomic_write_text,
    ensure_output_dir,
    guard_not_input,
    read_wav,
    safe_join,
    safe_name,
    sha256_file,
    write_wav,
)
from .metrics import analyze, metrics_delta

DEFAULT_HIGHPASS_HZ = 60.0
DEFAULT_CEILING_DBFS = -1.0
DEFAULT_FADE_IN_MS = 3.0
DEFAULT_FADE_OUT_MS = 8.0
CEILING_MIN_DBFS = -60.0
CEILING_MAX_DBFS = -0.1
MAX_FADE_MS = 200.0


def _validate_settings(
    sample_rate: int,
    n_samples: int,
    highpass_hz,
    ceiling_dbfs,
    fade_in_ms,
    fade_out_ms,
):
    try:
        hp = float(highpass_hz)
    except (TypeError, ValueError) as exc:
        raise GravewaveError("highpass_hz must be a number") from exc
    max_hp = 0.9 * (sample_rate / 2.0)
    if not np.isfinite(hp) or hp < 0.0 or hp >= max_hp:
        raise GravewaveError(
            f"highpass_hz must be between 0 and {max_hp:.1f} Hz, got {highpass_hz}"
        )
    if ceiling_dbfs is None:
        ceiling = None
    else:
        try:
            ceiling = float(ceiling_dbfs)
        except (TypeError, ValueError) as exc:
            raise GravewaveError("ceiling_dbfs must be a number or 'off'") from exc
        if (
            not np.isfinite(ceiling)
            or ceiling < CEILING_MIN_DBFS
            or ceiling > CEILING_MAX_DBFS
        ):
            raise GravewaveError(
                f"ceiling_dbfs must be between {CEILING_MIN_DBFS} and "
                f"{CEILING_MAX_DBFS}, or 'off', got {ceiling_dbfs}"
            )
    try:
        fade_in = float(fade_in_ms)
        fade_out = float(fade_out_ms)
    except (TypeError, ValueError) as exc:
        raise GravewaveError("fade durations must be numbers") from exc
    for name, value in (("fade_in_ms", fade_in), ("fade_out_ms", fade_out)):
        if not np.isfinite(value) or value < 0.0 or value > MAX_FADE_MS:
            raise GravewaveError(
                f"{name} must be between 0 and {MAX_FADE_MS} ms, got {value}"
            )
    if n_samples <= 0:
        raise GravewaveError("cannot repair empty audio")
    if (fade_in + fade_out) / 1000.0 * sample_rate > n_samples:
        raise GravewaveError(
            "fade-in plus fade-out is longer than the audio; shorten the fades"
        )
    return hp, ceiling, fade_in, fade_out


def repair_audio(
    audio: AudioData,
    *,
    highpass_hz: float = DEFAULT_HIGHPASS_HZ,
    ceiling_dbfs=DEFAULT_CEILING_DBFS,
    fade_in_ms: float = DEFAULT_FADE_IN_MS,
    fade_out_ms: float = DEFAULT_FADE_OUT_MS,
) -> AudioData:
    """Apply the justified offline repairs without modifying the input object."""
    hp, ceiling, fade_in, fade_out = _validate_settings(
        audio.sample_rate,
        audio.n_samples,
        highpass_hz,
        ceiling_dbfs,
        fade_in_ms,
        fade_out_ms,
    )
    y = audio.samples.copy()
    if hp > 0.0:
        y = fft_highpass(y, audio.sample_rate, hp, order=4)
    if fade_in > 0.0 or fade_out > 0.0:
        y = apply_fade(y, audio.sample_rate, fade_in, fade_out)
    if ceiling is not None:
        ceiling_linear = db_to_linear(ceiling)
        peak = float(np.max(np.abs(y)))
        if peak > ceiling_linear and peak > 0.0:
            y = y * (ceiling_linear / peak)
        y = np.clip(y, -ceiling_linear, ceiling_linear)
    return AudioData(y, audio.sample_rate)


def repair_file(
    input_path,
    out_dir,
    *,
    name: str = "repaired",
    highpass_hz: float = DEFAULT_HIGHPASS_HZ,
    ceiling_dbfs=DEFAULT_CEILING_DBFS,
    fade_in_ms: float = DEFAULT_FADE_IN_MS,
    fade_out_ms: float = DEFAULT_FADE_OUT_MS,
) -> dict:
    """Repair a WAV file, writing <name>.wav and <name>.json into out_dir."""
    source = Path(input_path)
    stem = safe_name(name)
    audio = read_wav(source)
    base = ensure_output_dir(out_dir)
    audio_target = safe_join(base, f"{stem}.wav")
    report_target = safe_join(base, f"{stem}.json")
    guard_not_input([source], audio_target)
    guard_not_input([source], report_target)

    hp, ceiling, fade_in, fade_out = _validate_settings(
        audio.sample_rate,
        audio.n_samples,
        highpass_hz,
        ceiling_dbfs,
        fade_in_ms,
        fade_out_ms,
    )
    before = analyze(audio)
    repaired = repair_audio(
        audio,
        highpass_hz=hp,
        ceiling_dbfs=ceiling,
        fade_in_ms=fade_in,
        fade_out_ms=fade_out,
    )
    after = analyze(repaired)
    input_hash = sha256_file(source)
    write_wav(audio_target, repaired)
    output_hash = sha256_file(audio_target)
    report = {
        "tool": "gravewave-audio",
        "command": "repair",
        "version": __version__,
        "input": {"name": source.name, "sha256": input_hash},
        "output": {"name": audio_target.name, "sha256": output_hash},
        "settings": {
            "highpass_hz": hp,
            "ceiling_dbfs": ceiling,
            "fade_in_ms": fade_in,
            "fade_out_ms": fade_out,
        },
        "metrics": {"before": before, "after": after},
        "delta": metrics_delta(before, after),
        "artifacts": {
            "audio": audio_target.name,
            "report": report_target.name,
        },
    }
    atomic_write_text(report_target, json.dumps(report, indent=2) + "\n")
    return report
