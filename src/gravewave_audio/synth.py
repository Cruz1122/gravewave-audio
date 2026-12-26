"""Deterministic, original, non-musical keyboard/typewriter foley synthesis."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from . import __version__
from .dsp import apply_fade, db_to_linear, fft_highpass, fft_lowpass
from .errors import GravewaveError
from .io import (
    AudioData,
    ensure_output_dir,
    safe_join,
    sha256_file,
    write_wav,
    atomic_write_text,
)

SAMPLE_RATE = 48000
SUPPORTED_PRESETS = ("keyboard", "typewriter")
MAX_SEED = 2**32 - 1

# All presets share the same renderer; parameters only shape the foley layers.
PRESET_CONFIG = {
    "keyboard": {
        "stream_id": 101,
        "events": (9, 12),
        "gap_ms": (95.0, 190.0),
        "pause_prob": 0.28,
        "pause_ms": (60.0, 125.0),
        "start_ms": (110.0, 220.0),
        "release_delay_ms": (55.0, 100.0),
        "tail_s": 0.30,
        "body_hz": (165.0, 232.0),
        "partial_ratios": (1.0, 1.58, 2.41),
        "partial_taus": (0.038, 0.026, 0.018),
        "partial_amps": (0.16, 0.085, 0.045),
        "thump_hz": (88.0, 120.0),
        "thump_amp": 0.115,
        "click_amp": 0.26,
        "scrape_amp": 0.30,
        "low_amp": 0.16,
        "click_range": (3200.0, 9000.0),
        "scrape_range": (1100.0, 4200.0),
        "low_range": (350.0, 1400.0),
        "scrape_tau_ms": (7.0, 12.0),
        "scrape_tilt": -1.5,
    },
    "typewriter": {
        "stream_id": 202,
        "events": (7, 10),
        "gap_ms": (115.0, 225.0),
        "pause_prob": 0.30,
        "pause_ms": (80.0, 160.0),
        "start_ms": (120.0, 230.0),
        "release_delay_ms": (60.0, 110.0),
        "tail_s": 0.32,
        "body_hz": (220.0, 310.0),
        "partial_ratios": (1.0, 2.76, 3.92),
        "partial_taus": (0.055, 0.034, 0.021),
        "partial_amps": (0.20, 0.105, 0.055),
        "thump_hz": (95.0, 130.0),
        "thump_amp": 0.155,
        "click_amp": 0.32,
        "scrape_amp": 0.34,
        "low_amp": 0.20,
        "click_range": (2600.0, 8200.0),
        "scrape_range": (900.0, 3800.0),
        "low_range": (300.0, 1300.0),
        "scrape_tau_ms": (8.0, 13.0),
        "scrape_tilt": -1.0,
    },
}


@dataclass
class RenderResult:
    preset: str
    seed: int
    sample_rate: int
    raw: AudioData
    refined: AudioData
    events: list
    length_samples: int
    length_seconds: float

    @property
    def event_count(self) -> int:
        return len(self.events)


def _validate_request(preset, seed):
    if preset not in PRESET_CONFIG:
        raise GravewaveError(
            f"unknown preset {preset!r}; choose one of: {', '.join(SUPPORTED_PRESETS)}"
        )
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise GravewaveError("seed must be an integer")
    seed = int(seed)
    if seed < 0 or seed > MAX_SEED:
        raise GravewaveError(f"seed must be between 0 and {MAX_SEED}")
    return seed


def _make_schedule(cfg: dict, seed: int):
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([seed, cfg["stream_id"]]))
    )
    count = int(rng.integers(cfg["events"][0], cfg["events"][1] + 1))
    t_ms = float(rng.uniform(*cfg["start_ms"]))
    events = []
    for _ in range(count):
        velocity = float(rng.uniform(0.80, 1.0))
        release_velocity = float(rng.uniform(0.45, 0.68))
        release_delay_s = float(rng.uniform(*cfg["release_delay_ms"])) / 1000.0
        events.append(
            {
                "onset_s": t_ms / 1000.0,
                "press_velocity": velocity,
                "release_velocity": release_velocity,
                "release_delay_s": release_delay_s,
            }
        )
        gap = float(rng.uniform(*cfg["gap_ms"]))
        if float(rng.random()) < cfg["pause_prob"]:
            gap += float(rng.uniform(*cfg["pause_ms"]))
        t_ms += gap
    last = events[-1]
    duration_s = last["onset_s"] + last["release_delay_s"] + 0.08 + cfg["tail_s"]
    total = int(np.ceil(duration_s * SAMPLE_RATE))
    return events, total


def _exp_env(n: int, sample_rate: int, attack_s: float, tau_s: float) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    return (1.0 - np.exp(-t / attack_s)) * np.exp(-t / tau_s)


def _damped_sine(
    n: int,
    sample_rate: int,
    freq_hz: float,
    tau_s: float,
    phase: float = 0.0,
    attack_s: float = 0.0004,
) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    return (
        (1.0 - np.exp(-t / attack_s))
        * np.exp(-t / tau_s)
        * np.sin(2.0 * np.pi * freq_hz * t + phase)
    )


def _shaped_noise(
    rng: np.random.Generator,
    n: int,
    sample_rate: int,
    lo_hz: float,
    hi_hz: float,
    tilt_db_oct: float = 0.0,
    edge_oct: float = 0.22,
) -> np.ndarray:
    """Band-limited noise with smooth log-frequency edges, RMS-normalised to 1."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    freqs_safe = np.maximum(freqs, 1.0)
    logf = np.log2(freqs_safe)
    lo_edge = 2.0 * edge_oct
    rise = np.clip(
        (logf - (math.log2(lo_hz) - edge_oct)) / lo_edge, 0.0, 1.0
    )
    fall = np.clip(
        ((math.log2(hi_hz) + edge_oct) - logf) / lo_edge, 0.0, 1.0
    )
    gain = (0.5 - 0.5 * np.cos(np.pi * rise)) * (0.5 - 0.5 * np.cos(np.pi * fall))
    gain[freqs <= 0.0] = 0.0
    if tilt_db_oct != 0.0:
        gain *= (freqs_safe / 1000.0) ** (tilt_db_oct / 6.020599913279624)
    out = np.fft.irfft(spec * gain, n=n)
    rms = float(np.sqrt(np.mean(out * out)))
    if rms > 0.0:
        out = out / rms
    return out


def _place(buffer: np.ndarray, start: int, signal: np.ndarray, gain: float = 1.0) -> None:
    if start >= buffer.size or signal.size == 0:
        return
    if start < 0:
        signal = signal[-start:]
        start = 0
    end = min(buffer.size, start + signal.size)
    if end <= start:
        return
    buffer[start:end] += gain * signal[: end - start]


def _compress(
    x: np.ndarray,
    sample_rate: int,
    threshold_db: float,
    ratio: float,
    attack_ms: float,
    release_ms: float,
) -> np.ndarray:
    """Feed-forward peak-envelope compressor with smooth gain reduction."""
    threshold = db_to_linear(threshold_db)
    attack_coef = math.exp(-1.0 / (sample_rate * attack_ms / 1000.0))
    release_coef = math.exp(-1.0 / (sample_rate * release_ms / 1000.0))
    slope = 1.0 - 1.0 / ratio
    env = 0.0
    out = np.empty_like(x)
    samples = x.tolist()
    for i, sample in enumerate(samples):
        level = abs(sample)
        if level > env:
            env = attack_coef * env + (1.0 - attack_coef) * level
        else:
            env = release_coef * env + (1.0 - release_coef) * level
        if env > threshold:
            gain = 10.0 ** (-(slope * (20.0 * math.log10(env) - threshold_db)) / 20.0)
            out[i] = sample * gain
        else:
            out[i] = sample
    return out


def _render_raw(cfg: dict, events: list, total: int, seed: int) -> np.ndarray:
    y = np.zeros(total, dtype=np.float64)
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([seed, cfg["stream_id"], 1]))
    )
    for ev in events:
        onset_i = int(round(ev["onset_s"] * SAMPLE_RATE))
        vel = ev["press_velocity"]
        n_press = int(0.085 * SAMPLE_RATE)
        burst = _shaped_noise(rng, n_press, SAMPLE_RATE, 1600.0, 3600.0)
        _place(y, onset_i, burst * _exp_env(n_press, SAMPLE_RATE, 0.0004, 0.007) * (0.36 * vel))
        n_body = int(0.16 * SAMPLE_RATE)
        body = 0.75 * _damped_sine(n_body, SAMPLE_RATE, 205.0, 0.040) + 0.5 * _damped_sine(
            n_body, SAMPLE_RATE, 285.0, 0.030, 0.4
        )
        _place(y, onset_i, body * (0.28 * vel))
        rel_i = onset_i + int(round(ev["release_delay_s"] * SAMPLE_RATE))
        n_rel = int(0.03 * SAMPLE_RATE)
        tick = _shaped_noise(rng, n_rel, SAMPLE_RATE, 2400.0, 5200.0)
        _place(
            y,
            rel_i,
            tick * _exp_env(n_rel, SAMPLE_RATE, 0.0002, 0.0032) * (0.10 * ev["release_velocity"]),
        )
    t = np.arange(total, dtype=np.float64) / float(SAMPLE_RATE)
    y += 0.030 * np.cos(2.0 * np.pi * 25.0 * t) + 0.011 * np.cos(
        2.0 * np.pi * 45.0 * t + 0.7
    )
    peak = float(np.max(np.abs(y)))
    if peak > 0.85:
        y *= 0.85 / peak
    return y


def _render_refined(cfg: dict, events: list, total: int, seed: int) -> np.ndarray:
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([seed, cfg["stream_id"], 2]))
    )
    dry = np.zeros(total, dtype=np.float64)
    for ev in events:
        jitter = float(rng.uniform(-0.0015, 0.0015))
        onset_i = max(0, int(round((ev["onset_s"] + jitter) * SAMPLE_RATE)))
        vel = ev["press_velocity"] * float(rng.uniform(0.92, 1.0))
        bright = float(rng.uniform(0.82, 1.12))

        n_click = int(0.03 * SAMPLE_RATE)
        click = _shaped_noise(
            rng, n_click, SAMPLE_RATE, cfg["click_range"][0], cfg["click_range"][1], 0.5
        )
        _place(
            dry,
            onset_i,
            click
            * _exp_env(n_click, SAMPLE_RATE, 0.00008, float(rng.uniform(0.0016, 0.0026)))
            * (cfg["click_amp"] * vel * bright),
        )

        n_scrape = int(0.10 * SAMPLE_RATE)
        scrape = _shaped_noise(
            rng,
            n_scrape,
            SAMPLE_RATE,
            cfg["scrape_range"][0],
            cfg["scrape_range"][1],
            cfg["scrape_tilt"],
        )
        scrape_tau = float(rng.uniform(*cfg["scrape_tau_ms"])) / 1000.0
        _place(
            dry,
            onset_i,
            scrape
            * _exp_env(n_scrape, SAMPLE_RATE, 0.0006, scrape_tau)
            * (cfg["scrape_amp"] * vel),
        )

        n_low = int(0.09 * SAMPLE_RATE)
        low = _shaped_noise(
            rng, n_low, SAMPLE_RATE, cfg["low_range"][0], cfg["low_range"][1], -2.0
        )
        _place(
            dry,
            onset_i,
            low
            * _exp_env(n_low, SAMPLE_RATE, 0.0008, float(rng.uniform(0.011, 0.017)))
            * (cfg["low_amp"] * vel),
        )

        base = float(rng.uniform(*cfg["body_hz"]))
        n_body = int(0.26 * SAMPLE_RATE)
        key_var = float(rng.uniform(0.94, 1.06))
        body = np.zeros(n_body, dtype=np.float64)
        for ratio, tau, amp in zip(
            cfg["partial_ratios"], cfg["partial_taus"], cfg["partial_amps"]
        ):
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            detune = key_var * float(rng.uniform(0.985, 1.015))
            body += (
                amp
                * float(rng.uniform(0.85, 1.15))
                * _damped_sine(
                    n_body,
                    SAMPLE_RATE,
                    base * ratio * detune,
                    tau * float(rng.uniform(0.85, 1.15)),
                    phase,
                )
            )
        _place(dry, onset_i, body * vel)

        n_thump = int(0.08 * SAMPLE_RATE)
        thump = _damped_sine(
            n_thump,
            SAMPLE_RATE,
            float(rng.uniform(*cfg["thump_hz"])),
            0.018,
            0.0,
            attack_s=0.0012,
        )
        _place(dry, onset_i, thump * (cfg["thump_amp"] * vel))

        rel_t = ev["onset_s"] + ev["release_delay_s"] * float(rng.uniform(0.96, 1.04))
        rel_i = max(0, int(round(rel_t * SAMPLE_RATE)))
        n_tick = int(0.035 * SAMPLE_RATE)
        tick = _shaped_noise(rng, n_tick, SAMPLE_RATE, 2400.0, 7600.0)
        _place(
            dry,
            rel_i,
            tick
            * _exp_env(n_tick, SAMPLE_RATE, 0.00015, float(rng.uniform(0.0020, 0.0030)))
            * (0.11 * ev["release_velocity"]),
        )
        n_res = int(0.06 * SAMPLE_RATE)
        rel_res = _damped_sine(
            n_res,
            SAMPLE_RATE,
            base * 1.7 * float(rng.uniform(0.97, 1.03)),
            0.010,
            float(rng.uniform(0.0, 2.0 * np.pi)),
        )
        _place(dry, rel_i, rel_res * (0.035 * ev["release_velocity"]))

    delay_samples = int(round(0.026 * SAMPLE_RATE))
    wet = np.zeros(total, dtype=np.float64)
    if total > delay_samples:
        wet[delay_samples:] = dry[: total - delay_samples]
    wet = fft_lowpass(wet, SAMPLE_RATE, 2600.0, order=2) * 0.085
    y = dry + wet

    y = fft_highpass(y, SAMPLE_RATE, 50.0, order=2)
    y = _compress(y, SAMPLE_RATE, -18.0, 2.2, 2.0, 70.0)
    drive = 1.15
    y = np.tanh(y * drive) / drive
    peak = float(np.max(np.abs(y)))
    target_peak = db_to_linear(-1.0)
    if peak > 0.0:
        y *= target_peak / peak
    y = apply_fade(y, SAMPLE_RATE, 3.0, 8.0)
    return y


def render_preset(preset: str, seed: int) -> RenderResult:
    """Render raw and refined versions of the same events for preset/seed."""
    seed = _validate_request(preset, seed)
    cfg = PRESET_CONFIG[preset]
    events, total = _make_schedule(cfg, seed)
    raw_samples = _render_raw(cfg, events, total, seed)
    refined_samples = _render_refined(cfg, events, total, seed)
    return RenderResult(
        preset=preset,
        seed=seed,
        sample_rate=SAMPLE_RATE,
        raw=AudioData.from_mono(raw_samples, SAMPLE_RATE),
        refined=AudioData.from_mono(refined_samples, SAMPLE_RATE),
        events=events,
        length_samples=total,
        length_seconds=total / float(SAMPLE_RATE),
    )


def render_to_directory(preset: str, seed: int, out_dir) -> dict:
    """Render raw.wav, refined.wav and render.json into out_dir."""
    result = render_preset(preset, seed)
    base = ensure_output_dir(out_dir)
    raw_path = safe_join(base, "raw.wav")
    refined_path = safe_join(base, "refined.wav")
    manifest_path = safe_join(base, "render.json")
    write_wav(raw_path, result.raw)
    write_wav(refined_path, result.refined)
    manifest = {
        "tool": "gravewave-audio",
        "command": "synth",
        "version": __version__,
        "preset": result.preset,
        "seed": result.seed,
        "sample_rate": result.sample_rate,
        "channels": 1,
        "length_samples": result.length_samples,
        "length_seconds": round(result.length_seconds, 6),
        "event_count": result.event_count,
        "events": [
            {
                "onset_seconds": round(ev["onset_s"], 4),
                "release_seconds": round(ev["onset_s"] + ev["release_delay_s"], 4),
            }
            for ev in result.events
        ],
        "files": {
            "raw": {"name": raw_path.name, "sha256": sha256_file(raw_path)},
            "refined": {
                "name": refined_path.name,
                "sha256": sha256_file(refined_path),
            },
        },
    }
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")
    return manifest
