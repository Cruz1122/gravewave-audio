"""Command-line interface for Gravewave Audio."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .compare import compare_files
from .errors import GravewaveError
from .repair import (
    DEFAULT_CEILING_DBFS,
    DEFAULT_FADE_IN_MS,
    DEFAULT_FADE_OUT_MS,
    DEFAULT_HIGHPASS_HZ,
    repair_file,
)
from .synth import SUPPORTED_PRESETS, render_to_directory

PROG = "gravewave"


def _non_negative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {text!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return value


def _ceiling(text: str):
    if text.strip().lower() in ("off", "none"):
        return None
    try:
        return float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid ceiling: {text!r} (use a dBFS value or 'off')"
        ) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Gravewave Audio: deterministic non-musical SFX synthesis, "
            "A/B comparison and offline repair."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_synth = sub.add_parser(
        "synth", help="render raw.wav and refined.wav for a preset and seed"
    )
    p_synth.add_argument("--preset", required=True, choices=SUPPORTED_PRESETS)
    p_synth.add_argument("--seed", required=True, type=_non_negative_int)
    p_synth.add_argument("--out", required=True, type=Path)

    p_compare = sub.add_parser(
        "compare",
        help="write matched waveform/spectrogram plots, JSON metrics and paired WAVs",
    )
    p_compare.add_argument("before", type=Path)
    p_compare.add_argument("after", type=Path)
    p_compare.add_argument("--out", required=True, type=Path)
    p_compare.add_argument("--title", default=None)

    p_repair = sub.add_parser(
        "repair",
        help="apply deterministic offline repairs to a WAV without touching the input",
    )
    p_repair.add_argument("input", type=Path)
    p_repair.add_argument("--out", required=True, type=Path)
    p_repair.add_argument("--name", default="repaired")
    p_repair.add_argument(
        "--highpass",
        type=float,
        default=DEFAULT_HIGHPASS_HZ,
        metavar="HZ",
        help="zero-phase high-pass cutoff in Hz (0 disables; default 60)",
    )
    p_repair.add_argument(
        "--ceiling-dbfs",
        type=_ceiling,
        default=DEFAULT_CEILING_DBFS,
        metavar="DBFS|off",
        help="peak ceiling in dBFS (default -1.0; 'off' disables)",
    )
    p_repair.add_argument(
        "--fade-in-ms", type=float, default=DEFAULT_FADE_IN_MS, metavar="MS"
    )
    p_repair.add_argument(
        "--fade-out-ms", type=float, default=DEFAULT_FADE_OUT_MS, metavar="MS"
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "synth":
            manifest = render_to_directory(args.preset, args.seed, args.out)
            out_dir = Path(args.out)
            print(
                f"preset={manifest['preset']} seed={manifest['seed']} "
                f"events={manifest['event_count']} "
                f"length={manifest['length_seconds']:.3f}s"
            )
            print(f"raw      {out_dir / 'raw.wav'}")
            print(f"refined  {out_dir / 'refined.wav'}")
            print(f"manifest {out_dir / 'render.json'}")
            return 0
        if args.command == "compare":
            report = compare_files(
                args.before, args.after, args.out, title=args.title
            )
            out_dir = Path(args.out)
            for side in ("before", "after"):
                m = report[side]
                print(
                    f"{side}: rms={m['rms_dbfs']:.2f} dBFS "
                    f"peak={m['peak_dbfs']:.2f} dBFS "
                    f"clips={m['clipped_samples']} "
                    f"transients={m['transients']['count']}"
                )
            for name in report["artifacts"].values():
                print(f"wrote {out_dir / name}")
            return 0
        if args.command == "repair":
            report = repair_file(
                args.input,
                args.out,
                name=args.name,
                highpass_hz=args.highpass,
                ceiling_dbfs=args.ceiling_dbfs,
                fade_in_ms=args.fade_in_ms,
                fade_out_ms=args.fade_out_ms,
            )
            out_dir = Path(args.out)
            for side in ("before", "after"):
                m = report["metrics"][side]
                print(
                    f"{side}: rms={m['rms_dbfs']:.2f} dBFS "
                    f"peak={m['peak_dbfs']:.2f} dBFS "
                    f"clips={m['clipped_samples']}"
                )
            print(f"wrote {out_dir / report['artifacts']['audio']}")
            print(f"report {out_dir / report['artifacts']['report']}")
            return 0
    except GravewaveError as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return 2
    return 2
