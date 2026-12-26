"""Minimal MCP (Model Context Protocol) stdio server for Gravewave Audio.

Exposes the deterministic synth, compare and repair operations as MCP tools
using newline-delimited JSON-RPC 2.0. Standard library only; stdout carries
protocol messages exclusively.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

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

SERVER_NAME = "gravewave-audio"
SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")

TOOLS: list[dict[str, Any]] = [
    {
        "name": "synth",
        "description": (
            "Render raw.wav and refined.wav for a deterministic foley preset and seed. "
            "Writes raw.wav, refined.wav and render.json to the output directory."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {
                    "type": "string",
                    "enum": list(SUPPORTED_PRESETS),
                    "description": "Foley preset to synthesize.",
                },
                "seed": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Non-negative seed for deterministic variation.",
                },
                "out": {
                    "type": "string",
                    "description": "Writable output directory.",
                },
            },
            "required": ["preset", "seed", "out"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compare",
        "description": (
            "Compare two WAV files and write matched waveform/spectrogram PNGs, "
            "compare.json, and paired before.wav/after.wav copies."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "before": {"type": "string", "description": "Input WAV path for the before take."},
                "after": {"type": "string", "description": "Input WAV path for the after take."},
                "out": {"type": "string", "description": "Writable output directory."},
                "title": {"type": "string", "description": "Optional plot title."},
            },
            "required": ["before", "after", "out"],
            "additionalProperties": False,
        },
    },
    {
        "name": "repair",
        "description": (
            "Apply deterministic offline repairs (high-pass, peak ceiling, boundary fades) "
            "to a WAV without modifying the input."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input": {"type": "string", "description": "Input PCM WAV path."},
                "out": {"type": "string", "description": "Writable output directory."},
                "name": {"type": "string", "description": "Output base name (default: repaired)."},
                "highpass": {
                    "type": "number",
                    "description": f"High-pass cutoff in Hz (0 disables; default {DEFAULT_HIGHPASS_HZ}).",
                },
                "ceiling_dbfs": {
                    "type": ["number", "string"],
                    "description": (
                        f"Peak ceiling in dBFS or 'off' (default {DEFAULT_CEILING_DBFS})."
                    ),
                },
                "fade_in_ms": {
                    "type": "number",
                    "description": f"Fade-in length in ms (default {DEFAULT_FADE_IN_MS}).",
                },
                "fade_out_ms": {
                    "type": "number",
                    "description": f"Fade-out length in ms (default {DEFAULT_FADE_OUT_MS}).",
                },
            },
            "required": ["input", "out"],
            "additionalProperties": False,
        },
    },
]


class ToolArgumentError(ValueError):
    """Raised when MCP tool arguments are missing or malformed."""


def _string_arg(arguments: dict[str, Any], name: str) -> str:
    value = arguments.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ToolArgumentError(f"'{name}' must be a non-empty string")
    return value


def _optional_string_arg(arguments: dict[str, Any], name: str) -> str | None:
    value = arguments.get(name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ToolArgumentError(f"'{name}' must be a string")
    return value


def _int_arg(arguments: dict[str, Any], name: str, default: int | None = None) -> int:
    if name not in arguments and default is not None:
        return default
    value = arguments.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ToolArgumentError(f"'{name}' must be a non-negative integer")
    return value


def _number_arg(arguments: dict[str, Any], name: str, default: float) -> float:
    if name not in arguments:
        return default
    value = arguments.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolArgumentError(f"'{name}' must be a number")
    return float(value)


def _ceiling_arg(arguments: dict[str, Any]) -> float | None:
    if "ceiling_dbfs" not in arguments:
        return DEFAULT_CEILING_DBFS
    value = arguments["ceiling_dbfs"]
    if isinstance(value, str):
        if value.strip().lower() in ("off", "none"):
            return None
        try:
            return float(value)
        except ValueError as exc:
            raise ToolArgumentError("'ceiling_dbfs' must be a number or 'off'") from exc
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolArgumentError("'ceiling_dbfs' must be a number or 'off'")
    return float(value)


def _tool_synth(arguments: dict[str, Any]) -> str:
    preset = _string_arg(arguments, "preset")
    if preset not in SUPPORTED_PRESETS:
        raise ToolArgumentError(f"'preset' must be one of {', '.join(SUPPORTED_PRESETS)}")
    seed = _int_arg(arguments, "seed")
    out_dir = Path(_string_arg(arguments, "out")).expanduser()
    manifest = render_to_directory(preset, seed, out_dir)
    return json.dumps(
        {
            "preset": manifest["preset"],
            "seed": manifest["seed"],
            "out": str(out_dir),
            "files": ["raw.wav", "refined.wav", "render.json"],
            "event_count": manifest.get("event_count"),
        },
        ensure_ascii=False,
        indent=2,
    )


def _tool_compare(arguments: dict[str, Any]) -> str:
    before = Path(_string_arg(arguments, "before")).expanduser()
    after = Path(_string_arg(arguments, "after")).expanduser()
    out_dir = Path(_string_arg(arguments, "out")).expanduser()
    title = _optional_string_arg(arguments, "title")
    report = compare_files(before, after, out_dir, title=title)
    return json.dumps(
        {
            "out": str(out_dir),
            "artifacts": report.get("artifacts", {}),
            "before": report.get("before"),
            "after": report.get("after"),
        },
        ensure_ascii=False,
        indent=2,
        default=str,
    )


def _tool_repair(arguments: dict[str, Any]) -> str:
    input_path = Path(_string_arg(arguments, "input")).expanduser()
    out_dir = Path(_string_arg(arguments, "out")).expanduser()
    name = _optional_string_arg(arguments, "name") or "repaired"
    report = repair_file(
        input_path,
        out_dir,
        name=name,
        highpass_hz=_number_arg(arguments, "highpass", DEFAULT_HIGHPASS_HZ),
        ceiling_dbfs=_ceiling_arg(arguments),
        fade_in_ms=_number_arg(arguments, "fade_in_ms", DEFAULT_FADE_IN_MS),
        fade_out_ms=_number_arg(arguments, "fade_out_ms", DEFAULT_FADE_OUT_MS),
    )
    return json.dumps(
        {
            "out": str(out_dir),
            "artifacts": report.get("artifacts", {}),
            "metrics": report.get("metrics"),
        },
        ensure_ascii=False,
        indent=2,
        default=str,
    )


TOOL_HANDLERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "synth": _tool_synth,
    "compare": _tool_compare,
    "repair": _tool_repair,
}


def _error_response(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }


def _success_response(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _handle_request(message: dict[str, Any]) -> dict[str, Any] | None:
    if message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
        if "id" not in message:
            return None
        return _error_response(message.get("id"), -32600, "Invalid Request")
    request_id = message.get("id")
    method = message["method"]
    params = message.get("params") or {}
    if not isinstance(params, dict):
        if request_id is None:
            return None
        return _error_response(request_id, -32602, "Invalid params")

    if method == "initialize":
        requested = params.get("protocolVersion")
        version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else "2024-11-05"
        return _success_response(
            request_id,
            {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": __version__},
                "instructions": (
                    "Deterministic offline SFX tools: synth renders raw/refined WAVs, "
                    "compare writes matched plots and metrics, repair cleans an input WAV."
                ),
            },
        )
    if request_id is None:
        # Notifications (for example notifications/initialized) need no reply.
        return None
    if method == "ping":
        return _success_response(request_id, {})
    if method == "tools/list":
        return _success_response(request_id, {"tools": TOOLS})
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(name, str) or name not in TOOL_HANDLERS:
            return _error_response(request_id, -32602, f"Unknown tool: {name!r}")
        if not isinstance(arguments, dict):
            return _error_response(request_id, -32602, "Tool arguments must be an object")
        try:
            text = TOOL_HANDLERS[name](arguments)
            is_error = False
        except (ToolArgumentError, GravewaveError, OSError, ValueError) as exc:
            text = f"error: {exc}"
            is_error = True
        return _success_response(
            request_id,
            {"content": [{"type": "text", "text": text}], "isError": is_error},
        )
    return _error_response(request_id, -32601, f"Method not found: {method}")


def _write_message(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def serve(stdin=None, stdout=None) -> int:
    """Serve newline-delimited JSON-RPC messages until EOF."""
    input_stream = stdin if stdin is not None else sys.stdin
    output_stream = stdout if stdout is not None else sys.stdout
    global _write_message

    def write(message: dict[str, Any]) -> None:
        output_stream.write(json.dumps(message, ensure_ascii=False) + "\n")
        output_stream.flush()

    original_writer = _write_message
    _write_message = write
    try:
        for line in input_stream:
            if not line.strip():
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                write(_error_response(None, -32700, f"Parse error: {exc}"))
                continue
            if not isinstance(message, dict):
                write(_error_response(None, -32600, "Invalid Request"))
                continue
            response = _handle_request(message)
            if response is not None:
                write(response)
    finally:
        _write_message = original_writer
    return 0


def main() -> int:
    return serve()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
