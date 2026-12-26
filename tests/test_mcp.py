"""MCP stdio contract tests for Gravewave Audio."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def run_mcp(messages, cwd=None):
    payload = "".join(json.dumps(message) + "\n" for message in messages)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-m", "gravewave_audio.mcp"],
        input=payload,
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return proc


def parse_responses(proc):
    assert proc.returncode == 0, proc.stderr
    responses = {}
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        message = json.loads(line)
        if "id" in message:
            responses[message["id"]] = message
    return responses


class McpTests(unittest.TestCase):
    def test_initialize_lists_core_tools_and_runs_synth_compare_repair(self):
        with tempfile.TemporaryDirectory() as raw_dir:
            base = Path(raw_dir)
            messages = [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "1"},
                    },
                },
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "synth",
                        "arguments": {
                            "preset": "keyboard",
                            "seed": 7,
                            "out": str(base / "synth"),
                        },
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "compare",
                        "arguments": {
                            "before": str(base / "synth" / "raw.wav"),
                            "after": str(base / "synth" / "refined.wav"),
                            "out": str(base / "cmp"),
                        },
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "repair",
                        "arguments": {
                            "input": str(base / "synth" / "raw.wav"),
                            "out": str(base / "repair"),
                        },
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {"name": "repair", "arguments": {}},
                },
            ]
            proc = run_mcp(messages)
            responses = parse_responses(proc)

            init = responses[1]["result"]
            self.assertEqual(init["protocolVersion"], "2024-11-05")
            self.assertEqual(init["serverInfo"]["name"], "gravewave-audio")
            self.assertIn("tools", init["capabilities"])

            tools = {tool["name"]: tool for tool in responses[2]["result"]["tools"]}
            self.assertTrue({"synth", "compare", "repair"}.issubset(tools))
            self.assertIn("inputSchema", tools["synth"])

            self.assertFalse(responses[3]["result"]["isError"])
            self.assertTrue((base / "synth" / "raw.wav").is_file())
            self.assertTrue((base / "synth" / "refined.wav").is_file())
            self.assertTrue((base / "synth" / "render.json").is_file())

            self.assertFalse(responses[4]["result"]["isError"])
            self.assertTrue((base / "cmp" / "spectrogram.png").is_file())
            self.assertTrue((base / "cmp" / "compare.json").is_file())

            self.assertFalse(responses[5]["result"]["isError"])
            self.assertTrue((base / "repair" / "repaired.wav").is_file())
            self.assertTrue((base / "repair" / "repaired.json").is_file())

            self.assertTrue(responses[6]["result"]["isError"])
            self.assertTrue(responses[6]["result"]["content"])

    def test_protocol_errors_leave_stdout_json_only(self):
        proc = run_mcp(
            [
                {"jsonrpc": "2.0", "id": 1, "method": "unknown/method"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "nope", "arguments": {}}},
            ]
        )
        responses = parse_responses(proc)
        self.assertEqual(responses[1]["error"]["code"], -32601)
        self.assertIn("error", responses[2])


if __name__ == "__main__":
    unittest.main()
