import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from gravewave_audio import __version__
from gravewave_audio.cli import main


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def test_end_to_end_synth_compare_repair(self):
        with tempfile.TemporaryDirectory() as raw_dir:
            base = Path(raw_dir)
            code, out, err = run_cli(
                ["synth", "--preset", "keyboard", "--seed", "7", "--out", str(base / "synth")]
            )
            self.assertEqual(code, 0, err)
            self.assertIn("raw.wav", out)
            self.assertIn("refined.wav", out)
            raw = base / "synth" / "raw.wav"
            refined = base / "synth" / "refined.wav"
            self.assertTrue(raw.is_file())
            self.assertTrue(refined.is_file())
            self.assertTrue((base / "synth" / "render.json").is_file())

            code, out, err = run_cli(
                ["compare", str(raw), str(refined), "--out", str(base / "cmp")]
            )
            self.assertEqual(code, 0, err)
            for name in (
                "compare.json",
                "waveform.png",
                "spectrogram.png",
                "before.wav",
                "after.wav",
            ):
                self.assertTrue((base / "cmp" / name).is_file(), name)

            code, out, err = run_cli(["repair", str(raw), "--out", str(base / "repair")])
            self.assertEqual(code, 0, err)
            self.assertTrue((base / "repair" / "repaired.wav").is_file())
            self.assertTrue((base / "repair" / "repaired.json").is_file())
            report = json.loads((base / "repair" / "repaired.json").read_text())
            self.assertEqual(report["metrics"]["after"]["clipped_samples"], 0)

    def test_repair_off_ceiling_and_custom_name(self):
        with tempfile.TemporaryDirectory() as raw_dir:
            base = Path(raw_dir)
            run_cli(
                ["synth", "--preset", "typewriter", "--seed", "3", "--out", str(base / "s")]
            )
            raw = base / "s" / "raw.wav"
            code, out, err = run_cli(
                [
                    "repair",
                    str(raw),
                    "--out",
                    str(base / "r"),
                    "--name",
                    "cleaned",
                    "--highpass",
                    "0",
                    "--ceiling-dbfs",
                    "off",
                    "--fade-in-ms",
                    "0",
                    "--fade-out-ms",
                    "0",
                ]
            )
            self.assertEqual(code, 0, err)
            self.assertTrue((base / "r" / "cleaned.wav").is_file())
            report = json.loads((base / "r" / "cleaned.json").read_text())
            self.assertEqual(report["settings"]["highpass_hz"], 0.0)
            self.assertIsNone(report["settings"]["ceiling_dbfs"])
            self.assertEqual(report["settings"]["fade_in_ms"], 0.0)
            self.assertEqual(report["settings"]["fade_out_ms"], 0.0)

    def test_errors_exit_2_without_traceback(self):
        with tempfile.TemporaryDirectory() as raw_dir:
            base = Path(raw_dir)
            code, out, err = run_cli(
                ["synth", "--preset", "nope", "--seed", "7", "--out", str(base / "x")]
            )
            self.assertEqual(code, 2)
            self.assertIn("error", err.lower())
            self.assertNotIn("Traceback", err)

            code, out, err = run_cli(
                [
                    "compare",
                    str(base / "missing.wav"),
                    str(base / "missing2.wav"),
                    "--out",
                    str(base / "c"),
                ]
            )
            self.assertEqual(code, 2)
            self.assertNotIn("Traceback", err)

            bad_out = base / "file.txt"
            bad_out.write_text("x")
            code, out, err = run_cli(
                ["synth", "--preset", "keyboard", "--seed", "7", "--out", str(bad_out)]
            )
            self.assertEqual(code, 2)
            self.assertIn("error", err.lower())
            self.assertNotIn("Traceback", err)

            code, out, err = run_cli(["synth", "--preset", "keyboard", "--seed", "-3", "--out", str(base / "n")])
            self.assertEqual(code, 2)

    def test_module_entrypoint_and_version(self):
        with tempfile.TemporaryDirectory() as raw_dir:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "gravewave_audio",
                    "synth",
                    "--preset",
                    "keyboard",
                    "--seed",
                    "7",
                    "--out",
                    str(Path(raw_dir) / "s"),
                ],
                capture_output=True,
                text=True,
                env=env,
                cwd=raw_dir,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue((Path(raw_dir) / "s" / "raw.wav").is_file())
            proc = subprocess.run(
                [sys.executable, "-m", "gravewave_audio", "--version"],
                capture_output=True,
                text=True,
                env=env,
                cwd=raw_dir,
            )
            self.assertEqual(proc.returncode, 0)
            self.assertIn(__version__, proc.stdout)
        self.assertRegex(__version__, r"^\d+\.\d+\.\d+$")


if __name__ == "__main__":
    unittest.main()
