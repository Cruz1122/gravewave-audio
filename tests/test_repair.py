import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from gravewave_audio.errors import GravewaveError
from gravewave_audio.io import AudioData, read_wav, write_wav
from gravewave_audio.metrics import analyze
from gravewave_audio.repair import repair_file

SR = 48000


def problem_audio():
    n = SR
    t = np.arange(n) / SR
    x = 0.15 * np.cos(2 * np.pi * 25 * t) + 0.05 * np.cos(2 * np.pi * 45 * t + 0.5)
    for onset in (0.25, 0.6):
        i = int(onset * SR)
        length = 2400
        k = np.arange(length)
        burst = 0.5 * np.exp(-k / 480.0) * np.sin(2 * np.pi * 1800 * k / SR)
        x[i : i + length] += burst
    x = np.clip(x, -1.0, 1.0)
    x[1000] = 1.0
    x[1001] = 1.0
    x[5000] = -1.0
    return AudioData.from_mono(x, SR)


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.src = self.dir / "problem.wav"
        write_wav(self.src, problem_audio())
        self.src_hash = hashlib.sha256(self.src.read_bytes()).hexdigest()

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_repair_fixes_rumble_clipping_and_boundaries(self):
        out = self.dir / "fixed"
        report = repair_file(self.src, out)
        self.assertEqual(hashlib.sha256(self.src.read_bytes()).hexdigest(), self.src_hash)
        self.assertTrue((out / "repaired.wav").is_file())
        self.assertTrue((out / "repaired.json").is_file())
        before = report["metrics"]["before"]
        after = report["metrics"]["after"]
        self.assertGreater(before["clipped_samples"], 0)
        self.assertEqual(
            before["clipped_samples"], analyze(read_wav(self.src))["clipped_samples"]
        )
        self.assertEqual(after["clipped_samples"], 0)
        self.assertLessEqual(after["peak_dbfs"], -1.0 + 0.02)
        self.assertGreater(
            before["band_energy_dbfs"]["sub_20_60"],
            after["band_energy_dbfs"]["sub_20_60"] + 10.0,
        )
        self.assertEqual(after["length_samples"], before["length_samples"])
        self.assertEqual(after["sample_rate"], before["sample_rate"])
        self.assertEqual(after["channels"], before["channels"])
        fixed = read_wav(out / "repaired.wav")
        original = read_wav(self.src)
        self.assertEqual(fixed.samples.shape, original.samples.shape)
        self.assertLess(abs(float(fixed.samples[0, 0])), 1e-4)
        self.assertLess(abs(float(fixed.samples[-1, 0])), 1e-4)
        self.assertGreater(abs(float(original.samples[0, 0])), 1e-2)
        self.assertEqual(report["input"]["sha256"], self.src_hash)
        self.assertEqual(report["input"]["name"], "problem.wav")
        self.assertEqual(report["output"]["name"], "repaired.wav")
        self.assertEqual(report["settings"]["highpass_hz"], 60.0)
        self.assertEqual(report["settings"]["ceiling_dbfs"], -1.0)
        self.assertEqual(report["settings"]["fade_in_ms"], 3.0)
        self.assertEqual(report["settings"]["fade_out_ms"], 8.0)
        self.assertEqual(report["delta"]["clipped_samples"], -before["clipped_samples"])
        self.assertEqual(
            json.loads((out / "repaired.json").read_text()), report
        )

    def test_repair_is_deterministic(self):
        r1 = repair_file(self.src, self.dir / "r1", name="fixed")
        r2 = repair_file(self.src, self.dir / "r2", name="fixed")
        self.assertEqual(r1, r2)
        self.assertEqual(
            (self.dir / "r1" / "fixed.wav").read_bytes(),
            (self.dir / "r2" / "fixed.wav").read_bytes(),
        )
        self.assertEqual(
            (self.dir / "r1" / "fixed.json").read_text(),
            (self.dir / "r2" / "fixed.json").read_text(),
        )

    def test_repair_corrections_can_be_disabled(self):
        out = self.dir / "raw"
        report = repair_file(
            self.src,
            out,
            highpass_hz=0.0,
            fade_in_ms=0.0,
            fade_out_ms=0.0,
            ceiling_dbfs=None,
        )
        before = report["metrics"]["before"]
        after = report["metrics"]["after"]
        self.assertLess(
            abs(
                before["band_energy_dbfs"]["sub_20_60"]
                - after["band_energy_dbfs"]["sub_20_60"]
            ),
            0.5,
        )
        self.assertEqual(after["clipped_samples"], before["clipped_samples"])
        fixed = read_wav(out / "repaired.wav")
        original = read_wav(self.src)
        self.assertGreater(abs(float(fixed.samples[0, 0])), 1e-2)
        self.assertGreater(abs(float(fixed.samples[-1, 0])), 1e-2)
        self.assertEqual(fixed.samples.tobytes(), original.samples.tobytes())
        self.assertIsNone(report["settings"]["ceiling_dbfs"])

    def test_highpass_only_keeps_clipping_visible(self):
        out = self.dir / "hp"
        report = repair_file(
            self.src, out, fade_in_ms=0.0, fade_out_ms=0.0, ceiling_dbfs=None
        )
        before = report["metrics"]["before"]
        after = report["metrics"]["after"]
        # Zero-phase filtering can reshape full-scale samples; only the ceiling
        # correction guarantees zero clipped samples. With it disabled, clipping
        # must remain visible in the reported after-metrics.
        self.assertGreater(after["clipped_samples"], 0)
        self.assertIsNone(report["settings"]["ceiling_dbfs"])
        self.assertGreater(
            before["band_energy_dbfs"]["sub_20_60"],
            after["band_energy_dbfs"]["sub_20_60"] + 10.0,
        )

    def test_repair_refuses_to_overwrite_input(self):
        with self.assertRaises(GravewaveError):
            repair_file(self.src, self.dir, name="problem")
        self.assertEqual(hashlib.sha256(self.src.read_bytes()).hexdigest(), self.src_hash)
        self.assertFalse((self.dir / "problem.json").exists())

    def test_repair_validation(self):
        with self.assertRaises(GravewaveError):
            repair_file(self.src, self.dir / "v1", highpass_hz=-1.0)
        with self.assertRaises(GravewaveError):
            repair_file(self.src, self.dir / "v2", highpass_hz=25000.0)
        with self.assertRaises(GravewaveError):
            repair_file(self.src, self.dir / "v3", ceiling_dbfs=3.0)
        with self.assertRaises(GravewaveError):
            repair_file(self.src, self.dir / "v4", ceiling_dbfs=-0.05)
        with self.assertRaises(GravewaveError):
            repair_file(
                self.src, self.dir / "v5", fade_in_ms=600.0, fade_out_ms=600.0
            )
        with self.assertRaises(GravewaveError):
            repair_file(self.src, self.dir / "v6", name="../escape")
        with self.assertRaises(GravewaveError):
            repair_file(self.src, self.dir / "v7", name="")


if __name__ == "__main__":
    unittest.main()
