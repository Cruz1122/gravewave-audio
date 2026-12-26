import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from gravewave_audio.errors import GravewaveError
from gravewave_audio.metrics import analyze
from gravewave_audio.synth import (
    SAMPLE_RATE,
    SUPPORTED_PRESETS,
    render_preset,
    render_to_directory,
)


class SynthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.render = render_preset("keyboard", 7)

    def test_supported_presets_and_guards(self):
        self.assertEqual(set(SUPPORTED_PRESETS), {"keyboard", "typewriter"})
        typewriter = render_preset("typewriter", 7)
        self.assertEqual(typewriter.sample_rate, SAMPLE_RATE)
        self.assertGreater(typewriter.event_count, 4)
        with self.assertRaises(GravewaveError):
            render_preset("ocarina", 7)
        with self.assertRaises(GravewaveError):
            render_preset("keyboard", -1)
        with self.assertRaises(GravewaveError):
            render_preset("keyboard", True)

    def test_raw_and_refined_share_timing_and_length(self):
        r = self.render
        self.assertEqual(r.sample_rate, 48000)
        self.assertEqual(r.raw.sample_rate, 48000)
        self.assertEqual(r.raw.samples.shape, r.refined.samples.shape)
        self.assertEqual(r.raw.channels, 1)
        self.assertEqual(r.length_samples, r.raw.n_samples)
        self.assertGreaterEqual(r.event_count, 9)
        self.assertLessEqual(r.event_count, 12)
        self.assertAlmostEqual(r.length_seconds, r.raw.n_samples / 48000.0)
        self.assertGreater(r.length_seconds, 1.0)
        self.assertLess(r.length_seconds, 5.0)

    def test_no_hard_clipping_in_either_version(self):
        mr = analyze(self.render.raw)
        mf = analyze(self.render.refined)
        self.assertEqual(mr["clipped_samples"], 0)
        self.assertEqual(mf["clipped_samples"], 0)
        self.assertLess(mr["peak_dbfs"], -0.5)
        self.assertLess(mf["peak_dbfs"], -0.9)
        self.assertGreater(mf["peak_dbfs"], -1.2)

    def test_refined_removes_raw_rumble_and_hard_boundaries(self):
        mr = analyze(self.render.raw)
        mf = analyze(self.render.refined)
        self.assertGreater(
            mr["band_energy_dbfs"]["sub_20_60"],
            mf["band_energy_dbfs"]["sub_20_60"] + 10.0,
        )
        self.assertGreater(abs(float(self.render.raw.samples[0, 0])), 1e-3)
        self.assertGreater(abs(float(self.render.raw.samples[-1, 0])), 1e-3)
        self.assertLess(abs(float(self.render.refined.samples[0, 0])), 1e-6)
        self.assertLess(abs(float(self.render.refined.samples[-1, 0])), 1e-6)

    def test_both_versions_have_transients_and_differ(self):
        mr = analyze(self.render.raw)
        mf = analyze(self.render.refined)
        self.assertGreaterEqual(mr["transients"]["count"], 4)
        self.assertGreaterEqual(mf["transients"]["count"], 4)
        self.assertFalse(
            np.array_equal(self.render.raw.samples, self.render.refined.samples)
        )
        self.assertGreater(abs(mr["rms_dbfs"] - mf["rms_dbfs"]), 0.2)

    def test_refined_is_broadband_not_a_single_sustained_tone(self):
        spec = np.abs(np.fft.rfft(self.render.refined.mono)) ** 2
        self.assertLess(float(spec.max() / spec.sum()), 0.15)
        bands = analyze(self.render.refined)["band_energy_dbfs"]
        for band in ("low_60_250", "mid_250_2000", "high_2000_8000"):
            self.assertGreater(bands[band], -70.0)

    def test_same_seed_replays_exactly_and_different_seed_differs(self):
        again = render_preset("keyboard", 7)
        self.assertTrue(np.array_equal(self.render.raw.samples, again.raw.samples))
        self.assertTrue(
            np.array_equal(self.render.refined.samples, again.refined.samples)
        )
        other = render_preset("keyboard", 8)
        self.assertFalse(np.array_equal(self.render.raw.samples, other.raw.samples))
        self.assertFalse(
            np.array_equal(self.render.refined.samples, other.refined.samples)
        )

    def test_render_to_directory_is_byte_deterministic(self):
        with tempfile.TemporaryDirectory() as raw_dir:
            base = Path(raw_dir)
            m1 = render_to_directory("keyboard", 7, base / "a")
            m2 = render_to_directory("keyboard", 7, base / "b")
            for name in ("raw.wav", "refined.wav", "render.json"):
                h1 = hashlib.sha256((base / "a" / name).read_bytes()).hexdigest()
                h2 = hashlib.sha256((base / "b" / name).read_bytes()).hexdigest()
                self.assertEqual(h1, h2, name)
            manifest = json.loads((base / "a" / "render.json").read_text())
            self.assertEqual(manifest["preset"], "keyboard")
            self.assertEqual(manifest["seed"], 7)
            self.assertEqual(manifest["sample_rate"], 48000)
            self.assertEqual(
                manifest["files"]["raw"]["sha256"], m1["files"]["raw"]["sha256"]
            )
            self.assertEqual(m1, m2)
            self.assertEqual(sorted(p.name for p in (base / "a").iterdir()),
                             ["raw.wav", "refined.wav", "render.json"])


if __name__ == "__main__":
    unittest.main()
