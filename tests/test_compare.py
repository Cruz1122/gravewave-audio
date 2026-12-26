import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from gravewave_audio.compare import (
    compare_files,
    compute_pair_plot_context,
    spectrogram_db,
)
from gravewave_audio.io import AudioData, write_wav

SR = 48000


def tone(sr, seconds, freq, amp, channels=1):
    t = np.arange(int(round(sr * seconds))) / sr
    x = amp * np.sin(2 * np.pi * freq * t)
    arr = np.repeat(x[:, None], channels, axis=1)
    return AudioData(arr, sr)


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.before = self.dir / "before_src.wav"
        self.after = self.dir / "after_src.wav"
        write_wav(self.before, tone(SR, 0.5, 1000, 0.5))
        write_wav(self.after, tone(SR, 0.5, 1000, 0.25))

    def tearDown(self):
        self.tmp.cleanup()

    def test_compare_writes_required_artifacts_and_metrics(self):
        out = self.dir / "cmp"
        report = compare_files(self.before, self.after, out)
        for name in (
            "compare.json",
            "waveform.png",
            "spectrogram.png",
            "before.wav",
            "after.wav",
        ):
            path = out / name
            self.assertTrue(path.is_file(), name)
            self.assertGreater(path.stat().st_size, 100, name)
        for png in ("waveform.png", "spectrogram.png"):
            self.assertEqual((out / png).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual((out / "compare.json").read_text(), json.dumps(report, indent=2) + "\n")
        for side in ("before", "after"):
            m = report[side]
            for key in (
                "length_samples",
                "length_seconds",
                "sample_rate",
                "channels",
                "rms_dbfs",
                "peak_dbfs",
                "crest_db",
                "clipped_samples",
                "clip_events",
                "band_energy_dbfs",
                "transients",
            ):
                self.assertIn(key, m)
            self.assertIn("count", m["transients"])
        self.assertEqual(report["before"]["name"], "before_src.wav")
        self.assertEqual(report["after"]["name"], "after_src.wav")
        self.assertAlmostEqual(
            report["before"]["peak_dbfs"], 20 * np.log10(0.5), delta=0.1
        )
        self.assertAlmostEqual(report["delta"]["peak_dbfs"], -6.02, delta=0.1)
        self.assertAlmostEqual(report["delta"]["rms_dbfs"], -6.02, delta=0.1)
        self.assertEqual(report["delta"]["clipped_samples"], 0)
        self.assertEqual(report["paired"]["db_scale_dbfs"], [-110.0, 0.0])
        self.assertEqual((out / "before.wav").read_bytes(), self.before.read_bytes())
        self.assertEqual((out / "after.wav").read_bytes(), self.after.read_bytes())
        self.assertEqual(report["artifacts"]["metrics"], "compare.json")

    def test_shared_plot_context_uses_same_physical_scales(self):
        b = tone(SR, 0.5, 1000, 0.5)
        a = tone(44100, 0.8, 1000, 0.25, channels=2)
        ctx = compute_pair_plot_context(b, a)
        self.assertAlmostEqual(ctx["time_limit_s"], 0.8)
        self.assertGreaterEqual(ctx["amplitude_limit_full_scale"], 0.5)
        self.assertLess(ctx["amplitude_limit_full_scale"], 0.6)
        self.assertEqual(ctx["frequency_limit_hz"], 20000.0)
        self.assertEqual(ctx["db_scale_dbfs"], [-110.0, 0.0])

    def test_spectrogram_db_is_referenced_to_full_scale(self):
        audio = tone(SR, 0.5, 1000, 1.0)
        freqs, times, db = spectrogram_db(audio.mono, SR)
        self.assertGreater(freqs.max(), 20000)
        self.assertEqual(db.shape, (freqs.size, times.size))
        idx = int(np.argmin(np.abs(freqs - 1000.0)))
        peak = float(db[idx - 1 : idx + 2, :].max())
        self.assertAlmostEqual(peak, 0.0, delta=1.5)
        self.assertLessEqual(float(db.max()), 0.5)

    def test_mismatched_rate_channels_and_length_compare(self):
        a2 = self.dir / "a2.wav"
        b2 = self.dir / "b2.wav"
        write_wav(a2, tone(44100, 0.7, 880, 0.3, channels=2))
        write_wav(b2, tone(SR, 0.4, 880, 0.6))
        out = self.dir / "cmp2"
        report = compare_files(a2, b2, out)
        self.assertEqual(report["before"]["sample_rate"], 44100)
        self.assertEqual(report["before"]["channels"], 2)
        self.assertEqual(report["after"]["channels"], 1)
        self.assertAlmostEqual(report["paired"]["time_limit_s"], 0.7)
        self.assertEqual(report["paired"]["frequency_limit_hz"], 20000.0)
        self.assertTrue((out / "waveform.png").is_file())
        self.assertTrue((out / "spectrogram.png").is_file())

    def test_compare_is_deterministic(self):
        r1 = compare_files(self.before, self.after, self.dir / "c1")
        r2 = compare_files(self.before, self.after, self.dir / "c2")
        self.assertEqual(json.dumps(r1, sort_keys=True), json.dumps(r2, sort_keys=True))
        for name in ("compare.json", "waveform.png", "spectrogram.png"):
            h1 = hashlib.sha256((self.dir / "c1" / name).read_bytes()).hexdigest()
            h2 = hashlib.sha256((self.dir / "c2" / name).read_bytes()).hexdigest()
            self.assertEqual(h1, h2, name)

    def test_compare_does_not_overwrite_inputs_named_like_playback_files(self):
        same = self.dir / "same"
        same.mkdir()
        before = same / "before.wav"
        after = same / "after.wav"
        write_wav(before, tone(SR, 0.3, 1000, 0.5))
        write_wav(after, tone(SR, 0.3, 1000, 0.25))
        hb = hashlib.sha256(before.read_bytes()).hexdigest()
        ha = hashlib.sha256(after.read_bytes()).hexdigest()
        report = compare_files(before, after, same)
        self.assertEqual(hashlib.sha256(before.read_bytes()).hexdigest(), hb)
        self.assertEqual(hashlib.sha256(after.read_bytes()).hexdigest(), ha)
        self.assertTrue((same / "compare.json").is_file())
        self.assertEqual(report["artifacts"]["playback_before"], "before.wav")
        self.assertEqual(report["artifacts"]["playback_after"], "after.wav")

    def test_plot_artifacts_get_umask_permissions(self):
        import os

        out = self.dir / "perms"
        compare_files(self.before, self.after, out)
        current = os.umask(0)
        os.umask(current)
        expected = 0o666 & ~current
        for name in ("compare.json", "waveform.png", "spectrogram.png", "before.wav"):
            self.assertEqual((out / name).stat().st_mode & 0o777, expected, name)


if __name__ == "__main__":
    unittest.main()
