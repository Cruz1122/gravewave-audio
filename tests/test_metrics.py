import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from gravewave_audio.io import AudioData
from gravewave_audio.metrics import (
    BANDS,
    CLIP_THRESHOLD,
    DB_FLOOR,
    analyze,
    count_clip_events,
    count_clipped_samples,
    detect_transients,
)

SR = 48000


def mono(x):
    return AudioData.from_mono(np.asarray(x, dtype=np.float64), SR)


class MetricsTests(unittest.TestCase):
    def test_silence_metrics_use_documented_floor(self):
        m = analyze(mono(np.zeros(SR // 2)))
        self.assertEqual(m["clipped_samples"], 0)
        self.assertEqual(m["clip_events"], 0)
        self.assertEqual(m["rms_dbfs"], DB_FLOOR)
        self.assertEqual(m["peak_dbfs"], DB_FLOOR)
        self.assertEqual(m["dc_offset"], 0.0)
        self.assertEqual(m["length_samples"], SR // 2)
        self.assertAlmostEqual(m["length_seconds"], 0.5)
        self.assertEqual(m["sample_rate"], SR)
        self.assertEqual(m["channels"], 1)
        for band, _lo, _hi in BANDS:
            self.assertEqual(m["band_energy_dbfs"][band], DB_FLOOR)
        self.assertEqual(m["transients"]["count"], 0)
        self.assertEqual(m["transients"]["onset_times_seconds"], [])

    def test_half_scale_sine_lands_in_mid_band(self):
        t = np.arange(SR) / SR
        x = 0.5 * np.sin(2 * np.pi * 1000 * t)
        m = analyze(mono(x))
        self.assertAlmostEqual(m["peak_dbfs"], 20 * math.log10(0.5), places=2)
        self.assertAlmostEqual(
            m["rms_dbfs"], 20 * math.log10(0.5 / math.sqrt(2)), places=2
        )
        bands = m["band_energy_dbfs"]
        self.assertAlmostEqual(bands["mid_250_2000"], m["rms_dbfs"], places=1)
        self.assertLess(bands["sub_20_60"], DB_FLOOR + 1.0)
        self.assertLess(bands["air_8000_nyquist"], m["rms_dbfs"] - 40.0)

    def test_band_energies_partition_total_power_above_20hz(self):
        t = np.arange(SR) / SR
        x = 0.2 * np.sin(2 * np.pi * 1000 * t) + 0.1 * np.sin(2 * np.pi * 9000 * t)
        m = analyze(mono(x))
        bands = m["band_energy_dbfs"]
        total_linear = (
            10 ** (bands["mid_250_2000"] / 10)
            + 10 ** (bands["high_2000_8000"] / 10)
            + 10 ** (bands["air_8000_nyquist"] / 10)
        )
        self.assertAlmostEqual(
            10 * math.log10(total_linear),
            10 * math.log10((0.2**2 + 0.1**2) / 2),
            places=2,
        )

    def test_clip_count_and_events(self):
        x = np.array([0.0, 1.0, 1.0, 0.5, -1.0, -0.99997, 0.0, CLIP_THRESHOLD, 0.2])
        self.assertEqual(count_clipped_samples(x), 5)
        self.assertEqual(count_clip_events(x), 3)

    def test_clip_count_on_stereo_sums_channel_samples(self):
        samples = np.array(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.2, -1.0]], dtype=np.float64
        )
        audio = AudioData(samples, SR)
        m = analyze(audio)
        self.assertEqual(m["clipped_samples"], 4)
        self.assertEqual(m["clip_events"], 3)

    def test_detect_transients_on_two_clicks(self):
        x = np.zeros(SR)
        k = np.arange(600)
        burst = 0.6 * np.exp(-k / 240.0) * np.sin(2 * np.pi * 2000 * k / SR)
        for onset in (0.20, 0.80):
            i = int(onset * SR)
            x[i : i + 600] += burst
        res = detect_transients(x, SR)
        self.assertEqual(res["count"], 2)
        self.assertAlmostEqual(res["onset_times_seconds"][0], 0.20, delta=0.02)
        self.assertAlmostEqual(res["onset_times_seconds"][1], 0.80, delta=0.02)
        self.assertGreater(res["max_rise_db"], 6.0)

    def test_analyze_is_deterministic(self):
        rng = np.random.default_rng(1234)
        x = rng.standard_normal(SR // 2) * 0.1
        a = analyze(mono(x))
        b = analyze(mono(x.copy()))
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
