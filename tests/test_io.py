import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from gravewave_audio.errors import GravewaveError
from gravewave_audio.io import (
    AudioData,
    guard_not_input,
    pcm_bytes_to_float,
    read_wav,
    safe_join,
    safe_name,
    write_wav,
)


class IoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip_mono_pcm16(self):
        t = np.arange(4800) / 48000.0
        x = 0.5 * np.sin(2 * np.pi * 440 * t)
        audio = AudioData.from_mono(x, 48000)
        path = self.dir / "mono.wav"
        write_wav(path, audio)
        back = read_wav(path)
        self.assertEqual(back.sample_rate, 48000)
        self.assertEqual(back.channels, 1)
        self.assertEqual(back.n_samples, 4800)
        self.assertLess(np.max(np.abs(back.mono - x)), 2.0 / 32768.0)

    def test_roundtrip_stereo(self):
        samples = np.stack(
            [np.linspace(-0.5, 0.5, 1000), np.linspace(0.25, -0.25, 1000)], axis=1
        )
        audio = AudioData(samples, 44100)
        path = self.dir / "stereo.wav"
        write_wav(path, audio)
        back = read_wav(path)
        self.assertEqual(back.sample_rate, 44100)
        self.assertEqual(back.channels, 2)
        self.assertLess(np.max(np.abs(back.samples - samples)), 2.0 / 32768.0)

    def test_write_wav_is_atomic_and_leaves_no_temp_files(self):
        audio = AudioData.from_mono(np.zeros(100, dtype=np.float64), 48000)
        path = self.dir / "silence.wav"
        write_wav(path, audio)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["silence.wav"])

    def test_safe_join_rejects_traversal_and_absolute_paths(self):
        for bad in (
            "../evil.wav",
            "a/b.wav",
            "a\\b.wav",
            "",
            ".",
            "..",
            "/tmp/evil.wav",
            "x\x00.wav",
        ):
            with self.assertRaises(GravewaveError, msg=repr(bad)):
                safe_join(self.dir, bad)
        self.assertEqual(safe_join(self.dir, "raw.wav"), self.dir.resolve() / "raw.wav")

    def test_safe_name_validation(self):
        self.assertEqual(safe_name("keyboard_fixed-1"), "keyboard_fixed-1")
        for bad in ("", "../x", "a/b", ".hidden", "na me", "x.wav"):
            with self.assertRaises(GravewaveError, msg=repr(bad)):
                safe_name(bad)

    def test_guard_not_input_detects_same_resolved_path(self):
        target = self.dir / "a.wav"
        with self.assertRaises(GravewaveError):
            guard_not_input([self.dir / "sub" / ".." / "a.wav"], target)
        guard_not_input([self.dir / "other.wav"], target)

    def test_read_wav_rejects_missing_and_non_wav_files(self):
        with self.assertRaises(GravewaveError):
            read_wav(self.dir / "missing.wav")
        junk = self.dir / "junk.wav"
        junk.write_bytes(b"not a wave file at all")
        with self.assertRaises(GravewaveError):
            read_wav(junk)

    def test_output_files_get_umask_permissions(self):
        import os

        audio = AudioData.from_mono(np.zeros(100, dtype=np.float64), 48000)
        path = self.dir / "perm.wav"
        write_wav(path, audio)
        current = os.umask(0)
        os.umask(current)
        self.assertEqual(path.stat().st_mode & 0o777, 0o666 & ~current)

    def test_read_wav_rejects_truncated_data(self):
        t = np.arange(4800) / 48000.0
        path = self.dir / "trunc.wav"
        write_wav(path, AudioData.from_mono(0.4 * np.sin(2 * np.pi * 440 * t), 48000))
        data = path.read_bytes()
        path.write_bytes(data[:-200])
        with self.assertRaises(GravewaveError):
            read_wav(path)

    def test_pcm_bytes_to_float_widths(self):
        eight = pcm_bytes_to_float(bytes([0, 128, 255]), 1, 1)
        np.testing.assert_allclose(eight, [[-1.0], [0.0], [127.0 / 128.0]], atol=1e-6)

        sixteen = pcm_bytes_to_float(
            np.array([-32768, 0, 32767], dtype="<i2").tobytes(), 2, 1
        )
        np.testing.assert_allclose(
            sixteen, [[-1.0], [0.0], [32767.0 / 32768.0]], atol=1e-6
        )

        pcm24_neg = (-8388608).to_bytes(3, "little", signed=True)
        pcm24_pos = (8388607).to_bytes(3, "little", signed=True)
        pcm24_zero = (0).to_bytes(3, "little", signed=True)
        twenty_four = pcm_bytes_to_float(pcm24_neg + pcm24_zero + pcm24_pos, 3, 1)
        np.testing.assert_allclose(
            twenty_four, [[-1.0], [0.0], [8388607.0 / 8388608.0]], atol=1e-6
        )

        thirty_two = pcm_bytes_to_float(
            np.array([-2147483648, 0, 2147483647], dtype="<i4").tobytes(), 4, 1
        )
        np.testing.assert_allclose(
            thirty_two, [[-1.0], [0.0], [2147483647.0 / 2147483648.0]], atol=1e-6
        )


if __name__ == "__main__":
    unittest.main()
