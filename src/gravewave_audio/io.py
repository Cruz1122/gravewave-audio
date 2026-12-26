"""WAV I/O, audio container and safe atomic file writes."""

from __future__ import annotations

import hashlib
import io
import os
import re
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import GravewaveError

MAX_INPUT_BYTES = 256 * 1024 * 1024
MAX_CHANNELS = 32
MAX_SAMPLE_RATE = 384_000
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


@dataclass
class AudioData:
    """Float audio samples in [-1, 1], shape (n_samples, channels)."""

    samples: np.ndarray
    sample_rate: int

    def __post_init__(self) -> None:
        arr = np.asarray(self.samples, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2 or arr.shape[1] < 1:
            raise GravewaveError("audio samples must have shape (n_samples, channels)")
        if not np.all(np.isfinite(arr)):
            raise GravewaveError("audio samples must be finite")
        if isinstance(self.sample_rate, bool):
            raise GravewaveError("sample_rate must be a positive integer")
        try:
            sample_rate = int(self.sample_rate)
        except (TypeError, ValueError) as exc:
            raise GravewaveError("sample_rate must be a positive integer") from exc
        if sample_rate <= 0:
            raise GravewaveError("sample_rate must be a positive integer")
        self.samples = arr
        self.sample_rate = sample_rate

    @classmethod
    def from_mono(cls, samples, sample_rate: int) -> "AudioData":
        arr = np.asarray(samples, dtype=np.float64)
        if arr.ndim != 1:
            raise GravewaveError("from_mono expects a 1-D array")
        return cls(arr[:, None], sample_rate)

    @property
    def mono(self) -> np.ndarray:
        return self.samples.mean(axis=1)

    @property
    def n_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def channels(self) -> int:
        return int(self.samples.shape[1])

    @property
    def duration_seconds(self) -> float:
        return self.n_samples / float(self.sample_rate)


def pcm_bytes_to_float(raw: bytes, sampwidth: int, channels: int) -> np.ndarray:
    """Decode raw little-endian PCM bytes into float64 (frames, channels)."""
    if channels < 1:
        raise GravewaveError("channel count must be >= 1")
    if sampwidth == 1:
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
        flat = (arr - 128.0) / 128.0
    elif sampwidth == 2:
        if len(raw) % 2:
            raise GravewaveError("truncated 16-bit PCM data")
        flat = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sampwidth == 3:
        if len(raw) % 3:
            raise GravewaveError("truncated 24-bit PCM data")
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        vals = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
        flat = vals.astype(np.float64) / 8388608.0
    elif sampwidth == 4:
        if len(raw) % 4:
            raise GravewaveError("truncated 32-bit PCM data")
        flat = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise GravewaveError(f"unsupported PCM sample width: {sampwidth * 8} bit")
    if flat.size % channels:
        raise GravewaveError("PCM byte count is not a multiple of channel count")
    return flat.reshape(-1, channels)


def read_wav(path) -> AudioData:
    """Read an uncompressed PCM WAV (8/16/24/32-bit) into AudioData."""
    source = Path(path)
    if not source.is_file():
        raise GravewaveError(f"input WAV not found: {source}")
    try:
        size = source.stat().st_size
    except OSError as exc:
        raise GravewaveError(f"cannot stat input WAV {source.name}: {exc}") from exc
    if size > MAX_INPUT_BYTES:
        raise GravewaveError(
            f"input WAV is too large ({size} bytes > {MAX_INPUT_BYTES} bytes)"
        )
    try:
        with wave.open(str(source), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            comptype = wf.getcomptype()
            if comptype != "NONE":
                raise GravewaveError(
                    "compressed WAV is not supported; export uncompressed PCM WAV"
                )
            if channels < 1 or channels > MAX_CHANNELS:
                raise GravewaveError(f"unsupported channel count: {channels}")
            if sample_rate <= 0 or sample_rate > MAX_SAMPLE_RATE:
                raise GravewaveError(f"unsupported sample rate: {sample_rate}")
            if n_frames <= 0:
                raise GravewaveError(f"input WAV has no audio frames: {source.name}")
            raw = wf.readframes(n_frames)
    except GravewaveError:
        raise
    except (wave.Error, EOFError, OSError, ValueError) as exc:
        raise GravewaveError(f"cannot read WAV {source.name}: {exc}") from exc
    expected_bytes = n_frames * channels * sampwidth
    if len(raw) < expected_bytes:
        raise GravewaveError(
            f"truncated WAV data in {source.name}: expected {expected_bytes} "
            f"bytes, found {len(raw)}"
        )
    samples = pcm_bytes_to_float(raw, sampwidth, channels)
    if samples.shape[0] == 0:
        raise GravewaveError(f"input WAV has no audio frames: {source.name}")
    return AudioData(samples, sample_rate)


def _encode_pcm16(audio: AudioData) -> bytes:
    pcm = np.clip(np.rint(audio.samples * 32768.0), -32768, 32767).astype("<i2")
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(audio.channels)
        wf.setsampwidth(2)
        wf.setframerate(audio.sample_rate)
        wf.writeframes(pcm.tobytes())
    return bio.getvalue()


def ensure_output_dir(directory) -> Path:
    """Create the directory if needed and reject regular files."""
    path = Path(directory)
    if path.exists() and not path.is_dir():
        raise GravewaveError(f"output path is not a directory: {path}")
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise GravewaveError(f"cannot create output directory {path}: {exc}") from exc
    if not path.is_dir():
        raise GravewaveError(f"output path is not a directory: {path}")
    return path.resolve()


def safe_join(directory, filename: str) -> Path:
    """Resolve filename as a single child of directory; reject traversal."""
    if (
        not isinstance(filename, str)
        or filename in ("", ".", "..")
        or "\x00" in filename
        or "/" in filename
        or "\\" in filename
        or Path(filename).is_absolute()
        or Path(filename).name != filename
    ):
        raise GravewaveError(f"unsafe file name: {filename!r}")
    base = ensure_output_dir(directory)
    target = (base / filename).resolve()
    if target.parent != base:
        raise GravewaveError(f"unsafe file name: {filename!r}")
    return target


def safe_name(stem: str) -> str:
    """Validate a bare output stem (letters, digits, '_' and '-')."""
    if not isinstance(stem, str) or not _NAME_RE.match(stem):
        raise GravewaveError(
            f"invalid output name: {stem!r} (use letters, digits, '_' or '-')"
        )
    return stem


def default_file_mode() -> int:
    """Permission bits for new artifacts, respecting the process umask."""
    current = os.umask(0)
    os.umask(current)
    return 0o666 & ~current


def guard_not_input(input_paths, target_path) -> None:
    """Refuse to write over any input file."""
    resolved_target = Path(target_path).resolve()
    for source in input_paths:
        if Path(source).resolve() == resolved_target:
            raise GravewaveError(
                f"refusing to overwrite input file: {Path(source).name}"
            )


def atomic_write_bytes(target, data: bytes) -> Path:
    """Write bytes to a temp file in the same directory, then replace atomically."""
    target_path = Path(target)
    parent = target_path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise GravewaveError(f"cannot create directory {parent}: {exc}") from exc
    if not parent.is_dir():
        raise GravewaveError(f"output directory is not a directory: {parent}")
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-gravewave-", dir=str(parent))
    try:
        os.chmod(tmp_name, default_file_mode())
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target_path


def atomic_write_text(target, text: str) -> Path:
    return atomic_write_bytes(target, text.encode("utf-8"))


def copy_file_atomic(source, target) -> Path:
    source_path = Path(source)
    try:
        data = source_path.read_bytes()
    except OSError as exc:
        raise GravewaveError(f"cannot read {source_path.name}: {exc}") from exc
    return atomic_write_bytes(target, data)


def write_wav(path, audio: AudioData) -> Path:
    """Write AudioData as 16-bit PCM WAV atomically."""
    return atomic_write_bytes(path, _encode_pcm16(audio))


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
