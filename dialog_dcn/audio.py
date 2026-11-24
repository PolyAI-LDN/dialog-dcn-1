"""Audio loading: everything the model sees is 16 kHz mono float32."""

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000


def to_model_audio(wav: np.ndarray, sample_rate: int) -> np.ndarray:
    """Downmix to mono and resample to 16 kHz."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        g = gcd(sample_rate, SAMPLE_RATE)
        wav = resample_poly(wav, SAMPLE_RATE // g, sample_rate // g).astype(np.float32)
    return wav


def load_audio(path: str | Path) -> np.ndarray:
    wav, sample_rate = sf.read(str(path), dtype="float32")
    return to_model_audio(wav, sample_rate)


def pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
