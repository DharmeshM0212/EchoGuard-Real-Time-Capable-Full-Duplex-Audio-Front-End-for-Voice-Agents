from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
from .utils import normalize_audio, sec_to_samples


def read_wav_mono(path, target_sample_rate):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    x, sr = sf.read(path, always_2d=False)

    if x.ndim == 2:
        x = np.mean(x, axis=1)

    x = np.asarray(x, dtype=np.float32)

    if sr != target_sample_rate:
        g = gcd(sr, target_sample_rate)
        up = target_sample_rate // g
        down = sr // g
        x = resample_poly(x, up, down).astype(np.float32)
        sr = target_sample_rate

    return normalize_audio(x, 0.75), sr


def fit_duration(x, duration_sec, sample_rate):
    x = np.asarray(x, dtype=np.float32)
    n = sec_to_samples(duration_sec, sample_rate)

    if x.size == n:
        return x

    if x.size > n:
        return x[:n].astype(np.float32)

    y = np.zeros(n, dtype=np.float32)
    y[:x.size] = x
    return y


def load_optional_real_speech(data_dir, sample_rate, far_duration_sec, near_duration_sec):
    data_dir = Path(data_dir)
    far_path = data_dir / "far_agent.wav"
    near_path = data_dir / "near_user.wav"

    if not far_path.exists() or not near_path.exists():
        return None

    far, _ = read_wav_mono(far_path, sample_rate)
    near, _ = read_wav_mono(near_path, sample_rate)

    far = fit_duration(far, far_duration_sec, sample_rate)
    near = fit_duration(near, near_duration_sec, sample_rate)

    return {
        "far": far.astype(np.float32),
        "near": near.astype(np.float32),
        "far_path": str(far_path),
        "near_path": str(near_path),
    }


def write_wav(path, x, sample_rate):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(x, dtype=np.float32), sample_rate)
    return path