from pathlib import Path
import yaml
import numpy as np


def load_config(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Config file is empty: {path}")
    return cfg


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def ms_to_samples(ms, sample_rate):
    return int(round((ms / 1000.0) * sample_rate))


def sec_to_samples(sec, sample_rate):
    return int(round(sec * sample_rate))


def normalize_audio(x, peak=0.99):
    x = np.asarray(x, dtype=np.float32)
    max_abs = float(np.max(np.abs(x))) if x.size else 0.0
    if max_abs <= 1e-12:
        return x
    return (x / max_abs * peak).astype(np.float32)


def peak_limit(x, peak=0.99):
    x = np.asarray(x, dtype=np.float32)
    return np.clip(x, -peak, peak).astype(np.float32)


def rms(x):
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x * x) + 1e-12))


def dbfs(x):
    return 20.0 * np.log10(rms(x) + 1e-12)


def power_db(x):
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return -120.0
    p = float(np.mean(x * x) + 1e-12)
    return 10.0 * np.log10(p)


def frame_signal(x, frame_len, hop_len):
    x = np.asarray(x, dtype=np.float32)
    if frame_len <= 0 or hop_len <= 0:
        raise ValueError("frame_len and hop_len must be positive")
    if x.size < frame_len:
        padded = np.zeros(frame_len, dtype=np.float32)
        padded[: x.size] = x
        return padded[None, :]
    n_frames = 1 + int(np.ceil((x.size - frame_len) / hop_len))
    total_len = (n_frames - 1) * hop_len + frame_len
    padded = np.zeros(total_len, dtype=np.float32)
    padded[: x.size] = x
    frames = np.zeros((n_frames, frame_len), dtype=np.float32)
    for i in range(n_frames):
        start = i * hop_len
        frames[i] = padded[start : start + frame_len]
    return frames


def overlap_add(frames, hop_len, output_len=None):
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim != 2:
        raise ValueError("frames must have shape (num_frames, frame_len)")
    n_frames, frame_len = frames.shape
    total_len = (n_frames - 1) * hop_len + frame_len
    y = np.zeros(total_len, dtype=np.float32)
    w = np.zeros(total_len, dtype=np.float32)
    window = np.hanning(frame_len).astype(np.float32)
    if np.max(window) <= 1e-12:
        window = np.ones(frame_len, dtype=np.float32)
    for i in range(n_frames):
        start = i * hop_len
        y[start : start + frame_len] += frames[i] * window
        w[start : start + frame_len] += window
    y = y / np.maximum(w, 1e-8)
    if output_len is not None:
        y = y[:output_len]
    return y.astype(np.float32)


def add_at(target, source, start_sample):
    target = np.asarray(target, dtype=np.float32)
    source = np.asarray(source, dtype=np.float32)
    if start_sample < 0:
        source = source[-start_sample:]
        start_sample = 0
    end_sample = min(target.size, start_sample + source.size)
    if end_sample <= start_sample:
        return target
    target[start_sample:end_sample] += source[: end_sample - start_sample]
    return target


def snr_db(clean, noisy):
    clean = np.asarray(clean, dtype=np.float32)
    noisy = np.asarray(noisy, dtype=np.float32)
    n = min(clean.size, noisy.size)
    if n == 0:
        return 0.0
    clean = clean[:n]
    noisy = noisy[:n]
    noise = noisy - clean
    signal_power = float(np.mean(clean * clean) + 1e-12)
    noise_power = float(np.mean(noise * noise) + 1e-12)
    return 10.0 * np.log10(signal_power / noise_power)


def safe_float(x):
    if isinstance(x, np.generic):
        return float(x)
    return x