import numpy as np
from scipy.signal import fftconvolve
from .utils import ms_to_samples, power_db


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _earliest_strong_peak(search, lags, strength_ratio=0.55):
    mag = np.abs(search)
    if mag.size == 0:
        return 0, 0.0

    peak = float(np.max(mag))
    if peak <= 1e-12:
        return 0, 0.0

    threshold = strength_ratio * peak
    candidates = []

    for i in range(1, mag.size - 1):
        if mag[i] >= threshold and mag[i] >= mag[i - 1] and mag[i] >= mag[i + 1]:
            candidates.append(i)

    if not candidates:
        idx = int(np.argmax(mag))
        confidence = float(mag[idx] / (np.mean(mag) + 1e-12))
        return int(lags[idx]), confidence

    idx = candidates[0]
    confidence = float(mag[idx] / (np.mean(mag) + 1e-12))
    return int(lags[idx]), confidence


def gcc_phat_delay(reference, microphone, sample_rate, max_delay_ms):
    reference = np.asarray(reference, dtype=np.float32)
    microphone = np.asarray(microphone, dtype=np.float32)

    n = min(reference.size, microphone.size)
    if n == 0:
        return 0, 0.0, np.zeros(1, dtype=np.float32)

    x = reference[:n]
    y = microphone[:n]

    x = x - np.mean(x)
    y = y - np.mean(y)

    window = np.hanning(n).astype(np.float32)
    x = x * window
    y = y * window

    nfft = _next_pow2(2 * n)

    X = np.fft.rfft(x, n=nfft)
    Y = np.fft.rfft(y, n=nfft)

    R = Y * np.conj(X)
    R = R / (np.abs(R) + 1e-12)

    cc = np.fft.irfft(R, n=nfft)
    cc = np.concatenate((cc[-(n - 1):], cc[:n]))
    lags = np.arange(-(n - 1), n, dtype=np.int32)

    max_delay = ms_to_samples(max_delay_ms, sample_rate)
    min_delay = ms_to_samples(15.0, sample_rate)

    mask = (lags >= min_delay) & (lags <= max_delay)
    search = cc[mask]
    search_lags = lags[mask]

    if search.size == 0:
        return 0, 0.0, cc.astype(np.float32)

    delay, confidence = _earliest_strong_peak(search, search_lags)
    return int(delay), float(confidence), cc.astype(np.float32)


def align_reference(reference, delay_samples, target_len):
    reference = np.asarray(reference, dtype=np.float32)
    aligned = np.zeros(target_len, dtype=np.float32)

    if delay_samples >= 0:
        src_start = 0
        dst_start = delay_samples
        n = min(reference.size, target_len - dst_start)
    else:
        src_start = -delay_samples
        dst_start = 0
        n = min(reference.size - src_start, target_len)

    if n > 0:
        aligned[dst_start:dst_start + n] = reference[src_start:src_start + n]

    return aligned


def fit_echo_filter(reference_aligned, microphone, filter_len, adapt_mask=None, ridge=1e-3, max_rows=18000):
    x = np.asarray(reference_aligned, dtype=np.float32)
    d = np.asarray(microphone, dtype=np.float32)

    n = min(x.size, d.size)
    x = x[:n]
    d = d[:n]

    if adapt_mask is None:
        adapt_mask = np.ones(n, dtype=bool)
    else:
        adapt_mask = np.asarray(adapt_mask, dtype=bool)[:n]

    valid = np.where(adapt_mask & (np.arange(n) >= filter_len - 1))[0]

    if valid.size < filter_len:
        return np.zeros(filter_len, dtype=np.float32)

    if valid.size > max_rows:
        pick = np.linspace(0, valid.size - 1, max_rows).astype(np.int64)
        valid = valid[pick]

    x_pad = np.concatenate([np.zeros(filter_len - 1, dtype=np.float32), x])
    X = np.empty((valid.size, filter_len), dtype=np.float32)

    for row, i in enumerate(valid):
        X[row] = x_pad[i:i + filter_len][::-1]

    y = d[valid].astype(np.float32)

    A = X.T @ X
    b = X.T @ y
    A += ridge * np.eye(filter_len, dtype=np.float32)

    try:
        w = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(A, b, rcond=None)[0]

    return w.astype(np.float32)


def apply_fir(reference_aligned, filt, target_len=None):
    x = np.asarray(reference_aligned, dtype=np.float32)
    h = np.asarray(filt, dtype=np.float32)

    y = np.convolve(x, h, mode="full")

    if target_len is None:
        target_len = x.size

    return y[:target_len].astype(np.float32)


def nlms_echo_cancel(microphone, reference_aligned, filter_len, mu=0.1, eps=1e-6, adapt_mask=None):
    microphone = np.asarray(microphone, dtype=np.float32)
    reference_aligned = np.asarray(reference_aligned, dtype=np.float32)

    n = min(microphone.size, reference_aligned.size)
    d = microphone[:n]
    x = reference_aligned[:n]

    if adapt_mask is None:
        adapt_mask = np.ones(n, dtype=bool)
    else:
        adapt_mask = np.asarray(adapt_mask, dtype=bool)[:n]
        if adapt_mask.size < n:
            padded = np.zeros(n, dtype=bool)
            padded[:adapt_mask.size] = adapt_mask
            adapt_mask = padded

    w = np.zeros(filter_len, dtype=np.float32)
    estimated_echo = np.zeros(n, dtype=np.float32)
    error = np.zeros(n, dtype=np.float32)

    x_pad = np.concatenate([np.zeros(filter_len - 1, dtype=np.float32), x])

    for i in range(n):
        u = x_pad[i:i + filter_len][::-1]
        y = float(np.dot(w, u))
        e = float(d[i] - y)
        norm = float(np.dot(u, u) + eps)

        if adapt_mask[i]:
            w += (mu / norm) * e * u

        estimated_echo[i] = y
        error[i] = e

    return error.astype(np.float32), estimated_echo.astype(np.float32), w.astype(np.float32)


def residual_echo_suppress(error, estimated_echo, strength=0.35, frame_len=320, hop_len=160):
    error = np.asarray(error, dtype=np.float32)
    estimated_echo = np.asarray(estimated_echo, dtype=np.float32)

    n = min(error.size, estimated_echo.size)
    e = error[:n].copy()
    echo = estimated_echo[:n]

    if n == 0:
        return e

    gain = np.ones(n, dtype=np.float32)

    for start in range(0, n, hop_len):
        end = min(start + frame_len, n)
        ef = e[start:end]
        xf = echo[start:end]

        echo_power = np.mean(xf * xf) + 1e-12
        err_power = np.mean(ef * ef) + 1e-12
        ratio = echo_power / err_power

        attenuation = 1.0 / (1.0 + strength * ratio)
        attenuation = float(np.clip(attenuation, 0.25, 1.0))
        gain[start:end] = np.minimum(gain[start:end], attenuation)

    return (e * gain).astype(np.float32)


def frame_energy_db(x, frame_len, hop_len):
    x = np.asarray(x, dtype=np.float32)
    values = []
    for start in range(0, x.size, hop_len):
        frame = x[start:start + frame_len]
        if frame.size == 0:
            continue
        values.append(power_db(frame))
    return np.asarray(values, dtype=np.float32)


def erle_db(echo_before, echo_after, frame_len=320, hop_len=160):
    echo_before = np.asarray(echo_before, dtype=np.float32)
    echo_after = np.asarray(echo_after, dtype=np.float32)

    n = min(echo_before.size, echo_after.size)
    before = echo_before[:n]
    after = echo_after[:n]

    values = []
    for start in range(0, n, hop_len):
        end = min(start + frame_len, n)
        b = before[start:end]
        a = after[start:end]
        if b.size == 0:
            continue
        pb = float(np.mean(b * b) + 1e-12)
        pa = float(np.mean(a * a) + 1e-12)
        values.append(10.0 * np.log10(pb / pa))

    return np.asarray(values, dtype=np.float32)


def normalized_correlation(x, y):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)

    n = min(x.size, y.size)
    if n == 0:
        return 0.0

    a = x[:n] - np.mean(x[:n])
    b = y[:n] - np.mean(y[:n])

    denom = float(np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-12)
    return float(np.sum(a * b) / denom)


def estimate_echo_path_fft(reference_aligned, microphone, filter_len):
    reference_aligned = np.asarray(reference_aligned, dtype=np.float32)
    microphone = np.asarray(microphone, dtype=np.float32)

    n = min(reference_aligned.size, microphone.size)
    if n == 0:
        return np.zeros(filter_len, dtype=np.float32)

    x = reference_aligned[:n]
    y = microphone[:n]

    corr = fftconvolve(y, x[::-1], mode="full")
    mid = x.size - 1
    h = corr[mid:mid + filter_len]

    norm = float(np.sum(x * x) + 1e-12)
    h = h / norm

    if h.size < filter_len:
        out = np.zeros(filter_len, dtype=np.float32)
        out[:h.size] = h
        return out

    return h.astype(np.float32)