import numpy as np
from scipy.signal import butter, lfilter
from .utils import sec_to_samples, ms_to_samples, normalize_audio, peak_limit, add_at
from .io_audio import load_optional_real_speech


def _butter_bandpass(low_hz, high_hz, sample_rate, order=4):
    nyq = 0.5 * sample_rate
    low = max(low_hz / nyq, 1e-5)
    high = min(high_hz / nyq, 0.999)
    b, a = butter(order, [low, high], btype="band")
    return b, a


def _bandpass(x, low_hz, high_hz, sample_rate):
    b, a = _butter_bandpass(low_hz, high_hz, sample_rate)
    return lfilter(b, a, x).astype(np.float32)


def _smooth_envelope(n, sample_rate, attack_ms=80, release_ms=160):
    env = np.ones(n, dtype=np.float32)
    attack = min(ms_to_samples(attack_ms, sample_rate), n)
    release = min(ms_to_samples(release_ms, sample_rate), n)

    if attack > 1:
        env[:attack] = np.linspace(0.0, 1.0, attack, dtype=np.float32)

    if release > 1:
        env[-release:] = np.linspace(1.0, 0.0, release, dtype=np.float32)

    return env


def _synthetic_speech(duration_sec, sample_rate, seed, base_freq, formants):
    rng = np.random.default_rng(seed)
    n = sec_to_samples(duration_sec, sample_rate)
    t = np.arange(n, dtype=np.float32) / sample_rate

    vibrato = 0.025 * np.sin(2.0 * np.pi * 4.2 * t)
    f0 = base_freq * (1.0 + vibrato)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate

    voiced = np.zeros(n, dtype=np.float32)
    for k in range(1, 8):
        voiced += (1.0 / k) * np.sin(k * phase + rng.uniform(-0.2, 0.2))

    noise = rng.standard_normal(n).astype(np.float32)
    breath = _bandpass(noise, 250.0, 4200.0, sample_rate)

    syllable_rate = rng.uniform(3.2, 5.2)
    syllable = 0.5 + 0.5 * np.sin(2.0 * np.pi * syllable_rate * t + rng.uniform(0.0, 2.0 * np.pi))
    syllable = np.maximum(syllable, 0.0) ** 1.8

    pause = np.ones(n, dtype=np.float32)
    block = max(ms_to_samples(180, sample_rate), 1)

    for start in range(0, n, block):
        if rng.random() < 0.18:
            end = min(start + rng.integers(block // 2, block * 2), n)
            pause[start:end] *= rng.uniform(0.05, 0.25)

    signal = 0.82 * voiced + 0.18 * breath

    for low, high, gain in formants:
        signal += gain * _bandpass(voiced + 0.4 * breath, low, high, sample_rate)

    signal *= syllable.astype(np.float32)
    signal *= pause
    signal *= _smooth_envelope(n, sample_rate)
    signal = _bandpass(signal, 80.0, 7200.0, sample_rate)

    return normalize_audio(signal, 0.75)


def _make_echo_path(sample_rate, delay_ms, gain, decay, taps):
    delay = ms_to_samples(delay_ms, sample_rate)
    spacing = ms_to_samples(11, sample_rate)
    length = delay + spacing * max(taps, 1) + 1
    h = np.zeros(length, dtype=np.float32)

    for i in range(taps):
        idx = delay + i * spacing
        if idx < length:
            h[idx] += gain * (decay ** i)

    early = delay + ms_to_samples(3, sample_rate)
    if early < length:
        h[early] += 0.18 * gain

    return h


def _add_noise_at_snr(clean, snr_db, sample_rate, seed):
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(clean.size).astype(np.float32)
    noise = _bandpass(noise, 100.0, 6800.0, sample_rate)

    clean_power = np.mean(clean * clean) + 1e-12
    noise_power = np.mean(noise * noise) + 1e-12
    target_noise_power = clean_power / (10.0 ** (snr_db / 10.0))

    noise *= np.sqrt(target_noise_power / noise_power)
    return noise.astype(np.float32)


def apply_jitter_and_loss(x, sample_rate, frame_ms, jitter_max_ms, packet_loss_rate, seed):
    rng = np.random.default_rng(seed)
    frame_len = ms_to_samples(frame_ms, sample_rate)
    y = np.zeros_like(x, dtype=np.float32)
    used = np.zeros_like(x, dtype=np.float32)

    for start in range(0, x.size, frame_len):
        frame = x[start:start + frame_len]

        if frame.size == 0:
            continue

        if rng.random() < packet_loss_rate:
            continue

        max_shift = ms_to_samples(jitter_max_ms, sample_rate)
        shift = rng.integers(-max_shift, max_shift + 1)
        dst = start + shift

        if dst < 0:
            frame = frame[-dst:]
            dst = 0

        end = min(dst + frame.size, y.size)

        if end <= dst:
            continue

        seg = frame[:end - dst]
        y[dst:end] += seg
        used[dst:end] += 1.0

    mask = used > 0
    y[mask] /= used[mask]

    return y.astype(np.float32)


def _load_source_signals(cfg, sample_rate, seed):
    sim = cfg["simulation"]
    real = load_optional_real_speech(
        "data",
        sample_rate,
        float(sim["far_duration_sec"]),
        float(sim["near_duration_sec"]),
    )

    if real is not None:
        return real["far"], real["near"], {
            "source_type": "real_wav",
            "far_path": real["far_path"],
            "near_path": real["near_path"],
        }

    far_sig = _synthetic_speech(
        float(sim["far_duration_sec"]),
        sample_rate,
        seed + 11,
        145.0,
        [(450.0, 850.0, 0.18), (1100.0, 1800.0, 0.13), (2300.0, 3300.0, 0.08)],
    )

    near_sig = _synthetic_speech(
        float(sim["near_duration_sec"]),
        sample_rate,
        seed + 29,
        205.0,
        [(350.0, 750.0, 0.16), (1300.0, 2100.0, 0.14), (2500.0, 3800.0, 0.09)],
    )

    return far_sig, near_sig, {
        "source_type": "synthetic",
        "far_path": None,
        "near_path": None,
    }


def generate_call_scene(cfg, seed=7):
    sr = int(cfg["audio"]["sample_rate"])
    max_abs = float(cfg["audio"]["max_abs_value"])
    sim = cfg["simulation"]

    total_n = sec_to_samples(float(sim["duration_sec"]), sr)
    far = np.zeros(total_n, dtype=np.float32)
    near = np.zeros(total_n, dtype=np.float32)

    far_sig, near_sig, source_info = _load_source_signals(cfg, sr, seed)

    add_at(far, far_sig, sec_to_samples(float(sim["far_start_sec"]), sr))
    add_at(near, near_sig, sec_to_samples(float(sim["near_start_sec"]), sr))

    h = _make_echo_path(
        sr,
        float(sim["echo_delay_ms"]),
        float(sim["echo_gain"]),
        float(sim["echo_decay"]),
        int(sim["echo_taps"]),
    )

    echo = np.convolve(far, h, mode="full")[:total_n].astype(np.float32)
    mic_clean = near + echo
    noise = _add_noise_at_snr(mic_clean, float(sim["noise_snr_db"]), sr, seed + 101)
    mic = mic_clean + noise

    if bool(sim["jitter_enabled"]):
        mic_network = apply_jitter_and_loss(
            mic,
            sr,
            int(cfg["audio"]["frame_ms"]),
            float(sim["jitter_max_ms"]),
            float(sim["packet_loss_rate"]),
            seed + 151,
        )
    else:
        mic_network = mic.copy()

    far = peak_limit(far, max_abs)
    near = peak_limit(near, max_abs)
    echo = peak_limit(echo, max_abs)
    mic = peak_limit(mic, max_abs)
    mic_network = peak_limit(mic_network, max_abs)

    truth = {
        "sample_rate": sr,
        "duration_sec": float(sim["duration_sec"]),
        "far_start_sample": sec_to_samples(float(sim["far_start_sec"]), sr),
        "near_start_sample": sec_to_samples(float(sim["near_start_sec"]), sr),
        "echo_delay_samples": ms_to_samples(float(sim["echo_delay_ms"]), sr),
        "echo_delay_ms": float(sim["echo_delay_ms"]),
        "packet_loss_rate": float(sim["packet_loss_rate"]),
        "jitter_max_ms": float(sim["jitter_max_ms"]),
        **source_info,
    }

    return {
        "far": far.astype(np.float32),
        "near": near.astype(np.float32),
        "echo": echo.astype(np.float32),
        "mic": mic.astype(np.float32),
        "mic_network": mic_network.astype(np.float32),
        "noise": noise.astype(np.float32),
        "echo_path": h.astype(np.float32),
        "truth": truth,
    }