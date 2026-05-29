import time
import json
from pathlib import Path
import numpy as np
from .utils import snr_db, power_db


class Timer:
    def __init__(self):
        self.t0 = None
        self.elapsed = 0.0

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.elapsed = time.perf_counter() - self.t0


def mean_db(values):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return 0.0
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    return float(np.mean(values))


def median_db(values):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return 0.0
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    return float(np.median(values))


def echo_reduction_db(echo_before, residual_after):
    echo_before = np.asarray(echo_before, dtype=np.float32)
    residual_after = np.asarray(residual_after, dtype=np.float32)
    n = min(echo_before.size, residual_after.size)
    if n == 0:
        return 0.0
    pb = float(np.mean(echo_before[:n] * echo_before[:n]) + 1e-12)
    pa = float(np.mean(residual_after[:n] * residual_after[:n]) + 1e-12)
    return float(10.0 * np.log10(pb / pa))


def snr_improvement_db(clean, before, after):
    before_snr = snr_db(clean, before)
    after_snr = snr_db(clean, after)
    return float(after_snr - before_snr), float(before_snr), float(after_snr)


def compute_barge_in_metrics(predicted, truth_start_sample, sample_rate, hop_len, far_active=None):
    predicted = np.asarray(predicted, dtype=bool)
    if predicted.size == 0:
        return {
            "barge_in_detected": False,
            "barge_in_latency_ms": None,
            "first_detection_time_sec": None,
            "false_barge_in_frames": 0,
            "false_barge_in_rate": 0.0,
        }

    frame_times = np.arange(predicted.size) * hop_len
    true_frame = int(np.floor(truth_start_sample / hop_len))

    after = np.where(predicted & (np.arange(predicted.size) >= true_frame))[0]
    detected = after.size > 0

    if detected:
        first = int(after[0])
        latency_ms = 1000.0 * ((first * hop_len) - truth_start_sample) / sample_rate
        first_time_sec = (first * hop_len) / sample_rate
    else:
        latency_ms = None
        first_time_sec = None

    false_mask = predicted & (np.arange(predicted.size) < true_frame)

    if far_active is not None:
        far_active = np.asarray(far_active, dtype=bool)
        n = min(false_mask.size, far_active.size)
        false_mask = false_mask[:n] & far_active[:n]
        denom = max(int(np.sum(far_active[:n] & (np.arange(n) < true_frame))), 1)
    else:
        denom = max(true_frame, 1)

    false_count = int(np.sum(false_mask))
    false_rate = float(false_count / denom)

    return {
        "barge_in_detected": bool(detected),
        "barge_in_latency_ms": None if latency_ms is None else float(latency_ms),
        "first_detection_time_sec": None if first_time_sec is None else float(first_time_sec),
        "false_barge_in_frames": false_count,
        "false_barge_in_rate": false_rate,
    }


def compute_runtime_metrics(elapsed_sec, audio_len_samples, sample_rate):
    duration_sec = audio_len_samples / sample_rate
    rtf = elapsed_sec / max(duration_sec, 1e-12)
    return {
        "processing_time_sec": float(elapsed_sec),
        "audio_duration_sec": float(duration_sec),
        "real_time_factor": float(rtf),
        "faster_than_realtime": bool(rtf < 1.0),
    }


def summarize_pipeline_metrics(scene, outputs, cfg, elapsed_sec):
    sr = int(cfg["audio"]["sample_rate"])
    hop_len = int(round(cfg["audio"]["hop_ms"] * sr / 1000.0))
    truth = scene["truth"]

    delay_error_samples = int(outputs["estimated_delay_samples"] - truth["echo_delay_samples"])
    delay_error_ms = 1000.0 * delay_error_samples / sr

    input_snr = snr_db(scene["near"], scene["mic"])
    output_snr = snr_db(scene["near"], outputs["clean"])
    snr_gain = output_snr - input_snr

    echo_reduction = echo_reduction_db(scene["echo"], outputs["residual_echo_proxy"])

    runtime = compute_runtime_metrics(elapsed_sec, len(scene["mic"]), sr)

    barge = compute_barge_in_metrics(
        outputs["barge_in_flags"],
        truth["near_start_sample"],
        sr,
        hop_len,
        outputs.get("far_active_flags"),
    )

    report = {
        "sample_rate": sr,
        "duration_sec": float(truth["duration_sec"]),
        "estimated_delay_samples": int(outputs["estimated_delay_samples"]),
        "true_delay_samples": int(truth["echo_delay_samples"]),
        "delay_error_samples": int(delay_error_samples),
        "delay_error_ms": float(delay_error_ms),
        "delay_confidence": float(outputs["delay_confidence"]),
        "input_snr_db": float(input_snr),
        "output_snr_db": float(output_snr),
        "snr_gain_db": float(snr_gain),
        "echo_reduction_db": float(echo_reduction),
        **runtime,
        **barge,
    }

    if "mean_erle_db" in outputs:
        report["mean_erle_db"] = float(outputs["mean_erle_db"])

    if "median_erle_db" in outputs:
        report["median_erle_db"] = float(outputs["median_erle_db"])

    return report


def save_metrics(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return path


def print_metrics(report):
    for k, v in report.items():
        print(f"{k}: {v}")