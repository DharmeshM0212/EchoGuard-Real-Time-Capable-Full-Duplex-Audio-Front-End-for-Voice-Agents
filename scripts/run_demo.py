import sys
from pathlib import Path
import json
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from echoguard.utils import load_config, ensure_dir, peak_limit
from echoguard.simulator import generate_call_scene
from echoguard.pipeline import EchoGuardPipeline
from echoguard.metrics import Timer, summarize_pipeline_metrics, save_metrics, print_metrics


def save_audio_files(scene, outputs, output_dir, sample_rate):
    sf.write(output_dir / "far.wav", peak_limit(scene["far"]), sample_rate)
    sf.write(output_dir / "near_clean.wav", peak_limit(scene["near"]), sample_rate)
    sf.write(output_dir / "mic_input.wav", peak_limit(scene["mic"]), sample_rate)
    sf.write(output_dir / "mic_network.wav", peak_limit(scene["mic_network"]), sample_rate)
    sf.write(output_dir / "echo_true.wav", peak_limit(scene["echo"]), sample_rate)
    sf.write(output_dir / "estimated_echo.wav", peak_limit(outputs["estimated_echo"]), sample_rate)
    sf.write(output_dir / "residual.wav", peak_limit(outputs["residual"]), sample_rate)
    sf.write(output_dir / "echoguard_clean.wav", peak_limit(outputs["clean"]), sample_rate)


def plot_waveforms(scene, outputs, output_dir, sample_rate):
    n = len(scene["mic"])
    t = np.arange(n) / sample_rate

    plt.figure(figsize=(14, 8))

    plt.subplot(4, 1, 1)
    plt.plot(t, scene["far"])
    plt.ylabel("Far")
    plt.title("EchoGuard Full-Duplex Call Signals")

    plt.subplot(4, 1, 2)
    plt.plot(t, scene["mic"])
    plt.ylabel("Mic")

    plt.subplot(4, 1, 3)
    plt.plot(t, outputs["estimated_echo"])
    plt.ylabel("Est Echo")

    plt.subplot(4, 1, 4)
    plt.plot(t, outputs["clean"])
    plt.ylabel("Clean")
    plt.xlabel("Time (s)")

    plt.tight_layout()
    plt.savefig(output_dir / "waveforms.png", dpi=160)
    plt.close()


def plot_erle(outputs, output_dir, sample_rate, hop_ms):
    erle = outputs["erle_db"]
    times = np.arange(len(erle)) * hop_ms / 1000.0

    plt.figure(figsize=(12, 4))
    plt.plot(times, erle)
    plt.axhline(0.0, linestyle="--")
    plt.xlabel("Time (s)")
    plt.ylabel("ERLE (dB)")
    plt.title("Echo Return Loss Enhancement Over Time")
    plt.tight_layout()
    plt.savefig(output_dir / "erle.png", dpi=160)
    plt.close()


def plot_barge_in(scene, outputs, output_dir, sample_rate, hop_ms):
    flags = outputs["barge_in_flags"].astype(np.float32)
    evidence = outputs["barge_in_evidence"].astype(np.float32)
    far_active = outputs["far_active_flags"].astype(np.float32)
    times = np.arange(len(flags)) * hop_ms / 1000.0
    true_start = scene["truth"]["near_start_sample"] / sample_rate

    plt.figure(figsize=(12, 5))
    plt.plot(times, far_active, label="far_active")
    plt.plot(times, evidence, label="barge_evidence")
    plt.plot(times, flags, label="barge_state")
    plt.axvline(true_start, linestyle="--", label="true_user_start")
    plt.ylim(-0.1, 1.2)
    plt.xlabel("Time (s)")
    plt.ylabel("State")
    plt.title("Barge-In Detection Timeline")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "barge_in.png", dpi=160)
    plt.close()


def save_summary_text(report, output_dir):
    lines = []
    lines.append("EchoGuard Demo Summary")
    lines.append("")
    lines.append(f"Estimated echo delay: {report['estimated_delay_samples']} samples")
    lines.append(f"True echo delay: {report['true_delay_samples']} samples")
    lines.append(f"Delay error: {report['delay_error_ms']:.3f} ms")
    lines.append(f"Delay confidence: {report['delay_confidence']:.3f}")
    lines.append(f"Input SNR: {report['input_snr_db']:.3f} dB")
    lines.append(f"Output SNR: {report['output_snr_db']:.3f} dB")
    lines.append(f"SNR gain: {report['snr_gain_db']:.3f} dB")
    lines.append(f"Echo reduction: {report['echo_reduction_db']:.3f} dB")
    lines.append(f"Mean ERLE: {report.get('mean_erle_db', 0.0):.3f} dB")
    lines.append(f"Median ERLE: {report.get('median_erle_db', 0.0):.3f} dB")
    lines.append(f"Real-time factor: {report['real_time_factor']:.5f}")
    lines.append(f"Faster than realtime: {report['faster_than_realtime']}")
    lines.append(f"Barge-in detected: {report['barge_in_detected']}")
    lines.append(f"Barge-in latency: {report['barge_in_latency_ms']}")
    lines.append(f"False barge-in frames: {report['false_barge_in_frames']}")
    lines.append(f"False barge-in rate: {report['false_barge_in_rate']:.5f}")

    with open(output_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    output_dir = ensure_dir(ROOT / cfg["metrics"]["output_dir"])
    sample_rate = int(cfg["audio"]["sample_rate"])
    hop_ms = float(cfg["audio"]["hop_ms"])

    scene = generate_call_scene(cfg)

    pipeline = EchoGuardPipeline(cfg)

    with Timer() as timer:
        outputs = pipeline.process(scene)

    report = summarize_pipeline_metrics(scene, outputs, cfg, timer.elapsed)

    save_audio_files(scene, outputs, output_dir, sample_rate)
    save_metrics(report, output_dir / "metrics.json")
    save_summary_text(report, output_dir)
    plot_waveforms(scene, outputs, output_dir, sample_rate)
    plot_erle(outputs, output_dir, sample_rate, hop_ms)
    plot_barge_in(scene, outputs, output_dir, sample_rate, hop_ms)

    print_metrics(report)
    print("")
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()