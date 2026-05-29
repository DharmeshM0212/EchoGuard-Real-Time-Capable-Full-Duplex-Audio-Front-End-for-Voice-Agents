import sys
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from echoguard.utils import load_config, ensure_dir, power_db
from echoguard.simulator import generate_call_scene
from echoguard.pipeline import EchoGuardPipeline
from echoguard.metrics import compute_barge_in_metrics


def baseline_energy_detector(mic, far, cfg):
    sr = int(cfg["audio"]["sample_rate"])
    frame_len = int(round(cfg["audio"]["frame_ms"] * sr / 1000.0))
    hop_len = int(round(cfg["audio"]["hop_ms"] * sr / 1000.0))

    mic_energy = []
    far_energy = []

    n = min(len(mic), len(far))

    for start in range(0, n, hop_len):
        end = min(start + frame_len, n)
        mic_energy.append(power_db(mic[start:end]))
        far_energy.append(power_db(far[start:end]))

    mic_energy = np.asarray(mic_energy, dtype=np.float32)
    far_energy = np.asarray(far_energy, dtype=np.float32)

    far_active = far_energy > -45.0
    pre_idx = np.where(far_active)[0]

    if pre_idx.size > 20:
        calibration = pre_idx[:min(120, pre_idx.size)]
        floor_db = float(np.median(mic_energy[calibration]))
    else:
        floor_db = float(np.percentile(mic_energy, 30))

    threshold_db = max(-38.0, floor_db + 3.0)

    evidence = far_active & (mic_energy >= threshold_db)

    flags = []
    active = False
    hit_count = 0
    release_count = 0
    trigger_frames = 2
    release_frames = 8

    for item in evidence:
        if item:
            hit_count += 1
            release_count = 0
        else:
            release_count += 1
            hit_count = 0

        if not active and hit_count >= trigger_frames:
            active = True

        if active and release_count >= release_frames:
            active = False

        flags.append(active)

    return {
        "flags": np.asarray(flags, dtype=bool),
        "evidence": evidence.astype(bool),
        "mic_energy_db": mic_energy,
        "far_energy_db": far_energy,
        "far_active": far_active,
        "threshold_db": float(threshold_db),
        "floor_db": float(floor_db),
    }


def plot_comparison(scene, baseline, echoguard_outputs, report, output_dir, cfg):
    sr = int(cfg["audio"]["sample_rate"])
    hop_ms = float(cfg["audio"]["hop_ms"])

    baseline_flags = baseline["flags"].astype(np.float32)
    echo_flags = echoguard_outputs["barge_in_flags"].astype(np.float32)
    baseline_evidence = baseline["evidence"].astype(np.float32)
    echo_evidence = echoguard_outputs["barge_in_evidence"].astype(np.float32)

    n = min(len(baseline_flags), len(echo_flags))
    t = np.arange(n) * hop_ms / 1000.0
    true_start = scene["truth"]["near_start_sample"] / sr

    plt.figure(figsize=(13, 6))
    plt.plot(t, baseline_evidence[:n] + 0.05, label="baseline_evidence")
    plt.plot(t, baseline_flags[:n] + 0.15, label="baseline_state")
    plt.plot(t, echo_evidence[:n] + 0.35, label="echoguard_evidence")
    plt.plot(t, echo_flags[:n] + 0.45, label="echoguard_state")
    plt.axvline(true_start, linestyle="--", label="true_user_start")
    plt.ylim(-0.1, 1.7)
    plt.xlabel("Time (s)")
    plt.ylabel("Detector state")
    plt.title("Baseline Raw-Mic Barge-In Detector vs EchoGuard")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "barge_in_comparison.png", dpi=160)
    plt.close()

    plt.figure(figsize=(13, 5))
    times = np.arange(len(baseline["mic_energy_db"])) * hop_ms / 1000.0
    plt.plot(times, baseline["mic_energy_db"], label="raw_mic_energy_db")
    plt.axhline(baseline["threshold_db"], linestyle="--", label="baseline_threshold")
    plt.axvline(true_start, linestyle="--", label="true_user_start")
    plt.xlabel("Time (s)")
    plt.ylabel("dB")
    plt.title("Why Raw-Mic Energy Causes False Barge-In")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "baseline_energy.png", dpi=160)
    plt.close()


def main():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    output_dir = ensure_dir(ROOT / cfg["metrics"]["output_dir"])

    scene = generate_call_scene(cfg)
    pipeline = EchoGuardPipeline(cfg)
    echoguard_outputs = pipeline.process(scene)

    sr = int(cfg["audio"]["sample_rate"])
    hop_len = int(round(cfg["audio"]["hop_ms"] * sr / 1000.0))

    baseline = baseline_energy_detector(scene["mic"], scene["far"], cfg)

    baseline_metrics = compute_barge_in_metrics(
        baseline["flags"],
        scene["truth"]["near_start_sample"],
        sr,
        hop_len,
        baseline["far_active"],
    )

    echoguard_metrics = compute_barge_in_metrics(
        echoguard_outputs["barge_in_flags"],
        scene["truth"]["near_start_sample"],
        sr,
        hop_len,
        echoguard_outputs["far_active_flags"],
    )

    report = {
        "baseline": {
            "method": "raw_microphone_energy_gate",
            "floor_db": baseline["floor_db"],
            "threshold_db": baseline["threshold_db"],
            **baseline_metrics,
        },
        "echoguard": {
            "method": "echo_aware_adaptive_residual_detector",
            **echoguard_metrics,
        },
    }

    with open(output_dir / "barge_in_comparison.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    plot_comparison(scene, baseline, echoguard_outputs, report, output_dir, cfg)

    print(json.dumps(report, indent=2))
    print("")
    print(f"Saved comparison outputs to: {output_dir}")


if __name__ == "__main__":
    main()