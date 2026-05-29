import sys
from pathlib import Path
import json
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from echoguard.utils import ensure_dir


def load_audio(path):
    x, sr = sf.read(path, always_2d=False)
    if x.ndim == 2:
        x = np.mean(x, axis=1)
    return np.asarray(x, dtype=np.float32), sr


def compute_spec(x, sr):
    f, t, s = spectrogram(
        x,
        fs=sr,
        window="hann",
        nperseg=512,
        noverlap=384,
        nfft=1024,
        scaling="spectrum",
        mode="magnitude",
    )
    s_db = 20.0 * np.log10(s + 1e-8)
    return f, t, s_db


def plot_panel(ax, path, title, vmin, vmax):
    x, sr = load_audio(path)
    f, t, s_db = compute_spec(x, sr)
    im = ax.pcolormesh(t, f / 1000.0, s_db, shading="gouraud", vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_ylabel("Frequency (kHz)")
    ax.set_ylim(0, 8)
    return im


def main():
    output_dir = ensure_dir(ROOT / "outputs")
    raw_path = output_dir / "asr_raw_mic.wav"
    clean_path = output_dir / "asr_echoguard_clean.wav"
    near_path = output_dir / "asr_reference_near.wav"
    report_path = output_dir / "asr_comparison.json"

    missing = [p for p in [raw_path, clean_path, near_path, report_path] if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required ASR outputs: " + ", ".join(str(p) for p in missing))

    raw, sr = load_audio(raw_path)
    clean, _ = load_audio(clean_path)
    near, _ = load_audio(near_path)

    _, _, raw_db = compute_spec(raw, sr)
    _, _, clean_db = compute_spec(clean, sr)
    _, _, near_db = compute_spec(near, sr)

    all_db = np.concatenate([raw_db.ravel(), clean_db.ravel(), near_db.ravel()])
    vmax = float(np.percentile(all_db, 99))
    vmin = vmax - 70.0

    with report_path.open("r", encoding="utf-8") as f:
        report = json.load(f)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    im = plot_panel(axes[0], raw_path, f"Raw mic input | WER {report['raw_mic']['wer']:.3f}", vmin, vmax)
    plot_panel(axes[1], clean_path, f"EchoGuard output | WER {report['echoguard_clean']['wer']:.3f}", vmin, vmax)
    plot_panel(axes[2], near_path, f"Near-clean reference | WER {report['near_clean_upper_bound']['wer']:.3f}", vmin, vmax)

    axes[2].set_xlabel("Time (s)")

    cbar = fig.colorbar(im, ax=axes, location="right", shrink=0.85)
    cbar.set_label("Magnitude (dB)")

    fig.suptitle("ASR Input Spectrogram Comparison", fontsize=15)
    fig.subplots_adjust(right=0.88, top=0.92, hspace=0.35)

    out_path = output_dir / "asr_spectrogram_comparison.png"
    fig.savefig(out_path, dpi=170)
    plt.close(fig)

    transcript_path = output_dir / "asr_transcript_comparison.txt"
    with transcript_path.open("w", encoding="utf-8") as f:
        f.write("Reference:\n")
        f.write(report["reference_text"] + "\n\n")
        f.write("Raw mic transcript:\n")
        f.write(report["raw_mic"]["transcript"] + "\n\n")
        f.write("EchoGuard transcript:\n")
        f.write(report["echoguard_clean"]["transcript"] + "\n\n")
        f.write("Near-clean transcript:\n")
        f.write(report["near_clean_upper_bound"]["transcript"] + "\n\n")
        f.write(f"Raw mic WER: {report['raw_mic']['wer']:.6f}\n")
        f.write(f"EchoGuard WER: {report['echoguard_clean']['wer']:.6f}\n")
        f.write(f"Near-clean WER: {report['near_clean_upper_bound']['wer']:.6f}\n")
        f.write(f"Absolute WER improvement: {report['wer_absolute_improvement']:.6f}\n")
        f.write(f"Relative WER improvement percent: {report['wer_relative_improvement_percent']:.2f}\n")

    print(f"Saved: {out_path}")
    print(f"Saved: {transcript_path}")


if __name__ == "__main__":
    main()