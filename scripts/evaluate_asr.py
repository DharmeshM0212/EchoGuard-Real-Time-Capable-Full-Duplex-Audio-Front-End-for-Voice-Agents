import sys
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from faster_whisper import WhisperModel
from jiwer import wer

from echoguard.utils import load_config, ensure_dir
from echoguard.simulator import generate_call_scene
from echoguard.pipeline import EchoGuardPipeline
from echoguard.io_audio import write_wav


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def transcribe(model, path):
    segments, info = model.transcribe(
        str(path),
        beam_size=5,
        vad_filter=False,
        language="en",
    )
    text = " ".join(seg.text.strip() for seg in segments)
    return normalize_text(text)


def require_real_inputs():
    far_path = ROOT / "data" / "far_agent.wav"
    near_path = ROOT / "data" / "near_user.wav"
    transcript_path = ROOT / "data" / "near_user.txt"

    missing = []
    if not far_path.exists():
        missing.append(str(far_path))
    if not near_path.exists():
        missing.append(str(near_path))
    if not transcript_path.exists():
        missing.append(str(transcript_path))

    if missing:
        raise FileNotFoundError(
            "ASR evaluation requires real speech files. Missing: " + ", ".join(missing)
        )

    reference = transcript_path.read_text(encoding="utf-8").strip()
    if not reference:
        raise ValueError("data/near_user.txt is empty")

    return far_path, near_path, transcript_path, normalize_text(reference)


def main():
    require_real_inputs()

    cfg = load_config(ROOT / "configs" / "default.yaml")
    output_dir = ensure_dir(ROOT / cfg["metrics"]["output_dir"])
    sr = int(cfg["audio"]["sample_rate"])

    scene = generate_call_scene(cfg)
    pipeline = EchoGuardPipeline(cfg)
    outputs = pipeline.process(scene)

    raw_path = output_dir / "asr_raw_mic.wav"
    clean_path = output_dir / "asr_echoguard_clean.wav"
    near_path = output_dir / "asr_reference_near.wav"

    write_wav(raw_path, scene["mic"], sr)
    write_wav(clean_path, outputs["clean"], sr)
    write_wav(near_path, scene["near"], sr)

    reference = normalize_text((ROOT / "data" / "near_user.txt").read_text(encoding="utf-8"))

    model = WhisperModel("base", device="cpu", compute_type="int8")

    raw_transcript = transcribe(model, raw_path)
    clean_transcript = transcribe(model, clean_path)
    near_transcript = transcribe(model, near_path)

    raw_wer = wer(reference, raw_transcript)
    clean_wer = wer(reference, clean_transcript)
    near_wer = wer(reference, near_transcript)

    report = {
        "reference_text": reference,
        "raw_mic": {
            "audio": str(raw_path),
            "transcript": raw_transcript,
            "wer": float(raw_wer),
        },
        "echoguard_clean": {
            "audio": str(clean_path),
            "transcript": clean_transcript,
            "wer": float(clean_wer),
        },
        "near_clean_upper_bound": {
            "audio": str(near_path),
            "transcript": near_transcript,
            "wer": float(near_wer),
        },
        "wer_absolute_improvement": float(raw_wer - clean_wer),
        "wer_relative_improvement_percent": float(100.0 * (raw_wer - clean_wer) / max(raw_wer, 1e-12)),
    }

    with open(output_dir / "asr_comparison.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print("")
    print(f"Saved ASR comparison to: {output_dir / 'asr_comparison.json'}")


if __name__ == "__main__":
    main()