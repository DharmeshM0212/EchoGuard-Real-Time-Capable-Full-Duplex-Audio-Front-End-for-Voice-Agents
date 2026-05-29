import sys
from pathlib import Path
import json
import csv
import re
import soundfile as sf
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from faster_whisper import WhisperModel
from jiwer import wer

from echoguard.utils import load_config, ensure_dir
from echoguard.io_audio import read_wav_mono, write_wav
from echoguard.simulator import generate_call_scene
from echoguard.pipeline import EchoGuardPipeline


BAD_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty",
    "sixty", "seventy", "eighty", "ninety", "hundred", "thousand",
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
    "ninth", "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth",
    "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth",
    "twentieth", "thirtieth"
}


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


def find_librispeech_root(base):
    base = Path(base)

    candidates = [
        base / "LibriSpeech",
        base / "dev-clean-2",
        base / "LibriSpeech" / "dev-clean-2",
    ]

    for c in candidates:
        if c.exists():
            return c

    for p in base.rglob("*.trans.txt"):
        return p.parents[2]

    raise FileNotFoundError(f"Could not find LibriSpeech folder inside {base}")


def audio_duration_sec(path):
    info = sf.info(str(path))
    return float(info.frames / info.samplerate)


def collect_utterances(root):
    root = Path(root)
    items = []

    for trans_file in root.rglob("*.trans.txt"):
        with trans_file.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(" ", 1)
                if len(parts) != 2:
                    continue

                utt_id, text = parts
                audio_path = trans_file.parent / f"{utt_id}.flac"

                if not audio_path.exists():
                    audio_path = trans_file.parent / f"{utt_id}.wav"

                if not audio_path.exists():
                    continue

                text = normalize_text(text)
                words = text.split()
                duration = audio_duration_sec(audio_path)

                items.append({
                    "utt_id": utt_id,
                    "text": text,
                    "words": words,
                    "num_words": len(words),
                    "duration_sec": duration,
                    "audio_path": audio_path,
                })

    if len(items) < 20:
        raise ValueError("Need at least 20 utterances from LibriSpeech")

    return items


def score_item(item, target_duration):
    words = item["words"]
    bad_count = sum(1 for w in words if w in BAD_WORDS)
    duration_error = abs(item["duration_sec"] - target_duration)
    length_error = abs(item["num_words"] - 9)
    return bad_count * 100.0 + duration_error * 5.0 + length_error


def select_candidates(items, max_duration, target_duration, min_words=5, max_words=13):
    candidates = [
        x for x in items
        if 1.8 <= x["duration_sec"] <= max_duration
        and min_words <= x["num_words"] <= max_words
    ]

    if len(candidates) < 20:
        candidates = [
            x for x in items
            if x["duration_sec"] <= max_duration
            and min_words <= x["num_words"] <= max_words
        ]

    candidates.sort(key=lambda x: score_item(x, target_duration))
    return candidates


def build_pairs(items, cfg, num_pairs):
    far_max_duration = float(cfg["simulation"]["far_duration_sec"]) - 0.2
    near_max_duration = float(cfg["simulation"]["near_duration_sec"]) - 0.2

    far_candidates = select_candidates(
        items,
        far_max_duration,
        min(3.8, far_max_duration),
        5,
        14,
    )

    near_candidates = select_candidates(
        items,
        near_max_duration,
        min(2.8, near_max_duration),
        5,
        12,
    )

    pairs = []
    used = set()

    i = 0
    j = 0

    while len(pairs) < num_pairs and i < len(far_candidates) and j < len(near_candidates):
        far = far_candidates[i]
        near = near_candidates[j]

        if far["utt_id"] != near["utt_id"] and far["utt_id"] not in used and near["utt_id"] not in used:
            pairs.append((far, near))
            used.add(far["utt_id"])
            used.add(near["utt_id"])
            i += 1
            j += 1
        else:
            j += 1
            if j >= len(near_candidates):
                i += 1
                j = 0

    if len(pairs) < num_pairs:
        raise ValueError(f"Could only build {len(pairs)} pairs, requested {num_pairs}")

    return pairs


def prepare_pair_files(far, near):
    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    far_audio, sr = read_wav_mono(far["audio_path"], 16000)
    near_audio, sr = read_wav_mono(near["audio_path"], 16000)

    write_wav(data_dir / "far_agent.wav", far_audio, 16000)
    write_wav(data_dir / "near_user.wav", near_audio, 16000)

    with (data_dir / "near_user.txt").open("w", encoding="utf-8") as f:
        f.write(near["text"].strip() + "\n")


def run_pair(pair_index, far, near, cfg, model, output_dir):
    prepare_pair_files(far, near)

    scene = generate_call_scene(cfg, seed=7 + pair_index)
    pipeline = EchoGuardPipeline(cfg)
    outputs = pipeline.process(scene)

    pair_dir = output_dir / f"pair_{pair_index:02d}_{near['utt_id']}"
    pair_dir.mkdir(parents=True, exist_ok=True)

    raw_path = pair_dir / "raw_mic.wav"
    clean_path = pair_dir / "echoguard_clean.wav"
    near_ref_path = pair_dir / "near_reference.wav"

    write_wav(raw_path, scene["mic"], 16000)
    write_wav(clean_path, outputs["clean"], 16000)
    write_wav(near_ref_path, scene["near"], 16000)

    reference = normalize_text(near["text"])

    raw_transcript = transcribe(model, raw_path)
    clean_transcript = transcribe(model, clean_path)
    near_transcript = transcribe(model, near_ref_path)

    raw_wer = float(wer(reference, raw_transcript))
    clean_wer = float(wer(reference, clean_transcript))
    near_wer = float(wer(reference, near_transcript))

    result = {
        "pair_index": pair_index,
        "far_utt_id": far["utt_id"],
        "near_utt_id": near["utt_id"],
        "far_duration_sec": far["duration_sec"],
        "near_duration_sec": near["duration_sec"],
        "reference_text": reference,
        "raw_transcript": raw_transcript,
        "echoguard_transcript": clean_transcript,
        "near_reference_transcript": near_transcript,
        "raw_wer": raw_wer,
        "echoguard_wer": clean_wer,
        "near_reference_wer": near_wer,
        "absolute_wer_improvement": raw_wer - clean_wer,
        "relative_wer_improvement_percent": 100.0 * (raw_wer - clean_wer) / max(raw_wer, 1e-12),
        "estimated_delay_samples": int(outputs["estimated_delay_samples"]),
        "true_delay_samples": int(scene["truth"]["echo_delay_samples"]),
        "delay_error_samples": int(outputs["estimated_delay_samples"] - scene["truth"]["echo_delay_samples"]),
        "mean_erle_db": float(outputs["mean_erle_db"]),
        "median_erle_db": float(outputs["median_erle_db"]),
    }

    with (pair_dir / "result.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


def summarize(results):
    raw = np.asarray([r["raw_wer"] for r in results], dtype=np.float64)
    clean = np.asarray([r["echoguard_wer"] for r in results], dtype=np.float64)
    near = np.asarray([r["near_reference_wer"] for r in results], dtype=np.float64)
    abs_gain = raw - clean

    improved = np.sum(clean < raw)
    same_or_better = np.sum(clean <= raw)

    return {
        "num_pairs": int(len(results)),
        "mean_raw_wer": float(np.mean(raw)),
        "mean_echoguard_wer": float(np.mean(clean)),
        "mean_near_reference_wer": float(np.mean(near)),
        "median_raw_wer": float(np.median(raw)),
        "median_echoguard_wer": float(np.median(clean)),
        "mean_absolute_wer_improvement": float(np.mean(abs_gain)),
        "mean_relative_wer_improvement_percent": float(100.0 * (np.mean(raw) - np.mean(clean)) / max(np.mean(raw), 1e-12)),
        "pairs_improved": int(improved),
        "pairs_same_or_better": int(same_or_better),
        "mean_delay_error_samples": float(np.mean([r["delay_error_samples"] for r in results])),
        "mean_erle_db": float(np.mean([r["mean_erle_db"] for r in results])),
    }


def write_csv(results, path):
    keys = list(results[0].keys())

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in results:
            writer.writerow(row)


def main():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    output_dir = ensure_dir(ROOT / "outputs" / "asr_batch")
    external_dir = ROOT / "data" / "external"

    root = find_librispeech_root(external_dir)
    items = collect_utterances(root)
    pairs = build_pairs(items, cfg, num_pairs=10)

    model = WhisperModel("base", device="cpu", compute_type="int8")

    results = []

    for idx, (far, near) in enumerate(pairs, start=1):
        print(f"Running pair {idx}/10 | far={far['utt_id']} near={near['utt_id']}")
        result = run_pair(idx, far, near, cfg, model, output_dir)
        results.append(result)
        print(f"raw WER={result['raw_wer']:.3f} | EchoGuard WER={result['echoguard_wer']:.3f} | gain={result['absolute_wer_improvement']:.3f}")

    summary = summarize(results)

    write_csv(results, output_dir / "asr_batch_results.csv")

    with (output_dir / "asr_batch_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with (output_dir / "asr_batch_manifest.json").open("w", encoding="utf-8") as f:
        json.dump({
            "dataset_root": str(root),
            "num_pairs": 10,
            "pairs": [
                {
                    "pair_index": i + 1,
                    "far_utt_id": far["utt_id"],
                    "far_text": far["text"],
                    "near_utt_id": near["utt_id"],
                    "near_text": near["text"],
                }
                for i, (far, near) in enumerate(pairs)
            ],
        }, f, indent=2)

    print("")
    print(json.dumps(summary, indent=2))
    print("")
    print(f"Saved: {output_dir / 'asr_batch_results.csv'}")
    print(f"Saved: {output_dir / 'asr_batch_summary.json'}")


if __name__ == "__main__":
    main()