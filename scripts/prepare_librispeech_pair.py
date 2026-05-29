import sys
from pathlib import Path
import json
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from echoguard.io_audio import read_wav_mono, write_wav
from echoguard.utils import load_config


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

                text = text.lower().strip()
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

    if len(items) < 2:
        raise ValueError("Need at least two utterances from LibriSpeech")

    return items


def score_item(item, target_duration):
    words = item["words"]
    bad_count = sum(1 for w in words if w in BAD_WORDS)
    duration_error = abs(item["duration_sec"] - target_duration)
    length_error = abs(item["num_words"] - 9)
    return bad_count * 100.0 + duration_error * 5.0 + length_error


def choose_pair(items, far_max_duration, near_max_duration):
    far_candidates = [
        x for x in items
        if 2.0 <= x["duration_sec"] <= far_max_duration
        and 5 <= x["num_words"] <= 14
    ]

    near_candidates = [
        x for x in items
        if 1.8 <= x["duration_sec"] <= near_max_duration
        and 5 <= x["num_words"] <= 12
    ]

    if len(far_candidates) < 1:
        far_candidates = [x for x in items if x["duration_sec"] <= far_max_duration]

    if len(near_candidates) < 1:
        near_candidates = [x for x in items if x["duration_sec"] <= near_max_duration]

    far_candidates.sort(key=lambda x: score_item(x, min(3.8, far_max_duration)))
    near_candidates.sort(key=lambda x: score_item(x, min(2.8, near_max_duration)))

    far = far_candidates[0]

    near = None
    for item in near_candidates:
        if item["utt_id"] != far["utt_id"]:
            near = item
            break

    if near is None:
        raise ValueError("Could not choose distinct far and near utterances")

    return far, near


def main():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    external_dir = ROOT / "data" / "external"
    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    far_max_duration = float(cfg["simulation"]["far_duration_sec"]) - 0.2
    near_max_duration = float(cfg["simulation"]["near_duration_sec"]) - 0.2

    root = find_librispeech_root(external_dir)
    items = collect_utterances(root)
    far, near = choose_pair(items, far_max_duration, near_max_duration)

    far_audio, sr = read_wav_mono(far["audio_path"], 16000)
    near_audio, sr = read_wav_mono(near["audio_path"], 16000)

    write_wav(data_dir / "far_agent.wav", far_audio, 16000)
    write_wav(data_dir / "near_user.wav", near_audio, 16000)

    with (data_dir / "near_user.txt").open("w", encoding="utf-8") as f:
        f.write(near["text"].strip() + "\n")

    manifest = {
        "dataset_root": str(root),
        "far_agent": {
            "utt_id": far["utt_id"],
            "source": str(far["audio_path"]),
            "duration_sec": far["duration_sec"],
            "text": far["text"],
            "output": str(data_dir / "far_agent.wav"),
        },
        "near_user": {
            "utt_id": near["utt_id"],
            "source": str(near["audio_path"]),
            "duration_sec": near["duration_sec"],
            "text": near["text"],
            "output": str(data_dir / "near_user.wav"),
            "transcript": str(data_dir / "near_user.txt"),
        },
    }

    with (data_dir / "librispeech_pair_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()