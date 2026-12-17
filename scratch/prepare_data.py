"""Prepare a small, clean text corpus from the project's JSONL conversation data.

This is a reproducible starter pipeline, not a license to scrape arbitrary content.
Only add text you have permission to use and record its source/license in SOURCES.md.
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "training" / "seed.jsonl"
OUT = ROOT / "scratch" / "data"
SEED = 42
VAL_RATIO = 0.10
MIN_EXAMPLE_CHARS = 20


def load_examples():
    if not INPUT.exists():
        raise FileNotFoundError(f"Missing input dataset: {INPUT}")
    examples, seen = [], set()
    with INPUT.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc

            messages = item.get("messages", [])
            parts = []
            for message in messages:
                role = message.get("role")
                content = str(message.get("content", "")).strip()
                if role not in ("user", "assistant") or not content:
                    continue
                parts.append(f"<|{role}|>\n{content}")
            if not parts:
                continue

            sample = "\n".join(parts).strip()
            if len(sample) < MIN_EXAMPLE_CHARS or sample in seen:
                continue
            seen.add(sample)
            examples.append(sample)

    if len(examples) < 2:
        raise RuntimeError(
            "En az 2 geçerli, birbirinden farklı konuşma örneği gerekli."
        )
    return examples


def main():
    examples = load_examples()
    random.Random(SEED).shuffle(examples)
    val_count = max(1, round(len(examples) * VAL_RATIO))
    val_examples = examples[:val_count]
    train_examples = examples[val_count:]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "train.txt").write_text(
        "\n\n".join(train_examples) + "\n", encoding="utf-8"
    )
    (OUT / "val.txt").write_text(
        "\n\n".join(val_examples) + "\n", encoding="utf-8"
    )

    print(f"Örnek sayısı: {len(examples)}")
    print(f"Eğitim örneği: {len(train_examples)}")
    print(f"Doğrulama örneği: {len(val_examples)}")
    print(f"Eğitim karakteri: {(OUT / 'train.txt').stat().st_size}")
    print(f"Doğrulama karakteri: {(OUT / 'val.txt').stat().st_size}")
    print(f"Çıktı klasörü: {OUT}")
    print("Not: Bu küçük seed veri kümesi yalnızca boru hattı testidir.")


if __name__ == "__main__":
    main()
