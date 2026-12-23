"""Example-wise supervised character-level training for Yusuf AI (CPU)."""
import argparse
import json
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from model import YusufGPT

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training/output/yusuf-ai-10m"


def load_pairs():
    pairs = []
    for name in ("seed.jsonl", "lessons.jsonl", "qa_pairs.jsonl", "turkish_core.jsonl"):
        path = ROOT / "training" / name
        if not path.exists():
            continue
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{name}:{line_no} JSON hatası: {exc}") from exc
            msgs = row.get("messages", [])
            user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
            answer = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
            user, answer = user.strip(), answer.strip()
            if user and answer:
                # Normalize whitespace only; preserve Turkish letters and punctuation.
                key = (re.sub(r"\s+", " ", user), re.sub(r"\s+", " ", answer))
                pairs.append(key)
    return list(dict.fromkeys(pairs))


def encode_example(question, answer, stoi, max_seq):
    prefix = "Kullanıcı: " + question + "\nYusuf AI:"
    prompt = [stoi.get(c, stoi["<unk>"]) for c in prefix]
    target = [stoi.get(c, stoi["<unk>"]) for c in (" " + answer + "\n")]
    # Keep the answer's ending and as much of the prompt as fits.
    if len(target) > max_seq:
        target = target[:max_seq]
    prompt = prompt[-max(1, max_seq + 1 - len(target)):]
    ids = prompt + target
    labels = [-100] * len(prompt) + target
    # Shift once here so x[t] predicts y[t].
    x, y = ids[:-1], labels[1:]
    return x, y


def make_batch(examples, indices, stoi, max_seq):
    rows = [encode_example(*examples[i], stoi, max_seq) for i in indices]
    width = max(len(x) for x, _ in rows)
    xs = torch.full((len(rows), width), stoi["<pad>"], dtype=torch.long)
    ys = torch.full((len(rows), width), -100, dtype=torch.long)
    for i, (x, y) in enumerate(rows):
        xs[i, :len(x)] = torch.tensor(x, dtype=torch.long)
        ys[i, :len(y)] = torch.tensor(y, dtype=torch.long)
    return xs, ys


def batch_loss(model, examples, indices, stoi, max_seq, device="cpu"):
    x, y = make_batch(examples, indices, stoi, max_seq)
    x, y = x.to(device), y.to(device)
    logits, _ = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--resume", default="")
    a = p.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    pairs = load_pairs()
    if len(pairs) < 20:
        raise RuntimeError(f"Yeterli soru-cevap yok: {len(pairs)}. En az 20 örnek gerekli.")

    random.shuffle(pairs)
    val_count = max(2, len(pairs) // 10)
    train_pairs, val_pairs = pairs[val_count:], pairs[:val_count]

    all_text = "".join("Kullanıcı: " + q + "\nYusuf AI: " + ans + "\n" for q, ans in pairs)
    chars = sorted(set(all_text))
    stoi = {c: i + 4 for i, c in enumerate(chars)}
    stoi.update({"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3})

    if a.resume:
        raise RuntimeError("Bu sürümde eski checkpoint ile devam desteklenmiyor. Yeni mimari/veri düzeni için eğitimi sıfırdan başlat.")

    model = YusufGPT(len(stoi), max_seq=a.seq_len).to("cpu")
    params = sum(x.numel() for x in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.02)
    print(
        f"Örnek={len(pairs)} | eğitim={len(train_pairs)} | doğrulama={len(val_pairs)} "
        f"| karakter={len(all_text)} | sözlük={len(stoi)} | parametre={params:,} | CPU",
        flush=True,
    )

    def evaluate():
        model.eval()
        losses = []
        with torch.no_grad():
            for start in range(0, len(val_pairs), a.batch_size):
                ids = list(range(start, min(start + a.batch_size, len(val_pairs))))
                losses.append(batch_loss(model, val_pairs, ids, stoi, a.seq_len).item())
        model.train()
        return sum(losses) / max(1, len(losses))

    model.train()
    for step in range(1, a.steps + 1):
        indices = [random.randrange(len(train_pairs)) for _ in range(a.batch_size)]
        loss = batch_loss(model, train_pairs, indices, stoi, a.seq_len)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == a.steps:
            val_loss = evaluate()
            print(f"adım {step}/{a.steps} | eğitim_kaybı={loss.item():.4f} | doğrulama_kaybı={val_loss:.4f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    config = {
        "vocab_size": len(stoi), "width": 320, "layers": 8, "heads": 8,
        "max_seq": a.seq_len, "parameters": params, "training_steps": a.steps,
        "training_examples": len(train_pairs), "validation_examples": len(val_pairs),
        "total_examples": len(pairs), "training_characters": len(all_text),
        "language": "Turkish", "training_method": "example-wise-assistant-only",
        "tokenization": "character"
    }
    torch.save({"model": model.state_dict(), "stoi": stoi, "config": config}, OUT / "yusuf_ai.pt")
    (OUT / "vocab.json").write_text(json.dumps(stoi, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Model kaydedildi: {OUT / 'yusuf_ai.pt'}", flush=True)


if __name__ == "__main__":
    main()
