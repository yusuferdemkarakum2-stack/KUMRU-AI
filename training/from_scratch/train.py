"""Supervised character-level training for Yusuf AI. CPU compatible."""
import argparse, json, random
from pathlib import Path
import torch
import torch.nn.functional as F
from model import YusufGPT

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training/output/yusuf-ai-10m"

def load_pairs():
    pairs = []
    for name in ("seed.jsonl", "lessons.jsonl", "qa_pairs.jsonl"):
        path = ROOT / "training" / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row.get("messages", [])
            user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
            answer = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
            if user.strip() and answer.strip():
                pairs.append((user.strip(), answer.strip()))
    # Remove exact duplicates without changing order.
    return list(dict.fromkeys(pairs))

def encode_pairs(pairs, stoi):
    ids, labels = [], []
    for question, answer in pairs:
        prefix = "Kullanıcı: " + question + "\nYusuf AI:"
        prompt_ids = [stoi.get(c, 1) for c in prefix]
        answer_ids = [stoi.get(c, 1) for c in (" " + answer + "\n")]
        ids.extend(prompt_ids + answer_ids)
        labels.extend([-100] * len(prompt_ids) + answer_ids)
    return torch.tensor(ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)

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
    all_text = "".join("Kullanıcı: " + q + "\nYusuf AI: " + a_ + "\n" for q, a_ in pairs)
    chars = sorted(set(all_text))
    stoi = {c: i + 4 for i, c in enumerate(chars)}
    stoi.update({"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3})

    model = YusufGPT(len(stoi), max_seq=a.seq_len)
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        old_stoi = ck["stoi"]
        merged = dict(old_stoi)
        nxt = max(merged.values()) + 1
        for ch in sorted(set(stoi) - set(merged)):
            if len(ch) == 1:
                merged[ch] = nxt
                nxt += 1
        model = YusufGPT(len(old_stoi), width=cfg["width"], layers=cfg["layers"],
                         heads=cfg["heads"], max_seq=cfg["max_seq"])
        model.load_state_dict(ck["model"])
        if len(merged) != len(old_stoi):
            # Vocabulary expansion is deliberately not implicit; start fresh instead.
            raise RuntimeError("Devam checkpoint sözlüğü değişti. Yeni eğitim için --resume kullanma.")
        stoi = merged

    train_ids, train_labels = encode_pairs(train_pairs, stoi)
    val_ids, val_labels = encode_pairs(val_pairs, stoi)
    if len(train_ids) <= a.seq_len or len(val_ids) <= 2:
        raise RuntimeError("Eğitim/doğrulama verisi çok kısa.")
    model.to("cpu")
    params = sum(x.numel() for x in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    print(f"Örnek={len(pairs)} | eğitim={len(train_pairs)} | doğrulama={len(val_pairs)} | karakter={len(all_text)} | parametre={params:,} | CPU", flush=True)

    def evaluate():
        model.eval()
        with torch.no_grad():
            starts = [random.randint(0, max(0, len(val_ids)-a.seq_len-1)) for _ in range(min(8, a.batch_size))]
            xs = torch.stack([val_ids[s:s+a.seq_len] for s in starts])
            ys = torch.stack([val_labels[s+1:s+a.seq_len+1] for s in starts])
            logits, _ = model(xs)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ys.reshape(-1), ignore_index=-100)
        model.train()
        return float(loss)

    model.train()
    for step in range(1, a.steps + 1):
        starts = torch.randint(0, len(train_ids)-a.seq_len-1, (a.batch_size,))
        x = torch.stack([train_ids[s:s+a.seq_len] for s in starts])
        y = torch.stack([train_labels[s+1:s+a.seq_len+1] for s in starts])
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 100 == 0 or step == a.steps:
            print(f"adım {step}/{a.steps} | eğitim_kaybı={loss.item():.4f} | doğrulama_kaybı={evaluate():.4f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "stoi": stoi, "config": {
        "vocab_size": len(stoi), "width": 320, "layers": 8, "heads": 8,
        "max_seq": a.seq_len, "parameters": params, "training_steps": a.steps,
        "training_examples": len(train_pairs), "validation_examples": len(val_pairs),
        "training_characters": len(all_text), "language": "Turkish",
        "training_method": "assistant-only-supervised"
    }}, OUT / "yusuf_ai.pt")
    (OUT / "vocab.json").write_text(json.dumps(stoi, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Model kaydedildi: {OUT / 'yusuf_ai.pt'}", flush=True)

if __name__ == "__main__":
    main()
