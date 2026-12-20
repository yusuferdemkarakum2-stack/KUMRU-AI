"""Train Yusuf AI from random initialization on Turkish text; CPU only."""
import argparse, json, random
from pathlib import Path
import torch
from model import YusufGPT

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training" / "output" / "yusuf-ai-10m"

def load_text():
    pieces = []
    corpus = ROOT / "training" / "corpus.txt"
    if corpus.exists():
        pieces.append(corpus.read_text(encoding="utf-8"))
    seed = ROOT / "training" / "seed.jsonl"
    if seed.exists():
        for line in seed.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            for msg in item.get("messages", []):
                role = msg.get("role")
                content = msg.get("content", "")
                if role == "user":
                    pieces.append("\nKullanıcı: " + content)
                elif role == "assistant":
                    pieces.append("\nYusuf AI: " + content)
    text = "\n".join(pieces).strip()
    if len(text) < 2000:
        raise RuntimeError("Eğitim metni çok kısa. training/corpus.txt dosyasına lisansı uygun Türkçe metinler ekleyin.")
    return text

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cpu")
    text = load_text()
    chars = sorted(set(text))
    stoi = {ch: i + 4 for i, ch in enumerate(chars)}
    stoi.update({"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3})
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    if len(ids) < args.seq_len + 2:
        raise RuntimeError("Metin, seçilen seq-len için yeterince uzun değil.")
    split = max(args.seq_len + 1, int(len(ids) * 0.95))
    train_ids, val_ids = ids[:split], ids[split:]
    if len(val_ids) < args.seq_len + 1:
        val_ids = train_ids[-(args.seq_len + 1):]
    model = YusufGPT(len(stoi), max_seq=args.seq_len).to(device)
    params = sum(x.numel() for x in model.parameters())
    print(f"Parametre sayısı: {params:,}; vocab: {len(stoi)}; karakter: {len(ids):,}; cihaz: CPU")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    def batch(source):
        starts = torch.randint(0, len(source) - args.seq_len - 1, (args.batch_size,))
        x = torch.stack([source[s:s+args.seq_len] for s in starts])
        y = torch.stack([source[s+1:s+args.seq_len+1] for s in starts])
        return x, y
    model.train()
    for step in range(1, args.steps + 1):
        x, y = batch(train_ids)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 25 == 0:
            print(f"adım {step}/{args.steps} | kayıp {loss.item():.4f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "stoi": stoi, "config": {
        "vocab_size": len(stoi), "width": 320, "layers": 8, "heads": 8,
        "max_seq": args.seq_len, "parameters": params, "training_steps": args.steps,
        "training_characters": len(ids), "language": "Turkish"
    }}, OUT / "yusuf_ai.pt")
    (OUT / "vocab.json").write_text(json.dumps(stoi, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Model kaydedildi: {OUT / 'yusuf_ai.pt'}")

if __name__ == "__main__":
    main()
