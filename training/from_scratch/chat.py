"""Tiny CPU inference demo for a trained Yusuf AI checkpoint."""
import argparse, json
from pathlib import Path
import torch
from model import YusufGPT

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(Path(__file__).resolve().parents[2] / "training/output/yusuf-ai-10m/yusuf_ai.pt"))
    p.add_argument("--prompt", default="Merhaba, nasılsın?")
    p.add_argument("--new-chars", type=int, default=400)
    args = p.parse_args()
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    cfg, stoi = ckpt["config"], ckpt["stoi"]
    itos = {v:k for k,v in stoi.items()}
    model = YusufGPT(cfg["vocab_size"], width=cfg["width"], layers=cfg["layers"],
                     heads=cfg["heads"], max_seq=cfg["max_seq"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    prefix = "Kullanıcı: " + args.prompt + "\nYusuf AI:"
    ids = [stoi.get(c, 1) for c in prefix]
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        for _ in range(args.new_chars):
            logits, _ = model(x[:, -cfg["max_seq"]:])
            nxt = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            x = torch.cat([x, nxt], dim=1)
            if nxt.item() == stoi.get("\n", -999) and x.size(1) > len(ids) + 30:
                break
    answer = "".join(itos.get(i, "") for i in x[0].tolist()[len(ids):])
    print(answer.strip())

if __name__ == "__main__":
    main()
