"""Run a trained Yusuf AI checkpoint from the command line."""
import argparse
import json
from pathlib import Path

import torch
from model import YusufGPT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="training/output/yusuf-ai-10m/yusuf_ai.pt")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg, stoi = ck["config"], ck["stoi"]
    model = YusufGPT(
        vocab_size=cfg["vocab_size"],
        width=cfg["width"],
        layers=cfg["layers"],
        heads=cfg["heads"],
        max_seq=cfg["max_seq"],
        dropout=0.0,
    )
    model.load_state_dict(ck["model"])
    model.eval()

    prefix = "Kullanıcı: " + args.prompt.strip() + "\nYusuf AI:"
    ids = [stoi.get(ch, stoi["<unk>"]) for ch in prefix]
    generated = []
    with torch.no_grad():
        for _ in range(args.max_new_tokens):
            context = torch.tensor([ids[-cfg["max_seq"]:]], dtype=torch.long)
            logits, _ = model(context)
            next_logits = logits[0, -1, :]
            if args.greedy:
                next_id = int(torch.argmax(next_logits))
            else:
                temperature = max(0.1, args.temperature)
                next_logits = next_logits / temperature
                if args.top_k > 0:
                    k = min(args.top_k, next_logits.numel())
                    values, _ = torch.topk(next_logits, k)
                    next_logits[next_logits < values[-1]] = float("-inf")
                probs = torch.softmax(next_logits, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1))
            ids.append(next_id)
            if next_id in (stoi.get("\n", -1), stoi["<eos>"]):
                break
            # Reverse lookup is safe because character IDs are unique.
            ch = next((token for token, value in stoi.items() if len(token) == 1 and value == next_id), "")
            generated.append(ch)
    print("Yusuf AI:", "".join(generated).strip())


if __name__ == "__main__":
    main()
