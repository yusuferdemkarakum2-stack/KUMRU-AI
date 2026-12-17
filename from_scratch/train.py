"""Train a tiny tokenizer and randomly initialized Yusuf Transformer."""
import argparse
import json
import os
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from model import YusufTransformer


class TokenDataset(Dataset):
    def __init__(self, ids, seq_len):
        self.ids = ids
        self.seq_len = seq_len

    def __len__(self):
        return max(0, (len(self.ids) - 1) // self.seq_len)

    def __getitem__(self, index):
        start = index * self.seq_len
        chunk = self.ids[start:start + self.seq_len + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True, help="UTF-8 training text file")
    parser.add_argument("--out", default="runs/yusuf-ai")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    args = parser.parse_args()

    if min(args.steps, args.seq_len, args.batch_size, args.vocab_size,
           args.dim, args.layers, args.heads) <= 0:
        raise SystemExit("All numeric training options must be positive.")
    if args.dim % args.heads:
        raise SystemExit("--dim must be divisible by --heads.")

    text = Path(args.text).read_text(encoding="utf-8")
    if len(text) < 10000:
        raise SystemExit("Training corpus is too small; provide a larger, licensed UTF-8 corpus.")
    os.makedirs(args.out, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=["[UNK]", "[BOS]", "[EOS]", "[PAD]"]
    )
    tokenizer.train_from_iterator([text], trainer=trainer)
    tokenizer.save(os.path.join(args.out, "tokenizer.json"))
    ids = tokenizer.encode(text).ids
    dataset = TokenDataset(ids, args.seq_len)
    if len(dataset) < 1:
        raise SystemExit("Not enough tokenized data; increase corpus size or reduce --seq-len.")
    # Keep the final partial batch so small corpora do not produce an empty loader.
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YusufTransformer(
        tokenizer.get_vocab_size(), args.dim, args.layers, args.heads,
        max_seq_len=args.seq_len
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    model.train()
    step = 0
    while step < args.steps:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % 100 == 0:
                print(f"step={step} loss={loss.item():.4f} device={device}")
            if step >= args.steps:
                break

    torch.save(model.state_dict(), os.path.join(args.out, "weights.pt"))
    config = {
        "name": "Yusuf AI",
        "version": "0.1.0",
        "architecture": "decoder_only_transformer",
        "vocab_size": tokenizer.get_vocab_size(),
        "dim": args.dim,
        "layers": args.layers,
        "heads": args.heads,
        "max_seq_len": args.seq_len,
        "trained_from_scratch": True,
        "memory_format": "json-v1"
    }
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
