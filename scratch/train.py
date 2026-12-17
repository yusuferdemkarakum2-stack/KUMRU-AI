"""Train the tiny YusufGPT prototype from random initialization.

Run from the repository root:
    python scratch/prepare_data.py
    python scratch/train.py

This character-level model is an architecture smoke test, not a capable assistant.
"""
import os
import random
from pathlib import Path

import torch

from model import YusufGPT

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "scratch" / "data"
TRAIN_PATH = DATA_DIR / "train.txt"
VAL_PATH = DATA_DIR / "val.txt"
OUT_DIR = ROOT / "scratch" / "output"

BLOCK_SIZE = int(os.getenv("BLOCK_SIZE", "128"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "8"))
STEPS = int(os.getenv("STEPS", "500"))
EVAL_INTERVAL = int(os.getenv("EVAL_INTERVAL", "100"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "0.0003"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(42)
random.seed(42)


def read_text(path):
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. First run: python scratch/prepare_data.py"
        )
    return path.read_text(encoding="utf-8")


train_text = read_text(TRAIN_PATH)
val_text = read_text(VAL_PATH)
all_text = train_text + val_text
alphabet = sorted(set(all_text))
stoi = {ch: index for index, ch in enumerate(alphabet)}
itos = {index: ch for ch, index in stoi.items()}

train_data = torch.tensor([stoi[ch] for ch in train_text], dtype=torch.long)
val_data = torch.tensor([stoi[ch] for ch in val_text], dtype=torch.long)

if len(train_data) <= BLOCK_SIZE + 1:
    raise RuntimeError(
        f"Eğitim metni çok kısa ({len(train_data)} karakter). "
        f"BLOCK_SIZE={BLOCK_SIZE}; daha fazla izinli veri ekleyin "
        "veya yalnızca deneme için BLOCK_SIZE değerini küçültün."
    )


def get_batch(source):
    if len(source) <= BLOCK_SIZE + 1:
        raise RuntimeError(
            "Doğrulama verisi batch üretmek için kısa. "
            "Daha fazla veri ekleyin veya VAL_RATIO ayarını değiştirin."
        )
    starts = torch.randint(0, len(source) - BLOCK_SIZE - 1, (BATCH_SIZE,))
    x = torch.stack([source[i:i + BLOCK_SIZE] for i in starts])
    y = torch.stack([source[i + 1:i + BLOCK_SIZE + 1] for i in starts])
    return x.to(DEVICE), y.to(DEVICE)


OUT_DIR.mkdir(parents=True, exist_ok=True)
model = YusufGPT(
    vocab_size=len(alphabet),
    block_size=BLOCK_SIZE,
    n_embd=128,
    n_head=4,
    n_layer=4,
).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

print(f"Cihaz: {DEVICE}")
print(f"Karakter sözlüğü: {len(alphabet)}")
print(f"Eğitim/doğrulama: {len(train_data)}/{len(val_data)} karakter")
print(f"Adım: {STEPS}")

for step in range(STEPS):
    model.train()
    xb, yb = get_batch(train_data)
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % EVAL_INTERVAL == 0 or step == STEPS - 1:
        model.eval()
        with torch.no_grad():
            vx, vy = get_batch(val_data)
            _, val_loss = model(vx, vy)
        print(
            f"adım {step}: eğitim={loss.item():.4f}, "
            f"doğrulama={val_loss.item():.4f}"
        )

checkpoint = {
    "model_state": model.state_dict(),
    "stoi": stoi,
    "itos": itos,
    "config": {
        "vocab_size": len(alphabet),
        "block_size": BLOCK_SIZE,
        "n_embd": 128,
        "n_head": 4,
        "n_layer": 4,
    },
    "training_note": "Tiny character-level prototype; not production-ready.",
}
checkpoint_path = OUT_DIR / "yusuf_gpt.pt"
torch.save(checkpoint, checkpoint_path)
print(f"Kontrol noktası kaydedildi: {checkpoint_path}")
