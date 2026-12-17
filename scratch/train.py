"""Train tiny YusufGPT from random initialization using a trained BPE tokenizer."""
import os
import random
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import YusufGPT

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "scratch" / "data"
OUT_DIR = ROOT / "scratch" / "output"
TRAIN_PATH = DATA_DIR / "train.txt"
VAL_PATH = DATA_DIR / "val.txt"
TOKENIZER_PATH = OUT_DIR / "tokenizer.json"

REQUESTED_BLOCK_SIZE = int(os.getenv("BLOCK_SIZE", "128"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "8"))
STEPS = int(os.getenv("STEPS", "500"))
EVAL_INTERVAL = int(os.getenv("EVAL_INTERVAL", "100"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "0.0003"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(42)
random.seed(42)


def read_text(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} bulunamadı.")
    return path.read_text(encoding="utf-8")


def encode(tokenizer, value):
    return torch.tensor(tokenizer.encode(value).ids, dtype=torch.long)


train_text = read_text(TRAIN_PATH)
val_text = read_text(VAL_PATH)
if not TOKENIZER_PATH.exists():
    raise FileNotFoundError(
        "BPE tokenizer bulunamadı. Önce: python scratch/train_tokenizer.py"
    )

tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
train_data = encode(tokenizer, train_text)
val_data = encode(tokenizer, val_text)

if len(train_data) < 16:
    raise RuntimeError("Eğitim token sayısı çok az; veri kümesini büyütün.")

BLOCK_SIZE = min(REQUESTED_BLOCK_SIZE, len(train_data) - 2)
if len(val_data) <= BLOCK_SIZE + 1:
    print("Uyarı: Doğrulama bölümü kısa; prototip kontrolü için eğitim verisi kullanılacak.")
    val_data = train_data

def get_batch(source):
    starts = torch.randint(0, len(source) - BLOCK_SIZE - 1, (BATCH_SIZE,))
    x = torch.stack([source[i:i + BLOCK_SIZE] for i in starts])
    y = torch.stack([source[i + 1:i + BLOCK_SIZE + 1] for i in starts])
    return x.to(DEVICE), y.to(DEVICE)


OUT_DIR.mkdir(parents=True, exist_ok=True)
vocab_size = tokenizer.get_vocab_size()
model = YusufGPT(
    vocab_size=vocab_size,
    block_size=BLOCK_SIZE,
    n_embd=128,
    n_head=4,
    n_layer=4,
).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

print(f"Cihaz: {DEVICE}")
print(f"BPE sözlüğü: {vocab_size}")
print(f"Eğitim/doğrulama tokenı: {len(train_data)}/{len(val_data)}")
print(f"Bağlam: {BLOCK_SIZE}; adım: {STEPS}")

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

checkpoint_path = OUT_DIR / "yusuf_gpt.pt"
torch.save(
    {
        "model_state": model.state_dict(),
        "config": {
            "vocab_size": vocab_size,
            "block_size": BLOCK_SIZE,
            "n_embd": 128,
            "n_head": 4,
            "n_layer": 4,
        },
        "tokenizer_path": "scratch/output/tokenizer.json",
        "training_note": "Tiny BPE prototype; not production-ready.",
    },
    checkpoint_path,
)
print(f"Model kontrol noktası kaydedildi: {checkpoint_path}")
