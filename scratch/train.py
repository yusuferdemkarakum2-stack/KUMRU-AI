"""Train YusufGPT from random initialization on the project's own text corpus."""
import json
import os
import random
import torch
from model import YusufGPT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "training", "seed.jsonl")
OUT_DIR = os.path.join(ROOT, "scratch", "output")
os.makedirs(OUT_DIR, exist_ok=True)

BLOCK_SIZE = 128
BATCH_SIZE = 16
STEPS = 2000
EVAL_INTERVAL = 200
LEARNING_RATE = 3e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
random.seed(42)

def read_corpus():
    texts = []
    with open(DATA_PATH, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            for message in item.get("messages", []):
                if message.get("role") in ("user", "assistant"):
                    texts.append(message.get("content", ""))
    if not texts:
        raise RuntimeError("No training text found in seed.jsonl")
    return "\n".join(texts)

text = read_corpus()
alphabet = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(alphabet)}
itos = {i: ch for ch, i in stoi.items()}
data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
split = max(1, int(0.9 * len(data)))
train_data, val_data = data[:split], data[split:]
if len(val_data) <= BLOCK_SIZE:
    val_data = train_data

def get_batch(source):
    if len(source) <= BLOCK_SIZE + 1:
        source = train_data
    starts = torch.randint(0, len(source) - BLOCK_SIZE - 1, (BATCH_SIZE,))
    x = torch.stack([source[i:i + BLOCK_SIZE] for i in starts])
    y = torch.stack([source[i + 1:i + BLOCK_SIZE + 1] for i in starts])
    return x.to(DEVICE), y.to(DEVICE)

model = YusufGPT(vocab_size=len(alphabet), block_size=BLOCK_SIZE).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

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
        print(f"step {step}: train={loss.item():.4f}, val={val_loss.item():.4f}")

checkpoint = {
    "model_state": model.state_dict(),
    "stoi": stoi,
    "itos": itos,
    "config": {"vocab_size": len(alphabet), "block_size": BLOCK_SIZE,
               "n_embd": 128, "n_head": 4, "n_layer": 4},
}
torch.save(checkpoint, os.path.join(OUT_DIR, "yusuf_gpt.pt"))
print("Saved scratch model. This is a tiny research prototype, not a capable assistant yet.")
