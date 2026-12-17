# Yusuf AI — from-scratch prototype

This folder defines a small decoder-only Transformer initialized with random
weights. It does not download or depend on Kumru or another pretrained model.

## Run

Python 3.10+ and PyTorch are required.

```bash
pip install torch
python scratch/train.py
```

The script reads `training/seed.jsonl` and writes
`scratch/output/yusuf_gpt.pt`. It uses CUDA when available and otherwise CPU.
The default configuration is intentionally tiny for an architecture smoke test.

## Important limitations

- The current seed corpus is far too small to teach useful language ability.
- Character-level tokenization and a short context are for a proof of concept.
- A useful model from random initialization needs a much larger, legally usable,
  carefully filtered corpus and substantial compute.
- This script has not been run and no trained checkpoint exists yet.
- The prototype is not GGUF-compatible yet; tokenizer/export work comes later.

## Safety behavior research

The project may study refusal behavior and response style using safe evaluation
examples. It will not train the model to facilitate malware, credential theft,
covert surveillance, unauthorized access, or evasion. "Abliterated" is not a
technical guarantee of capability or quality; this project prioritizes a useful,
transparent assistant with defensive cybersecurity support.
