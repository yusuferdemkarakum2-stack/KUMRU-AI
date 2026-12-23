"""Train a tiny Hugging Face LlamaForCausalLM model from scratch for Yusuf AI."""
import argparse
import json
import random
import re
from pathlib import Path

import torch
import sentencepiece as spm
from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizerFast

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training/output/yusuf-ai-pocket-ai"
SPECIAL = ["<s>", "</s>", "<unk>", "<pad>"]


def load_pairs():
    pairs = []
    for name in ("seed.jsonl", "lessons.jsonl", "qa_pairs.jsonl", "turkish_core.jsonl"):
        path = ROOT / "training" / name
        if not path.exists():
            continue
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row.get("messages", [])
            user = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
            answer = next((m.get("content", "") for m in messages if m.get("role") == "assistant"), "")
            user, answer = user.strip(), answer.strip()
            if user and answer:
                pairs.append((re.sub(r"\\s+", " ", user), answer))
    return list(dict.fromkeys(pairs))


def train_tokenizer(pairs, vocab_size):
    OUT.mkdir(parents=True, exist_ok=True)
    texts = []
    for question, answer in pairs:
        texts.extend([f"Kullanıcı: {question}\\nYusuf AI:", answer])
    model_prefix = str(OUT / "yusuf-tokenizer")
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(texts),
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
        hard_vocab_limit=False,
    )
    return LlamaTokenizerFast(
        vocab_file=model_prefix + ".model",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        model_max_length=512,
    )
