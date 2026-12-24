"""Train a tiny Hugging Face LlamaForCausalLM model from scratch for Yusuf AI."""
import argparse
import json
import random
import re
from pathlib import Path

import torch
import sentencepiece as spm
from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training/output/yusuf-ai-pocket-ai"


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
                pairs.append((re.sub(r"\s+", " ", user), answer))
    return list(dict.fromkeys(pairs))


def train_tokenizer(pairs, vocab_size):
    OUT.mkdir(parents=True, exist_ok=True)
    texts = []
    for question, answer in pairs:
        texts.extend([f"Kullanıcı: {question}\nYusuf AI:", answer])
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
        byte_fallback=True,
        hard_vocab_limit=False,
    )
    return LlamaTokenizer(
        vocab_file=model_prefix + ".model",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        model_max_length=512,
    )


def encode_pair(tokenizer, question, answer, max_seq):
    prompt = f"Kullanıcı: {question}\nYusuf AI:"
    prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    answer_ids = answer_ids[: max(1, max_seq - 2)]
    answer_ids.append(tokenizer.eos_token_id)
    if len(answer_ids) >= max_seq:
        answer_ids = answer_ids[:max_seq]
        answer_ids[-1] = tokenizer.eos_token_id
    prompt_ids = prompt_ids[-(max_seq - len(answer_ids)):]
    ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids
    return ids, labels


def collate(rows, pad_id):
    width = max(len(ids) for ids, _ in rows)
    input_ids, labels, masks = [], [], []
    for ids, target in rows:
        pad = width - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(target + [-100] * pad)
        masks.append([1] * len(ids) + [0] * pad)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(masks, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seq-len", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    pairs = load_pairs()
    if len(pairs) < 20:
        raise RuntimeError(f"Yeterli soru-cevap yok: {len(pairs)}. En az 20 örnek gerekli.")

    random.shuffle(pairs)
    val_count = max(2, len(pairs) // 10)
    base_train_pairs, val_pairs = pairs[val_count:], pairs[:val_count]

    # Add prompt-form variations only to the training split. Validation remains
    # untouched so paraphrases of the same answer cannot leak into validation.
    train_pairs = []
    prefixes = (
        "Bunu açıklar mısın: ",
        "Bana anlatır mısın: ",
        "Kısaca bilgi verir misin: ",
    )
    for question, answer in base_train_pairs:
        train_pairs.append((question, answer))
        for prefix in prefixes:
            train_pairs.append((prefix + question, answer))

    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer = train_tokenizer(train_pairs, args.vocab_size)

    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=320,
        intermediate_size=896,
        num_hidden_layers=6,
        num_attention_heads=10,
        num_key_value_heads=5,
        max_position_embeddings=args.seq_len,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        tie_word_embeddings=False,
        attention_bias=False,
        mlp_bias=False,
    )
    model = LlamaForCausalLM(config).to("cpu")
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=0.02)
    train_encoded = [encode_pair(tokenizer, q, a, args.seq_len) for q, a in train_pairs]
    val_encoded = [encode_pair(tokenizer, q, a, args.seq_len) for q, a in val_pairs]

    print(
        f"Architecture=LlamaForCausalLM | örnek={len(pairs)} | eğitim={len(train_pairs)} "
        f"| doğrulama={len(val_pairs)} | vocab={len(tokenizer)} | parametre={params:,} | CPU",
        flush=True,
    )

    def evaluate():
        model.eval()
        losses = []
        with torch.no_grad():
            for start in range(0, len(val_encoded), args.batch_size):
                batch = collate(val_encoded[start:start + args.batch_size], tokenizer.pad_token_id)
                ids, mask, labels = [x.to("cpu") for x in batch]
                losses.append(model(input_ids=ids, attention_mask=mask, labels=labels).loss.item())
        model.train()
        return sum(losses) / max(1, len(losses))

    model.train()
    for step in range(1, args.steps + 1):
        chosen = [train_encoded[random.randrange(len(train_encoded))] for _ in range(args.batch_size)]
        ids, mask, labels = [x.to("cpu") for x in collate(chosen, tokenizer.pad_token_id)]
        loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            val_loss = evaluate()
            print(f"adım {step}/{args.steps} | eğitim_kaybı={loss.item():.4f} | doğrulama_kaybı={val_loss:.4f}", flush=True)

    model.save_pretrained(OUT, safe_serialization=True)
    tokenizer.save_pretrained(OUT)
    metadata = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "parameters": params,
        "training_steps": args.steps,
        "training_examples_after_safe_prompt_augmentation": len(train_pairs),
        "base_training_examples": len(base_train_pairs),
        "validation_examples": len(val_pairs),
        "total_unique_examples": len(pairs),
        "vocab_size_requested": args.vocab_size,
        "language": "Turkish",
        "training_method": "from-scratch-supervised-causal-lm",
        "tokenization": "sentencepiece-bpe",
        "pocket_ai_target": "GGUF / llama.cpp / Llama architecture",
        "quality_note": "Experimental 10M-class model; prompt augmentation does not replace a larger curated corpus."
    }
    (OUT / "yusuf-ai-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Hugging Face Llama modeli kaydedildi: {OUT}", flush=True)


if __name__ == "__main__":
    main()
