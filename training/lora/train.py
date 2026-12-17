"""QLoRA fine-tuning for Yusuf AI on approved Turkish instruction data."""
import json
import os
from pathlib import Path
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForLanguageModeling, Trainer, TrainingArguments

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = Path(os.getenv("DATA_PATH", ROOT / "training" / "seed.jsonl"))
MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", ROOT / "training" / "output" / "yusuf-ai-lora"))
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "1024"))
MIN_EXAMPLES = int(os.getenv("MIN_EXAMPLES", "20"))

def load_examples(path):
    if not path.is_file():
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {path}")
    rows, seen = [], set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSONL satır {line_no} hatalı: {exc}") from exc
        messages = item.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"Satır {line_no}: messages listesi gerekli.")
        clean = []
        for message in messages:
            role, content = message.get("role"), message.get("content")
            if role not in {"system", "user", "assistant"} or not isinstance(content, str):
                raise ValueError(f"Satır {line_no}: geçersiz mesaj.")
            if content.strip():
                clean.append({"role": role, "content": content.strip()})
        if not any(m["role"] == "user" for m in clean) or not any(m["role"] == "assistant" for m in clean):
            continue
        key = json.dumps(clean, ensure_ascii=False, sort_keys=True)
        if key not in seen:
            seen.add(key)
            rows.append({"messages": clean})
    if len(rows) < MIN_EXAMPLES:
        raise RuntimeError(
            f"Yalnızca {len(rows)} benzersiz örnek var. En az {MIN_EXAMPLES} "
            "kaliteli ve kullanım izni bulunan örnek ekleyin. Küçük veriyle "
            "eğitim modeli ezberletebilir; MIN_EXAMPLES değerini düşürerek "
            "bu kontrolü atlamayın."
        )
    return rows

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA eğitimi için CUDA destekli NVIDIA GPU gerekir; Android veya standart CPU runner uygun değildir.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = load_examples(DATA_PATH)
    texts = [{"text": tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)} for row in rows]
    dataset = Dataset.from_list(texts)
    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH, padding=False)
    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
    quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=quant_config, device_map="auto", torch_dtype=torch.float16)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()
    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR), num_train_epochs=float(os.getenv("EPOCHS", "2")),
        per_device_train_batch_size=int(os.getenv("BATCH_SIZE", "1")),
        gradient_accumulation_steps=int(os.getenv("GRAD_ACCUM", "8")),
        learning_rate=float(os.getenv("LEARNING_RATE", "0.0002")),
        logging_steps=5, save_strategy="epoch", fp16=True, gradient_checkpointing=True,
        optim="paged_adamw_8bit", report_to="none", remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False))
    trainer.train()
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    print(f"LoRA adaptörü kaydedildi: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
