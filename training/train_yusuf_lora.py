import json, os
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
OUT = Path("training/output/yusuf-ai-lora")
OUT.mkdir(parents=True, exist_ok=True)
DATA_FILES = ["training/seed.jsonl", "training/qa_pairs.jsonl", "training/yusuf_identity.jsonl"]

torch.set_num_threads(2)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

records = []
for filename in DATA_FILES:
    path = Path(filename)
    if not path.exists():
        continue
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            if isinstance(item.get("messages"), list):
                records.append(item["messages"])
if not records:
    raise RuntimeError("Eğitim verisi bulunamadı.")

class ChatDataset(torch.utils.data.Dataset):
    def __init__(self, chats):
        self.rows = []
        for messages in chats:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            enc = tokenizer(text, truncation=True, max_length=384, padding=False)
            ids = enc["input_ids"]
            if len(ids) >= 8:
                self.rows.append({"input_ids": ids, "attention_mask": enc["attention_mask"], "labels": ids.copy()})
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]

class Collator:
    def __call__(self, rows):
        batch = tokenizer.pad(
            {"input_ids":[r["input_ids"] for r in rows],
             "attention_mask":[r["attention_mask"] for r in rows]},
            padding=True, return_tensors="pt"
        )
        labels = [r["labels"] + [-100] * (batch["input_ids"].shape[1]-len(r["labels"])) for r in rows]
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch

dataset = ChatDataset(records)
if len(dataset) < 20:
    raise RuntimeError(f"Eğitim örneği yetersiz: {len(dataset)}")

model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32, low_cpu_mem_usage=True)
model.config.use_cache = False
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
lora = LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05, bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()

args = TrainingArguments(
    output_dir=str(OUT), per_device_train_batch_size=1,
    gradient_accumulation_steps=4, num_train_epochs=2,
    learning_rate=8e-5, logging_steps=5, save_strategy="no",
    report_to="none", use_cpu=True, fp16=False, bf16=False,
    optim="adamw_torch", dataloader_num_workers=0,
    gradient_checkpointing=True, max_grad_norm=1.0,
)
trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=Collator())
print(f"CPU eğitimi başlıyor. Örnek sayısı: {len(dataset)}")
trainer.train()
model.save_pretrained(OUT)
tokenizer.save_pretrained(OUT)
print(f"CPU LoRA eğitimi tamamlandı: {OUT}")
