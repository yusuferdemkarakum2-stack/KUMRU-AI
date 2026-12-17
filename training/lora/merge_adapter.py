"""Merge a trained PEFT adapter into the original Qwen base model."""
import os
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = os.getenv("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
ADAPTER = Path(os.getenv("ADAPTER_DIR", "training/output/yusuf-ai-lora"))
MERGED = Path(os.getenv("MERGED_DIR", "training/output/yusuf-ai-merged"))

def main():
    if not ADAPTER.is_dir():
        raise FileNotFoundError(f"LoRA adaptörü bulunamadı: {ADAPTER}")
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16, device_map="cpu")
    tuned = PeftModel.from_pretrained(base, str(ADAPTER))
    merged = tuned.merge_and_unload()
    MERGED.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(MERGED, safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(MERGED)
    print(f"Birleştirilmiş HF model klasörü: {MERGED}")

if __name__ == "__main__":
    main()
