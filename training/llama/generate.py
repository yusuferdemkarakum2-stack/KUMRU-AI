"""Smoke-test the trained Yusuf AI Llama checkpoint before GGUF export."""
import argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, LlamaTokenizer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "training/output/yusuf-ai-pocket-ai"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--prompt", default="Merhaba!")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    tokenizer = LlamaTokenizer.from_pretrained(args.model, legacy=True)
    model = AutoModelForCausalLM.from_pretrained(args.model).to("cpu")
    model.eval()
    prompt = f"Kullanıcı: {args.prompt.strip()}\\nYusuf AI:"
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print("Yusuf AI:", answer.strip())


if __name__ == "__main__":
    main()
