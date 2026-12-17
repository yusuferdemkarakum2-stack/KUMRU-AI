"""Load and run a trained Yusuf AI PyTorch checkpoint."""
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import YusufTransformer


class YusufRuntime:
    def __init__(self, model_dir: str | Path, device: str | None = None):
        self.model_dir = Path(model_dir)
        with (self.model_dir / "config.json").open(encoding="utf-8") as stream:
            self.config = json.load(stream)
        if self.config.get("trained_from_scratch") is not True:
            raise ValueError("Checkpoint is not marked as trained from scratch.")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.model = YusufTransformer(
            vocab_size=int(self.config["vocab_size"]),
            dim=int(self.config["dim"]),
            layers=int(self.config["layers"]),
            heads=int(self.config["heads"]),
            max_seq_len=int(self.config["max_seq_len"]),
        )
        state = torch.load(
            self.model_dir / "weights.pt",
            map_location=self.device,
            weights_only=True,
        )
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 80) -> str:
        encoded = self.tokenizer.encode(prompt)
        if not encoded.ids:
            raise ValueError("Prompt cannot be empty.")
        input_ids = torch.tensor([encoded.ids], dtype=torch.long, device=self.device)
        eos_id = self.tokenizer.token_to_id("[EOS]")
        output = self.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.8,
            top_k=40,
            eos_token_id=eos_id,
        )
        new_ids = output[0, len(encoded.ids):].tolist()
        return self.tokenizer.decode(new_ids).strip()
