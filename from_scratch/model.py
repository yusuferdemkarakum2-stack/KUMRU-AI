"""A small decoder-only Transformer initialized from random weights."""
import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, length, dim = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
        causal = torch.tril(torch.ones(length, length, device=x.device, dtype=torch.bool))
        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        scores = scores.masked_fill(~causal, torch.finfo(scores.dtype).min)
        weights = self.dropout(torch.softmax(scores, dim=-1))
        out = (weights @ v).transpose(1, 2).contiguous().view(batch, length, dim)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(),
            nn.Linear(4 * dim, dim), nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class YusufTransformer(nn.Module):
    def __init__(self, vocab_size: int, dim=256, layers=6, heads=8,
                 max_seq_len=512, dropout=0.1):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token = nn.Embedding(vocab_size, dim)
        self.position = nn.Embedding(max_seq_len, dim)
        self.blocks = nn.Sequential(*[
            TransformerBlock(dim, heads, dropout) for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.token.weight

    def forward(self, input_ids):
        _, length = input_ids.shape
        if length > self.max_seq_len:
            raise ValueError(f"sequence length {length} exceeds {self.max_seq_len}")
        positions = torch.arange(length, device=input_ids.device)
        x = self.token(input_ids) + self.position(positions)[None, :, :]
        return self.lm_head(self.norm(self.blocks(x)))

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=80, temperature=0.8,
                 top_k=40, eos_token_id=None):
        """Autoregressive sampling for a trained checkpoint."""
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        was_training = self.training
        self.eval()
        result = input_ids
        for _ in range(max_new_tokens):
            context = result[:, -self.max_seq_len:]
            logits = self(context)[:, -1, :] / temperature
            if top_k and top_k > 0:
                k = min(int(top_k), logits.size(-1))
                threshold = torch.topk(logits, k, dim=-1).values[:, -1, None]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            probabilities = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            result = torch.cat((result, next_token), dim=1)
            if eos_token_id is not None and bool((next_token == eos_token_id).all()):
                break
        self.train(was_training)
        return result
