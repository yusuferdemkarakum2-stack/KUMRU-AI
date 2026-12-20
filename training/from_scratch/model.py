"""Small character-level decoder-only Transformer for Yusuf AI (CPU friendly)."""
import torch
from torch import nn

class Block(nn.Module):
    def __init__(self, width=320, heads=8, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        n = x.size(1)
        causal = torch.triu(torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=1)
        y, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x),
                         attn_mask=causal, need_weights=False)
        x = x + self.dropout(y)
        return x + self.ff(self.norm2(x))

class YusufGPT(nn.Module):
    def __init__(self, vocab_size, width=320, layers=8, heads=8, max_seq=256, dropout=0.1):
        super().__init__()
        self.max_seq = max_seq
        self.token = nn.Embedding(vocab_size, width)
        self.position = nn.Embedding(max_seq, width)
        self.blocks = nn.ModuleList([Block(width, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)
        self.lm_head.weight = self.token.weight

    def forward(self, idx, targets=None):
        b, t = idx.shape
        if t > self.max_seq:
            idx = idx[:, -self.max_seq:]
            t = idx.size(1)
            if targets is not None:
                targets = targets[:, -self.max_seq:]
        pos = torch.arange(t, device=idx.device).unsqueeze(0)
        x = self.token(idx) + self.position(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
