"""SwapGPT: a small decoder-only Transformer whose LayerNorm, attention and MLP matmuls are
looked up by name in the backend registry, so they can be swapped without touching this file.

Shapes used everywhere:
    token ids        (batch, seq_len)                int64
    hidden states    (batch, seq_len, n_embd)
    inside attention (batch, n_head, seq_len, head_dim),  head_dim = n_embd // n_head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernel_lab.config import BackendConfig, ModelConfig
from kernel_lab.registry import get_backend


class BackendLayerNorm(nn.Module):
    """LayerNorm whose math is done by the chosen layernorm backend."""

    def __init__(self, dim, backend):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.fn = get_backend("layernorm", backend)

    def forward(self, x):
        return self.fn(x, self.weight, self.bias)


class BackendLinear(nn.Module):
    """Linear layer whose matrix multiply is done by the chosen matmul backend."""

    def __init__(self, n_in, n_out, backend):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_out, n_in))
        self.bias = nn.Parameter(torch.zeros(n_out))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.fn = get_backend("matmul", backend)

    def forward(self, x):
        lead = x.shape[:-1]
        out = self.fn(x.reshape(-1, x.shape[-1]), self.weight.t())  # (rows, n_out)
        out = out + self.bias
        return out.reshape(*lead, -1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg, backend):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.fn = get_backend("attention", backend)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = self.fn(q, k, v)  # (B, n_head, T, head_dim)
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg, backend):
        super().__init__()
        self.fc1 = BackendLinear(cfg.n_embd, 4 * cfg.n_embd, backend)
        self.fc2 = BackendLinear(4 * cfg.n_embd, cfg.n_embd, backend)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, cfg, backends):
        super().__init__()
        self.ln1 = BackendLayerNorm(cfg.n_embd, backends.layernorm)
        self.attn = CausalSelfAttention(cfg, backends.attn)
        self.ln2 = BackendLayerNorm(cfg.n_embd, backends.layernorm)
        self.mlp = MLP(cfg, backends.matmul)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.ln1(x)))
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class SwapGPT(nn.Module):
    def __init__(self, cfg: ModelConfig, backends: BackendConfig = None):
        super().__init__()
        backends = backends or BackendConfig()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg, backends) for _ in range(cfg.n_layer)])
        self.ln_f = BackendLayerNorm(cfg.n_embd, backends.layernorm)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} > block_size {self.cfg.block_size}"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))  # (B, T, vocab_size)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        """Sample text one token at a time (handy as a "does it learn?" sanity check)."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size :])
            probs = torch.softmax(logits[:, -1, :].float() / temperature, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, num_samples=1)], dim=1)
        return idx
