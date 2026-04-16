import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# =====================================================================
# Positional Encoding Modules
# =====================================================================

class SinusoidalPE(nn.Module):
    """Fixed sinusoidal positional encoding."""
    def __init__(self, d_model, max_len):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d)
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

    def spread_penalty(self):
        """Compute spread (fixed for sinusoidal, used for analysis)."""
        pe = self.pe.squeeze(0)  # (max_len, d)
        e_mean = pe.mean(dim=0, keepdim=True)
        e_tilde = pe - e_mean
        return (e_tilde ** 2).sum()

    def get_pe_matrix(self):
        """Return the full PE matrix for analysis."""
        return self.pe.squeeze(0).detach()


class LearnedPE(nn.Module):
    def __init__(self, d_model, max_len):
        super().__init__()
        self.max_len = max_len
        # Initialize from sinusoidal
        pe_init = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
        pe_init[:, 0::2] = torch.sin(pos * div)
        pe_init[:, 1::2] = torch.cos(pos * div)
        self.pe = nn.Parameter(pe_init.unsqueeze(0))  # (1, max_len, d)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

    def spread_penalty(self):
        pe = self.pe.squeeze(0)  # (max_len, d)
        e_mean = pe.mean(dim=0, keepdim=True)  # (1, d)
        e_tilde = pe - e_mean  # (max_len, d)
        return (e_tilde ** 2).sum()

    def get_pe_matrix(self):
        return self.pe.squeeze(0).detach()


# =====================================================================
# RoPE helpers
# =====================================================================

def _rope_freqs(head_dim, max_len, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len, dtype=torch.float)
    angles = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(angles), angles)


def _apply_rope(q, k, freqs_cis):
    def rot(x, fc):
        # x: (B, T, H, D) -> complex
        x_ = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        fc_ = fc[:x.size(1)].unsqueeze(0).unsqueeze(2)  # (1, T, 1, D/2)
        x_ = x_ * fc_
        return torch.view_as_real(x_).flatten(3).type_as(x)
    return rot(q, freqs_cis), rot(k, freqs_cis)


# =====================================================================
# ALiBi helpers
# =====================================================================

def _alibi_slopes(n_heads):
    cp2 = 2 ** math.floor(math.log2(n_heads))
    base = 2 ** (-(2 ** -(math.log2(cp2) - 3)))
    slopes = [math.pow(base, i) for i in range(1, cp2 + 1)]
    if cp2 < n_heads:
        eb = 2 ** (-(2 ** -(math.log2(2 * cp2) - 3)))
        slopes += [math.pow(eb, i)
                   for i in range(1, 2 * (n_heads - cp2) + 1, 2)]
    return torch.tensor(slopes[:n_heads], dtype=torch.float32)


# =====================================================================
# Attention
# =====================================================================

class CausalSelfAttention(nn.Module):
    def __init__(self, pe_type, n_embd, n_head, max_len):
        super().__init__()
        assert n_embd % n_head == 0
        self.pe_type = pe_type
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.n_embd = n_embd

        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)

        # Causal mask
        self.register_buffer(
            'causal_mask',
            torch.tril(torch.ones(max_len, max_len)).view(1, 1, max_len, max_len)
        )

        # ALiBi slopes (precomputed, bias built on-the-fly for memory)
        if pe_type == 'alibi':
            self.register_buffer('alibi_slopes', _alibi_slopes(n_head))

    def forward(self, x, freqs_cis=None):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim)
        k = k.view(B, T, self.n_head, self.head_dim)
        v = v.view(B, T, self.n_head, self.head_dim)

        if self.pe_type == 'rope' and freqs_cis is not None:
            q, k = _apply_rope(q, k, freqs_cis)

        q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if self.pe_type == 'alibi':
            # Build ALiBi bias on-the-fly (supports arbitrary T)
            pos = torch.arange(T, device=x.device, dtype=torch.float)
            dist = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs()  # (T, T)
            alibi = -self.alibi_slopes.view(1, -1, 1, 1) * dist.view(1, 1, T, T)
            att = att + alibi

        att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


# =====================================================================
# Transformer Block
# =====================================================================

class TransformerBlock(nn.Module):
    def __init__(self, pe_type, n_embd, n_head, max_len):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(pe_type, n_embd, n_head, max_len)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd, bias=False),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd, bias=False),
        )

    def forward(self, x, freqs_cis=None):
        x = x + self.attn(self.ln1(x), freqs_cis)
        x = x + self.mlp(self.ln2(x))
        return x


# =====================================================================
# Full Transformer
# =====================================================================

class Transformer(nn.Module):
    def __init__(self, vocab_size, pe_type='mspe', n_embd=256, n_head=4,
                 n_layer=4, max_len=2048, readout='last'):
        super().__init__()
        self.pe_type = pe_type
        self.n_embd = n_embd
        self.max_len = max_len
        self.readout = readout
        self.vocab_size = vocab_size

        self.tok_emb = nn.Embedding(vocab_size, n_embd)

        # Positional encoding
        if pe_type == 'sinusoidal':
            self.pos_emb = SinusoidalPE(n_embd, max_len)
        elif pe_type in ('learned', 'mspe'):
            self.pos_emb = LearnedPE(n_embd, max_len)
        else:
            self.pos_emb = nn.Identity()

        # RoPE frequencies
        if pe_type == 'rope':
            self.register_buffer('freqs_cis', _rope_freqs(n_embd // n_head, max_len))
        else:
            self.freqs_cis = None

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(pe_type, n_embd, n_head, max_len)
            for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, readout=None):
        B, T = idx.shape
        assert T <= self.max_len, f"Sequence length {T} exceeds max_len {self.max_len}"

        ro = readout or self.readout

        x = self.tok_emb(idx)
        x = self.pos_emb(x)

        fc = self.freqs_cis if self.pe_type == 'rope' else None
        for block in self.blocks:
            x = block(x, fc)

        x = self.ln_f(x)

        if ro == 'mean':
            x = x.mean(dim=1)  # (B, n_embd)

        logits = self.lm_head(x)
        return logits

    def get_spread(self):
        if self.pe_type in ('sinusoidal', 'learned', 'mspe'):
            return self.pos_emb.spread_penalty()
        return torch.tensor(0.0)

    def get_pe_matrix(self):
        if self.pe_type in ('sinusoidal', 'learned', 'mspe'):
            return self.pos_emb.get_pe_matrix()
        return None

    def count_params(self):
        return sum(p.numel() for p in self.parameters())
