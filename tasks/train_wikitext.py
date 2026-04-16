import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import math
import os
import json
import argparse
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import GPT2Tokenizer

# =========================================================
# Config
# =========================================================

MODEL_CONFIGS = {
    '125m': dict(n_embd=768,  n_head=12, n_layer=12),
    '1.2b': dict(n_embd=2048, n_head=16, n_layer=24),
}

TRAIN_ITERS = {
    '125m':  50_000,
    '1.2b': 150_000,
}

BATCH_SIZE_PER_GPU = 4
EVAL_ITERS         = 50
EVAL_INTERVAL      = 2500
LAMBDA_SPREAD      = 0.001
VOCAB_SIZE         = 50257
MAX_SEQ_LEN        = 8192
TRAIN_SEQ_LEN      = 512
EVAL_SEQ_LENS      = [512, 1024, 2048, 4096]
DATA_CACHE_DIR     = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

# =========================================================
# Argument parsing
# =========================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--pe', type=str, default='learned_spread',
                   choices=['sinusoidal', 'alibi', 'rope',
                            'learned_no_reg', 'learned_spread'])
    p.add_argument('--seed',        type=int,  default=42)
    p.add_argument('--model_size',  type=str,  default='125m',
                   choices=['125m', '1.2b'])
    p.add_argument('--output_dir',  type=str,  default='results')
    p.add_argument('--single_gpu',  action='store_true',
                   help='Force single-GPU training (Phase 1 / 125M jobs)')
    p.add_argument('--prepare_data', action='store_true',
                   help='Tokenise and cache dataset then exit. Run once first.')
    p.add_argument('--plot_only',   action='store_true',
                   help='Skip training and regenerate plots from saved JSON files')
    return p.parse_args()

# =========================================================
# Data preparation
# =========================================================

def prepare_data(cache_dir: str = DATA_CACHE_DIR):
    os.makedirs(cache_dir, exist_ok=True)
    train_path = os.path.join(cache_dir, 'train_tokens.pt')
    val_path   = os.path.join(cache_dir, 'val_tokens.pt')

    if os.path.exists(train_path) and os.path.exists(val_path):
        print(f"Data already cached at {cache_dir}/ -- nothing to do.")
        return

    print("Tokenising WikiText-103")
    tokenizer  = GPT2Tokenizer.from_pretrained("gpt2")
    train_ds   = load_dataset("wikitext", "wikitext-103-v1", split="train")
    val_ds     = load_dataset("wikitext", "wikitext-103-v1", split="validation")

    train_tokens = torch.tensor(
        tokenizer.encode("\n".join(train_ds['text'])), dtype=torch.long
    )
    val_tokens = torch.tensor(
        tokenizer.encode("\n".join(val_ds['text'])), dtype=torch.long
    )

    torch.save(train_tokens, train_path)
    torch.save(val_tokens,   val_path)
    print(f"Saved {len(train_tokens):,} train tokens -> {train_path}")
    print(f"Saved {len(val_tokens):,} val tokens   -> {val_path}")


def load_wikitext103(cache_dir: str = DATA_CACHE_DIR):
    train_path = os.path.join(cache_dir, 'train_tokens.pt')
    val_path   = os.path.join(cache_dir, 'val_tokens.pt')

    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Cached data not found at {cache_dir}/\n"
            f"Run this first:  python train.py --prepare_data"
        )

    train_tokens = torch.load(train_path, map_location='cpu')
    val_tokens   = torch.load(val_path,   map_location='cpu')
    print(f"Loaded {len(train_tokens):,} train / {len(val_tokens):,} val tokens")
    return train_tokens, val_tokens


def get_batch(data: torch.Tensor, seq_len: int,
              batch_size: int, device: torch.device):
    ix = torch.randint(len(data) - seq_len, (batch_size,))
    x  = torch.stack([data[i     : i + seq_len    ] for i in ix]).to(device)
    y  = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix]).to(device)
    return x, y

# =========================================================
# Positional encoding modules
# =========================================================

class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        pe       = torch.zeros(MAX_SEQ_LEN, d_model)
        position = torch.arange(0, MAX_SEQ_LEN, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class LearnedPE(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, MAX_SEQ_LEN, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]

    def spread_penalty(self) -> torch.Tensor:
        e_mean  = self.pe.mean(dim=1, keepdim=True)
        e_tilde = self.pe - e_mean
        return (e_tilde ** 2).sum()

# =========================================================
# ALiBi helpers
# =========================================================

def _get_alibi_slopes(n_heads: int) -> torch.Tensor:
    closest_pow2 = 2 ** math.floor(math.log2(n_heads))
    base   = 2 ** (-(2 ** -(math.log2(closest_pow2) - 3)))
    slopes = [math.pow(base, i) for i in range(1, closest_pow2 + 1)]

    if closest_pow2 < n_heads:
        extra_base = 2 ** (-(2 ** -(math.log2(2 * closest_pow2) - 3)))
        slopes += [
            math.pow(extra_base, i)
            for i in range(1, 2 * (n_heads - closest_pow2) + 1, 2)
        ]

    return torch.tensor(slopes, dtype=torch.float32)


def _build_alibi_matrix(n_heads: int) -> torch.Tensor:
    slopes = _get_alibi_slopes(n_heads)
    # Explicit float32 -- critical, do not use default int64 arange here
    pos  = torch.arange(MAX_SEQ_LEN, dtype=torch.float32)
    dist = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs()
    bias = -slopes.view(1, -1, 1, 1) * dist.unsqueeze(0).unsqueeze(0)
    return bias  # [1, n_heads, MAX_SEQ_LEN, MAX_SEQ_LEN]

# =========================================================
# RoPE helpers
# =========================================================

def _precompute_freqs_cis(head_dim: int,
                           theta: float = 10000.0) -> torch.Tensor:
    freqs       = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t           = torch.arange(MAX_SEQ_LEN)
    freqs_outer = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs_outer), freqs_outer)


def _apply_rope(q: torch.Tensor, k: torch.Tensor,
                freqs_cis: torch.Tensor):
    def rotate(x):
        x_ = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        x_ = x_ * freqs_cis.unsqueeze(0).unsqueeze(2)
        return torch.view_as_real(x_).flatten(3).type_as(x)
    return rotate(q), rotate(k)

# =========================================================
# Attention
# =========================================================

class UnifiedAttention(nn.Module):
    def __init__(self, pe_type: str, n_embd: int, n_head: int):
        super().__init__()
        assert n_embd % n_head == 0
        self.pe_type  = pe_type
        self.n_head   = n_head
        self.head_dim = n_embd // n_head

        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd,     bias=False)

        # Causal mask as buffer -- moves correctly under DDP
        self.register_buffer(
            'causal_mask',
            torch.tril(torch.ones(MAX_SEQ_LEN, MAX_SEQ_LEN))
              .view(1, 1, MAX_SEQ_LEN, MAX_SEQ_LEN)
        )

        if pe_type == 'alibi':
            # Full pre-computed bias -- zero allocation in forward pass
            self.register_buffer('alibi_bias', _build_alibi_matrix(n_head))

    def forward(self, x: torch.Tensor, freqs_cis=None) -> torch.Tensor:
        B, T, C = x.shape

        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim)
        k = k.view(B, T, self.n_head, self.head_dim)
        v = v.view(B, T, self.n_head, self.head_dim)

        if self.pe_type == 'rope' and freqs_cis is not None:
            q, k = _apply_rope(q, k, freqs_cis[:T])

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        att   = (q @ k.transpose(-2, -1)) * scale

        if self.pe_type == 'alibi':
            att = att + self.alibi_bias[:, :, :T, :T]

        att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)

        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)

# to clean up, reuse transformer from models folder

# =========================================================
# Transformer block + full model
# =========================================================
class Block(nn.Module):
    def __init__(self, pe_type: str, n_embd: int, n_head: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = UnifiedAttention(pe_type, n_embd, n_head)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp  = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd, bias=False),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd, bias=False),
        )

    def forward(self, x: torch.Tensor, freqs_cis=None) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), freqs_cis)
        x = x + self.mlp(self.ln_2(x))
        return x


class CausalGPT(nn.Module):
    def __init__(self, pe_type: str, n_embd: int, n_head: int, n_layer: int):
        super().__init__()
        self.pe_type = pe_type
        self.tok_emb = nn.Embedding(VOCAB_SIZE, n_embd)

        if pe_type == 'sinusoidal':
            self.pos_emb = SinusoidalPE(n_embd)
        elif pe_type in ('learned_spread', 'learned_no_reg'):
            self.pos_emb = LearnedPE(n_embd)
        else:
            self.pos_emb = nn.Identity()

        if pe_type == 'rope':
            self.register_buffer(
                'freqs_cis',
                _precompute_freqs_cis(n_embd // n_head)
            )
        else:
            self.freqs_cis = None

        self.blocks  = nn.ModuleList(
            [Block(pe_type, n_embd, n_head) for _ in range(n_layer)]
        )
        self.ln_f    = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, VOCAB_SIZE, bias=False)
        self.tok_emb.weight = self.lm_head.weight  # weight tying

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets=None):
        x = self.tok_emb(idx)
        x = self.pos_emb(x)

        freqs = self.freqs_cis if self.pe_type == 'rope' else None
        for block in self.blocks:
            x = block(x, freqs)

        x      = self.ln_f(x)
        logits = self.lm_head(x)

        loss        = None
        spread_loss = torch.tensor(0.0, device=idx.device)

        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
            if self.pe_type == 'learned_spread':
                spread_loss = self.pos_emb.spread_penalty()

        return logits, loss, spread_loss

# =========================================================
# Evaluation
# =========================================================

@torch.no_grad()
def evaluate(model: nn.Module, val_tokens: torch.Tensor,
             seq_len: int, device: torch.device) -> float:
    model.eval()
    losses = []
    for _ in range(EVAL_ITERS):
        x, y = get_batch(val_tokens, seq_len, BATCH_SIZE_PER_GPU, device)
        _, loss, _ = model(x, y)
        losses.append(loss.item())
    model.train()
    return math.exp(sum(losses) / len(losses))

# =========================================================
# Training
# =========================================================

def train(pe_type: str, seed: int, model_size: str, output_dir: str,
          rank: int = 0, world_size: int = 1):

    torch.manual_seed(seed + rank)
    device = torch.device(f'cuda:{rank}')

    cfg       = MODEL_CONFIGS[model_size]
    max_iters = TRAIN_ITERS[model_size]

    train_tokens, val_tokens = load_wikitext103()

    model = CausalGPT(pe_type=pe_type, **cfg).to(device)

    if world_size > 1:
        model = DDP(model, device_ids=[rank], find_unused_parameters=False)

    raw_model = model.module if world_size > 1 else model
    n_params  = sum(p.numel() for p in model.parameters())

    if rank == 0:
        print(f"\n[{pe_type.upper()} | {model_size} | seed={seed}]")
        print(f"  Parameters : {n_params / 1e6:.1f}M")
        print(f"  World size : {world_size}")
        print(f"  Max iters  : {max_iters}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=0.1
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_iters
    )

    spread_history = []

    for step in range(max_iters):
        x, y = get_batch(train_tokens, TRAIN_SEQ_LEN, BATCH_SIZE_PER_GPU, device)

        _, base_loss, spread_penalty = model(x, y)
        total_loss = base_loss + (
            LAMBDA_SPREAD * spread_penalty if pe_type == 'learned_spread'
            else 0.0
        )

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if rank == 0 and step % EVAL_INTERVAL == 0:
            msg = f"  step {step:06d} | loss {base_loss.item():.4f}"
            if pe_type in ('learned_spread', 'learned_no_reg'):
                spread = raw_model.pos_emb.spread_penalty().item()
                spread_history.append((step, spread))
                msg += f" | spread {spread:.4f}"
            print(msg, flush=True)

    results = {}
    if rank == 0:
        print(f"\n[{pe_type.upper()}] Evaluating on holdout validation set...")
        for test_len in EVAL_SEQ_LENS:
            ppl = evaluate(raw_model, val_tokens, test_len, device)
            results[test_len] = ppl
            print(f"  n={test_len:4d} | PPL {ppl:.2f}")

        ratio = results[4096] / results[512]
        print(f"  Degradation ratio (4096/512): {ratio:.1f}x")
        results['degradation_ratio'] = ratio

        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(
            output_dir, f"{pe_type}_{model_size}_seed{seed}.json"
        )
        with open(out_path, 'w') as f:
            json.dump({
                'pe_type':        pe_type,
                'seed':           seed,
                'model_size':     model_size,
                'n_params':       n_params,
                'ppl':            {str(k): v for k, v in results.items()},
                'spread_history': spread_history,
            }, f, indent=2)
        print(f"  Saved -> {out_path}")

    return results

# =========================================================
# Plotting
# =========================================================

LABELS = {
    'sinusoidal':     'Sinusoidal PE',
    'alibi':          'ALiBi',
    'rope':           'RoPE',
    'learned_no_reg': 'Learned (No Reg)',
    'learned_spread': 'MS-PE (Ours)',
}
COLORS = {
    'sinusoidal':     '#e41a1c',
    'alibi':          '#ff7f00',
    'rope':           '#4daf4a',
    'learned_no_reg': '#999999',
    'learned_spread': '#377eb8',
}
MARKERS = {
    'sinusoidal': 's', 'alibi': '^', 'rope': 'D',
    'learned_no_reg': 'X', 'learned_spread': 'o',
}


def plot_results(output_dir: str, model_size: str = '125m'):
    agg = {}
    pattern = os.path.join(output_dir, f"*_{model_size}_seed*.json")
    for path in glob.glob(pattern):
        with open(path) as f:
            data = json.load(f)
        pe = data['pe_type']
        if pe not in agg:
            agg[pe] = {l: [] for l in EVAL_SEQ_LENS}
        for l in EVAL_SEQ_LENS:
            if str(l) in data['ppl']:
                agg[pe][l].append(data['ppl'][str(l)])

    if not agg:
        print(f"No result files found matching: {pattern}")
        return

    fig, ax = plt.subplots(figsize=(10, 7))

    for pe_type, length_data in agg.items():
        means   = [np.mean(length_data[l]) for l in EVAL_SEQ_LENS]
        stds    = [np.std(length_data[l])  for l in EVAL_SEQ_LENS]
        n_seeds = len(length_data[EVAL_SEQ_LENS[0]])
        ax.errorbar(
            EVAL_SEQ_LENS, means, yerr=stds,
            label=f"{LABELS.get(pe_type, pe_type)} (n={n_seeds})",
            marker=MARKERS.get(pe_type, 'o'),
            color=COLORS.get(pe_type, 'black'),
            linestyle='--' if pe_type == 'learned_no_reg' else '-',
            linewidth=2.5, markersize=8, capsize=4,
        )

    ax.axvline(x=TRAIN_SEQ_LEN, color='gray', linestyle=':',
               label=f'Train length ({TRAIN_SEQ_LEN})')
    ax.set_yscale('log')
    ax.set_xlabel("Test Sequence Length",         fontsize=13)
    ax.set_ylabel("Validation Perplexity (log)",  fontsize=13)
    ax.set_title(
        f"WikiText-103 Length Extrapolation -- {model_size}", fontsize=14
    )
    ax.set_xticks(EVAL_SEQ_LENS)
    ax.legend(fontsize=11)
    ax.grid(True, which='both', ls='--', alpha=0.3)
    plt.tight_layout()

    out_fig = os.path.join(output_dir, f"extrapolation_{model_size}.png")
    plt.savefig(out_fig, dpi=300)
    print(f"Saved figure -> {out_fig}")

    print(f"\n{'Model':<22} {'512':>8} {'1024':>8} {'2048':>8} "
          f"{'4096':>8} {'Ratio':>8}")
    print("-" * 66)
    for pe_type, length_data in agg.items():
        row   = [np.mean(length_data[l]) for l in EVAL_SEQ_LENS]
        ratio = row[-1] / row[0]
        print(
            f"{LABELS.get(pe_type, pe_type):<22}"
            + " ".join(f"{v:8.1f}" for v in row)
            + f" {ratio:7.1f}x"
        )

# =========================================================
# Entry point
# =========================================================

if __name__ == '__main__':
    args = parse_args()

    if args.prepare_data:
        prepare_data()
        exit(0)

    if args.plot_only:
        plot_results(args.output_dir, args.model_size)
        exit(0)

    if 'LOCAL_RANK' in os.environ:
        # Path A: torchrun DDP
        local_rank = int(os.environ['LOCAL_RANK'])
        world_size = int(os.environ.get('WORLD_SIZE', 1))
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
        train(args.pe, args.seed, args.model_size, args.output_dir,
              rank=local_rank, world_size=world_size)
        dist.destroy_process_group()

    elif args.single_gpu or torch.cuda.device_count() <= 1:
        # Path B: single GPU
        train(args.pe, args.seed, args.model_size, args.output_dir,
              rank=0, world_size=1)

    else:
        # Path C: multi-GPU fallback without torchrun
        world_size = torch.cuda.device_count()

        def _worker(rank, world_size, pe, seed, model_size, output_dir):
            os.environ['MASTER_ADDR'] = 'localhost'
            os.environ['MASTER_PORT'] = '29500'
            dist.init_process_group('nccl', rank=rank, world_size=world_size)
            torch.cuda.set_device(rank)
            train(pe, seed, model_size, output_dir,
                  rank=rank, world_size=world_size)
            dist.destroy_process_group()

        mp.spawn(
            _worker,
            args=(world_size, args.pe, args.seed,
                  args.model_size, args.output_dir),
            nprocs=world_size,
            join=True,
        )