import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import argparse
import json
import random
import numpy as np
from collections import defaultdict

from models.transformer import Transformer
from tasks.generators import (
    generate_set_mean_batch,
    generate_pos_retrieval_batch,
    generate_kv_retrieval_batch,
    generate_mixed_length_batch,
    get_vocab_size,
    N_VALUES,
)


# =====================================================================
# Config
# =====================================================================

# Architecture
N_EMBD = 256
N_HEAD = 4
N_LAYER = 4
MAX_SEQ_LEN = 1200  # max test len (1024) + overhead for query tokens

# Training
TRAIN_LENGTHS = [32, 48, 64, 96, 128]
TEST_LENGTHS = [128, 256, 512, 1024]
TRAIN_ITERS = 50_000
BATCH_SIZE = 512
LR = 3e-4
WEIGHT_DECAY = 0.1
EVAL_INTERVAL = 5000
EVAL_BATCHES = 200

# KV retrieval
KV_N_PAIRS = 8


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--task', type=str, required=True,
                   choices=['set_mean', 'pos_retrieval', 'kv_retrieval'])
    p.add_argument('--pe', type=str, required=True,
                   choices=['none', 'sinusoidal', 'rope', 'alibi', 'learned', 'mspe'])
    p.add_argument('--lam', type=float, default=0.0,
                   help='Spread regularization weight (only used for mspe)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--train_iters', type=int, default=TRAIN_ITERS)
    p.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    p.add_argument('--output_dir', type=str, default='results/synthetic')
    p.add_argument('--device', type=str, default='auto')
    return p.parse_args()


# =====================================================================
# Training loop
# =====================================================================

def get_batch(task, batch_size, train_lengths, device, rng):
    seq_len = rng.choice(train_lengths)
    
    if task == 'set_mean':
        x, y = generate_set_mean_batch(batch_size, seq_len, device, rng)
        return x, y, None
    elif task == 'pos_retrieval':
        x, y, qpos = generate_pos_retrieval_batch(batch_size, seq_len, device, rng)
        return x, y, qpos
    elif task == 'kv_retrieval':
        x, y, qpos = generate_kv_retrieval_batch(
            batch_size, seq_len, n_pairs=KV_N_PAIRS, device=device, rng=rng)
        return x, y, qpos


def compute_loss(model, x, y, task):
    """Compute task-specific loss."""
    logits = model(x)  # (B, T, V)
    
    # All tasks: predict at last position
    last_logits = logits[:, -1, :]  # (B, V)
    loss = F.cross_entropy(last_logits, y)
    
    # Accuracy
    preds = last_logits.argmax(dim=-1)
    acc = (preds == y).float().mean()
    
    return loss, acc


@torch.no_grad()
def evaluate(model, task, test_len, device, n_batches=EVAL_BATCHES):
    model.eval()
    rng = random.Random(9999)
    
    eval_bs = min(128, BATCH_SIZE)
    if test_len > 512:
        eval_bs = 64
    
    total_correct = 0
    total_count = 0
    
    n_bins = 4
    bin_correct = defaultdict(int)
    bin_total = defaultdict(int)
    
    for _ in range(n_batches):
        if task == 'set_mean':
            x, y = generate_set_mean_batch(eval_bs, test_len, device, rng)
            qpos_list = None
        elif task == 'pos_retrieval':
            x, y, qpos_list = generate_pos_retrieval_batch(
                eval_bs, test_len, device, rng)
        elif task == 'kv_retrieval':
            x, y, qpos_list = generate_kv_retrieval_batch(
                eval_bs, test_len, n_pairs=KV_N_PAIRS, device=device, rng=rng)
        
        logits = model(x)
        preds = logits[:, -1, :].argmax(dim=-1)
        hits = (preds == y)
        
        total_correct += hits.sum().item()
        total_count += hits.numel()
        
        # Position-resolved accuracy
        if qpos_list is not None:
            for b_idx, qp in enumerate(qpos_list):
                bin_idx = min(int(qp / test_len * n_bins), n_bins - 1)
                bin_correct[bin_idx] += hits[b_idx].item()
                bin_total[bin_idx] += 1
    
    model.train()
    
    overall_acc = total_correct / total_count if total_count > 0 else 0.0
    bin_accs = {}
    for b in range(n_bins):
        if bin_total[b] > 0:
            bin_accs[f"Q{b+1}"] = bin_correct[b] / bin_total[b]
    
    return overall_acc, bin_accs


def train(args):
    # Seed everything
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    vocab_size = get_vocab_size(MAX_SEQ_LEN)
    
    model = Transformer(
        vocab_size=vocab_size,
        pe_type=args.pe,
        n_embd=N_EMBD,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        max_len=MAX_SEQ_LEN,
        readout='last',
    ).to(device)
    
    use_compile = hasattr(torch, 'compile') and device.type == 'cuda'
    if use_compile:
        try:
            model = torch.compile(model)
            print("  Using torch.compile")
        except Exception:
            use_compile = False
    
    n_params = model.count_params()
    lam = args.lam if args.pe == 'mspe' else 0.0
    
    print(f"\n{'='*70}")
    print(f"Task: {args.task} | PE: {args.pe} | λ={lam} | seed={args.seed}")
    print(f"Params: {n_params/1e6:.2f}M | Device: {device} | Batch: {args.batch_size}")
    print(f"Train lengths: {TRAIN_LENGTHS} | Test lengths: {TEST_LENGTHS}")
    print(f"{'='*70}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.train_iters)
    
    train_rng = random.Random(args.seed)
    history = []
    
    for step in range(args.train_iters):
        x, y, _ = get_batch(args.task, args.batch_size, TRAIN_LENGTHS, device, train_rng)
        
        base_loss, acc = compute_loss(model, x, y, args.task)
        
        # Spread regularization
        total_loss = base_loss
        spread_val = 0.0
        if args.pe == 'mspe' and lam > 0:
            spread = model.get_spread()
            total_loss = base_loss + lam * spread
            spread_val = spread.item()
        
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        if step % EVAL_INTERVAL == 0 or step == args.train_iters - 1:
            # Quick eval on one training length
            eval_acc, _ = evaluate(model, args.task, 128, device, n_batches=50)
            
            # Compute spread for all additive PEs
            with torch.no_grad():
                sp = model.get_spread().item()
            
            msg = (f"  step {step:06d} | loss {base_loss.item():.4f} | "
                   f"train_acc {acc.item():.3f} | eval_acc@128 {eval_acc:.3f} | "
                   f"spread {sp:.2f}")
            print(msg, flush=True)
            
            history.append({
                'step': step,
                'loss': base_loss.item(),
                'train_acc': acc.item(),
                'eval_acc_128': eval_acc,
                'spread': sp,
            })
    
    # =========================================================
    # Full evaluation at all test lengths
    # =========================================================
    print(f"\n--- Full evaluation ---")
    results = {}
    for test_len in TEST_LENGTHS:
        acc, bin_accs = evaluate(model, args.task, test_len, device)
        results[test_len] = {
            'accuracy': acc,
            'bin_accs': bin_accs,
        }
        bin_str = "  ".join(f"{k}={v:.3f}" for k, v in bin_accs.items())
        print(f"  n={test_len:5d} | Acc {acc:.4f} | {bin_str}")
    
    # ===================================
    # Compute PE analysis metrics
    # ===================================
    pe_metrics = {}
    with torch.no_grad():
        pe_mat = model.get_pe_matrix()
        if pe_mat is not None:
            pe_mat_cpu = pe_mat.cpu()
            e_mean = pe_mat_cpu.mean(dim=0, keepdim=True)
            e_tilde = pe_mat_cpu - e_mean
            
            pe_metrics['spread'] = (e_tilde ** 2).sum().item()
            pe_metrics['mean_row_norm'] = pe_mat_cpu.norm(dim=1).mean().item()
            pe_metrics['max_row_norm'] = pe_mat_cpu.norm(dim=1).max().item()
            
            n_rows = pe_mat_cpu.shape[0]
            n_sample = min(500, n_rows)
            idxs = torch.randperm(n_rows)[:n_sample]
            subset = pe_mat_cpu[idxs]
            dists = torch.cdist(subset, subset)
            pe_metrics['avg_pairwise_dist'] = dists[dists > 0].mean().item()
            
            # Top singular value
            U, S, V = torch.svd(e_tilde)
            pe_metrics['top_singular_value'] = S[0].item()
            
            # Raw PE scale (Frobenius norm)
            pe_metrics['pe_frobenius'] = pe_mat_cpu.norm().item()
        else:
            # report theoretical values
            pe_metrics['spread'] = 0.0  # NoPE
            pe_metrics['is_additive'] = False
    
    # =========================================================
    # Save results
    # =========================================================
    os.makedirs(args.output_dir, exist_ok=True)
    
    run_name = f"{args.task}__{args.pe}"
    if args.pe == 'mspe':
        run_name += f"__lam{args.lam:.0e}"
    run_name += f"__seed{args.seed}"
    
    out_path = os.path.join(args.output_dir, f"{run_name}.json")
    
    save_data = {
        'task': args.task,
        'pe_type': args.pe,
        'lam': lam,
        'seed': args.seed,
        'n_params': n_params,
        'train_lengths': TRAIN_LENGTHS,
        'test_lengths': TEST_LENGTHS,
        'results': {str(k): v for k, v in results.items()},
        'pe_metrics': pe_metrics,
        'history': history,
        'config': {
            'n_embd': N_EMBD,
            'n_head': N_HEAD,
            'n_layer': N_LAYER,
            'max_seq_len': MAX_SEQ_LEN,
            'train_iters': args.train_iters,
            'batch_size': args.batch_size,
            'lr': LR,
        }
    }
    
    with open(out_path, 'w') as f:
        json.dump(save_data, f, indent=2)
    print(f"\nSaved -> {out_path}")
    
    ckpt_path = os.path.join(args.output_dir, 'checkpoints', f"{run_name}.pt")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': save_data['config'],
        'pe_type': args.pe,
        'vocab_size': vocab_size,
    }, ckpt_path)
    print(f"Checkpoint -> {ckpt_path}")


if __name__ == '__main__':
    args = parse_args()
    train(args)
