# Synthetic task generators for different eta^2 regimes
import torch
import random


# =====================================================================
# Vocabulary layout (shared across tasks)
# =====================================================================

N_VALUES = 50  # Value tokens: 0..49

# Special tokens
QUERY_TOKEN = N_VALUES        # 50
SEP_TOKEN = N_VALUES + 1      # 51
PAD_TOKEN = N_VALUES + 2      # 52
POS_OFFSET = N_VALUES + 3     # 53..53+max_pos for position index tokens

def get_vocab_size(max_seq_len):
    """Vocab = values + special tokens + position indices."""
    return POS_OFFSET + max_seq_len


# =====================================================================
# Task 1: Set Mean (permutation-invariant)
# =====================================================================

def generate_set_mean_batch(batch_size, seq_len, device, rng=None):
    values = torch.randint(0, N_VALUES, (batch_size, seq_len),
                           device=device, dtype=torch.long)

    y = values.float().mean(dim=1).round().clamp(0, N_VALUES - 1).long()

    query_col = torch.full((batch_size, 1), QUERY_TOKEN,
                           device=device, dtype=torch.long)
    x = torch.cat([values, query_col], dim=1)  # (B, seq_len+1)

    return x, y

# =====================================================================
# Task 2: Position-Indexed Retrieval (pure absolute position)
# ======================================================================

def generate_pos_retrieval_batch(batch_size, seq_len, device, rng=None):
    values = torch.randint(0, N_VALUES, (batch_size, seq_len),
                           device=device, dtype=torch.long)

    qpos = torch.randint(0, seq_len, (batch_size,), device=device)

    y = values[torch.arange(batch_size, device=device), qpos]

    query_col = torch.full((batch_size, 1), QUERY_TOKEN,
                           device=device, dtype=torch.long)
    pos_col = (POS_OFFSET + qpos).unsqueeze(1)  # (B, 1)
    x = torch.cat([values, query_col, pos_col], dim=1)  # (B, seq_len+2)

    return x, y, qpos.tolist()


# =====================================================================
# Task 3: Key-Value Retrieval (mixed content + position)
# =====================================================================

def generate_kv_retrieval_batch(batch_size, seq_len, n_pairs=8, device='cpu', rng=None):
    seq = torch.full((batch_size, seq_len), PAD_TOKEN,
                     device=device, dtype=torch.long)

    all_keys = torch.stack([torch.randperm(N_VALUES, device=device)[:n_pairs]
                            for _ in range(batch_size)])  # (B, n_pairs)
    all_values = torch.randint(0, N_VALUES, (batch_size, n_pairs),
                               device=device, dtype=torch.long)

    zone_size = max(2, seq_len // n_pairs)
    all_positions = torch.zeros(batch_size, n_pairs, device=device, dtype=torch.long)

    for p in range(n_pairs):  # Loop over 8 pairs
        zone_start = p * zone_size
        zone_end = min(zone_start + zone_size - 1, seq_len - 2)
        if zone_end <= zone_start:
            zone_end = zone_start + 1
        pos = torch.randint(zone_start, zone_end, (batch_size,), device=device)
        all_positions[:, p] = pos

    batch_idx = torch.arange(batch_size, device=device)
    for p in range(n_pairs):
        pos = all_positions[:, p]
        seq[batch_idx, pos] = all_keys[:, p]
        seq[batch_idx, (pos + 1).clamp(max=seq_len - 1)] = all_values[:, p]

    q_idx = torch.randint(0, n_pairs, (batch_size,), device=device)
    query_keys = all_keys[batch_idx, q_idx]
    target_vals = all_values[batch_idx, q_idx]
    query_positions = all_positions[batch_idx, q_idx]

    # Append [SEP, query_key]
    sep_col = torch.full((batch_size, 1), SEP_TOKEN,
                         device=device, dtype=torch.long)
    key_col = query_keys.unsqueeze(1)
    x = torch.cat([seq, sep_col, key_col], dim=1)  # (B, seq_len+2)

    return x, target_vals, query_positions.tolist()


# =====================================================================
# Multi-length batch generator (for training on mixed lengths)
# =====================================================================

def generate_mixed_length_batch(task_fn, batch_size, train_lengths, device,
                                rng=None, **task_kwargs):
    if rng is None:
        rng = random.Random()

    seq_len = rng.choice(train_lengths)
    return task_fn(batch_size, seq_len, device=device, rng=rng, **task_kwargs)
