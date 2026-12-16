#!/usr/bin/env python3
"""
Step 3: Single Mamba sequence model on all 105 OOS days vs LGBM baseline.

Mamba-1 (selective state space) with parallel associative scan for GPU.
Input: 300 bars x 70 features (5 minutes at 1-second resolution).
Target: 5min forward return (regression).
Walk-forward: 16 train + 4 val -> 5 test, same splits as LGBM.

Also trains a GRU baseline for comparison.
"""
import json
import time
import sys
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nq_ts_rl_work.src.features.derived_features import compute_all_derived

PROCESSED_DIR = Path("nq_ts_rl_work/data/processed")
TICK_SIZE = 0.25
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BASE_NAMES = [
    "bbo_imbalance", "l1_ofi", "l1_ofi_30s", "l1_ofi_60s", "l1_ofi_300s",
    "microprice", "spread_ticks", "trade_rate_30s", "volume_rate_30s",
    "signed_flow_30s", "volatility_60s", "momentum_60s", "momentum_300s",
    "depth_ratio", "vpin_proxy",
    "mlofi_10level", "exact_aggressor", "cancel_rate_30s",
    "order_lifetime_mean", "iceberg_volume", "large_order_count",
    "sweep_intensity", "queue_position_bbo",
]

LGBM_PARAMS = {
    "objective": "binary", "max_depth": 6, "learning_rate": 0.05,
    "num_leaves": 31, "verbose": -1, "n_jobs": 8, "subsample": 0.8,
    "colsample_bytree": 0.8, "min_child_samples": 50,
    "reg_alpha": 0.1, "reg_lambda": 1.0, "seed": 42,
}

# Sequence model hyperparameters
SEQ_LEN = 300        # 5 minutes at 1-second bars
SEQ_STRIDE = 10      # stride=10 in raw 100ms bars = 1 second
SAMPLE_STRIDE = 10   # 10s between training samples (every 10th 1s bar)
D_MODEL = 64
D_STATE = 16
N_LAYERS = 2
DROPOUT = 0.3
LR = 1e-3
BATCH_SIZE = 1024
MAX_EPOCHS = 30
PATIENCE = 5


# ============================================================================
# Parallel Associative Scan (Hillis-Steele)
# ============================================================================

@torch.amp.custom_fwd(device_type='cuda')
def parallel_scan(gates, inputs):
    """Parallel inclusive prefix scan for linear recurrence.

    Computes h[t] = gates[t] * h[t-1] + inputs[t], h[-1] = 0.
    Uses the associative operator (a1,b1) @ (a2,b2) = (a1*a2, a2*b1+b2).

    Hillis-Steele style: O(L log L) work, O(log L) depth -> 9 parallel
    steps for L=300 instead of 300 sequential steps.

    ALWAYS runs in float32 to prevent cumulative product underflow.

    gates:  (B, L, D, N)
    inputs: (B, L, D, N)
    Returns: (B, L, D, N) all hidden states
    """
    # Force float32 for numerical stability in cumulative products
    a = gates.float().clone()
    b = inputs.float().clone()
    L = a.shape[1]
    num_steps = int(math.ceil(math.log2(L)))

    for d in range(num_steps):
        stride = 2 ** d
        if stride >= L:
            break
        # Combine position t with position t-stride for all t >= stride
        # (a[t-s], b[t-s]) @ (a[t], b[t]) = (a[t-s]*a[t], a[t]*b[t-s] + b[t])
        a_prev = a[:, :L - stride]    # (B, L-stride, D, N)
        b_prev = b[:, :L - stride]

        a_cur = a[:, stride:]         # (B, L-stride, D, N)
        b_cur = b[:, stride:]

        a_new = a_prev * a_cur
        b_new = a_cur * b_prev + b_cur

        # Positions < stride unchanged, positions >= stride updated
        a = torch.cat([a[:, :stride], a_new], dim=1)
        b = torch.cat([b[:, :stride], b_new], dim=1)

    return b  # b[t] = h[t] for all t


# ============================================================================
# Mamba-1 Selective SSM with parallel scan
# ============================================================================

class SelectiveSSM(nn.Module):
    """Selective State Space Model (Mamba-1 core) with parallel scan."""

    def __init__(self, d_model, d_state=16, d_conv=4):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # Input projection: x -> (x_proj, z) for gating
        self.in_proj = nn.Linear(d_model, d_model * 2, bias=False)

        # 1D causal conv on x
        self.conv1d = nn.Conv1d(d_model, d_model, d_conv,
                                padding=d_conv - 1, groups=d_model)

        # SSM parameters projected from input (selectivity)
        self.x_proj = nn.Linear(d_model, d_state * 2 + 1, bias=False)  # B, C, delta

        # Learnable log(A) diagonal
        A = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(A).unsqueeze(0).expand(d_model, -1))

        # D skip connection
        self.D = nn.Parameter(torch.ones(d_model))

        # Output projection
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        """x: (batch, seq_len, d_model) -> (batch, seq_len, d_model)"""
        B, L, D = x.shape

        # Project input
        xz = self.in_proj(x)  # (B, L, 2*D)
        x_in, z = xz.chunk(2, dim=-1)  # each (B, L, D)

        # Causal conv
        x_conv = self.conv1d(x_in.transpose(1, 2))[:, :, :L].transpose(1, 2)
        x_conv = F.silu(x_conv)

        # Compute input-dependent SSM params
        ssm_params = self.x_proj(x_conv)  # (B, L, 2*N + 1)
        B_input = ssm_params[:, :, :self.d_state]                    # (B, L, N)
        C_input = ssm_params[:, :, self.d_state:2 * self.d_state]    # (B, L, N)
        delta = F.softplus(ssm_params[:, :, -1:])                    # (B, L, 1)

        # Discretize
        A = -torch.exp(self.A_log)  # (D, N)
        # A_bar: (B, L, D, N)  — gates for parallel scan
        A_bar = torch.exp(delta.unsqueeze(-1) * A)

        # B_bar * x: (B, L, D, N)  — inputs for parallel scan
        # delta: (B,L,1), B_input: (B,L,N) -> delta*B: (B,L,N) via broadcast
        delta_B = delta * B_input  # (B, L, N)
        # delta_B.unsqueeze(2): (B,L,1,N) * x_conv.unsqueeze(-1): (B,L,D,1) -> (B,L,D,N)
        scan_inputs = delta_B.unsqueeze(2) * x_conv.unsqueeze(-1)

        # Parallel scan: h[t] = A_bar[t]*h[t-1] + scan_inputs[t]
        h_all = parallel_scan(A_bar, scan_inputs)  # (B, L, D, N)

        # Output: y[t] = C[t] . h[t] + D * x[t]   (all vectorized)
        # C_input: (B,L,N) -> (B,L,1,N), h_all: (B,L,D,N) -> sum over N -> (B,L,D)
        y = (C_input.unsqueeze(2) * h_all).sum(-1)  # (B, L, D)
        y = y + self.D * x_conv  # (B, L, D)

        # Gate with z
        y = y * F.silu(z)

        return self.out_proj(y)


class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, dropout=0.3):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = SelectiveSSM(d_model, d_state)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(self.ssm(self.norm(x)))


class MambaModel(nn.Module):
    def __init__(self, n_features, d_model=64, d_state=16, n_layers=2, dropout=0.3):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.blocks = nn.ModuleList([
            MambaBlock(d_model, d_state, dropout) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head_5min = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """x: (batch, seq_len, n_features) -> (batch,)"""
        h = self.dropout(self.input_proj(x))
        for block in self.blocks:
            h = block(h)
        h = self.norm(h[:, -1])  # last timestep
        return self.head_5min(h).squeeze(-1)

    def get_hidden(self, x):
        """Return hidden state at last timestep (for RL)."""
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.norm(h[:, -1])


# ============================================================================
# GRU baseline
# ============================================================================

class GRUModel(nn.Module):
    def __init__(self, n_features, d_model=64, n_layers=2, dropout=0.3):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.gru = nn.GRU(d_model, d_model, n_layers, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.head_5min = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.dropout(self.input_proj(x))
        out, _ = self.gru(h)
        h = self.norm(out[:, -1])
        return self.head_5min(h).squeeze(-1)


# ============================================================================
# Dataset — pre-tensored for speed
# ============================================================================

class TensorDataset(Dataset):
    """Pre-allocated tensor dataset — no per-sample conversion."""
    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        self.X = X  # (N, seq_len, n_feat) float32
        self.y = y  # (N,) float32

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def make_sequences(data_dict, seq_len, seq_stride, sample_stride):
    """Build sequences from one day's data.

    Returns:
        sequences: (N, seq_len, n_feat) np array
        targets: (N,) np array of 5min forward returns in ticks
    """
    l1 = data_dict["l1_features"]
    mbo = data_dict.get("mbo_features")
    mid = data_dict["mid"]
    n_raw = min(len(l1), len(mbo), len(mid)) if mbo is not None else min(len(l1), len(mid))

    # Build features at 1-second resolution
    if mbo is not None:
        X_base = np.hstack([l1[:n_raw], mbo[:n_raw]])[::seq_stride]
    else:
        X_base = l1[:n_raw][::seq_stride]
    X_base = np.nan_to_num(X_base, nan=0.0).astype(np.float32)

    X_derived, _ = compute_all_derived(data_dict, stride=seq_stride)
    n_1s = min(len(X_base), len(X_derived))
    X_all = np.hstack([X_base[:n_1s], X_derived[:n_1s]])  # (n_1s, 70)

    # Mid at 1s resolution
    mid_1s = mid[::seq_stride][:n_1s]

    # Forward 5min return target
    fwd_bars = 300  # 5 minutes in 1s bars

    sequences = []
    targets = []

    for start in range(0, n_1s - seq_len - fwd_bars, sample_stride):
        end = start + seq_len
        target_idx = end + fwd_bars - 1

        if target_idx >= n_1s:
            break

        seq = X_all[start:end]  # (seq_len, 70)
        fwd_ret = (mid_1s[target_idx] - mid_1s[end - 1]) / TICK_SIZE
        sequences.append(seq)
        targets.append(fwd_ret)

    if sequences:
        return np.stack(sequences), np.array(targets, dtype=np.float32)
    return np.empty((0, seq_len, X_all.shape[1]), dtype=np.float32), np.empty(0, dtype=np.float32)


def make_features_strided(data_dict, stride):
    """Same as LGBM feature extraction."""
    l1 = data_dict["l1_features"]
    mbo = data_dict.get("mbo_features")
    n = min(len(l1), len(mbo)) if mbo is not None else len(l1)
    if mbo is not None:
        X_base = np.hstack([l1[:n], mbo[:n]])[::stride]
    else:
        X_base = l1[:n][::stride]
    X_base = np.nan_to_num(X_base, nan=0.0).astype(np.float32)
    X_derived, d_names = compute_all_derived(data_dict, stride=stride)
    n_out = min(len(X_base), len(X_derived))
    return np.hstack([X_base[:n_out], X_derived[:n_out]]), d_names


# ============================================================================
# Training with AMP
# ============================================================================

def train_seq_model(model, train_X, train_y, val_X, val_y,
                    max_epochs, patience, lr, batch_size):
    """Train sequence model with bf16 AMP and early stopping on validation IC."""
    # Normalize targets to stabilize MSE gradients
    tgt_mean = train_y.mean()
    tgt_std = train_y.std()
    if tgt_std < 1e-6:
        tgt_std = torch.tensor(1.0)
    train_y_n = (train_y - tgt_mean) / tgt_std

    train_ds = TensorDataset(train_X, train_y_n)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=4, pin_memory=True, persistent_workers=True,
                          drop_last=len(train_X) > batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max_epochs)

    best_val_ic = -999
    best_state = None
    patience_counter = 0

    # Pre-move val to GPU
    val_X_gpu = val_X.to(DEVICE)

    for epoch in range(max_epochs):
        model.train()
        epoch_loss = 0
        n_batch = 0

        for X_batch, y_batch in train_dl:
            X_batch = X_batch.to(DEVICE, non_blocking=True)
            y_batch = y_batch.to(DEVICE, non_blocking=True)

            with autocast('cuda', dtype=torch.bfloat16):
                pred = model(X_batch)
                loss = F.mse_loss(pred, y_batch)

            if torch.isnan(loss):
                continue  # skip NaN batches

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batch += 1

        scheduler.step()

        # Validation IC (rank-based, invariant to target scaling)
        model.eval()
        with torch.no_grad(), autocast('cuda', dtype=torch.bfloat16):
            val_preds = []
            chunk_size = 2048
            for ci in range(0, len(val_X_gpu), chunk_size):
                chunk = val_X_gpu[ci:ci + chunk_size]
                val_preds.append(model(chunk).float().cpu().numpy())
            val_preds = np.concatenate(val_preds)

        # Check for collapsed predictions (constant output)
        if np.std(val_preds) < 1e-8:
            patience_counter += 1
            if patience_counter >= patience:
                break
            continue

        from scipy.stats import spearmanr
        ic, _ = spearmanr(val_preds, val_y.numpy())  # use original targets for IC
        if np.isnan(ic):
            ic = 0

        if ic > best_val_ic:
            best_val_ic = ic
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return best_val_ic


def evaluate_ic(model, test_X, test_y):
    """Compute Spearman IC on test data."""
    from scipy.stats import spearmanr
    model.eval()
    test_X_gpu = test_X.to(DEVICE)
    with torch.no_grad(), autocast('cuda', dtype=torch.bfloat16):
        preds = []
        chunk_size = 2048
        for ci in range(0, len(test_X_gpu), chunk_size):
            chunk = test_X_gpu[ci:ci + chunk_size]
            preds.append(model(chunk).float().cpu().numpy())
        preds = np.concatenate(preds)

    ic, _ = spearmanr(preds, test_y.numpy())
    return ic if not np.isnan(ic) else 0


# ============================================================================
# Main walk-forward
# ============================================================================

def main():
    t0 = time.time()
    from scipy.stats import spearmanr

    all_days = sorted(
        f.stem for f in PROCESSED_DIR.glob("*.npz")
        if len(f.stem) == 8 and f.stem.isdigit()
    )
    print(f"Days: {len(all_days)}", flush=True)
    print(f"Device: {DEVICE}", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # Pre-load all data
    print("Loading data...", flush=True)
    cache = {}
    derived_names = None
    for day_str in all_days:
        path = PROCESSED_DIR / f"{day_str}.npz"
        data_dict = dict(np.load(path, allow_pickle=True))

        # Pre-compute LGBM features (strided at 10s = stride 100)
        X_lgbm, d_names = make_features_strided(data_dict, stride=100)
        if derived_names is None:
            derived_names = d_names

        labels = {}
        n = len(data_dict["l1_features"])
        for h in ["5min"]:
            dk = f"direction_{h}"
            fk = f"fwd_ret_ticks_{h}"
            if dk in data_dict:
                labels[dk] = data_dict[dk][:n:100][:len(X_lgbm)].astype(np.float32)
            if fk in data_dict:
                labels[fk] = data_dict[fk][:n:100][:len(X_lgbm)].astype(np.float32)

        # Pre-compute sequences for this day
        seqs, tgts = make_sequences(data_dict, SEQ_LEN, SEQ_STRIDE, SAMPLE_STRIDE)

        cache[day_str] = {
            "X_lgbm": X_lgbm, "labels": labels,
            "seqs": seqs, "tgts": tgts,
        }
        # Free raw data
        del data_dict

    ALL_NAMES = BASE_NAMES + derived_names
    n_features = len(ALL_NAMES)
    print(f"Loaded {len(cache)} days, {n_features} features in {time.time()-t0:.0f}s", flush=True)

    # Walk-forward parameters
    train_size = 16
    val_size = 4
    test_size = 5

    results = {
        "lgbm": {"fold_ics": [], "fold_days": []},
        "mamba": {"fold_ics": [], "fold_days": []},
        "gru": {"fold_ics": [], "fold_days": []},
    }

    i = 0
    fold = 0
    while i + train_size + val_size + test_size <= len(all_days):
        train_days = all_days[i:i + train_size]
        val_days = all_days[i + train_size:i + train_size + val_size]
        test_days = all_days[i + train_size + val_size:i + train_size + val_size + test_size]

        fold_t0 = time.time()

        # ---- LGBM ----
        dk = "direction_5min"
        fk = "fwd_ret_ticks_5min"
        Xs_tr, ys_tr = [], []
        for d in train_days + val_days:
            if d not in cache:
                continue
            e = cache[d]
            if dk not in e["labels"]:
                continue
            y = e["labels"][dk]
            valid = ~np.isnan(y)
            Xs_tr.append(e["X_lgbm"][valid])
            ys_tr.append(y[valid])

        lgbm_ic = 0
        if Xs_tr:
            X_tr = np.vstack(Xs_tr)
            y_tr = np.concatenate(ys_tr)
            dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=ALL_NAMES)
            lgbm_model = lgb.train(LGBM_PARAMS, dtrain, num_boost_round=200)

            test_scores = []
            test_fwd = []
            for d in test_days:
                if d not in cache:
                    continue
                e = cache[d]
                if fk not in e["labels"]:
                    continue
                scores = lgbm_model.predict(e["X_lgbm"])
                fwd = e["labels"][fk]
                valid = ~np.isnan(fwd)
                test_scores.append(scores[valid])
                test_fwd.append(fwd[valid])

            if test_scores:
                all_scores = np.concatenate(test_scores)
                all_fwd = np.concatenate(test_fwd)
                lgbm_ic, _ = spearmanr(all_scores, all_fwd)
                if np.isnan(lgbm_ic):
                    lgbm_ic = 0

        results["lgbm"]["fold_ics"].append(lgbm_ic)
        results["lgbm"]["fold_days"].append(f"{test_days[0]}..{test_days[-1]}")

        # ---- Build sequence tensors ----
        def collect_seqs(days):
            s_list, t_list = [], []
            for d in days:
                if d not in cache:
                    continue
                e = cache[d]
                if len(e["seqs"]) > 0:
                    s_list.append(e["seqs"])
                    t_list.append(e["tgts"])
            if s_list:
                return np.concatenate(s_list), np.concatenate(t_list)
            return np.empty((0, SEQ_LEN, n_features), dtype=np.float32), np.empty(0, dtype=np.float32)

        train_seqs, train_tgts = collect_seqs(train_days)
        val_seqs, val_tgts = collect_seqs(val_days)
        test_seqs, test_tgts = collect_seqs(test_days)

        n_train = len(train_seqs)
        n_val = len(val_seqs)
        n_test = len(test_seqs)

        # ---- Mamba + GRU ----
        mamba_ic = 0
        gru_ic = 0
        if n_train > 100 and n_val > 50 and n_test > 50:
            # Normalize using training stats
            feat_mean = train_seqs.reshape(-1, n_features).mean(axis=0)
            feat_std = train_seqs.reshape(-1, n_features).std(axis=0)
            feat_std[feat_std < 1e-6] = 1.0

            def to_tensor(arr):
                normed = ((arr - feat_mean) / feat_std).astype(np.float32)
                return torch.from_numpy(normed)

            train_X = to_tensor(train_seqs)
            val_X = to_tensor(val_seqs)
            test_X = to_tensor(test_seqs)
            train_y = torch.from_numpy(train_tgts)
            val_y = torch.from_numpy(val_tgts)
            test_y = torch.from_numpy(test_tgts)

            # Mamba
            mamba_model = MambaModel(n_features, D_MODEL, D_STATE, N_LAYERS, DROPOUT).to(DEVICE)
            train_seq_model(
                mamba_model, train_X, train_y, val_X, val_y,
                MAX_EPOCHS, PATIENCE, LR, BATCH_SIZE,
            )
            mamba_ic = evaluate_ic(mamba_model, test_X, test_y)
            del mamba_model

            # GRU
            gru_model = GRUModel(n_features, D_MODEL, N_LAYERS, DROPOUT).to(DEVICE)
            train_seq_model(
                gru_model, train_X, train_y, val_X, val_y,
                MAX_EPOCHS, PATIENCE, LR, BATCH_SIZE,
            )
            gru_ic = evaluate_ic(gru_model, test_X, test_y)
            del gru_model

            del train_X, val_X, test_X, train_y, val_y, test_y

        results["mamba"]["fold_ics"].append(mamba_ic)
        results["mamba"]["fold_days"].append(f"{test_days[0]}..{test_days[-1]}")
        results["gru"]["fold_ics"].append(gru_ic)
        results["gru"]["fold_days"].append(f"{test_days[0]}..{test_days[-1]}")

        fold_time = time.time() - fold_t0
        print(f"  F{fold:2d} ({test_days[0]}..{test_days[-1]}): "
              f"LGBM={lgbm_ic:+.4f}, Mamba={mamba_ic:+.4f}, GRU={gru_ic:+.4f} "
              f"[{n_train}/{n_val}/{n_test} samples, {fold_time:.0f}s]",
              flush=True)

        i += test_size
        fold += 1

        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # ========================================================================
    # Summary
    # ========================================================================
    print(f"\n{'='*65}", flush=True)
    print("  STEP 3: MAMBA vs LGBM SUMMARY", flush=True)
    print(f"{'='*65}", flush=True)

    for name in ["lgbm", "mamba", "gru"]:
        ics = np.array(results[name]["fold_ics"])
        print(f"\n  {name.upper()} ({len(ics)} folds):", flush=True)
        print(f"    Mean IC:   {ics.mean():+.4f}", flush=True)
        print(f"    Median IC: {np.median(ics):+.4f}", flush=True)
        print(f"    Std IC:    {ics.std():.4f}", flush=True)
        print(f"    % Positive:{(ics > 0).mean():.0%}", flush=True)
        print(f"    Per-fold:  {' '.join(f'{ic:+.3f}' for ic in ics)}", flush=True)

    # Pairwise comparison
    lgbm_ics = np.array(results["lgbm"]["fold_ics"])
    mamba_ics = np.array(results["mamba"]["fold_ics"])
    gru_ics = np.array(results["gru"]["fold_ics"])

    print("\n  Pairwise (Mamba - LGBM):", flush=True)
    diff = mamba_ics - lgbm_ics
    print(f"    Mean diff:  {diff.mean():+.4f}", flush=True)
    print(f"    Mamba wins: {(diff > 0).sum()}/{len(diff)} folds", flush=True)
    from scipy.stats import wilcoxon
    if len(diff) > 5:
        stat, p = wilcoxon(mamba_ics, lgbm_ics)
        print(f"    Wilcoxon p: {p:.4f}", flush=True)

    print("\n  Pairwise (GRU - LGBM):", flush=True)
    diff_gru = gru_ics - lgbm_ics
    print(f"    Mean diff:  {diff_gru.mean():+.4f}", flush=True)
    print(f"    GRU wins:   {(diff_gru > 0).sum()}/{len(diff_gru)} folds", flush=True)

    # Gate decision
    print(f"\n{'='*65}", flush=True)
    print("  GATE 3 DECISION", flush=True)
    print(f"{'='*65}", flush=True)
    if mamba_ics.mean() > lgbm_ics.mean() + 0.005:
        print(f"  >>> PROCEED with Mamba — outperforms LGBM by {diff.mean():+.4f} IC", flush=True)
    elif mamba_ics.mean() > lgbm_ics.mean():
        print(f"  >>> MARGINAL — Mamba slightly better (+{diff.mean():.4f}), use for hidden state only", flush=True)
    else:
        print("  >>> USE LGBM signal + Mamba hidden state for RL (Step 6 fallback)", flush=True)
        print("     Mamba hidden state still valuable as RL state representation", flush=True)

    n_params_mamba = sum(p.numel() for p in MambaModel(n_features, D_MODEL, D_STATE, N_LAYERS, DROPOUT).parameters())
    n_params_gru = sum(p.numel() for p in GRUModel(n_features, D_MODEL, N_LAYERS, DROPOUT).parameters())
    print(f"\n  Model sizes: Mamba={n_params_mamba:,} params, GRU={n_params_gru:,} params", flush=True)

    # Save
    out_dir = Path("nq_ts_rl_work/results/mamba")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "step3_results.json", "w") as f:
        json.dump(results, f, indent=2, default=lambda o: float(o))
    print(f"\nSaved to {out_dir}", flush=True)
    print(f"Total time: {time.time()-t0:.0f}s ({(time.time()-t0)/60:.1f}min)", flush=True)


if __name__ == "__main__":
    main()
