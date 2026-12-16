#!/usr/bin/env python3
"""
Step 4b: Supervised Exit Classifier — learns WHEN to close an already-open trade.

Key insight: Cal-QL/off-policy RL FAILED because:
  - With CQL: Q(EXIT) suppressed at early steps (OOD action)
  - Without CQL: Q(HOLD) massively overestimated (bootstrapping + max)
  - Q(HOLD)=2.83 vs Q(EXIT)=-0.08 → agent NEVER exits (impossible values)

Solution: We have COMPLETE price trajectories for every trade. Use them directly.
  - For each (step, state), compute: should I exit now or hold?
  - Label: EXIT=1 if remaining_upside < threshold (peak has passed)
  - Train LGBM classifier on (state_features → EXIT)
  - This is stable, interpretable, and avoids all RL pathologies.

Methodology (CLEAN, same as step4_exit_rl.py):
  - LGBM entry trained on TRAIN only (16 days)
  - Threshold calibrated on VAL (4 days)
  - confidence = |score - 0.5|, matching backtest_proper.py
  - Exit classifier trained on TRAIN+VAL trajectories
  - Evaluated on TEST (5 days) with IDENTICAL entries to Fix5m baseline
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
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nq_ts_rl_work.src.features.derived_features import compute_all_derived

PROCESSED_DIR = Path("nq_ts_rl_work/data/processed")
TICK_SIZE = 0.25
TICK_VALUE = 5.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================================
# Config
# ============================================================================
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
N_EST = 200

# Exit classifier LGBM params (separate from entry)
EXIT_LGBM_PARAMS = {
    "objective": "binary", "max_depth": 5, "learning_rate": 0.05,
    "num_leaves": 31, "verbose": -1, "n_jobs": 8, "subsample": 0.8,
    "colsample_bytree": 0.8, "min_child_samples": 100,
    "reg_alpha": 0.3, "reg_lambda": 2.0, "seed": 42,
}
EXIT_N_EST = 150

# Threshold candidates (matching backtest_proper.py exactly)
THRESH_CANDIDATES = [0.05, 0.07, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]

# Exit confidence thresholds to calibrate
EXIT_THRESH_CANDIDATES = [0.50, 0.52, 0.55, 0.58, 0.60, 0.65, 0.70, 0.75]

# Base data is 100ms (10 Hz). Key strides:
DECISION_STRIDE = 100   # 10s for LGBM entry decisions
MAMBA_SEQ_STRIDE = 10   # 1s for Mamba input
MAMBA_SEQ_LEN = 300     # 300 bars at 1s = 5 minutes of context

# Exit agent config
EXIT_DECISION_BARS = 300  # 30s in base 100ms bars
MAX_HOLD_S = 1200         # 20 minutes in seconds
MAX_HOLD_STEPS = MAX_HOLD_S // 30  # 40 decision steps
MIN_HOLD_STEPS = 2        # 1 minute minimum (2 * 30s)
COST_TICKS = 2            # round-trip cost

# Mamba config
D_MODEL = 64
D_STATE = 16
N_LAYERS = 2

# Daily limits (matching backtest_proper.py)
DAILY_LOSS_LIMIT = 600
MAX_TRADES_PER_DAY = 50

# ============================================================================
# Exit state features (for the exit classifier)
# ============================================================================
EXIT_STATE_NAMES = [
    "unrealized_pnl", "pnl_velocity", "pnl_acceleration",
    "time_in_trade", "lgbm_score_now",
    "vol_ratio", "ofi_with_trade", "spread_now",
    "time_of_day", "direction", "mfe_so_far", "mae_so_far",
    "entry_confidence", "pnl_vs_mfe", "pnl_vs_mae",
]
# Mamba hidden dims
for i in range(D_MODEL):
    EXIT_STATE_NAMES.append(f"mamba_h{i}")
EXIT_STATE_DIM = len(EXIT_STATE_NAMES)


def build_exit_features(unrealized_pnl, pnl_prev, pnl_prev2,
                        step, lgbm_score_now, mamba_hidden,
                        vol_now, vol_entry, ofi_now, spread_now,
                        time_frac, direction, mfe, mae,
                        entry_confidence, pnl_std=84.0):
    """Construct feature vector for exit classifier."""
    s = np.zeros(EXIT_STATE_DIM, dtype=np.float32)
    s[0] = unrealized_pnl / max(pnl_std, 1.0)
    vel = unrealized_pnl - pnl_prev2
    s[1] = vel / max(pnl_std, 1.0)
    vel_now = unrealized_pnl - pnl_prev
    vel_prev = pnl_prev - pnl_prev2
    s[2] = (vel_now - vel_prev) / max(pnl_std, 1.0)
    s[3] = step / MAX_HOLD_STEPS
    s[4] = lgbm_score_now - 0.5
    s[5] = min(max(vol_now / max(vol_entry, 1e-8), 0.1), 10.0) - 1.0
    s[6] = ofi_now * direction
    s[7] = spread_now
    s[8] = time_frac
    s[9] = direction
    s[10] = mfe / max(pnl_std, 1.0)
    s[11] = mae / max(pnl_std, 1.0)
    s[12] = entry_confidence
    # PnL relative to MFE/MAE (how close to peak/trough)
    s[13] = (unrealized_pnl - mfe) / max(pnl_std, 1.0)  # 0 at peak, negative otherwise
    s[14] = (unrealized_pnl - mae) / max(pnl_std, 1.0)  # 0 at trough, positive otherwise
    s[15:15 + D_MODEL] = mamba_hidden
    return s


# ============================================================================
# Mamba model (from Step 3)
# ============================================================================

def parallel_scan(gates, inputs):
    a = gates.float().clone()
    b = inputs.float().clone()
    L = a.shape[1]
    num_steps = int(math.ceil(math.log2(L)))
    for d in range(num_steps):
        stride = 2 ** d
        if stride >= L:
            break
        a_prev = a[:, :L - stride]
        b_prev = b[:, :L - stride]
        a_cur = a[:, stride:]
        b_cur = b[:, stride:]
        a = torch.cat([a[:, :stride], a_prev * a_cur], dim=1)
        b = torch.cat([b[:, :stride], a_cur * b_prev + b_cur], dim=1)
    return b


class SelectiveSSM(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.conv1d = nn.Conv1d(d_model, d_model, d_conv,
                                padding=d_conv - 1, groups=d_model)
        self.x_proj = nn.Linear(d_model, d_state * 2 + 1, bias=False)
        A = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(A).unsqueeze(0).expand(d_model, -1))
        self.D = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, L, D = x.shape
        xz = self.in_proj(x)
        x_in, z = xz.chunk(2, dim=-1)
        x_conv = self.conv1d(x_in.transpose(1, 2))[:, :, :L].transpose(1, 2)
        x_conv = F.silu(x_conv)
        ssm_params = self.x_proj(x_conv)
        B_input = ssm_params[:, :, :self.d_state]
        C_input = ssm_params[:, :, self.d_state:2 * self.d_state]
        delta = F.softplus(ssm_params[:, :, -1:])
        A = -torch.exp(self.A_log)
        A_bar = torch.exp(delta.unsqueeze(-1) * A)
        delta_B = delta * B_input
        scan_inputs = delta_B.unsqueeze(2) * x_conv.unsqueeze(-1)
        h_all = parallel_scan(A_bar, scan_inputs)
        y = (C_input.unsqueeze(2) * h_all).sum(-1)
        y = y + self.D * x_conv
        y = y * F.silu(z)
        return self.out_proj(y)


class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = SelectiveSSM(d_model, d_state)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(self.ssm(self.norm(x)))


class MambaModel(nn.Module):
    def __init__(self, n_features, d_model=64, d_state=16, n_layers=2, dropout=0.0):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.blocks = nn.ModuleList([
            MambaBlock(d_model, d_state, dropout) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head_5min = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h[:, -1])
        return self.head_5min(h).squeeze(-1)

    def get_hidden(self, x):
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.norm(h[:, -1])


class TensorDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ============================================================================
# Data helpers
# ============================================================================

def make_features_strided(data_dict, stride):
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


def make_sequences(data_dict, seq_len, stride, pred_hz):
    l1 = data_dict["l1_features"]
    mbo = data_dict.get("mbo_features")
    n = min(len(l1), len(mbo)) if mbo is not None else len(l1)
    if mbo is not None:
        X_all = np.hstack([l1[:n], mbo[:n]])
    else:
        X_all = l1[:n]
    X_all = np.nan_to_num(X_all, nan=0.0).astype(np.float32)
    X_1s = X_all[::stride]
    dk = "direction_5min"
    labels = data_dict.get(dk)
    if labels is None:
        return np.array([]), np.array([])
    labels = labels[:n:stride].astype(np.float32)
    n_1s = len(X_1s)
    seqs, tgts = [], []
    for i in range(seq_len, min(n_1s, len(labels))):
        y = labels[i]
        if np.isnan(y):
            continue
        seqs.append(X_1s[i - seq_len:i])
        tgts.append(y)
    if not seqs:
        return np.array([]), np.array([])
    return np.stack(seqs), np.array(tgts, dtype=np.float32)


# ============================================================================
# Entry logic (identical to backtest_proper.py)
# ============================================================================

def calibrate_threshold_5min(lgbm_model, cache, val_days):
    """Pick entry threshold on val days using 5min fixed exit."""
    best_sharpe = -999.0
    best_thresh = 0.15
    horizon_bars = 5 * 600

    for thresh in THRESH_CANDIDATES:
        daily_pnls = []
        for d in val_days:
            if d not in cache:
                continue
            e = cache[d]
            mid = e["mid"]
            n_bars = len(mid)
            scores = lgbm_model.predict(e["X_lgbm"])

            trades_pnl = 0.0
            cum = 0.0
            pos_exit = 0

            for i, score in enumerate(scores):
                bar = i * DECISION_STRIDE
                if bar >= n_bars - horizon_bars:
                    break
                if bar < pos_exit:
                    continue
                if cum <= -DAILY_LOSS_LIMIT:
                    break

                conf = abs(score - 0.5)
                if conf < thresh:
                    continue

                direction = 1 if score > 0.5 else -1
                entry_p = mid[bar]
                exit_p = mid[min(bar + horizon_bars, n_bars - 1)]
                pnl = direction * (exit_p - entry_p) / TICK_SIZE - COST_TICKS
                cum += pnl
                trades_pnl += pnl
                pos_exit = bar + horizon_bars

            daily_pnls.append(trades_pnl)

        if len(daily_pnls) < 2:
            continue
        arr = np.array(daily_pnls)
        if arr.std() < 1e-6:
            continue
        sharpe = arr.mean() / arr.std() * np.sqrt(252)
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_thresh = thresh

    return best_thresh


def find_entries_for_day(scores, mid, threshold):
    """Find entry points for a day. Returns list of (score_idx, bar_idx, direction, confidence).

    Uses 5min horizon for position blocking (same trade set as Fix5m baseline).
    """
    n_bars = len(mid)
    horizon_5min = 5 * 600
    entries = []
    pos_exit = 0
    cum_pnl = 0.0

    for i, score in enumerate(scores):
        bar = i * DECISION_STRIDE
        if bar >= n_bars - MAX_HOLD_S * 10:
            break
        if bar < pos_exit:
            continue
        if cum_pnl <= -DAILY_LOSS_LIMIT:
            break
        if len(entries) >= MAX_TRADES_PER_DAY:
            break

        conf = abs(score - 0.5)
        if conf < threshold:
            continue

        direction = 1 if score > 0.5 else -1

        # For entry blocking, use 5min hold (same as baseline)
        exit_bar_5min = bar + horizon_5min
        exit_p = mid[min(exit_bar_5min, n_bars - 1)]
        pnl_5min = direction * (exit_p - mid[bar]) / TICK_SIZE - COST_TICKS
        cum_pnl += pnl_5min

        entries.append((i, bar, direction, conf))
        pos_exit = exit_bar_5min

    return entries


def train_mamba_for_fold(train_days, val_days, cache, n_features, feat_mean, feat_std):
    """Train Mamba on train+val days for hidden state extraction."""
    train_seqs, train_tgts = [], []
    val_seqs, val_tgts = [], []

    for d in train_days:
        if d in cache and len(cache[d]["seqs"]) > 0:
            train_seqs.append(cache[d]["seqs"])
            train_tgts.append(cache[d]["tgts"])
    for d in val_days:
        if d in cache and len(cache[d]["seqs"]) > 0:
            val_seqs.append(cache[d]["seqs"])
            val_tgts.append(cache[d]["tgts"])

    if not train_seqs or not val_seqs:
        return None

    train_seqs = np.concatenate(train_seqs)
    train_tgts = np.concatenate(train_tgts)
    val_seqs = np.concatenate(val_seqs)
    val_tgts = np.concatenate(val_tgts)

    train_X = torch.from_numpy(((train_seqs - feat_mean) / feat_std).astype(np.float32))
    val_X = torch.from_numpy(((val_seqs - feat_mean) / feat_std).astype(np.float32))

    tgt_mean = train_tgts.mean()
    tgt_std = max(train_tgts.std(), 1e-6)
    train_y = torch.from_numpy(((train_tgts - tgt_mean) / tgt_std).astype(np.float32))
    val_y = torch.from_numpy(val_tgts.astype(np.float32))

    model = MambaModel(n_features, D_MODEL, D_STATE, N_LAYERS, 0.3).to(DEVICE)
    ds = TensorDataset(train_X, train_y)
    dl = DataLoader(ds, batch_size=1024, shuffle=True, num_workers=4,
                    pin_memory=True, persistent_workers=True, drop_last=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 30)

    best_ic = -999
    best_state = None
    patience = 0
    val_X_gpu = val_X.to(DEVICE)

    for epoch in range(30):
        model.train()
        for xb, yb in dl:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            with autocast('cuda', dtype=torch.bfloat16):
                pred = model(xb)
                loss = F.mse_loss(pred, yb)
            if torch.isnan(loss):
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad(), autocast('cuda', dtype=torch.bfloat16):
            vp = []
            for ci in range(0, len(val_X_gpu), 2048):
                vp.append(model(val_X_gpu[ci:ci + 2048]).float().cpu().numpy())
            vp = np.concatenate(vp)
        if np.std(vp) < 1e-8:
            patience += 1
            if patience >= 5:
                break
            continue
        ic, _ = spearmanr(vp, val_y.numpy())
        if np.isnan(ic):
            ic = 0
        if ic > best_ic:
            best_ic = ic
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience >= 5:
            break

    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    return model


# ============================================================================
# Supervised exit data collection
# ============================================================================

def collect_exit_training_data(entries, mid, lgbm_scores_10s, mamba_hiddens_30s,
                               vol_30s, ofi_30s, spread_30s, pnl_std=84.0):
    """Build supervised training data for exit classifier.

    For each trade trajectory:
    1. Roll out full PnL path at 30s resolution up to 20min
    2. At each step t, compute:
       - best_remaining = max(PnL[t+1], ..., PnL[end])
       - label = 1 (EXIT) if PnL[t] >= best_remaining (peak reached)
       - label = 0 (HOLD) if best_remaining > PnL[t] (more upside ahead)
    3. Collect (features, label)

    This gives the exit classifier hindsight-optimal labels.
    """
    all_features = []
    all_labels = []

    for score_idx, entry_bar, direction, confidence in entries:
        entry_price = mid[entry_bar]
        vol_at_entry = vol_30s[min(entry_bar // EXIT_DECISION_BARS, len(vol_30s) - 1)]

        # Roll out full PnL path
        pnl_path = []
        for step in range(MAX_HOLD_STEPS):
            cur_bar = entry_bar + step * EXIT_DECISION_BARS
            if cur_bar >= len(mid):
                break
            cur_price = mid[cur_bar]
            raw_pnl = direction * (cur_price - entry_price) / TICK_SIZE
            pnl_path.append(raw_pnl)

        if len(pnl_path) < MIN_HOLD_STEPS + 2:
            continue

        # Compute labels
        pnl_arr = np.array(pnl_path)
        mfe_running = 0.0
        mae_running = 0.0
        pnl_history = [0.0, 0.0, 0.0]

        for step in range(len(pnl_arr)):
            if step < MIN_HOLD_STEPS:
                pnl_history.append(pnl_arr[step])
                if len(pnl_history) > 3:
                    pnl_history.pop(0)
                mfe_running = max(mfe_running, pnl_arr[step])
                mae_running = min(mae_running, pnl_arr[step])
                continue

            raw_pnl = pnl_arr[step]
            mfe_running = max(mfe_running, raw_pnl)
            mae_running = min(mae_running, raw_pnl)

            # Net PnL if we exit now
            net_pnl_now = raw_pnl - COST_TICKS

            # Best remaining net PnL if we hold further
            remaining = pnl_arr[step + 1:] if step + 1 < len(pnl_arr) else np.array([])
            if len(remaining) > 0:
                best_remaining_net = remaining.max() - COST_TICKS
            else:
                best_remaining_net = net_pnl_now  # at last step, exit anyway

            # Label: EXIT if exiting now is at least as good as holding
            # Use a small margin (1 tick) to avoid noise at the boundary
            label = 1.0 if net_pnl_now >= best_remaining_net - 1.0 else 0.0

            # Build state features
            cur_bar = entry_bar + step * EXIT_DECISION_BARS
            step_30s = min(entry_bar // EXIT_DECISION_BARS + step,
                           len(mamba_hiddens_30s) - 1)
            lgbm_10s_idx = min(cur_bar // DECISION_STRIDE, len(lgbm_scores_10s) - 1)

            features = build_exit_features(
                unrealized_pnl=raw_pnl,
                pnl_prev=pnl_history[-1],
                pnl_prev2=pnl_history[-2] if len(pnl_history) > 1 else 0.0,
                step=step,
                lgbm_score_now=lgbm_scores_10s[lgbm_10s_idx],
                mamba_hidden=mamba_hiddens_30s[step_30s],
                vol_now=vol_30s[min(step_30s, len(vol_30s) - 1)],
                vol_entry=vol_at_entry,
                ofi_now=ofi_30s[min(step_30s, len(ofi_30s) - 1)],
                spread_now=spread_30s[min(step_30s, len(spread_30s) - 1)],
                time_frac=cur_bar / len(mid),
                direction=direction,
                mfe=mfe_running, mae=mae_running,
                entry_confidence=confidence,
                pnl_std=pnl_std,
            )

            all_features.append(features)
            all_labels.append(label)

            pnl_history.append(raw_pnl)
            if len(pnl_history) > 3:
                pnl_history.pop(0)

    if all_features:
        return np.stack(all_features), np.array(all_labels, dtype=np.float32)
    return np.array([]), np.array([])


# ============================================================================
# Exit classifier evaluation
# ============================================================================

def evaluate_exit_classifier(exit_model, entries, mid, lgbm_scores_10s,
                             mamba_hiddens_30s, vol_30s, ofi_30s, spread_30s,
                             exit_threshold=0.5, pnl_std=84.0):
    """Evaluate supervised exit classifier on test day entries."""
    trades = []

    for score_idx, entry_bar, direction, confidence in entries:
        entry_price = mid[entry_bar]
        vol_at_entry = vol_30s[min(entry_bar // EXIT_DECISION_BARS, len(vol_30s) - 1)]
        pnl_history = [0.0, 0.0, 0.0]

        exit_step = MAX_HOLD_STEPS - 1
        exit_pnl = 0.0
        mfe_trade = 0.0
        mae_trade = 0.0

        for step in range(MAX_HOLD_STEPS):
            cur_bar = entry_bar + step * EXIT_DECISION_BARS
            if cur_bar >= len(mid):
                break

            cur_price = mid[cur_bar]
            raw_pnl = direction * (cur_price - entry_price) / TICK_SIZE
            mfe_trade = max(mfe_trade, raw_pnl)
            mae_trade = min(mae_trade, raw_pnl)

            if step < MIN_HOLD_STEPS:
                pnl_history.append(raw_pnl)
                if len(pnl_history) > 3:
                    pnl_history.pop(0)
                continue

            step_30s = min(entry_bar // EXIT_DECISION_BARS + step,
                           len(mamba_hiddens_30s) - 1)
            lgbm_10s_idx = min(cur_bar // DECISION_STRIDE, len(lgbm_scores_10s) - 1)

            features = build_exit_features(
                unrealized_pnl=raw_pnl,
                pnl_prev=pnl_history[-1],
                pnl_prev2=pnl_history[-2] if len(pnl_history) > 1 else 0.0,
                step=step,
                lgbm_score_now=lgbm_scores_10s[lgbm_10s_idx],
                mamba_hidden=mamba_hiddens_30s[step_30s],
                vol_now=vol_30s[min(step_30s, len(vol_30s) - 1)],
                vol_entry=vol_at_entry,
                ofi_now=ofi_30s[min(step_30s, len(ofi_30s) - 1)],
                spread_now=spread_30s[min(step_30s, len(spread_30s) - 1)],
                time_frac=cur_bar / len(mid),
                direction=direction,
                mfe=mfe_trade, mae=mae_trade,
                entry_confidence=confidence,
                pnl_std=pnl_std,
            )

            # Query exit classifier
            exit_score = exit_model.predict(features.reshape(1, -1))[0]

            pnl_history.append(raw_pnl)
            if len(pnl_history) > 3:
                pnl_history.pop(0)

            # Force exit at max hold
            if step >= MAX_HOLD_STEPS - 1:
                exit_step = step
                exit_pnl = raw_pnl - COST_TICKS
                break

            if exit_score >= exit_threshold:
                exit_step = step
                exit_pnl = raw_pnl - COST_TICKS
                break

        else:
            # Reached end without break
            cur_bar = entry_bar + (MAX_HOLD_STEPS - 1) * EXIT_DECISION_BARS
            if cur_bar < len(mid):
                raw_pnl = direction * (mid[cur_bar] - entry_price) / TICK_SIZE
                exit_pnl = raw_pnl - COST_TICKS
                mfe_trade = max(mfe_trade, raw_pnl)

        trades.append({
            "pnl_ticks": exit_pnl,
            "hold_s": exit_step * 30,
            "mfe": mfe_trade,
            "mfe_capture": exit_pnl / max(mfe_trade, 0.01) if mfe_trade > 0 else 0,
            "direction": direction,
        })

    return trades


def evaluate_fixed_exit(entries, mid, hold_s):
    """Fixed exit baseline using IDENTICAL entries."""
    hold_bars = int(hold_s * 10)
    trades = []

    for score_idx, entry_bar, direction, confidence in entries:
        exit_bar = entry_bar + hold_bars
        if exit_bar >= len(mid):
            exit_bar = len(mid) - 1
        entry_price = mid[entry_bar]
        exit_price = mid[exit_bar]
        raw_pnl = direction * (exit_price - entry_price) / TICK_SIZE
        net_pnl = raw_pnl - COST_TICKS

        seg = mid[entry_bar:exit_bar + 1]
        if direction == 1:
            mfe = (seg.max() - entry_price) / TICK_SIZE
        else:
            mfe = (entry_price - seg.min()) / TICK_SIZE

        trades.append({
            "pnl_ticks": net_pnl,
            "hold_s": hold_s,
            "mfe": mfe,
            "mfe_capture": net_pnl / max(mfe, 0.01) if mfe > 0 else 0,
            "direction": direction,
        })

    return trades


def calibrate_exit_threshold(exit_model, entries_by_day, mids_by_day,
                             lgbm_scores_by_day, mamba_h_by_day,
                             vol_by_day, ofi_by_day, spread_by_day,
                             pnl_std=84.0):
    """Pick exit threshold on val days by maximizing daily Sharpe."""
    best_sharpe = -999.0
    best_thresh = 0.55

    for thresh in EXIT_THRESH_CANDIDATES:
        daily_pnls = []
        for entries, mid, scores, mamba_h, vol, ofi, spread in zip(
            entries_by_day, mids_by_day, lgbm_scores_by_day,
            mamba_h_by_day, vol_by_day, ofi_by_day, spread_by_day
        ):
            trades = evaluate_exit_classifier(
                exit_model, entries, mid, scores, mamba_h,
                vol, ofi, spread, exit_threshold=thresh, pnl_std=pnl_std)
            daily_pnls.append(sum(t["pnl_ticks"] for t in trades))

        if len(daily_pnls) < 2:
            continue
        arr = np.array(daily_pnls)
        if arr.std() < 1e-6:
            continue
        sharpe = arr.mean() / arr.std() * np.sqrt(252)
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_thresh = thresh

    return best_thresh


# ============================================================================
# Main
# ============================================================================

def main():
    t0 = time.time()

    all_days = sorted(
        f.stem for f in PROCESSED_DIR.glob("*.npz")
        if len(f.stem) == 8 and f.stem.isdigit()
    )
    print(f"Days: {len(all_days)}", flush=True)
    print(f"Device: {DEVICE}, GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # Load data
    print("Loading data...", flush=True)
    cache = {}
    derived_names = None
    for day_str in all_days:
        path = PROCESSED_DIR / f"{day_str}.npz"
        data_dict = dict(np.load(path, allow_pickle=True))

        X_lgbm, d_names = make_features_strided(data_dict, stride=DECISION_STRIDE)
        if derived_names is None:
            derived_names = d_names

        n = len(data_dict["l1_features"])
        labels = {}
        for h in ["5min"]:
            dk = f"direction_{h}"
            if dk in data_dict:
                labels[dk] = data_dict[dk][:n:DECISION_STRIDE][:len(X_lgbm)].astype(np.float32)

        # 1s features for Mamba sequences
        seqs, tgts = make_sequences(data_dict, MAMBA_SEQ_LEN, MAMBA_SEQ_STRIDE, 10)

        # Market microstructure at 30s resolution
        mid = data_dict["mid"]
        n_30s = len(mid) // EXIT_DECISION_BARS + 1

        vol_30s = np.zeros(n_30s, dtype=np.float32)
        ofi_30s = np.zeros(n_30s, dtype=np.float32)
        spread_30s = np.zeros(n_30s, dtype=np.float32)

        l1 = data_dict["l1_features"]
        ofi_full = l1[:, 1] if l1.shape[1] > 1 else np.zeros(len(l1))
        spread_full = l1[:, 6] if l1.shape[1] > 6 else np.ones(len(l1))

        for j in range(n_30s):
            bar_start = max(0, j * EXIT_DECISION_BARS - 600)
            bar_end = j * EXIT_DECISION_BARS
            if bar_end > len(mid) - 1:
                break
            seg = mid[bar_start:bar_end + 1]
            if len(seg) > 1:
                rets = np.diff(seg) / TICK_SIZE
                vol_30s[j] = rets.std() if len(rets) > 0 else 0
            ofi_30s[j] = ofi_full[min(bar_end, len(ofi_full) - 1)]
            spread_30s[j] = spread_full[min(bar_end, len(spread_full) - 1)]

        ofi_std = max(np.std(ofi_30s[ofi_30s != 0]), 1e-6)
        ofi_30s = ofi_30s / ofi_std
        spread_mean = max(np.mean(spread_30s[spread_30s > 0]), 1e-6)
        spread_30s = spread_30s / spread_mean - 1.0

        cache[day_str] = {
            "X_lgbm": X_lgbm, "labels": labels, "mid": mid,
            "seqs": seqs, "tgts": tgts,
            "vol_30s": vol_30s, "ofi_30s": ofi_30s, "spread_30s": spread_30s,
        }
        del data_dict

    ALL_NAMES = BASE_NAMES + derived_names
    n_features = len(ALL_NAMES)
    print(f"Loaded {len(cache)} days, {n_features} features in {time.time()-t0:.0f}s",
          flush=True)

    # ========================================================================
    # Walk-forward
    # ========================================================================
    train_size = 16
    val_size = 4
    test_size = 5

    # Reference thresholds from backtest_proper.py
    ref_thresholds = [0.12, 0.2, 0.12, 0.05, 0.3, 0.12, 0.3, 0.2, 0.1, 0.3,
                      0.25, 0.2, 0.07, 0.3, 0.2, 0.1, 0.3, 0.15, 0.25, 0.07, 0.2]

    all_sup_trades = []
    all_fix5_trades = []
    all_fix6_trades = []
    fold_results = []

    i = 0
    fold = 0
    while i + train_size + val_size + test_size <= len(all_days):
        train_days = all_days[i:i + train_size]
        val_days = all_days[i + train_size:i + train_size + val_size]
        test_days = all_days[i + train_size + val_size:
                             i + train_size + val_size + test_size]

        fold_t0 = time.time()
        print(f"\n  Fold {fold} ({test_days[0]}..{test_days[-1]}):", flush=True)

        # ---- Train LGBM entry on TRAIN ONLY ----
        dk = "direction_5min"
        Xs_tr, ys_tr = [], []
        for d in train_days:
            if d not in cache:
                continue
            e = cache[d]
            if dk not in e["labels"]:
                continue
            y = e["labels"][dk]
            valid = ~np.isnan(y)
            Xs_tr.append(e["X_lgbm"][valid])
            ys_tr.append(y[valid])

        X_tr = np.vstack(Xs_tr)
        y_tr = np.concatenate(ys_tr)
        dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=ALL_NAMES)
        lgbm_model = lgb.train(LGBM_PARAMS, dtrain, num_boost_round=N_EST)

        # ---- Calibrate entry threshold on VAL ----
        threshold = calibrate_threshold_5min(lgbm_model, cache, val_days)
        ref = ref_thresholds[fold] if fold < len(ref_thresholds) else "?"
        match = "OK" if abs(threshold - ref) < 0.01 else "MISMATCH"
        print(f"    Entry threshold: {threshold:.2f} (ref={ref}, {match})", flush=True)

        # ---- Train Mamba ----
        train_seqs_all = [cache[d]["seqs"] for d in train_days
                          if d in cache and len(cache[d]["seqs"]) > 0]
        if train_seqs_all:
            all_train = np.concatenate(train_seqs_all)
            mamba_n_features = all_train.shape[-1]  # raw feature dim for sequences
            feat_mean = all_train.reshape(-1, mamba_n_features).mean(axis=0)
            feat_std = all_train.reshape(-1, mamba_n_features).std(axis=0)
            feat_std[feat_std < 1e-6] = 1.0
        else:
            mamba_n_features = n_features
            feat_mean = np.zeros(mamba_n_features)
            feat_std = np.ones(mamba_n_features)

        mamba_model = train_mamba_for_fold(
            train_days, val_days, cache, mamba_n_features, feat_mean, feat_std)
        if mamba_model is None:
            print("    Mamba failed, skipping fold", flush=True)
            i += test_size
            fold += 1
            continue
        print("    Mamba trained", flush=True)

        # ---- Pre-compute Mamba hidden states at 30s resolution ----
        def compute_mamba_hiddens_30s(day_str):
            e = cache[day_str]
            mid = e["mid"]
            n_30s = len(mid) // EXIT_DECISION_BARS + 1
            hiddens = np.zeros((n_30s, D_MODEL), dtype=np.float32)

            seqs = e["seqs"]
            if len(seqs) == 0:
                return hiddens

            # Normalize sequences
            seqs_norm = ((seqs - feat_mean) / feat_std).astype(np.float32)

            # Get all hidden states
            with torch.no_grad():
                all_h = []
                for ci in range(0, len(seqs_norm), 2048):
                    batch = torch.from_numpy(seqs_norm[ci:ci + 2048]).to(DEVICE)
                    with autocast('cuda', dtype=torch.bfloat16):
                        h = mamba_model.get_hidden(batch).float().cpu().numpy()
                    all_h.append(h)
                all_h = np.concatenate(all_h)  # shape: (n_1s_seqs, D_MODEL)

            # Map 1s resolution hidden states to 30s resolution
            # seqs are at 1s resolution, 30s = 30 1s steps
            n_1s_seqs = len(all_h)
            for j in range(n_30s):
                # Map 30s step j to 1s index
                bar_30s = j * EXIT_DECISION_BARS  # in 100ms base
                idx_1s = bar_30s // MAMBA_SEQ_STRIDE - MAMBA_SEQ_LEN  # Mamba seq output index
                if 0 <= idx_1s < n_1s_seqs:
                    hiddens[j] = all_h[idx_1s]
                elif idx_1s >= n_1s_seqs and n_1s_seqs > 0:
                    hiddens[j] = all_h[-1]

            return hiddens

        # ---- Collect exit training data from TRAIN days ----
        exit_X_train, exit_y_train = [], []
        pnl_samples = []  # for pnl_std estimation

        for d in train_days:
            if d not in cache:
                continue
            e = cache[d]
            scores = lgbm_model.predict(e["X_lgbm"])
            entries = find_entries_for_day(scores, e["mid"], threshold)
            if not entries:
                continue

            mamba_h = compute_mamba_hiddens_30s(d)

            # Collect PnL samples for normalization
            for _, entry_bar, direction, _ in entries:
                for step in range(MAX_HOLD_STEPS):
                    cur_bar = entry_bar + step * EXIT_DECISION_BARS
                    if cur_bar >= len(e["mid"]):
                        break
                    pnl = direction * (e["mid"][cur_bar] - e["mid"][entry_bar]) / TICK_SIZE
                    pnl_samples.append(pnl)

            X_day, y_day = collect_exit_training_data(
                entries, e["mid"], scores, mamba_h,
                e["vol_30s"], e["ofi_30s"], e["spread_30s"],
            )
            if len(X_day) > 0:
                exit_X_train.append(X_day)
                exit_y_train.append(y_day)

        if not exit_X_train:
            print("    No exit training data, skipping", flush=True)
            i += test_size
            fold += 1
            continue

        exit_X_train = np.vstack(exit_X_train)
        exit_y_train = np.concatenate(exit_y_train)
        pnl_std = np.std(pnl_samples) if pnl_samples else 84.0

        print(f"    Exit data: {len(exit_X_train)} samples, "
              f"{exit_y_train.mean():.1%} EXIT, pnl_std={pnl_std:.1f}",
              flush=True)

        # ---- Train exit classifier ----
        d_exit = lgb.Dataset(exit_X_train, label=exit_y_train,
                             feature_name=EXIT_STATE_NAMES)
        exit_model = lgb.train(EXIT_LGBM_PARAMS, d_exit, num_boost_round=EXIT_N_EST)

        # ---- Calibrate exit threshold on VAL ----
        val_entries_list = []
        val_mids_list = []
        val_scores_list = []
        val_mamba_list = []
        val_vol_list = []
        val_ofi_list = []
        val_spread_list = []

        for d in val_days:
            if d not in cache:
                continue
            e = cache[d]
            scores = lgbm_model.predict(e["X_lgbm"])
            entries = find_entries_for_day(scores, e["mid"], threshold)
            if not entries:
                continue
            mamba_h = compute_mamba_hiddens_30s(d)

            val_entries_list.append(entries)
            val_mids_list.append(e["mid"])
            val_scores_list.append(scores)
            val_mamba_list.append(mamba_h)
            val_vol_list.append(e["vol_30s"])
            val_ofi_list.append(e["ofi_30s"])
            val_spread_list.append(e["spread_30s"])

        exit_threshold = calibrate_exit_threshold(
            exit_model, val_entries_list, val_mids_list,
            val_scores_list, val_mamba_list,
            val_vol_list, val_ofi_list, val_spread_list,
            pnl_std=pnl_std,
        )
        print(f"    Exit threshold: {exit_threshold:.2f}", flush=True)

        # ---- Feature importance (top 10) ----
        imp = exit_model.feature_importance(importance_type='gain')
        top_idx = np.argsort(imp)[::-1][:10]
        imp_str = ", ".join(f"{EXIT_STATE_NAMES[j]}={imp[j]:.0f}" for j in top_idx)
        print(f"    Top features: {imp_str}", flush=True)

        # ---- Evaluate on TEST days ----
        fold_sup_trades = []
        fold_fix5_trades = []
        fold_fix6_trades = []

        for d in test_days:
            if d not in cache:
                continue
            e = cache[d]
            scores = lgbm_model.predict(e["X_lgbm"])
            entries = find_entries_for_day(scores, e["mid"], threshold)
            if not entries:
                continue

            mamba_h = compute_mamba_hiddens_30s(d)

            # Supervised exit
            sup_trades = evaluate_exit_classifier(
                exit_model, entries, e["mid"], scores, mamba_h,
                e["vol_30s"], e["ofi_30s"], e["spread_30s"],
                exit_threshold=exit_threshold, pnl_std=pnl_std,
            )
            fold_sup_trades.extend(sup_trades)

            # Fixed 5min exit (IDENTICAL entries)
            fix5_trades = evaluate_fixed_exit(entries, e["mid"], 300)
            fold_fix5_trades.extend(fix5_trades)

            # Fixed 6min exit (IDENTICAL entries)
            fix6_trades = evaluate_fixed_exit(entries, e["mid"], 360)
            fold_fix6_trades.extend(fix6_trades)

        all_sup_trades.extend(fold_sup_trades)
        all_fix5_trades.extend(fold_fix5_trades)
        all_fix6_trades.extend(fold_fix6_trades)

        # Fold summary
        def fmt(trades, name):
            if not trades:
                return f"    {name}: no trades"
            pnls = np.array([t["pnl_ticks"] for t in trades])
            total = pnls.sum()
            mean = pnls.mean()
            std = pnls.std() if len(pnls) > 1 else 1
            sharpe = mean / std * np.sqrt(252 * 23) if std > 0 else 0
            holds = np.array([t["hold_s"] for t in trades])
            mfe_caps = [t["mfe_capture"] for t in trades if t["mfe"] > 0]
            mfe_cap = np.mean(mfe_caps) if mfe_caps else 0
            return (f"    {name}: {len(pnls)} trades, {total:+.0f} ticks, "
                    f"mean={mean:+.1f}, Sh={sharpe:+.1f}, "
                    f"hold={holds.mean():.0f}s, MFE%={mfe_cap:.1%}")

        print(fmt(fold_sup_trades, "Sup"), flush=True)
        # Hold time distribution
        if fold_sup_trades:
            sup_holds = [t["hold_s"] for t in fold_sup_trades]
            hold_buckets = {}
            for h in sup_holds:
                bucket = f"{int(h)//60}m"
                hold_buckets[bucket] = hold_buckets.get(bucket, 0) + 1
            top_buckets = sorted(hold_buckets.items(), key=lambda x: -x[1])[:8]
            dist_str = " ".join(f"{b}:{n}" for b, n in top_buckets)
            print(f"    Sup holds: {dist_str}", flush=True)
        print(fmt(fold_fix5_trades, "Fix5m"), flush=True)
        print(fmt(fold_fix6_trades, "Fix6m"), flush=True)

        fold_results.append({
            "fold": fold,
            "test": f"{test_days[0]}..{test_days[-1]}",
            "threshold": threshold,
            "exit_threshold": exit_threshold,
            "ref_threshold": ref,
            "sup_n": len(fold_sup_trades),
            "sup_pnl": sum(t["pnl_ticks"] for t in fold_sup_trades),
            "fix5_n": len(fold_fix5_trades),
            "fix5_pnl": sum(t["pnl_ticks"] for t in fold_fix5_trades),
            "fix6_n": len(fold_fix6_trades),
            "fix6_pnl": sum(t["pnl_ticks"] for t in fold_fix6_trades),
        })

        print(f"    Fold time: {time.time()-fold_t0:.0f}s", flush=True)

        i += test_size
        fold += 1
        torch.cuda.empty_cache()

    # ========================================================================
    # Summary
    # ========================================================================
    print(f"\n{'='*70}", flush=True)
    print("  STEP 4b: SUPERVISED EXIT CLASSIFIER RESULTS", flush=True)
    print(f"{'='*70}", flush=True)

    for name, trades in [("Supervised Exit", all_sup_trades),
                         ("Fix 5min", all_fix5_trades),
                         ("Fix 6min", all_fix6_trades)]:
        if not trades:
            print(f"\n  {name}: no trades", flush=True)
            continue
        pnls = np.array([t["pnl_ticks"] for t in trades])
        total = pnls.sum()
        mean = pnls.mean()
        std = pnls.std()
        sharpe = mean / std * np.sqrt(252 * 23) if std > 0 else 0
        pct_pos = (pnls > 0).mean()
        holds = np.array([t["hold_s"] for t in trades])
        cum = np.cumsum(pnls)
        max_dd = np.min(cum - np.maximum.accumulate(cum))
        mfe_caps = [t["mfe_capture"] for t in trades if t["mfe"] > 0]

        print(f"\n  {name} ({len(pnls)} trades):", flush=True)
        print(f"    Total PnL:     {total:+.0f} ticks (${total * TICK_VALUE:+,.0f})", flush=True)
        print(f"    Mean/trade:    {mean:+.2f} ticks", flush=True)
        print(f"    Sharpe:        {sharpe:+.2f}", flush=True)
        print(f"    Win rate:      {pct_pos:.1%}", flush=True)
        print(f"    Avg hold:      {holds.mean():.0f}s (std={holds.std():.0f}s)", flush=True)
        print(f"    Hold range:    [{holds.min():.0f}s, {holds.max():.0f}s]", flush=True)
        print(f"    Max drawdown:  {max_dd:+.0f} ticks (${max_dd * TICK_VALUE:+,.0f})", flush=True)
        if mfe_caps:
            print(f"    MFE capture:   mean={np.mean(mfe_caps):.1%}, "
                  f"median={np.median(mfe_caps):.1%}", flush=True)

    # Hold time distribution
    if all_sup_trades:
        holds = np.array([t["hold_s"] for t in all_sup_trades])
        print("\n  Supervised exit hold time distribution:", flush=True)
        for bucket_min in range(0, 21):
            count = ((holds >= bucket_min * 60) & (holds < (bucket_min + 1) * 60)).sum()
            if count > 0:
                bar = "#" * max(1, count // 10)
                print(f"    {bucket_min:2d}-{bucket_min+1:2d}min: {count:4d} {bar}", flush=True)

    # Gate 4 assessment
    print(f"\n  {'='*60}", flush=True)
    if all_sup_trades and all_fix5_trades:
        sup_total = sum(t["pnl_ticks"] for t in all_sup_trades)
        fix5_total = sum(t["pnl_ticks"] for t in all_fix5_trades)
        sup_mfe = [t["mfe_capture"] for t in all_sup_trades if t["mfe"] > 0]
        fix5_mfe = [t["mfe_capture"] for t in all_fix5_trades if t["mfe"] > 0]
        sup_mfe_mean = np.mean(sup_mfe) if sup_mfe else 0
        fix5_mfe_mean = np.mean(fix5_mfe) if fix5_mfe else 0

        improvement = sup_total - fix5_total
        mfe_improvement = sup_mfe_mean - fix5_mfe_mean

        print("  Gate 4 Assessment:", flush=True)
        print(f"    Supervised vs Fix5m: {improvement:+.0f} ticks "
              f"(${improvement * TICK_VALUE:+,.0f})", flush=True)
        print(f"    MFE capture improvement: {mfe_improvement:+.1%}", flush=True)
        print("    Baseline to beat: +802 ticks ($4,010)", flush=True)

        if sup_total > fix5_total and sup_total > 0:
            print("    >>> GATE 4: PROCEED — supervised exit beats fixed exit", flush=True)
        else:
            print("    >>> GATE 4: EXIT CLASSIFIER DID NOT IMPROVE OVER BASELINE", flush=True)
    print(f"  {'='*60}", flush=True)

    # Save results
    out_dir = Path("nq_ts_rl_work/results/rl")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "method": "supervised_exit_classifier",
        "fold_results": fold_results,
        "summary": {},
    }
    for name, trades in [("supervised_exit", all_sup_trades),
                         ("fix5m", all_fix5_trades),
                         ("fix6m", all_fix6_trades)]:
        if not trades:
            continue
        pnls = np.array([t["pnl_ticks"] for t in trades])
        holds = np.array([t["hold_s"] for t in trades])
        mfe_caps = [t["mfe_capture"] for t in trades if t["mfe"] > 0]
        results["summary"][name] = {
            "n_trades": len(pnls),
            "total_ticks": float(pnls.sum()),
            "mean_per_trade": float(pnls.mean()),
            "sharpe": float(pnls.mean() / pnls.std() * np.sqrt(252 * 23)) if pnls.std() > 0 else 0,
            "pct_positive": float((pnls > 0).mean()),
            "avg_hold_s": float(holds.mean()),
            "hold_std_s": float(holds.std()),
            "total_usd": float(pnls.sum() * TICK_VALUE),
            "mfe_capture_mean": float(np.mean(mfe_caps)) if mfe_caps else 0,
            "mfe_capture_median": float(np.median(mfe_caps)) if mfe_caps else 0,
        }

    with open(out_dir / "exit_supervised_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_dir / 'exit_supervised_results.json'}", flush=True)
    print(f"Total time: {time.time()-t0:.0f}s ({(time.time()-t0)/60:.1f}min)", flush=True)


if __name__ == "__main__":
    main()
