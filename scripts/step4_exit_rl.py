#!/usr/bin/env python3
"""
Step 4: RL Exit Agent — learns WHEN to close an already-open trade.

Entry is solved: LGBM score crosses threshold → enter.
Exit is the problem: 4.7% MFE capture → 10-15% is 2-3x improvement.

Architecture:
  ENTRY: LGBM confidence > threshold (per-fold, from proper walk-forward)
  EXIT AGENT: runs every 30s while in trade, binary HOLD or EXIT
  State: ~80 dims (unrealized PnL trajectory + Mamba hidden + market context)
  Reward: realized PnL at exit (sparse)

Methodology (CLEAN):
  - LGBM trained on TRAIN only (16 days, NOT train+val)
  - Threshold calibrated on VAL (4 days, genuinely OOS)
  - confidence = |score - 0.5|, matching backtest_proper.py
  - Offline trajectories collected on TRAIN+VAL under mixed behavior policies
  - Cal-QL trained on offline data
  - Evaluated on TEST (5 days) with IDENTICAL entries to Fix5m baseline
  - Print + verify threshold per fold matches honest backtest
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
import copy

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

# Threshold candidates (matching backtest_proper.py exactly)
THRESH_CANDIDATES = [0.05, 0.07, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]

# Base data is 100ms (10 Hz). Key strides:
DECISION_STRIDE = 100   # 10s for LGBM entry decisions
MAMBA_SEQ_STRIDE = 10   # 1s for Mamba input
MAMBA_SEQ_LEN = 300     # 300 bars at 1s = 5 minutes of context

# RL exit agent config
EXIT_DECISION_BARS = 300  # 30s in base 100ms bars (300 * 0.1s = 30s)
MAX_HOLD_S = 1200         # 20 minutes in seconds
MAX_HOLD_STEPS = MAX_HOLD_S // 30  # 40 decision steps
MIN_HOLD_STEPS = 2        # 1 minute minimum (2 * 30s)
COST_TICKS = 2            # round-trip cost

# RL hyperparameters (DQN — no CQL conservatism)
GAMMA = 0.95            # Strong time preference (0.95^40=0.13)
TAU = 0.005
CQL_ALPHA = 0.0         # NO CQL penalty — CQL was suppressing EXIT at early steps
CQL_TEMP = 1.0
BATCH_SIZE_RL = 4096
LR_ACTOR = 3e-4
LR_CRITIC = 3e-4
RL_EPOCHS = 60
HOLD_COST = 0.01        # Per-step holding cost (normalized) → ~0.84 ticks/step

# Mamba config
D_MODEL = 64
D_STATE = 16
N_LAYERS = 2

# Daily limits (matching backtest_proper.py)
DAILY_LOSS_LIMIT = 600
MAX_TRADES_PER_DAY = 50

# ============================================================================
# State: ~80 dims
# ============================================================================
# [0]       unrealized_pnl (normalized)
# [1]       pnl_velocity (Δpnl over last 60s = 2 steps)
# [2]       pnl_acceleration (ΔΔpnl)
# [3]       time_in_trade (normalized by MAX_HOLD_STEPS)
# [4]       current_lgbm_score (raw, centered at 0.5)
# [5:69]    mamba_hidden (64-dim)
# [69]      vol_ratio (realized_vol_now / vol_at_entry, clipped)
# [70]      ofi_with_trade (l1_ofi * direction, normalized)
# [71]      spread_now (normalized)
# [72]      time_of_day (fraction of trading session)
# [73]      direction (+1 or -1)
# [74]      mfe_so_far (normalized)
# [75]      mae_so_far (normalized)
# [76]      entry_confidence (|score - 0.5|, how strong was the entry signal)
STATE_DIM = 77


def build_exit_state(unrealized_pnl, pnl_prev, pnl_prev2,
                     step, lgbm_score_now, mamba_hidden,
                     vol_now, vol_entry, ofi_now, spread_now,
                     time_frac, direction, mfe, mae,
                     entry_confidence, pnl_std=84.0):
    """Construct exit agent state vector."""
    s = np.zeros(STATE_DIM, dtype=np.float32)
    s[0] = unrealized_pnl / max(pnl_std, 1.0)
    # Velocity: change over last 60s (2 steps of 30s)
    s[1] = (unrealized_pnl - pnl_prev2) / max(pnl_std, 1.0)
    # Acceleration: change in velocity
    vel_now = unrealized_pnl - pnl_prev
    vel_prev = pnl_prev - pnl_prev2
    s[2] = (vel_now - vel_prev) / max(pnl_std, 1.0)
    s[3] = step / MAX_HOLD_STEPS
    s[4] = lgbm_score_now - 0.5  # center at 0
    s[5:69] = mamba_hidden
    s[69] = min(max(vol_now / max(vol_entry, 1e-8), 0.1), 10.0) - 1.0  # ratio centered at 0
    s[70] = ofi_now * direction  # positive = OFI with trade
    s[71] = spread_now
    s[72] = time_frac
    s[73] = direction
    s[74] = mfe / max(pnl_std, 1.0)
    s[75] = mae / max(pnl_std, 1.0)
    s[76] = entry_confidence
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
# Cal-QL Networks (same as before, but cleaner)
# ============================================================================

class QNetwork(nn.Module):
    def __init__(self, state_dim, hidden=256):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2),
        )
        self.q2 = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, state):
        return self.q1(state), self.q2(state)


class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def get_action_probs(self, state):
        logits = self.net(state)
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        return probs, log_probs


class CalQLTrainer:
    def __init__(self):
        self.q_net = QNetwork(STATE_DIM).to(DEVICE)
        self.q_target = copy.deepcopy(self.q_net)
        self.policy = PolicyNetwork(STATE_DIM).to(DEVICE)

        self.q_optimizer = torch.optim.Adam(self.q_net.parameters(), lr=LR_CRITIC)
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=LR_ACTOR)

        self.target_entropy = -0.5 * np.log(0.5)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=DEVICE)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=LR_ACTOR)

    def train_step(self, states, actions, rewards, next_states, dones):
        q1, q2 = self.q_net(states)
        q1_a = q1.gather(1, actions.unsqueeze(1)).squeeze(1)
        q2_a = q2.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_probs, next_log_probs = self.policy.get_action_probs(next_states)
            next_q1, next_q2 = self.q_target(next_states)
            next_q = torch.min(next_q1, next_q2)
            alpha = self.log_alpha.exp().detach()
            next_v = (next_probs * (next_q - alpha * next_log_probs)).sum(-1)
            target_q = rewards + GAMMA * (1 - dones) * next_v

        # CQL penalty
        cql_lse_q1 = torch.logsumexp(q1 / CQL_TEMP, dim=1) * CQL_TEMP
        cql_lse_q2 = torch.logsumexp(q2 / CQL_TEMP, dim=1) * CQL_TEMP
        cql_pen_q1 = torch.clamp(cql_lse_q1 - q1_a, min=0.0)  # Cal-QL
        cql_pen_q2 = torch.clamp(cql_lse_q2 - q2_a, min=0.0)

        td1 = F.mse_loss(q1_a, target_q)
        td2 = F.mse_loss(q2_a, target_q)
        q_loss = (td1 + td2) / 2 + CQL_ALPHA * (cql_pen_q1.mean() + cql_pen_q2.mean()) / 2

        self.q_optimizer.zero_grad()
        q_loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
        self.q_optimizer.step()

        # Policy
        probs, log_probs = self.policy.get_action_probs(states)
        with torch.no_grad():
            q1_pi, q2_pi = self.q_net(states)
            q_pi = torch.min(q1_pi, q2_pi)
        alpha = self.log_alpha.exp()
        policy_loss = (probs * (alpha * log_probs - q_pi)).sum(-1).mean()

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        # Entropy temperature
        entropy = -(probs.detach() * log_probs.detach()).sum(-1).mean()
        alpha_loss = -self.log_alpha * (entropy - self.target_entropy).detach()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # Target soft update
        for p, pt in zip(self.q_net.parameters(), self.q_target.parameters()):
            pt.data.copy_(TAU * p.data + (1 - TAU) * pt.data)

        return q_loss.item(), policy_loss.item(), alpha.item(), entropy.item(), \
               (cql_pen_q1.mean() + cql_pen_q2.mean()).item() / 2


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


def calibrate_threshold_5min(lgbm_model, cache, val_days):
    """Calibrate entry threshold on val days using 5min fixed exit.

    Matches backtest_proper.py: confidence = |score - 0.5|, simulate
    full day with single position + circuit breaker, maximize daily Sharpe.
    """
    horizon_bars = 5 * 600  # 5min in 100ms bars

    best_sharpe = -999.0
    best_thresh = 0.15

    for thresh in THRESH_CANDIDATES:
        daily_pnls = []
        for d in val_days:
            if d not in cache:
                continue
            mid = cache[d]["mid"]
            scores = lgbm_model.predict(cache[d]["X_lgbm"])
            n_bars = len(mid)

            trades_pnl = 0.0
            pos_exit = 0
            cum = 0.0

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

    Matches backtest_proper.py: single position, daily circuit breaker.
    Uses 5min horizon for position blocking (same trade set as Fix5m baseline).
    """
    n_bars = len(mid)
    horizon_5min = 5 * 600
    entries = []
    pos_exit = 0
    cum_pnl = 0.0

    for i, score in enumerate(scores):
        bar = i * DECISION_STRIDE
        if bar >= n_bars - MAX_HOLD_S * 10:  # need room for full 20min hold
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
        # This ensures identical entry set between RL and Fix5m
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
# Offline trajectory collection (for Cal-QL training)
# ============================================================================

def collect_exit_trajectories(entries, mid, lgbm_scores_10s, mamba_hiddens_30s,
                              vol_30s, ofi_30s, spread_30s, n_1s, direction_map,
                              pnl_std=84.0):
    """Build offline (s, a, r, s', done) transitions for exit agent.

    For each entry, simulates the trade under multiple behavior policies.
    30s decision resolution. Returns lists of numpy arrays.
    """
    all_states = []
    all_actions = []
    all_rewards = []
    all_next_states = []
    all_dones = []

    # Behavior policies: fixed exits + profit/stop + RANDOM exits
    # Random policies ensure EXIT is seen at ALL steps, preventing CQL from
    # treating EXIT as OOD at early steps.
    policies = [
        ("fix3m", 6),      # exit at step 6 = 3min
        ("fix5m", 10),     # exit at step 10 = 5min
        ("fix7m", 14),     # exit at step 14 = 7min
        ("fix10m", 20),    # exit at step 20 = 10min
        ("fix14m", 28),    # exit at step 28 = 14min
        ("fix20m", 40),    # exit at step 40 = 20min (max)
        ("profit10", -1),  # exit at +10 ticks after 1min
        ("stop15", -2),    # exit at -15 ticks
        ("rand20", -3),    # random exit with P(EXIT)=0.20 each step
        ("rand35", -4),    # random exit with P(EXIT)=0.35 each step
        ("rand50", -5),    # random exit with P(EXIT)=0.50 each step
    ]
    rng = np.random.RandomState(42)

    for score_idx, entry_bar, direction, confidence in entries:
        entry_price = mid[entry_bar]
        # Compute vol at entry from nearby bars
        vol_at_entry = vol_30s[min(entry_bar // EXIT_DECISION_BARS, len(vol_30s) - 1)]

        for policy_name, policy_param in policies:
            pnl_history = [0.0, 0.0, 0.0]  # track last 3 steps for velocity/acceleration

            for step in range(MAX_HOLD_STEPS):
                # Current time in base bars
                cur_bar = entry_bar + step * EXIT_DECISION_BARS
                if cur_bar >= len(mid):
                    break

                cur_price = mid[cur_bar]
                raw_pnl = direction * (cur_price - entry_price) / TICK_SIZE
                mfe = max(max(pnl_history), raw_pnl)
                mae = min(min(pnl_history), raw_pnl)

                # State components at 30s resolution
                step_30s = min(entry_bar // EXIT_DECISION_BARS + step,
                               len(mamba_hiddens_30s) - 1)

                # LGBM score at nearest 10s bar
                lgbm_10s_idx = min(cur_bar // DECISION_STRIDE, len(lgbm_scores_10s) - 1)
                lgbm_score_now = lgbm_scores_10s[lgbm_10s_idx]

                state = build_exit_state(
                    unrealized_pnl=raw_pnl,
                    pnl_prev=pnl_history[-1] if len(pnl_history) > 0 else 0.0,
                    pnl_prev2=pnl_history[-2] if len(pnl_history) > 1 else 0.0,
                    step=step,
                    lgbm_score_now=lgbm_score_now,
                    mamba_hidden=mamba_hiddens_30s[step_30s],
                    vol_now=vol_30s[min(step_30s, len(vol_30s) - 1)],
                    vol_entry=vol_at_entry,
                    ofi_now=ofi_30s[min(step_30s, len(ofi_30s) - 1)],
                    spread_now=spread_30s[min(step_30s, len(spread_30s) - 1)],
                    time_frac=cur_bar / len(mid),
                    direction=direction,
                    mfe=mfe, mae=mae,
                    entry_confidence=confidence,
                    pnl_std=pnl_std,
                )

                # Determine action under behavior policy
                if policy_name.startswith("fix"):
                    action = 1 if step >= policy_param else 0
                elif policy_name == "profit10":
                    action = 1 if (step >= MIN_HOLD_STEPS and raw_pnl >= 10) else 0
                    if step >= 28:  # 14min max for this policy
                        action = 1
                elif policy_name == "stop15":
                    action = 1 if (step >= MIN_HOLD_STEPS and raw_pnl <= -15) else 0
                    if step >= 20:  # 10min max for this policy
                        action = 1
                elif policy_name == "rand20":
                    action = 1 if (step >= MIN_HOLD_STEPS and rng.random() < 0.20) else 0
                elif policy_name == "rand35":
                    action = 1 if (step >= MIN_HOLD_STEPS and rng.random() < 0.35) else 0
                elif policy_name == "rand50":
                    action = 1 if (step >= MIN_HOLD_STEPS and rng.random() < 0.50) else 0

                # Force exit at max hold
                if step >= MAX_HOLD_STEPS - 1:
                    action = 1

                # Force hold during minimum hold
                if step < MIN_HOLD_STEPS:
                    action = 0

                if action == 1 or step >= MAX_HOLD_STEPS - 1:
                    net_pnl = raw_pnl - COST_TICKS
                    reward = net_pnl / pnl_std
                    next_state = np.zeros(STATE_DIM, dtype=np.float32)
                    done = True
                else:
                    reward = -HOLD_COST  # per-step holding cost → urgency to exit
                    done = False
                    # Next state
                    next_bar = entry_bar + (step + 1) * EXIT_DECISION_BARS
                    if next_bar >= len(mid):
                        net_pnl = raw_pnl - COST_TICKS
                        reward = net_pnl / pnl_std
                        next_state = np.zeros(STATE_DIM, dtype=np.float32)
                        done = True
                    else:
                        next_price = mid[next_bar]
                        next_pnl = direction * (next_price - entry_price) / TICK_SIZE
                        next_mfe = max(mfe, next_pnl)
                        next_mae = min(mae, next_pnl)
                        next_step_30s = min(entry_bar // EXIT_DECISION_BARS + step + 1,
                                            len(mamba_hiddens_30s) - 1)
                        next_lgbm_idx = min(next_bar // DECISION_STRIDE,
                                            len(lgbm_scores_10s) - 1)
                        next_state = build_exit_state(
                            unrealized_pnl=next_pnl,
                            pnl_prev=raw_pnl,
                            pnl_prev2=pnl_history[-1] if pnl_history else 0.0,
                            step=step + 1,
                            lgbm_score_now=lgbm_scores_10s[next_lgbm_idx],
                            mamba_hidden=mamba_hiddens_30s[next_step_30s],
                            vol_now=vol_30s[min(next_step_30s, len(vol_30s) - 1)],
                            vol_entry=vol_at_entry,
                            ofi_now=ofi_30s[min(next_step_30s, len(ofi_30s) - 1)],
                            spread_now=spread_30s[min(next_step_30s, len(spread_30s) - 1)],
                            time_frac=next_bar / len(mid),
                            direction=direction,
                            mfe=next_mfe, mae=next_mae,
                            entry_confidence=confidence,
                            pnl_std=pnl_std,
                        )

                all_states.append(state)
                all_actions.append(action)
                all_rewards.append(reward)
                all_next_states.append(next_state)
                all_dones.append(float(done))

                pnl_history.append(raw_pnl)
                if len(pnl_history) > 3:
                    pnl_history.pop(0)

                if done:
                    break

    return all_states, all_actions, all_rewards, all_next_states, all_dones


# ============================================================================
# Evaluation
# ============================================================================

def evaluate_exit_policy(policy, entries, mid, lgbm_scores_10s,
                         mamba_hiddens_30s, vol_30s, ofi_30s, spread_30s,
                         pnl_std=84.0, q_net=None):
    """Evaluate RL exit policy on test day entries. Returns list of trade dicts."""
    trades = []
    policy.eval()
    if q_net is not None:
        q_net.eval()

    for score_idx, entry_bar, direction, confidence in entries:
        entry_price = mid[entry_bar]
        vol_at_entry = vol_30s[min(entry_bar // EXIT_DECISION_BARS, len(vol_30s) - 1)]
        pnl_history = [0.0, 0.0, 0.0]

        exit_step = MAX_HOLD_STEPS - 1
        exit_pnl = 0.0
        mfe_trade = 0.0

        for step in range(MAX_HOLD_STEPS):
            cur_bar = entry_bar + step * EXIT_DECISION_BARS
            if cur_bar >= len(mid):
                break

            cur_price = mid[cur_bar]
            raw_pnl = direction * (cur_price - entry_price) / TICK_SIZE
            mfe_trade = max(mfe_trade, raw_pnl)
            mae_trade = min(min(pnl_history), raw_pnl)

            step_30s = min(entry_bar // EXIT_DECISION_BARS + step,
                           len(mamba_hiddens_30s) - 1)
            lgbm_10s_idx = min(cur_bar // DECISION_STRIDE, len(lgbm_scores_10s) - 1)

            state = build_exit_state(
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

            if step < MIN_HOLD_STEPS:
                action = 0
            elif step >= MAX_HOLD_STEPS - 1:
                action = 1
            else:
                with torch.no_grad():
                    st = torch.from_numpy(state).unsqueeze(0).to(DEVICE)
                    if q_net is not None:
                        # Use Q-network directly for action selection (greedy)
                        q1, q2 = q_net(st)
                        q_min = torch.min(q1, q2)
                        action = q_min.argmax(dim=-1).item()
                    else:
                        probs, _ = policy.get_action_probs(st)
                        action = probs.argmax(dim=-1).item()

            pnl_history.append(raw_pnl)
            if len(pnl_history) > 3:
                pnl_history.pop(0)

            if action == 1:
                exit_step = step
                exit_pnl = raw_pnl - COST_TICKS
                break

        if exit_step == MAX_HOLD_STEPS - 1 and action != 1:
            # Hit max hold
            cur_bar = entry_bar + exit_step * EXIT_DECISION_BARS
            if cur_bar < len(mid):
                raw_pnl = direction * (mid[cur_bar] - entry_price) / TICK_SIZE
                exit_pnl = raw_pnl - COST_TICKS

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
    hold_bars = int(hold_s * 10)  # 100ms base
    trades = []

    for score_idx, entry_bar, direction, confidence in entries:
        exit_bar = entry_bar + hold_bars
        if exit_bar >= len(mid):
            exit_bar = len(mid) - 1
        entry_price = mid[entry_bar]
        exit_price = mid[exit_bar]
        raw_pnl = direction * (exit_price - entry_price) / TICK_SIZE
        net_pnl = raw_pnl - COST_TICKS

        # MFE over hold period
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
        from step3_mamba_vs_lgbm import make_sequences
        seqs, tgts = make_sequences(data_dict, MAMBA_SEQ_LEN, MAMBA_SEQ_STRIDE, 10)

        # Market microstructure at 30s resolution for exit state
        mid = data_dict["mid"]
        n_30s = len(mid) // EXIT_DECISION_BARS + 1

        # Realized vol at 30s resolution (std of returns over last 60s window)
        vol_30s = np.zeros(n_30s, dtype=np.float32)
        ofi_30s = np.zeros(n_30s, dtype=np.float32)
        spread_30s = np.zeros(n_30s, dtype=np.float32)

        l1 = data_dict["l1_features"]
        # OFI is feature index 1 (l1_ofi), spread is index 6 (spread_ticks)
        ofi_full = l1[:, 1] if l1.shape[1] > 1 else np.zeros(len(l1))
        spread_full = l1[:, 6] if l1.shape[1] > 6 else np.ones(len(l1))

        for j in range(n_30s):
            bar_start = max(0, j * EXIT_DECISION_BARS - 600)  # 60s lookback
            bar_end = j * EXIT_DECISION_BARS
            if bar_end > len(mid) - 1:
                break
            seg = mid[bar_start:bar_end + 1]
            if len(seg) > 1:
                rets = np.diff(seg) / TICK_SIZE
                vol_30s[j] = rets.std() if len(rets) > 0 else 0
            ofi_30s[j] = ofi_full[min(bar_end, len(ofi_full) - 1)]
            spread_30s[j] = spread_full[min(bar_end, len(spread_full) - 1)]

        # Normalize OFI and spread
        ofi_std = max(np.std(ofi_30s[ofi_30s != 0]), 1e-6)
        ofi_30s = ofi_30s / ofi_std
        spread_mean = max(np.mean(spread_30s[spread_30s > 0]), 1e-6)
        spread_30s = spread_30s / spread_mean - 1.0  # centered at 0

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

    all_rl_trades = []
    all_fix5_trades = []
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

        # ---- Train LGBM on TRAIN ONLY ----
        dk = "direction_5min"
        Xs_tr, ys_tr = [], []
        for d in train_days:  # TRAIN ONLY — not val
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

        # ---- Calibrate threshold on VAL (OOS for LGBM) ----
        threshold = calibrate_threshold_5min(lgbm_model, cache, val_days)
        ref = ref_thresholds[fold] if fold < len(ref_thresholds) else "?"
        match = "OK" if abs(threshold - ref) < 0.01 else "MISMATCH"
        print(f"    Threshold: {threshold:.2f} (ref={ref}, {match})", flush=True)

        # ---- Train Mamba ----
        train_seqs_all = [cache[d]["seqs"] for d in train_days
                          if d in cache and len(cache[d]["seqs"]) > 0]
        if train_seqs_all:
            all_train = np.concatenate(train_seqs_all)
            feat_mean = all_train.reshape(-1, n_features).mean(axis=0)
            feat_std = all_train.reshape(-1, n_features).std(axis=0)
            feat_std[feat_std < 1e-6] = 1.0
        else:
            feat_mean = np.zeros(n_features)
            feat_std = np.ones(n_features)

        mamba_model = train_mamba_for_fold(
            train_days, val_days, cache, n_features, feat_mean, feat_std)
        if mamba_model is None:
            print("    Mamba failed, skipping fold", flush=True)
            i += test_size
            fold += 1
            continue
        print("    Mamba trained", flush=True)

        # ---- Pre-compute Mamba hidden states at 30s resolution for train+val+test ----
        def compute_mamba_hiddens_30s(day_str):
            """Compute Mamba hidden states at 30s resolution for one day."""
            e = cache[day_str]
            mid = e["mid"]
            n_30s = len(mid) // EXIT_DECISION_BARS + 1
            hiddens = np.zeros((n_30s, D_MODEL), dtype=np.float32)

            # Get 1s features
            l1 = np.load(PROCESSED_DIR / f"{day_str}.npz", allow_pickle=True)
            data_dict_tmp = dict(l1)
            l1f = data_dict_tmp["l1_features"]
            mbo = data_dict_tmp.get("mbo_features")
            n_raw = min(len(l1f), len(mbo)) if mbo is not None else len(l1f)
            if mbo is not None:
                X_1s_base = np.hstack([l1f[:n_raw], mbo[:n_raw]])[::MAMBA_SEQ_STRIDE]
            else:
                X_1s_base = l1f[:n_raw][::MAMBA_SEQ_STRIDE]
            X_1s_base = np.nan_to_num(X_1s_base, nan=0.0).astype(np.float32)
            X_1s_derived, _ = compute_all_derived(data_dict_tmp, stride=MAMBA_SEQ_STRIDE)
            n_1s = min(len(X_1s_base), len(X_1s_derived))
            X_1s = np.hstack([X_1s_base[:n_1s], X_1s_derived[:n_1s]])
            del data_dict_tmp

            mamba_model.eval()
            batch_seqs, batch_indices = [], []

            for j in range(n_30s):
                # 30s bar j corresponds to base bar j * EXIT_DECISION_BARS
                # In 1s bars: j * (EXIT_DECISION_BARS // MAMBA_SEQ_STRIDE) = j * 30
                bar_1s = j * (EXIT_DECISION_BARS // MAMBA_SEQ_STRIDE)
                start_1s = bar_1s - MAMBA_SEQ_LEN + 1
                if start_1s < 0 or bar_1s >= n_1s:
                    continue
                seq = X_1s[start_1s:bar_1s + 1]
                if len(seq) != MAMBA_SEQ_LEN:
                    continue
                normed = ((seq - feat_mean) / feat_std).astype(np.float32)
                batch_seqs.append(normed)
                batch_indices.append(j)

                if len(batch_seqs) >= 512 or j == n_30s - 1:
                    if batch_seqs:
                        X_batch = torch.from_numpy(np.stack(batch_seqs)).to(DEVICE)
                        with torch.no_grad(), autocast('cuda', dtype=torch.bfloat16):
                            h = mamba_model.get_hidden(X_batch).float().cpu().numpy()
                        for k, idx in enumerate(batch_indices):
                            hiddens[idx] = h[k]
                        batch_seqs, batch_indices = [], []

            return hiddens

        # ---- Collect offline trajectories from TRAIN+VAL days ----
        all_states_buf = []
        all_actions_buf = []
        all_rewards_buf = []
        all_nexts_buf = []
        all_dones_buf = []

        for d in train_days + val_days:
            if d not in cache:
                continue
            e = cache[d]
            scores = lgbm_model.predict(e["X_lgbm"])
            entries = find_entries_for_day(scores, e["mid"], threshold)
            if not entries:
                continue

            mamba_h = compute_mamba_hiddens_30s(d)

            s, a, r, ns, dn = collect_exit_trajectories(
                entries, e["mid"], scores, mamba_h,
                e["vol_30s"], e["ofi_30s"], e["spread_30s"],
                len(e["mid"]), None, pnl_std=84.0,
            )
            all_states_buf.extend(s)
            all_actions_buf.extend(a)
            all_rewards_buf.extend(r)
            all_nexts_buf.extend(ns)
            all_dones_buf.extend(dn)

        n_transitions = len(all_states_buf)
        if n_transitions < 1000:
            print(f"    Too few transitions ({n_transitions}), skipping", flush=True)
            i += test_size
            fold += 1
            continue

        # Convert to tensors
        states_t = torch.from_numpy(np.stack(all_states_buf)).to(DEVICE)
        actions_t = torch.tensor(all_actions_buf, dtype=torch.long, device=DEVICE)
        rewards_t = torch.tensor(all_rewards_buf, dtype=torch.float32, device=DEVICE)
        nexts_t = torch.from_numpy(np.stack(all_nexts_buf)).to(DEVICE)
        dones_t = torch.tensor(all_dones_buf, dtype=torch.float32, device=DEVICE)

        n_episodes = int(dones_t.sum().item())
        avg_steps = n_transitions / max(n_episodes, 1)
        # Show EXIT action frequency by step bucket (from tensors)
        steps_col = (states_t[:, 3] * MAX_HOLD_STEPS).round().long().cpu()
        actions_col = actions_t.cpu()
        exit_pcts = []
        for s in range(min(10, MAX_HOLD_STEPS)):
            mask = steps_col == s
            if mask.sum() > 0:
                pct = actions_col[mask].float().mean().item()
                exit_pcts.append(f"s{s}:{pct:.0%}")
        print(f"    Buffer: {n_transitions:,} transitions, "
              f"{n_episodes} episodes, {avg_steps:.0f} avg steps", flush=True)
        print(f"    EXIT freq: {' '.join(exit_pcts)}", flush=True)

        # Free buffer lists
        del all_states_buf, all_actions_buf, all_rewards_buf, all_nexts_buf, all_dones_buf

        # ---- Train Cal-QL ----
        trainer = CalQLTrainer()
        steps_per_epoch = max(1, n_transitions // BATCH_SIZE_RL)

        for epoch in range(RL_EPOCHS):
            metrics = [0.0] * 5
            for _ in range(steps_per_epoch):
                idx = torch.randint(0, n_transitions, (BATCH_SIZE_RL,), device=DEVICE)
                m = trainer.train_step(
                    states_t[idx], actions_t[idx], rewards_t[idx],
                    nexts_t[idx], dones_t[idx])
                for k in range(5):
                    metrics[k] += m[k]

            if (epoch + 1) % 25 == 0:
                n = steps_per_epoch
                print(f"    Epoch {epoch+1}: Q={metrics[0]/n:.4f} "
                      f"P={metrics[1]/n:.4f} α={metrics[2]/n:.3f} "
                      f"H={metrics[3]/n:.3f} CQL={metrics[4]/n:.3f}", flush=True)

        # Diagnostic: Q-values at different steps
        with torch.no_grad():
            # Sample states at steps 2, 10, 20, 35
            for diag_step in [2, 10, 20, 35]:
                mask = (states_t[:, 3] * MAX_HOLD_STEPS).round() == diag_step
                if mask.sum() < 10:
                    continue
                sample = states_t[mask][:100]
                q1, q2 = trainer.q_net(sample)
                q = torch.min(q1, q2)
                q_hold = q[:, 0].mean().item()
                q_exit = q[:, 1].mean().item()
                pct_exit = (q[:, 1] > q[:, 0]).float().mean().item()
                print(f"    Q@s{diag_step}: HOLD={q_hold:.4f} EXIT={q_exit:.4f} "
                      f"exit_better={pct_exit:.0%}", flush=True)

        del states_t, actions_t, rewards_t, nexts_t, dones_t
        torch.cuda.empty_cache()

        # ---- Evaluate on TEST days ----
        fold_rl_trades = []
        fold_fix5_trades = []

        for d in test_days:
            if d not in cache:
                continue
            e = cache[d]
            scores = lgbm_model.predict(e["X_lgbm"])
            entries = find_entries_for_day(scores, e["mid"], threshold)

            if not entries:
                continue

            mamba_h = compute_mamba_hiddens_30s(d)

            # RL exit
            rl_trades = evaluate_exit_policy(
                trainer.policy, entries, e["mid"], scores, mamba_h,
                e["vol_30s"], e["ofi_30s"], e["spread_30s"],
                q_net=trainer.q_net,
            )
            fold_rl_trades.extend(rl_trades)

            # Fixed 5min exit (IDENTICAL entries)
            fix5_trades = evaluate_fixed_exit(entries, e["mid"], 300)
            fold_fix5_trades.extend(fix5_trades)

        all_rl_trades.extend(fold_rl_trades)
        all_fix5_trades.extend(fold_fix5_trades)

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

        print(fmt(fold_rl_trades, "RL"), flush=True)
        # Hold time distribution diagnostic
        if fold_rl_trades:
            rl_holds = [t["hold_s"] for t in fold_rl_trades]
            hold_buckets = {}
            for h in rl_holds:
                bucket = f"{h//60:.0f}m"
                hold_buckets[bucket] = hold_buckets.get(bucket, 0) + 1
            top_buckets = sorted(hold_buckets.items(), key=lambda x: -x[1])[:6]
            dist_str = " ".join(f"{b}:{n}" for b, n in top_buckets)
            print(f"    RL holds: {dist_str}", flush=True)
        print(fmt(fold_fix5_trades, "Fix5m"), flush=True)

        fold_results.append({
            "fold": fold,
            "test": f"{test_days[0]}..{test_days[-1]}",
            "threshold": threshold,
            "ref_threshold": ref,
            "rl_n": len(fold_rl_trades),
            "rl_pnl": sum(t["pnl_ticks"] for t in fold_rl_trades),
            "fix5_n": len(fold_fix5_trades),
            "fix5_pnl": sum(t["pnl_ticks"] for t in fold_fix5_trades),
        })

        print(f"    Fold time: {time.time()-fold_t0:.0f}s", flush=True)

        i += test_size
        fold += 1
        torch.cuda.empty_cache()

    # ========================================================================
    # Summary
    # ========================================================================
    print(f"\n{'='*70}", flush=True)
    print("  STEP 4: RL EXIT AGENT RESULTS (clean walk-forward)", flush=True)
    print(f"{'='*70}", flush=True)

    for name, trades in [("RL Exit", all_rl_trades), ("Fix 5min", all_fix5_trades)]:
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

    # Hold time distribution for RL
    if all_rl_trades:
        holds = np.array([t["hold_s"] for t in all_rl_trades])
        print("\n  RL hold time distribution:", flush=True)
        for bucket in [60, 120, 180, 300, 420, 600, 900, 1200]:
            pct = (holds <= bucket).mean()
            print(f"    <= {bucket//60}min: {pct:.1%}", flush=True)
            if pct > 0.99:
                break

    # Gate decision
    rl_pnl = sum(t["pnl_ticks"] for t in all_rl_trades) if all_rl_trades else 0
    f5_pnl = sum(t["pnl_ticks"] for t in all_fix5_trades) if all_fix5_trades else 0

    print(f"\n{'='*70}", flush=True)
    print("  GATE 4 DECISION", flush=True)
    print(f"{'='*70}", flush=True)
    improvement = rl_pnl - f5_pnl
    if f5_pnl != 0:
        pct_improve = improvement / abs(f5_pnl) * 100
    else:
        pct_improve = 0
    print(f"  RL: {rl_pnl:+.0f} ticks vs Fix5m: {f5_pnl:+.0f} ticks "
          f"(delta: {improvement:+.0f}, {pct_improve:+.0f}%)", flush=True)

    if improvement > 0:
        print("  >>> PROCEED — RL exit beats fixed 5min", flush=True)
    else:
        print("  >>> NO IMPROVEMENT — RL exit does not beat fixed 5min", flush=True)

    # Save
    out_dir = Path("nq_ts_rl_work/results/rl")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "step4_exit_rl_results.json", "w") as f:
        json.dump({
            "fold_results": fold_results,
            "rl_total_pnl": float(rl_pnl),
            "fix5_total_pnl": float(f5_pnl),
            "n_rl_trades": len(all_rl_trades),
            "n_fix5_trades": len(all_fix5_trades),
        }, f, indent=2)
    print(f"\nSaved to {out_dir}", flush=True)
    print(f"Total time: {time.time()-t0:.0f}s ({(time.time()-t0)/60:.1f}min)", flush=True)


if __name__ == "__main__":
    main()
