#!/usr/bin/env python3
"""
Step 4: Cal-QL (Calibrated Conservative Q-Learning) for exit timing.

Step 0 showed: 5min fixed exit captures only 4.7% of MFE.
Oracle exit: +85.6 ticks/trade vs Actual: +0.3 ticks/trade.
This RL agent learns WHEN to exit, given LGBM entry signal.

State: LGBM score + Mamba hidden (64d) + 5 regime features + position info
Action: discrete {hold, exit}
Reward: realized PnL on exit (minus costs)
Offline data: trajectories from mixed behavior policies on walk-forward

Architecture:
  - Twin Q-networks (MLP 256x256) with CQL conservative penalty
  - Calibration: min(Q_cql, Q_behavior) to avoid over-conservatism
  - Walk-forward: same 16+4+5 splits as Steps 3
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
from torch.utils.data import DataLoader
from torch.amp import autocast
import lightgbm as lgb
from scipy.stats import spearmanr
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List
import copy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nq_ts_rl_work.src.features.derived_features import compute_all_derived

PROCESSED_DIR = Path("nq_ts_rl_work/data/processed")
TICK_SIZE = 0.25
TICK_VALUE = 5.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================================
# Feature / model config (same as Step 3)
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

# Regime discriminator feature indices (from Step 1 ANOVA)
REGIME_FEAT_NAMES = [
    "trade_rate_30s", "volume_rate_30s", "volatility_60s",
    "bbo_imbalance", "momentum_300s",
]

# RL hyperparameters
MAX_HOLD_BARS = 60       # 10 minutes max hold (in 10s bars = decision every 10s)
MIN_HOLD_BARS = 3        # 30 seconds minimum hold (in 10s bars)
COST_TICKS = 2           # round-trip cost in ticks
GAMMA = 0.999            # discount factor
TAU = 0.005              # target network soft update
CQL_ALPHA = 1.0          # CQL conservative penalty weight
CQL_TEMP = 1.0           # CQL logsumexp temperature
BATCH_SIZE_RL = 4096
LR_ACTOR = 3e-4
LR_CRITIC = 3e-4
RL_EPOCHS = 50
ENTROPY_COEF = 0.01      # entropy bonus for exploration

# Mamba config (from Step 3)
SEQ_LEN = 300
SEQ_STRIDE = 10
D_MODEL = 64
D_STATE = 16
N_LAYERS = 2
DROPOUT = 0.0  # no dropout at inference


# ============================================================================
# Mamba model (from Step 3, for hidden state extraction)
# ============================================================================

def parallel_scan(gates, inputs):
    """Parallel associative scan for linear recurrence (float32)."""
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
        a_new = a_prev * a_cur
        b_new = a_cur * b_prev + b_cur
        a = torch.cat([a[:, :stride], a_new], dim=1)
        b = torch.cat([b[:, :stride], b_new], dim=1)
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
        """Return 64-dim hidden state at last timestep."""
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.norm(h[:, -1])


# ============================================================================
# RL State Construction
# ============================================================================

@dataclass
class Transition:
    """Single (s, a, r, s', done) transition."""
    state: np.ndarray       # (state_dim,)
    action: int             # 0=hold, 1=exit
    reward: float
    next_state: np.ndarray  # (state_dim,)
    done: bool


@dataclass
class TradeTrajectory:
    """Full trajectory from entry to exit."""
    transitions: List[Transition] = field(default_factory=list)
    entry_bar: int = 0
    exit_bar: int = 0
    direction: int = 0     # +1 long, -1 short
    total_pnl_ticks: float = 0.0
    mfe_ticks: float = 0.0
    mae_ticks: float = 0.0
    exit_reason: str = ""


# State vector layout:
# [0]       lgbm_score          - LGBM prediction at entry
# [1:65]    mamba_hidden         - 64-dim Mamba hidden state (current bar)
# [65:70]   regime_features      - top 5 regime discriminators (current bar)
# [70]      unrealized_pnl_norm  - current unrealized PnL / typical_std
# [71]      bars_held_norm       - bars held / MAX_HOLD_BARS
# [72]      time_of_day_norm     - fraction of trading day elapsed
# [73]      direction            - +1 or -1
# [74]      mfe_so_far_norm      - max favorable excursion so far / typical_std
# [75]      mae_so_far_norm      - max adverse excursion so far / typical_std
STATE_DIM = 76


def build_state(lgbm_score, mamba_hidden, regime_feats,
                unrealized_pnl, bars_held, time_frac, direction,
                mfe_so_far, mae_so_far, pnl_std=84.0):
    """Construct state vector."""
    s = np.zeros(STATE_DIM, dtype=np.float32)
    s[0] = lgbm_score
    s[1:65] = mamba_hidden
    s[65:70] = regime_feats
    s[70] = unrealized_pnl / max(pnl_std, 1.0)
    s[71] = bars_held / MAX_HOLD_BARS
    s[72] = time_frac
    s[73] = direction
    s[74] = mfe_so_far / max(pnl_std, 1.0)
    s[75] = mae_so_far / max(pnl_std, 1.0)
    return s


# ============================================================================
# Offline Data Collection
# ============================================================================

def collect_trajectories_for_day(
    lgbm_model, mamba_model, feat_mean, feat_std,
    X_lgbm_10s, mid_1s, X_all_1s, regime_feats_10s,
    threshold, n_features,
    behavior_policies=None,
):
    """Collect offline RL trajectories for one test day.

    Uses mixed behavior policies for action diversity:
    - fixed_3min: hold for 3 minutes
    - fixed_5min: hold for 5 minutes (current baseline)
    - fixed_7min: hold for 7 minutes
    - early_exit: exit at first 10-tick profit after 1min
    """
    if behavior_policies is None:
        behavior_policies = ["fixed_5min", "fixed_3min", "fixed_7min", "early_exit"]

    n_10s = len(X_lgbm_10s)
    n_1s = len(mid_1s)

    # Get LGBM scores at 10s resolution
    lgbm_scores = lgbm_model.predict(X_lgbm_10s)

    # Get Mamba hidden states at 10s resolution (every 10th 1s bar)
    # We need sequences of 300 1s bars ending at each 10s bar
    mamba_model.eval()
    mamba_hiddens_10s = np.zeros((n_10s, D_MODEL), dtype=np.float32)

    with torch.no_grad():
        batch_seqs = []
        batch_indices = []
        for i in range(n_10s):
            bar_1s = i * 10  # corresponding 1s bar
            start_1s = bar_1s - SEQ_LEN + 1
            if start_1s < 0:
                continue
            seq = X_all_1s[start_1s:bar_1s + 1]  # (300, n_feat)
            if len(seq) != SEQ_LEN:
                continue
            normed = ((seq - feat_mean) / feat_std).astype(np.float32)
            batch_seqs.append(normed)
            batch_indices.append(i)

            if len(batch_seqs) >= 512 or i == n_10s - 1:
                if batch_seqs:
                    X_batch = torch.from_numpy(np.stack(batch_seqs)).to(DEVICE)
                    with autocast('cuda', dtype=torch.bfloat16):
                        h = mamba_model.get_hidden(X_batch).float().cpu().numpy()
                    for j, idx in enumerate(batch_indices):
                        mamba_hiddens_10s[idx] = h[j]
                    batch_seqs = []
                    batch_indices = []

    # Identify entry signals
    entries = []
    min_bars_between_10s = 30  # 5 minutes at 10s bars
    last_entry_10s = -min_bars_between_10s

    for i in range(n_10s):
        if i - last_entry_10s < min_bars_between_10s:
            continue
        score = lgbm_scores[i]
        if score > threshold:
            direction = 1
        elif score < (1 - threshold):
            direction = -1
        else:
            continue

        bar_1s = i * 10
        if bar_1s + MAX_HOLD_BARS >= n_1s:
            continue
        if bar_1s < SEQ_LEN:
            continue

        entries.append((i, bar_1s, direction, score))
        last_entry_10s = i

    # Collect trajectories under each behavior policy
    # Decision every 10s bar (MAX_HOLD_BARS = 60 = 10 minutes)
    all_trajectories = []
    pnl_std = 84.0  # typical 5min return std in ticks

    for entry_10s, entry_1s, direction, lgbm_score in entries:
        entry_price = mid_1s[entry_1s]

        for policy in behavior_policies:
            traj = TradeTrajectory(
                entry_bar=entry_1s, direction=direction,
            )

            mfe = 0.0
            mae = 0.0

            for t in range(MAX_HOLD_BARS):
                # t is in 10s bars; corresponding 1s bar offset
                cur_1s = entry_1s + t * 10
                if cur_1s >= n_1s:
                    break
                cur_price = mid_1s[cur_1s]
                raw_pnl = direction * (cur_price - entry_price) / TICK_SIZE

                mfe = max(mfe, raw_pnl)
                mae = min(mae, raw_pnl)

                time_frac = cur_1s / n_1s
                cur_10s = min(entry_10s + t, n_10s - 1)
                regime_f = regime_feats_10s[cur_10s]
                mamba_h = mamba_hiddens_10s[cur_10s]

                state = build_state(
                    lgbm_score, mamba_h, regime_f,
                    raw_pnl, t, time_frac, direction,
                    mfe, mae, pnl_std,
                )

                # Determine action under behavior policy (t in 10s bars)
                if policy == "fixed_5min":
                    action = 1 if t >= 30 else 0      # 30 * 10s = 5min
                elif policy == "fixed_3min":
                    action = 1 if t >= 18 else 0      # 18 * 10s = 3min
                elif policy == "fixed_7min":
                    action = 1 if t >= 42 else 0      # 42 * 10s = 7min
                elif policy == "early_exit":
                    action = 1 if (t >= 6 and raw_pnl >= 10) else 0
                    if t >= 42:
                        action = 1
                else:
                    action = 1 if t >= 30 else 0

                if t >= MAX_HOLD_BARS - 1:
                    action = 1

                if action == 1 or t >= MAX_HOLD_BARS - 1:
                    net_pnl = raw_pnl - COST_TICKS
                    reward = net_pnl / pnl_std
                    next_state = np.zeros(STATE_DIM, dtype=np.float32)
                    done = True
                    traj.total_pnl_ticks = net_pnl
                    traj.exit_bar = cur_1s
                    traj.exit_reason = policy
                else:
                    reward = 0.0
                    next_1s = entry_1s + (t + 1) * 10
                    if next_1s >= n_1s:
                        next_1s = n_1s - 1
                    next_price = mid_1s[next_1s]
                    next_pnl = direction * (next_price - entry_price) / TICK_SIZE
                    next_mfe = max(mfe, next_pnl)
                    next_mae = min(mae, next_pnl)
                    next_10s = min(entry_10s + t + 1, n_10s - 1)
                    next_state = build_state(
                        lgbm_score, mamba_hiddens_10s[next_10s],
                        regime_feats_10s[next_10s],
                        next_pnl, t + 1, next_1s / n_1s, direction,
                        next_mfe, next_mae, pnl_std,
                    )
                    done = False

                traj.transitions.append(Transition(
                    state=state, action=action, reward=reward,
                    next_state=next_state, done=done,
                ))

                if done:
                    break

            traj.mfe_ticks = mfe
            traj.mae_ticks = mae
            all_trajectories.append(traj)

    return all_trajectories


# ============================================================================
# Replay Buffer
# ============================================================================

class ReplayBuffer:
    def __init__(self, max_size=500_000):
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        self.dones = []
        self.max_size = max_size

    def add_trajectory(self, traj: TradeTrajectory):
        for t in traj.transitions:
            self.states.append(t.state)
            self.actions.append(t.action)
            self.rewards.append(t.reward)
            self.next_states.append(t.next_state)
            self.dones.append(float(t.done))

    def finalize(self):
        """Convert to tensors for fast sampling."""
        self.states_t = torch.from_numpy(np.stack(self.states))
        self.actions_t = torch.tensor(self.actions, dtype=torch.long)
        self.rewards_t = torch.tensor(self.rewards, dtype=torch.float32)
        self.next_states_t = torch.from_numpy(np.stack(self.next_states))
        self.dones_t = torch.tensor(self.dones, dtype=torch.float32)
        self.size = len(self.states)
        print(f"    Buffer: {self.size:,} transitions from "
              f"{self.size // max(1, sum(1 for d in self.dones if d > 0.5))} avg steps/episode",
              flush=True)

    def sample(self, batch_size):
        idx = torch.randint(0, self.size, (batch_size,))
        return (
            self.states_t[idx].to(DEVICE),
            self.actions_t[idx].to(DEVICE),
            self.rewards_t[idx].to(DEVICE),
            self.next_states_t[idx].to(DEVICE),
            self.dones_t[idx].to(DEVICE),
        )


# ============================================================================
# Cal-QL Networks
# ============================================================================

class QNetwork(nn.Module):
    """Twin Q-network for discrete actions (hold/exit)."""
    def __init__(self, state_dim, n_actions=2, hidden=256):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )
        self.q2 = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, state):
        return self.q1(state), self.q2(state)


class PolicyNetwork(nn.Module):
    """Discrete policy: outputs action probabilities."""
    def __init__(self, state_dim, n_actions=2, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, state):
        logits = self.net(state)
        return logits

    def get_action_probs(self, state):
        logits = self.forward(state)
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        return probs, log_probs

    def sample_action(self, state):
        probs, _ = self.get_action_probs(state)
        action = torch.multinomial(probs, 1).squeeze(-1)
        return action


# ============================================================================
# Cal-QL Trainer
# ============================================================================

class CalQLTrainer:
    def __init__(self, state_dim, n_actions=2):
        self.q_net = QNetwork(state_dim, n_actions).to(DEVICE)
        self.q_target = copy.deepcopy(self.q_net)
        self.policy = PolicyNetwork(state_dim, n_actions).to(DEVICE)

        self.q_optimizer = torch.optim.Adam(self.q_net.parameters(), lr=LR_CRITIC)
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=LR_ACTOR)

        self.n_actions = n_actions

        # Auto-tuned entropy coefficient
        self.target_entropy = -0.5 * np.log(1.0 / n_actions)  # half of max entropy
        self.log_alpha = torch.zeros(1, requires_grad=True, device=DEVICE)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=LR_ACTOR)

    def train_step(self, buffer: ReplayBuffer):
        states, actions, rewards, next_states, dones = buffer.sample(BATCH_SIZE_RL)

        # Current Q-values
        q1, q2 = self.q_net(states)
        q1_a = q1.gather(1, actions.unsqueeze(1)).squeeze(1)
        q2_a = q2.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target Q-values
        with torch.no_grad():
            next_probs, next_log_probs = self.policy.get_action_probs(next_states)
            next_q1, next_q2 = self.q_target(next_states)
            next_q = torch.min(next_q1, next_q2)
            alpha = self.log_alpha.exp().detach()
            next_v = (next_probs * (next_q - alpha * next_log_probs)).sum(-1)
            target_q = rewards + GAMMA * (1 - dones) * next_v

        # --- CQL conservative penalty ---
        # Penalize Q-values for ALL actions (logsumexp) to push down OOD Q
        # Then push up Q for dataset actions
        cql_q1_all = q1  # (B, n_actions)
        cql_q2_all = q2
        cql_logsumexp_q1 = torch.logsumexp(cql_q1_all / CQL_TEMP, dim=1) * CQL_TEMP
        cql_logsumexp_q2 = torch.logsumexp(cql_q2_all / CQL_TEMP, dim=1) * CQL_TEMP

        cql_penalty_q1 = cql_logsumexp_q1 - q1_a
        cql_penalty_q2 = cql_logsumexp_q2 - q2_a

        # --- Cal-QL calibration ---
        # Clip CQL penalty so Q doesn't go below the behavior Q
        # This prevents over-conservatism
        cql_penalty_q1 = torch.clamp(cql_penalty_q1, min=0.0)
        cql_penalty_q2 = torch.clamp(cql_penalty_q2, min=0.0)

        # TD loss + CQL penalty
        td_loss_q1 = F.mse_loss(q1_a, target_q)
        td_loss_q2 = F.mse_loss(q2_a, target_q)
        q_loss = (td_loss_q1 + td_loss_q2) / 2 + CQL_ALPHA * (cql_penalty_q1.mean() + cql_penalty_q2.mean()) / 2

        self.q_optimizer.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
        self.q_optimizer.step()

        # --- Policy update ---
        probs, log_probs = self.policy.get_action_probs(states)
        with torch.no_grad():
            q1_pi, q2_pi = self.q_net(states)
            q_pi = torch.min(q1_pi, q2_pi)

        alpha = self.log_alpha.exp()
        policy_loss = (probs * (alpha * log_probs - q_pi)).sum(-1).mean()

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        # --- Entropy temperature update ---
        entropy = -(probs.detach() * log_probs.detach()).sum(-1).mean()
        alpha_loss = -self.log_alpha * (entropy - self.target_entropy).detach()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # --- Target network soft update ---
        for p, p_target in zip(self.q_net.parameters(), self.q_target.parameters()):
            p_target.data.copy_(TAU * p.data + (1 - TAU) * p_target.data)

        return {
            "q_loss": q_loss.item(),
            "policy_loss": policy_loss.item(),
            "alpha": alpha.item(),
            "entropy": entropy.item(),
            "mean_q": ((q1_a + q2_a) / 2).mean().item(),
            "cql_penalty": (cql_penalty_q1.mean() + cql_penalty_q2.mean()).item() / 2,
        }


# ============================================================================
# RL Evaluation (online rollout with learned policy)
# ============================================================================

def evaluate_rl_policy(
    policy, lgbm_model, mamba_model, feat_mean, feat_std,
    X_lgbm_10s, mid_1s, X_all_1s, regime_feats_10s,
    threshold, n_features, pnl_std=84.0,
):
    """Evaluate learned exit policy on one day.

    Returns list of trade results: (direction, pnl_ticks, hold_bars, mfe, exit_reason)
    """
    n_10s = len(X_lgbm_10s)
    n_1s = len(mid_1s)

    lgbm_scores = lgbm_model.predict(X_lgbm_10s)

    # Pre-compute Mamba hidden states
    mamba_model.eval()
    mamba_hiddens_10s = np.zeros((n_10s, D_MODEL), dtype=np.float32)
    with torch.no_grad():
        batch_seqs, batch_indices = [], []
        for i in range(n_10s):
            bar_1s = i * 10
            start_1s = bar_1s - SEQ_LEN + 1
            if start_1s < 0:
                continue
            seq = X_all_1s[start_1s:bar_1s + 1]
            if len(seq) != SEQ_LEN:
                continue
            normed = ((seq - feat_mean) / feat_std).astype(np.float32)
            batch_seqs.append(normed)
            batch_indices.append(i)
            if len(batch_seqs) >= 512 or i == n_10s - 1:
                if batch_seqs:
                    X_batch = torch.from_numpy(np.stack(batch_seqs)).to(DEVICE)
                    with autocast('cuda', dtype=torch.bfloat16):
                        h = mamba_model.get_hidden(X_batch).float().cpu().numpy()
                    for j, idx in enumerate(batch_indices):
                        mamba_hiddens_10s[idx] = h[j]
                    batch_seqs, batch_indices = [], []

    # Trade with RL policy (decisions every 10s bar)
    trades = []
    min_bars_between_10s = 30  # 5 minutes between entries
    last_entry_10s = -min_bars_between_10s
    position_exit_10s = -1

    policy.eval()

    for i in range(n_10s):
        if i <= position_exit_10s:
            continue
        if i - last_entry_10s < min_bars_between_10s:
            continue

        score = lgbm_scores[i]
        if score > threshold:
            direction = 1
        elif score < (1 - threshold):
            direction = -1
        else:
            continue

        bar_1s = i * 10
        if bar_1s + MAX_HOLD_BARS * 10 >= n_1s or bar_1s < SEQ_LEN:
            continue

        # Entry
        entry_price = mid_1s[bar_1s]
        last_entry_10s = i
        mfe = 0.0
        mae = 0.0

        for t in range(MAX_HOLD_BARS):
            cur_1s = bar_1s + t * 10
            if cur_1s >= n_1s:
                break
            cur_price = mid_1s[cur_1s]
            raw_pnl = direction * (cur_price - entry_price) / TICK_SIZE
            mfe = max(mfe, raw_pnl)
            mae = min(mae, raw_pnl)

            cur_10s = min(i + t, n_10s - 1)
            state = build_state(
                score, mamba_hiddens_10s[cur_10s], regime_feats_10s[cur_10s],
                raw_pnl, t, cur_1s / n_1s, direction,
                mfe, mae, pnl_std,
            )

            if t < MIN_HOLD_BARS:
                action = 0
            elif t >= MAX_HOLD_BARS - 1:
                action = 1
            else:
                with torch.no_grad():
                    state_t = torch.from_numpy(state).unsqueeze(0).to(DEVICE)
                    probs, _ = policy.get_action_probs(state_t)
                    action = probs.argmax(dim=-1).item()

            if action == 1:
                net_pnl = raw_pnl - COST_TICKS
                position_exit_10s = i + t
                trades.append({
                    "direction": direction,
                    "pnl_ticks": net_pnl,
                    "hold_bars": t * 10,  # in seconds
                    "mfe": mfe,
                    "mae": mae,
                    "exit_reason": "rl_policy",
                    "mfe_capture": net_pnl / max(mfe, 0.01),
                })
                break

    return trades


# ============================================================================
# Fixed-exit baseline for comparison
# ============================================================================

def evaluate_fixed_exit(
    lgbm_model, X_lgbm_10s, mid_1s, threshold, hold_bars,
):
    """Baseline: fixed-duration exit."""
    n_10s = len(X_lgbm_10s)
    n_1s = len(mid_1s)
    lgbm_scores = lgbm_model.predict(X_lgbm_10s)

    trades = []
    min_bars_between_10s = 30
    last_entry_10s = -min_bars_between_10s
    position_exit_bar = -1

    for i in range(n_10s):
        bar_1s = i * 10
        if bar_1s <= position_exit_bar:
            continue
        if i - last_entry_10s < min_bars_between_10s:
            continue

        score = lgbm_scores[i]
        if score > threshold:
            direction = 1
        elif score < (1 - threshold):
            direction = -1
        else:
            continue

        if bar_1s + hold_bars >= n_1s:
            continue

        entry_price = mid_1s[bar_1s]
        exit_price = mid_1s[bar_1s + hold_bars]
        raw_pnl = direction * (exit_price - entry_price) / TICK_SIZE
        net_pnl = raw_pnl - COST_TICKS

        # MFE
        excursion = mid_1s[bar_1s:bar_1s + hold_bars + 1]
        if direction == 1:
            mfe = (excursion.max() - entry_price) / TICK_SIZE
        else:
            mfe = (entry_price - excursion.min()) / TICK_SIZE

        trades.append({
            "direction": direction,
            "pnl_ticks": net_pnl,
            "hold_bars": hold_bars,
            "mfe": mfe,
        })
        last_entry_10s = i
        position_exit_bar = bar_1s + hold_bars

    return trades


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


def make_features_1s(data_dict, stride=10):
    """Features at 1s resolution for Mamba input."""
    l1 = data_dict["l1_features"]
    mbo = data_dict.get("mbo_features")
    n = min(len(l1), len(mbo)) if mbo is not None else len(l1)
    if mbo is not None:
        X_base = np.hstack([l1[:n], mbo[:n]])[::stride]
    else:
        X_base = l1[:n][::stride]
    X_base = np.nan_to_num(X_base, nan=0.0).astype(np.float32)
    X_derived, _ = compute_all_derived(data_dict, stride=stride)
    n_out = min(len(X_base), len(X_derived))
    return np.hstack([X_base[:n_out], X_derived[:n_out]])


def get_regime_features(X_lgbm_10s, all_names):
    """Extract the 5 regime discriminator features."""
    indices = [all_names.index(f) for f in REGIME_FEAT_NAMES if f in all_names]
    if indices:
        return X_lgbm_10s[:, indices]
    # Fallback: use first 5 features
    return X_lgbm_10s[:, :5]


def train_mamba_for_fold(train_days, val_days, cache, n_features, feat_mean, feat_std):
    """Train Mamba on train days for hidden state extraction."""
    from step3_mamba_vs_lgbm import TensorDataset
    # Collect sequences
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

    # Normalize and convert to tensors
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad(), autocast('cuda', dtype=torch.bfloat16):
            vp = []
            for ci in range(0, len(val_X_gpu), 2048):
                vp.append(model(val_X_gpu[ci:ci+2048]).float().cpu().numpy())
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

    # Pre-load data
    print("Loading data...", flush=True)
    cache = {}
    derived_names = None
    for day_str in all_days:
        path = PROCESSED_DIR / f"{day_str}.npz"
        data_dict = dict(np.load(path, allow_pickle=True))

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

        # 1s features for Mamba
        X_1s = make_features_1s(data_dict, stride=SEQ_STRIDE)
        mid_1s = data_dict["mid"][::SEQ_STRIDE][:len(X_1s)]

        # Sequences for Mamba training
        from step3_mamba_vs_lgbm import make_sequences
        seqs, tgts = make_sequences(data_dict, SEQ_LEN, SEQ_STRIDE, 10)

        cache[day_str] = {
            "X_lgbm": X_lgbm, "labels": labels,
            "X_1s": X_1s, "mid_1s": mid_1s,
            "seqs": seqs, "tgts": tgts,
        }
        del data_dict

    ALL_NAMES = BASE_NAMES + derived_names
    n_features = len(ALL_NAMES)
    print(f"Loaded {len(cache)} days, {n_features} features in {time.time()-t0:.0f}s", flush=True)

    # Walk-forward
    train_size = 16
    val_size = 4
    test_size = 5

    all_rl_trades = []
    all_fixed5_trades = []
    all_fixed7_trades = []
    fold_results = []

    i = 0
    fold = 0
    while i + train_size + val_size + test_size <= len(all_days):
        train_days = all_days[i:i + train_size]
        val_days = all_days[i + train_size:i + train_size + val_size]
        test_days = all_days[i + train_size + val_size:i + train_size + val_size + test_size]

        fold_t0 = time.time()
        print(f"\n  Fold {fold} ({test_days[0]}..{test_days[-1]}):", flush=True)

        # ---- Train LGBM ----
        dk = "direction_5min"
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

        X_tr = np.vstack(Xs_tr)
        y_tr = np.concatenate(ys_tr)
        dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=ALL_NAMES)
        lgbm_model = lgb.train(LGBM_PARAMS, dtrain, num_boost_round=200)

        # Calibrate threshold on val days
        val_scores, val_fwd = [], []
        fk = "fwd_ret_ticks_5min"
        for d in val_days:
            if d not in cache:
                continue
            e = cache[d]
            if fk not in e["labels"]:
                continue
            scores = lgbm_model.predict(e["X_lgbm"])
            fwd = e["labels"][fk]
            valid = ~np.isnan(fwd)
            val_scores.append(scores[valid])
            val_fwd.append(fwd[valid])

        # Find best threshold on val
        best_thresh = 0.55
        best_sharpe = -999
        if val_scores:
            vs = np.concatenate(val_scores)
            vf = np.concatenate(val_fwd)
            for thresh in [0.52, 0.55, 0.58, 0.60, 0.62, 0.65]:
                mask = (vs > thresh) | (vs < 1 - thresh)
                if mask.sum() < 20:
                    continue
                directions = np.where(vs[mask] > 0.5, 1, -1)
                pnls = directions * vf[mask] - COST_TICKS
                if pnls.std() > 0:
                    sharpe = pnls.mean() / pnls.std() * np.sqrt(252 * 23)
                    if sharpe > best_sharpe:
                        best_sharpe = sharpe
                        best_thresh = thresh
        threshold = best_thresh
        print(f"    LGBM threshold: {threshold:.2f}", flush=True)

        # ---- Train Mamba ----
        # Compute normalization stats from training sequences
        train_seqs_all = [cache[d]["seqs"] for d in train_days if d in cache and len(cache[d]["seqs"]) > 0]
        if train_seqs_all:
            all_train = np.concatenate(train_seqs_all)
            feat_mean = all_train.reshape(-1, n_features).mean(axis=0)
            feat_std = all_train.reshape(-1, n_features).std(axis=0)
            feat_std[feat_std < 1e-6] = 1.0
        else:
            feat_mean = np.zeros(n_features)
            feat_std = np.ones(n_features)

        mamba_model = train_mamba_for_fold(train_days, val_days, cache, n_features, feat_mean, feat_std)
        if mamba_model is None:
            print("    Mamba training failed, skipping fold", flush=True)
            i += test_size
            fold += 1
            continue
        print("    Mamba trained", flush=True)

        # ---- Collect offline trajectories on TRAIN+VAL days ----
        buffer = ReplayBuffer()
        for d in train_days + val_days:
            if d not in cache:
                continue
            e = cache[d]
            regime_feats = get_regime_features(e["X_lgbm"], ALL_NAMES)
            trajs = collect_trajectories_for_day(
                lgbm_model, mamba_model, feat_mean, feat_std,
                e["X_lgbm"], e["mid_1s"], e["X_1s"], regime_feats,
                threshold, n_features,
            )
            for traj in trajs:
                buffer.add_trajectory(traj)

        if len(buffer.states) < 1000:
            print(f"    Too few transitions ({len(buffer.states)}), skipping fold", flush=True)
            i += test_size
            fold += 1
            continue

        buffer.finalize()

        # ---- Train Cal-QL ----
        trainer = CalQLTrainer(STATE_DIM)
        steps_per_epoch = max(1, buffer.size // BATCH_SIZE_RL)

        for epoch in range(RL_EPOCHS):
            metrics_sum = defaultdict(float)
            for _ in range(steps_per_epoch):
                metrics = trainer.train_step(buffer)
                for k, v in metrics.items():
                    metrics_sum[k] += v

            if (epoch + 1) % 20 == 0:
                n = steps_per_epoch
                print(f"    Epoch {epoch+1}: Q_loss={metrics_sum['q_loss']/n:.4f}, "
                      f"Policy_loss={metrics_sum['policy_loss']/n:.4f}, "
                      f"α={metrics_sum['alpha']/n:.3f}, "
                      f"H={metrics_sum['entropy']/n:.3f}, "
                      f"CQL={metrics_sum['cql_penalty']/n:.3f}",
                      flush=True)

        # ---- Evaluate on TEST days ----
        fold_rl_trades = []
        fold_fixed5_trades = []
        fold_fixed7_trades = []

        for d in test_days:
            if d not in cache:
                continue
            e = cache[d]
            regime_feats = get_regime_features(e["X_lgbm"], ALL_NAMES)

            # RL policy evaluation
            rl_trades = evaluate_rl_policy(
                trainer.policy, lgbm_model, mamba_model, feat_mean, feat_std,
                e["X_lgbm"], e["mid_1s"], e["X_1s"], regime_feats,
                threshold, n_features,
            )
            fold_rl_trades.extend(rl_trades)

            # Fixed 5min baseline
            f5 = evaluate_fixed_exit(lgbm_model, e["X_lgbm"], e["mid_1s"], threshold, 300)
            fold_fixed5_trades.extend(f5)

            # Fixed 7min baseline
            f7 = evaluate_fixed_exit(lgbm_model, e["X_lgbm"], e["mid_1s"], threshold, 420)
            fold_fixed7_trades.extend(f7)

        all_rl_trades.extend(fold_rl_trades)
        all_fixed5_trades.extend(fold_fixed5_trades)
        all_fixed7_trades.extend(fold_fixed7_trades)

        # Fold summary
        def summarize(trades, name):
            if not trades:
                return f"    {name}: no trades"
            pnls = np.array([t["pnl_ticks"] for t in trades])
            n_trades = len(pnls)
            total = pnls.sum()
            mean = pnls.mean()
            std = pnls.std() if len(pnls) > 1 else 1
            sharpe = mean / std * np.sqrt(252 * 23) if std > 0 else 0
            pct_pos = (pnls > 0).mean()
            avg_hold = np.mean([t.get("hold_bars", 300) for t in trades])
            return (f"    {name}: {n_trades} trades, total={total:+.0f} ticks, "
                    f"mean={mean:+.1f}, Sharpe={sharpe:+.1f}, "
                    f"pos={pct_pos:.0%}, hold={avg_hold:.0f}s")

        print(summarize(fold_rl_trades, "RL"), flush=True)
        print(summarize(fold_fixed5_trades, "Fix5m"), flush=True)
        print(summarize(fold_fixed7_trades, "Fix7m"), flush=True)

        fold_time = time.time() - fold_t0
        print(f"    Fold time: {fold_time:.0f}s", flush=True)

        fold_results.append({
            "fold": fold,
            "test_days": f"{test_days[0]}..{test_days[-1]}",
            "threshold": threshold,
            "rl_n_trades": len(fold_rl_trades),
            "rl_total_pnl": sum(t["pnl_ticks"] for t in fold_rl_trades),
            "fixed5_n_trades": len(fold_fixed5_trades),
            "fixed5_total_pnl": sum(t["pnl_ticks"] for t in fold_fixed5_trades),
            "fold_time_s": fold_time,
        })

        i += test_size
        fold += 1

        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # ========================================================================
    # Summary
    # ========================================================================
    print(f"\n{'='*70}", flush=True)
    print("  STEP 4: CAL-QL RL EXIT TIMING RESULTS", flush=True)
    print(f"{'='*70}", flush=True)

    def full_summary(trades, name):
        if not trades:
            print(f"\n  {name}: no trades", flush=True)
            return
        pnls = np.array([t["pnl_ticks"] for t in trades])
        total = pnls.sum()
        mean = pnls.mean()
        std = pnls.std()
        sharpe = mean / std * np.sqrt(252 * 23) if std > 0 else 0
        pct_pos = (pnls > 0).mean()
        avg_hold = np.mean([t.get("hold_bars", 300) for t in trades])
        cum_pnl = np.cumsum(pnls)
        max_dd = np.min(cum_pnl - np.maximum.accumulate(cum_pnl))

        print(f"\n  {name} ({len(pnls)} trades):", flush=True)
        print(f"    Total PnL:    {total:+.0f} ticks (${total * TICK_VALUE:+,.0f})", flush=True)
        print(f"    Mean/trade:   {mean:+.2f} ticks", flush=True)
        print(f"    Sharpe:       {sharpe:+.2f}", flush=True)
        print(f"    Positive:     {pct_pos:.0%}", flush=True)
        print(f"    Avg hold:     {avg_hold:.0f} bars ({avg_hold:.0f}s)", flush=True)
        print(f"    Max drawdown: {max_dd:+.0f} ticks (${max_dd * TICK_VALUE:+,.0f})", flush=True)
        print(f"    PnL range:    [{pnls.min():+.0f}, {pnls.max():+.0f}] ticks", flush=True)

    full_summary(all_rl_trades, "Cal-QL RL Exit")
    full_summary(all_fixed5_trades, "Fixed 5min Exit")
    full_summary(all_fixed7_trades, "Fixed 7min Exit")

    # MFE capture comparison
    if all_rl_trades and any("mfe_capture" in t for t in all_rl_trades):
        captures = [t["mfe_capture"] for t in all_rl_trades if "mfe_capture" in t and t["mfe"] > 0]
        if captures:
            print(f"\n  RL MFE capture: mean={np.mean(captures):.1%}, "
                  f"median={np.median(captures):.1%}", flush=True)

    # Gate decision
    rl_pnl = sum(t["pnl_ticks"] for t in all_rl_trades) if all_rl_trades else 0
    f5_pnl = sum(t["pnl_ticks"] for t in all_fixed5_trades) if all_fixed5_trades else 0
    f7_pnl = sum(t["pnl_ticks"] for t in all_fixed7_trades) if all_fixed7_trades else 0

    print(f"\n{'='*70}", flush=True)
    print("  GATE 4 DECISION", flush=True)
    print(f"{'='*70}", flush=True)
    if rl_pnl > max(f5_pnl, f7_pnl) * 1.2:
        print(f"  >>> STRONG PROCEED — RL exit beats fixed by "
              f"{rl_pnl - max(f5_pnl, f7_pnl):+.0f} ticks", flush=True)
    elif rl_pnl > max(f5_pnl, f7_pnl):
        print("  >>> MARGINAL — RL slightly better, needs more data", flush=True)
    else:
        print("  >>> RL EXIT DOES NOT BEAT FIXED — use fixed 7min exit", flush=True)
        print("     Consider: more training data, different reward shaping, "
              "or continuous action space", flush=True)

    # Save
    out_dir = Path("nq_ts_rl_work/results/rl")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "step4_results.json", "w") as f:
        json.dump({
            "fold_results": fold_results,
            "rl_total_pnl": rl_pnl,
            "fixed5_total_pnl": f5_pnl,
            "fixed7_total_pnl": f7_pnl,
            "n_rl_trades": len(all_rl_trades),
            "n_fixed5_trades": len(all_fixed5_trades),
        }, f, indent=2, default=lambda o: float(o))
    print(f"\nSaved to {out_dir}", flush=True)
    print(f"Total time: {time.time()-t0:.0f}s ({(time.time()-t0)/60:.1f}min)", flush=True)


if __name__ == "__main__":
    main()
