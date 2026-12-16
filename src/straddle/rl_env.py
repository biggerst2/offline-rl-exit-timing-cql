"""
Straddle RL Environment — gym-like env for Cal-QL straddle management.

State space (60 dims):
  CNN-LSTM embedding:   32d  (MBO sequence features)
  L1 features:          15d  (real-time market microstructure)
  Regime one-hot:        3d  (HIGH_VOL, NORMAL, LOW_VOL)
  Vol prediction:        1d  (LGBM predicted abs_move)
  Long leg unrealized:   1d  (normalized PnL)
  Short leg unrealized:  1d
  Combined unrealized:   1d
  Time in trade:         1d  (fraction of max_hold)
  Long MFE/MAE:          2d  (max favorable/adverse excursion)
  Short MFE/MAE:         2d
  Time of day:           1d  (fraction of RTH elapsed)
  Total:                60d

Action space (4 discrete):
  0: Hold both legs
  1: Exit both legs
  2: Exit long leg only (keep short)
  3: Exit short leg only (keep long)

Cost model:
  Mid-based fills. Each leg charged COST_PER_LEG_TICKS (0.50 ticks) on exit
  to cover spread + commission. Total straddle cost = 1.0 tick.
  Matches Phase 3's effective cost of ~0.99 ticks/straddle.

Reward: realized PnL on exit, normalized by pnl_std.
"""
import numpy as np
from dataclasses import dataclass
from typing import Tuple


# Constants
TICK_SIZE = 0.25
COST_PER_LEG_TICKS = 0.50  # all-in per leg: spread + commission
MAX_HOLD_BARS = 600  # 60s at 100ms = 600 bars
PNL_STD = 10.0  # normalization for straddle PnL (ticks)

# Actions
ACT_HOLD = 0
ACT_EXIT_BOTH = 1
ACT_EXIT_LONG = 2
ACT_EXIT_SHORT = 3
N_ACTIONS = 4

STATE_DIM = 60


@dataclass
class StraddleLeg:
    """One leg of a straddle."""
    active: bool = False
    direction: int = 0  # +1 long, -1 short
    entry_price: float = 0.0
    unrealized_pnl: float = 0.0  # in ticks
    mfe: float = 0.0  # max favorable excursion (ticks)
    mae: float = 0.0  # max adverse excursion (ticks)
    exit_pnl: float = 0.0  # realized PnL if exited


class StraddleEnv:
    """Environment for one straddle episode.

    An episode starts when the vol predictor + regime filter triggers an entry.
    The RL agent decides at each step whether to hold, exit one leg, or exit both.
    Episode ends when both legs are exited or max_hold is reached.

    Uses mid-based fills: entry at mid, exit at mid, cost per leg covers
    spread + commission. This avoids corrupted bid/ask data issues and
    matches Phase 3's effective cost model.
    """

    def __init__(
        self,
        mid: np.ndarray,
        bid_px: np.ndarray,
        ask_px: np.ndarray,
        l1_features: np.ndarray,
        cnn_emb: np.ndarray,
        regime_labels: np.ndarray,
        vol_preds: np.ndarray,
        entry_bar: int,
        max_hold_bars: int = MAX_HOLD_BARS,
        step_interval: int = 50,  # decision every 5s (50 bars at 100ms)
        rth_bars: int = 234000,  # approximate RTH bars
    ):
        self.mid = mid
        self.l1_features = l1_features
        self.cnn_emb = cnn_emb
        self.regime_labels = regime_labels
        self.vol_preds = vol_preds

        self.entry_bar = entry_bar
        self.max_hold_bars = max_hold_bars
        self.step_interval = step_interval
        self.rth_bars = rth_bars
        self.n_bars = len(mid)

        # Mid-based entry: both legs enter at mid price
        entry_mid = mid[entry_bar]
        self.long_leg = StraddleLeg(
            active=True, direction=1,
            entry_price=entry_mid,
        )
        self.short_leg = StraddleLeg(
            active=True, direction=-1,
            entry_price=entry_mid,
        )

        self.current_bar = entry_bar
        self.bars_held = 0
        self.done = False
        self.total_realized = 0.0

    def _update_leg(self, leg: StraddleLeg, current_mid: float):
        """Update unrealized PnL and MFE/MAE for a leg."""
        if not leg.active:
            return
        pnl = leg.direction * (current_mid - leg.entry_price) / TICK_SIZE
        leg.unrealized_pnl = pnl
        leg.mfe = max(leg.mfe, pnl)
        leg.mae = min(leg.mae, pnl)

    def _exit_leg(self, leg: StraddleLeg, exit_mid: float) -> float:
        """Exit a leg at mid and return net PnL in ticks."""
        if not leg.active:
            return 0.0
        gross = leg.direction * (exit_mid - leg.entry_price) / TICK_SIZE
        net = gross - COST_PER_LEG_TICKS
        leg.active = False
        leg.exit_pnl = net
        return net

    def get_state(self) -> np.ndarray:
        """Build state vector (60 dims)."""
        bar = min(self.current_bar, self.n_bars - 1)

        # CNN-LSTM embedding (32d)
        emb_idx = bar // self.step_interval  # nearest 5s bar
        emb_idx = min(emb_idx, len(self.cnn_emb) - 1) if len(self.cnn_emb) > 0 else 0
        if len(self.cnn_emb) > 0:
            cnn = self.cnn_emb[emb_idx]
        else:
            cnn = np.zeros(32, dtype=np.float32)

        # L1 features (15d)
        l1 = self.l1_features[bar] if bar < len(self.l1_features) else np.zeros(15)

        # Regime one-hot (3d)
        regime_oh = np.zeros(3, dtype=np.float32)
        if bar < len(self.regime_labels):
            r = self.regime_labels[bar]
            if 0 <= r <= 2:
                regime_oh[r] = 1.0

        # Vol prediction (1d)
        vol_pred = self.vol_preds[bar] if bar < len(self.vol_preds) else 0.0

        # Position state
        long_pnl = self.long_leg.unrealized_pnl / PNL_STD if self.long_leg.active else 0.0
        short_pnl = self.short_leg.unrealized_pnl / PNL_STD if self.short_leg.active else 0.0
        combined_pnl = (long_pnl + short_pnl)

        # Time features
        time_frac = self.bars_held / self.max_hold_bars

        # MFE/MAE
        long_mfe = self.long_leg.mfe / PNL_STD if self.long_leg.active else 0.0
        long_mae = self.long_leg.mae / PNL_STD if self.long_leg.active else 0.0
        short_mfe = self.short_leg.mfe / PNL_STD if self.short_leg.active else 0.0
        short_mae = self.short_leg.mae / PNL_STD if self.short_leg.active else 0.0

        # Time of day (fraction of RTH)
        tod = bar / self.rth_bars

        state = np.concatenate([
            cnn,                          # 32
            l1,                           # 15
            regime_oh,                    # 3
            [vol_pred / 10.0],            # 1 (normalize)
            [long_pnl],                   # 1
            [short_pnl],                  # 1
            [combined_pnl],              # 1
            [time_frac],                  # 1
            [long_mfe, long_mae],         # 2
            [short_mfe, short_mae],       # 2
            [tod],                        # 1
        ]).astype(np.float32)

        return state

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        """Take an action and advance time.

        Returns: (next_state, reward, done)
        """
        if self.done:
            return self.get_state(), 0.0, True

        self.bars_held += self.step_interval
        self.current_bar = self.entry_bar + self.bars_held
        bar = min(self.current_bar, self.n_bars - 1)

        current_mid = self.mid[bar]

        # Update leg PnLs
        self._update_leg(self.long_leg, current_mid)
        self._update_leg(self.short_leg, current_mid)

        reward = 0.0

        # Force exit if at max hold or end of data
        if self.bars_held >= self.max_hold_bars or self.current_bar >= self.n_bars - 1:
            action = ACT_EXIT_BOTH

        # Execute action — all exits at mid price
        if action == ACT_EXIT_BOTH:
            if self.long_leg.active:
                pnl = self._exit_leg(self.long_leg, current_mid)
                self.total_realized += pnl
                reward += pnl

            if self.short_leg.active:
                pnl = self._exit_leg(self.short_leg, current_mid)
                self.total_realized += pnl
                reward += pnl

            self.done = True

        elif action == ACT_EXIT_LONG:
            if self.long_leg.active:
                pnl = self._exit_leg(self.long_leg, current_mid)
                self.total_realized += pnl
                reward += pnl

            if not self.long_leg.active and not self.short_leg.active:
                self.done = True

        elif action == ACT_EXIT_SHORT:
            if self.short_leg.active:
                pnl = self._exit_leg(self.short_leg, current_mid)
                self.total_realized += pnl
                reward += pnl

            if not self.long_leg.active and not self.short_leg.active:
                self.done = True

        # ACT_HOLD: do nothing

        # Normalize reward
        reward = reward / PNL_STD

        next_state = self.get_state()
        return next_state, reward, self.done


def collect_straddle_trajectories(
    processed_dir,
    day: str,
    vol_preds: np.ndarray,
    regime_labels: np.ndarray,
    cnn_emb: np.ndarray,
    entry_threshold: float = 5.0,
    regime_filter: bool = True,
    max_hold_bars: int = MAX_HOLD_BARS,
    step_interval: int = 50,
    cooldown_bars: int = 100,
    behavior_policies: list = None,
) -> list:
    """Collect offline trajectories from one day using behavior policies.

    Args:
        behavior_policies: list of callables (state, env) -> action
            If None, uses default mixed policies including legging-out.

    Returns:
        list of trajectory dicts, each containing transitions
    """
    from pathlib import Path
    path = Path(processed_dir) / f"{day}.npz"
    if not path.exists():
        return []

    data = dict(np.load(path, allow_pickle=True))
    mid = data["mid"]
    bid_px = data["bid_px"]
    ask_px = data["ask_px"]
    l1 = data["l1_features"]

    n = len(mid)

    if behavior_policies is None:
        behavior_policies = [
            # Symmetric exit-both policies
            _policy_fixed_exit(6),    # exit at 30s
            _policy_fixed_exit(3),    # exit at 15s
            _policy_fixed_exit(2),    # exit at 10s
            _policy_early_profit(tp_ticks=3.0, min_steps=2),
            # Legging-out: exit winning leg at various TP levels
            _policy_leg_tp(tp_ticks=2.0, min_steps=1),
            _policy_leg_tp(tp_ticks=3.0, min_steps=1),
            _policy_leg_tp(tp_ticks=4.0, min_steps=1),
            _policy_leg_tp(tp_ticks=5.0, min_steps=2),
            # Asymmetric TP/SL on individual legs (mimics Phase 3 brackets)
            _policy_asymmetric(tp_ticks=4.0, sl_ticks=1.0, min_steps=1),
            _policy_asymmetric(tp_ticks=3.0, sl_ticks=1.5, min_steps=1),
            _policy_asymmetric(tp_ticks=5.0, sl_ticks=2.0, min_steps=1),
            # Random exploration (10% exit probability per step per leg)
            _policy_random_exit(exit_prob=0.10),
        ]

    # Find entry points
    entries = []
    last_exit = -cooldown_bars
    hourly_counts = {}

    for bar in range(0, n - max_hold_bars, step_interval):
        if bar - last_exit < cooldown_bars:
            continue

        # Regime filter
        if regime_filter and bar < len(regime_labels) and regime_labels[bar] != 0:
            continue

        # Vol threshold
        if bar < len(vol_preds) and vol_preds[bar] > entry_threshold:
            # Hourly limit
            hour = bar // 36000  # 100ms bars per hour
            hourly_counts[hour] = hourly_counts.get(hour, 0) + 1
            if hourly_counts[hour] > 3:
                continue

            entries.append(bar)
            last_exit = bar + max_hold_bars

    all_trajectories = []

    for entry_bar in entries:
        for policy in behavior_policies:
            env = StraddleEnv(
                mid=mid, bid_px=bid_px, ask_px=ask_px,
                l1_features=l1, cnn_emb=cnn_emb,
                regime_labels=regime_labels, vol_preds=vol_preds,
                entry_bar=entry_bar, max_hold_bars=max_hold_bars,
                step_interval=step_interval,
            )

            trajectory = []
            state = env.get_state()

            while not env.done:
                action = policy(state, env)
                next_state, reward, done = env.step(action)
                trajectory.append({
                    "state": state,
                    "action": action,
                    "reward": reward,
                    "next_state": next_state,
                    "done": done,
                })
                state = next_state

            if trajectory:
                all_trajectories.append({
                    "entry_bar": entry_bar,
                    "transitions": trajectory,
                    "total_pnl": env.total_realized,
                })

    return all_trajectories


# --- Behavior Policies for Offline Data Collection ---

def _policy_fixed_exit(exit_steps: int):
    """Exit both legs after exactly exit_steps decision steps."""
    def policy(state, env):
        if env.bars_held >= exit_steps * env.step_interval:
            return ACT_EXIT_BOTH
        return ACT_HOLD
    return policy


def _policy_early_profit(tp_ticks: float = 3.0, min_steps: int = 2):
    """Exit both early if combined PnL > tp_ticks, otherwise hold until max."""
    def policy(state, env):
        steps = env.bars_held // env.step_interval
        if steps < min_steps:
            return ACT_HOLD
        combined_pnl = env.long_leg.unrealized_pnl + env.short_leg.unrealized_pnl
        if combined_pnl > tp_ticks:
            return ACT_EXIT_BOTH
        return ACT_HOLD
    return policy


def _policy_leg_tp(tp_ticks: float = 3.0, min_steps: int = 2):
    """Exit individual winning leg at TP, let other leg run until max hold.

    This is the key legging-out policy: when one leg reaches TP,
    lock in profit by exiting just that leg. The other leg either
    recovers (mean reversion) or gets stopped at max hold.
    """
    def policy(state, env):
        steps = env.bars_held // env.step_interval
        if steps < min_steps:
            return ACT_HOLD

        # Check if one leg is profitable enough to exit
        if env.long_leg.active and env.long_leg.unrealized_pnl >= tp_ticks:
            return ACT_EXIT_LONG
        if env.short_leg.active and env.short_leg.unrealized_pnl >= tp_ticks:
            return ACT_EXIT_SHORT

        return ACT_HOLD
    return policy


def _policy_asymmetric(tp_ticks: float = 4.0, sl_ticks: float = 2.0, min_steps: int = 2):
    """TP/SL on individual legs: exit winner at TP, exit loser at SL.

    Mimics Phase 3's bracket mechanism but at leg level.
    """
    def policy(state, env):
        steps = env.bars_held // env.step_interval
        if steps < min_steps:
            return ACT_HOLD

        # Exit winning leg at TP
        if env.long_leg.active and env.long_leg.unrealized_pnl >= tp_ticks:
            return ACT_EXIT_LONG
        if env.short_leg.active and env.short_leg.unrealized_pnl >= tp_ticks:
            return ACT_EXIT_SHORT

        # Exit losing leg at SL
        if env.long_leg.active and env.long_leg.unrealized_pnl <= -sl_ticks:
            return ACT_EXIT_LONG
        if env.short_leg.active and env.short_leg.unrealized_pnl <= -sl_ticks:
            return ACT_EXIT_SHORT

        return ACT_HOLD
    return policy


def _policy_random_exit(exit_prob: float = 0.10):
    """Random exit exploration: each step, randomly exit one leg or both.

    Ensures diverse action coverage for offline RL.
    """
    def policy(state, env):
        r = np.random.random()
        if r < exit_prob * 0.5:
            if env.long_leg.active:
                return ACT_EXIT_LONG
        elif r < exit_prob:
            if env.short_leg.active:
                return ACT_EXIT_SHORT
        elif r < exit_prob * 1.2:
            return ACT_EXIT_BOTH
        return ACT_HOLD
    return policy
