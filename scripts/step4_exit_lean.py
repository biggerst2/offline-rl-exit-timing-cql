#!/usr/bin/env python3
"""
Step 4c: Lean Supervised Exit Classifier — NO Mamba, just PnL trajectory + market features.

Tests the core hypothesis: can we predict optimal exit timing from
unrealized PnL trajectory + market microstructure?

If this works without Mamba, the signal is in the PnL dynamics.
If it doesn't, the problem needs deeper market structure (add Mamba later).

Methodology (CLEAN):
  - LGBM entry trained on TRAIN only (16 days)
  - Entry threshold calibrated on VAL (4 days) matching backtest_proper.py
  - Exit classifier trained on TRAIN trajectories
  - Exit threshold calibrated on VAL trajectories
  - Evaluated on TEST (5 days) with IDENTICAL entries to Fix5m baseline
  - No Mamba → no GPU needed → runs in ~15 min total
"""
import json
import time
import sys
from pathlib import Path
import numpy as np
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nq_ts_rl_work.src.features.derived_features import compute_all_derived

PROCESSED_DIR = Path("nq_ts_rl_work/data/processed")
TICK_SIZE = 0.25
TICK_VALUE = 5.0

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

# Exit classifier params (more regularized to prevent overfit)
EXIT_LGBM_PARAMS = {
    "objective": "binary", "max_depth": 4, "learning_rate": 0.03,
    "num_leaves": 15, "verbose": -1, "n_jobs": 8, "subsample": 0.7,
    "colsample_bytree": 0.7, "min_child_samples": 200,
    "reg_alpha": 0.5, "reg_lambda": 3.0, "seed": 42,
}
EXIT_N_EST = 200

# Entry threshold candidates
THRESH_CANDIDATES = [0.05, 0.07, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]

# Exit threshold candidates (P(EXIT) must exceed this to trigger exit)
EXIT_THRESH_CANDIDATES = [0.45, 0.50, 0.52, 0.55, 0.58, 0.60, 0.65, 0.70]

DECISION_STRIDE = 100   # 10s for LGBM entry decisions
EXIT_DECISION_BARS = 300 # 30s in base 100ms bars
MAX_HOLD_S = 1200        # 20 minutes
MAX_HOLD_STEPS = MAX_HOLD_S // 30  # 40 steps
MIN_HOLD_STEPS = 2       # 1 minute minimum
COST_TICKS = 2

DAILY_LOSS_LIMIT = 600
MAX_TRADES_PER_DAY = 50

# ============================================================================
# Exit state features (no Mamba — pure PnL trajectory + market)
# ============================================================================
EXIT_FEATURE_NAMES = [
    "unrealized_pnl",       # current PnL normalized
    "pnl_velocity",          # ΔPnL over last 60s
    "pnl_acceleration",      # ΔΔPnL
    "time_in_trade",         # normalized 0-1
    "time_remaining",        # 1 - time_in_trade (urgency signal)
    "lgbm_score_now",        # current LGBM prediction (centered)
    "lgbm_score_change",     # change in LGBM score since entry
    "vol_ratio",             # current vol / entry vol
    "ofi_with_trade",        # OFI aligned with trade direction
    "spread_now",            # current spread (normalized)
    "time_of_day",           # session progress
    "direction",             # +1 or -1
    "mfe_so_far",            # max favorable excursion
    "mae_so_far",            # max adverse excursion
    "pnl_vs_mfe",            # how far from peak (0 = at peak)
    "pnl_vs_mae",            # how far from trough (0 = at trough)
    "entry_confidence",      # |score - 0.5| at entry
    "momentum_60s",          # 60s momentum at current bar
    "momentum_300s",         # 300s momentum at current bar
    "volatility_60s",        # 60s vol at current bar
    "trade_rate_30s",        # trade rate at current bar
]


def build_exit_features(unrealized_pnl, pnl_prev, pnl_prev2,
                        step, lgbm_score_now, lgbm_score_entry,
                        vol_now, vol_entry, ofi_now, spread_now,
                        time_frac, direction, mfe, mae,
                        entry_confidence, momentum_60, momentum_300,
                        vol_60, trade_rate, pnl_std=84.0):
    """Construct feature vector for exit classifier (no Mamba)."""
    f = np.zeros(len(EXIT_FEATURE_NAMES), dtype=np.float32)
    f[0] = unrealized_pnl / max(pnl_std, 1.0)
    vel = unrealized_pnl - pnl_prev2
    f[1] = vel / max(pnl_std, 1.0)
    vel_now = unrealized_pnl - pnl_prev
    vel_prev = pnl_prev - pnl_prev2
    f[2] = (vel_now - vel_prev) / max(pnl_std, 1.0)
    f[3] = step / MAX_HOLD_STEPS
    f[4] = 1.0 - step / MAX_HOLD_STEPS
    f[5] = lgbm_score_now - 0.5
    f[6] = lgbm_score_now - lgbm_score_entry
    f[7] = min(max(vol_now / max(vol_entry, 1e-8), 0.1), 10.0) - 1.0
    f[8] = ofi_now * direction
    f[9] = spread_now
    f[10] = time_frac
    f[11] = direction
    f[12] = mfe / max(pnl_std, 1.0)
    f[13] = mae / max(pnl_std, 1.0)
    f[14] = (unrealized_pnl - mfe) / max(pnl_std, 1.0)  # 0 at peak
    f[15] = (unrealized_pnl - mae) / max(pnl_std, 1.0)  # 0 at trough
    f[16] = entry_confidence
    f[17] = momentum_60
    f[18] = momentum_300
    f[19] = vol_60
    f[20] = trade_rate
    return f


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


# ============================================================================
# Entry logic (identical to backtest_proper.py)
# ============================================================================

def calibrate_threshold_5min(lgbm_model, cache, val_days):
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
    """Find entry points. Uses 5min horizon for position blocking (same as Fix5m)."""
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
        exit_bar_5min = bar + horizon_5min
        exit_p = mid[min(exit_bar_5min, n_bars - 1)]
        pnl_5min = direction * (exit_p - mid[bar]) / TICK_SIZE - COST_TICKS
        cum_pnl += pnl_5min

        entries.append((i, bar, direction, conf, score))  # include score for lgbm_score_entry
        pos_exit = exit_bar_5min

    return entries


# ============================================================================
# Market features at 30s resolution (precomputed per day)
# ============================================================================

def precompute_30s_features(cache_entry):
    """Precompute market microstructure at 30s resolution."""
    mid = cache_entry["mid"]
    l1 = cache_entry["l1_raw"]  # raw l1 features
    n_30s = len(mid) // EXIT_DECISION_BARS + 1

    vol_30s = np.zeros(n_30s, dtype=np.float32)
    ofi_30s = np.zeros(n_30s, dtype=np.float32)
    spread_30s = np.zeros(n_30s, dtype=np.float32)
    momentum_60s_30s = np.zeros(n_30s, dtype=np.float32)
    momentum_300s_30s = np.zeros(n_30s, dtype=np.float32)
    vol_60s_30s = np.zeros(n_30s, dtype=np.float32)
    trade_rate_30s_30s = np.zeros(n_30s, dtype=np.float32)

    # Feature indices in l1_features:
    # 1=l1_ofi, 6=spread_ticks, 11=momentum_60s, 12=momentum_300s,
    # 10=volatility_60s, 7=trade_rate_30s
    ofi_full = l1[:, 1] if l1.shape[1] > 1 else np.zeros(len(l1))
    spread_full = l1[:, 6] if l1.shape[1] > 6 else np.ones(len(l1))
    mom60_full = l1[:, 11] if l1.shape[1] > 11 else np.zeros(len(l1))
    mom300_full = l1[:, 12] if l1.shape[1] > 12 else np.zeros(len(l1))
    vol60_full = l1[:, 10] if l1.shape[1] > 10 else np.zeros(len(l1))
    traderate_full = l1[:, 7] if l1.shape[1] > 7 else np.zeros(len(l1))

    for j in range(n_30s):
        bar_start = max(0, j * EXIT_DECISION_BARS - 600)
        bar_end = j * EXIT_DECISION_BARS
        if bar_end > len(mid) - 1:
            break
        seg = mid[bar_start:bar_end + 1]
        if len(seg) > 1:
            rets = np.diff(seg) / TICK_SIZE
            vol_30s[j] = rets.std() if len(rets) > 0 else 0
        idx = min(bar_end, len(ofi_full) - 1)
        ofi_30s[j] = ofi_full[idx]
        spread_30s[j] = spread_full[idx]
        momentum_60s_30s[j] = mom60_full[idx]
        momentum_300s_30s[j] = mom300_full[idx]
        vol_60s_30s[j] = vol60_full[idx]
        trade_rate_30s_30s[j] = traderate_full[idx]

    # Normalize
    ofi_std = max(np.std(ofi_30s[ofi_30s != 0]), 1e-6)
    ofi_30s /= ofi_std
    spread_mean = max(np.mean(spread_30s[spread_30s > 0]), 1e-6)
    spread_30s = spread_30s / spread_mean - 1.0

    return {
        "vol_30s": vol_30s, "ofi_30s": ofi_30s, "spread_30s": spread_30s,
        "momentum_60s_30s": momentum_60s_30s, "momentum_300s_30s": momentum_300s_30s,
        "vol_60s_30s": vol_60s_30s, "trade_rate_30s_30s": trade_rate_30s_30s,
    }


# ============================================================================
# Supervised exit data collection
# ============================================================================

def collect_exit_training_data(entries, mid, lgbm_scores_10s, mkt,
                               pnl_std=84.0):
    """Build labeled data: at each step, should we exit?

    Label = 1 (EXIT) if PnL[now] >= max(PnL[future]) — peak has passed.
    With 1-tick margin to avoid noise at boundary.
    """
    all_features = []
    all_labels = []

    for score_idx, entry_bar, direction, confidence, entry_score in entries:
        entry_price = mid[entry_bar]
        vol_at_entry = mkt["vol_30s"][min(entry_bar // EXIT_DECISION_BARS,
                                          len(mkt["vol_30s"]) - 1)]

        # Full PnL path
        pnl_path = []
        for step in range(MAX_HOLD_STEPS):
            cur_bar = entry_bar + step * EXIT_DECISION_BARS
            if cur_bar >= len(mid):
                break
            pnl_path.append(direction * (mid[cur_bar] - entry_price) / TICK_SIZE)

        if len(pnl_path) < MIN_HOLD_STEPS + 2:
            continue

        pnl_arr = np.array(pnl_path)
        mfe_running = 0.0
        mae_running = 0.0
        pnl_history = [0.0, 0.0, 0.0]

        for step in range(len(pnl_arr)):
            raw_pnl = pnl_arr[step]
            mfe_running = max(mfe_running, raw_pnl)
            mae_running = min(mae_running, raw_pnl)

            if step < MIN_HOLD_STEPS:
                pnl_history.append(raw_pnl)
                if len(pnl_history) > 3:
                    pnl_history.pop(0)
                continue

            net_pnl_now = raw_pnl - COST_TICKS
            remaining = pnl_arr[step + 1:] if step + 1 < len(pnl_arr) else np.array([])
            if len(remaining) > 0:
                best_remaining_net = remaining.max() - COST_TICKS
            else:
                best_remaining_net = net_pnl_now

            # EXIT if at peak (within 1 tick margin)
            label = 1.0 if net_pnl_now >= best_remaining_net - 1.0 else 0.0

            # Get market features at current step
            cur_bar = entry_bar + step * EXIT_DECISION_BARS
            step_30s = min(entry_bar // EXIT_DECISION_BARS + step,
                           len(mkt["vol_30s"]) - 1)
            lgbm_10s_idx = min(cur_bar // DECISION_STRIDE, len(lgbm_scores_10s) - 1)

            features = build_exit_features(
                unrealized_pnl=raw_pnl,
                pnl_prev=pnl_history[-1],
                pnl_prev2=pnl_history[-2] if len(pnl_history) > 1 else 0.0,
                step=step,
                lgbm_score_now=lgbm_scores_10s[lgbm_10s_idx],
                lgbm_score_entry=entry_score,
                vol_now=mkt["vol_30s"][step_30s],
                vol_entry=vol_at_entry,
                ofi_now=mkt["ofi_30s"][step_30s],
                spread_now=mkt["spread_30s"][step_30s],
                time_frac=cur_bar / len(mid),
                direction=direction,
                mfe=mfe_running, mae=mae_running,
                entry_confidence=confidence,
                momentum_60=mkt["momentum_60s_30s"][step_30s],
                momentum_300=mkt["momentum_300s_30s"][step_30s],
                vol_60=mkt["vol_60s_30s"][step_30s],
                trade_rate=mkt["trade_rate_30s_30s"][step_30s],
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
# Evaluation
# ============================================================================

def evaluate_exit_classifier(exit_model, entries, mid, lgbm_scores_10s, mkt,
                             exit_threshold=0.55, pnl_std=84.0):
    """Evaluate supervised exit classifier.

    Optimized: precompute ALL features, batch predict, then simulate exits.
    """
    if not entries:
        return []

    # Phase 1: precompute features for ALL steps of ALL trades
    trade_features = []  # list of (trade_idx, step, features_array)
    trade_pnl_paths = []  # PnL at each step for each trade
    trade_meta = []  # (entry_bar, direction, confidence, entry_score, vol_at_entry)

    for trade_idx, (score_idx, entry_bar, direction, confidence, entry_score) in enumerate(entries):
        entry_price = mid[entry_bar]
        vol_at_entry = mkt["vol_30s"][min(entry_bar // EXIT_DECISION_BARS,
                                          len(mkt["vol_30s"]) - 1)]
        trade_meta.append((entry_bar, direction, confidence, entry_score, vol_at_entry))

        pnl_path = []
        pnl_history = [0.0, 0.0, 0.0]
        mfe = 0.0
        mae = 0.0

        for step in range(MAX_HOLD_STEPS):
            cur_bar = entry_bar + step * EXIT_DECISION_BARS
            if cur_bar >= len(mid):
                break

            raw_pnl = direction * (mid[cur_bar] - entry_price) / TICK_SIZE
            mfe = max(mfe, raw_pnl)
            mae = min(mae, raw_pnl)
            pnl_path.append(raw_pnl)

            if step < MIN_HOLD_STEPS:
                pnl_history.append(raw_pnl)
                if len(pnl_history) > 3:
                    pnl_history.pop(0)
                continue

            step_30s = min(entry_bar // EXIT_DECISION_BARS + step,
                           len(mkt["vol_30s"]) - 1)
            lgbm_10s_idx = min(cur_bar // DECISION_STRIDE, len(lgbm_scores_10s) - 1)

            features = build_exit_features(
                unrealized_pnl=raw_pnl,
                pnl_prev=pnl_history[-1],
                pnl_prev2=pnl_history[-2] if len(pnl_history) > 1 else 0.0,
                step=step,
                lgbm_score_now=lgbm_scores_10s[lgbm_10s_idx],
                lgbm_score_entry=entry_score,
                vol_now=mkt["vol_30s"][step_30s],
                vol_entry=vol_at_entry,
                ofi_now=mkt["ofi_30s"][step_30s],
                spread_now=mkt["spread_30s"][step_30s],
                time_frac=cur_bar / len(mid),
                direction=direction,
                mfe=mfe, mae=mae,
                entry_confidence=confidence,
                momentum_60=mkt["momentum_60s_30s"][step_30s],
                momentum_300=mkt["momentum_300s_30s"][step_30s],
                vol_60=mkt["vol_60s_30s"][step_30s],
                trade_rate=mkt["trade_rate_30s_30s"][step_30s],
                pnl_std=pnl_std,
            )

            trade_features.append((trade_idx, step, features))
            pnl_history.append(raw_pnl)
            if len(pnl_history) > 3:
                pnl_history.pop(0)

        trade_pnl_paths.append(pnl_path)

    if not trade_features:
        return []

    # Phase 2: batch predict ALL features at once
    all_feat_arr = np.stack([f for _, _, f in trade_features])
    all_scores = exit_model.predict(all_feat_arr)

    # Phase 3: simulate exits using pre-computed scores
    # Build lookup: trade_idx → [(step, score)]
    trade_scores = {}
    for k, (ti, step, _) in enumerate(trade_features):
        if ti not in trade_scores:
            trade_scores[ti] = []
        trade_scores[ti].append((step, all_scores[k]))

    trades = []
    for trade_idx in range(len(entries)):
        pnl_path = trade_pnl_paths[trade_idx]
        _, direction, _, _, _ = trade_meta[trade_idx]
        mfe_trade = max(pnl_path) if pnl_path else 0

        exit_step = MAX_HOLD_STEPS - 1
        exit_pnl = (pnl_path[-1] if pnl_path else 0) - COST_TICKS

        if trade_idx in trade_scores:
            for step, score in trade_scores[trade_idx]:
                if score >= exit_threshold:
                    exit_step = step
                    exit_pnl = pnl_path[step] - COST_TICKS
                    break
                if step >= MAX_HOLD_STEPS - 1:
                    exit_step = step
                    exit_pnl = pnl_path[step] - COST_TICKS
                    break

        trades.append({
            "pnl_ticks": exit_pnl,
            "hold_s": exit_step * 30,
            "mfe": mfe_trade,
            "mfe_capture": exit_pnl / max(mfe_trade, 0.01) if mfe_trade > 0 else 0,
            "direction": direction,
        })

    return trades


def evaluate_fixed_exit(entries, mid, hold_s):
    """Fixed exit baseline."""
    hold_bars = int(hold_s * 10)
    trades = []

    for score_idx, entry_bar, direction, confidence, entry_score in entries:
        exit_bar = min(entry_bar + hold_bars, len(mid) - 1)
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
                             scores_by_day, mkt_by_day, pnl_std=84.0):
    """Pick exit threshold on val days by maximizing daily Sharpe."""
    best_sharpe = -999.0
    best_thresh = 0.55

    for thresh in EXIT_THRESH_CANDIDATES:
        daily_pnls = []
        for entries, mid, scores, mkt in zip(
            entries_by_day, mids_by_day, scores_by_day, mkt_by_day
        ):
            trades = evaluate_exit_classifier(
                exit_model, entries, mid, scores, mkt,
                exit_threshold=thresh, pnl_std=pnl_std)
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

        mid = data_dict["mid"]
        l1_raw = data_dict["l1_features"]

        cache[day_str] = {
            "X_lgbm": X_lgbm, "labels": labels, "mid": mid,
            "l1_raw": l1_raw,
        }
        del data_dict

    ALL_NAMES = BASE_NAMES + derived_names
    print(f"Loaded {len(cache)} days, {len(ALL_NAMES)} features in {time.time()-t0:.0f}s",
          flush=True)

    # Precompute 30s market features
    print("Precomputing 30s market features...", flush=True)
    for day_str in all_days:
        if day_str in cache:
            cache[day_str]["mkt"] = precompute_30s_features(cache[day_str])

    # Walk-forward
    train_size = 16
    val_size = 4
    test_size = 5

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

        # ---- Collect exit training data from TRAIN ----
        exit_X_parts, exit_y_parts = [], []
        pnl_samples = []

        for d in train_days:
            if d not in cache:
                continue
            e = cache[d]
            scores = lgbm_model.predict(e["X_lgbm"])
            entries = find_entries_for_day(scores, e["mid"], threshold)
            if not entries:
                continue

            # PnL samples for normalization
            for _, entry_bar, direction, _, _ in entries:
                for step in range(MAX_HOLD_STEPS):
                    cur_bar = entry_bar + step * EXIT_DECISION_BARS
                    if cur_bar >= len(e["mid"]):
                        break
                    pnl = direction * (e["mid"][cur_bar] - e["mid"][entry_bar]) / TICK_SIZE
                    pnl_samples.append(pnl)

            X_day, y_day = collect_exit_training_data(
                entries, e["mid"], scores, e["mkt"])
            if len(X_day) > 0:
                exit_X_parts.append(X_day)
                exit_y_parts.append(y_day)

        if not exit_X_parts:
            print("    No exit training data, skipping", flush=True)
            i += test_size
            fold += 1
            continue

        exit_X_train = np.vstack(exit_X_parts)
        exit_y_train = np.concatenate(exit_y_parts)
        pnl_std = np.std(pnl_samples) if pnl_samples else 84.0

        print(f"    Exit data: {len(exit_X_train)} samples, "
              f"{exit_y_train.mean():.1%} EXIT, pnl_std={pnl_std:.1f}", flush=True)

        # ---- Train exit classifier ----
        d_exit = lgb.Dataset(exit_X_train, label=exit_y_train,
                             feature_name=EXIT_FEATURE_NAMES)
        exit_model = lgb.train(EXIT_LGBM_PARAMS, d_exit, num_boost_round=EXIT_N_EST)

        # ---- Feature importance ----
        imp = exit_model.feature_importance(importance_type='gain')
        top_idx = np.argsort(imp)[::-1][:8]
        imp_str = ", ".join(f"{EXIT_FEATURE_NAMES[j]}={imp[j]:.0f}" for j in top_idx)
        print(f"    Top features: {imp_str}", flush=True)

        # ---- Calibrate exit threshold on VAL ----
        val_entries_list, val_mids_list, val_scores_list, val_mkt_list = [], [], [], []
        for d in val_days:
            if d not in cache:
                continue
            e = cache[d]
            scores = lgbm_model.predict(e["X_lgbm"])
            entries = find_entries_for_day(scores, e["mid"], threshold)
            if not entries:
                continue
            val_entries_list.append(entries)
            val_mids_list.append(e["mid"])
            val_scores_list.append(scores)
            val_mkt_list.append(e["mkt"])

        exit_threshold = calibrate_exit_threshold(
            exit_model, val_entries_list, val_mids_list,
            val_scores_list, val_mkt_list, pnl_std=pnl_std)
        print(f"    Exit threshold: {exit_threshold:.2f}", flush=True)

        # ---- Evaluate on TEST ----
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

            # Supervised exit
            sup_trades = evaluate_exit_classifier(
                exit_model, entries, e["mid"], scores, e["mkt"],
                exit_threshold=exit_threshold, pnl_std=pnl_std)
            fold_sup_trades.extend(sup_trades)

            # Fixed 5min baseline (IDENTICAL entries)
            fix5_trades = evaluate_fixed_exit(entries, e["mid"], 300)
            fold_fix5_trades.extend(fix5_trades)

            # Fixed 6min baseline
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
        if fold_sup_trades:
            sup_holds = [t["hold_s"] for t in fold_sup_trades]
            buckets = {}
            for h in sup_holds:
                b = f"{int(h)//60}m"
                buckets[b] = buckets.get(b, 0) + 1
            top = sorted(buckets.items(), key=lambda x: -x[1])[:8]
            print(f"    Sup holds: {' '.join(f'{b}:{n}' for b, n in top)}", flush=True)
        print(fmt(fold_fix5_trades, "Fix5m"), flush=True)
        print(fmt(fold_fix6_trades, "Fix6m"), flush=True)

        fold_results.append({
            "fold": fold,
            "test": f"{test_days[0]}..{test_days[-1]}",
            "entry_threshold": threshold,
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

    # ========================================================================
    # Summary
    # ========================================================================
    print(f"\n{'='*70}", flush=True)
    print("  STEP 4c: LEAN SUPERVISED EXIT (no Mamba)", flush=True)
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
        print("\n  Hold time distribution:", flush=True)
        for bm in range(0, 21):
            count = ((holds >= bm * 60) & (holds < (bm + 1) * 60)).sum()
            if count > 0:
                bar = "#" * max(1, count // 10)
                print(f"    {bm:2d}-{bm+1:2d}min: {count:4d} {bar}", flush=True)

    # Gate 4
    print(f"\n  {'='*60}", flush=True)
    if all_sup_trades and all_fix5_trades:
        sup_total = sum(t["pnl_ticks"] for t in all_sup_trades)
        fix5_total = sum(t["pnl_ticks"] for t in all_fix5_trades)
        sup_mfe = [t["mfe_capture"] for t in all_sup_trades if t["mfe"] > 0]
        fix5_mfe = [t["mfe_capture"] for t in all_fix5_trades if t["mfe"] > 0]

        print("  Gate 4 Assessment:", flush=True)
        print(f"    Supervised:  {sup_total:+.0f} ticks (${sup_total * TICK_VALUE:+,.0f})", flush=True)
        print(f"    Fix 5min:    {fix5_total:+.0f} ticks (${fix5_total * TICK_VALUE:+,.0f})", flush=True)
        print(f"    Improvement: {sup_total - fix5_total:+.0f} ticks "
              f"(${(sup_total - fix5_total) * TICK_VALUE:+,.0f})", flush=True)
        print("    Baseline:    +802 ticks ($4,010) from honest backtest", flush=True)

        if sup_mfe and fix5_mfe:
            print(f"    MFE capture: Sup={np.mean(sup_mfe):.1%} vs "
                  f"Fix5m={np.mean(fix5_mfe):.1%}", flush=True)

        if sup_total > fix5_total and sup_total > 0:
            print("    >>> GATE 4: PROCEED", flush=True)
        else:
            print("    >>> GATE 4: NO IMPROVEMENT", flush=True)
    print(f"  {'='*60}", flush=True)

    # Save
    out_dir = Path("nq_ts_rl_work/results/rl")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "method": "lean_supervised_exit",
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

    with open(out_dir / "exit_lean_supervised_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_dir / 'exit_lean_supervised_results.json'}", flush=True)
    print(f"Total time: {time.time()-t0:.0f}s ({(time.time()-t0)/60:.1f}min)", flush=True)


if __name__ == "__main__":
    main()
