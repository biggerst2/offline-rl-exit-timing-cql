#!/usr/bin/env python3
"""
Step 4d: Exit timing variants to find what actually works.

Variant A: No-time classifier (remove time_in_trade, time_remaining)
  Forces the model to use PnL trajectory + market dynamics only.
  If this works, the signal is in market structure, not clock.

Variant B: Regression target (predict remaining PnL upside)
  Instead of binary "exit or hold", predict the expected remaining PnL gain.
  Exit when predicted gain < threshold.
  More informative signal, less label imbalance.

Variant C: Cut-loser classifier
  Only trigger exit when trade is losing money (PnL < 0).
  Winners ride to max hold. Losers get cut based on market features.
  This targets the actual MFE capture problem.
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

THRESH_CANDIDATES = [0.05, 0.07, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]

DECISION_STRIDE = 100
EXIT_DECISION_BARS = 300
MAX_HOLD_S = 1200
MAX_HOLD_STEPS = MAX_HOLD_S // 30
MIN_HOLD_STEPS = 2
COST_TICKS = 2
DAILY_LOSS_LIMIT = 600
MAX_TRADES_PER_DAY = 50


# ============================================================================
# Feature sets
# ============================================================================

# Variant A: NO time features (market-based only)
FEAT_NAMES_NOTIME = [
    "unrealized_pnl", "pnl_velocity", "pnl_acceleration",
    "lgbm_score_now", "lgbm_score_change",
    "vol_ratio", "ofi_with_trade", "spread_now",
    "time_of_day", "direction",
    "mfe_so_far", "mae_so_far", "pnl_vs_mfe", "pnl_vs_mae",
    "entry_confidence",
    "momentum_60s", "momentum_300s", "volatility_60s", "trade_rate_30s",
]

# Variant B/C: WITH time features
FEAT_NAMES_FULL = [
    "unrealized_pnl", "pnl_velocity", "pnl_acceleration",
    "time_in_trade", "time_remaining",
    "lgbm_score_now", "lgbm_score_change",
    "vol_ratio", "ofi_with_trade", "spread_now",
    "time_of_day", "direction",
    "mfe_so_far", "mae_so_far", "pnl_vs_mfe", "pnl_vs_mae",
    "entry_confidence",
    "momentum_60s", "momentum_300s", "volatility_60s", "trade_rate_30s",
]


def build_features(raw_pnl, pnl_prev, pnl_prev2, step,
                   lgbm_score_now, lgbm_score_entry,
                   vol_now, vol_entry, ofi_now, spread_now,
                   time_frac, direction, mfe, mae,
                   entry_confidence, mom60, mom300, vol60, trade_rate,
                   pnl_std, include_time=True):
    """Build exit features. With or without time features."""
    if include_time:
        f = np.zeros(len(FEAT_NAMES_FULL), dtype=np.float32)
        idx = 0
    else:
        f = np.zeros(len(FEAT_NAMES_NOTIME), dtype=np.float32)
        idx = 0

    f[idx] = raw_pnl / max(pnl_std, 1.0)
    idx += 1
    vel = raw_pnl - pnl_prev2
    f[idx] = vel / max(pnl_std, 1.0)
    idx += 1
    vel_now = raw_pnl - pnl_prev
    vel_prev = pnl_prev - pnl_prev2
    f[idx] = (vel_now - vel_prev) / max(pnl_std, 1.0)
    idx += 1

    if include_time:
        f[idx] = step / MAX_HOLD_STEPS
        idx += 1
        f[idx] = 1.0 - step / MAX_HOLD_STEPS
        idx += 1

    f[idx] = lgbm_score_now - 0.5
    idx += 1
    f[idx] = lgbm_score_now - lgbm_score_entry
    idx += 1
    f[idx] = min(max(vol_now / max(vol_entry, 1e-8), 0.1), 10.0) - 1.0
    idx += 1
    f[idx] = ofi_now * direction
    idx += 1
    f[idx] = spread_now
    idx += 1
    f[idx] = time_frac
    idx += 1
    f[idx] = direction
    idx += 1
    f[idx] = mfe / max(pnl_std, 1.0)
    idx += 1
    f[idx] = mae / max(pnl_std, 1.0)
    idx += 1
    f[idx] = (raw_pnl - mfe) / max(pnl_std, 1.0)
    idx += 1
    f[idx] = (raw_pnl - mae) / max(pnl_std, 1.0)
    idx += 1
    f[idx] = entry_confidence
    idx += 1
    f[idx] = mom60
    idx += 1
    f[idx] = mom300
    idx += 1
    f[idx] = vol60
    idx += 1
    f[idx] = trade_rate
    idx += 1
    return f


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
                pnl = direction * (mid[min(bar + horizon_bars, n_bars-1)] - mid[bar]) / TICK_SIZE - COST_TICKS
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
        pnl_5min = direction * (mid[min(exit_bar_5min, n_bars-1)] - mid[bar]) / TICK_SIZE - COST_TICKS
        cum_pnl += pnl_5min
        entries.append((i, bar, direction, conf, score))
        pos_exit = exit_bar_5min
    return entries


def precompute_30s_features(cache_entry):
    mid = cache_entry["mid"]
    l1 = cache_entry["l1_raw"]
    n_30s = len(mid) // EXIT_DECISION_BARS + 1
    vol_30s = np.zeros(n_30s, dtype=np.float32)
    ofi_30s = np.zeros(n_30s, dtype=np.float32)
    spread_30s = np.zeros(n_30s, dtype=np.float32)
    mom60_30s = np.zeros(n_30s, dtype=np.float32)
    mom300_30s = np.zeros(n_30s, dtype=np.float32)
    vol60_30s = np.zeros(n_30s, dtype=np.float32)
    tr30_30s = np.zeros(n_30s, dtype=np.float32)

    ofi_full = l1[:, 1] if l1.shape[1] > 1 else np.zeros(len(l1))
    spread_full = l1[:, 6] if l1.shape[1] > 6 else np.ones(len(l1))
    mom60_full = l1[:, 11] if l1.shape[1] > 11 else np.zeros(len(l1))
    mom300_full = l1[:, 12] if l1.shape[1] > 12 else np.zeros(len(l1))
    vol60_full = l1[:, 10] if l1.shape[1] > 10 else np.zeros(len(l1))
    tr30_full = l1[:, 7] if l1.shape[1] > 7 else np.zeros(len(l1))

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
        mom60_30s[j] = mom60_full[idx]
        mom300_30s[j] = mom300_full[idx]
        vol60_30s[j] = vol60_full[idx]
        tr30_30s[j] = tr30_full[idx]

    ofi_std = max(np.std(ofi_30s[ofi_30s != 0]), 1e-6)
    ofi_30s /= ofi_std
    spread_mean = max(np.mean(spread_30s[spread_30s > 0]), 1e-6)
    spread_30s = spread_30s / spread_mean - 1.0

    return {"vol_30s": vol_30s, "ofi_30s": ofi_30s, "spread_30s": spread_30s,
            "mom60_30s": mom60_30s, "mom300_30s": mom300_30s,
            "vol60_30s": vol60_30s, "tr30_30s": tr30_30s}


def get_mkt(mkt, step_30s):
    return (mkt["vol_30s"][step_30s], mkt["ofi_30s"][step_30s],
            mkt["spread_30s"][step_30s], mkt["mom60_30s"][step_30s],
            mkt["mom300_30s"][step_30s], mkt["vol60_30s"][step_30s],
            mkt["tr30_30s"][step_30s])


def collect_data_all_variants(entries, mid, lgbm_scores_10s, mkt, pnl_std):
    """Collect data for ALL variants simultaneously."""
    # Returns: features_notime, features_full, labels_binary, labels_regression, labels_cutloser
    feat_nt, feat_full = [], []
    label_bin, label_reg, label_cut = [], [], []

    for _, entry_bar, direction, confidence, entry_score in entries:
        entry_price = mid[entry_bar]
        vol_at_entry = mkt["vol_30s"][min(entry_bar // EXIT_DECISION_BARS, len(mkt["vol_30s"]) - 1)]

        pnl_path = []
        for step in range(MAX_HOLD_STEPS):
            cur_bar = entry_bar + step * EXIT_DECISION_BARS
            if cur_bar >= len(mid):
                break
            pnl_path.append(direction * (mid[cur_bar] - entry_price) / TICK_SIZE)

        if len(pnl_path) < MIN_HOLD_STEPS + 2:
            continue

        pnl_arr = np.array(pnl_path)
        mfe = 0.0
        mae = 0.0
        pnl_hist = [0.0, 0.0, 0.0]

        for step in range(len(pnl_arr)):
            raw_pnl = pnl_arr[step]
            mfe = max(mfe, raw_pnl)
            mae = min(mae, raw_pnl)

            if step < MIN_HOLD_STEPS:
                pnl_hist.append(raw_pnl)
                if len(pnl_hist) > 3:
                    pnl_hist.pop(0)
                continue

            cur_bar = entry_bar + step * EXIT_DECISION_BARS
            step_30s = min(entry_bar // EXIT_DECISION_BARS + step, len(mkt["vol_30s"]) - 1)
            lgbm_idx = min(cur_bar // DECISION_STRIDE, len(lgbm_scores_10s) - 1)

            vol_n, ofi_n, spr_n, m60, m300, v60, tr30 = get_mkt(mkt, step_30s)

            f_nt = build_features(raw_pnl, pnl_hist[-1], pnl_hist[-2] if len(pnl_hist)>1 else 0,
                                  step, lgbm_scores_10s[lgbm_idx], entry_score,
                                  vol_n, vol_at_entry, ofi_n, spr_n,
                                  cur_bar/len(mid), direction, mfe, mae,
                                  confidence, m60, m300, v60, tr30, pnl_std,
                                  include_time=False)
            f_full = build_features(raw_pnl, pnl_hist[-1], pnl_hist[-2] if len(pnl_hist)>1 else 0,
                                    step, lgbm_scores_10s[lgbm_idx], entry_score,
                                    vol_n, vol_at_entry, ofi_n, spr_n,
                                    cur_bar/len(mid), direction, mfe, mae,
                                    confidence, m60, m300, v60, tr30, pnl_std,
                                    include_time=True)

            # Binary label: EXIT if at peak (same as v1)
            remaining = pnl_arr[step+1:] if step+1 < len(pnl_arr) else np.array([])
            best_remaining = remaining.max() - COST_TICKS if len(remaining) > 0 else raw_pnl - COST_TICKS
            net_now = raw_pnl - COST_TICKS
            lb = 1.0 if net_now >= best_remaining - 1.0 else 0.0

            # Regression label: remaining upside (ticks, normalized)
            lr = (best_remaining - net_now) / max(pnl_std, 1.0) if len(remaining) > 0 else 0.0

            # Cut-loser label: EXIT only for losing trades at peak
            # If PnL < -3 ticks AND at peak → EXIT
            # Otherwise → HOLD (let winners ride or give losers more time)
            lc = 1.0 if (raw_pnl < -3.0 and lb == 1.0) else 0.0

            feat_nt.append(f_nt)
            feat_full.append(f_full)
            label_bin.append(lb)
            label_reg.append(lr)
            label_cut.append(lc)

            pnl_hist.append(raw_pnl)
            if len(pnl_hist) > 3:
                pnl_hist.pop(0)

    return (np.stack(feat_nt) if feat_nt else None,
            np.stack(feat_full) if feat_full else None,
            np.array(label_bin) if label_bin else None,
            np.array(label_reg) if label_reg else None,
            np.array(label_cut) if label_cut else None)


def evaluate_variant(model, entries, mid, lgbm_scores, mkt, threshold,
                     pnl_std, include_time, is_regression=False,
                     cut_loser_only=False):
    """Evaluate an exit variant. Batch-optimized."""
    if not entries:
        return []

    # Precompute all features
    trade_feats = []
    trade_meta = []

    for ti, (_, entry_bar, direction, conf, entry_score) in enumerate(entries):
        entry_price = mid[entry_bar]
        vol_at_entry = mkt["vol_30s"][min(entry_bar // EXIT_DECISION_BARS, len(mkt["vol_30s"])-1)]
        trade_meta.append((entry_bar, direction, conf, entry_score, vol_at_entry))

        pnl_path = []
        mfe = 0.0
        mae = 0.0
        pnl_hist = [0.0, 0.0, 0.0]

        for step in range(MAX_HOLD_STEPS):
            cur_bar = entry_bar + step * EXIT_DECISION_BARS
            if cur_bar >= len(mid):
                break
            raw_pnl = direction * (mid[cur_bar] - entry_price) / TICK_SIZE
            mfe = max(mfe, raw_pnl)
            mae = min(mae, raw_pnl)
            pnl_path.append(raw_pnl)

            if step < MIN_HOLD_STEPS:
                pnl_hist.append(raw_pnl)
                if len(pnl_hist) > 3:
                    pnl_hist.pop(0)
                continue

            step_30s = min(entry_bar // EXIT_DECISION_BARS + step, len(mkt["vol_30s"])-1)
            lgbm_idx = min(cur_bar // DECISION_STRIDE, len(lgbm_scores)-1)
            vol_n, ofi_n, spr_n, m60, m300, v60, tr30 = get_mkt(mkt, step_30s)

            f = build_features(raw_pnl, pnl_hist[-1], pnl_hist[-2] if len(pnl_hist)>1 else 0,
                               step, lgbm_scores[lgbm_idx], entry_score,
                               vol_n, vol_at_entry, ofi_n, spr_n,
                               cur_bar/len(mid), direction, mfe, mae,
                               conf, m60, m300, v60, tr30, pnl_std,
                               include_time=include_time)
            trade_feats.append((ti, step, f, raw_pnl))
            pnl_hist.append(raw_pnl)
            if len(pnl_hist) > 3:
                pnl_hist.pop(0)

    if not trade_feats:
        return []

    # Batch predict
    all_feats = np.stack([x[2] for x in trade_feats])
    all_scores = model.predict(all_feats)

    # Build trade_idx → [(step, score, pnl)]
    trade_map = {}
    for k, (ti, step, _, raw_pnl) in enumerate(trade_feats):
        if ti not in trade_map:
            trade_map[ti] = []
        trade_map[ti].append((step, all_scores[k], raw_pnl))

    # Simulate
    trades = []
    for ti in range(len(entries)):
        _, entry_bar, direction, _, _ = entries[ti]
        entry_price = mid[entry_bar]

        # Full MFE over max hold
        mfe_full = 0.0
        for step in range(MAX_HOLD_STEPS):
            cur_bar = entry_bar + step * EXIT_DECISION_BARS
            if cur_bar >= len(mid):
                break
            raw_pnl = direction * (mid[cur_bar] - entry_price) / TICK_SIZE
            mfe_full = max(mfe_full, raw_pnl)

        exit_step = MAX_HOLD_STEPS - 1
        exit_pnl = 0.0
        exited = False

        if ti in trade_map:
            for step, score, raw_pnl in trade_map[ti]:
                should_exit = False
                if is_regression:
                    # Exit if predicted remaining upside < threshold
                    should_exit = score < threshold
                elif cut_loser_only:
                    # Only exit if losing AND classifier says exit
                    should_exit = (raw_pnl < -3.0 and score >= threshold)
                else:
                    # Binary: exit if score >= threshold
                    should_exit = score >= threshold

                if step >= MAX_HOLD_STEPS - 1:
                    exit_step = step
                    exit_pnl = raw_pnl - COST_TICKS
                    exited = True
                    break
                if should_exit:
                    exit_step = step
                    exit_pnl = raw_pnl - COST_TICKS
                    exited = True
                    break

        if not exited:
            # Max hold
            cur_bar = entry_bar + exit_step * EXIT_DECISION_BARS
            if cur_bar < len(mid):
                exit_pnl = direction * (mid[cur_bar] - entry_price) / TICK_SIZE - COST_TICKS

        trades.append({
            "pnl_ticks": exit_pnl,
            "hold_s": exit_step * 30,
            "mfe": mfe_full,
            "mfe_capture": exit_pnl / max(mfe_full, 0.01) if mfe_full > 0 else 0,
        })

    return trades


def evaluate_fixed_exit(entries, mid, hold_s):
    hold_bars = int(hold_s * 10)
    trades = []
    for _, entry_bar, direction, _, _ in entries:
        exit_bar = min(entry_bar + hold_bars, len(mid)-1)
        raw_pnl = direction * (mid[exit_bar] - mid[entry_bar]) / TICK_SIZE
        net_pnl = raw_pnl - COST_TICKS
        seg = mid[entry_bar:exit_bar+1]
        mfe = ((seg.max() - mid[entry_bar]) if direction == 1 else (mid[entry_bar] - seg.min())) / TICK_SIZE
        trades.append({"pnl_ticks": net_pnl, "hold_s": hold_s, "mfe": mfe,
                        "mfe_capture": net_pnl / max(mfe, 0.01) if mfe > 0 else 0})
    return trades


def fmt_trades(trades, name):
    if not trades:
        return f"    {name}: no trades"
    pnls = np.array([t["pnl_ticks"] for t in trades])
    holds = np.array([t["hold_s"] for t in trades])
    mfe_caps = [t["mfe_capture"] for t in trades if t["mfe"] > 0]
    total = pnls.sum()
    mean = pnls.mean()
    std = pnls.std() if len(pnls) > 1 else 1
    sharpe = mean / std * np.sqrt(252 * 23) if std > 0 else 0
    mfe_cap = np.mean(mfe_caps) if mfe_caps else 0

    # Hold distribution
    hold_buckets = {}
    for h in holds:
        b = f"{int(h)//60}m"
        hold_buckets[b] = hold_buckets.get(b, 0) + 1
    top = sorted(hold_buckets.items(), key=lambda x: -x[1])[:5]
    dist = " ".join(f"{b}:{n}" for b, n in top)

    return (f"    {name}: {len(pnls)}tr, {total:+.0f}t (${total*TICK_VALUE:+,.0f}), "
            f"Sh={sharpe:+.2f}, hold={holds.mean():.0f}s, MFE%={mfe_cap:.1%}\n"
            f"      holds: {dist}")


def main():
    t0 = time.time()

    all_days = sorted(f.stem for f in PROCESSED_DIR.glob("*.npz")
                      if len(f.stem) == 8 and f.stem.isdigit())
    print(f"Days: {len(all_days)}", flush=True)
    print("Loading data...", flush=True)

    cache = {}
    derived_names = None
    for day_str in all_days:
        data_dict = dict(np.load(PROCESSED_DIR / f"{day_str}.npz", allow_pickle=True))
        X_lgbm, d_names = make_features_strided(data_dict, stride=DECISION_STRIDE)
        if derived_names is None:
            derived_names = d_names
        n = len(data_dict["l1_features"])
        labels = {}
        dk = "direction_5min"
        if dk in data_dict:
            labels[dk] = data_dict[dk][:n:DECISION_STRIDE][:len(X_lgbm)].astype(np.float32)
        cache[day_str] = {
            "X_lgbm": X_lgbm, "labels": labels, "mid": data_dict["mid"],
            "l1_raw": data_dict["l1_features"],
        }
        del data_dict

    ALL_NAMES = BASE_NAMES + derived_names
    print(f"Loaded {len(cache)} days in {time.time()-t0:.0f}s", flush=True)

    print("Precomputing 30s market features...", flush=True)
    for d in all_days:
        if d in cache:
            cache[d]["mkt"] = precompute_30s_features(cache[d])

    # Walk-forward
    train_size, val_size, test_size = 16, 4, 5
    ref_thresholds = [0.12, 0.2, 0.12, 0.05, 0.3, 0.12, 0.3, 0.2, 0.1, 0.3,
                      0.25, 0.2, 0.07, 0.3, 0.2, 0.1, 0.3, 0.15, 0.25, 0.07, 0.2]

    # Collect results for all variants
    results = {name: [] for name in ["A_notime", "B_regression", "C_cutloser", "fix5m", "fix6m"]}
    fold_data = []

    i = 0
    fold = 0
    while i + train_size + val_size + test_size <= len(all_days):
        train_days = all_days[i:i+train_size]
        val_days = all_days[i+train_size:i+train_size+val_size]
        test_days = all_days[i+train_size+val_size:i+train_size+val_size+test_size]

        fold_t0 = time.time()
        print(f"\n  Fold {fold} ({test_days[0]}..{test_days[-1]}):", flush=True)

        # Train LGBM entry on TRAIN ONLY
        dk = "direction_5min"
        Xs, ys = [], []
        for d in train_days:
            if d not in cache:
                continue
            e = cache[d]
            if dk not in e["labels"]:
                continue
            y = e["labels"][dk]
            valid = ~np.isnan(y)
            Xs.append(e["X_lgbm"][valid])
            ys.append(y[valid])

        dtrain = lgb.Dataset(np.vstack(Xs), label=np.concatenate(ys), feature_name=ALL_NAMES)
        lgbm_model = lgb.train(LGBM_PARAMS, dtrain, num_boost_round=N_EST)

        threshold = calibrate_threshold_5min(lgbm_model, cache, val_days)
        ref = ref_thresholds[fold] if fold < len(ref_thresholds) else "?"
        match = "OK" if abs(threshold - ref) < 0.01 else "MISMATCH"
        print(f"    Entry: {threshold:.2f} (ref={ref}, {match})", flush=True)

        # Collect training data for all variants
        X_nt_all, X_full_all = [], []
        y_bin_all, y_reg_all, y_cut_all = [], [], []
        pnl_samples = []

        for d in train_days:
            if d not in cache:
                continue
            e = cache[d]
            scores = lgbm_model.predict(e["X_lgbm"])
            entries = find_entries_for_day(scores, e["mid"], threshold)
            if not entries:
                continue

            for _, eb, di, _, _ in entries:
                for step in range(MAX_HOLD_STEPS):
                    cb = eb + step * EXIT_DECISION_BARS
                    if cb >= len(e["mid"]):
                        break
                    pnl_samples.append(di * (e["mid"][cb] - e["mid"][eb]) / TICK_SIZE)

            nt, full, lb, lr, lc = collect_data_all_variants(
                entries, e["mid"], scores, e["mkt"], 84.0)
            if nt is not None:
                X_nt_all.append(nt)
                X_full_all.append(full)
                y_bin_all.append(lb)
                y_reg_all.append(lr)
                y_cut_all.append(lc)

        if not X_nt_all:
            print("    No data, skipping", flush=True)
            i += test_size
            fold += 1
            continue

        X_nt = np.vstack(X_nt_all)
        X_full = np.vstack(X_full_all)
        y_bin = np.concatenate(y_bin_all)
        y_reg = np.concatenate(y_reg_all)
        y_cut = np.concatenate(y_cut_all)
        pnl_std = np.std(pnl_samples) if pnl_samples else 84.0

        print(f"    Data: {len(X_nt)} samples, bin={y_bin.mean():.1%} EXIT, "
              f"cut={y_cut.mean():.1%} EXIT, pnl_std={pnl_std:.1f}", flush=True)

        # Train three exit models
        # A: No-time binary
        lgbm_A_params = {"objective": "binary", "max_depth": 4, "learning_rate": 0.03,
                         "num_leaves": 15, "verbose": -1, "n_jobs": 8, "subsample": 0.7,
                         "colsample_bytree": 0.7, "min_child_samples": 200,
                         "reg_alpha": 0.5, "reg_lambda": 3.0, "seed": 42}
        model_A = lgb.train(lgbm_A_params, lgb.Dataset(X_nt, label=y_bin,
                            feature_name=FEAT_NAMES_NOTIME), num_boost_round=200)

        # B: Regression (predict remaining upside)
        lgbm_B_params = {"objective": "regression", "max_depth": 4, "learning_rate": 0.03,
                         "num_leaves": 15, "verbose": -1, "n_jobs": 8, "subsample": 0.7,
                         "colsample_bytree": 0.7, "min_child_samples": 200,
                         "reg_alpha": 0.5, "reg_lambda": 3.0, "seed": 42}
        model_B = lgb.train(lgbm_B_params, lgb.Dataset(X_full, label=y_reg,
                            feature_name=FEAT_NAMES_FULL), num_boost_round=200)

        # C: Cut-loser binary (with time)
        model_C = lgb.train(lgbm_A_params, lgb.Dataset(X_full, label=y_cut,
                            feature_name=FEAT_NAMES_FULL), num_boost_round=200)

        # Top features per variant
        for vname, model, fnames in [("A", model_A, FEAT_NAMES_NOTIME),
                                      ("B", model_B, FEAT_NAMES_FULL),
                                      ("C", model_C, FEAT_NAMES_FULL)]:
            imp = model.feature_importance(importance_type='gain')
            top = np.argsort(imp)[::-1][:5]
            s = ", ".join(f"{fnames[j]}={imp[j]:.0f}" for j in top)
            print(f"    {vname} top: {s}", flush=True)

        # Calibrate exit thresholds on VAL
        val_data = []
        for d in val_days:
            if d not in cache:
                continue
            e = cache[d]
            scores = lgbm_model.predict(e["X_lgbm"])
            entries = find_entries_for_day(scores, e["mid"], threshold)
            if entries:
                val_data.append((entries, e["mid"], scores, e["mkt"]))

        # Quick calibration: try a few thresholds and pick best Sharpe
        best_thresh = {}
        for vname, model, inc_time, is_reg, is_cut in [
            ("A", model_A, False, False, False),
            ("B", model_B, True, True, False),
            ("C", model_C, True, False, True),
        ]:
            best_sh = -999
            best_t = 0.55
            if is_reg:
                cands = [-0.02, -0.01, 0.0, 0.005, 0.01, 0.02, 0.03, 0.05]
            else:
                cands = [0.45, 0.50, 0.52, 0.55, 0.60, 0.65, 0.70]

            for t in cands:
                daily = []
                for entries, mid, scores, mkt in val_data:
                    tr = evaluate_variant(model, entries, mid, scores, mkt, t,
                                          pnl_std, inc_time, is_reg, is_cut)
                    daily.append(sum(x["pnl_ticks"] for x in tr))
                if len(daily) < 2:
                    continue
                arr = np.array(daily)
                if arr.std() < 1e-6:
                    continue
                sh = arr.mean() / arr.std() * np.sqrt(252)
                if sh > best_sh:
                    best_sh = sh
                    best_t = t

            best_thresh[vname] = best_t

        print(f"    Thresholds: A={best_thresh['A']:.2f}, "
              f"B={best_thresh['B']:.3f}, C={best_thresh['C']:.2f}", flush=True)

        # Evaluate on TEST
        fold_trades = {k: [] for k in results}
        for d in test_days:
            if d not in cache:
                continue
            e = cache[d]
            scores = lgbm_model.predict(e["X_lgbm"])
            entries = find_entries_for_day(scores, e["mid"], threshold)
            if not entries:
                continue

            fold_trades["A_notime"].extend(evaluate_variant(
                model_A, entries, e["mid"], scores, e["mkt"],
                best_thresh["A"], pnl_std, False, False, False))
            fold_trades["B_regression"].extend(evaluate_variant(
                model_B, entries, e["mid"], scores, e["mkt"],
                best_thresh["B"], pnl_std, True, True, False))
            fold_trades["C_cutloser"].extend(evaluate_variant(
                model_C, entries, e["mid"], scores, e["mkt"],
                best_thresh["C"], pnl_std, True, False, True))
            fold_trades["fix5m"].extend(evaluate_fixed_exit(entries, e["mid"], 300))
            fold_trades["fix6m"].extend(evaluate_fixed_exit(entries, e["mid"], 360))

        for k in results:
            results[k].extend(fold_trades[k])

        for name in ["A_notime", "B_regression", "C_cutloser", "fix5m"]:
            print(fmt_trades(fold_trades[name], name), flush=True)

        fd = {"fold": fold, "test": f"{test_days[0]}..{test_days[-1]}",
              "entry_thresh": threshold}
        for k in results:
            fd[f"{k}_pnl"] = sum(t["pnl_ticks"] for t in fold_trades[k])
            fd[f"{k}_n"] = len(fold_trades[k])
        fold_data.append(fd)

        print(f"    Fold time: {time.time()-fold_t0:.0f}s", flush=True)
        i += test_size
        fold += 1

    # ========================================================================
    # Summary
    # ========================================================================
    print(f"\n{'='*70}", flush=True)
    print("  EXIT VARIANT COMPARISON (proper walk-forward)", flush=True)
    print(f"{'='*70}", flush=True)

    summary = {}
    for name, trades in results.items():
        if not trades:
            continue
        pnls = np.array([t["pnl_ticks"] for t in trades])
        holds = np.array([t["hold_s"] for t in trades])
        mfe_caps = [t["mfe_capture"] for t in trades if t["mfe"] > 0]
        total = pnls.sum()
        std = pnls.std() if len(pnls) > 1 else 1
        sharpe = pnls.mean() / std * np.sqrt(252 * 23) if std > 0 else 0
        cum = np.cumsum(pnls)
        max_dd = np.min(cum - np.maximum.accumulate(cum))

        print(f"\n  {name} ({len(pnls)} trades):", flush=True)
        print(f"    Total:  {total:+.0f} ticks (${total*TICK_VALUE:+,.0f})", flush=True)
        print(f"    Sharpe: {sharpe:+.2f}", flush=True)
        print(f"    Hold:   {holds.mean():.0f}s (std={holds.std():.0f}s)", flush=True)
        print(f"    MaxDD:  {max_dd:+.0f} ticks (${max_dd*TICK_VALUE:+,.0f})", flush=True)
        if mfe_caps:
            print(f"    MFE%%:   {np.mean(mfe_caps):.1%}", flush=True)

        summary[name] = {
            "n_trades": len(pnls),
            "total_ticks": float(total),
            "total_usd": float(total * TICK_VALUE),
            "sharpe": float(sharpe),
            "avg_hold_s": float(holds.mean()),
            "max_dd_ticks": float(max_dd),
            "mfe_capture": float(np.mean(mfe_caps)) if mfe_caps else 0,
        }

    # Save
    out = {"method": "exit_variants", "fold_results": fold_data, "summary": summary}
    out_path = Path("nq_ts_rl_work/results/rl/exit_variants_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {out_path}", flush=True)
    print(f"Total time: {time.time()-t0:.0f}s ({(time.time()-t0)/60:.1f}min)", flush=True)


if __name__ == "__main__":
    main()
