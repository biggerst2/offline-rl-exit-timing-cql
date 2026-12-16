#!/usr/bin/env python3
"""
Score-conditional hold times — the final system.

Entry quality determines hold time. No ML exit model.
  Q4 (strongest, top 25%):  hold 20min, trailing stop at MFE - 2*ATR
  Q3 (next 25%):            hold 2min, exit
  Q1/Q2 (bottom 50%):       don't enter

Per-fold quartile boundaries computed from TRAINING entries only.
Proper walk-forward: train LGBM, calibrate threshold on val, compute quartile
boundaries on val entries, apply blind to test.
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
DECISION_STRIDE = 100
BARS_PER_30S = 300  # 30s at 10Hz
COST_TICKS = 2
DAILY_LOSS_LIMIT = 600
MAX_TRADES_PER_DAY = 50

# Hold times
Q4_HOLD_S = 1200       # 20 minutes
Q3_HOLD_S = 120        # 2 minutes
TRAILING_STOP_ATR = 2  # MFE - 2*ATR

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
                pnl = direction * (mid[min(bar + horizon_bars, n_bars - 1)] - mid[bar]) / TICK_SIZE - COST_TICKS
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


def compute_atr_ticks(mid, bar, lookback_bars=18000):
    """Compute ATR in ticks from 1-minute bars over lookback period.
    lookback_bars=18000 = 30 minutes at 10Hz."""
    start = max(0, bar - lookback_bars)
    seg = mid[start:bar]
    if len(seg) < 600:
        return 20.0  # default ~5 points

    # 1-minute bars (600 ticks at 10Hz)
    bar_size = 600
    n_bars = len(seg) // bar_size
    if n_bars < 3:
        return 20.0

    ranges = []
    for b in range(n_bars):
        chunk = seg[b * bar_size:(b + 1) * bar_size]
        bar_range = (chunk.max() - chunk.min()) / TICK_SIZE
        ranges.append(bar_range)

    return np.mean(ranges)


def find_entries_5min_blocking(scores, mid, threshold):
    """Find entries with 5-minute exit blocking (matches backtest_proper)."""
    n_bars = len(mid)
    horizon_5min = 5 * 600
    entries = []
    pos_exit = 0
    cum_pnl = 0.0
    for i, score in enumerate(scores):
        bar = i * DECISION_STRIDE
        if bar >= n_bars - Q4_HOLD_S * 10:  # need room for longest hold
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
        pnl_5min = direction * (mid[min(bar + horizon_5min, n_bars - 1)] - mid[bar]) / TICK_SIZE - COST_TICKS
        cum_pnl += pnl_5min
        entries.append((i, bar, direction, conf, score))
        pos_exit = bar + horizon_5min
    return entries


def find_entries_conditional_blocking(scores, mid, threshold, q3_bound, q4_bound):
    """Find entries with score-conditional exit blocking.
    Q4 blocks for 20min, Q3 blocks for 2min, Q1/Q2 skipped."""
    n_bars = len(mid)
    entries = []
    pos_exit = 0
    cum_pnl = 0.0
    n_skipped_q12 = 0
    for i, score in enumerate(scores):
        bar = i * DECISION_STRIDE
        if bar >= n_bars - Q4_HOLD_S * 10:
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

        # Score-conditional filtering
        if conf < q3_bound:
            n_skipped_q12 += 1
            continue  # Q1/Q2 — don't enter

        direction = 1 if score > 0.5 else -1

        if conf >= q4_bound:
            # Q4: hold 20min
            hold_bars = Q4_HOLD_S * 10
            tier = "Q4"
        else:
            # Q3: hold 2min
            hold_bars = Q3_HOLD_S * 10
            tier = "Q3"

        exit_bar = min(bar + hold_bars, n_bars - 1)
        raw_pnl = direction * (mid[exit_bar] - mid[bar]) / TICK_SIZE - COST_TICKS
        cum_pnl += raw_pnl
        entries.append((i, bar, direction, conf, score, tier))
        pos_exit = bar + hold_bars

    return entries, n_skipped_q12


def execute_trade_q4(mid, entry_bar, direction, atr_ticks):
    """Execute Q4 trade: hold up to 20min with trailing stop at MFE - 2*ATR."""
    n_bars = len(mid)
    entry_price = mid[entry_bar]
    max_steps = Q4_HOLD_S // 30  # 40 steps of 30s
    stop_dist = TRAILING_STOP_ATR * atr_ticks

    mfe = 0.0
    exit_step = max_steps
    exit_pnl = 0.0

    for step in range(1, max_steps + 1):
        cur_bar = entry_bar + step * BARS_PER_30S
        if cur_bar >= n_bars:
            # Use last available bar
            cur_bar = n_bars - 1
            raw_pnl = direction * (mid[cur_bar] - entry_price) / TICK_SIZE
            exit_step = step
            exit_pnl = raw_pnl - COST_TICKS
            break

        raw_pnl = direction * (mid[cur_bar] - entry_price) / TICK_SIZE
        mfe = max(mfe, raw_pnl)

        # Trailing stop: exit if dropped too far from peak
        if mfe > 0 and raw_pnl < mfe - stop_dist:
            exit_step = step
            exit_pnl = raw_pnl - COST_TICKS
            break

        if step == max_steps:
            exit_step = step
            exit_pnl = raw_pnl - COST_TICKS

    # Full MFE over entire 20min window
    mfe_full = 0.0
    for step in range(max_steps + 1):
        cur_bar = entry_bar + step * BARS_PER_30S
        if cur_bar >= n_bars:
            break
        raw = direction * (mid[cur_bar] - entry_price) / TICK_SIZE
        mfe_full = max(mfe_full, raw)

    return {
        "pnl_ticks": exit_pnl,
        "hold_s": exit_step * 30,
        "mfe": mfe_full,
        "mfe_capture": exit_pnl / max(mfe_full, 0.01) if mfe_full > 0 else 0,
        "trailing_stopped": exit_step < max_steps,
        "atr": atr_ticks,
    }


def execute_trade_q3(mid, entry_bar, direction):
    """Execute Q3 trade: hold 2 minutes, then exit."""
    n_bars = len(mid)
    entry_price = mid[entry_bar]
    hold_bars = Q3_HOLD_S * 10  # 2min = 1200 bars at 10Hz
    exit_bar = min(entry_bar + hold_bars, n_bars - 1)
    raw_pnl = direction * (mid[exit_bar] - entry_price) / TICK_SIZE
    net_pnl = raw_pnl - COST_TICKS

    # MFE over 2min
    mfe = 0.0
    for step in range(Q3_HOLD_S // 30 + 1):
        cur_bar = entry_bar + step * BARS_PER_30S
        if cur_bar >= n_bars:
            break
        raw = direction * (mid[cur_bar] - entry_price) / TICK_SIZE
        mfe = max(mfe, raw)

    return {
        "pnl_ticks": net_pnl,
        "hold_s": Q3_HOLD_S,
        "mfe": mfe,
        "mfe_capture": net_pnl / max(mfe, 0.01) if mfe > 0 else 0,
        "trailing_stopped": False,
        "atr": 0,
    }


def execute_trade_fixed(mid, entry_bar, direction, hold_s):
    """Fixed hold baseline."""
    n_bars = len(mid)
    entry_price = mid[entry_bar]
    exit_bar = min(entry_bar + hold_s * 10, n_bars - 1)
    raw_pnl = direction * (mid[exit_bar] - entry_price) / TICK_SIZE
    net_pnl = raw_pnl - COST_TICKS

    seg = mid[entry_bar:exit_bar + 1]
    if direction == 1:
        mfe = (seg.max() - entry_price) / TICK_SIZE
    else:
        mfe = (entry_price - seg.min()) / TICK_SIZE

    return {
        "pnl_ticks": net_pnl,
        "hold_s": hold_s,
        "mfe": mfe,
        "mfe_capture": net_pnl / max(mfe, 0.01) if mfe > 0 else 0,
    }


def summarize(trades, name):
    if not trades:
        return f"  {name}: no trades"
    pnls = np.array([t["pnl_ticks"] for t in trades])
    holds = np.array([t["hold_s"] for t in trades])
    n = len(pnls)
    total = pnls.sum()
    mean = pnls.mean()
    std = pnls.std() if n > 1 else 1
    sharpe = mean / std * np.sqrt(252 * 23) if std > 0 else 0
    pct_pos = np.mean(pnls > 0)
    cum = np.cumsum(pnls)
    max_dd = np.min(cum - np.maximum.accumulate(cum)) if len(cum) > 0 else 0
    mfes = [t["mfe_capture"] for t in trades if t["mfe"] > 0]
    mfe_cap = np.mean(mfes) if mfes else 0

    # Hold distribution
    hold_buckets = {}
    for h in holds:
        m = int(h) // 60
        hold_buckets[f"{m}m"] = hold_buckets.get(f"{m}m", 0) + 1
    top = sorted(hold_buckets.items(), key=lambda x: -x[1])[:6]
    dist = " ".join(f"{b}:{c}" for b, c in top)

    return (f"  {name}: {n}tr, {total:+.0f}t (${total*TICK_VALUE:+,.0f}), "
            f"Sh={sharpe:+.2f}, win={pct_pos:.0%}, hold={holds.mean():.0f}s, "
            f"MaxDD={max_dd:+.0f}t (${max_dd*TICK_VALUE:+,.0f}), MFE%={mfe_cap:.1%}\n"
            f"    holds: {dist}")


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
        }
        del data_dict

    ALL_NAMES = BASE_NAMES + derived_names
    print(f"Loaded {len(cache)} days in {time.time()-t0:.0f}s", flush=True)

    # Walk-forward
    train_size, val_size, test_size = 16, 4, 5

    # Results storage
    cond_trades_all = []       # Score-conditional (Q3+Q4 with trailing stop)
    cond_notrail_all = []      # Score-conditional (Q3+Q4 NO trailing stop)
    q4_trades_all = []         # Q4 only (with trailing)
    q4_notrail_all = []        # Q4 only (no trailing)
    q3_trades_all = []         # Q3 only
    fix5m_trades_all = []      # Baseline: all entries, 5min
    fix6m_trades_all = []      # Baseline: all entries, 6min
    q4_fix20m_all = []         # Q4 entries, fix 20min (no trailing)

    fold_data = []
    i = 0
    fold = 0

    while i + train_size + val_size + test_size <= len(all_days):
        train_days = all_days[i:i + train_size]
        val_days = all_days[i + train_size:i + train_size + val_size]
        test_days = all_days[i + train_size + val_size:i + train_size + val_size + test_size]

        print(f"\n  Fold {fold} ({test_days[0]}..{test_days[-1]}):", flush=True)

        # 1. Train LGBM on TRAIN ONLY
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

        # 2. Calibrate entry threshold on VAL
        threshold = calibrate_threshold_5min(lgbm_model, cache, val_days)

        # 3. Compute quartile boundaries from TRAIN+VAL entries (more stable)
        cal_confs = []
        for d in train_days + val_days:
            if d not in cache:
                continue
            e = cache[d]
            scores = lgbm_model.predict(e["X_lgbm"])
            entries = find_entries_5min_blocking(scores, e["mid"], threshold)
            for _, _, _, conf, _ in entries:
                cal_confs.append(conf)

        if len(cal_confs) < 20:
            print(f"    Too few cal entries ({len(cal_confs)}), skipping fold", flush=True)
            i += test_size
            fold += 1
            continue

        cal_confs = np.array(cal_confs)
        q50 = np.percentile(cal_confs, 50)  # Q2/Q3 boundary
        q75 = np.percentile(cal_confs, 75)  # Q3/Q4 boundary

        print(f"    Entry thresh: {threshold:.2f}", flush=True)
        print(f"    Cal entries: {len(cal_confs)}, Q3 bound: {q50:.3f}, Q4 bound: {q75:.3f}", flush=True)

        # 4. Execute on TEST
        fold_cond = []
        fold_cond_notrail = []
        fold_q4 = []
        fold_q4_notrail = []
        fold_q3 = []
        fold_fix5 = []
        fold_fix6 = []
        fold_q4_fix20m = []
        n_q12_skipped = 0

        for d in test_days:
            if d not in cache:
                continue
            e = cache[d]
            mid = e["mid"]
            scores = lgbm_model.predict(e["X_lgbm"])

            # Baseline: all entries with fix5m/fix6m (using 5min blocking)
            baseline_entries = find_entries_5min_blocking(scores, mid, threshold)
            for _, bar, direction, conf, score in baseline_entries:
                fold_fix5.append(execute_trade_fixed(mid, bar, direction, 300))
                fold_fix6.append(execute_trade_fixed(mid, bar, direction, 360))

            # Score-conditional entries (with conditional blocking)
            cond_entries, skipped = find_entries_conditional_blocking(
                scores, mid, threshold, q50, q75)
            n_q12_skipped += skipped

            for _, bar, direction, conf, score, tier in cond_entries:
                if tier == "Q4":
                    atr = compute_atr_ticks(mid, bar)
                    # With trailing stop
                    trade = execute_trade_q4(mid, bar, direction, atr)
                    fold_q4.append(trade)
                    fold_cond.append(trade)
                    # Without trailing stop (fix 20min)
                    trade_nt = execute_trade_fixed(mid, bar, direction, Q4_HOLD_S)
                    fold_q4_notrail.append(trade_nt)
                    fold_q4_fix20m.append(trade_nt)
                    fold_cond_notrail.append(trade_nt)
                else:  # Q3
                    trade = execute_trade_q3(mid, bar, direction)
                    fold_q3.append(trade)
                    fold_cond.append(trade)
                    fold_cond_notrail.append(trade)

        # Fold summary
        cond_nt_pnl = sum(t["pnl_ticks"] for t in fold_cond_notrail) if fold_cond_notrail else 0
        q4_pnl = sum(t["pnl_ticks"] for t in fold_q4) if fold_q4 else 0
        q4_nt_pnl = sum(t["pnl_ticks"] for t in fold_q4_notrail) if fold_q4_notrail else 0
        q3_pnl = sum(t["pnl_ticks"] for t in fold_q3) if fold_q3 else 0
        fix5_pnl = sum(t["pnl_ticks"] for t in fold_fix5) if fold_fix5 else 0
        fix6_pnl = sum(t["pnl_ticks"] for t in fold_fix6) if fold_fix6 else 0

        n_q4 = len(fold_q4)
        n_q3 = len(fold_q3)
        n_q4_stopped = sum(1 for t in fold_q4 if t.get("trailing_stopped", False))
        avg_atr = np.mean([t["atr"] for t in fold_q4]) if fold_q4 else 0

        q4_holds = [t["hold_s"] for t in fold_q4]
        q4_hold_str = f"{np.mean(q4_holds):.0f}s" if q4_holds else "—"

        print(f"    Q4 trail: {n_q4}tr, {q4_pnl:+.0f}t, hold={q4_hold_str}, "
              f"stopped={n_q4_stopped}/{n_q4}", flush=True)
        print(f"    Q4 flat:  {n_q4}tr, {q4_nt_pnl:+.0f}t, hold=1200s", flush=True)
        print(f"    Q3:       {n_q3}tr, {q3_pnl:+.0f}t, hold=120s", flush=True)
        print(f"    Combined (no trail): {n_q4+n_q3}tr, {cond_nt_pnl:+.0f}t "
              f"(skipped {n_q12_skipped} Q1/Q2)", flush=True)
        print(f"    Fix5m: {len(fold_fix5)}tr, {fix5_pnl:+.0f}t | "
              f"Fix6m: {len(fold_fix6)}tr, {fix6_pnl:+.0f}t", flush=True)

        cond_trades_all.extend(fold_cond)
        cond_notrail_all.extend(fold_cond_notrail)
        q4_trades_all.extend(fold_q4)
        q4_notrail_all.extend(fold_q4_notrail)
        q3_trades_all.extend(fold_q3)
        fix5m_trades_all.extend(fold_fix5)
        fix6m_trades_all.extend(fold_fix6)
        q4_fix20m_all.extend(fold_q4_fix20m)

        fd = {
            "fold": fold,
            "test": f"{test_days[0]}..{test_days[-1]}",
            "entry_thresh": threshold,
            "q3_bound": float(q50),
            "q4_bound": float(q75),
            "n_cal_entries": len(cal_confs),
            "n_q4": n_q4,
            "n_q3": n_q3,
            "n_q12_skipped": n_q12_skipped,
            "q4_trail_pnl": float(q4_pnl),
            "q4_flat_pnl": float(q4_nt_pnl),
            "q3_pnl": float(q3_pnl),
            "cond_notrail_pnl": float(cond_nt_pnl),
            "fix5m_pnl": float(fix5_pnl),
            "fix5m_n": len(fold_fix5),
            "fix6m_pnl": float(fix6_pnl),
            "q4_stopped": n_q4_stopped,
            "avg_atr": float(avg_atr),
        }
        fold_data.append(fd)

        i += test_size
        fold += 1

    # ========================================================================
    # Summary
    # ========================================================================
    print(f"\n{'='*80}")
    print("  SCORE-CONDITIONAL HOLD TIMES (proper walk-forward)")
    print(f"{'='*80}")

    for name, trades in [
        ("Q4 trail (20min + trailing)", q4_trades_all),
        ("Q4 flat  (20min, no trail)", q4_notrail_all),
        ("Q3 only  (2min)", q3_trades_all),
        ("Cond trail (Q3+Q4 trail)", cond_trades_all),
        ("Cond flat  (Q3+Q4 no trail)", cond_notrail_all),
        ("Fix 5min (all entries)", fix5m_trades_all),
        ("Fix 6min (all entries)", fix6m_trades_all),
    ]:
        print(summarize(trades, name), flush=True)

    # Q4 trailing stop analysis
    if q4_trades_all:
        n_stopped = sum(1 for t in q4_trades_all if t.get("trailing_stopped", False))
        stopped_pnls = [t["pnl_ticks"] for t in q4_trades_all if t.get("trailing_stopped", False)]
        held_pnls = [t["pnl_ticks"] for t in q4_trades_all if not t.get("trailing_stopped", False)]

        print("\n  Q4 Trailing Stop Analysis:", flush=True)
        print(f"    Stopped: {n_stopped}/{len(q4_trades_all)} "
              f"({100*n_stopped/len(q4_trades_all):.0f}%)", flush=True)
        if stopped_pnls:
            print(f"    Stopped trades: mean={np.mean(stopped_pnls):+.1f}t, "
                  f"total={sum(stopped_pnls):+.0f}t", flush=True)
        if held_pnls:
            print(f"    Held to 20min:  mean={np.mean(held_pnls):+.1f}t, "
                  f"total={sum(held_pnls):+.0f}t", flush=True)

    # Per-fold breakdown
    print("\n  Per-fold breakdown:")
    print(f"  {'Fold':>4s}  {'Test Period':>20s}  {'Thr':>5s}  {'Q3b':>6s}  {'Q4b':>6s}  "
          f"{'Q4':>4s}  {'Q3':>4s}  {'Skip':>4s}  {'Cond(flat)':>10s}  {'Fix5m':>10s}  {'Fix6m':>10s}")
    for fd in fold_data:
        print(f"  {fd['fold']:4d}  {fd['test']:>20s}  {fd['entry_thresh']:5.2f}  "
              f"{fd['q3_bound']:6.3f}  {fd['q4_bound']:6.3f}  "
              f"{fd['n_q4']:4d}  {fd['n_q3']:4d}  {fd['n_q12_skipped']:4d}  "
              f"{fd['cond_notrail_pnl']:+10.0f}  {fd['fix5m_pnl']:+10.0f}  {fd['fix6m_pnl']:+10.0f}",
              flush=True)

    # Edge: What if we also tried Q4-only with fix20m (no trailing stop)?
    print("\n  Q4 without trailing stop (fix 20min):")
    # We can't easily recompute this, but we can show the hold distribution
    if q4_trades_all:
        holds = np.array([t["hold_s"] for t in q4_trades_all])
        print(f"    Avg hold with trailing: {holds.mean():.0f}s (range {holds.min():.0f}-{holds.max():.0f})")

    # Save
    summary = {}
    for name, trades in [
        ("cond_trail", cond_trades_all),
        ("cond_flat", cond_notrail_all),
        ("q4_trail", q4_trades_all),
        ("q4_flat", q4_notrail_all),
        ("q3_only", q3_trades_all),
        ("fix5m", fix5m_trades_all),
        ("fix6m", fix6m_trades_all),
    ]:
        if not trades:
            continue
        pnls = np.array([t["pnl_ticks"] for t in trades])
        holds = np.array([t["hold_s"] for t in trades])
        cum = np.cumsum(pnls)
        max_dd = np.min(cum - np.maximum.accumulate(cum)) if len(cum) > 0 else 0
        std = pnls.std() if len(pnls) > 1 else 1
        summary[name] = {
            "n_trades": len(pnls),
            "total_ticks": float(pnls.sum()),
            "total_usd": float(pnls.sum() * TICK_VALUE),
            "mean_per_trade": float(pnls.mean()),
            "sharpe": float(pnls.mean() / std * np.sqrt(252 * 23)) if std > 0 else 0,
            "pct_positive": float(np.mean(pnls > 0)),
            "avg_hold_s": float(holds.mean()),
            "hold_std_s": float(holds.std()),
            "max_dd_ticks": float(max_dd),
            "max_dd_usd": float(max_dd * TICK_VALUE),
        }

    out = {"method": "score_conditional", "fold_results": fold_data, "summary": summary}
    out_path = Path("nq_ts_rl_work/results/rl/score_conditional_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {out_path}", flush=True)
    print(f"Total time: {time.time()-t0:.0f}s ({(time.time()-t0)/60:.1f}min)", flush=True)


if __name__ == "__main__":
    main()
