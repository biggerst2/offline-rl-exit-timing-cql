#!/usr/bin/env python3
"""
Step 4a: Hold-time grid search with PROPER walk-forward methodology.

Answers the question: what is the optimal fixed hold time?
If PnL increases monotonically with hold time, the 5min horizon was wrong.
If there's a peak, RL should target exits before the peak on losers.

Methodology (matching backtest_proper.py):
  - LGBM trained on TRAIN days only (NOT train+val)
  - Threshold calibrated on VAL days (genuinely OOS)
  - Evaluated on TEST days
  - confidence = |score - 0.5|, threshold on confidence
  - Single position enforcement (no overlapping trades)
  - 2-tick round-trip cost
  - Daily circuit breaker at -600 ticks
  - Walk-forward: 16 train + 4 val + 5 test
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
COST_TICKS = 2
DECISION_STRIDE = 100   # base data is 100ms; stride=100 → 10s decisions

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

# Same threshold candidates as backtest_proper.py
THRESH_CANDIDATES = [0.05, 0.07, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]

# Hold times to test (in minutes) — 1-minute resolution from 3 to 20
HOLD_MINUTES = list(range(3, 21))

# Daily circuit breaker
DAILY_LOSS_LIMIT = 600  # ticks
MAX_TRADES_PER_DAY = 50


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


def simulate_day_from_scores(scores, mid, horizon_bars, threshold):
    """Simulate one day given pre-computed scores.

    Uses confidence = |score - 0.5| for threshold (matching backtest_proper.py).
    Single position, daily circuit breaker, max trades limit.
    """
    n_bars = len(mid)
    trades = []
    position_exit_bar = 0
    daily_cum_pnl = 0.0

    for i, score in enumerate(scores):
        bar_idx = i * DECISION_STRIDE

        if bar_idx >= n_bars - horizon_bars:
            break
        if bar_idx < position_exit_bar:
            continue
        if daily_cum_pnl <= -DAILY_LOSS_LIMIT:
            break
        if len(trades) >= MAX_TRADES_PER_DAY:
            break

        confidence = abs(score - 0.5)
        if confidence < threshold:
            continue

        direction = 1 if score > 0.5 else -1
        entry_price = mid[bar_idx]

        exit_bar = bar_idx + horizon_bars
        exit_price = mid[min(exit_bar, n_bars - 1)]

        raw_pnl = direction * (exit_price - entry_price) / TICK_SIZE
        net_pnl = raw_pnl - COST_TICKS

        trades.append(net_pnl)
        position_exit_bar = exit_bar
        daily_cum_pnl += net_pnl

    return trades


def calibrate_threshold(scores_by_day, mids_by_day, horizon_bars):
    """Pick threshold on val days by maximizing daily Sharpe."""
    best_sharpe = -999.0
    best_thresh = 0.15

    for thresh in THRESH_CANDIDATES:
        daily_pnls = []
        for scores, mid in zip(scores_by_day, mids_by_day):
            trade_pnls = simulate_day_from_scores(scores, mid, horizon_bars, thresh)
            daily_pnls.append(sum(trade_pnls))

        if len(daily_pnls) < 2:
            continue

        arr = np.array(daily_pnls)
        std = arr.std()
        if std < 1e-8:
            continue
        sharpe = arr.mean() / std * np.sqrt(252)

        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_thresh = thresh

    return best_thresh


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

        cache[day_str] = {
            "X_lgbm": X_lgbm,
            "labels": labels,
            "mid": data_dict["mid"],
        }
        del data_dict

    ALL_NAMES = BASE_NAMES + derived_names
    print(f"Loaded {len(cache)} days, {len(ALL_NAMES)} features "
          f"in {time.time()-t0:.0f}s", flush=True)

    # Walk-forward
    train_size = 16
    val_size = 4
    test_size = 5

    # Results storage
    results = {h: {"fold_pnls": [], "fold_trades": [], "fold_thresholds": [],
                    "all_pnls": []}
               for h in HOLD_MINUTES}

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

        # Pre-compute scores for val and test days (once per fold)
        val_scores_list = []
        val_mids_list = []
        for d in val_days:
            if d not in cache:
                continue
            e = cache[d]
            scores = lgbm_model.predict(e["X_lgbm"])
            val_scores_list.append(scores)
            val_mids_list.append(e["mid"])

        test_scores_list = []
        test_mids_list = []
        for d in test_days:
            if d not in cache:
                continue
            e = cache[d]
            scores = lgbm_model.predict(e["X_lgbm"])
            test_scores_list.append(scores)
            test_mids_list.append(e["mid"])

        # ---- For each hold time: calibrate + evaluate ----
        line_parts = []
        for hold_min in HOLD_MINUTES:
            # 1 minute = 60s. Base data = 100ms. So 1 min = 600 bars.
            horizon_bars = hold_min * 600

            threshold = calibrate_threshold(
                val_scores_list, val_mids_list, horizon_bars)

            fold_pnls = []
            n_trades = 0
            for scores, mid in zip(test_scores_list, test_mids_list):
                day_pnls = simulate_day_from_scores(
                    scores, mid, horizon_bars, threshold)
                fold_pnls.extend(day_pnls)
                n_trades += len(day_pnls)

            fold_pnl = sum(fold_pnls)
            results[hold_min]["fold_pnls"].append(fold_pnl)
            results[hold_min]["fold_trades"].append(n_trades)
            results[hold_min]["fold_thresholds"].append(threshold)
            results[hold_min]["all_pnls"].extend(fold_pnls)

            if hold_min in [3, 5, 7, 10, 11, 12, 13, 14, 15, 20]:
                line_parts.append(f"{hold_min}m:{fold_pnl:+.0f}")

        print(f"    {' | '.join(line_parts)}", flush=True)
        print(f"    Fold time: {time.time()-fold_t0:.0f}s", flush=True)

        i += test_size
        fold += 1

    # ========================================================================
    # Summary
    # ========================================================================
    print(f"\n{'='*70}", flush=True)
    print("  HOLD-TIME GRID SEARCH RESULTS (proper walk-forward)", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"\n  {'Hold':>6s}  {'Trades':>7s}  {'Total':>10s}  {'Mean':>8s}  "
          f"{'Sharpe':>7s}  {'Win%':>5s}  {'MaxDD':>8s}  {'$Total':>10s}", flush=True)
    print(f"  {'-'*6}  {'-'*7}  {'-'*10}  {'-'*8}  {'-'*7}  "
          f"{'-'*5}  {'-'*8}  {'-'*10}", flush=True)

    summary = {}
    for hold_min in HOLD_MINUTES:
        pnls = np.array(results[hold_min]["all_pnls"])
        if len(pnls) == 0:
            continue
        total = pnls.sum()
        n_trades = len(pnls)
        mean = pnls.mean()
        std = pnls.std()
        sharpe = mean / std * np.sqrt(252 * 23) if std > 0 else 0
        pct_pos = (pnls > 0).mean()
        cum_pnl = np.cumsum(pnls)
        max_dd = np.min(cum_pnl - np.maximum.accumulate(cum_pnl))

        print(f"  {hold_min:4d}min  {n_trades:7d}  {total:+10.0f}  "
              f"{mean:+8.2f}  {sharpe:+7.2f}  {pct_pos:5.1%}  "
              f"{max_dd:+8.0f}  ${total * TICK_VALUE:+10,.0f}", flush=True)

        summary[hold_min] = {
            "n_trades": int(n_trades),
            "total_ticks": float(total),
            "mean_per_trade": float(mean),
            "sharpe": float(sharpe),
            "pct_positive": float(pct_pos),
            "max_dd_ticks": float(max_dd),
            "total_usd": float(total * TICK_VALUE),
            "fold_pnls": [float(x) for x in results[hold_min]["fold_pnls"]],
            "fold_trades": results[hold_min]["fold_trades"],
            "fold_thresholds": results[hold_min]["fold_thresholds"],
        }

    # Monotonicity analysis
    if len(summary) >= 2:
        totals = [(h, summary[h]["total_ticks"]) for h in HOLD_MINUTES if h in summary]
        best_hold = max(totals, key=lambda x: x[1])
        print(f"\n  Best hold: {best_hold[0]}min "
              f"({best_hold[1]:+.0f} ticks, "
              f"${best_hold[1] * TICK_VALUE:+,.0f}, "
              f"Sharpe {summary[best_hold[0]]['sharpe']:+.2f})", flush=True)

        vals = [t for _, t in totals]
        is_increasing = all(vals[j] <= vals[j+1] for j in range(len(vals)-1))
        if is_increasing:
            print("\n  >>> MONOTONIC: PnL increases with hold time", flush=True)
            print("  >>> The 5min horizon was too short", flush=True)
            print("  >>> Need even longer holds or a different signal", flush=True)
            print("  >>> RL adds no value — just use longer fixed exit", flush=True)
        else:
            # Find peak
            peak_hold = max(totals, key=lambda x: x[1])[0]
            print(f"\n  >>> PEAK at {peak_hold}min", flush=True)
            print("  >>> Folds after peak degrade:", flush=True)
            for h in HOLD_MINUTES:
                if h in summary and h > peak_hold:
                    diff = summary[h]["total_ticks"] - summary[peak_hold]["total_ticks"]
                    print(f"      {h}min: {diff:+.0f} ticks vs peak", flush=True)
            print(f"  >>> RL target: MAX_HOLD > {peak_hold}min, "
                  f"learn to exit losers early", flush=True)

    # Save
    out_dir = Path("nq_ts_rl_work/results/rl")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "hold_grid_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved to {out_dir / 'hold_grid_results.json'}", flush=True)
    print(f"Total time: {time.time()-t0:.0f}s ({(time.time()-t0)/60:.1f}min)", flush=True)


if __name__ == "__main__":
    main()
