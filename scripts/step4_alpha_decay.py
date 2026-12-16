#!/usr/bin/env python3
"""
Alpha decay curve: average forward return at each 30s interval after entry,
stratified by LGBM entry score strength (quartiles).

Answers: when does the entry signal's alpha exhaust?
- If alpha peaks at 3min and decays to zero by 6min → fix6m near-optimal
- If alpha stays positive until 12min with high variance → ML exit has room
- If strong signals have longer half-lives → exit rule = f(entry score), no ML needed

Uses proper walk-forward: LGBM trained on train only, threshold on val, entries on test.
Tracks PnL at every 30s tick from entry to 30min (or end of day).
"""
import json
import time
import sys
from pathlib import Path
import numpy as np
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nq_ts_rl_work.src.features.derived_features import compute_all_derived

PROCESSED_DIR = Path("nq_ts_rl_work/data/processed")
TICK_SIZE = 0.25
TICK_VALUE = 5.0
DECISION_STRIDE = 100
MAX_FORWARD_S = 1800  # 30 minutes
MAX_FORWARD_STEPS = MAX_FORWARD_S // 30  # 60 steps of 30s each
COST_TICKS = 2
DAILY_LOSS_LIMIT = 600
MAX_TRADES_PER_DAY = 50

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


def find_entries_for_day(scores, mid, threshold):
    """Find entries using 5min exit for blocking (same as backtest_proper)."""
    n_bars = len(mid)
    horizon_5min = 5 * 600
    entries = []
    pos_exit = 0
    cum_pnl = 0.0
    for i, score in enumerate(scores):
        bar = i * DECISION_STRIDE
        # Need enough room for 30min forward tracking
        if bar >= n_bars - MAX_FORWARD_S * 10:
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
        pnl_5min = direction * (mid[min(exit_bar_5min, n_bars - 1)] - mid[bar]) / TICK_SIZE - COST_TICKS
        cum_pnl += pnl_5min
        entries.append((i, bar, direction, conf, score))
        pos_exit = exit_bar_5min
    return entries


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

    # Walk-forward: collect (conf_quartile, pnl_curve[0..MAX_FORWARD_STEPS]) for each trade
    train_size, val_size, test_size = 16, 4, 5
    BARS_PER_30S = 300  # 30 seconds at 10Hz

    # Storage: list of (conf, direction, pnl_path_ticks[60 steps])
    all_trades = []

    i = 0
    fold = 0
    while i + train_size + val_size + test_size <= len(all_days):
        train_days = all_days[i:i + train_size]
        val_days = all_days[i + train_size:i + train_size + val_size]
        test_days = all_days[i + train_size + val_size:i + train_size + val_size + test_size]

        # Train LGBM on TRAIN ONLY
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

        fold_trades = 0
        for d in test_days:
            if d not in cache:
                continue
            e = cache[d]
            mid = e["mid"]
            scores = lgbm_model.predict(e["X_lgbm"])
            entries = find_entries_for_day(scores, mid, threshold)

            for _, entry_bar, direction, conf, score in entries:
                # Build PnL path at every 30s interval (no cost — raw directional return)
                pnl_path = np.full(MAX_FORWARD_STEPS + 1, np.nan, dtype=np.float64)
                pnl_path[0] = 0.0  # t=0

                for step in range(1, MAX_FORWARD_STEPS + 1):
                    cur_bar = entry_bar + step * BARS_PER_30S
                    if cur_bar >= len(mid):
                        break
                    pnl_path[step] = direction * (mid[cur_bar] - mid[entry_bar]) / TICK_SIZE

                all_trades.append((conf, pnl_path))
                fold_trades += 1

        print(f"  Fold {fold} ({test_days[0]}..{test_days[-1]}): "
              f"thresh={threshold:.2f}, {fold_trades} trades", flush=True)

        i += test_size
        fold += 1

    print(f"\nTotal trades: {len(all_trades)}", flush=True)
    print(f"Data collection: {time.time()-t0:.0f}s", flush=True)

    # ========================================================================
    # Stratify by entry confidence quartiles
    # ========================================================================
    confs = np.array([t[0] for t in all_trades])
    paths = np.array([t[1] for t in all_trades])  # (N, 61)

    # Quartile boundaries
    q25, q50, q75 = np.percentile(confs, [25, 50, 75])
    print(f"\nConfidence quartiles: Q1<{q25:.3f}, Q2<{q50:.3f}, Q3<{q75:.3f}, Q4>={q75:.3f}")
    print(f"  Q1: conf in [0, {q25:.3f})  — weakest signals")
    print(f"  Q2: conf in [{q25:.3f}, {q50:.3f})")
    print(f"  Q3: conf in [{q50:.3f}, {q75:.3f})")
    print(f"  Q4: conf in [{q75:.3f}, max]  — strongest signals")

    quartile_labels = ["Q1 (weakest)", "Q2", "Q3", "Q4 (strongest)"]
    quartile_masks = [
        confs < q25,
        (confs >= q25) & (confs < q50),
        (confs >= q50) & (confs < q75),
        confs >= q75,
    ]

    time_axis = np.arange(MAX_FORWARD_STEPS + 1) * 30 / 60  # minutes

    # ========================================================================
    # Compute stats per quartile
    # ========================================================================
    print(f"\n{'='*80}")
    print("  ALPHA DECAY CURVE — Raw PnL (ticks) at each 30s interval after entry")
    print(f"{'='*80}")

    quartile_means = []
    quartile_stds = []
    quartile_medians = []
    quartile_counts = []

    for qi, (label, mask) in enumerate(zip(quartile_labels, quartile_masks)):
        sub = paths[mask]
        n = len(sub)
        quartile_counts.append(n)

        # Mean PnL at each step (ignoring NaN for trades that run out of data)
        means = np.nanmean(sub, axis=0)
        stds = np.nanstd(sub, axis=0)
        medians = np.nanmedian(sub, axis=0)
        valid_counts = np.sum(~np.isnan(sub), axis=0)

        quartile_means.append(means)
        quartile_stds.append(stds)
        quartile_medians.append(medians)

        print(f"\n  {label} ({n} trades):")
        print(f"  {'Time':>6s}  {'Mean':>8s}  {'Median':>8s}  {'Std':>8s}  {'N':>6s}  {'Sharpe':>8s}")
        for step in [0, 2, 4, 6, 10, 14, 20, 30, 40, 50, 60]:
            if step > MAX_FORWARD_STEPS:
                break
            t_min = step * 30 / 60
            m = means[step]
            med = medians[step]
            s = stds[step]
            vc = valid_counts[step]
            # Per-trade Sharpe at this horizon (annualized doesn't make sense, just mean/std)
            sh = m / s if s > 0 else 0
            print(f"  {t_min:5.1f}m  {m:+8.2f}  {med:+8.2f}  {s:8.2f}  {vc:6d}  {sh:+8.4f}")

    # ========================================================================
    # Key metrics: alpha peak, zero crossing, half-life
    # ========================================================================
    print(f"\n{'='*80}")
    print("  ALPHA DIAGNOSTICS")
    print(f"{'='*80}")

    for qi, (label, means) in enumerate(zip(quartile_labels, quartile_means)):
        # Find peak (max mean PnL)
        valid = ~np.isnan(means)
        valid_means = np.where(valid, means, -np.inf)
        peak_step = np.argmax(valid_means)
        peak_time = peak_step * 30 / 60
        peak_val = means[peak_step]

        # Find first zero crossing after peak
        zero_cross = None
        for s in range(peak_step + 1, MAX_FORWARD_STEPS + 1):
            if np.isnan(means[s]):
                break
            if means[s] <= 0:
                zero_cross = s * 30 / 60
                break

        # Half-life: when does mean drop to peak/2?
        half_life = None
        half_val = peak_val / 2
        for s in range(peak_step + 1, MAX_FORWARD_STEPS + 1):
            if np.isnan(means[s]):
                break
            if means[s] <= half_val:
                half_life = s * 30 / 60
                break

        # Value at key horizons
        v5m = means[10] if not np.isnan(means[10]) else 0  # 5min = step 10
        v6m = means[12] if not np.isnan(means[12]) else 0  # 6min = step 12
        v10m = means[20] if not np.isnan(means[20]) else 0
        v15m = means[30] if not np.isnan(means[30]) else 0
        v20m = means[40] if not np.isnan(means[40]) else 0
        v30m = means[60] if 60 <= MAX_FORWARD_STEPS and not np.isnan(means[60]) else 0

        print(f"\n  {label} ({quartile_counts[qi]} trades):")
        print(f"    Peak:       {peak_val:+.2f} ticks at {peak_time:.1f}min")
        print(f"    Half-life:  {f'{half_life:.1f}min' if half_life else 'never (still above peak/2 at 30min)'}")
        print(f"    Zero cross: {f'{zero_cross:.1f}min' if zero_cross else 'never (stays positive)'}")
        print(f"    At  5min:   {v5m:+.2f} ticks")
        print(f"    At  6min:   {v6m:+.2f} ticks")
        print(f"    At 10min:   {v10m:+.2f} ticks")
        print(f"    At 15min:   {v15m:+.2f} ticks")
        print(f"    At 20min:   {v20m:+.2f} ticks")
        print(f"    At 30min:   {v30m:+.2f} ticks")

    # ========================================================================
    # Also compute: ALL trades combined
    # ========================================================================
    all_means = np.nanmean(paths, axis=0)
    all_stds = np.nanstd(paths, axis=0)
    peak_step_all = np.nanargmax(all_means)
    peak_time_all = peak_step_all * 30 / 60
    peak_val_all = all_means[peak_step_all]

    print(f"\n  ALL TRADES ({len(all_trades)} trades):")
    print(f"    Peak:       {peak_val_all:+.2f} ticks at {peak_time_all:.1f}min")
    for step, label in [(6, "3min"), (10, "5min"), (12, "6min"), (20, "10min"),
                         (30, "15min"), (40, "20min"), (60, "30min")]:
        if step <= MAX_FORWARD_STEPS:
            m = all_means[step]
            s = all_stds[step]
            sh = m / s if s > 0 else 0
            print(f"    At {label:>5s}:  {m:+.2f} ticks (std={s:.1f}, hit_rate={sh:+.4f})")

    # ========================================================================
    # Incremental return (alpha per 30s interval)
    # ========================================================================
    print(f"\n{'='*80}")
    print("  INCREMENTAL ALPHA (return in each 30s interval, not cumulative)")
    print(f"{'='*80}")

    for qi, (label, means) in enumerate(zip(quartile_labels, quartile_means)):
        incremental = np.diff(means)
        print(f"\n  {label}:")
        print(f"  {'Interval':>12s}  {'Incr Return':>12s}  {'Cumulative':>12s}")
        for s in range(min(40, len(incremental))):
            t_start = s * 0.5
            t_end = (s + 1) * 0.5
            inc = incremental[s] if not np.isnan(incremental[s]) else 0
            cum = means[s + 1] if not np.isnan(means[s + 1]) else 0
            marker = " <-- peak" if s + 1 == np.nanargmax(means) else ""
            marker = " <-- NEGATIVE" if inc < -0.1 and s > 0 else marker
            print(f"  {t_start:4.1f}-{t_end:4.1f}m  {inc:+12.3f}  {cum:+12.2f}{marker}")

    # ========================================================================
    # Plot
    # ========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    colors = ["#e74c3c", "#e67e22", "#2ecc71", "#2980b9"]

    # Plot 1: Mean PnL curves by quartile
    ax = axes[0, 0]
    for qi, (label, means) in enumerate(zip(quartile_labels, quartile_means)):
        ax.plot(time_axis, means, color=colors[qi], linewidth=2, label=f"{label} (n={quartile_counts[qi]})")
        ax.fill_between(time_axis, means - quartile_stds[qi] / np.sqrt(quartile_counts[qi]),
                        means + quartile_stds[qi] / np.sqrt(quartile_counts[qi]),
                        color=colors[qi], alpha=0.15)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.axhline(y=2, color="gray", linestyle=":", alpha=0.3, label="2-tick cost")
    ax.axvline(x=5, color="gray", linestyle=":", alpha=0.3)
    ax.axvline(x=6, color="gray", linestyle=":", alpha=0.3)
    ax.set_xlabel("Minutes after entry")
    ax.set_ylabel("Mean PnL (ticks, no cost)")
    ax.set_title("Alpha Decay Curve — Mean PnL by Entry Confidence Quartile")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 30)

    # Plot 2: Median PnL curves
    ax = axes[0, 1]
    for qi, (label, medians) in enumerate(zip(quartile_labels, quartile_medians)):
        ax.plot(time_axis, medians, color=colors[qi], linewidth=2, label=f"{label}")
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.axvline(x=5, color="gray", linestyle=":", alpha=0.3)
    ax.axvline(x=6, color="gray", linestyle=":", alpha=0.3)
    ax.set_xlabel("Minutes after entry")
    ax.set_ylabel("Median PnL (ticks, no cost)")
    ax.set_title("Alpha Decay Curve — Median PnL by Quartile")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 30)

    # Plot 3: Incremental alpha (per-interval return)
    ax = axes[1, 0]
    for qi, (label, means) in enumerate(zip(quartile_labels, quartile_means)):
        incremental = np.diff(means)
        t_inc = (np.arange(len(incremental)) + 0.5) * 30 / 60
        # Smooth with 3-step moving average
        kernel = np.ones(3) / 3
        smoothed = np.convolve(incremental, kernel, mode='same')
        ax.plot(t_inc, smoothed, color=colors[qi], linewidth=1.5, label=f"{label}")
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.axvline(x=5, color="gray", linestyle=":", alpha=0.3)
    ax.axvline(x=6, color="gray", linestyle=":", alpha=0.3)
    ax.set_xlabel("Minutes after entry")
    ax.set_ylabel("Incremental return per 30s (ticks)")
    ax.set_title("Incremental Alpha per 30s Interval (3-step MA)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 30)

    # Plot 4: Std deviation (growing uncertainty)
    ax = axes[1, 1]
    for qi, (label, stds) in enumerate(zip(quartile_labels, quartile_stds)):
        ax.plot(time_axis, stds, color=colors[qi], linewidth=2, label=f"{label}")
    ax.set_xlabel("Minutes after entry")
    ax.set_ylabel("Std Dev of PnL (ticks)")
    ax.set_title("PnL Dispersion Growth Over Time")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 30)

    plt.tight_layout()
    out_path = "nq_ts_rl_work/results/rl/alpha_decay_curve.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to {out_path}")

    # ========================================================================
    # Also plot zoomed 0-10min
    # ========================================================================
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes2[0]
    for qi, (label, means) in enumerate(zip(quartile_labels, quartile_means)):
        ax.plot(time_axis, means, color=colors[qi], linewidth=2.5, label=f"{label} (n={quartile_counts[qi]})")
        se = quartile_stds[qi] / np.sqrt(quartile_counts[qi])
        ax.fill_between(time_axis, means - 1.96 * se, means + 1.96 * se,
                        color=colors[qi], alpha=0.15)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.axhline(y=2, color="orange", linestyle="--", alpha=0.4, label="2-tick cost line")
    for x in [3, 5, 6, 8, 10]:
        ax.axvline(x=x, color="gray", linestyle=":", alpha=0.2)
    ax.set_xlabel("Minutes after entry", fontsize=12)
    ax.set_ylabel("Mean PnL (ticks, no cost)", fontsize=12)
    ax.set_title("Alpha Decay — Zoomed 0-10min (95% CI)", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 10)

    # Hit rate (% positive) at each step
    ax = axes2[1]
    for qi, (label, mask) in enumerate(zip(quartile_labels, quartile_masks)):
        sub = paths[mask]
        hit_rate = np.nanmean(sub > 0, axis=0)
        ax.plot(time_axis, hit_rate * 100, color=colors[qi], linewidth=2, label=f"{label}")
    ax.axhline(y=50, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Minutes after entry", fontsize=12)
    ax.set_ylabel("% Trades in Profit (no cost)", fontsize=12)
    ax.set_title("Hit Rate Decay Over Time", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 30)
    ax.set_ylim(40, 65)

    plt.tight_layout()
    out_path2 = "nq_ts_rl_work/results/rl/alpha_decay_zoomed.png"
    plt.savefig(out_path2, dpi=150, bbox_inches="tight")
    print(f"Zoomed plot saved to {out_path2}")

    # Save raw data
    raw = {
        "time_axis_minutes": time_axis.tolist(),
        "quartile_boundaries": {"q25": float(q25), "q50": float(q50), "q75": float(q75)},
        "n_trades_total": len(all_trades),
    }
    for qi, label in enumerate(["Q1_weakest", "Q2", "Q3", "Q4_strongest"]):
        raw[label] = {
            "n_trades": int(quartile_counts[qi]),
            "mean_pnl": quartile_means[qi].tolist(),
            "std_pnl": quartile_stds[qi].tolist(),
            "median_pnl": quartile_medians[qi].tolist(),
        }
    raw["all_trades"] = {
        "mean_pnl": all_means.tolist(),
        "std_pnl": all_stds.tolist(),
    }

    raw_path = "nq_ts_rl_work/results/rl/alpha_decay_data.json"
    with open(raw_path, "w") as f:
        json.dump(raw, f, indent=2)
    print(f"Raw data saved to {raw_path}")
    print(f"\nTotal time: {time.time()-t0:.0f}s ({(time.time()-t0)/60:.1f}min)")


if __name__ == "__main__":
    main()
