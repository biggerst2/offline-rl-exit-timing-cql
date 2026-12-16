#!/usr/bin/env python3
"""
Step 0: MFE/MAE Excursion Analysis — GATE CHECK

For every trade from the proper walk-forward backtest, compute:
- MFE: max favorable excursion during 10-minute window after entry
- MAE: max adverse excursion during 10-minute window after entry
- Time to MFE / Time to MAE
- MFE captured at 5min fixed exit
- Excursion statistics by regime (good days vs bad days)

Gate criteria:
  PROCEED if 5min exit captures <60% of available MFE on average
  PROCEED if time-to-MFE distribution shows mass outside 3-7 min range
  STOP if 5min exit captures >80% of MFE
"""
import json
import time
import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import List
import numpy as np
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nq_ts_rl_work.src.features.derived_features import compute_all_derived

PROCESSED_DIR = Path("nq_ts_rl_work/data/processed")
TICK_SIZE = 0.25
TICK_VALUE = 5.0
DECISION_STRIDE = 100  # 10s between decisions
WINDOW_10MIN = 6000    # 10 min at 100ms bars
WINDOW_5MIN = 3000     # 5 min at 100ms bars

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
SCALE = 0.15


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


@dataclass
class TradeExcursion:
    day: str
    entry_bar: int
    direction: int
    confidence: float
    # Excursion data (in ticks, favorable = positive)
    mfe_10min: float = 0.0      # max favorable excursion in 10min window
    mae_10min: float = 0.0      # max adverse excursion in 10min window (negative)
    mfe_5min: float = 0.0       # MFE in first 5min only
    pnl_5min: float = 0.0       # actual PnL at 5min exit (in ticks)
    pnl_10min: float = 0.0      # PnL at 10min
    time_to_mfe_s: float = 0.0  # seconds to reach MFE
    time_to_mae_s: float = 0.0  # seconds to reach MAE
    mfe_captured_pct: float = 0.0  # pnl_5min / mfe_10min (% of MFE captured)
    # Path data for detailed analysis (sampled at 1s = every 10 bars)
    excursion_path_1s: np.ndarray = field(default_factory=lambda: np.array([]))


def compute_excursion(mid, entry_bar, direction, n_bars):
    """Compute excursion path from entry point over 10-minute window.

    Returns excursion in ticks (favorable = positive) at 100ms resolution.
    """
    end_bar = min(entry_bar + WINDOW_10MIN, n_bars)
    entry_price = mid[entry_bar]

    # Raw PnL path in ticks (direction-adjusted: positive = favorable)
    raw_pnl = direction * (mid[entry_bar:end_bar] - entry_price) / TICK_SIZE
    return raw_pnl


def collect_trades_day(model, data_dict, threshold, day_str):
    """Run simulation for one day and collect trade excursions."""
    mid = data_dict["mid"]
    n_bars = len(mid)

    X_full, _ = make_features_strided(data_dict, stride=DECISION_STRIDE)
    scores = model.predict(X_full)

    trades = []
    position_exit_bar = 0
    daily_cum = 0.0
    daily_loss_limit = 600  # match proper backtest

    for i, score in enumerate(scores):
        bar_idx = i * DECISION_STRIDE

        # Need room for 10min window (for excursion analysis)
        if bar_idx >= n_bars - WINDOW_10MIN:
            break
        if bar_idx < position_exit_bar:
            continue
        if daily_cum <= -daily_loss_limit:
            break
        if len(trades) >= 50:
            break

        confidence = abs(score - 0.5)
        if confidence < threshold:
            continue

        direction = 1 if score > 0.5 else -1

        # Compute full 10-minute excursion path
        excursion = compute_excursion(mid, bar_idx, direction, n_bars)

        # MFE/MAE over 10 minutes
        mfe_10min = excursion.max() if len(excursion) > 0 else 0
        mae_10min = excursion.min() if len(excursion) > 0 else 0

        # MFE over first 5 minutes only
        exc_5min = excursion[:WINDOW_5MIN] if len(excursion) >= WINDOW_5MIN else excursion
        mfe_5min = exc_5min.max() if len(exc_5min) > 0 else 0

        # PnL at fixed exits
        pnl_5min = excursion[WINDOW_5MIN - 1] if len(excursion) >= WINDOW_5MIN else excursion[-1]
        pnl_10min = excursion[WINDOW_10MIN - 1] if len(excursion) >= WINDOW_10MIN else excursion[-1]

        # Time to MFE/MAE (in seconds)
        time_to_mfe_bars = np.argmax(excursion) if len(excursion) > 0 else 0
        time_to_mae_bars = np.argmin(excursion) if len(excursion) > 0 else 0
        time_to_mfe_s = time_to_mfe_bars * 0.1  # 100ms per bar
        time_to_mae_s = time_to_mae_bars * 0.1

        # MFE captured by 5min exit
        mfe_captured = (pnl_5min / mfe_10min * 100) if mfe_10min > 0 else 0

        # Downsample path to 1-second resolution (every 10 bars)
        path_1s = excursion[::10]

        trade = TradeExcursion(
            day=day_str,
            entry_bar=bar_idx,
            direction=direction,
            confidence=confidence,
            mfe_10min=float(mfe_10min),
            mae_10min=float(mae_10min),
            mfe_5min=float(mfe_5min),
            pnl_5min=float(pnl_5min),
            pnl_10min=float(pnl_10min),
            time_to_mfe_s=float(time_to_mfe_s),
            time_to_mae_s=float(time_to_mae_s),
            mfe_captured_pct=float(mfe_captured),
            excursion_path_1s=path_1s,
        )
        trades.append(trade)

        # Position management (same as proper backtest)
        position_exit_bar = bar_idx + WINDOW_5MIN  # 5min hold then exit
        daily_cum += pnl_5min - 2.0  # net of 2-tick cost

    return trades


def calibrate_threshold_on_val(model, cache, val_days, horizon_bars):
    """Same threshold calibration as proper backtest."""
    best_sharpe = -999.0
    best_thresh = 0.15

    for thresh in THRESH_CANDIDATES:
        daily_pnls = []
        for d in val_days:
            if d not in cache:
                continue
            mid = cache[d]["data_dict"]["mid"]
            n_bars = len(mid)
            X_full, _ = make_features_strided(cache[d]["data_dict"], stride=DECISION_STRIDE)
            scores = model.predict(X_full)

            day_pnl = 0
            pos_exit = 0
            cum = 0
            n_trades = 0
            for i, score in enumerate(scores):
                bar_idx = i * DECISION_STRIDE
                if bar_idx >= n_bars - horizon_bars:
                    break
                if bar_idx < pos_exit:
                    continue
                if cum <= -600:
                    break
                if n_trades >= 50:
                    break
                conf = abs(score - 0.5)
                if conf < thresh:
                    continue
                d_sign = 1 if score > 0.5 else -1
                pnl = d_sign * (mid[min(bar_idx + horizon_bars, n_bars - 1)] - mid[bar_idx]) / TICK_SIZE - 2.0
                day_pnl += pnl
                cum += pnl
                pos_exit = bar_idx + horizon_bars
                n_trades += 1
            daily_pnls.append(day_pnl)

        if len(daily_pnls) < 2:
            continue
        arr = np.array(daily_pnls)
        if arr.std() < 1e-6:
            continue
        sharpe = arr.mean() / arr.std()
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
    print(f"Days: {len(all_days)} ({all_days[0]}..{all_days[-1]})", flush=True)
    print("Loading data...", flush=True)

    cache = {}
    derived_names = None
    for day_str in all_days:
        path = PROCESSED_DIR / f"{day_str}.npz"
        data_dict = dict(np.load(path, allow_pickle=True))
        X, d_names = make_features_strided(data_dict, stride=DECISION_STRIDE)
        if derived_names is None:
            derived_names = d_names

        labels = {}
        n = len(data_dict["l1_features"])
        dk = "direction_5min"
        if dk in data_dict:
            labels[dk] = data_dict[dk][:n:DECISION_STRIDE][:len(X)].astype(np.float32)

        cache[day_str] = {"X": X, "labels": labels, "data_dict": data_dict}

    ALL_NAMES = BASE_NAMES + derived_names
    print(f"Loaded {len(cache)} days in {time.time()-t0:.0f}s", flush=True)

    # ========================================================================
    # Walk-forward: replicate proper backtest, collect trade excursions
    # ========================================================================
    train_size = 20
    test_size = 5
    val_days_n = 4
    dk = "direction_5min"

    all_trades: List[TradeExcursion] = []
    daily_pnls = {}  # day -> binary PnL (for regime classification)

    i = 0
    fold = 0
    while i + train_size + test_size <= len(all_days):
        train_days = all_days[i:i + train_size]
        test_days = all_days[i + train_size:i + train_size + test_size]
        model_train_days = train_days[:train_size - val_days_n]
        val_days = train_days[train_size - val_days_n:]

        # Train
        Xs, ys = [], []
        for d in model_train_days:
            if d not in cache:
                continue
            e = cache[d]
            if dk not in e["labels"]:
                continue
            y = e["labels"][dk]
            valid = ~np.isnan(y)
            Xs.append(e["X"][valid])
            ys.append(y[valid])

        if not Xs:
            i += test_size
            fold += 1
            continue

        X_tr = np.vstack(Xs)
        y_tr = np.concatenate(ys)
        dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=ALL_NAMES)
        model = lgb.train(LGBM_PARAMS, dtrain, num_boost_round=N_EST)

        # Calibrate threshold
        thresh = calibrate_threshold_on_val(model, cache, val_days, WINDOW_5MIN)

        # Collect trade excursions on test days
        fold_trades = []
        for day_str in test_days:
            if day_str not in cache:
                continue
            trades = collect_trades_day(model, cache[day_str]["data_dict"], thresh, day_str)
            fold_trades.extend(trades)
            day_pnl = sum(t.pnl_5min - 2.0 for t in trades)  # net of cost
            daily_pnls[day_str] = day_pnl

        n_trades = len(fold_trades)
        all_trades.extend(fold_trades)
        print(f"  F{fold:2d} ({test_days[0]}..{test_days[-1]}): "
              f"thresh={thresh:.2f}, {n_trades} trades", flush=True)

        i += test_size
        fold += 1

    print(f"\nTotal trades: {len(all_trades)}", flush=True)

    # ========================================================================
    # Excursion Analysis
    # ========================================================================
    if not all_trades:
        print("No trades — cannot analyze.", flush=True)
        return

    mfe_10 = np.array([t.mfe_10min for t in all_trades])
    mae_10 = np.array([t.mae_10min for t in all_trades])
    mfe_5 = np.array([t.mfe_5min for t in all_trades])
    pnl_5 = np.array([t.pnl_5min for t in all_trades])
    pnl_10 = np.array([t.pnl_10min for t in all_trades])
    t_mfe = np.array([t.time_to_mfe_s for t in all_trades])
    t_mae = np.array([t.time_to_mae_s for t in all_trades])
    captured = np.array([t.mfe_captured_pct for t in all_trades])
    directions = np.array([t.direction for t in all_trades])

    # Cost-adjusted PnL
    net_pnl_5 = pnl_5 - 2.0  # 2-tick cost

    # Classify trades
    winners_mask = net_pnl_5 > 0
    losers_mask = net_pnl_5 < 0
    n_win = winners_mask.sum()
    n_lose = losers_mask.sum()

    print(f"\n{'='*65}", flush=True)
    print("  STEP 0: MFE/MAE EXCURSION ANALYSIS", flush=True)
    print(f"{'='*65}", flush=True)
    print(f"  Trades: {len(all_trades)} ({n_win} winners, {n_lose} losers)", flush=True)

    # --- Q1: What % of MFE does the 5min exit capture? ---
    print("\n  Q1: MFE CAPTURE", flush=True)
    print(f"  {'='*50}", flush=True)
    # Only compute for trades where MFE > 0
    valid_mfe = mfe_10 > 0
    if valid_mfe.sum() > 0:
        capture_pct = pnl_5[valid_mfe] / mfe_10[valid_mfe] * 100
        print(f"  Trades with MFE > 0: {valid_mfe.sum()}/{len(all_trades)}", flush=True)
        print(f"  Mean MFE (10min): {mfe_10[valid_mfe].mean():+.1f} ticks", flush=True)
        print(f"  Mean PnL at 5min: {pnl_5[valid_mfe].mean():+.1f} ticks", flush=True)
        print(f"  Mean MFE capture: {capture_pct.mean():.1f}%", flush=True)
        print(f"  Median MFE capture: {np.median(capture_pct):.1f}%", flush=True)
        for p in [10, 25, 50, 75, 90]:
            print(f"    {p}th percentile: {np.percentile(capture_pct, p):.1f}%", flush=True)

        # What if we exited at MFE? (oracle upper bound)
        oracle_pnl = mfe_10 - 2.0  # exit at best possible point minus cost
        oracle_mean = oracle_pnl.mean()
        actual_mean = net_pnl_5.mean()
        print(f"\n  Oracle (exit at MFE): avg={oracle_mean:+.1f} ticks/trade", flush=True)
        print(f"  Actual (5min exit):   avg={actual_mean:+.1f} ticks/trade", flush=True)
        print(f"  Gap: {oracle_mean - actual_mean:.1f} ticks/trade ({(oracle_mean-actual_mean)/abs(actual_mean)*100:.0f}% improvement possible)" if actual_mean != 0 else f"  Gap: {oracle_mean - actual_mean:.1f} ticks/trade", flush=True)

    # --- Q2: Do winners peak early and give back? ---
    print("\n  Q2: TIME TO MFE (do winners peak early?)", flush=True)
    print(f"  {'='*50}", flush=True)
    print("  All trades:", flush=True)
    print(f"    Mean time to MFE: {t_mfe.mean():.1f}s ({t_mfe.mean()/60:.1f} min)", flush=True)
    print(f"    Median time to MFE: {np.median(t_mfe):.1f}s ({np.median(t_mfe)/60:.1f} min)", flush=True)
    for window_name, lo, hi in [("0-1min", 0, 60), ("1-2min", 60, 120), ("2-3min", 120, 180),
                                  ("3-5min", 180, 300), ("5-7min", 300, 420), ("7-10min", 420, 600)]:
        mask = (t_mfe >= lo) & (t_mfe < hi)
        pct = mask.mean() * 100
        print(f"    MFE in {window_name}: {pct:.1f}% of trades", flush=True)

    if n_win > 0:
        print(f"\n  Winners only ({n_win} trades):", flush=True)
        print(f"    Mean time to MFE: {t_mfe[winners_mask].mean():.1f}s ({t_mfe[winners_mask].mean()/60:.1f} min)", flush=True)
        # How much do winners give back after MFE?
        winner_mfe = mfe_10[winners_mask]
        winner_pnl5 = pnl_5[winners_mask]
        giveback = winner_mfe - winner_pnl5
        giveback_pct = giveback / winner_mfe * 100
        print(f"    Mean MFE: {winner_mfe.mean():.1f} ticks", flush=True)
        print(f"    Mean PnL at 5min: {winner_pnl5.mean():.1f} ticks", flush=True)
        print(f"    Mean giveback: {giveback.mean():.1f} ticks ({giveback_pct.mean():.1f}% of MFE)", flush=True)

    # --- Q3: Do losers show immediate adverse movement? ---
    print("\n  Q3: TIME TO MAE (do losers go bad fast?)", flush=True)
    print(f"  {'='*50}", flush=True)
    if n_lose > 0:
        loser_t_mae = t_mae[losers_mask]
        loser_mae = mae_10[losers_mask]
        print(f"  Losers ({n_lose} trades):", flush=True)
        print(f"    Mean time to MAE: {loser_t_mae.mean():.1f}s ({loser_t_mae.mean()/60:.1f} min)", flush=True)
        print(f"    Mean MAE: {loser_mae.mean():.1f} ticks", flush=True)
        for window_name, lo, hi in [("0-30s", 0, 30), ("30s-1min", 30, 60), ("1-2min", 60, 120),
                                      ("2-3min", 120, 180), ("3-5min", 180, 300), ("5-10min", 300, 600)]:
            mask = (loser_t_mae >= lo) & (loser_t_mae < hi)
            pct = mask.mean() * 100
            print(f"    MAE in {window_name}: {pct:.1f}% of losers", flush=True)

        # Losers: how bad at 30s, 1min, 2min? (early exit opportunity)
        print("\n  Loser excursion at early checkpoints:", flush=True)
        for check_s, check_name in [(30, "30s"), (60, "1min"), (120, "2min")]:
            early_pnl = []
            for t in [all_trades[j] for j in range(len(all_trades)) if losers_mask[j]]:
                path = t.excursion_path_1s
                idx = min(check_s, len(path) - 1)
                early_pnl.append(path[idx])
            early_arr = np.array(early_pnl)
            pct_already_neg = (early_arr < 0).mean() * 100
            print(f"    At {check_name}: mean={early_arr.mean():+.1f} ticks, "
                  f"{pct_already_neg:.0f}% already negative", flush=True)

    # --- Q4: Natural hold time distribution ---
    print("\n  Q4: OPTIMAL HOLD TIME DISTRIBUTION", flush=True)
    print(f"  {'='*50}", flush=True)
    # For each trade, find when PnL is maximized over 10min window
    optimal_holds = t_mfe.copy()  # time to MFE IS the optimal hold
    print("  Optimal hold time (time to MFE) distribution:", flush=True)
    for p in [10, 25, 50, 75, 90]:
        print(f"    {p}th percentile: {np.percentile(optimal_holds, p):.0f}s "
              f"({np.percentile(optimal_holds, p)/60:.1f} min)", flush=True)

    # PnL at different fixed horizons
    print("\n  Mean PnL (gross, ticks) at different exit times:", flush=True)
    exit_times_s = [30, 60, 120, 180, 240, 300, 420, 600]
    for exit_s in exit_times_s:
        pnl_at_exit = []
        for t in all_trades:
            path = t.excursion_path_1s
            idx = min(exit_s, len(path) - 1)
            pnl_at_exit.append(path[idx])
        arr = np.array(pnl_at_exit)
        net = arr - 2.0  # cost
        sharpe = net.mean() / net.std() * np.sqrt(len(net) / 105 * 252) if net.std() > 0 else 0
        print(f"    {exit_s:3d}s ({exit_s/60:.1f}min): gross={arr.mean():+.2f}, "
              f"net={net.mean():+.2f}, win={((arr-2.0)>0).mean():.1%}, "
              f"approx_sharpe={sharpe:+.2f}", flush=True)

    # --- Q5: Good days vs bad days ---
    print("\n  Q5: REGIME COMPARISON (good vs bad days)", flush=True)
    print(f"  {'='*50}", flush=True)
    # Split days by PnL
    day_pnl_list = sorted(daily_pnls.items())
    day_pnl_values = np.array([v for _, v in day_pnl_list])
    median_day = np.median(day_pnl_values)
    good_days = {d for d, v in day_pnl_list if v > median_day}
    bad_days = {d for d, v in day_pnl_list if v <= median_day}

    good_trades = [t for t in all_trades if t.day in good_days]
    bad_trades = [t for t in all_trades if t.day in bad_days]

    for label, trades_subset in [("GOOD days", good_trades), ("BAD days", bad_trades)]:
        if not trades_subset:
            continue
        mfe_sub = np.array([t.mfe_10min for t in trades_subset])
        mae_sub = np.array([t.mae_10min for t in trades_subset])
        pnl5_sub = np.array([t.pnl_5min for t in trades_subset])
        t_mfe_sub = np.array([t.time_to_mfe_s for t in trades_subset])
        cap_sub = pnl5_sub[mfe_sub > 0] / mfe_sub[mfe_sub > 0] * 100 if (mfe_sub > 0).any() else np.array([0])

        print(f"\n  {label} ({len(trades_subset)} trades):", flush=True)
        print(f"    Mean MFE (10min): {mfe_sub.mean():+.1f} ticks", flush=True)
        print(f"    Mean MAE (10min): {mae_sub.mean():+.1f} ticks", flush=True)
        print(f"    Mean PnL at 5min: {pnl5_sub.mean():+.1f} ticks", flush=True)
        print(f"    Mean MFE capture: {cap_sub.mean():.1f}%", flush=True)
        print(f"    Mean time to MFE: {t_mfe_sub.mean():.0f}s ({t_mfe_sub.mean()/60:.1f} min)", flush=True)
        print(f"    MFE > 20 ticks: {(mfe_sub > 20).mean():.1%}", flush=True)
        print(f"    MAE < -20 ticks: {(mae_sub < -20).mean():.1%}", flush=True)

    # --- Summary path: average excursion curves ---
    print("\n  AVERAGE EXCURSION CURVES (1s resolution)", flush=True)
    print(f"  {'='*50}", flush=True)
    # Stack all 1s paths, compute mean/percentiles
    max_len = 600  # 10 minutes in seconds
    paths = np.full((len(all_trades), max_len), np.nan)
    for idx, t in enumerate(all_trades):
        p = t.excursion_path_1s
        n = min(len(p), max_len)
        paths[idx, :n] = p[:n]

    mean_path = np.nanmean(paths, axis=0)
    p25_path = np.nanpercentile(paths, 25, axis=0)
    p75_path = np.nanpercentile(paths, 75, axis=0)

    print("  Time(s)  Mean    P25     P75", flush=True)
    for s in [0, 10, 30, 60, 120, 180, 240, 300, 360, 420, 480, 540, 599]:
        if s < max_len:
            print(f"  {s:4d}     {mean_path[s]:+6.1f}  {p25_path[s]:+6.1f}  {p75_path[s]:+6.1f}", flush=True)

    # Winner paths vs Loser paths
    for label, mask in [("Winners", winners_mask), ("Losers", losers_mask)]:
        sub_paths = paths[mask]
        if len(sub_paths) == 0:
            continue
        sub_mean = np.nanmean(sub_paths, axis=0)
        print(f"\n  {label} mean excursion path:", flush=True)
        for s in [0, 10, 30, 60, 120, 180, 240, 300, 360, 420, 480, 540, 599]:
            if s < max_len:
                print(f"    {s:4d}s: {sub_mean[s]:+6.1f} ticks", flush=True)

    # ========================================================================
    # GATE DECISION
    # ========================================================================
    print(f"\n{'='*65}", flush=True)
    print("  GATE 0 DECISION", flush=True)
    print(f"{'='*65}", flush=True)

    mean_capture = captured[mfe_10 > 0].mean() if (mfe_10 > 0).any() else 100
    mfe_outside_3_7 = ((t_mfe < 180) | (t_mfe > 420)).mean() * 100

    print(f"  Mean MFE capture by 5min exit: {mean_capture:.1f}%", flush=True)
    print("    Gate: <60% → PROCEED, >80% → STOP", flush=True)
    print(f"  Time-to-MFE outside 3-7min: {mfe_outside_3_7:.1f}%", flush=True)
    print("    Gate: significant mass outside → PROCEED", flush=True)

    if mean_capture < 60:
        print("\n  >>> GATE 0: PROCEED — substantial room for exit optimization", flush=True)
    elif mean_capture < 80:
        print("\n  >>> GATE 0: MARGINAL — moderate room for improvement", flush=True)
    else:
        print("\n  >>> GATE 0: STOP — 5min exit already captures most of available MFE", flush=True)

    # Oracle improvement potential
    if (mfe_10 > 0).any():
        oracle_daily = (mfe_10 - 2.0).sum() / 105  # oracle avg daily PnL
        actual_daily = net_pnl_5.sum() / 105
        print(f"\n  Oracle daily PnL (exit at MFE): {oracle_daily:+.1f} ticks (${oracle_daily*5:+,.0f})", flush=True)
        print(f"  Actual daily PnL (5min exit):   {actual_daily:+.1f} ticks (${actual_daily*5:+,.0f})", flush=True)
        print(f"  Maximum improvement potential:   {oracle_daily-actual_daily:.1f} ticks/day", flush=True)

    # Save results
    out_dir = Path("nq_ts_rl_work/results/mfe_mae")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save trade-level data for later steps
    trade_data = {
        "n_trades": len(all_trades),
        "mean_mfe_capture_pct": float(mean_capture),
        "mfe_outside_3_7min_pct": float(mfe_outside_3_7),
        "mean_mfe_10min": float(mfe_10.mean()),
        "mean_mae_10min": float(mae_10.mean()),
        "mean_pnl_5min": float(pnl_5.mean()),
        "mean_time_to_mfe_s": float(t_mfe.mean()),
        "oracle_daily_pnl_ticks": float((mfe_10 - 2.0).sum() / 105),
        "actual_daily_pnl_ticks": float(net_pnl_5.sum() / 105),
        "mean_excursion_path": mean_path.tolist(),
        "daily_pnls": {d: float(v) for d, v in daily_pnls.items()},
    }
    with open(out_dir / "step0_results.json", "w") as f:
        json.dump(trade_data, f, indent=2)

    # Save raw trade excursions for later use
    np.savez_compressed(
        out_dir / "trade_excursions.npz",
        mfe_10min=mfe_10.astype(np.float32),
        mae_10min=mae_10.astype(np.float32),
        mfe_5min=mfe_5.astype(np.float32),
        pnl_5min=pnl_5.astype(np.float32),
        pnl_10min=pnl_10.astype(np.float32),
        time_to_mfe_s=t_mfe.astype(np.float32),
        time_to_mae_s=t_mae.astype(np.float32),
        directions=directions.astype(np.int8),
        days=np.array([t.day for t in all_trades]),
        confidences=np.array([t.confidence for t in all_trades], dtype=np.float32),
        excursion_paths=paths.astype(np.float32),
    )

    print(f"\nSaved to {out_dir}", flush=True)
    print(f"Total time: {time.time()-t0:.0f}s ({(time.time()-t0)/60:.1f}min)", flush=True)


if __name__ == "__main__":
    main()
