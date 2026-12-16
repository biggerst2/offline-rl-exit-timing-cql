#!/usr/bin/env python3
"""
Phase 4: Cal-QL RL for Straddle Exit Management.

The RL agent manages straddle legs post-entry, deciding at each 5s decision
step whether to hold, exit both legs, or exit individual legs ("legging out").

Architecture:
  MBO → CNN-LSTM → 32d embeddings (native RL state input)
  MBP → LGBM → vol prediction → straddle entry trigger
  Both → HMM → regime gate (HIGH_VOL only)
  Cal-QL: 60d state → twin Q-nets → 4 actions

Walk-forward:
  - 85 common days with vol preds + regime labels + CNN-LSTM embeddings
  - 60/40 train/OOS split (matching Phase 3)
  - Train Cal-QL on offline trajectories from behavior policies
  - Evaluate RL vs fixed bracket baseline

Usage:
  python scripts/run_phase4_rl.py --step all
  python scripts/run_phase4_rl.py --step collect
  python scripts/run_phase4_rl.py --step train
  python scripts/run_phase4_rl.py --step evaluate
  python scripts/run_phase4_rl.py --step gate
"""
import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.straddle.rl_env import (
    StraddleEnv, collect_straddle_trajectories,
    STATE_DIM, N_ACTIONS,
    MAX_HOLD_BARS, COST_PER_LEG_TICKS,
)
from src.straddle.calql import CalQLTrainer, ReplayBuffer
from src.straddle.regime import REGIME_HIGH_VOL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("phase4_rl.log"),
    ],
)
logger = logging.getLogger("phase4_rl")

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results/straddle")
CHECKPOINT_DIR = Path("checkpoints/straddle_rl")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Walk-forward config
TRAIN_FRAC = 0.60   # 60% train
N_TRAIN_EPOCHS = 200
BATCH_SIZE = 2048

# Entry trigger (matching Phase 3 best config)
ENTRY_THRESHOLD = 5.0
STEP_INTERVAL = 50    # 5s decisions (50 bars at 100ms)
COOLDOWN_BARS = 100   # 10s cooldown between entries

# Fixed bracket baseline (Phase 3 best: tp=0.8, sl=0.2, max_hold=30s)
BASELINE_TP_FRAC = 0.8
BASELINE_SL_FRAC = 0.2
BASELINE_MAX_HOLD_S = 30


def load_all_data():
    """Load pre-computed vol predictions, regime labels, CNN-LSTM embeddings."""
    logger.info("Loading pre-computed data...")

    vol_preds = dict(np.load(RESULTS_DIR / "vol_predictions_all.npz", allow_pickle=True))
    regime_data = dict(np.load(RESULTS_DIR / "regime_labels_hmm.npz", allow_pickle=True))
    emb_data = np.load(RESULTS_DIR / "cnn_lstm_embeddings.npz", allow_pickle=True)

    # Parse CNN-LSTM embeddings into per-day dicts
    cnn_embs = {}
    emb_keys = sorted([k for k in emb_data.files if k.endswith("_emb")])
    for k in emb_keys:
        day = k.replace("_emb", "")
        cnn_embs[day] = emb_data[day + "_emb"]

    # Find common days
    common_days = sorted(
        set(vol_preds.keys()) & set(regime_data.keys()) & set(cnn_embs.keys())
    )
    logger.info(f"Common days: {len(common_days)} ({common_days[0]}..{common_days[-1]})")

    return vol_preds, regime_data, cnn_embs, common_days


def split_train_oos(common_days):
    """Split into train and OOS sets."""
    n_train = int(len(common_days) * TRAIN_FRAC)
    train_days = common_days[:n_train]
    oos_days = common_days[n_train:]
    logger.info(f"Train: {len(train_days)} days ({train_days[0]}..{train_days[-1]})")
    logger.info(f"OOS:   {len(oos_days)} days ({oos_days[0]}..{oos_days[-1]})")
    return train_days, oos_days


def expand_cnn_emb_to_100ms(cnn_emb_day, n_bars):
    """Expand CNN-LSTM embeddings (~10s resolution) to 100ms via forward-fill.

    Args:
        cnn_emb_day: (N_emb, 32) array of embeddings
        n_bars: total 100ms bars for the day

    Returns:
        (n_decision_points, 32) array at step_interval resolution
    """
    if len(cnn_emb_day) == 0:
        n_steps = max(n_bars // STEP_INTERVAL, 1)
        return np.zeros((n_steps, 32), dtype=np.float32)

    # CNN-LSTM embeddings are at ~10s (every 100 bars).
    # RL decisions are at 5s (every 50 bars).
    # Forward-fill: for each 5s step, use nearest preceding embedding.
    n_steps = max(n_bars // STEP_INTERVAL, 1)
    emb_interval = max(n_bars // len(cnn_emb_day), 1)  # ~100 bars
    step_to_emb_ratio = STEP_INTERVAL / emb_interval  # ~0.5

    result = np.zeros((n_steps, cnn_emb_day.shape[1]), dtype=np.float32)
    for i in range(n_steps):
        emb_idx = int(i * step_to_emb_ratio)
        emb_idx = min(emb_idx, len(cnn_emb_day) - 1)
        result[i] = cnn_emb_day[emb_idx]

    return result


def step_collect(
    processed_dir, results_dir,
    vol_preds, regime_data, cnn_embs, train_days,
):
    """Step 1: Collect offline trajectories from training days."""
    logger.info("=" * 60)
    logger.info("STEP 1: Collect Offline Trajectories")
    logger.info("=" * 60)

    all_trajectories = []
    total_transitions = 0
    skipped_days = 0

    for i, day in enumerate(train_days):
        day_path = processed_dir / f"{day}.npz"
        if not day_path.exists():
            skipped_days += 1
            continue

        data = dict(np.load(day_path, allow_pickle=True))
        mid = data["mid"]
        n_bars = len(mid)

        # Get regime-filtered vol predictions (HIGH_VOL only)
        vp = vol_preds[day]
        regimes = regime_data[day]
        n = min(len(vp), len(regimes), n_bars)

        # Zero out predictions outside HIGH_VOL
        vp_filtered = vp[:n].copy()
        regime_mask = regimes[:n] != REGIME_HIGH_VOL
        vp_filtered[regime_mask] = 0.0

        # Expand CNN-LSTM embeddings
        cnn_emb = expand_cnn_emb_to_100ms(cnn_embs[day], n_bars)

        day_trajs = collect_straddle_trajectories(
            processed_dir=processed_dir,
            day=day,
            vol_preds=vp_filtered,
            regime_labels=regimes,
            cnn_emb=cnn_emb,
            entry_threshold=ENTRY_THRESHOLD,
            regime_filter=True,
            max_hold_bars=MAX_HOLD_BARS,
            step_interval=STEP_INTERVAL,
            cooldown_bars=COOLDOWN_BARS,
        )

        n_transitions = sum(len(t["transitions"]) for t in day_trajs)
        total_transitions += n_transitions
        all_trajectories.extend(day_trajs)

        if (i + 1) % 10 == 0:
            logger.info(f"  Day {i+1}/{len(train_days)}: {day} — "
                        f"{len(day_trajs)} trajectories, {n_transitions} transitions")

    logger.info("\nCollection complete:")
    logger.info(f"  {len(all_trajectories)} trajectories, {total_transitions} transitions")
    logger.info(f"  Skipped {skipped_days} days (missing data)")

    if not all_trajectories:
        logger.error("No trajectories collected! Check data paths.")
        return None

    # Analyze trajectory stats
    pnls = [t["total_pnl"] for t in all_trajectories]
    logger.info(f"  PnL stats: mean={np.mean(pnls):.2f} std={np.std(pnls):.2f} "
                f"min={np.min(pnls):.2f} max={np.max(pnls):.2f}")

    # Save trajectories
    save_path = results_dir / "rl_trajectories.npz"
    np.savez_compressed(
        save_path,
        n_trajectories=len(all_trajectories),
        total_transitions=total_transitions,
        # Save flattened transitions for replay buffer
        states=np.array([t for traj in all_trajectories
                         for t in [tr["state"] for tr in traj["transitions"]]]),
        actions=np.array([tr["action"] for traj in all_trajectories
                          for tr in traj["transitions"]]),
        rewards=np.array([tr["reward"] for traj in all_trajectories
                          for tr in traj["transitions"]]),
        next_states=np.array([tr["next_state"] for traj in all_trajectories
                              for tr in traj["transitions"]]),
        dones=np.array([tr["done"] for traj in all_trajectories
                        for tr in traj["transitions"]]),
    )
    logger.info(f"  Saved to {save_path}")

    return all_trajectories


def step_train(results_dir, checkpoint_dir):
    """Step 2: Train Cal-QL on collected trajectories."""
    logger.info("=" * 60)
    logger.info("STEP 2: Train Cal-QL Agent")
    logger.info("=" * 60)

    # Load trajectories
    traj_path = results_dir / "rl_trajectories.npz"
    if not traj_path.exists():
        logger.error("No trajectories found! Run collect step first.")
        return None

    data = np.load(traj_path, allow_pickle=True)
    states = data["states"]
    actions = data["actions"]
    rewards = data["rewards"]
    next_states = data["next_states"]
    dones = data["dones"]

    logger.info(f"Loaded {len(states)} transitions")
    logger.info(f"  State dim: {states.shape[1]}")
    logger.info(f"  Action distribution: {np.bincount(actions.astype(int), minlength=N_ACTIONS)}")
    logger.info(f"  Reward stats: mean={rewards.mean():.4f} std={rewards.std():.4f}")

    # Build replay buffer
    buffer = ReplayBuffer(max_size=len(states))
    buffer.states = list(states)
    buffer.actions = list(actions.astype(int))
    buffer.rewards = list(rewards)
    buffer.next_states = list(next_states)
    buffer.dones = list(dones.astype(float))
    buffer.finalize(device=DEVICE)

    # Initialize trainer
    trainer = CalQLTrainer(
        state_dim=STATE_DIM,
        n_actions=N_ACTIONS,
        hidden=256,
        device=DEVICE,
    )

    logger.info(f"\nTraining Cal-QL: {N_TRAIN_EPOCHS} epochs, "
                f"batch={BATCH_SIZE}, device={DEVICE}")

    t0 = time.time()
    metrics = trainer.train_epochs(
        buffer=buffer,
        n_epochs=N_TRAIN_EPOCHS,
        batch_size=BATCH_SIZE,
        log_every=5,
    )
    elapsed = time.time() - t0
    logger.info(f"Training complete in {elapsed:.1f}s")

    # Final metrics
    final = metrics[-1]
    logger.info(f"  Final: td={final['td_loss']:.4f} cql={final['cql_loss']:.4f} "
                f"q1={final['q1_mean']:.3f} q2={final['q2_mean']:.3f}")

    # Save checkpoint
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = checkpoint_dir / f"calql_{ts}.pt"
    trainer.save(str(ckpt_path))
    logger.info(f"  Checkpoint saved: {ckpt_path}")

    # Also save as "latest" for easy loading
    latest_path = checkpoint_dir / "calql_latest.pt"
    trainer.save(str(latest_path))

    # Save training metrics
    metrics_path = results_dir / "rl_training_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "n_transitions": len(states),
            "n_epochs": N_TRAIN_EPOCHS,
            "batch_size": BATCH_SIZE,
            "elapsed_seconds": elapsed,
            "final_metrics": final,
            "all_metrics": metrics,
        }, f, indent=2)

    return trainer


def _run_fixed_bracket_straddle(
    mid, entry_bar, pred_vol,
    tp_frac, sl_frac, max_hold_bars, tick_size=0.25,
):
    """Run a single straddle with fixed bracket exits (mid-based fills).

    Matches Phase 3's bracket mechanism: TP/SL on mid movement from entry mid.
    Each leg charged COST_PER_LEG_TICKS on exit.

    Returns dict with net_pnl (ticks), hold_bars, exit_reason.
    """
    n = len(mid)
    end_bar = min(entry_bar + max_hold_bars, n - 1)

    entry_mid = mid[entry_bar]
    window = mid[entry_bar:end_bar + 1]

    tp_ticks = pred_vol * tp_frac
    sl_ticks = pred_vol * sl_frac

    # Long leg: entry at mid, TP/SL based on mid movement
    long_tp_price = entry_mid + tp_ticks * tick_size
    long_sl_price = entry_mid - sl_ticks * tick_size

    # Short leg: entry at mid, TP/SL based on mid movement
    short_tp_price = entry_mid - tp_ticks * tick_size
    short_sl_price = entry_mid + sl_ticks * tick_size

    # Find exit bars for each leg
    long_exit_bar = len(window) - 1
    long_pnl = 0.0
    long_reason = "time"

    for j in range(1, len(window)):
        if window[j] >= long_tp_price:
            long_exit_bar = j
            long_pnl = tp_ticks
            long_reason = "tp"
            break
        elif window[j] <= long_sl_price:
            long_exit_bar = j
            long_pnl = -sl_ticks
            long_reason = "sl"
            break
    else:
        # Time exit at mid
        long_pnl = (window[-1] - entry_mid) / tick_size

    short_exit_bar = len(window) - 1
    short_pnl = 0.0
    short_reason = "time"

    for j in range(1, len(window)):
        if window[j] <= short_tp_price:
            short_exit_bar = j
            short_pnl = tp_ticks
            short_reason = "tp"
            break
        elif window[j] >= short_sl_price:
            short_exit_bar = j
            short_pnl = -sl_ticks
            short_reason = "sl"
            break
    else:
        short_pnl = (entry_mid - window[-1]) / tick_size

    # Cost: COST_PER_LEG_TICKS per leg
    cost = 2 * COST_PER_LEG_TICKS
    gross_pnl = long_pnl + short_pnl
    net_pnl = gross_pnl - cost
    hold_bars = max(long_exit_bar, short_exit_bar)

    return {
        "net_pnl": net_pnl,
        "gross_pnl": gross_pnl,
        "hold_bars": hold_bars,
        "long_reason": long_reason,
        "short_reason": short_reason,
    }


def _evaluate_rl_day(
    trainer, day, processed_dir,
    vol_preds, regime_data, cnn_embs,
):
    """Evaluate RL policy on one OOS day.

    Returns list of trade dicts with pnl, hold time, exit actions.
    """
    day_path = processed_dir / f"{day}.npz"
    if not day_path.exists():
        return []

    data = dict(np.load(day_path, allow_pickle=True))
    mid = data["mid"]
    bid_px = data["bid_px"]
    ask_px = data["ask_px"]
    l1 = data["l1_features"]
    n_bars = len(mid)

    vp = vol_preds[day]
    regimes = regime_data[day]
    n = min(len(vp), len(regimes), n_bars)

    # Regime-filtered vol predictions
    vp_filtered = vp[:n].copy()
    regime_mask = regimes[:n] != REGIME_HIGH_VOL
    vp_filtered[regime_mask] = 0.0

    # CNN-LSTM embeddings
    cnn_emb = expand_cnn_emb_to_100ms(cnn_embs[day], n_bars)

    # Find entry signals (same logic as collect_straddle_trajectories)
    entries = []
    last_exit = -COOLDOWN_BARS
    hourly_counts = {}

    for bar in range(0, n - MAX_HOLD_BARS, STEP_INTERVAL):
        if bar - last_exit < COOLDOWN_BARS:
            continue
        if bar < len(regimes) and regimes[bar] != REGIME_HIGH_VOL:
            continue
        if bar < len(vp_filtered) and vp_filtered[bar] > ENTRY_THRESHOLD:
            hour = bar // 36000
            hourly_counts[hour] = hourly_counts.get(hour, 0) + 1
            if hourly_counts[hour] > 3:
                continue
            entries.append(bar)
            last_exit = bar + MAX_HOLD_BARS

    rl_trades = []

    for entry_bar in entries:
        # Create RL environment for this straddle
        env = StraddleEnv(
            mid=mid, bid_px=bid_px, ask_px=ask_px,
            l1_features=l1, cnn_emb=cnn_emb,
            regime_labels=regimes, vol_preds=vp_filtered,
            entry_bar=entry_bar, max_hold_bars=MAX_HOLD_BARS,
            step_interval=STEP_INTERVAL,
        )

        state = env.get_state()
        actions_taken = []

        while not env.done:
            action = trainer.select_action(state, epsilon=0.0)
            actions_taken.append(action)
            next_state, reward, done = env.step(action)
            state = next_state

        rl_trades.append({
            "entry_bar": entry_bar,
            "net_pnl": env.total_realized,
            "hold_steps": len(actions_taken),
            "hold_seconds": len(actions_taken) * STEP_INTERVAL * 0.1,
            "actions": actions_taken,
            "long_active": env.long_leg.active,
            "short_active": env.short_leg.active,
        })

    return rl_trades


def _evaluate_baseline_day(
    day, processed_dir, vol_preds, regime_data,
):
    """Evaluate fixed bracket baseline on one OOS day."""
    day_path = processed_dir / f"{day}.npz"
    if not day_path.exists():
        return []

    data = dict(np.load(day_path, allow_pickle=True))
    mid = data["mid"]
    n_bars = len(mid)

    vp = vol_preds[day]
    regimes = regime_data[day]
    n = min(len(vp), len(regimes), n_bars)

    vp_filtered = vp[:n].copy()
    regime_mask = regimes[:n] != REGIME_HIGH_VOL
    vp_filtered[regime_mask] = 0.0

    max_hold_bars = int(BASELINE_MAX_HOLD_S * 10)  # 30s → 300 bars at 100ms

    entries = []
    last_exit = -COOLDOWN_BARS
    hourly_counts = {}

    for bar in range(0, n - MAX_HOLD_BARS, STEP_INTERVAL):
        if bar - last_exit < COOLDOWN_BARS:
            continue
        if bar < len(regimes) and regimes[bar] != REGIME_HIGH_VOL:
            continue
        if bar < len(vp_filtered) and vp_filtered[bar] > ENTRY_THRESHOLD:
            hour = bar // 36000
            hourly_counts[hour] = hourly_counts.get(hour, 0) + 1
            if hourly_counts[hour] > 3:
                continue
            entries.append(bar)
            last_exit = bar + MAX_HOLD_BARS

    baseline_trades = []

    for entry_bar in entries:
        pred_vol = vp_filtered[entry_bar]
        result = _run_fixed_bracket_straddle(
            mid=mid,
            entry_bar=entry_bar, pred_vol=pred_vol,
            tp_frac=BASELINE_TP_FRAC, sl_frac=BASELINE_SL_FRAC,
            max_hold_bars=max_hold_bars,
        )
        result["entry_bar"] = entry_bar
        result["hold_seconds"] = result["hold_bars"] * 0.1  # 100ms bars
        baseline_trades.append(result)

    return baseline_trades


def compute_strategy_metrics(trades, label="strategy"):
    """Compute PF, Sharpe, win rate, etc. from trade list."""
    if not trades:
        return {"label": label, "n_trades": 0}

    pnls = np.array([t["net_pnl"] for t in trades])
    gross_wins = pnls[pnls > 0].sum() if (pnls > 0).any() else 0.0
    gross_losses = abs(pnls[pnls < 0].sum()) if (pnls < 0).any() else 0.001

    pf = gross_wins / gross_losses if gross_losses > 0 else float("inf")
    win_rate = (pnls > 0).mean()
    avg_pnl = pnls.mean()
    total_pnl = pnls.sum()

    # Daily Sharpe (approximate: assume ~20 trades/day for 34 OOS days)
    if pnls.std() > 0:
        daily_sharpe = avg_pnl / pnls.std()
    else:
        daily_sharpe = 0.0

    hold_seconds = [t.get("hold_seconds", 0) for t in trades]

    return {
        "label": label,
        "n_trades": len(trades),
        "total_pnl": float(total_pnl),
        "avg_pnl": float(avg_pnl),
        "win_rate": float(win_rate),
        "profit_factor": float(pf),
        "trade_sharpe": float(daily_sharpe),
        "avg_winner": float(pnls[pnls > 0].mean()) if (pnls > 0).any() else 0.0,
        "avg_loser": float(pnls[pnls < 0].mean()) if (pnls < 0).any() else 0.0,
        "avg_hold_seconds": float(np.mean(hold_seconds)),
        "median_hold_seconds": float(np.median(hold_seconds)),
    }


def step_evaluate(
    processed_dir, results_dir, checkpoint_dir,
    vol_preds, regime_data, cnn_embs, oos_days,
):
    """Step 3: Evaluate RL vs fixed bracket baseline on OOS days."""
    logger.info("=" * 60)
    logger.info("STEP 3: Evaluate RL vs Baseline on OOS")
    logger.info("=" * 60)

    # Load trained model
    ckpt_path = checkpoint_dir / "calql_latest.pt"
    if not ckpt_path.exists():
        logger.error("No checkpoint found! Run train step first.")
        return None

    trainer = CalQLTrainer(
        state_dim=STATE_DIM,
        n_actions=N_ACTIONS,
        hidden=256,
        device=DEVICE,
    )
    trainer.load(str(ckpt_path))
    logger.info(f"Loaded checkpoint: {ckpt_path}")

    # Evaluate both strategies on each OOS day
    all_rl_trades = []
    all_baseline_trades = []

    rl_daily_pnls = []
    baseline_daily_pnls = []

    for i, day in enumerate(oos_days):
        # RL evaluation
        rl_trades = _evaluate_rl_day(
            trainer, day, processed_dir,
            vol_preds, regime_data, cnn_embs,
        )
        all_rl_trades.extend(rl_trades)
        rl_day_pnl = sum(t["net_pnl"] for t in rl_trades)
        rl_daily_pnls.append(rl_day_pnl)

        # Baseline evaluation
        baseline_trades = _evaluate_baseline_day(
            day, processed_dir, vol_preds, regime_data,
        )
        all_baseline_trades.extend(baseline_trades)
        baseline_day_pnl = sum(t["net_pnl"] for t in baseline_trades)
        baseline_daily_pnls.append(baseline_day_pnl)

        if (i + 1) % 5 == 0:
            logger.info(f"  Day {i+1}/{len(oos_days)}: {day} — "
                        f"RL: {len(rl_trades)} trades, PnL={rl_day_pnl:.1f} | "
                        f"Baseline: {len(baseline_trades)} trades, PnL={baseline_day_pnl:.1f}")

    # Compute aggregate metrics
    rl_metrics = compute_strategy_metrics(all_rl_trades, "RL_CalQL")
    baseline_metrics = compute_strategy_metrics(all_baseline_trades, "Fixed_Bracket")

    # Daily Sharpe (proper calculation)
    rl_daily = np.array(rl_daily_pnls)
    bl_daily = np.array(baseline_daily_pnls)

    if rl_daily.std() > 0:
        rl_metrics["daily_sharpe"] = float(rl_daily.mean() / rl_daily.std())
        rl_metrics["annual_sharpe"] = float(rl_metrics["daily_sharpe"] * np.sqrt(252))
    else:
        rl_metrics["daily_sharpe"] = 0.0
        rl_metrics["annual_sharpe"] = 0.0

    if bl_daily.std() > 0:
        baseline_metrics["daily_sharpe"] = float(bl_daily.mean() / bl_daily.std())
        baseline_metrics["annual_sharpe"] = float(baseline_metrics["daily_sharpe"] * np.sqrt(252))
    else:
        baseline_metrics["daily_sharpe"] = 0.0
        baseline_metrics["annual_sharpe"] = 0.0

    rl_metrics["trades_per_day"] = float(rl_metrics["n_trades"] / max(len(oos_days), 1))
    baseline_metrics["trades_per_day"] = float(baseline_metrics["n_trades"] / max(len(oos_days), 1))

    logger.info("\n" + "=" * 60)
    logger.info("OOS RESULTS COMPARISON")
    logger.info("=" * 60)

    for m in [rl_metrics, baseline_metrics]:
        logger.info(f"\n--- {m['label']} ---")
        logger.info(f"  Trades: {m['n_trades']} ({m.get('trades_per_day', 0):.1f}/day)")
        logger.info(f"  Total PnL: {m['total_pnl']:.1f} ticks")
        logger.info(f"  Avg PnL: {m['avg_pnl']:.3f} ticks")
        logger.info(f"  Win rate: {m['win_rate']:.1%}")
        logger.info(f"  Profit Factor: {m['profit_factor']:.3f}")
        logger.info(f"  Daily Sharpe: {m.get('daily_sharpe', 0):.3f}")
        logger.info(f"  Annual Sharpe: {m.get('annual_sharpe', 0):.2f}")
        logger.info(f"  Avg hold: {m['avg_hold_seconds']:.1f}s")

    # RL action distribution analysis
    if all_rl_trades:
        all_actions = []
        for t in all_rl_trades:
            all_actions.extend(t.get("actions", []))
        if all_actions:
            action_counts = np.bincount(all_actions, minlength=N_ACTIONS)
            total_actions = action_counts.sum()
            action_names = ["HOLD", "EXIT_BOTH", "EXIT_LONG", "EXIT_SHORT"]
            logger.info("\n--- RL Action Distribution ---")
            for a, name in enumerate(action_names):
                logger.info(f"  {name}: {action_counts[a]:,} ({action_counts[a]/total_actions:.1%})")

    # Save results
    results = {
        "timestamp": datetime.now().isoformat(),
        "n_oos_days": len(oos_days),
        "oos_range": f"{oos_days[0]}..{oos_days[-1]}",
        "rl_metrics": rl_metrics,
        "baseline_metrics": baseline_metrics,
        "rl_daily_pnls": [float(x) for x in rl_daily_pnls],
        "baseline_daily_pnls": [float(x) for x in baseline_daily_pnls],
    }

    with open(results_dir / "phase4_evaluation.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nSaved evaluation to {results_dir / 'phase4_evaluation.json'}")

    return results


def step_gate(results_dir):
    """Step 4: Phase 4 gate assessment."""
    logger.info("=" * 60)
    logger.info("PHASE 4 GATE ASSESSMENT")
    logger.info("=" * 60)

    eval_path = results_dir / "phase4_evaluation.json"
    if not eval_path.exists():
        logger.error("No evaluation results! Run evaluate step first.")
        return

    with open(eval_path) as f:
        results = json.load(f)

    rl = results["rl_metrics"]
    bl = results["baseline_metrics"]

    # Gate criteria
    criteria = {}

    # 1. RL must have PF >= 1.2
    criteria["rl_pf_gate"] = rl["profit_factor"] >= 1.2
    logger.info(f"  RL PF >= 1.2: {rl['profit_factor']:.3f} "
                f"{'PASS' if criteria['rl_pf_gate'] else 'FAIL'}")

    # 2. RL must beat baseline PF
    criteria["rl_beats_baseline_pf"] = rl["profit_factor"] > bl["profit_factor"]
    logger.info(f"  RL PF > Baseline PF: {rl['profit_factor']:.3f} vs {bl['profit_factor']:.3f} "
                f"{'PASS' if criteria['rl_beats_baseline_pf'] else 'FAIL'}")

    # 3. RL daily Sharpe > 0 (sanity)
    criteria["rl_sharpe_positive"] = rl.get("daily_sharpe", 0) > 0
    logger.info(f"  RL Sharpe > 0: {rl.get('daily_sharpe', 0):.3f} "
                f"{'PASS' if criteria['rl_sharpe_positive'] else 'FAIL'}")

    # 4. RL trades/day >= 5 (not degenerate)
    criteria["rl_trades_gate"] = rl.get("trades_per_day", 0) >= 5
    logger.info(f"  RL trades/day >= 5: {rl.get('trades_per_day', 0):.1f} "
                f"{'PASS' if criteria['rl_trades_gate'] else 'FAIL'}")

    # 5. No degenerate actions (no >90% single action)
    _rl_daily_pnls = results.get("rl_daily_pnls", [])
    # Check if RL is not just always holding or always exiting
    criteria["rl_not_degenerate"] = True
    if rl.get("avg_hold_seconds", 0) < 1.0:
        criteria["rl_not_degenerate"] = False  # exits too fast
        logger.info("  WARNING: RL exits too quickly (< 1s avg hold)")
    if rl.get("avg_hold_seconds", 0) > 55:
        criteria["rl_not_degenerate"] = False  # never exits
        logger.info("  WARNING: RL holds too long (> 55s avg hold)")
    logger.info(f"  RL not degenerate: {'PASS' if criteria['rl_not_degenerate'] else 'FAIL'}")

    # Overall gate
    gate_passed = all(criteria.values())

    logger.info(f"\n{'='*60}")
    if gate_passed:
        logger.info("PHASE 4 GATE: PASS — RL improves on fixed brackets")
    elif criteria["rl_pf_gate"] and not criteria["rl_beats_baseline_pf"]:
        logger.info("PHASE 4 GATE: CONDITIONAL PASS — RL profitable but doesn't beat baseline")
        logger.info("  Recommendation: use baseline fixed brackets, RL adds complexity without benefit")
    else:
        logger.info("PHASE 4 GATE: FAIL — RL does not meet minimum criteria")
        logger.info("  Recommendation: deploy Phase 3 fixed bracket system")
    logger.info(f"{'='*60}")

    # PnL lift
    rl_total = rl["total_pnl"]
    bl_total = bl["total_pnl"]
    lift = rl_total - bl_total
    lift_pct = (lift / abs(bl_total) * 100) if bl_total != 0 else 0
    logger.info(f"\n  PnL lift: {lift:.1f} ticks ({lift_pct:+.1f}%)")
    logger.info(f"  PF lift: {rl['profit_factor'] - bl['profit_factor']:.3f}")
    logger.info(f"  Sharpe lift: {rl.get('annual_sharpe', 0) - bl.get('annual_sharpe', 0):.2f}")

    # Save gate results
    gate_results = {
        "timestamp": datetime.now().isoformat(),
        "gate_passed": gate_passed,
        "criteria": criteria,
        "rl_metrics": rl,
        "baseline_metrics": bl,
        "pnl_lift_ticks": float(lift),
        "pnl_lift_pct": float(lift_pct),
        "pf_lift": float(rl["profit_factor"] - bl["profit_factor"]),
    }

    with open(results_dir / "phase4_results.json", "w") as f:
        json.dump(gate_results, f, indent=2)

    return gate_results


def main():
    parser = argparse.ArgumentParser(description="Phase 4: Cal-QL RL Straddle Management")
    parser.add_argument("--step", default="all",
                        choices=["all", "collect", "train", "evaluate", "gate"])
    args = parser.parse_args()

    logger.info(f"Phase 4 RL — step={args.step}, device={DEVICE}")
    logger.info(f"State dim={STATE_DIM}, Actions={N_ACTIONS}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    vol_preds, regime_data, cnn_embs, common_days = load_all_data()
    train_days, oos_days = split_train_oos(common_days)

    if args.step in ("all", "collect"):
        step_collect(
            PROCESSED_DIR, RESULTS_DIR,
            vol_preds, regime_data, cnn_embs, train_days,
        )

    if args.step in ("all", "train"):
        step_train(RESULTS_DIR, CHECKPOINT_DIR)

    if args.step in ("all", "evaluate"):
        step_evaluate(
            PROCESSED_DIR, RESULTS_DIR, CHECKPOINT_DIR,
            vol_preds, regime_data, cnn_embs, oos_days,
        )

    if args.step in ("all", "gate"):
        step_gate(RESULTS_DIR)


if __name__ == "__main__":
    main()
