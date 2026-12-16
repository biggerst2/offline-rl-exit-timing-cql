"""
Advanced OFI Features — Decomposed MLOFI + Order Lifecycle (14 features).

Decomposes aggregated MLOFI by event type (Xu et al. 2019), reducing RMSE 65-75%.
Existing mbo_features.py has aggregated mlofi_10level — this adds event-type granularity.

Feature list:
  0  mlofi_arrivals_30s       MLOFI from ADD events only, distance-weighted 10 levels
  1  mlofi_arrivals_60s       Same, 60s window
  2  mlofi_cancels_30s        MLOFI from CANCEL events only
  3  mlofi_cancels_60s        Same, 60s window
  4  mlofi_fills_30s          MLOFI from TRADE/FILL events only
  5  mlofi_fills_60s          Same, 60s window
  6  mlofi_arrival_cancel_ratio  arrivals/cancels at BBO (30s)
  7  mlofi_imbalance_level_1  Per-level net OFI at level 1 (30s)
  8  mlofi_imbalance_level_5  Per-level net OFI at level 5 (30s)
  9  add_cancel_ratio_30s     count(adds)/count(cancels) in 30s
  10 mean_order_lifetime_filtered_30s  lifetime excluding <100ms algo orders
  11 modification_frequency_30s  ACT_MODIFY events/sec (30s)
  12 phantom_liquidity_score  orders >3 levels from BBO that cancel on approach (30s)

All features: causal (R1.1), expanding z-score (min_samples=100), clipped [-10,10].
"""
import logging
from typing import Dict, Optional

import numpy as np

from .mbo_parser import (
    ACT_ADD, ACT_CANCEL, ACT_MODIFY, ACT_TRADE, ACT_FILL, ACT_RESET,
    SIDE_BID, SIDE_ASK,
)

logger = logging.getLogger("nq_ts_rl.advanced_ofi")

TICK_SIZE = 0.25
NS_100MS = 100_000_000
NS_100MS_F = float(NS_100MS)
WIN_30S = 300   # 30s in 100ms bars
WIN_60S = 600   # 60s in 100ms bars

N_ADVANCED_OFI_FEATURES = 13
ADVANCED_OFI_FEATURE_NAMES = [
    "mlofi_arrivals_30s", "mlofi_arrivals_60s",
    "mlofi_cancels_30s", "mlofi_cancels_60s",
    "mlofi_fills_30s", "mlofi_fills_60s",
    "mlofi_arrival_cancel_ratio",
    "mlofi_imbalance_level_1", "mlofi_imbalance_level_5",
    "add_cancel_ratio_30s",
    "mean_order_lifetime_filtered_30s",
    "modification_frequency_30s",
    "phantom_liquidity_score",
]


def _rolling_sum(x: np.ndarray, window: int) -> np.ndarray:
    """Causal rolling sum."""
    out = np.zeros_like(x, dtype=np.float64)
    cs = np.nancumsum(x)
    out[window:] = cs[window:] - cs[:-window]
    out[:window] = cs[:window]
    return out


def _causal_zscore(features: np.ndarray, min_samples: int = 100) -> np.ndarray:
    """Causal expanding z-score normalization."""
    n, d = features.shape
    out = np.zeros_like(features)

    for j in range(d):
        col = features[:, j]
        rs = 0.0
        rss = 0.0
        for i in range(n):
            rs += col[i]
            rss += col[i] ** 2
            c = i + 1
            if c < min_samples:
                out[i, j] = 0.0
            else:
                mean = rs / c
                var = rss / c - mean ** 2
                std = max(np.sqrt(max(var, 0.0)), 1e-8)
                out[i, j] = (col[i] - mean) / std
    return out


def compute_advanced_ofi_features(
    events: np.ndarray,
    lob_snapshots: np.ndarray,
    bar_ts: np.ndarray,
    bar_interval_ns: int = NS_100MS,
    target_instrument_id: Optional[int] = None,
) -> np.ndarray:
    """Compute 13 advanced OFI features at bar resolution.

    Args:
        events: MBO event array (EVENT_DTYPE, sorted by ts_event)
        lob_snapshots: (T_snap, 10, 4) LOB snapshots [bid_px, bid_sz, ask_px, ask_sz]
        bar_ts: (T_bar,) target bar timestamps (ns)
        bar_interval_ns: Bar interval in nanoseconds
        target_instrument_id: Filter to front month

    Returns:
        (T_bar, 13) float32 array of advanced OFI features
    """
    n_bars = len(bar_ts)
    features = np.zeros((n_bars, N_ADVANCED_OFI_FEATURES), dtype=np.float32)

    if len(events) == 0:
        return features

    ts_start = bar_ts[0]

    # Filter to target instrument
    if target_instrument_id is not None:
        inst_mask = events["instrument_id"] == target_instrument_id
        ev = events[inst_mask]
    else:
        ev = events

    if len(ev) == 0:
        return features

    # Assign events to bars
    ev_bar_idx = ((ev["ts_event"] - ts_start) / bar_interval_ns).astype(np.int64)
    ev_bar_idx = np.clip(ev_bar_idx, 0, n_bars - 1)

    weights = np.array([1.0 / (lvl + 1) for lvl in range(10)])

    # --- Decomposed MLOFI by event type ---
    # For each event type, compute per-bar contribution to OFI at each level,
    # then distance-weight and aggregate.

    # We compute decomposed OFI from LOB snapshot diffs, attributed by event type.
    # Approach: accumulate per-bar, per-side signed size changes by action type.

    # Per-bar accumulators for decomposed OFI
    bar_add_bid = np.zeros(n_bars, dtype=np.float64)
    bar_add_ask = np.zeros(n_bars, dtype=np.float64)
    bar_cancel_bid = np.zeros(n_bars, dtype=np.float64)
    bar_cancel_ask = np.zeros(n_bars, dtype=np.float64)
    bar_fill_bid = np.zeros(n_bars, dtype=np.float64)
    bar_fill_ask = np.zeros(n_bars, dtype=np.float64)

    # Level-specific accumulators for levels 1 and 5
    bar_ofi_level1 = np.zeros(n_bars, dtype=np.float64)
    bar_ofi_level5 = np.zeros(n_bars, dtype=np.float64)

    # Count accumulators
    bar_add_count = np.zeros(n_bars, dtype=np.float64)
    bar_cancel_count = np.zeros(n_bars, dtype=np.float64)
    bar_modify_count = np.zeros(n_bars, dtype=np.float64)

    # BBO at each bar for level assignment (from LOB snapshots)
    n_snaps = min(len(lob_snapshots), n_bars)
    bbo_bid = np.zeros(n_bars, dtype=np.float64)
    bbo_ask = np.zeros(n_bars, dtype=np.float64)
    if n_snaps > 0:
        bbo_bid[:n_snaps] = lob_snapshots[:n_snaps, 0, 0]
        bbo_ask[:n_snaps] = lob_snapshots[:n_snaps, 0, 2]
        # Forward-fill
        if n_snaps < n_bars:
            bbo_bid[n_snaps:] = bbo_bid[n_snaps - 1]
            bbo_ask[n_snaps:] = bbo_ask[n_snaps - 1]

    # Process events
    # Order tracking for lifetime computation
    order_add_time: Dict[int, int] = {}
    bar_lifetime_sum = np.zeros(n_bars, dtype=np.float64)
    bar_lifetime_count = np.zeros(n_bars, dtype=np.float64)

    # Phantom liquidity tracking
    phantom_add_time: Dict[int, int] = {}  # oid -> bar_idx when added far from BBO
    phantom_add_px: Dict[int, float] = {}
    phantom_add_side: Dict[int, int] = {}
    bar_phantom_count = np.zeros(n_bars, dtype=np.float64)

    for j in range(len(ev)):
        act = ev["action"][j]
        sd = ev["side"][j]
        px = ev["price"][j]
        sz = float(ev["size"][j])
        oid = int(ev["order_id"][j])
        bi = ev_bar_idx[j]
        ts = int(ev["ts_event"][j])

        # Determine level relative to BBO
        bb = bbo_bid[bi]
        ba = bbo_ask[bi]
        if bb > 0 and ba > 0 and px > 0:
            if sd == SIDE_BID:
                level = max(0, int(round((bb - px) / TICK_SIZE)))
            elif sd == SIDE_ASK:
                level = max(0, int(round((px - ba) / TICK_SIZE)))
            else:
                level = 99
        else:
            level = 99

        level_weight = weights[min(level, 9)] if level < 10 else 0.0

        if act == ACT_ADD:
            bar_add_count[bi] += 1
            # Decomposed MLOFI: arrivals contribute positive OFI on bid, negative on ask
            if sd == SIDE_BID:
                bar_add_bid[bi] += sz * level_weight
            elif sd == SIDE_ASK:
                bar_add_ask[bi] += sz * level_weight

            # Level-specific OFI
            if level == 0:
                if sd == SIDE_BID:
                    bar_ofi_level1[bi] += sz
                elif sd == SIDE_ASK:
                    bar_ofi_level1[bi] -= sz
            elif level == 4:
                if sd == SIDE_BID:
                    bar_ofi_level5[bi] += sz
                elif sd == SIDE_ASK:
                    bar_ofi_level5[bi] -= sz

            # Track for lifetime
            order_add_time[oid] = ts

            # Phantom liquidity: orders placed >3 levels from BBO
            if level > 3:
                phantom_add_time[oid] = bi
                phantom_add_px[oid] = px
                phantom_add_side[oid] = sd

        elif act == ACT_CANCEL:
            bar_cancel_count[bi] += 1
            if sd == SIDE_BID:
                bar_cancel_bid[bi] += sz * level_weight
            elif sd == SIDE_ASK:
                bar_cancel_ask[bi] += sz * level_weight

            if level == 0:
                if sd == SIDE_BID:
                    bar_ofi_level1[bi] -= sz
                elif sd == SIDE_ASK:
                    bar_ofi_level1[bi] += sz
            elif level == 4:
                if sd == SIDE_BID:
                    bar_ofi_level5[bi] -= sz
                elif sd == SIDE_ASK:
                    bar_ofi_level5[bi] += sz

            # Lifetime (filtered: exclude <100ms)
            if oid in order_add_time:
                lifetime_ns = ts - order_add_time[oid]
                if lifetime_ns >= 100_000_000:  # >= 100ms
                    lifetime_s = lifetime_ns / 1e9
                    bar_lifetime_sum[bi] += lifetime_s
                    bar_lifetime_count[bi] += 1
                del order_add_time[oid]

            # Phantom: cancel of far-from-BBO order when BBO approached
            if oid in phantom_add_time:
                add_px = phantom_add_px[oid]
                add_sd = phantom_add_side[oid]
                # Check if BBO moved toward the order since it was placed
                if add_sd == SIDE_BID and bb > 0:
                    if (bb - add_px) / TICK_SIZE <= 2:
                        bar_phantom_count[bi] += 1
                elif add_sd == SIDE_ASK and ba > 0:
                    if (add_px - ba) / TICK_SIZE <= 2:
                        bar_phantom_count[bi] += 1
                del phantom_add_time[oid]
                del phantom_add_px[oid]
                del phantom_add_side[oid]

        elif act == ACT_MODIFY:
            bar_modify_count[bi] += 1

        elif act in (ACT_TRADE, ACT_FILL):
            if sd == SIDE_BID:
                bar_fill_bid[bi] += sz * level_weight
            elif sd == SIDE_ASK:
                bar_fill_ask[bi] += sz * level_weight

            if level == 0:
                if sd == SIDE_BID:
                    bar_ofi_level1[bi] -= sz
                elif sd == SIDE_ASK:
                    bar_ofi_level1[bi] += sz
            elif level == 4:
                if sd == SIDE_BID:
                    bar_ofi_level5[bi] -= sz
                elif sd == SIDE_ASK:
                    bar_ofi_level5[bi] += sz

            # Lifetime for fills
            if oid in order_add_time:
                lifetime_ns = ts - order_add_time[oid]
                if lifetime_ns >= 100_000_000:
                    lifetime_s = lifetime_ns / 1e9
                    bar_lifetime_sum[bi] += lifetime_s
                    bar_lifetime_count[bi] += 1
                if act == ACT_FILL:
                    del order_add_time[oid]

            # Clean phantom tracking on fills
            phantom_add_time.pop(oid, None)
            phantom_add_px.pop(oid, None)
            phantom_add_side.pop(oid, None)

        elif act == ACT_RESET:
            order_add_time.clear()
            phantom_add_time.clear()
            phantom_add_px.clear()
            phantom_add_side.clear()

    # --- Feature 0-1: MLOFI arrivals (30s, 60s) ---
    # OFI from arrivals: bid adds increase OFI, ask adds decrease
    bar_arrival_ofi = bar_add_bid - bar_add_ask
    features[:, 0] = _rolling_sum(bar_arrival_ofi, WIN_30S)
    features[:, 1] = _rolling_sum(bar_arrival_ofi, WIN_60S)

    # --- Feature 2-3: MLOFI cancels (30s, 60s) ---
    # Cancels are the reverse: bid cancels decrease OFI, ask cancels increase
    bar_cancel_ofi = -(bar_cancel_bid - bar_cancel_ask)
    features[:, 2] = _rolling_sum(bar_cancel_ofi, WIN_30S)
    features[:, 3] = _rolling_sum(bar_cancel_ofi, WIN_60S)

    # --- Feature 4-5: MLOFI fills (30s, 60s) ---
    # Fills remove resting orders: bid fills decrease OFI, ask fills increase
    bar_fill_ofi = -(bar_fill_bid - bar_fill_ask)
    features[:, 4] = _rolling_sum(bar_fill_ofi, WIN_30S)
    features[:, 5] = _rolling_sum(bar_fill_ofi, WIN_60S)

    # --- Feature 6: Arrival/cancel ratio at BBO (30s) ---
    roll_add_bbo = _rolling_sum(bar_add_bid + bar_add_ask, WIN_30S)
    roll_cancel_bbo = _rolling_sum(bar_cancel_bid + bar_cancel_ask, WIN_30S)
    safe_cancel = np.where(roll_cancel_bbo > 0, roll_cancel_bbo, 1.0)
    features[:, 6] = np.where(
        roll_cancel_bbo > 0,
        roll_add_bbo / safe_cancel,
        1.0
    )

    # --- Feature 7-8: Per-level OFI at levels 1 and 5 (30s) ---
    features[:, 7] = _rolling_sum(bar_ofi_level1, WIN_30S)
    features[:, 8] = _rolling_sum(bar_ofi_level5, WIN_30S)

    # --- Feature 9: Add/cancel count ratio (30s) ---
    roll_add_cnt = _rolling_sum(bar_add_count, WIN_30S)
    roll_cancel_cnt = _rolling_sum(bar_cancel_count, WIN_30S)
    safe_cancel_cnt = np.where(roll_cancel_cnt > 0, roll_cancel_cnt, 1.0)
    features[:, 9] = np.where(
        roll_cancel_cnt > 0,
        roll_add_cnt / safe_cancel_cnt,
        1.0
    )

    # --- Feature 10: Mean order lifetime filtered (excluding <100ms, 30s) ---
    roll_life_sum = _rolling_sum(bar_lifetime_sum, WIN_30S)
    roll_life_cnt = _rolling_sum(bar_lifetime_count, WIN_30S)
    safe_life_cnt = np.where(roll_life_cnt > 0, roll_life_cnt, 1.0)
    features[:, 10] = np.where(roll_life_cnt > 0, roll_life_sum / safe_life_cnt, 0.0)

    # --- Feature 11: Modification frequency (events/sec, 30s) ---
    features[:, 11] = _rolling_sum(bar_modify_count, WIN_30S) / 30.0

    # --- Feature 12: Phantom liquidity score (30s) ---
    features[:, 12] = _rolling_sum(bar_phantom_count, WIN_30S)

    # Replace NaN/inf
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    # Causal z-score
    features = _causal_zscore(features)

    # Clip
    features = np.clip(features, -10.0, 10.0)

    logger.info(f"  Advanced OFI features: shape={features.shape}, "
                f"range=[{features.min():.2f}, {features.max():.2f}]")
    return features
