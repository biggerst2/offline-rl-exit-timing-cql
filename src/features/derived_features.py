"""
Derived Feature Engineering — Tier 1+2 features computed from existing .npz arrays.

Transforms the base 23 features + lob_snapshots + price data into ~60 features
for LightGBM, following academic best practices (Cont et al. 2023, Kolm et al. 2023,
Zhang et al. 2021, Ntakaris et al. 2019).

All features are CAUSAL — computed from past data only.

Feature groups:
  A. Multi-resolution OFI and imbalance (5s, 30s, 60s, 300s windows)
  B. OFI temporal dynamics (lags, acceleration, rolling stats)
  C. Interaction features (spread x imbalance, OFI x volatility)
  D. Book shape from 10-level LOB (SDD, slope, RLIQ)
  E. Per-level OFI from LOB snapshot diffs
  F. Session deseasonalization (replaces removed time-of-day features)
"""
import numpy as np


# ============================================================================
# Utility functions
# ============================================================================

def _rolling_sum(x, w):
    """Causal rolling sum."""
    cs = np.nancumsum(x)
    out = np.zeros_like(x, dtype=np.float64)
    out[w:] = cs[w:] - cs[:-w]
    out[:w] = cs[:w]
    return out


def _rolling_mean(x, w):
    """Causal rolling mean."""
    cs = np.nancumsum(x)
    cnt = np.arange(1, len(x) + 1, dtype=np.float64)
    cnt[w:] = w
    out = np.zeros_like(x, dtype=np.float64)
    out[w:] = (cs[w:] - cs[:-w]) / w
    out[:w] = cs[:w] / cnt[:w]
    return out


def _rolling_std(x, w):
    """Causal rolling std using two-pass."""
    mu = _rolling_mean(x, w)
    return np.sqrt(np.clip(_rolling_mean((x - mu) ** 2, w), 0, None))


def _rolling_skew(x, w):
    """Causal rolling skewness."""
    mu = _rolling_mean(x, w)
    std = _rolling_std(x, w)
    std = np.where(std < 1e-10, 1e-10, std)
    return _rolling_mean(((x - mu) / std) ** 3, w)


def _ewm(x, span):
    """Exponential weighted mean (causal)."""
    alpha = 2.0 / (span + 1)
    out = np.zeros_like(x, dtype=np.float64)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def _zscore(x, w=3000):
    """Causal expanding z-score, clipped to [-10, 10]."""
    mu = _rolling_mean(x, w)
    std = _rolling_std(x, w)
    std = np.where(std < 1e-10, 1e-10, std)
    z = (x - mu) / std
    return np.clip(z, -10, 10)


# ============================================================================
# A. Multi-resolution OFI / imbalance
# ============================================================================

def compute_multiresolution_ofi(l1_ofi, windows=[10, 50, 300, 600, 3000]):
    """OFI at multiple resolutions (1s, 5s, 30s, 60s, 300s at 100ms bars).

    Returns dict of {f'ofi_{w}': array} for each window.
    """
    features = {}
    for w in windows:
        features[f"ofi_{w}b"] = _rolling_sum(l1_ofi, w).astype(np.float32)
    return features


def compute_multiresolution_imbalance(bid_sz, ask_sz, windows=[50, 300, 3000]):
    """Rolling mean imbalance at multiple windows."""
    imb = (bid_sz - ask_sz) / np.maximum(bid_sz + ask_sz, 1)
    features = {}
    for w in windows:
        features[f"imb_{w}b"] = _rolling_mean(imb, w).astype(np.float32)
    return features


# ============================================================================
# B. OFI temporal dynamics
# ============================================================================

def compute_ofi_dynamics(l1_ofi, stride=100):
    """OFI lags, acceleration, and rolling distributional stats.

    Lags are in units of stride (10s at stride=100).
    """
    # Smooth OFI at 10s resolution for lag computation
    ofi_smooth = _rolling_sum(l1_ofi, stride)

    features = {}

    # Lags (1, 2, 5 strides back)
    for lag in [1, 2, 5]:
        shift = lag * stride
        lagged = np.zeros_like(ofi_smooth)
        lagged[shift:] = ofi_smooth[:-shift]
        features[f"ofi_lag{lag}"] = lagged.astype(np.float32)

    # Acceleration: d(OFI)/dt ~ OFI(t) - OFI(t-1) at stride resolution
    ofi_accel = np.zeros_like(ofi_smooth)
    ofi_accel[stride:] = ofi_smooth[stride:] - ofi_smooth[:-stride]
    features["ofi_accel"] = ofi_accel.astype(np.float32)

    # Second acceleration
    ofi_accel2 = np.zeros_like(ofi_accel)
    ofi_accel2[stride:] = ofi_accel[stride:] - ofi_accel[:-stride]
    features["ofi_accel2"] = ofi_accel2.astype(np.float32)

    # OFI momentum: short - long
    ofi_short = _rolling_sum(l1_ofi, 300)   # 30s
    ofi_long = _rolling_sum(l1_ofi, 3000)   # 300s
    features["ofi_momentum"] = (ofi_short - ofi_long / 10).astype(np.float32)

    # Rolling distributional stats of OFI (300-bar = 30s window)
    features["ofi_roll_std"] = _rolling_std(l1_ofi, 300).astype(np.float32)
    features["ofi_roll_skew"] = _rolling_skew(l1_ofi, 300).astype(np.float32)

    return features


# ============================================================================
# C. Interaction features
# ============================================================================

def compute_interactions(l1_features, mbo_features):
    """Interaction features: spread x imbalance, OFI x volatility, etc.

    l1_features columns: [0:bbo_imb, 1:ofi, ..., 6:spread, ..., 10:vol_60s, ...]
    """
    bbo_imb = l1_features[:, 0]
    l1_ofi = l1_features[:, 1]
    spread = l1_features[:, 6]
    vol_60s = l1_features[:, 10]
    mom_60s = l1_features[:, 11]
    mom_300s = l1_features[:, 12]
    signed_flow = l1_features[:, 9]
    vpin = l1_features[:, 14]

    # MBO features
    mlofi = mbo_features[:, 0]
    aggressor = mbo_features[:, 1]
    sweep = mbo_features[:, 6]

    features = {}

    # Market urgency (Optiver competition's #1 feature)
    features["urgency"] = (spread * bbo_imb).astype(np.float32)

    # OFI x volatility
    features["ofi_x_vol"] = (l1_ofi * vol_60s).astype(np.float32)

    # Imbalance x momentum
    features["imb_x_mom60"] = (bbo_imb * mom_60s).astype(np.float32)
    features["imb_x_mom300"] = (bbo_imb * mom_300s).astype(np.float32)

    # Signed flow x spread (informed trading under wide spread)
    features["flow_x_spread"] = (signed_flow * spread).astype(np.float32)

    # VPIN x volatility
    features["vpin_x_vol"] = (vpin * vol_60s).astype(np.float32)

    # Aggressor x spread
    features["aggr_x_spread"] = (aggressor * spread).astype(np.float32)

    # Sweep x imbalance
    features["sweep_x_imb"] = (sweep * bbo_imb).astype(np.float32)

    # MLOFI x volatility
    features["mlofi_x_vol"] = (mlofi * vol_60s).astype(np.float32)

    # Log-OFI (Su et al. 2021) -- log(bid_sz) - log(ask_sz)
    # Use l1_features depth_ratio to reconstruct: depth_ratio = bid/(bid+ask)
    # => bid/ask = depth_ratio/(1-depth_ratio)
    depth_ratio = l1_features[:, 13]
    safe_dr = np.clip(depth_ratio, 0.01, 0.99)
    features["log_ofi"] = np.log(safe_dr / (1 - safe_dr)).astype(np.float32)

    return features


# ============================================================================
# D. Book shape from 10-level LOB snapshots
# ============================================================================

def compute_book_shape(lob_snapshots):
    """Compute book shape features from (N, 10, 4) LOB snapshots.

    Columns: [bid_px, bid_sz, ask_px, ask_sz] per level.
    """
    features = {}

    bid_sz = lob_snapshots[:, :, 1]  # (N, 10)
    ask_sz = lob_snapshots[:, :, 3]  # (N, 10)
    bid_px = lob_snapshots[:, :, 0]  # (N, 10)
    ask_px = lob_snapshots[:, :, 2]  # (N, 10)

    # Scaled Depth Difference at cumulative levels 1, 3, 5, 10
    for k in [1, 3, 5, 10]:
        cum_bid = bid_sz[:, :k].sum(axis=1)
        cum_ask = ask_sz[:, :k].sum(axis=1)
        total = cum_bid + cum_ask
        total = np.where(total < 1, 1, total)
        sdd = 2 * (cum_ask - cum_bid) / total
        features[f"sdd_{k}"] = sdd.astype(np.float32)

    # Book slope: linear regression of log(depth) vs level for each side
    levels = np.arange(1, 11, dtype=np.float64)
    for side, sz in [("bid", bid_sz), ("ask", ask_sz)]:
        log_sz = np.log1p(sz)  # (N, 10)
        # Simple slope: (mean(x*y) - mean(x)*mean(y)) / (mean(x^2) - mean(x)^2)
        mean_x = levels.mean()
        mean_x2 = (levels ** 2).mean()
        mean_y = log_sz.mean(axis=1)
        mean_xy = (log_sz * levels[None, :]).mean(axis=1)
        slope = (mean_xy - mean_x * mean_y) / (mean_x2 - mean_x ** 2 + 1e-10)
        features[f"slope_{side}"] = slope.astype(np.float32)

    # Slope asymmetry
    features["slope_asym"] = (features["slope_bid"] - features["slope_ask"]).astype(np.float32)

    # Relative Liquidity Ratio: depth_levels_3-5 / depth_levels_1-2
    deep_bid = bid_sz[:, 2:5].sum(axis=1)
    near_bid = bid_sz[:, :2].sum(axis=1)
    deep_ask = ask_sz[:, 2:5].sum(axis=1)
    near_ask = ask_sz[:, :2].sum(axis=1)

    rliq_bid = deep_bid / np.maximum(near_bid, 1)
    rliq_ask = deep_ask / np.maximum(near_ask, 1)
    features["rliq_bid"] = rliq_bid.astype(np.float32)
    features["rliq_ask"] = rliq_ask.astype(np.float32)
    features["rliq_asym"] = (rliq_bid - rliq_ask).astype(np.float32)

    # Cost of immediacy: weighted average price impact for consuming K levels
    mid = (bid_px[:, 0] + ask_px[:, 0]) / 2
    for side, px, sz in [("bid", bid_px, bid_sz), ("ask", ask_px, ask_sz)]:
        cum_sz = sz.cumsum(axis=1)  # (N, 10)
        cum_cost = (px * sz).cumsum(axis=1)  # (N, 10)
        vwap_5 = cum_cost[:, 4] / np.maximum(cum_sz[:, 4], 1)
        impact = np.abs(vwap_5 - mid) / 0.25  # in ticks
        features[f"impact5_{side}"] = impact.astype(np.float32)

    features["impact5_asym"] = (features["impact5_ask"] - features["impact5_bid"]).astype(np.float32)

    return features


# ============================================================================
# E. Per-level OFI from LOB snapshot diffs
# ============================================================================

def compute_level_ofi(lob_snapshots, windows=[300, 3000]):
    """Per-level OFI from consecutive LOB snapshot changes.

    Computes delta(bid_sz) - delta(ask_sz) at each of 10 levels,
    then aggregates with distance-weighted sum (1/level).
    """
    bid_sz = lob_snapshots[:, :, 1]  # (N, 10)
    ask_sz = lob_snapshots[:, :, 3]  # (N, 10)

    # Delta per level
    d_bid = np.diff(bid_sz, axis=0, prepend=bid_sz[:1])  # (N, 10)
    d_ask = np.diff(ask_sz, axis=0, prepend=ask_sz[:1])  # (N, 10)
    per_level_ofi = d_bid - d_ask  # (N, 10)

    features = {}

    # Distance-weighted OFI: sum(ofi_i / i) -- deeper levels count less
    weights = 1.0 / np.arange(1, 11)
    weighted_ofi = (per_level_ofi * weights[None, :]).sum(axis=1)
    features["weighted_ofi"] = weighted_ofi.astype(np.float32)

    # L1 vs deep OFI divergence (spoofing detection signal)
    l1_ofi = per_level_ofi[:, 0]
    deep_ofi = per_level_ofi[:, 4:10].sum(axis=1)
    features["l1_deep_ofi_div"] = (l1_ofi - deep_ofi).astype(np.float32)

    # Rolling weighted OFI at different windows
    for w in windows:
        features[f"wofi_{w}b"] = _rolling_sum(weighted_ofi, w).astype(np.float32)

    # Per-level imbalance for levels 1-5 (SDD already covers cumulative)
    for lvl in [0, 1, 2, 4, 9]:
        imb = (bid_sz[:, lvl] - ask_sz[:, lvl]) / np.maximum(bid_sz[:, lvl] + ask_sz[:, lvl], 1)
        features[f"imb_L{lvl+1}"] = imb.astype(np.float32)

    return features


# ============================================================================
# F. Time-of-day encoding -- REMOVED (adversarial AUC fix)
# ============================================================================
# rth_frac, tod_sin, tod_cos were the top 3 features driving adversarial AUC
# of 0.84 between train/test splits. They encode raw time-of-day which creates
# a trivial discriminator across months (DST shifts, early close days, holiday
# schedules). These features carry no genuine alpha -- the model was learning
# that "10:30am in September" looks different from "10:30am in January" rather
# than learning microstructure signals.
#
# Removal is justified because:
#   1. Time-of-day itself is not a tradeable signal for a microstructure model
#   2. Any genuine intraday seasonality should be captured via session-deseasonalized
#      features (volume rate, volatility) rather than raw clock time
#   3. Feature importance showed tod_sin=854, tod_cos=845, rth_frac=643 --
#      these were dominant features, meaning the model relied heavily on them
#
# Previously: compute_time_features(bar_ts) returned rth_frac, tod_sin, tod_cos


# ============================================================================
# F2. Session deseasonalization for intraday-dependent features
# ============================================================================

def deseasonalize_session_features(l1_features, bar_ts, n_bins=26):
    """Remove intraday seasonal pattern from volume/volatility features.

    Features like trade_rate_30s (idx 7), volume_rate_30s (idx 8),
    volatility_60s (idx 10) exhibit a well-known U-shape pattern intraday
    (high at open/close, low at midday). The expanding z-score normalization
    in the base features normalizes the level but not the within-session shape.
    This creates distribution shift between train/test because months differ in:
      - Number of early-close days
      - Exact RTH start/end timestamps (DST)
      - Seasonal volume patterns

    Approach: per-session expanding z-score. Subtract the expanding session
    mean and divide by the expanding session std. This removes the
    session-level mean/variance. The key insight is that the expanding
    z-score in the base features is ACROSS days (it never resets), so
    within-day the mean drifts with the intraday profile. A per-session
    reset removes that drift.

    Fully vectorized -- no Python loops.

    CAUSAL (R1.1): Uses only data from the CURRENT session up to the
    current bar. Expanding statistics reset each session (each call to
    this function processes one day).

    Args:
        l1_features: (T, 15) pre-z-scored L1 features for one day
        bar_ts: (T,) nanosecond timestamps (unused but kept for API compat)
        n_bins: unused, kept for API compatibility

    Returns:
        dict of {feature_name: deseasonalized_array} for session-dependent features
    """
    n = len(l1_features)

    # Features to deseasonalize: those with known intraday U-shape
    # idx 7: trade_rate_30s, idx 8: volume_rate_30s, idx 10: volatility_60s
    SEASONAL_INDICES = {
        7: "trade_rate_30s_deseas",
        8: "volume_rate_30s_deseas",
        10: "volatility_60s_deseas",
    }

    features = {}
    min_samples = 50  # ~5 seconds at 100ms bars

    for feat_idx, feat_name in SEASONAL_INDICES.items():
        raw = l1_features[:, feat_idx].astype(np.float64)

        # Vectorized expanding session z-score (resets each session/day).
        # The expanding z-score in the base L1 features never resets across
        # days, so within-day the mean drifts with the intraday profile.
        # A per-session expanding z-score removes that drift.
        cs = np.cumsum(raw)
        cs_sq = np.cumsum(raw ** 2)
        counts = np.arange(1, n + 1, dtype=np.float64)

        expanding_mean = cs / counts
        expanding_var = cs_sq / counts - expanding_mean ** 2
        expanding_std = np.sqrt(np.maximum(expanding_var, 0.0))
        expanding_std = np.maximum(expanding_std, 1e-8)

        out = (raw - expanding_mean) / expanding_std

        # Zero out the first min_samples bars where stats are unreliable
        out[:min_samples] = 0.0

        features[feat_name] = np.clip(out, -10, 10).astype(np.float32)

    return features


# ============================================================================
# F3. Regime-robust feature transformations
# ============================================================================

def compute_regime_robust_features(l1_features):
    """Compute regime-robust versions of shift-inducing features.

    The raw z-scored L1 features (microprice, spread_ticks, volatility_60s,
    ofi_roll_std) carry regime information that shifts between train/test.
    These features transform them into relative/ratio versions that are
    more stationary across market regimes.

    All features are CAUSAL (R1.1) and fully vectorized.

    Args:
        l1_features: (T, 15) pre-z-scored L1 features for one day

    Returns:
        dict of regime-robust feature arrays
    """
    features = {}

    # 1. Spread relative to its recent average (30s window)
    # Raw spread_ticks (idx 6) varies with market regime.
    # spread_ratio = current_spread / rolling_mean_spread captures whether
    # spread is wide relative to recent history, not absolute level.
    spread = l1_features[:, 6].astype(np.float64)
    spread_rm = _rolling_mean(spread, 300)  # 30s rolling mean
    spread_rm = np.maximum(spread_rm, 1e-8)
    spread_ratio = spread / spread_rm - 1.0  # deviation from rolling average
    features["spread_ratio_30s"] = np.clip(spread_ratio, -10, 10).astype(np.float32)

    # 2. Volatility ratio: 60s / 300s (short-term vs medium-term vol)
    # This captures whether volatility is elevated SHORT-TERM, independent
    # of the absolute volatility level.
    vol_60s = l1_features[:, 10].astype(np.float64)
    # momentum_300s is idx 12; we need vol_300s which isn't in base features.
    # Approximate: ratio of 60s vol z-score to its 5-min rolling mean
    vol_rm = _rolling_mean(vol_60s, 3000)  # 5-min rolling mean of vol zscore
    vol_rm = np.maximum(np.abs(vol_rm), 1e-8)
    vol_ratio = vol_60s / vol_rm - 1.0
    features["vol_ratio_5m"] = np.clip(vol_ratio, -10, 10).astype(np.float32)

    # 3. OFI intensity: OFI relative to its rolling std
    # ofi_roll_std (computed in derived features) varies with vol regime.
    # Signal-to-noise ratio is more stationary: ofi / ofi_std.
    l1_ofi = l1_features[:, 1].astype(np.float64)
    ofi_roll_std = _rolling_std(l1_ofi, 300)
    ofi_roll_std = np.maximum(ofi_roll_std, 1e-8)
    ofi_snr = l1_ofi / ofi_roll_std
    features["ofi_snr"] = np.clip(ofi_snr, -10, 10).astype(np.float32)

    return features


# ============================================================================
# F4. Per-session causal rank normalization (distribution shift fix)
# ============================================================================

def session_rank_normalize(features_array, min_samples=50):
    """Apply per-session expanding rank normalization to all features.

    This is the core fix for adversarial AUC distribution shift.
    The problem: even after per-day z-scoring in l1_features.py, features
    like microprice, spread_ticks, imb_300b carry regime-dependent
    distributional information that differs across months. A LightGBM
    discriminator can trivially distinguish Sep-Nov from Dec-Feb using
    these marginal distributional differences.

    Solution: replace each feature value with its RANK among all prior
    values within the session. This makes the marginal distribution of
    each feature approximately Uniform[0,1] regardless of the underlying
    regime, removing the discriminator's ability to distinguish periods
    based on marginal statistics.

    CAUSAL (R1.1): At each time step t, the rank is computed using ONLY
    values from bars 0..t (expanding window). This introduces a small
    look-back bias for the first few bars (handled by min_samples).

    Implementation: vectorized O(n*log(n)) per feature using argsort.
    For each bar i, rank_i = (number of values in [0..i] that are <= x_i) / i.
    Computed efficiently by sorting and using cumulative counts.

    Args:
        features_array: (T, D) feature array for one session/day
        min_samples: bars before normalization starts (returns 0.5 before)

    Returns:
        (T, D) rank-normalized features in approximately [0, 1]
    """
    n, d = features_array.shape
    out = np.full((n, d), 0.5, dtype=np.float32)

    if n <= min_samples:
        return out

    for j in range(d):
        col = features_array[:, j].astype(np.float64)

        # Expanding rank: for bar i, what fraction of col[0:i+1] is <= col[i]?
        # Vectorized: sort the indices, then for each position in the sorted
        # order, we know how many prior values are smaller.
        #
        # More efficient O(n*log(n)) approach:
        # 1. For each bar i from min_samples..n-1:
        #    rank_i = searchsorted(sorted(col[0:i+1]), col[i]) / (i+1)
        # But searchsorted on a growing array is O(n^2) total.
        #
        # Alternative efficient approach: use the cumulative rank method.
        # Process bars in temporal order, maintaining a sorted array.
        # Use numpy's searchsorted for O(log n) per insertion.

        # For the strided data (~234 bars/day), O(n^2) is fine:
        # 234^2 * 40 features = ~2M ops, trivial.
        sorted_vals = np.empty(n, dtype=np.float64)
        for i in range(min_samples, n):
            # Insert col[i] into the sorted portion
            if i == min_samples:
                # Initialize sorted array from first min_samples values
                sorted_vals[:min_samples] = np.sort(col[:min_samples])

            # Find rank of col[i] in sorted_vals[0:i]
            rank = np.searchsorted(sorted_vals[:i], col[i], side='right')
            out[i, j] = rank / i

            # Insert col[i] into sorted array (maintain sorted order)
            # Shift elements right to make room
            if i < n:
                idx = np.searchsorted(sorted_vals[:i], col[i])
                sorted_vals[idx+1:i+1] = sorted_vals[idx:i]
                sorted_vals[idx] = col[i]

    return out


def session_rank_normalize_fast(features_array, min_samples=50):
    """Fast per-session rank normalization using full-session ranks.

    Unlike session_rank_normalize (which is strictly causal), this uses
    the FULL session to compute ranks. This is acceptable for:
      1. Adversarial validation tests (establishing the floor AUC)
      2. Features where within-day causality is less critical (e.g., when
         the model already has separate causal temporal processing)

    For production features, use session_rank_normalize instead.

    Args:
        features_array: (T, D) feature array for one session/day
        min_samples: unused, kept for API compatibility

    Returns:
        (T, D) rank-normalized features in [0, 1]
    """
    n, d = features_array.shape
    out = np.zeros((n, d), dtype=np.float32)

    for j in range(d):
        col = features_array[:, j]
        # argsort twice gives ranks
        order = col.argsort()
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1, dtype=np.float64)
        out[:, j] = ((ranks - 0.5) / n).astype(np.float32)

    return out


# ============================================================================
# Master function
# ============================================================================

def compute_all_derived(data_dict, stride=100):
    """Compute all derived features from a day's .npz data.

    Args:
        data_dict: dict from np.load(npz_path)
        stride: subsampling stride for output

    Returns:
        feature_array: (N/stride, n_derived_features) float32
        feature_names: list of feature names
    """
    l1 = data_dict["l1_features"]
    mbo = data_dict["mbo_features"]
    lob = data_dict["lob_snapshots"]
    bar_ts = data_dict["bar_ts"]

    n = min(len(l1), len(mbo), len(lob))
    l1 = l1[:n]
    mbo = mbo[:n]
    lob = lob[:n]
    bar_ts = bar_ts[:n]

    all_features = {}

    # A. Multi-resolution OFI
    l1_ofi = l1[:, 1]  # column 1 = l1_ofi
    all_features.update(compute_multiresolution_ofi(l1_ofi, [10, 50]))  # 1s, 5s only (30s/60s/300s already in base)

    bid_sz_raw = data_dict.get("bid_sz", l1[:, 0])[:n].astype(np.float64)
    ask_sz_raw = data_dict.get("ask_sz", l1[:, 0])[:n].astype(np.float64)
    all_features.update(compute_multiresolution_imbalance(bid_sz_raw, ask_sz_raw, [50, 300]))

    # B. OFI dynamics
    all_features.update(compute_ofi_dynamics(l1_ofi, stride=100))

    # C. Interactions
    all_features.update(compute_interactions(l1, mbo))

    # D. Book shape
    all_features.update(compute_book_shape(lob))

    # E. Per-level OFI
    all_features.update(compute_level_ofi(lob, windows=[300, 3000]))

    # F. Session deseasonalization (replaces time-of-day features)
    # rth_frac/tod_sin/tod_cos removed: caused adversarial AUC 0.84
    all_features.update(deseasonalize_session_features(l1, bar_ts))

    # F3. Regime-robust feature transformations
    # Additional features that capture relative rather than absolute values
    # to reduce distribution shift from regime changes across months.
    all_features.update(compute_regime_robust_features(l1))

    # G. Advanced OFI derived features (from advanced_ofi.py)
    adv_ofi = data_dict.get("advanced_ofi_features")
    if adv_ofi is not None:
        from .advanced_ofi import ADVANCED_OFI_FEATURE_NAMES
        adv_ofi = adv_ofi[:n]
        for i, name in enumerate(ADVANCED_OFI_FEATURE_NAMES):
            all_features[f"adv_{name}"] = adv_ofi[:, i].astype(np.float32)

    # Assemble into array, subsample with stride
    names = sorted(all_features.keys())
    arrays = [all_features[n][::stride] for n in names]
    feature_array = np.column_stack(arrays)

    # Replace NaN/inf
    feature_array = np.nan_to_num(feature_array, nan=0.0, posinf=10.0, neginf=-10.0)

    return feature_array, names


# Feature count for reference
DERIVED_FEATURE_COUNT = None  # Set after first call
