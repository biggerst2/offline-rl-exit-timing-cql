"""
HMM Regime Detector — intraday market regime classification.

Uses Gaussian HMM on rolling window features to detect 3 market states:
  - HIGH_VOL (0): High volatility, high activity → good for straddles
  - NORMAL  (1): Moderate conditions → selective straddle
  - LOW_VOL (2): Low volatility, tight spreads → market-making territory

Features (computed at 5s resolution from 100ms L1 bars):
  - volatility_60s (L1 feat 10): rolling 60s realized vol
  - trade_rate_30s (L1 feat 7): trading activity
  - volume_rate_30s (L1 feat 8): volume activity
  - spread_ticks (L1 feat 6): bid-ask spread
  - bbo_imbalance (L1 feat 0): order book imbalance
  - momentum_abs_60s: abs(momentum_60s) for vol regime

All features are causal (rolling lookback only, no future data).
"""
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
from hmmlearn.hmm import GaussianHMM

logger = logging.getLogger("nq_straddle.regime")

# L1 feature indices
IDX_BBO_IMB = 0
IDX_SPREAD = 6
IDX_TRADE_RATE = 7
IDX_VOL_RATE = 8
IDX_VOLATILITY = 10
IDX_MOM_60S = 11

# Regime labels
REGIME_HIGH_VOL = 0
REGIME_NORMAL = 1
REGIME_LOW_VOL = 2

REGIME_NAMES = {0: "HIGH_VOL", 1: "NORMAL", 2: "LOW_VOL"}


def extract_regime_features(
    l1_features: np.ndarray,
    subsample: int = 50,
) -> np.ndarray:
    """Extract regime-relevant features from L1 data.

    Args:
        l1_features: (N, 15) L1 features at 100ms bars
        subsample: Downsample factor (50 = 5s bars)

    Returns:
        (M, 6) features at subsampled resolution
    """
    l1 = l1_features[::subsample]
    n = len(l1)
    if n < 10:
        return np.empty((0, 6), dtype=np.float32)

    feats = np.column_stack([
        l1[:, IDX_VOLATILITY],          # volatility_60s
        l1[:, IDX_TRADE_RATE],          # trade_rate_30s
        l1[:, IDX_VOL_RATE],            # volume_rate_30s
        l1[:, IDX_SPREAD],              # spread_ticks
        l1[:, IDX_BBO_IMB],             # bbo_imbalance
        np.abs(l1[:, IDX_MOM_60S]),     # abs momentum (vol proxy)
    ]).astype(np.float32)

    # Replace NaN/Inf with 0
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats


class RegimeDetector:
    """HMM-based intraday regime detector."""

    def __init__(
        self,
        n_states: int = 3,
        n_iter: int = 100,
        covariance_type: str = "full",
        random_state: int = 42,
    ):
        self.n_states = n_states
        self.hmm = GaussianHMM(
            n_components=n_states,
            covariance_type=covariance_type,
            n_iter=n_iter,
            random_state=random_state,
            verbose=False,
        )
        self.fitted = False
        self.feat_mean = None
        self.feat_std = None
        self.state_map = None  # maps HMM state → regime label

    def fit(
        self,
        processed_dir: Path,
        days: List[str],
        subsample: int = 50,
    ) -> dict:
        """Fit HMM on multiple days of data.

        Args:
            processed_dir: Path to processed .npz files
            days: List of date strings to train on
            subsample: Downsample factor for 100ms bars

        Returns:
            dict with training stats
        """
        all_feats = []
        lengths = []

        for day in sorted(days):
            path = processed_dir / f"{day}.npz"
            if not path.exists():
                continue
            data = dict(np.load(path, allow_pickle=True))
            l1 = data.get("l1_features")
            if l1 is None or len(l1) < 1000:
                continue

            feats = extract_regime_features(l1, subsample=subsample)
            if len(feats) < 10:
                continue

            all_feats.append(feats)
            lengths.append(len(feats))

        if not all_feats:
            raise RuntimeError("No data to fit HMM")

        X = np.vstack(all_feats)

        # Standardize features
        self.feat_mean = X.mean(axis=0)
        self.feat_std = X.std(axis=0).clip(min=1e-8)
        X_norm = (X - self.feat_mean) / self.feat_std

        # Fit HMM
        self.hmm.fit(X_norm, lengths)
        self.fitted = True

        # Decode states and determine which HMM state maps to which regime
        states = self.hmm.predict(X_norm, lengths)
        self._assign_regime_labels(X, states)

        # Compute stats per regime
        regime_states = np.array([self.state_map[s] for s in states])
        stats = {}
        for regime_id, name in REGIME_NAMES.items():
            mask = regime_states == regime_id
            stats[name] = {
                "n_bars": int(mask.sum()),
                "frac": float(mask.mean()),
                "mean_vol": float(X[mask, 0].mean()) if mask.any() else 0.0,
                "mean_trade_rate": float(X[mask, 1].mean()) if mask.any() else 0.0,
                "mean_spread": float(X[mask, 3].mean()) if mask.any() else 0.0,
            }

        logger.info(f"HMM fit on {len(all_feats)} days, {len(X):,} bars")
        for name, s in stats.items():
            logger.info(f"  {name}: {s['frac']:.1%} of bars, "
                        f"vol={s['mean_vol']:.4f}, "
                        f"trade_rate={s['mean_trade_rate']:.2f}, "
                        f"spread={s['mean_spread']:.3f}")

        return {
            "n_days": len(all_feats),
            "n_bars": len(X),
            "state_map": {int(k): v for k, v in self.state_map.items()},
            "regime_stats": stats,
        }

    def _assign_regime_labels(self, X: np.ndarray, states: np.ndarray):
        """Map HMM hidden states to interpretable regime labels.

        Uses mean volatility per state to order:
        highest vol → HIGH_VOL, lowest vol → LOW_VOL, middle → NORMAL.
        """
        state_vols = {}
        for s in range(self.n_states):
            mask = states == s
            if mask.any():
                state_vols[s] = X[mask, 0].mean()  # volatility_60s
            else:
                state_vols[s] = 0.0

        # Sort states by volatility: descending
        sorted_states = sorted(state_vols, key=state_vols.get, reverse=True)

        self.state_map = {}
        for i, hmm_state in enumerate(sorted_states):
            if i == 0:
                self.state_map[hmm_state] = REGIME_HIGH_VOL
            elif i == self.n_states - 1:
                self.state_map[hmm_state] = REGIME_LOW_VOL
            else:
                self.state_map[hmm_state] = REGIME_NORMAL

    def predict_day(
        self,
        l1_features: np.ndarray,
        subsample: int = 50,
    ) -> np.ndarray:
        """Predict regime for each bar in a day.

        Args:
            l1_features: (N, 15) L1 features at 100ms resolution

        Returns:
            (N,) regime labels at 100ms resolution (forward-filled from 5s)
        """
        if not self.fitted:
            raise RuntimeError("HMM not fitted yet")

        n_bars = len(l1_features)
        feats = extract_regime_features(l1_features, subsample=subsample)
        if len(feats) < 2:
            return np.full(n_bars, REGIME_NORMAL, dtype=np.int32)

        X_norm = (feats - self.feat_mean) / self.feat_std
        hmm_states = self.hmm.predict(X_norm)
        regime_states = np.array([self.state_map[s] for s in hmm_states],
                                  dtype=np.int32)

        # Expand back to 100ms resolution via forward-fill
        full_regimes = np.repeat(regime_states, subsample)[:n_bars]
        # Pad end if needed
        if len(full_regimes) < n_bars:
            full_regimes = np.concatenate([
                full_regimes,
                np.full(n_bars - len(full_regimes), regime_states[-1],
                        dtype=np.int32),
            ])

        return full_regimes

    def predict_all_days(
        self,
        processed_dir: Path,
        days: List[str],
        subsample: int = 50,
    ) -> Dict[str, np.ndarray]:
        """Predict regimes for multiple days.

        Returns:
            dict of {date_str: regime_labels_array}
        """
        results = {}
        for day in sorted(days):
            path = processed_dir / f"{day}.npz"
            if not path.exists():
                continue
            data = dict(np.load(path, allow_pickle=True))
            l1 = data.get("l1_features")
            if l1 is None or len(l1) < 1000:
                continue
            results[day] = self.predict_day(l1, subsample=subsample)
        return results


def compute_regime_straddle_stats(
    regime_labels: Dict[str, np.ndarray],
    processed_dir: Path,
    vol_predictions: Dict[str, np.ndarray],
    threshold: float = 5.0,
) -> dict:
    """Compute straddle opportunity stats by regime.

    Shows how many straddle signals fire in each regime and
    what the actual forward moves look like.
    """
    stats = {name: {"n_signals": 0, "mean_actual_vol": [], "fwd_rets": []}
             for name in REGIME_NAMES.values()}

    for day in sorted(regime_labels.keys()):
        if day not in vol_predictions:
            continue
        path = processed_dir / f"{day}.npz"
        if not path.exists():
            continue
        data = dict(np.load(path, allow_pickle=True))
        fwd = data.get("fwd_ret_ticks_5s")
        if fwd is None:
            continue

        preds = vol_predictions[day]
        regimes = regime_labels[day]
        n = min(len(preds), len(regimes), len(fwd))

        for regime_id, name in REGIME_NAMES.items():
            mask = (regimes[:n] == regime_id) & (preds[:n] > threshold) & ~np.isnan(fwd[:n])
            if mask.sum() > 0:
                stats[name]["n_signals"] += int(mask.sum())
                stats[name]["mean_actual_vol"].extend(np.abs(fwd[:n][mask]).tolist())

    result = {}
    for name, s in stats.items():
        n = s["n_signals"]
        result[name] = {
            "n_signals": n,
            "mean_actual_vol": float(np.mean(s["mean_actual_vol"])) if s["mean_actual_vol"] else 0.0,
            "median_actual_vol": float(np.median(s["mean_actual_vol"])) if s["mean_actual_vol"] else 0.0,
        }

    return result
