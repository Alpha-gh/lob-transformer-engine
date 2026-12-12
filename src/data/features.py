import numpy as np
import polars as pl
from dataclasses import dataclass
from typing import Tuple


@dataclass
class LOBFeatureConfig:
    num_levels: int = 10
    rolling_window: int = 500       # Trailing ticks for Z-score normalization
    horizons: Tuple[int, ...] = (10, 50, 100)
    alpha_threshold: float = 0.0002 # 2 bps threshold for Up/Down label


class LOBFeatureExtractor:
    """
    Vectorized microstructure feature extractor for Level-2 Limit Order Book data.
    Expects LOBSTER-style columns:
      - timestamp (float seconds from midnight)
      - ask_p_1..10, ask_v_1..10, bid_p_1..10, bid_v_1..10
    """

    def __init__(self, config: LOBFeatureConfig = LOBFeatureConfig()):
        self.cfg = config

    def compute_features(self, df: pl.DataFrame) -> np.ndarray:
        """
        Extracts stationary microstructure features and applies causal rolling Z-score.
        Returns float32 numpy array of shape (N_valid_ticks, N_features).
        """
        L = self.cfg.num_levels

        # Extract raw matrices: shape (N, L)
        ask_p = np.column_stack([df[f"ask_p_{i}"].to_numpy() for i in range(1, L + 1)])
        ask_v = np.column_stack([df[f"ask_v_{i}"].to_numpy() for i in range(1, L + 1)])
        bid_p = np.column_stack([df[f"bid_p_{i}"].to_numpy() for i in range(1, L + 1)])
        bid_v = np.column_stack([df[f"bid_v_{i}"].to_numpy() for i in range(1, L + 1)])
        ts = df["timestamp"].to_numpy()

        # 1. Mid-Price, Spread & Micro-Price (Volume-Weighted Mid-Price)
        mid_price = 0.5 * (ask_p[:, 0] + bid_p[:, 0])
        rel_spread = ((ask_p[:, 0] - bid_p[:, 0]) / mid_price)[:, None]
        micro_price = (
            (bid_v[:, 0] * ask_p[:, 0] + ask_v[:, 0] * bid_p[:, 0])
            / (bid_v[:, 0] + ask_v[:, 0] + 1e-8)
        )
        micro_price_diff = ((micro_price - mid_price) / mid_price)[:, None]

        # 2. Relative Price Levels (distance from current mid-price in bps)
        rel_ask_p = (ask_p - mid_price[:, None]) / mid_price[:, None]
        rel_bid_p = (mid_price[:, None] - bid_p) / mid_price[:, None]

        # 3. Multi-Level Order Book Imbalance (OBI) at depths k = 1, 3, 5, 10
        obi_features = []
        for k in (1, 3, 5, 10):
            if k <= L:
                b_sum = np.sum(bid_v[:, :k], axis=1)
                a_sum = np.sum(ask_v[:, :k], axis=1)
                obi_k = (b_sum - a_sum) / (b_sum + a_sum + 1e-8)
                obi_features.append(obi_k[:, None])
        obi_matrix = np.hstack(obi_features)

        # 4. Multi-Level Order Flow Imbalance (OFI) across all 10 levels
        # Tracks net supply/demand queue changes between t-1 and t
        ofi_matrix = self._compute_multi_level_ofi(bid_p, bid_v, ask_p, ask_v)

        # 5. Log Inter-Arrival Time Delta: log(dt + eps)
        dt = np.diff(ts, prepend=ts[0])
        log_dt = np.log(np.maximum(dt, 0.0) + 1e-6)[:, None]

        # 6. Log-scaled raw volumes (compresses heavy-tailed order sizes)
        log_ask_v = np.log1p(ask_v)
        log_bid_v = np.log1p(bid_v)

        # Concatenate all raw stationary features:
        # Shape: (N, 1 + 1 + 10 + 10 + 4 + 10 + 1 + 10 + 10) = (N, 57)
        raw_features = np.hstack([
            rel_spread,
            micro_price_diff,
            rel_ask_p,
            rel_bid_p,
            obi_matrix,
            ofi_matrix,
            log_dt,
            log_ask_v,
            log_bid_v,
        ]).astype(np.float64)

        # 7. Causal Trailing Z-Score Normalization (strictly zero look-ahead)
        norm_features = self._causal_rolling_zscore(raw_features, self.cfg.rolling_window)
        return norm_features.astype(np.float32)

    @staticmethod
    def _compute_multi_level_ofi(
        bid_p: np.ndarray, bid_v: np.ndarray, ask_p: np.ndarray, ask_v: np.ndarray
    ) -> np.ndarray:
        """
        Vectorized Cont et al. (2014) Order Flow Imbalance per level.
        """
        N, L = bid_p.shape
        ofi = np.zeros((N, L), dtype=np.float64)

        # Bid side contribution (e_bid)
        bp_curr, bp_prev = bid_p[1:], bid_p[:-1]
        bv_curr, bv_prev = bid_v[1:], bid_v[:-1]

        e_bid = np.where(
            bp_curr > bp_prev,
            bv_curr,
            np.where(bp_curr == bp_prev, bv_curr - bv_prev, -bv_prev),
        )

        # Ask side contribution (e_ask)
        ap_curr, ap_prev = ask_p[1:], ask_p[:-1]
        av_curr, av_prev = ask_v[1:], ask_v[:-1]

        e_ask = np.where(
            ap_curr < ap_prev,
            av_curr,
            np.where(ap_curr == ap_prev, av_curr - av_prev, -av_prev),
        )

        ofi[1:] = e_bid - e_ask
        return ofi

    @staticmethod
    def _causal_rolling_zscore(X: np.ndarray, window: int) -> np.ndarray:
        """
        Computes strictly trailing rolling Z-score using cumulative sums.
        At index t, uses stats from [t - window, t - 1] so tick t never leaks into its own mean/std.
        """
        N, D = X.shape
        out = np.zeros_like(X, dtype=np.float64)

        # Cumulative sum and cumulative sum of squares padded with 0 at index 0
        csum = np.vstack([np.zeros((1, D)), np.cumsum(X, axis=0)])
        csum_sq = np.vstack([np.zeros((1, D)), np.cumsum(X ** 2, axis=0)])

        idx = np.arange(N)
        start = np.maximum(0, idx - window)
        end = idx  # Exclusive of current tick t -> strictly causal

        counts = (end - start)[:, None]
        # Avoid division by zero for the very first tick
        safe_counts = np.maximum(counts, 1)

        win_sum = csum[end] - csum[start]
        win_sum_sq = csum_sq[end] - csum_sq[start]

        mean = win_sum / safe_counts
        var = np.maximum((win_sum_sq / safe_counts) - (mean ** 2), 1e-8)
        std = np.sqrt(var)

        out[1:] = (X[1:] - mean[1:]) / std[1:]
        return np.clip(out, -10.0, 10.0) # Clip extreme outliers

    def compute_labels(self, df: pl.DataFrame) -> np.ndarray:
        """
        Computes smoothed mid-price movement labels {0: Down, 1: Stationary, 2: Up}
        for each horizon k in self.cfg.horizons.
        Returns int64 array of shape (N, len(horizons)).
        """
        mid = 0.5 * (df["ask_p_1"].to_numpy() + df["bid_p_1"].to_numpy())
        N = len(mid)
        labels = np.ones((N, len(self.cfg.horizons)), dtype=np.int64) # Default 1 (Stationary)

        # Trailing smoothed mid-price (average of past k ticks)
        # Future smoothed mid-price (average of next k ticks)
        csum = np.concatenate([[0.0], np.cumsum(mid)])

        for h_idx, k in enumerate(self.cfg.horizons):
            if N <= 2 * k:
                continue
            valid_idx = np.arange(k, N - k)
            m_prev = (csum[valid_idx + 1] - csum[valid_idx + 1 - k]) / k
            m_next = (csum[valid_idx + 1 + k] - csum[valid_idx + 1]) / k
            pct_change = (m_next - m_prev) / (m_prev + 1e-8)

            y = np.ones_like(valid_idx, dtype=np.int64)
            y[pct_change < -self.cfg.alpha_threshold] = 0  # Down
            y[pct_change > self.cfg.alpha_threshold] = 2   # Up
            labels[valid_idx, h_idx] = y

        return labels