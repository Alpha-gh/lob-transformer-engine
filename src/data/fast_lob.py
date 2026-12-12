from collections import deque
from typing import Deque

import numpy as np

try:
    import fast_lob_cpp
    HAS_CPP_EXT = True
except ImportError:
    fast_lob_cpp = None
    HAS_CPP_EXT = False


class PythonFallbackFastLOBExtractor:
    """
    Pure Python/NumPy O(1) incremental fallback matching FastLOBExtractor
    when the compiled C++17 pybind11 extension is unavailable.
    """

    NUM_LEVELS = 10
    NUM_FEATURES = 57
    WINDOW = 500

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.tick_idx = 0
        self.prev_ts = 0.0
        self.ring: Deque[np.ndarray] = deque(maxlen=self.WINDOW)
        self.sum = np.zeros(self.NUM_FEATURES, dtype=np.float64)
        self.sum_sq = np.zeros(self.NUM_FEATURES, dtype=np.float64)
        self.prev_ask_p = np.zeros(self.NUM_LEVELS, dtype=np.float64)
        self.prev_ask_v = np.zeros(self.NUM_LEVELS, dtype=np.float64)
        self.prev_bid_p = np.zeros(self.NUM_LEVELS, dtype=np.float64)
        self.prev_bid_v = np.zeros(self.NUM_LEVELS, dtype=np.float64)

    def process_tick(
        self,
        timestamp: float,
        ask_p: np.ndarray,
        ask_v: np.ndarray,
        bid_p: np.ndarray,
        bid_v: np.ndarray,
    ) -> np.ndarray:
        ap = np.asarray(ask_p, dtype=np.float64)
        av = np.asarray(ask_v, dtype=np.float64)
        bp = np.asarray(bid_p, dtype=np.float64)
        bv = np.asarray(bid_v, dtype=np.float64)

        raw = np.zeros(self.NUM_FEATURES, dtype=np.float64)
        mid = 0.5 * (ap[0] + bp[0])
        raw[0] = (ap[0] - bp[0]) / mid
        micro = (bv[0] * ap[0] + av[0] * bp[0]) / (bv[0] + av[0] + 1e-8)
        raw[1] = (micro - mid) / mid
        raw[2:12] = (ap - mid) / mid
        raw[12:22] = (mid - bp) / mid

        for d_idx, k in enumerate((1, 3, 5, 10)):
            b_sum = np.sum(bv[:k])
            a_sum = np.sum(av[:k])
            raw[22 + d_idx] = (b_sum - a_sum) / (b_sum + a_sum + 1e-8)

        if self.tick_idx > 0:
            e_bid = np.where(bp > self.prev_bid_p, bv, np.where(bp == self.prev_bid_p, bv - self.prev_bid_v, -self.prev_bid_v))
            e_ask = np.where(ap < self.prev_ask_p, av, np.where(ap == self.prev_ask_p, av - self.prev_ask_v, -self.prev_ask_v))
            raw[26:36] = e_bid - e_ask

        dt = 0.0 if self.tick_idx == 0 else (timestamp - self.prev_ts)
        raw[36] = np.log(max(dt, 0.0) + 1e-6)
        raw[37:47] = np.log1p(av)
        raw[47:57] = np.log1p(bv)

        self.prev_ts = timestamp
        self.prev_ask_p[:] = ap
        self.prev_ask_v[:] = av
        self.prev_bid_p[:] = bp
        self.prev_bid_v[:] = bv

        if self.tick_idx == 0:
            self.ring.append(raw)
            self.sum[:] = raw
            self.sum_sq[:] = raw * raw
            self.tick_idx = 1
            return np.zeros(self.NUM_FEATURES, dtype=np.float32)

        count = float(min(self.tick_idx, self.WINDOW))
        mean = self.sum / count
        var = np.maximum((self.sum_sq / count) - (mean * mean), 1e-8)
        z = np.clip((raw - mean) / np.sqrt(var), -10.0, 10.0).astype(np.float32)

        if len(self.ring) == self.WINDOW:
            old = self.ring[0]
            self.sum -= old
            self.sum_sq -= old * old
        self.ring.append(raw)
        self.sum += raw
        self.sum_sq += raw * raw
        self.tick_idx += 1
        return z


def get_fast_lob_extractor():
    if HAS_CPP_EXT:
        return fast_lob_cpp.FastLOBExtractor()
    return PythonFallbackFastLOBExtractor()
