import json
import time
from collections import deque
from typing import Any, AsyncIterator, Deque, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import websockets

from src.data.features import LOBFeatureConfig, LOBFeatureExtractor
from src.serving.cuda_graph_engine import CUDAGraphLOBEngine

EXCHANGE_ENDPOINTS = [
    {
        "name": "binance_global",
        "url": "wss://stream.binance.com:9443/ws/btcusdt@depth10@100ms",
        "subscribe": None,
    },
    {
        "name": "binance_us",
        "url": "wss://stream.binance.us:9443/ws/btcusdt@depth10@100ms",
        "subscribe": None,
    },
    {
        "name": "bybit_spot",
        "url": "wss://stream.bybit.com/v5/public/spot",
        "subscribe": json.dumps({"op": "subscribe", "args": ["orderbook.50.BTCUSDT"]}),
    },
]


def parse_l2_message(raw_msg: str, levels: int = 10) -> Optional[Tuple[float, List[Tuple[float, float]], List[Tuple[float, float]]]]:
    """
    Parses a Binance depth10 or Bybit orderbook JSON payload into
    (timestamp_sec, bids[(p, v), ...], asks[(p, v), ...]) with `levels` levels.
    Returns None for control/heartbeat/non-orderbook messages.
    """
    data = json.loads(raw_msg)
    ts = time.time()

    # Binance depth10 format: {"lastUpdateId": ..., "bids": [[p, q], ...], "asks": [[p, q], ...]}
    if "bids" in data and "asks" in data:
        raw_bids = data["bids"][:levels]
        raw_asks = data["asks"][:levels]
    # Bybit orderbook format: {"topic": "orderbook.50.BTCUSDT", "data": {"b": [[p, q], ...], "a": [[p, q], ...]}}
    elif "data" in data and isinstance(data["data"], dict) and "b" in data["data"] and "a" in data["data"]:
        raw_bids = data["data"]["b"][:levels]
        raw_asks = data["data"]["a"][:levels]
        if "ts" in data:
            ts = float(data["ts"]) / 1000.0
    else:
        return None

    if len(raw_bids) == 0 or len(raw_asks) == 0:
        return None

    bids = [(float(p), float(v)) for p, v in raw_bids]
    asks = [(float(p), float(v)) for p, v in raw_asks]

    # Pad to `levels` if an exchange snapshot has fewer than 10 levels
    while len(bids) < levels:
        last_p, _ = bids[-1]
        bids.append((max(last_p - 0.01, 1e-6), 0.0))
    while len(asks) < levels:
        last_p, _ = asks[-1]
        asks.append((last_p + 0.01, 0.0))

    return ts, bids[:levels], asks[:levels]


class LiveL2FeedAdapter:
    """
    Async real-time Level-2 order book connector with rolling 600-tick buffer,
    incremental 57-feature extraction (LOBFeatureExtractor), CUDA Graph inference,
    and simulated paper-trading telemetry.
    """

    def __init__(
        self,
        engine: CUDAGraphLOBEngine,
        buffer_size: int = 600,
        levels: int = 10,
        horizon_idx: int = 2,
    ):
        self.engine = engine
        self.levels = levels
        self.seq_len = engine.seq_len
        self.horizon_idx = horizon_idx
        self.extractor = LOBFeatureExtractor(LOBFeatureConfig(num_levels=levels))
        self.buffer: Deque[Dict[str, float]] = deque(maxlen=buffer_size)

        # Paper-trading state
        self.tick_count = 0
        self.inventory = 0
        self.cash = 0.0
        self.lot_size = 1  # 1 BTC-equivalent unit for clear USD PnL scaling
        self.max_inventory = 10
        self.entry_th = 0.50
        self.exit_th = 0.30
        self.min_hold = 20
        self.last_entry_t = -self.min_hold

    def process_snapshot(
        self,
        timestamp: float,
        bids: List[Tuple[float, float]],
        asks: List[Tuple[float, float]],
    ) -> Dict[str, Any]:
        """
        Appends a 10-level L2 snapshot to the 600-tick rolling buffer, computes
        the 57 stationary features, runs CUDAGraphLOBEngine on the latest 100-tick
        window, updates paper-trading PnL, and returns a WebSocket telemetry frame.
        """
        row: Dict[str, float] = {"timestamp": float(timestamp)}
        for lvl in range(1, self.levels + 1):
            bp, bv = bids[lvl - 1]
            ap, av = asks[lvl - 1]
            row[f"bid_p_{lvl}"] = float(bp)
            row[f"bid_v_{lvl}"] = float(bv)
            row[f"ask_p_{lvl}"] = float(ap)
            row[f"ask_v_{lvl}"] = float(av)

        self.buffer.append(row)
        self.tick_count += 1

        df = pl.DataFrame(list(self.buffer))
        features = self.extractor.compute_features(df)  # (N_buf, 57)

        if len(features) < self.seq_len:
            pad_rows = np.repeat(features[:1], self.seq_len - len(features), axis=0)
            window = np.vstack([pad_rows, features]).astype(np.float32)
        else:
            window = features[-self.seq_len :].astype(np.float32)

        probs_all, latency_us, attn_100 = self.engine.predict_with_attention(window)
        probs = probs_all[self.horizon_idx]

        bid_p_1 = row["bid_p_1"]
        ask_p_1 = row["ask_p_1"]
        mid_price = 0.5 * (bid_p_1 + ask_p_1)
        spread_bps = ((ask_p_1 - bid_p_1) / mid_price) * 1e4 if mid_price > 0 else 0.0

        p_down, p_flat, p_up = float(probs[0]), float(probs[1]), float(probs[2])
        signal = "HOLD"
        can_close = (self.tick_count - self.last_entry_t) >= self.min_hold

        if self.inventory == 0:
            if p_up > self.entry_th and p_up > p_down:
                self.inventory += self.lot_size
                self.cash -= ask_p_1 * self.lot_size
                self.last_entry_t = self.tick_count
                signal = "BUY"
            elif p_down > self.entry_th and p_down > p_up:
                self.inventory -= self.lot_size
                self.cash += bid_p_1 * self.lot_size
                self.last_entry_t = self.tick_count
                signal = "SELL"
        elif self.inventory > 0:
            if can_close and (p_down > self.entry_th or p_up < self.exit_th):
                self.inventory -= self.lot_size
                self.cash += bid_p_1 * self.lot_size
                signal = "SELL"
            elif p_up > self.entry_th and self.inventory + self.lot_size <= self.max_inventory:
                self.inventory += self.lot_size
                self.cash -= ask_p_1 * self.lot_size
                signal = "BUY"
        else:
            if can_close and (p_up > self.entry_th or p_down < self.exit_th):
                self.inventory += self.lot_size
                self.cash -= ask_p_1 * self.lot_size
                signal = "BUY"
            elif p_down > self.entry_th and self.inventory - self.lot_size >= -self.max_inventory:
                self.inventory -= self.lot_size
                self.cash += bid_p_1 * self.lot_size
                signal = "SELL"

        cumulative_pnl = self.cash + self.inventory * mid_price

        return {
            "ticker": "LIVE_BTC",
            "mode": "LIVE MARKET",
            "model_checkpoint": self.engine.ckpt_path.name,
            "engine_throughput_tps": float(1e6 / latency_us) if latency_us > 0 else 0.0,
            "tick_index": int(self.tick_count),
            "timestamp": float(timestamp),
            "mid_price": float(mid_price),
            "bid_p_1": float(bid_p_1),
            "ask_p_1": float(ask_p_1),
            "spread_bps": float(spread_bps),
            "probs": [p_down, p_flat, p_up],
            "latency_us": float(latency_us),
            "attention_weights": [float(w) for w in attn_100],
            "inventory": int(self.inventory),
            "cumulative_pnl": float(cumulative_pnl),
            "signal": signal,
        }

    async def stream(self, max_ticks: Optional[int] = None) -> AsyncIterator[Dict[str, Any]]:
        """
        Connects to public real-time L2 WebSocket feeds with automatic fallback
        across regional endpoints, yielding processed telemetry frames.
        """
        last_err: Optional[Exception] = None
        for ep in EXCHANGE_ENDPOINTS:
            try:
                async with websockets.connect(
                    ep["url"], open_timeout=5, ping_interval=20
                ) as ws:
                    if ep["subscribe"] is not None:
                        await ws.send(ep["subscribe"])

                    async for raw_msg in ws:
                        parsed = parse_l2_message(raw_msg, levels=self.levels)
                        if parsed is None:
                            continue
                        ts, bids, asks = parsed
                        frame = self.process_snapshot(ts, bids, asks)
                        frame["exchange"] = ep["name"]
                        yield frame
                        if max_ticks is not None and self.tick_count >= max_ticks:
                            return
                    return
            except Exception as exc:
                last_err = exc
                continue

        raise ConnectionError(
            f"All live L2 WebSocket endpoints failed. Last error: {last_err}"
        )
