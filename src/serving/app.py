import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict

import numpy as np
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from src.data.splits import purged_chronological_split
from src.serving.cuda_graph_engine import CUDAGraphLOBEngine
from src.serving.live_feed import LiveL2FeedAdapter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

STATE: Dict[str, Any] = {
    "engines": {},
    "test_data": {},
}


def _load_equity_assets(ticker: str) -> None:
    ckpt_path = PROJECT_ROOT / "checkpoints" / f"{ticker}_best.pt"
    x_path = PROJECT_ROOT / "data" / "processed" / f"{ticker}_X.npy"
    y_path = PROJECT_ROOT / "data" / "processed" / f"{ticker}_y.npy"
    q_path = PROJECT_ROOT / "data" / "processed" / f"{ticker}_quotes.npy"

    if not (ckpt_path.exists() and x_path.exists() and y_path.exists() and q_path.exists()):
        return

    X = np.load(x_path, mmap_mode="r")
    y = np.load(y_path, mmap_mode="r")
    quotes = np.load(q_path, mmap_mode="r")
    _, _, test_slice = purged_chronological_split(X, y)

    STATE["engines"][ticker] = CUDAGraphLOBEngine(ckpt_path, use_fp16=True)
    STATE["test_data"][ticker] = {
        "X": X,
        "quotes": quotes,
        "test_start": int(test_slice[0]),
        "test_end": int(test_slice[1]),
    }


def _load_crypto_engine() -> None:
    ckpt_path = PROJECT_ROOT / "checkpoints" / "BTCUSDT_best.pt"
    if ckpt_path.exists():
        STATE["engines"]["LIVE_BTC"] = CUDAGraphLOBEngine(ckpt_path, use_fp16=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    for ticker in ("AAPL", "MSFT"):
        _load_equity_assets(ticker)
    _load_crypto_engine()
    yield
    STATE["engines"].clear()
    STATE["test_data"].clear()


app = FastAPI(
    title="LOB Transformer Execution & Telemetry Engine",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
async def serve_index():
    return FileResponse(STATIC_INDEX)


@app.get("/api/summary")
async def get_summary():
    files = {
        "baseline": PROJECT_ROOT / "results" / "baseline_metrics.json",
        "aapl_transformer": PROJECT_ROOT / "results" / "AAPL_transformer_metrics.json",
        "msft_transformer": PROJECT_ROOT / "results" / "MSFT_transformer_metrics.json",
        "btcusdt_transformer": PROJECT_ROOT / "results" / "BTCUSDT_transformer_metrics.json",
        "latency_sweep": PROJECT_ROOT / "results" / "backtest_latency_sweep.json",
        "inference_benchmark": PROJECT_ROOT / "results" / "latency_benchmark.json",
    }
    payload: Dict[str, Any] = {}
    for key, path in files.items():
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                payload[key] = json.load(f)
        else:
            payload[key] = None
    return JSONResponse(payload)


@app.websocket("/ws/stream")
async def stream_telemetry(
    websocket: WebSocket,
    ticker: str = Query("MSFT"),
    speed: int = Query(10, ge=0, le=50),
    uncapped: bool = Query(False),
):
    await websocket.accept()
    ticker = ticker.upper()

    if ticker == "LIVE_BTC":
        engine = STATE["engines"].get("LIVE_BTC")
        if engine is None:
            await websocket.send_json(
                {"error": "Crypto checkpoint checkpoints/BTCUSDT_best.pt is not loaded."}
            )
            await websocket.close()
            return
        adapter = LiveL2FeedAdapter(engine=engine)
        try:
            async for frame in adapter.stream():
                await websocket.send_json(frame)
        except WebSocketDisconnect:
            return
        except Exception as exc:
            await websocket.send_json({"error": str(exc)})
            await websocket.close()
        return

    if ticker not in STATE["engines"] or ticker not in STATE["test_data"]:
        await websocket.send_json({"error": f"Ticker '{ticker}' not loaded."})
        await websocket.close()
        return

    engine = STATE["engines"][ticker]
    data = STATE["test_data"][ticker]
    X = data["X"]
    quotes = data["quotes"]
    start_idx = data["test_start"]
    end_idx = data["test_end"]
    seq_len = engine.seq_len
    ckpt_name = engine.ckpt_path.name

    inventory = 0
    cash = 0.0
    lot_size = 10
    max_inventory = 100
    entry_th = 0.50
    exit_th = 0.30
    min_hold = 80
    last_entry_t = -min_hold
    horizon_idx = 2  # k=100 ticks

    is_uncapped = uncapped or (speed == 0)
    delay = 0.0 if is_uncapped else (1.0 / float(max(1, min(50, speed))))
    ui_broadcast_interval = 1.0 / 30.0  # ~30 Hz UI throttle in uncapped mode

    last_broadcast_t = 0.0
    rolling_ticks = 0
    rolling_infer_sec = 0.0
    rolling_tps = 0.0

    try:
        for t in range(start_idx, end_idx):
            window = np.array(X[t - seq_len + 1 : t + 1], dtype=np.float32, copy=True)

            t_inf0 = time.perf_counter()
            if is_uncapped:
                probs_all, latency_us = engine.predict(window)
            else:
                probs_all, latency_us, attn_100 = engine.predict_with_attention(window)
            rolling_infer_sec += time.perf_counter() - t_inf0
            rolling_ticks += 1
            rolling_tps = float(rolling_ticks / max(rolling_infer_sec, 1e-6))
            if rolling_ticks >= 200:
                rolling_ticks = 0
                rolling_infer_sec = 0.0

            probs = probs_all[horizon_idx]
            ts = float(quotes[t, 0])
            bid_p_1 = float(quotes[t, 1])
            ask_p_1 = float(quotes[t, 2])
            mid_price = 0.5 * (bid_p_1 + ask_p_1)
            spread_bps = ((ask_p_1 - bid_p_1) / mid_price) * 1e4 if mid_price > 0 else 0.0

            p_down, p_flat, p_up = float(probs[0]), float(probs[1]), float(probs[2])
            signal = "HOLD"
            can_close = (t - last_entry_t) >= min_hold

            if inventory == 0:
                if p_up > entry_th and p_up > p_down:
                    inventory += lot_size
                    cash -= bid_p_1 * lot_size
                    last_entry_t = t
                    signal = "BUY"
                elif p_down > entry_th and p_down > p_up:
                    inventory -= lot_size
                    cash += ask_p_1 * lot_size
                    last_entry_t = t
                    signal = "SELL"
            elif inventory > 0:
                if can_close and (p_down > entry_th or p_up < exit_th):
                    inventory -= lot_size
                    cash += ask_p_1 * lot_size
                    signal = "SELL"
                elif p_up > entry_th and inventory + lot_size <= max_inventory:
                    inventory += lot_size
                    cash -= bid_p_1 * lot_size
                    signal = "BUY"
            else:
                if can_close and (p_up > entry_th or p_down < exit_th):
                    inventory += lot_size
                    cash -= bid_p_1 * lot_size
                    signal = "BUY"
                elif p_down > entry_th and inventory - lot_size >= -max_inventory:
                    inventory -= lot_size
                    cash += ask_p_1 * lot_size
                    signal = "SELL"

            cumulative_pnl = cash + inventory * mid_price

            now = time.perf_counter()
            should_broadcast = (not is_uncapped) or ((now - last_broadcast_t) >= ui_broadcast_interval)
            if should_broadcast:
                if is_uncapped:
                    _, _, attn_100 = engine.predict_with_attention(window)
                last_broadcast_t = now
                await websocket.send_json(
                    {
                        "ticker": ticker,
                        "mode": "HISTORICAL REPLAY",
                        "model_checkpoint": ckpt_name,
                        "engine_throughput_tps": float(rolling_tps),
                        "tick_index": int(t),
                        "timestamp": ts,
                        "mid_price": mid_price,
                        "bid_p_1": bid_p_1,
                        "ask_p_1": ask_p_1,
                        "spread_bps": spread_bps,
                        "probs": [p_down, p_flat, p_up],
                        "latency_us": latency_us,
                        "attention_weights": [float(w) for w in attn_100],
                        "inventory": int(inventory),
                        "cumulative_pnl": float(cumulative_pnl),
                        "signal": signal,
                    }
                )

            if is_uncapped:
                if rolling_ticks % 25 == 0:
                    await asyncio.sleep(0)
            else:
                await asyncio.sleep(delay)
    except WebSocketDisconnect:
        return
