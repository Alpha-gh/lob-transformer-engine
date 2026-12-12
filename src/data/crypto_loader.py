import argparse
import asyncio
import io
import json
import re
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import websockets

from src.data.features import LOBFeatureConfig, LOBFeatureExtractor
from src.serving.live_feed import parse_l2_message

S3_LIST_URL = (
    "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
    "?list-type=2&prefix=data/futures/um/daily/bookDepth/BTCUSDT/&max-keys=100"
)
BINANCE_VISION_BASE = "https://data.binance.vision/"


def _snapshot_to_row(
    ts: float,
    bids: List[Tuple[float, float]],
    asks: List[Tuple[float, float]],
    levels: int = 10,
) -> Dict[str, float]:
    row: Dict[str, float] = {"timestamp": float(ts)}
    for lvl in range(1, levels + 1):
        bp, bv = bids[lvl - 1]
        ap, av = asks[lvl - 1]
        row[f"ask_p_{lvl}"] = float(ap)
        row[f"ask_v_{lvl}"] = float(av)
        row[f"bid_p_{lvl}"] = float(bp)
        row[f"bid_v_{lvl}"] = float(bv)
    return row


async def collect_live_ws(
    target_ticks: int = 12000,
    max_minutes: float = 15.0,
    levels: int = 10,
) -> List[Dict[str, float]]:
    """
    Attempts live 100ms 10-level L2 capture from Binance, with fallback to Coinbase.
    """
    endpoints = [
        ("binance", "wss://stream.binance.com:9443/ws/btcusdt@depth10@100ms", None),
        (
            "coinbase",
            "wss://advanced-trade-ws.coinbase.com",
            json.dumps({"type": "subscribe", "product_ids": ["BTC-USD"], "channel": "level2"}),
        ),
    ]
    rows: List[Dict[str, float]] = []
    deadline = time.monotonic() + max_minutes * 60.0
    last_err: Optional[Exception] = None

    for name, url, sub_msg in endpoints:
        try:
            async with websockets.connect(url, open_timeout=5, ping_interval=20) as ws:
                if sub_msg is not None:
                    await ws.send(sub_msg)
                async for raw_msg in ws:
                    if time.monotonic() >= deadline or len(rows) >= target_ticks:
                        return rows
                    parsed = parse_l2_message(raw_msg, levels=levels)
                    if parsed is None:
                        continue
                    ts, bids, asks = parsed
                    rows.append(_snapshot_to_row(ts, bids, asks, levels=levels))
                    if len(rows) % 1000 == 0:
                        print(f"[{name}] Captured {len(rows):,}/{target_ticks:,} live L2 ticks...")
                return rows
        except Exception as exc:
            last_err = exc
            print(f"[{name}] Live WS unavailable ({exc}); trying next source...")
            continue

    raise ConnectionError(f"Live WebSocket capture failed: {last_err}")


def _interpolate_bookdepth_day(csv_bytes: bytes, levels: int = 10) -> List[Dict[str, float]]:
    """
    Converts Binance Vision daily bookDepth CSV (percentage bands -5..+5)
    into clean 10-level L2 snapshots (ask_p_1..10, ask_v_1..10, bid_p_1..10, bid_v_1..10).
    """
    df = pl.read_csv(io.BytesIO(csv_bytes))
    # Group by timestamp string
    rows: List[Dict[str, float]] = []

    # Sort by timestamp and percentage
    df = df.sort(["timestamp", "percentage"])
    ts_col = df["timestamp"].to_list()
    pct_col = df["percentage"].to_list()
    depth_col = df["depth"].to_list()
    notional_col = df["notional"].to_list()

    n = len(ts_col)
    i = 0
    while i < n:
        cur_ts_str = ts_col[i]
        bids_band: Dict[int, Tuple[float, float]] = {}
        asks_band: Dict[int, Tuple[float, float]] = {}

        while i < n and ts_col[i] == cur_ts_str:
            pct = int(pct_col[i])
            d = float(depth_col[i])
            notl = float(notional_col[i])
            if d > 0.0:
                if pct < 0:
                    bids_band[abs(pct)] = (d, notl)
                elif pct > 0:
                    asks_band[pct] = (d, notl)
            i += 1

        if not (1 in bids_band and 1 in asks_band):
            continue

        # Compute marginal band volumes & VWAP prices for bands 1..5
        bid_pts_p, bid_pts_v = [], []
        ask_pts_p, ask_pts_v = [], []

        prev_d_b, prev_n_b = 0.0, 0.0
        for b in sorted(bids_band.keys()):
            d, notl = bids_band[b]
            dv = max(d - prev_d_b, 1e-6)
            dn = max(notl - prev_n_b, 0.0)
            p = (dn / dv) if dn > 0 else (notl / d)
            bid_pts_p.append(p)
            bid_pts_v.append(dv)
            prev_d_b, prev_n_b = d, notl

        prev_d_a, prev_n_a = 0.0, 0.0
        for a in sorted(asks_band.keys()):
            d, notl = asks_band[a]
            dv = max(d - prev_d_a, 1e-6)
            dn = max(notl - prev_n_a, 0.0)
            p = (dn / dv) if dn > 0 else (notl / d)
            ask_pts_p.append(p)
            ask_pts_v.append(dv)
            prev_d_a, prev_n_a = d, notl

        if len(bid_pts_p) < 2 or len(ask_pts_p) < 2:
            continue

        # Ensure strict bid < ask ordering at top of book
        if ask_pts_p[0] <= bid_pts_p[0]:
            continue

        # Interpolate 5 bands -> 10 levels on bid and ask sides
        src_grid = np.linspace(0.0, 1.0, len(bid_pts_p))
        dst_grid = np.linspace(0.0, 1.0, levels)
        bid_p_10 = np.interp(dst_grid, src_grid, np.array(bid_pts_p, dtype=np.float64))
        bid_v_10 = np.interp(dst_grid, src_grid, np.array(bid_pts_v, dtype=np.float64)) / 2.0

        src_grid_a = np.linspace(0.0, 1.0, len(ask_pts_p))
        ask_p_10 = np.interp(dst_grid, src_grid_a, np.array(ask_pts_p, dtype=np.float64))
        ask_v_10 = np.interp(dst_grid, src_grid_a, np.array(ask_pts_v, dtype=np.float64)) / 2.0

        # Parse ISO-like timestamp "YYYY-MM-DD HH:MM:SS"
        dt = datetime.strptime(cur_ts_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        ts_sec = dt.timestamp()

        bids = [(float(bid_p_10[k]), float(bid_v_10[k])) for k in range(levels)]
        asks = [(float(ask_p_10[k]), float(ask_v_10[k])) for k in range(levels)]
        rows.append(_snapshot_to_row(ts_sec, bids, asks, levels=levels))

    return rows


def fetch_binance_vision_bookdepth(
    target_ticks: int = 12000,
    levels: int = 10,
) -> List[Dict[str, float]]:
    """
    Fallback collector: downloads historical BTCUSDT bookDepth daily ZIPs from
    data.binance.vision and formats them into 10-level L2 snapshots.
    """
    print("Fetching BTCUSDT bookDepth index from data.binance.vision...")
    xml = urllib.request.urlopen(S3_LIST_URL, timeout=15).read().decode("utf-8")
    keys = sorted(re.findall(r"<Key>([^<]+\.zip)</Key>", xml))
    if not keys:
        raise RuntimeError("No BTCUSDT bookDepth ZIP files found on data.binance.vision.")

    # Use the most recent available daily files in chronological order
    selected_keys = keys[-10:]
    all_rows: List[Dict[str, float]] = []

    for key in selected_keys:
        url = BINANCE_VISION_BASE + key
        print(f"Downloading {url}...")
        resp = urllib.request.urlopen(url, timeout=30)
        with zipfile.ZipFile(io.BytesIO(resp.read())) as zf:
            csv_name = zf.namelist()[0]
            day_rows = _interpolate_bookdepth_day(zf.read(csv_name), levels=levels)
            all_rows.extend(day_rows)
            print(f"  +{len(day_rows):,} ticks (total: {len(all_rows):,})")
        if len(all_rows) >= target_ticks:
            break

    return all_rows


def build_btcusdt_dataset(
    target_ticks: int = 12000,
    max_minutes: float = 15.0,
    alpha_threshold: float = 0.00008,
) -> None:
    try:
        rows = asyncio.run(collect_live_ws(target_ticks=target_ticks, max_minutes=max_minutes))
        if len(rows) < target_ticks:
            print(f"Live WS collected {len(rows)} < {target_ticks}; supplementing from Binance Vision...")
            rows = fetch_binance_vision_bookdepth(target_ticks=target_ticks)
    except Exception as exc:
        print(f"Falling back to Binance Vision historical bookDepth ({exc})")
        rows = fetch_binance_vision_bookdepth(target_ticks=target_ticks)

    df = pl.DataFrame(rows).sort("timestamp").unique(subset=["timestamp"], keep="last", maintain_order=True)
    raw_parquet = Path("data/raw/BTCUSDT_live_l2.parquet")
    raw_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(raw_parquet)
    print(f"Saved {len(df):,} clean BTCUSDT L2 ticks to {raw_parquet}")

    cfg = LOBFeatureConfig(num_levels=10, rolling_window=500, horizons=(10, 50, 100), alpha_threshold=alpha_threshold)
    extractor = LOBFeatureExtractor(cfg)
    X = extractor.compute_features(df)
    y = extractor.compute_labels(df)
    quotes = df.select(["timestamp", "bid_p_1", "ask_p_1"]).to_numpy().astype(np.float64)

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "BTCUSDT_X.npy", X)
    np.save(out_dir / "BTCUSDT_y.npy", y)
    np.save(out_dir / "BTCUSDT_quotes.npy", quotes)

    print(
        f"Saved BTCUSDT_X.npy {X.shape} (nans={int(np.isnan(X).sum())}), "
        f"BTCUSDT_y.npy {y.shape}, BTCUSDT_quotes.npy {quotes.shape}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect & process BTCUSDT 10-level L2 dataset")
    parser.add_argument("--minutes", type=float, default=15.0)
    parser.add_argument("--target_ticks", type=int, default=12000)
    parser.add_argument("--alpha_threshold", type=float, default=0.00008)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_btcusdt_dataset(
        target_ticks=args.target_ticks,
        max_minutes=args.minutes,
        alpha_threshold=args.alpha_threshold,
    )
