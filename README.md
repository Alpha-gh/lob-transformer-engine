# LOB Transformer Engine

Sub-millisecond **Spatial-Temporal Continuous-Time Limit Order Book (LOB) Transformer** for multi-horizon mid-price forecasting, event-driven execution simulation, and real-time CUDA Graph telemetry.

---

## System Architecture

```text
LOBSTER Raw CSVs (10-Level Order Book + Messages)
        │
        ▼
[1] Causal Feature Pipeline (src/data/features.py, lobster_loader.py)
    57 stationary microstructure features (spread, micro-price, rel prices,
    multi-level OBI & OFI, log(dt), log volumes) + strictly causal trailing Z-score
        │
        ▼
[2] Purged Walk-Forward Splitter (src/data/splits.py)
    70% Train / 15% Val / 15% Test with 500-tick warmup & 500-tick purge gaps
        │
        ▼
[3] Spatial-Temporal LOB Transformer (src/models/lob_transformer.py)
    • CausalSpatialStem: Depthwise + Pointwise Conv1d (kernel=3, left-pad), GELU, LayerNorm
    • Time2Vec Continuous-Time Encoding on log(dt) (channel 36) + learnable pos emb
    • 4x Pre-LayerNorm Causal Transformer Blocks (SDPA is_causal=True, d_model=128, 4 heads)
    • Multi-Horizon Head: (B, 3 horizons [k=10, 50, 100], 3 classes [Down, Flat, Up])
        │
        ├──▶ [4] Event-Driven Execution Simulator (src/backtest/simulator.py)
        │        Passive limit & taker modes, min_hold_ticks=80, searchsorted latency
        │
        └──▶ [5] Sub-Millisecond Serving & Telemetry (src/serving/)
                 • Domain-Isolated Checkpoint Routing:
                     - LIVE: BTC-USDT ─▶ checkpoints/BTCUSDT_best.pt
                     - AAPL (LOBSTER) ─▶ checkpoints/AAPL_best.pt
                     - MSFT (LOBSTER) ─▶ checkpoints/MSFT_best.pt
                 • CUDA Graph (FP16) Engine: 228.4 µs P50 (4,027 ticks/sec)
                 • Decoupled Uncapped Hot Path + ~30 Hz UI WebSocket Broadcast
                 • ONNX Runtime (CUDA EP, opset 17, dynamic batch)
```

---

## Datasets & Leakage Prevention

- **Source**: LOBSTER Level-2 Limit Order Book sample files (`AAPL` and `MSFT`, 10 levels, 2012-06-21).
  - `AAPL`: `384,329` clean events (`Train: 268,610 | Val: 57,059 | Test: 57,060`)
  - `MSFT`: `611,562` clean events (`Train: 427,673 | Val: 91,144 | Test: 91,145`)
  - `BTCUSDT`: `14,259` clean 10-level L2 ticks (`Train: 9,561 | Val: 1,549 | Test: 1,549`, `alpha_threshold=0.00008`)
- **Zero Look-Ahead Feature Normalization**: Trailing rolling Z-score over `[t - 500, t - 1]` so tick `t` never leaks into its own mean/variance.
- **Purged Chronological Splits**: `500`-tick purge gaps between Train→Val and Val→Test prevent overlapping `k=100` forward labels from leaking across split boundaries.

---

## Benchmark Results

### 1. Predictive Performance: Linear OFI Baseline vs. LOB Transformer (Held-Out Test)

| Ticker | Horizon | Baseline MCC | Transformer MCC | MCC Δ | Baseline Macro-F1 | Transformer Macro-F1 | Macro-F1 Δ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AAPL** | `k=10` | `0.0041` | `0.0000` | `-0.0041` | `0.2914` | `0.5000` | `+0.2086` |
| **AAPL** | `k=50` | `0.0356` | `0.0558` | `+0.0202` | `0.2390` | `0.3569` | `+0.1179` |
| **AAPL** | `k=100` | `0.0600` | `0.1110` | `+0.0510` | `0.2273` | `0.4029` | `+0.1756` |
| **MSFT** | `k=10` | `0.0646` | `0.0740` | `+0.0094` | `0.2982` | `0.3663` | `+0.0681` |
| **MSFT** | `k=50` | `0.1589` | `0.2914` | `+0.1325` | `0.3121` | `0.5300` | `+0.2179` |
| **MSFT** | `k=100` | `0.2703` | `0.3918` | `+0.1215` | `0.4117` | `0.6029` | `+0.1912` |
| **BTCUSDT** | `k=10` | `0.2669` | `0.2609` | `-0.0060` | `0.4318` | `0.4059` | `-0.0259` |
| **BTCUSDT** | `k=50` | `0.2236` | `0.3490` | `+0.1254` | `0.3834` | `0.4056` | `+0.0222` |
| **BTCUSDT** | `k=100` | `0.3112` | `0.3682` | `+0.0570` | `0.4188` | `0.4088` | `-0.0100` |

### 2. Execution Latency Sensitivity & Fill-Model Comparison (`k=100`, `min_hold_ticks=80`)

| Ticker | Mode (`0.00 ms`) | Net PnL ($) | Trades | Fill Rate | Win Rate | Sharpe |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **MSFT** | Taker | `-194.27` | `3,230` | `100.0%` | `0.00%` | `-610.62` |
| **MSFT** | Naive Passive Touch | `-0.10` | `4` | `1.8%` | `0.00%` | `-28.64` |
| **MSFT** | **Queue-Aware Passive Limit** | **`+6.10`** | **`115`** | **`22.6%`** | **`78.95%`** | **`+247.48`** |
| **AAPL** | Taker | `-512.20` | `1,215` | `100.0%` | `13.27%` | `-399.34` |
| **AAPL** | Naive Passive Touch | `+1.00` | `34` | `27.6%` | `58.82%` | `+12.91` |
| **AAPL** | **Queue-Aware Passive Limit** | **`+21.60`** | **`156`** | **`66.4%`** | **`65.38%`** | **`+65.48`** |

**Queue-Aware Alpha Decay across Latency (`queue_aware_limit`)**:

| Latency (ms) | MSFT Net PnL ($) | MSFT Fill Rate | MSFT Sharpe | AAPL Net PnL ($) | AAPL Fill Rate | AAPL Sharpe |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` | `+6.10` | `22.6%` | `+247.48` | `+21.60` | `66.4%` | `+65.48` |
| `0.25` | `+2.40` | `16.5%` | `+174.50` | `+27.30` | `67.5%` | `+72.08` |
| `0.50` | `+1.80` | `14.9%` | `+121.06` | `+28.00` | `67.5%` | `+71.76` |
| `1.00` | `+2.10` | `15.8%` | `+134.58` | `+17.90` | `66.4%` | `+57.27` |
| `2.00` | `+1.60` | `14.8%` | `+96.12` | `+17.50` | `65.7%` | `+60.79` |
| `5.00` | `+1.50` | `13.3%` | `+103.31` | `+12.50` | `64.5%` | `+52.52` |
| `10.00` | `-0.00` | `11.2%` | `-0.11` | `+11.60` | `61.9%` | `+49.52` |

![Alpha Decay Curve](results/alpha_decay_curve.png)

### 3. Single-Tick GPU Inference Latency (`B=1, T=100, F=57`, RTX 5070 Laptop GPU, 5,000 timed runs)

| Runtime | Mean (µs) | P50 (µs) | P95 (µs) | P99 (µs) | Throughput (ticks/s) | Speedup vs. Eager |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch Eager (FP32) | 1,706.6 | 1,662.7 | 2,160.7 | 2,619.1 | 586 | 1.00x |
| PyTorch Autocast (BF16) | 2,863.4 | 2,488.2 | 5,090.4 | 8,100.4 | 349 | 0.60x |
| ONNX Runtime (CUDA EP) | 1,866.0 | 1,630.8 | 3,205.9 | 5,672.1 | 536 | 0.91x |
| **CUDA Graph (FP16)** | **248.3** | **228.4** | **387.2** | **545.4** | **4,027** | **6.87x** |

![Inference Latency Benchmark](results/inference_latency_benchmark.png)

### 4. Incremental Feature Extraction Latency (`10,000` ticks, O(1) Circular Ring Buffer, `window=500`)

| Implementation | Latency (µs/tick) | Throughput (ticks/s) | Speedup |
| :--- | ---: | ---: | ---: |
| Python / NumPy O(1) | `30.49` | `32,798` | `1.00x` |
| **C++17 pybind11 (`fast_lob_cpp`)** | **`1.98`** | **`504,686`** | **`15.39x`** |

---

## Quickstart

Run all commands from `lob-transformer-engine/` using the `env1` Python environment:

```powershell
# 1. Run all unit & API tests
..\env1\Scripts\python.exe -m pytest -v

# 2. Ingest raw LOBSTER CSVs & BTCUSDT L2 data into data/processed/
..\env1\Scripts\python.exe -m src.data.lobster_loader
..\env1\Scripts\python.exe -m src.data.crypto_loader --target_ticks 12000

# 3. Train Linear Baseline & LOB Transformer
..\env1\Scripts\python.exe -m src.models.baseline
..\env1\Scripts\python.exe -m src.models.train --ticker AAPL --epochs 12 --batch_size 256
..\env1\Scripts\python.exe -m src.models.train --ticker MSFT --epochs 12 --batch_size 256
..\env1\Scripts\python.exe -m src.models.train --ticker BTCUSDT --epochs 12 --batch_size 256

# 4. Run Event-Driven Backtest & Alpha Decay Sweep
..\env1\Scripts\python.exe -m src.backtest.latency_sweep

# 5. Export ONNX & Run CUDA Event Latency Benchmark
..\env1\Scripts\python.exe -m src.serving.export_trt
..\env1\Scripts\python.exe -m src.serving.benchmark

# 6. Launch Live FastAPI WebSocket Telemetry Dashboard
..\env1\Scripts\python.exe -m uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` in your browser to stream live out-of-sample ticks, CUDA Graph latency, simulated PnL, and 100-tick causal attention weights.
