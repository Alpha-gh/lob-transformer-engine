import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.backtest.signals import generate_test_l1_volumes, generate_test_signals
from src.backtest.simulator import ExecutionConfig, LOBExecutionSimulator

LATENCIES_MS = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]


def calibrate_thresholds_on_val(
    ticker: str,
    horizon_idx: int = 2,
    min_trades: int = 40,
) -> Tuple[float, float]:
    """
    Grid-searches (entry_threshold, exit_threshold) on the purged Validation split
    at 0.0 ms latency to maximize Validation Sharpe ratio with at least `min_trades`.
    """
    val_ts, val_bid, val_ask, val_probs = generate_test_signals(
        ticker=ticker, horizon_idx=horizon_idx, split="val"
    )

    best_score = -float("inf")
    best_pair = (0.45, 0.35)
    fallback_score = -float("inf")
    fallback_pair = (0.40, 0.30)

    for entry_th in (0.38, 0.42, 0.45, 0.50, 0.55):
        for exit_th in (0.25, 0.30, 0.35, 0.40, 0.45):
            if exit_th >= entry_th:
                continue
            cfg = ExecutionConfig(
                entry_threshold=entry_th,
                exit_threshold=exit_th,
                latency_ms=0.0,
                min_hold_ticks=80,
                execution_mode="passive_limit",
            )
            res = LOBExecutionSimulator(cfg).run(val_ts, val_bid, val_ask, val_probs)
            score = res["sharpe_ratio"]
            if res["num_trades"] >= min_trades and score > best_score:
                best_score = score
                best_pair = (entry_th, exit_th)
            elif res["num_trades"] > 0 and score > fallback_score:
                fallback_score = score
                fallback_pair = (entry_th, exit_th)

    return best_pair if best_score > -float("inf") else fallback_pair


def run_latency_sweep_for_ticker(
    ticker: str,
    horizon_idx: int = 2,
    execution_mode: str = "queue_aware_limit",
) -> Tuple[Dict[str, Any], Dict[float, np.ndarray], np.ndarray]:
    entry_th, exit_th = calibrate_thresholds_on_val(ticker, horizon_idx=horizon_idx, min_trades=40)
    print(
        f"\n=== {ticker} Latency Sweep (mode={execution_mode}, horizon_idx={horizon_idx}, "
        f"calibrated entry={entry_th:.2f}, exit={exit_th:.2f}) ==="
    )

    ts, bid_p_1, ask_p_1, probs = generate_test_signals(
        ticker=ticker, horizon_idx=horizon_idx, split="test"
    )
    bid_v_1, ask_v_1 = generate_test_l1_volumes(ticker=ticker, split="test")

    sweep_rows: List[Dict[str, Any]] = []
    equity_curves: Dict[float, np.ndarray] = {}

    header = (
        f"{'Latency (ms)':>12} | {'Net PnL ($)':>12} | {'Trades':>7} | "
        f"{'Fill Rate':>9} | {'Win Rate':>9} | {'Max DD ($)':>10} | {'Sharpe':>8}"
    )
    print(header)
    print("-" * len(header))

    for lat in LATENCIES_MS:
        cfg = ExecutionConfig(
            entry_threshold=entry_th,
            exit_threshold=exit_th,
            latency_ms=lat,
            min_hold_ticks=80,
            execution_mode=execution_mode,
        )
        res = LOBExecutionSimulator(cfg).run(ts, bid_p_1, ask_p_1, probs, bid_v_1=bid_v_1, ask_v_1=ask_v_1)
        equity_curves[lat] = res["equity_curve"]

        row = {
            "latency_ms": lat,
            "net_pnl": res["net_pnl"],
            "gross_pnl": res["gross_pnl"],
            "total_fees": res["total_fees"],
            "num_trades": res["num_trades"],
            "fill_rate": res["fill_rate"],
            "win_rate": res["win_rate"],
            "max_drawdown": res["max_drawdown"],
            "sharpe_ratio": res["sharpe_ratio"],
        }
        sweep_rows.append(row)

        print(
            f"{lat:12.2f} | {res['net_pnl']:12.2f} | {res['num_trades']:7d} | "
            f"{res['fill_rate'] * 100:8.1f}% | {res['win_rate'] * 100:8.2f}% | "
            f"{res['max_drawdown']:10.2f} | {res['sharpe_ratio']:8.2f}"
        )

    payload = {
        "ticker": ticker,
        "execution_mode": execution_mode,
        "horizon_idx": horizon_idx,
        "entry_threshold": entry_th,
        "exit_threshold": exit_th,
        "sweep": sweep_rows,
    }
    return payload, equity_curves, ts


def plot_alpha_decay(
    msft_payload: Dict[str, Any],
    msft_curves: Dict[float, np.ndarray],
    msft_ts: np.ndarray,
    aapl_payload: Dict[str, Any],
    out_path: Path,
) -> None:
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)
    fig.patch.set_facecolor("#0d1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161b22")
        ax.grid(True, color="#30363d", linestyle="--", linewidth=0.6, alpha=0.7)

    # Left Panel: Net Cumulative PnL ($) over time (MSFT: 0.0 ms vs 0.5 ms vs 5.0 ms)
    elapsed_min = (msft_ts - msft_ts[0]) / 60.0
    curve_specs = [
        (0.0, "0.0 ms (Ideal)", "#3fb950", "-"),
        (0.5, "0.5 ms (TensorRT Target)", "#58a6ff", "-"),
        (5.0, "5.0 ms (Unoptimized Python)", "#f85149", "--"),
    ]
    for lat, label, color, ls in curve_specs:
        if lat in msft_curves:
            ax1.plot(elapsed_min, msft_curves[lat], label=label, color=color, linestyle=ls, linewidth=1.8)

    ax1.axhline(0.0, color="#8b949e", linewidth=0.8, linestyle=":")
    ax1.set_title("MSFT Test Cumulative Net PnL vs. Latency", fontsize=12, fontweight="bold", color="#f0f6fc")
    ax1.set_xlabel("Elapsed Test Time (minutes)", fontsize=10, color="#c9d1d9")
    ax1.set_ylabel("Cumulative Net PnL ($)", fontsize=10, color="#c9d1d9")
    ax1.legend(loc="best", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=9)

    # Right Panel: Sharpe Ratio vs. Execution Latency (ms)
    msft_lats = [r["latency_ms"] for r in msft_payload["sweep"]]
    msft_sharpes = [r["sharpe_ratio"] for r in msft_payload["sweep"]]
    aapl_lats = [r["latency_ms"] for r in aapl_payload["sweep"]]
    aapl_sharpes = [r["sharpe_ratio"] for r in aapl_payload["sweep"]]

    ax2.axvspan(0.0, 0.5, color="#3fb950", alpha=0.14, label="Sub-ms Alpha Zone (< 0.5 ms)")
    ax2.axvline(0.5, color="#3fb950", linestyle="--", linewidth=1.2)
    ax2.plot(msft_lats, msft_sharpes, marker="o", color="#58a6ff", linewidth=2.0, label="MSFT Sharpe")
    ax2.plot(aapl_lats, aapl_sharpes, marker="s", color="#d2a8ff", linewidth=1.6, linestyle="-.", label="AAPL Sharpe")
    ax2.axhline(0.0, color="#8b949e", linewidth=0.8, linestyle=":")

    ax2.set_title("Alpha Decay: Sharpe Ratio vs. Execution Latency", fontsize=12, fontweight="bold", color="#f0f6fc")
    ax2.set_xlabel("Execution Latency (ms)", fontsize=10, color="#c9d1d9")
    ax2.set_ylabel("Annualized Sharpe Ratio (1s MTM)", fontsize=10, color="#c9d1d9")
    ax2.legend(loc="best", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nSaved alpha decay plot to {out_path}")


def main() -> None:
    msft_q, msft_curves, msft_ts = run_latency_sweep_for_ticker("MSFT", horizon_idx=2, execution_mode="queue_aware_limit")
    aapl_q, aapl_curves, _ = run_latency_sweep_for_ticker("AAPL", horizon_idx=2, execution_mode="queue_aware_limit")

    mode_comparison: Dict[str, Any] = {}
    for ticker in ("MSFT", "AAPL"):
        mode_comparison[ticker] = {}
        for mode in ("taker", "passive_limit", "queue_aware_limit"):
            payload, _, _ = run_latency_sweep_for_ticker(ticker, horizon_idx=2, execution_mode=mode)
            mode_comparison[ticker][mode] = payload["sweep"]

    results = {
        "MSFT": msft_q,
        "AAPL": aapl_q,
        "mode_comparison": mode_comparison,
    }
    json_path = Path("results/backtest_latency_sweep.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved latency sweep & mode comparison to {json_path}")

    plot_alpha_decay(
        msft_payload=msft_q,
        msft_curves=msft_curves,
        msft_ts=msft_ts,
        aapl_payload=aapl_q,
        out_path=Path("results/alpha_decay_curve.png"),
    )


if __name__ == "__main__":
    main()
