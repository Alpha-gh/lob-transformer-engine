import json
from pathlib import Path
from typing import Any, Callable, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch

from src.models.lob_transformer import LOBTransformer
from src.serving.cuda_graph_engine import CUDAGraphLOBEngine
from src.serving.export_trt import LOBTransformerExportWrapper

WARMUP_ITERS = 500
BENCH_ITERS = 5000


def measure_cuda_latency(
    fn: Callable[[], None],
    warmup_iters: int = WARMUP_ITERS,
    bench_iters: int = BENCH_ITERS,
) -> Dict[str, float]:
    """
    Measures GPU execution latency in microseconds using torch.cuda.Event(enable_timing=True).
    """
    for _ in range(warmup_iters):
        fn()
    torch.cuda.synchronize()

    latencies_ms = np.empty(bench_iters, dtype=np.float64)
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)

    for i in range(bench_iters):
        start_evt.record()
        fn()
        end_evt.record()
        end_evt.synchronize()
        latencies_ms[i] = start_evt.elapsed_time(end_evt)

    latencies_us = latencies_ms * 1000.0
    mean_us = float(np.mean(latencies_us))
    p50_us = float(np.percentile(latencies_us, 50))
    p95_us = float(np.percentile(latencies_us, 95))
    p99_us = float(np.percentile(latencies_us, 99))
    throughput = float(1e6 / mean_us) if mean_us > 0.0 else 0.0

    return {
        "mean_us": mean_us,
        "p50_us": p50_us,
        "p95_us": p95_us,
        "p99_us": p99_us,
        "throughput_ticks_per_sec": throughput,
    }


def benchmark_runtimes(ticker: str = "MSFT") -> Dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for hardware CUDA event latency benchmarking.")

    device = torch.device("cuda")
    ckpt_path = Path(f"checkpoints/{ticker}_best.pt")
    onnx_path = Path(f"artifacts/{ticker}_lob.onnx")
    engine_path = Path(f"artifacts/{ticker}_lob_fp16.engine")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = LOBTransformer(**cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    wrapper = LOBTransformerExportWrapper(model).eval()

    x_gpu = torch.randn(1, cfg.get("seq_len", 100), cfg.get("in_features", 57), device=device, dtype=torch.float32)

    results: List[Dict[str, Any]] = []

    # 1. PyTorch Eager (FP32)
    with torch.no_grad():
        stats_fp32 = measure_cuda_latency(lambda: wrapper(x_gpu))
    results.append({"runtime": "PyTorch Eager (FP32)", **stats_fp32})

    # 2. PyTorch Autocast (BF16)
    with torch.no_grad():
        def run_bf16():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                wrapper(x_gpu)
        stats_bf16 = measure_cuda_latency(run_bf16)
    results.append({"runtime": "PyTorch Autocast (BF16)", **stats_bf16})

    # 3. ONNX Runtime (CUDA EP with IOBinding)
    if onnx_path.exists() and "CUDAExecutionProvider" in ort.get_available_providers():
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CUDAExecutionProvider"],
        )
        out_gpu = torch.empty((1, cfg.get("num_horizons", 3), cfg.get("num_classes", 3)), device=device, dtype=torch.float32)
        io_binding = session.io_binding()
        io_binding.bind_input(
            name="x",
            device_type="cuda",
            device_id=0,
            element_type=np.float32,
            shape=tuple(x_gpu.shape),
            buffer_ptr=x_gpu.data_ptr(),
        )
        io_binding.bind_output(
            name="logits",
            device_type="cuda",
            device_id=0,
            element_type=np.float32,
            shape=tuple(out_gpu.shape),
            buffer_ptr=out_gpu.data_ptr(),
        )
        stats_ort = measure_cuda_latency(lambda: session.run_with_iobinding(io_binding))
        results.append({"runtime": "ONNX Runtime (CUDA EP)", **stats_ort})

    # 4. CUDA Graph (FP16)
    cg_engine = CUDAGraphLOBEngine(ckpt_path, use_fp16=True)
    if cg_engine.graph is not None:
        stats_cg = measure_cuda_latency(lambda: cg_engine.graph.replay())
        results.append({"runtime": "CUDA Graph (FP16)", **stats_cg})

    # 5. TensorRT (FP16) if engine exists
    if engine_path.exists():
        try:
            import tensorrt as trt
            logger = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(logger)
            with engine_path.open("rb") as f:
                engine = runtime.deserialize_cuda_engine(f.read())
            context = engine.create_execution_context()
            context.set_input_shape("x", tuple(x_gpu.shape))
            out_trt = torch.empty((1, cfg.get("num_horizons", 3), cfg.get("num_classes", 3)), device=device, dtype=torch.float32)
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            context.set_tensor_address("x", x_gpu.data_ptr())
            context.set_tensor_address("logits", out_trt.data_ptr())
            stats_trt = measure_cuda_latency(lambda: context.execute_async_v3(stream_ptr))
            results.append({"runtime": "TensorRT (FP16)", **stats_trt})
        except Exception as exc:
            print(f"Skipping TensorRT benchmark: {exc}")

    baseline_mean = results[0]["mean_us"]
    for row in results:
        row["speedup_vs_eager"] = float(baseline_mean / row["mean_us"]) if row["mean_us"] > 0 else 1.0

    print(f"\n=== CUDA Event Inference Latency Benchmark ({ticker}, B=1, T=100, F=57) ===")
    print(f"Warmup: {WARMUP_ITERS} | Timed: {BENCH_ITERS} | Device: {torch.cuda.get_device_name(0)}")
    header = (
        f"{'Runtime':<26} | {'Mean (us)':>10} | {'P50 (us)':>10} | {'P95 (us)':>10} | "
        f"{'P99 (us)':>10} | {'Throughput (ticks/s)':>20} | {'Speedup':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['runtime']:<26} | {r['mean_us']:10.1f} | {r['p50_us']:10.1f} | "
            f"{r['p95_us']:10.1f} | {r['p99_us']:10.1f} | "
            f"{r['throughput_ticks_per_sec']:20,.0f} | {r['speedup_vs_eager']:7.2f}x"
        )

    out_json = Path("results/latency_benchmark.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ticker": ticker,
        "device": torch.cuda.get_device_name(0),
        "warmup_iters": WARMUP_ITERS,
        "bench_iters": BENCH_ITERS,
        "alpha_decay_threshold_us": 250.0,
        "runtimes": results,
    }
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved latency benchmark to {out_json}")

    plot_benchmark(results, Path("results/inference_latency_benchmark.png"))
    return payload


def plot_benchmark(results: List[Dict[str, Any]], out_path: Path) -> None:
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")
    ax.grid(True, axis="y", color="#30363d", linestyle="--", linewidth=0.6, alpha=0.7)

    labels = [r["runtime"] for r in results]
    p50s = [r["p50_us"] for r in results]
    p99s = [r["p99_us"] for r in results]

    x = np.arange(len(labels))
    width = 0.35

    bars1 = ax.bar(x - width / 2, p50s, width, label="P50 Latency (us)", color="#58a6ff")
    bars2 = ax.bar(x + width / 2, p99s, width, label="P99 Latency (us)", color="#d2a8ff")

    ax.axhline(
        250.0,
        color="#3fb950",
        linestyle="--",
        linewidth=1.5,
        label="250 us Alpha-Decay Threshold (0.25 ms)",
    )

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#f0f6fc",
        )

    ax.set_title("Single-Tick LOBTransformer GPU Inference Latency (B=1, T=100)", fontsize=12, fontweight="bold", color="#f0f6fc")
    ax.set_ylabel("Latency (microseconds)", fontsize=10, color="#c9d1d9")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, color="#c9d1d9")
    ax.legend(loc="best", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved inference latency chart to {out_path}")


if __name__ == "__main__":
    benchmark_runtimes("MSFT")
