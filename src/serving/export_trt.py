from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from src.models.lob_transformer import LOBTransformer


class LOBTransformerExportWrapper(nn.Module):
    """
    Clean export wrapper around LOBTransformer taking (B, 100, 57) and returning (B, 3, 3) logits.
    """

    def __init__(self, model: LOBTransformer):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x, return_attention=False)


def export_onnx(
    ckpt_path: Path,
    onnx_path: Path,
    seq_len: int = 100,
    in_features: int = 57,
) -> float:
    """
    Exports a trained LOBTransformer checkpoint to ONNX (opset 17, dynamic batch axis 0)
    and verifies numerical parity against PyTorch FP32 (max_abs_diff < 1e-3).
    Returns the observed max absolute difference.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = LOBTransformer(**cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    wrapper = LOBTransformerExportWrapper(model).eval()
    dummy_input = torch.randn(1, seq_len, in_features, dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["x"],
        output_names=["logits"],
        dynamic_axes={"x": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )

    # Verify numerical parity across B=1 and B=8
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)

    max_diff = 0.0
    for batch_size in (1, 8):
        test_x = torch.randn(batch_size, seq_len, in_features, dtype=torch.float32)
        with torch.no_grad():
            pt_out = wrapper(test_x).numpy()
        ort_out = session.run(["logits"], {"x": test_x.numpy()})[0]
        diff = float(np.max(np.abs(pt_out - ort_out)))
        max_diff = max(max_diff, diff)
        assert diff < 1e-3, f"ONNX parity check failed for B={batch_size}: max_abs_diff={diff:.6e}"

    return max_diff


def build_tensorrt_engine(
    onnx_path: Path,
    engine_path: Path,
    seq_len: int = 100,
    in_features: int = 57,
) -> Optional[Path]:
    """
    Builds and serializes an FP16 TensorRT engine if the `tensorrt` package is available.
    Returns engine_path if built, or None if TensorRT is not installed.
    """
    try:
        import tensorrt as trt
    except ImportError:
        return None

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)

    with onnx_path.open("rb") as f:
        if not parser.parse(f.read()):
            errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"TensorRT ONNX parse failed:\n{errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    profile = builder.create_optimization_profile()
    profile.set_shape(
        "x",
        min=(1, seq_len, in_features),
        opt=(1, seq_len, in_features),
        max=(32, seq_len, in_features),
    )
    config.add_optimization_profile(profile)

    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("TensorRT failed to build serialized network.")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    with engine_path.open("wb") as f:
        f.write(serialized_engine)

    return engine_path


def export_all(tickers=("AAPL", "MSFT")) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for ticker in tickers:
        ckpt_path = Path(f"checkpoints/{ticker}_best.pt")
        onnx_path = Path(f"artifacts/{ticker}_lob.onnx")
        engine_path = Path(f"artifacts/{ticker}_lob_fp16.engine")

        max_diff = export_onnx(ckpt_path, onnx_path)
        built_engine = build_tensorrt_engine(onnx_path, engine_path)

        if built_engine is not None:
            print(
                f"[{ticker}] Exported ONNX ({onnx_path}, max_abs_diff={max_diff:.2e}) "
                f"& TensorRT FP16 engine ({built_engine})"
            )
        else:
            print(
                f"[{ticker}] Exported ONNX ({onnx_path}, max_abs_diff={max_diff:.2e}); "
                f"tensorrt package unavailable -> using ONNX Runtime CUDAExecutionProvider (ORT_ENABLE_ALL)"
            )

        summary[ticker] = {
            "onnx_path": str(onnx_path),
            "max_abs_diff": max_diff,
            "tensorrt_engine": str(built_engine) if built_engine is not None else None,
        }
    return summary


if __name__ == "__main__":
    export_all()
