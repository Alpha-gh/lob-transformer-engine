from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from src.models.lob_transformer import LOBTransformer
from src.serving.export_trt import LOBTransformerExportWrapper, export_onnx


def test_onnx_export_and_parity(tmp_path: Path):
    """
    Verifies ONNX file generation, dynamic batch shapes (B=1 and B=8),
    and numerical parity against PyTorch FP32 within 1e-3.
    """
    model = LOBTransformer(
        in_features=57,
        d_model=128,
        n_heads=4,
        n_layers=4,
        seq_len=100,
        num_horizons=3,
        num_classes=3,
        dropout=0.15,
    )
    model.eval()

    ckpt_path = tmp_path / "dummy_best.pt"
    onnx_path = tmp_path / "dummy_lob.onnx"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "in_features": 57,
                "d_model": 128,
                "n_heads": 4,
                "n_layers": 4,
                "seq_len": 100,
                "num_horizons": 3,
                "num_classes": 3,
                "dropout": 0.15,
            },
        },
        ckpt_path,
    )

    max_diff = export_onnx(ckpt_path, onnx_path)
    assert onnx_path.exists()
    assert max_diff < 1e-3

    # Explicitly test dynamic batch shapes B=1 and B=8
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    wrapper = LOBTransformerExportWrapper(model).eval()

    for b in (1, 8):
        x = torch.randn(b, 100, 57, dtype=torch.float32)
        with torch.no_grad():
            pt_out = wrapper(x).numpy()
        ort_out = session.run(["logits"], {"x": x.numpy()})[0]
        assert ort_out.shape == (b, 3, 3)
        assert np.max(np.abs(pt_out - ort_out)) < 1e-3
