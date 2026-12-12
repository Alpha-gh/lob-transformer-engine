from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.models.lob_transformer import LOBTransformer


class CUDAGraphLOBEngine:
    """
    Sub-millisecond CUDA Graph inference engine for LOBTransformer (B=1, T=100, F=57).
    Falls back cleanly to CPU eager mode if CUDA is unavailable.
    """

    def __init__(self, ckpt_path: str | Path, use_fp16: bool = True):
        self.ckpt_path = Path(ckpt_path)
        self.use_cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.use_cuda else "cpu")
        self.dtype = torch.float16 if (self.use_cuda and use_fp16) else torch.float32

        ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=True)
        self.cfg = ckpt["config"]
        self.seq_len = int(self.cfg.get("seq_len", 100))
        self.in_features = int(self.cfg.get("in_features", 57))

        self.model = LOBTransformer(**self.cfg).to(device=self.device, dtype=self.dtype)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.graph = None
        self.static_input = torch.zeros(
            (1, self.seq_len, self.in_features),
            device=self.device,
            dtype=self.dtype,
        )
        self.static_logits = None
        self._start_evt = None
        self._end_evt = None

        if self.use_cuda:
            self._capture_cuda_graph()

    def _capture_cuda_graph(self, warmup_iters: int = 20) -> None:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            with torch.no_grad():
                for _ in range(warmup_iters):
                    _ = self.model(self.static_input, return_attention=False)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            with torch.no_grad():
                self.static_logits = self.model(self.static_input, return_attention=False)

        self._start_evt = torch.cuda.Event(enable_timing=True)
        self._end_evt = torch.cuda.Event(enable_timing=True)

    @torch.no_grad()
    def predict(self, window_np: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Runs single-window inference and returns (probs_3x3, latency_us).
        """
        arr = np.asarray(window_np, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        assert arr.shape == (1, self.seq_len, self.in_features), (
            f"Expected shape (1, {self.seq_len}, {self.in_features}), got {arr.shape}"
        )

        if self.use_cuda and self.graph is not None:
            host_tensor = torch.from_numpy(arr).to(dtype=self.dtype)
            self.static_input.copy_(host_tensor)

            self._start_evt.record()
            self.graph.replay()
            self._end_evt.record()
            self._end_evt.synchronize()

            latency_us = float(self._start_evt.elapsed_time(self._end_evt) * 1000.0)
            probs = F.softmax(self.static_logits.float(), dim=-1).cpu().numpy()[0]
            return probs, latency_us

        import time

        t0 = time.perf_counter()
        x_cpu = torch.from_numpy(arr).to(device=self.device, dtype=self.dtype)
        logits = self.model(x_cpu, return_attention=False)
        latency_us = float((time.perf_counter() - t0) * 1e6)
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()[0]
        return probs, latency_us

    @torch.no_grad()
    def predict_with_attention(
        self, window_np: np.ndarray
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        """
        Runs CUDA Graph (or CPU fallback) for fast probability & latency measurement,
        plus extracts head-averaged last-layer causal attention over the 100-tick window.
        Returns: (probs_3x3, latency_us, attn_100)
        """
        probs, latency_us = self.predict(window_np)

        arr = np.asarray(window_np, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        x_dev = torch.from_numpy(arr).to(device=self.device, dtype=self.dtype)
        _, attn_map = self.model(x_dev, return_attention=True)
        # Head-averaged attention from final causal query token (index -1) over all 100 keys
        attn_100 = attn_map[0, :, -1, :].float().mean(dim=0).cpu().numpy()
        return probs, latency_us, attn_100
