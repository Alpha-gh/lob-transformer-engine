from typing import Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset


class LOBWindowDataset(Dataset):
    """
    Zero-copy sliding window dataset over LOB microstructure tensors.
    Each sample i returns:
      - x: shape (seq_len, num_features) covering [i, i + seq_len - 1]
      - y: shape (num_horizons,) label anchored at tick (i + seq_len - 1)
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        seq_len: int = 100,
        warmup: int = 500,
        max_horizon: int = 100,
        index_range: Optional[Tuple[int, int]] = None,
    ):
        assert len(features) == len(labels)
        self.features = torch.from_numpy(features)
        self.labels = torch.from_numpy(labels)
        self.seq_len = seq_len

        # Valid anchor indices t where:
        # 1. Rolling Z-score warmup is complete (t >= max(warmup, seq_len))
        # 2. Forward label horizon does not cross dataset end (t < N - max_horizon)
        if index_range is not None:
            range_start, range_end = index_range
            self.start_idx = max(range_start, seq_len)
            self.end_idx = min(range_end, len(features) - max_horizon)
        else:
            self.start_idx = max(warmup, seq_len)
            self.end_idx = len(features) - max_horizon

    def __len__(self) -> int:
        return max(0, self.end_idx - self.start_idx)

    def __getitem__(self, idx: int):
        anchor_t = self.start_idx + idx
        x = self.features[anchor_t - self.seq_len + 1 : anchor_t + 1]
        y = self.labels[anchor_t]
        return x, y