from typing import Tuple
import numpy as np


def purged_chronological_split(
    X: np.ndarray,
    y: np.ndarray,
    warmup: int = 500,
    purge_gap: int = 500,
    max_horizon: int = 100,
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """
    Slices valid anchor indices [warmup : N - max_horizon] strictly chronologically
    into 70% Train / 15% Validation / 15% Test, leaving a purge_gap between
    Train->Val and Val->Test so overlapping forward labels cannot leak across boundaries.

    Returns:
        (train_slice, val_slice, test_slice) where each is a (start_idx, end_idx) tuple.
    """
    assert len(X) == len(y), "Features and labels must have the same length."
    total_len = len(X)
    valid_start = warmup
    valid_end = total_len - max_horizon
    if valid_end <= valid_start:
        raise ValueError(
            f"Dataset too short (N={total_len}) for warmup={warmup} and max_horizon={max_horizon}."
        )

    valid_len = valid_end - valid_start
    train_end = valid_start + int(0.70 * valid_len)
    val_start = train_end + purge_gap
    val_end = valid_start + int(0.85 * valid_len)
    test_start = val_end + purge_gap
    test_end = valid_end

    if val_start >= val_end or test_start >= test_end:
        raise ValueError(
            f"Purge gap ({purge_gap}) too large for valid length ({valid_len})."
        )

    return (
        (valid_start, train_end),
        (val_start, val_end),
        (test_start, test_end),
    )
