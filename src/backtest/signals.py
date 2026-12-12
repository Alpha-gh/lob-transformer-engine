from contextlib import nullcontext
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import LOBWindowDataset
from src.data.splits import purged_chronological_split
from src.models.lob_transformer import LOBTransformer


@torch.no_grad()
def generate_test_signals(
    ticker: str,
    horizon_idx: int = 1,
    batch_size: int = 512,
    split: str = "test",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Loads processed LOB features/quotes and best checkpoint for `ticker`,
    runs batched GPU inference over the purged split windows, and returns
    aligned (timestamps, bid_p_1, ask_p_1, probs) arrays.
    """
    X = np.load(f"data/processed/{ticker}_X.npy")
    y = np.load(f"data/processed/{ticker}_y.npy")
    quotes = np.load(f"data/processed/{ticker}_quotes.npy")

    train_slice, val_slice, test_slice = purged_chronological_split(X, y)
    slice_map = {"train": train_slice, "val": val_slice, "test": test_slice}
    if split not in slice_map:
        raise ValueError(f"Unknown split '{split}'. Expected one of {list(slice_map.keys())}.")
    target_slice = slice_map[split]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(
        f"checkpoints/{ticker}_best.pt", map_location=device, weights_only=True
    )
    cfg = ckpt["config"]
    seq_len = cfg.get("seq_len", 100)

    model = LOBTransformer(**cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = LOBWindowDataset(X, y, seq_len=seq_len, index_range=target_slice)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )

    probs_list = []
    for x_batch, _ in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        with amp_ctx:
            logits = model(x_batch)
        probs_h = F.softmax(logits.float()[:, horizon_idx, :], dim=-1)
        probs_list.append(probs_h.cpu().numpy())

    probs = np.concatenate(probs_list, axis=0)
    aligned_quotes = quotes[ds.start_idx : ds.end_idx]

    assert len(aligned_quotes) == len(probs), (
        f"Alignment mismatch: quotes={len(aligned_quotes)} vs probs={len(probs)}"
    )

    timestamps = aligned_quotes[:, 0].astype(np.float64)
    bid_p_1 = aligned_quotes[:, 1].astype(np.float64)
    ask_p_1 = aligned_quotes[:, 2].astype(np.float64)
    return timestamps, bid_p_1, ask_p_1, probs


def generate_test_l1_volumes(
    ticker: str,
    seq_len: int = 100,
    split: str = "test",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Loads L1 bid/ask volumes (bid_v_1, ask_v_1) aligned with generate_test_signals()
    from the raw LOBSTER CSVs for queue-aware fill modeling.
    """
    from pathlib import Path
    import polars as pl
    from src.data.lobster_loader import load_lobster_pair

    raw_dir = Path("data/raw")
    msg_files = sorted(raw_dir.glob(f"{ticker}_*_message_10.csv"))
    ob_files = sorted(raw_dir.glob(f"{ticker}_*_orderbook_10.csv"))
    if not msg_files or not ob_files:
        raise FileNotFoundError(f"Missing raw LOBSTER CSVs for {ticker} in {raw_dir}")

    df = load_lobster_pair(str(msg_files[0]), str(ob_files[0]))
    X = np.load(f"data/processed/{ticker}_X.npy", mmap_mode="r")
    y = np.load(f"data/processed/{ticker}_y.npy", mmap_mode="r")
    train_slice, val_slice, test_slice = purged_chronological_split(X, y)
    slice_map = {"train": train_slice, "val": val_slice, "test": test_slice}
    target_slice = slice_map[split]

    ds = LOBWindowDataset(X, y, seq_len=seq_len, index_range=target_slice)
    bid_v_1 = df["bid_v_1"].to_numpy()[ds.start_idx : ds.end_idx].astype(np.float64)
    ask_v_1 = df["ask_v_1"].to_numpy()[ds.start_idx : ds.end_idx].astype(np.float64)
    return bid_v_1, ask_v_1
