import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, matthews_corrcoef
from torch.utils.data import DataLoader

from src.data.dataset import LOBWindowDataset
from src.data.splits import purged_chronological_split
from src.models.lob_transformer import LOBTransformer

HORIZONS = (10, 50, 100)


class FocalLoss(nn.Module):
    """
    Multi-horizon Focal Loss averaged across all prediction horizons.
    """

    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Shape (B, H, C).
            targets: Integer class labels of shape (B, H).
        """
        log_probs = F.log_softmax(logits, dim=-1)
        target_log_probs = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        pt = target_log_probs.exp()
        loss = -((1.0 - pt) ** self.gamma) * target_log_probs
        return loss.mean()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, Dict[str, Dict[str, float]]]:
    """
    Evaluates model on a DataLoader and returns (mean_mcc, per_horizon_metrics).
    """
    model.eval()
    all_preds = []
    all_targets = []

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if use_amp
        else nullcontext()
    )

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with amp_ctx:
            logits = model(x)
        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(y.numpy())

    preds_arr = np.concatenate(all_preds, axis=0)
    targets_arr = np.concatenate(all_targets, axis=0)

    per_horizon: Dict[str, Dict[str, float]] = {}
    mccs = []
    for h_idx, k in enumerate(HORIZONS):
        y_true = targets_arr[:, h_idx]
        y_pred = preds_arr[:, h_idx]
        mcc = float(matthews_corrcoef(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
        mccs.append(mcc)
        per_horizon[f"k={k}"] = {
            "horizon": k,
            "mcc": mcc,
            "macro_f1": macro_f1,
        }

    mean_mcc = float(np.mean(mccs))
    return mean_mcc, per_horizon


def train_model(
    ticker: str,
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 3e-4,
    seq_len: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Training LOBTransformer for {ticker} on {device} (amp_bf16={use_amp})")

    X = np.load(f"data/processed/{ticker}_X.npy")
    y = np.load(f"data/processed/{ticker}_y.npy")

    train_slice, val_slice, test_slice = purged_chronological_split(X, y)

    train_ds = LOBWindowDataset(X, y, seq_len=seq_len, index_range=train_slice)
    val_ds = LOBWindowDataset(X, y, seq_len=seq_len, index_range=val_slice)
    test_ds = LOBWindowDataset(X, y, seq_len=seq_len, index_range=test_slice)

    print(
        f"Windows -> Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}"
    )

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_mem,
    )

    model = LOBTransformer(
        in_features=X.shape[1],
        d_model=128,
        n_heads=4,
        n_layers=4,
        seq_len=seq_len,
        num_horizons=len(HORIZONS),
        num_classes=3,
        dropout=0.15,
    ).to(device)

    criterion = FocalLoss(gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{ticker}_best.pt"

    best_val_mcc = -float("inf")
    best_epoch = 0

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if use_amp
        else nullcontext()
    )

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        num_batches = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                logits = model(x_batch)
                loss = criterion(logits, y_batch)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += float(loss.item())
            num_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(1, num_batches)
        val_mean_mcc, val_horizons = evaluate(model, val_loader, device, use_amp)
        elapsed = time.perf_counter() - t0

        improved = val_mean_mcc > best_val_mcc
        if improved:
            best_val_mcc = val_mean_mcc
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_mean_mcc": val_mean_mcc,
                    "config": {
                        "in_features": X.shape[1],
                        "d_model": 128,
                        "n_heads": 4,
                        "n_layers": 4,
                        "seq_len": seq_len,
                        "num_horizons": len(HORIZONS),
                        "num_classes": 3,
                        "dropout": 0.15,
                    },
                },
                ckpt_path,
            )

        h_str = " | ".join(
            f"{k}: {v['mcc']:.4f}" for k, v in val_horizons.items()
        )
        mark = " *" if improved else ""
        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({elapsed:.1f}s) | "
            f"Loss: {avg_loss:.4f} | Val Mean MCC: {val_mean_mcc:.4f} [{h_str}]{mark}"
        )

    # Load best checkpoint for held-out Test evaluation
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_mean_mcc, test_horizons = evaluate(model, test_loader, device, use_amp)

    print(f"\n=== {ticker} Best Checkpoint (Epoch {best_epoch}) Held-Out Test ===")
    print(f"Test Mean MCC: {test_mean_mcc:.4f}")
    for h_key, vals in test_horizons.items():
        print(
            f"  {h_key}: MCC={vals['mcc']:.4f}, Macro-F1={vals['macro_f1']:.4f}"
        )

    baseline_path = Path("results/baseline_metrics.json")
    baseline_ticker: Dict[str, Any] = {}
    if baseline_path.exists():
        with baseline_path.open("r", encoding="utf-8") as f:
            baseline_all = json.load(f)
            baseline_ticker = baseline_all.get(ticker, {})

    comparison: Dict[str, Any] = {}
    for h_key, t_vals in test_horizons.items():
        b_vals = baseline_ticker.get(h_key, {})
        b_mcc = b_vals.get("mcc")
        b_f1 = b_vals.get("macro_f1")
        comparison[h_key] = {
            "transformer_mcc": t_vals["mcc"],
            "baseline_mcc": b_mcc,
            "mcc_delta": (t_vals["mcc"] - b_mcc) if b_mcc is not None else None,
            "transformer_macro_f1": t_vals["macro_f1"],
            "baseline_macro_f1": b_f1,
            "macro_f1_delta": (t_vals["macro_f1"] - b_f1) if b_f1 is not None else None,
        }

    out_payload = {
        "ticker": ticker,
        "best_epoch": best_epoch,
        "best_val_mean_mcc": best_val_mcc,
        "test_mean_mcc": test_mean_mcc,
        "test_horizons": test_horizons,
        "baseline_comparison": comparison,
    }

    results_path = Path(f"results/{ticker}_transformer_metrics.json")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"Saved Transformer metrics and baseline comparison to {results_path}")

    return out_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Spatial-Temporal LOB Transformer")
    parser.add_argument("--ticker", type=str, default="AAPL", choices=["AAPL", "MSFT", "BTCUSDT"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seq_len", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        ticker=args.ticker,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seq_len=args.seq_len,
        seed=args.seed,
    )
