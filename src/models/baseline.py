import json
from pathlib import Path
from typing import Dict, Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, f1_score, classification_report

from src.data.splits import purged_chronological_split

HORIZONS = (10, 50, 100)


def run_ofi_baseline(ticker: str) -> Dict[str, Any]:
    """
    Trains an L2-regularized Logistic Regression on single-tick microstructure features
    across all 3 horizons (k=10, 50, 100) using purged chronological splits.
    """
    X = np.load(f"data/processed/{ticker}_X.npy")
    y_all = np.load(f"data/processed/{ticker}_y.npy")

    train_slice, val_slice, test_slice = purged_chronological_split(X, y_all)

    X_train = X[train_slice[0] : train_slice[1]]
    X_test = X[test_slice[0] : test_slice[1]]

    print(f"\n=== {ticker} Linear Microstructure Baseline ===")
    print(
        f"Train: {train_slice[1] - train_slice[0]:,} | "
        f"Val: {val_slice[1] - val_slice[0]:,} | "
        f"Test: {test_slice[1] - test_slice[0]:,}"
    )

    ticker_metrics: Dict[str, Any] = {}
    for h_idx, k in enumerate(HORIZONS):
        y_train = y_all[train_slice[0] : train_slice[1], h_idx]
        y_test = y_all[test_slice[0] : test_slice[1], h_idx]

        clf = LogisticRegression(class_weight="balanced", max_iter=500, C=0.1)
        clf.fit(X_train, y_train)

        preds = clf.predict(X_test)
        mcc = float(matthews_corrcoef(y_test, preds))
        macro_f1 = float(f1_score(y_test, preds, average="macro"))

        print(f"\n--- {ticker} Horizon k={k} (idx={h_idx}) ---")
        print(f"Test class counts (Down, Flat, Up): {np.bincount(y_test, minlength=3)}")
        print(f"Test MCC:      {mcc:.4f}")
        print(f"Test Macro-F1: {macro_f1:.4f}")
        print(
            classification_report(
                y_test, preds, target_names=["Down", "Stationary", "Up"], zero_division=0
            )
        )

        ticker_metrics[f"k={k}"] = {
            "horizon": k,
            "horizon_idx": h_idx,
            "mcc": mcc,
            "macro_f1": macro_f1,
        }

    return ticker_metrics


def main() -> None:
    results: Dict[str, Any] = {}
    for ticker in ("AAPL", "MSFT", "BTCUSDT"):
        results[ticker] = run_ofi_baseline(ticker)

    out_path = Path("results/baseline_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved baseline metrics to {out_path}")


if __name__ == "__main__":
    main()
