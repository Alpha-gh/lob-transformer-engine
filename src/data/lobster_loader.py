import numpy as np
import polars as pl
from pathlib import Path
from src.data.features import LOBFeatureExtractor, LOBFeatureConfig


def load_lobster_pair(message_path: str, orderbook_path: str, levels: int = 10) -> pl.DataFrame:
    """
    Loads headerless LOBSTER message and orderbook CSVs, combines timestamps,
    rescales prices (LOBSTER stores dollar price * 10000), and removes invalid quotes.
    """
    msg_cols = ["timestamp", "event_type", "order_id", "size", "price", "direction"]
    msg_df = pl.read_csv(message_path, has_header=False, new_columns=msg_cols)

    ob_cols = []
    for lvl in range(1, levels + 1):
        ob_cols.extend([f"ask_p_{lvl}", f"ask_v_{lvl}", f"bid_p_{lvl}", f"bid_v_{lvl}"])
    ob_df = pl.read_csv(orderbook_path, has_header=False, new_columns=ob_cols)

    # Combine timestamp & event_type with orderbook state
    df = pl.concat([msg_df.select(["timestamp", "event_type"]), ob_df], how="horizontal")

    # Rescale price columns from integer ticks (price * 10000) to dollars
    price_exprs = [
        (pl.col(c) / 10000.0).alias(c)
        for c in ob_cols
        if "_p_" in c
    ]
    df = df.with_columns(price_exprs)

    # Filter out pre-market/closing auction dummy values (-9999999999 / 9999999999) and crossed books
    df = df.filter(
        (pl.col("bid_p_1") > 0)
        & (pl.col("ask_p_1") < 90000.0)
        & (pl.col("ask_p_1") > pl.col("bid_p_1"))
    )

    # Collapse identical simultaneous timestamps to prevent zero-dt noise spikes
    df = df.unique(subset=["timestamp"], keep="last", maintain_order=True)
    return df


def process_and_save(ticker: str, msg_file: str, ob_file: str, out_dir: str = "data/processed"):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw LOBSTER files for {ticker}...")
    df = load_lobster_pair(msg_file, ob_file)
    print(f"Clean events count: {len(df):,}")

    extractor = LOBFeatureExtractor(LOBFeatureConfig())
    X = extractor.compute_features(df)
    y = extractor.compute_labels(df)

    # Save raw mid-price & best bid/ask for Milestone 4 execution backtesting
    quotes = df.select(["timestamp", "bid_p_1", "ask_p_1"]).to_numpy().astype(np.float64)

    np.save(out_path / f"{ticker}_X.npy", X)
    np.save(out_path / f"{ticker}_y.npy", y)
    np.save(out_path / f"{ticker}_quotes.npy", quotes)
    print(f"Saved {ticker}_X.npy {X.shape}, {ticker}_y.npy {y.shape}")


if __name__ == "__main__":
    raw_dir = Path("data/raw")
    for ticker in ("AAPL", "MSFT"):
        msg_pattern = f"{ticker}_*_message_10.csv"
        ob_pattern = f"{ticker}_*_orderbook_10.csv"

        msg_files = sorted(raw_dir.glob(msg_pattern))
        ob_files = sorted(raw_dir.glob(ob_pattern))

        if not msg_files:
            raise FileNotFoundError(
                f"Expected LOBSTER message CSV matching '{msg_pattern}' in '{raw_dir.resolve()}', but none was found."
            )
        if not ob_files:
            raise FileNotFoundError(
                f"Expected LOBSTER orderbook CSV matching '{ob_pattern}' in '{raw_dir.resolve()}', but none was found."
            )

        process_and_save(
            ticker=ticker,
            msg_file=str(msg_files[0]),
            ob_file=str(ob_files[0]),
        )