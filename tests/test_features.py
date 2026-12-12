import numpy as np
import polars as pl
from src.data.features import LOBFeatureExtractor, LOBFeatureConfig
from src.data.fast_lob import HAS_CPP_EXT, PythonFallbackFastLOBExtractor, get_fast_lob_extractor
from src.data.dataset import LOBWindowDataset


def make_synthetic_lob(n_rows: int = 2000, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    mid = 100.0 + np.cumsum(rng.normal(0, 0.01, size=n_rows))
    ts = 34200.0 + np.cumsum(rng.exponential(0.05, size=n_rows))

    data = {"timestamp": ts}
    for lvl in range(1, 11):
        spread_offset = 0.01 * lvl
        data[f"ask_p_{lvl}"] = mid + spread_offset
        data[f"bid_p_{lvl}"] = mid - spread_offset
        data[f"ask_v_{lvl}"] = rng.integers(10, 500, size=n_rows).astype(float)
        data[f"bid_v_{lvl}"] = rng.integers(10, 500, size=n_rows).astype(float)

    return pl.DataFrame(data)


def test_feature_shapes_and_no_nans():
    df = make_synthetic_lob(2000)
    extractor = LOBFeatureExtractor(LOBFeatureConfig(rolling_window=200))
    X = extractor.compute_features(df)
    y = extractor.compute_labels(df)

    assert X.shape == (2000, 57)
    assert y.shape == (2000, 3)
    assert not np.isnan(X).any(), "NaNs detected in extracted features"

    ds = LOBWindowDataset(X, y, seq_len=100, warmup=200, max_horizon=100)
    sample_x, sample_y = ds[0]
    assert sample_x.shape == (100, 57)
    assert sample_y.shape == (3,)


def test_zero_lookahead_leakage():
    df1 = make_synthetic_lob(1500, seed=7)
    df2 = df1.clone()

    # Corrupt future ticks from index 1000 onward with massive price/volume spikes
    ask_p1 = df2["ask_p_1"].to_numpy().copy()
    ask_p1[1000:] *= 50.0
    df2 = df2.with_columns(pl.Series("ask_p_1", ask_p1))

    extractor = LOBFeatureExtractor(LOBFeatureConfig(rolling_window=200))
    X1 = extractor.compute_features(df1)
    X2 = extractor.compute_features(df2)

    # All features strictly before index 1000 must remain bit-for-bit identical
    np.testing.assert_allclose(X1[:1000], X2[:1000], rtol=0, atol=1e-7)


def test_fast_lob_cpp_parity_with_python():
    df = make_synthetic_lob(700, seed=123)
    ref = LOBFeatureExtractor(LOBFeatureConfig(rolling_window=500)).compute_features(df)

    ts = df["timestamp"].to_numpy()
    ask_p = np.column_stack([df[f"ask_p_{i}"].to_numpy() for i in range(1, 11)])
    ask_v = np.column_stack([df[f"ask_v_{i}"].to_numpy() for i in range(1, 11)])
    bid_p = np.column_stack([df[f"bid_p_{i}"].to_numpy() for i in range(1, 11)])
    bid_v = np.column_stack([df[f"bid_v_{i}"].to_numpy() for i in range(1, 11)])

    # Verify both Python fallback and compiled C++17 extension match LOBFeatureExtractor
    py_ext = PythonFallbackFastLOBExtractor()
    py_out = np.vstack([py_ext.process_tick(ts[i], ask_p[i], ask_v[i], bid_p[i], bid_v[i]) for i in range(len(ts))])
    np.testing.assert_allclose(py_out, ref, rtol=1e-4, atol=1e-4)

    assert HAS_CPP_EXT, "Expected compiled fast_lob_cpp C++17 extension to be importable"
    cpp_ext = get_fast_lob_extractor()
    cpp_out = np.vstack([cpp_ext.process_tick(ts[i], ask_p[i], ask_v[i], bid_p[i], bid_v[i]) for i in range(len(ts))])
    np.testing.assert_allclose(cpp_out, ref, rtol=1e-4, atol=1e-4)