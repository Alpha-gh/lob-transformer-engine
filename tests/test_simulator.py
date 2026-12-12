import numpy as np

from src.backtest.simulator import ExecutionConfig, LOBExecutionSimulator


def test_spread_crossing_and_round_trip_cost():
    """
    On a flat book with constant bid=100.00, ask=100.10 (spread=$0.10),
    buying 10 shares at Ask_1 and selling 10 shares at Bid_1 must lose
    exactly the spread ($1.00) plus taker fees on both legs.
    """
    timestamps = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    bid_p_1 = np.array([100.00, 100.00, 100.00], dtype=np.float64)
    ask_p_1 = np.array([100.10, 100.10, 100.10], dtype=np.float64)
    # Tick 0: Strong Buy (p_up=0.90); Tick 1: Strong Sell to exit (p_down=0.90); Tick 2: Flat
    probs = np.array(
        [
            [0.05, 0.05, 0.90],
            [0.90, 0.05, 0.05],
            [0.05, 0.90, 0.05],
        ],
        dtype=np.float64,
    )

    cfg = ExecutionConfig(
        entry_threshold=0.55,
        exit_threshold=0.45,
        max_inventory=100,
        lot_size=10,
        taker_fee_bps=0.05,
        latency_ms=0.0,
        min_hold_ticks=0,
        execution_mode="taker",
    )
    res = LOBExecutionSimulator(cfg).run(timestamps, bid_p_1, ask_p_1, probs)

    expected_buy_fee = 0.05 * 1e-4 * 100.10 * 10
    expected_sell_fee = 0.05 * 1e-4 * 100.00 * 10
    expected_fees = expected_buy_fee + expected_sell_fee
    expected_gross = (100.00 - 100.10) * 10  # -$1.00
    expected_net = expected_gross - expected_fees

    assert res["num_trades"] == 2
    assert np.isclose(res["total_fees"], expected_fees, atol=1e-9)
    assert np.isclose(res["gross_pnl"], expected_gross, atol=1e-9)
    assert np.isclose(res["net_pnl"], expected_net, atol=1e-9)


def test_inventory_bounds_enforced():
    """
    Continuous strong Buy signals must never push inventory above max_inventory,
    and continuous strong Sell signals must never push below -max_inventory.
    """
    n = 30
    timestamps = np.arange(n, dtype=np.float64)
    bid_p_1 = np.full(n, 50.00, dtype=np.float64)
    ask_p_1 = np.full(n, 50.02, dtype=np.float64)
    probs = np.tile([0.05, 0.05, 0.90], (n, 1)).astype(np.float64)

    cfg = ExecutionConfig(
        entry_threshold=0.55,
        exit_threshold=0.45,
        max_inventory=30,
        lot_size=10,
        taker_fee_bps=0.0,
        latency_ms=0.0,
        min_hold_ticks=0,
        execution_mode="taker",
    )
    res = LOBExecutionSimulator(cfg).run(timestamps, bid_p_1, ask_p_1, probs)

    # At most 3 buys (to reach +30) + 1 final force-flatten sell = 4 trades
    assert res["num_trades"] == 4


def test_positive_latency_delays_execution_to_future_timestamps():
    """
    With latency_ms=2.0, a buy signal at t=0.000s must execute at t >= 0.002s,
    not at t=0.000s or t=0.001s.
    """
    # Tick 0 (0ms): ask=100.00, Tick 1 (1ms): ask=100.50, Tick 2 (2ms): ask=101.00, Tick 3 (3ms): bid=101.00
    timestamps = np.array([0.000, 0.001, 0.002, 0.003], dtype=np.float64)
    bid_p_1 = np.array([99.90, 100.40, 100.90, 101.00], dtype=np.float64)
    ask_p_1 = np.array([100.00, 100.50, 101.00, 101.10], dtype=np.float64)
    probs = np.array(
        [
            [0.05, 0.05, 0.90],  # Signal triggers at t=0.000 -> delayed fill at t=0.002 (ask=101.00)
            [0.05, 0.90, 0.05],  # In-flight, ignored
            [0.05, 0.90, 0.05],  # Fill happens here at ask=101.00
            [0.05, 0.90, 0.05],  # Force-flatten at bid=101.00 -> gross PnL = 0.00
        ],
        dtype=np.float64,
    )

    cfg = ExecutionConfig(
        entry_threshold=0.55,
        exit_threshold=0.45,
        max_inventory=100,
        lot_size=10,
        taker_fee_bps=0.0,
        latency_ms=2.0,
        min_hold_ticks=0,
        execution_mode="taker",
    )
    res = LOBExecutionSimulator(cfg).run(timestamps, bid_p_1, ask_p_1, probs)

    # Bought at ask[2]=101.00, flattened at bid[3]=101.00 -> gross_pnl == 0.0
    assert res["num_trades"] == 2
    assert np.isclose(res["gross_pnl"], 0.0, atol=1e-9)


def test_min_hold_ticks_prevents_premature_exit():
    """
    With min_hold_ticks=5, a long opened at tick 0 must NOT close at tick 1
    even when p_up drops below exit_threshold, and instead holds until tick 5.
    """
    n = 7
    timestamps = np.arange(n, dtype=np.float64)
    bid_p_1 = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 101.0, 101.0], dtype=np.float64)
    ask_p_1 = bid_p_1 + 0.10
    probs = np.tile([0.05, 0.90, 0.05], (n, 1)).astype(np.float64)
    probs[0] = [0.05, 0.05, 0.90]  # Enter long at tick 0 (ask=100.10)
    # Ticks 1..5 have p_up=0.05 < exit_threshold=0.45, but only tick 5 satisfies hold >= 5

    cfg = ExecutionConfig(
        entry_threshold=0.55,
        exit_threshold=0.45,
        max_inventory=100,
        lot_size=10,
        taker_fee_bps=0.0,
        latency_ms=0.0,
        min_hold_ticks=5,
        execution_mode="taker",
    )
    res = LOBExecutionSimulator(cfg).run(timestamps, bid_p_1, ask_p_1, probs)

    # Bought at ask[0]=100.10, held past ticks 1..4, exited at bid[5]=101.00 -> +$9.00
    assert res["num_trades"] == 2
    assert np.isclose(res["gross_pnl"], (101.00 - 100.10) * 10, atol=1e-9)


def test_passive_limit_fill_and_zero_spread_cost():
    """
    In passive_limit mode, a buy limit posted at bid_p_1[0]=100.00 fills at 100.00
    when the market touches/crosses 100.00 on a subsequent tick, and earns zero spread cost.
    """
    timestamps = np.arange(6, dtype=np.float64)
    bid_p_1 = np.array([100.00, 99.90, 100.10, 100.20, 100.20, 100.20], dtype=np.float64)
    ask_p_1 = np.array([100.10, 100.00, 100.20, 100.30, 100.30, 100.30], dtype=np.float64)
    probs = np.tile([0.05, 0.90, 0.05], (6, 1)).astype(np.float64)
    probs[0] = [0.05, 0.05, 0.90]  # Post passive buy limit at bid[0]=100.00; fills at tick 1 (ask[1]=100.00)

    cfg = ExecutionConfig(
        entry_threshold=0.55,
        exit_threshold=0.45,
        max_inventory=100,
        lot_size=10,
        taker_fee_bps=0.0,
        maker_fee_bps=0.0,
        latency_ms=0.0,
        min_hold_ticks=2,
        execution_mode="passive_limit",
    )
    res = LOBExecutionSimulator(cfg).run(timestamps, bid_p_1, ask_p_1, probs)

    # Filled buy limit at 100.00 on tick 1; exit limit posted at ask[3]=100.30, fills at tick 4/5 or flattened at 100.20
    assert res["num_trades"] == 2
    assert res["total_fees"] == 0.0
    assert res["net_pnl"] > 0.0


def test_queue_aware_limit_respects_queue_ahead():
    """
    A passive buy limit sitting behind 500 shares at bid_p_1=100.00 must NOT fill
    when only 100 shares deplete at that price level, and MUST fill once >= 500
    shares deplete.
    """
    n = 6
    timestamps = np.arange(n, dtype=np.float64)
    bid_p_1 = np.full(n, 100.00, dtype=np.float64)
    ask_p_1 = np.full(n, 100.10, dtype=np.float64)
    probs = np.tile([0.05, 0.90, 0.05], (n, 1)).astype(np.float64)
    probs[0] = [0.05, 0.05, 0.90]  # Post passive buy limit at bid[0]=100.00

    # Case A: Only 100 shares trade/cancel (500 -> 400) -> does NOT fill
    bid_v_partial = np.array([500.0, 450.0, 400.0, 400.0, 400.0, 400.0], dtype=np.float64)
    ask_v_const = np.full(n, 500.0, dtype=np.float64)

    cfg = ExecutionConfig(
        entry_threshold=0.55,
        exit_threshold=0.45,
        max_inventory=100,
        lot_size=10,
        taker_fee_bps=0.0,
        maker_fee_bps=0.0,
        latency_ms=0.0,
        min_hold_ticks=2,
        execution_mode="queue_aware_limit",
        limit_ttl_ticks=4,
    )
    res_no_fill = LOBExecutionSimulator(cfg).run(
        timestamps, bid_p_1, ask_p_1, probs, bid_v_1=bid_v_partial, ask_v_1=ask_v_const
    )
    assert res_no_fill["orders_filled"] == 0
    assert res_no_fill["num_trades"] == 0

    # Case B: 300 shares deplete on tick 1 (500->200), then 200 more on tick 2 (200->0) -> FILLS!
    bid_v_full = np.array([500.0, 200.0, 0.0, 300.0, 300.0, 300.0], dtype=np.float64)
    res_fill = LOBExecutionSimulator(cfg).run(
        timestamps, bid_p_1, ask_p_1, probs, bid_v_1=bid_v_full, ask_v_1=ask_v_const
    )
    assert res_fill["orders_filled"] >= 1
    assert res_fill["num_trades"] >= 1
