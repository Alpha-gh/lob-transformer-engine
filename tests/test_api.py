import json
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.serving.app import app
from src.serving.paper_trader import LivePaperTrader, PaperRiskConfig


def test_get_index():
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "LOB Transformer" in resp.text


def test_get_summary():
    with TestClient(app) as client:
        resp = client.get("/api/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert "baseline" in data
        assert "aapl_transformer" in data
        assert "msft_transformer" in data
        assert "latency_sweep" in data
        assert "inference_benchmark" in data


def test_ws_stream_frames():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/stream?ticker=MSFT&speed=50") as ws:
            for _ in range(3):
                frame = ws.receive_json()
                assert "error" not in frame
                for key in (
                    "timestamp",
                    "mid_price",
                    "bid_p_1",
                    "ask_p_1",
                    "spread_bps",
                    "probs",
                    "latency_us",
                    "attention_weights",
                    "inventory",
                    "cumulative_pnl",
                ):
                    assert key in frame
                assert len(frame["probs"]) == 3
                assert len(frame["attention_weights"]) == 100
                assert frame["latency_us"] > 0.0
                assert frame["model_checkpoint"] == "MSFT_best.pt"
                assert frame["engine_throughput_tps"] > 0.0


def test_ws_stream_uncapped_mode():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/stream?ticker=MSFT&uncapped=true") as ws:
            frame = ws.receive_json()
            assert "error" not in frame
            assert frame["model_checkpoint"] == "MSFT_best.pt"
            assert frame["engine_throughput_tps"] > 0.0
            assert len(frame["attention_weights"]) == 100


def test_ws_live_btc_mocked_l2_feed():
    fake_payloads = [
        json.dumps(
            {
                "lastUpdateId": 100 + idx,
                "bids": [[str(85000.0 - i * 0.5 + idx * 0.1), str(1.5 + i * 0.2)] for i in range(10)],
                "asks": [[str(85000.5 + i * 0.5 + idx * 0.1), str(1.2 + i * 0.2)] for i in range(10)],
            }
        )
        for idx in range(3)
    ]

    class FakeWS:
        def __init__(self, messages):
            self._messages = iter(messages)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def send(self, _msg):
            return None

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self._messages)
            except StopIteration:
                raise StopAsyncIteration

    with patch("src.serving.live_feed.websockets.connect", return_value=FakeWS(fake_payloads)):
        with TestClient(app) as client:
            with client.websocket_connect("/ws/stream?ticker=LIVE_BTC") as ws:
                for i in range(3):
                    frame = ws.receive_json()
                    assert "error" not in frame
                    assert frame["ticker"] == "LIVE_BTC"
                    assert frame["mode"] == "LIVE MARKET"
                    assert frame["model_checkpoint"] == "BTCUSDT_best.pt"
                    assert frame["engine_throughput_tps"] > 0.0
                    assert frame["tick_index"] == i + 1
                    assert len(frame["probs"]) == 3
                    assert len(frame["attention_weights"]) == 100
                    assert frame["latency_us"] > 0.0
                    assert frame["ask_p_1"] > frame["bid_p_1"]
                    assert "notional_usd" in frame
                    assert "circuit_breaker_active" in frame


def test_paper_trader_notional_sizing_and_cap():
    trader = LivePaperTrader(
        PaperRiskConfig(
            target_notional_usd=1000.0,
            max_notional_usd=3000.0,
            min_edge_margin=0.22,
            min_hold_ticks=10,
        )
    )
    # BTC at ~$48,000 -> ~0.0208 BTC per clip, capped at $3,000 notional
    for t in range(5):
        state = trader.step(t, bid_p_1=47999.0, ask_p_1=48001.0, p_down=0.10, p_flat=0.20, p_up=0.70)
    assert state["inventory"] > 0.0
    assert abs(state["inventory"] - round(1000.0 / 48000.0, 4) * 3) < 1e-3
    assert state["notional_usd"] <= 3000.0 + 1.0


def test_paper_trader_probability_margin_filter():
    trader = LivePaperTrader(PaperRiskConfig(min_edge_margin=0.22))
    # Coin-flip 49.4% vs 44.6% (margin=4.8% < 22%) -> must NOT enter
    s1 = trader.step(0, bid_p_1=100.0, ask_p_1=100.1, p_down=0.446, p_flat=0.060, p_up=0.494)
    assert s1["signal"] == "HOLD"
    assert s1["inventory"] == 0.0

    # High-margin signal (65% vs 15%, margin=50% >= 22%, > P(Flat)=20%) -> enters
    s2 = trader.step(1, bid_p_1=100.0, ask_p_1=100.1, p_down=0.15, p_flat=0.20, p_up=0.65)
    assert s2["signal"] == "BUY"
    assert s2["inventory"] > 0.0


def test_paper_trader_stop_loss_and_circuit_breaker():
    # Allocated capital $3,000 -> -2.0% = -$60.00 session loss limit
    trader = LivePaperTrader(
        PaperRiskConfig(
            target_notional_usd=1000.0,
            max_notional_usd=3000.0,
            allocated_capital_usd=3000.0,
            min_edge_margin=0.22,
            stop_loss_bps=15.0,
            max_session_loss_pct=0.02,
        )
    )
    # Enter long at mid=100.00 (10 shares, $1,000 notional)
    s0 = trader.step(0, bid_p_1=99.99, ask_p_1=100.01, p_down=0.10, p_flat=0.10, p_up=0.80)
    assert s0["signal"] == "BUY"
    assert s0["inventory"] == 10.0

    # Drop by 20 bps -> triggers -15 bps per-trade stop-loss and flattens
    s1 = trader.step(1, bid_p_1=99.79, ask_p_1=99.81, p_down=0.10, p_flat=0.80, p_up=0.10)
    assert s1["signal"] == "SELL"
    assert s1["inventory"] == 0.0
    assert s1["circuit_breaker_active"] is False

    # Re-enter at 100.00 and crash -7% -> exceeds -2.0% ($60) session loss -> circuit breaker activates
    trader.step(2, bid_p_1=99.99, ask_p_1=100.01, p_down=0.10, p_flat=0.10, p_up=0.80)
    s3 = trader.step(3, bid_p_1=93.00, ask_p_1=93.01, p_down=0.10, p_flat=0.80, p_up=0.10)
    assert s3["circuit_breaker_active"] is True
    assert s3["inventory"] == 0.0

    # Subsequent strong signal must be paused/blocked while circuit breaker is active
    s4 = trader.step(4, bid_p_1=93.00, ask_p_1=93.01, p_down=0.05, p_flat=0.05, p_up=0.90)
    assert s4["signal"] == "HOLD"
    assert s4["inventory"] == 0.0
