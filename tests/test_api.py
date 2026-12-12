import json
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.serving.app import app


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
