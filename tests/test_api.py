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
