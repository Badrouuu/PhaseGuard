"""Tests d'intégration FastAPI (Jour 9) : /health, /analyze valide, fichier corrompu, WebSocket."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scripts.generate_sample_video import generate_synthetic_mp4
from src.api.main import app, set_service_for_testing
from src.api.service import ForensicAnalyzerService


@pytest.fixture(scope="module")
def api_client() -> TestClient:
    # Service léger hors-ligne (architecture identique, rapide en CI/pytest)
    svc = ForensicAnalyzerService(
        checkpoint_path=Path("checkpoints/does_not_exist.pt"),
        onnx_path=Path("checkpoints/does_not_exist.onnx"),
        use_mediapipe=False,
        pretrained_fallback=False,
    )
    set_service_for_testing(svc)
    client = TestClient(app)
    yield client
    set_service_for_testing(None)


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "engine" in body


def test_analyze_valid_mp4_returns_timeline_and_gradcam(
    api_client: TestClient, tmp_path: Path
) -> None:
    mp4_path = tmp_path / "valid_sample.mp4"
    generate_synthetic_mp4(mp4_path, duration_sec=4.0, fps=25, sample_rate=16000)

    with mp4_path.open("rb") as f:
        resp = api_client.post(
            "/analyze?include_xai=true",
            files={"file": ("valid_sample.mp4", f, "video/mp4")},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["verdict"] in ("DEEPFAKE", "AUTHENTIC")
    assert 0.0 <= data["overall_probability"] <= 1.0
    assert data["num_windows"] == 3
    assert len(data["timeline"]) == 3

    peak = data["timeline"][data["peak_window_idx"]]
    assert peak["face_heatmap_b64"] is not None
    assert peak["spectrogram_heatmap_b64"] is not None
    assert base64.b64decode(peak["face_heatmap_b64"]).startswith(b"\x89PNG\r\n\x1a\n")


def test_analyze_corrupted_mp4_returns_400(api_client: TestClient) -> None:
    resp = api_client.post(
        "/analyze",
        files={"file": ("broken.mp4", b"not-a-valid-mp4-stream", "video/mp4")},
    )
    assert resp.status_code == 400
    assert "Impossible d'analyser" in resp.json()["detail"]


def test_analyze_unsupported_extension_returns_400(api_client: TestClient) -> None:
    resp = api_client.post(
        "/analyze",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 400


def test_websocket_analyze_streams_windows_and_summary(
    api_client: TestClient, tmp_path: Path
) -> None:
    mp4_path = tmp_path / "ws_sample.mp4"
    generate_synthetic_mp4(mp4_path, duration_sec=3.0, fps=25, sample_rate=16000)
    b64 = base64.b64encode(mp4_path.read_bytes()).decode("ascii")

    with api_client.websocket_connect("/ws/analyze") as ws:
        ws.send_json({"video_b64": b64})
        received_windows = []
        summary = None
        while True:
            msg = ws.receive_json()
            if msg["type"] == "window":
                received_windows.append(msg["data"])
            elif msg["type"] == "summary":
                summary = msg["data"]
                break

    assert len(received_windows) == 2
    assert summary is not None
    assert summary["verdict"] in ("DEEPFAKE", "AUTHENTIC")
