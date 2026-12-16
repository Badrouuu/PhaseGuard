"""API REST & WebSocket FastAPI — VoxSync-Forensics (Jour 9).

Endpoints :
  - GET  /health     : statut du service, GPU/CPU, moteur ONNX/PyTorch.
  - GET  /benchmark  : métriques empiriques (matrice d'ablation + latence ONNX).
  - POST /analyze    : upload d'une vidéo .mp4 -> timeline de scores + heatmaps Grad-CAM base64.
  - WS   /ws/analyze : analyse en streaming progressif fenêtre par fenêtre.
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from src.api.service import ForensicAnalyzerService
from src.config import PROJECT_ROOT

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}

app = FastAPI(
    title="VoxSync-Forensics API",
    description="API forensique multimodale de détection de deepfakes Audio/Vidéo avec Grad-CAM XAI.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_service: ForensicAnalyzerService | None = None


def get_service() -> ForensicAnalyzerService:
    global _service
    if _service is None:
        # Mode léger possible en tests CI via VOXSYNC_LIGHTWEIGHT_TEST=1
        lightweight = os.getenv("VOXSYNC_LIGHTWEIGHT_TEST", "0") == "1"
        _service = ForensicAnalyzerService(
            checkpoint_path=PROJECT_ROOT / "checkpoints/nonexistent.pt"
            if lightweight
            else PROJECT_ROOT / "checkpoints/best_fusion_model.pt",
            onnx_path=PROJECT_ROOT / "checkpoints/nonexistent.onnx"
            if lightweight
            else PROJECT_ROOT / "checkpoints/voxsync_fusion.onnx",
            use_mediapipe=False if lightweight else None,
            pretrained_fallback=not lightweight,
        )
    return _service


def set_service_for_testing(service: ForensicAnalyzerService | None) -> None:
    """Injection propre pour les tests unitaires / d'intégration pytest."""
    global _service
    _service = service


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    """Redirige automatiquement la racine vers la documentation interactive Swagger."""
    return RedirectResponse(url="/docs")


@app.get("/health")
async def health() -> dict[str, Any]:
    svc = get_service()
    return {
        "status": "ok",
        "version": app.version,
        "engine": svc.engine_name,
        "weights_loaded": svc.weights_loaded,
        "onnx_enabled": svc.ort_session is not None,
        "device": str(svc.device),
    }


@app.get("/benchmark")
async def get_benchmark() -> dict[str, Any]:
    """Renvoie les métriques d'ablation et de latence pour le dashboard frontend."""
    bench_path = PROJECT_ROOT / "docs/benchmark_results.json"
    lat_path = PROJECT_ROOT / "docs/latency_benchmark.json"

    payload: dict[str, Any] = {"benchmark": None, "latency": None}
    if bench_path.exists():
        payload["benchmark"] = json.loads(bench_path.read_text(encoding="utf-8"))
    if lat_path.exists():
        payload["latency"] = json.loads(lat_path.read_text(encoding="utf-8"))
    return payload


@app.post("/analyze")
async def analyze_video_endpoint(
    file: Annotated[UploadFile, File(...)],
    include_xai: Annotated[bool, Query(description="Génère les heatmaps Grad-CAM base64.")] = True,
    xai_all_windows: Annotated[bool, Query(description="Grad-CAM sur toutes les fenêtres.")] = False,
) -> dict[str, Any]:
    filename = file.filename or "upload.mp4"
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Format non supporté '{suffix}'. Formats acceptés : {sorted(ALLOWED_EXTENSIONS)}",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Le fichier envoyé est vide.")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_video = Path(tmp_dir) / f"input{suffix}"
        tmp_video.write_bytes(raw_bytes)

        svc = get_service()
        try:
            result = svc.analyze_video(
                tmp_video,
                include_xai=include_xai,
                xai_all_windows=xai_all_windows,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Impossible d'analyser la vidéo (fichier corrompu ou sans piste audio/vidéo) : {exc}",
            ) from exc

    return {"filename": filename, **result}


@app.websocket("/ws/analyze")
async def websocket_analyze(websocket: WebSocket) -> None:
    """Reçoit une vidéo encodée en base64 JSON et renvoie les fenêtres progressivement."""
    await websocket.accept()
    try:
        msg = await websocket.receive_json()
        video_b64 = msg.get("video_b64")
        if not video_b64:
            await websocket.send_json({"type": "error", "detail": "Champ 'video_b64' manquant."})
            await websocket.close(code=1003)
            return

        raw_bytes = base64.b64decode(video_b64)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_video = Path(tmp_dir) / "stream.mp4"
            tmp_video.write_bytes(raw_bytes)
            svc = get_service()
            result = svc.analyze_video(tmp_video, include_xai=True, xai_all_windows=False)

        for window in result["timeline"]:
            await websocket.send_json({"type": "window", "data": window})

        await websocket.send_json(
            {
                "type": "summary",
                "data": {k: v for k, v in result.items() if k != "timeline"},
            }
        )
    except WebSocketDisconnect:
        return
    except (ValueError, RuntimeError, OSError) as exc:
        await websocket.send_json({"type": "error", "detail": str(exc)})
        await websocket.close(code=1011)
