"""Service d'inférence forensique (ONNX Runtime / PyTorch + Grad-CAM XAI) pour l'API FastAPI."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from src.config import PROJECT_ROOT, load_config
from src.data.face_roi import FaceROIExtractor
from src.data.video_io import load_mp4_audio_video
from src.data.windowing import slice_synchronized_windows
from src.models.fusion_model import MultimodalFusionModel
from src.xai.gradcam import generate_multimodal_gradcam


class ForensicAnalyzerService:
    """Orchestre l'extraction A/V, la détection ROI, l'inférence ONNX/PyTorch et Grad-CAM."""

    def __init__(
        self,
        checkpoint_path: Path = PROJECT_ROOT / "checkpoints/best_fusion_model.pt",
        onnx_path: Path = PROJECT_ROOT / "checkpoints/voxsync_fusion.onnx",
        use_mediapipe: bool | None = None,
        pretrained_fallback: bool = True,
        threshold: float = 0.45,
    ) -> None:
        self.cfg = load_config()
        self.threshold = threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if use_mediapipe is None:
            self.use_mediapipe = os.getenv("VOXSYNC_USE_MEDIAPIPE", "1") != "0"
        else:
            self.use_mediapipe = use_mediapipe

        # 1. Modèle PyTorch (utilisé pour Grad-CAM et comme fallback d'inférence)
        self.model = MultimodalFusionModel(
            freeze_backbones=True,
            pretrained=pretrained_fallback,
        ).to(self.device).eval()

        self.weights_loaded = False
        if checkpoint_path.exists():
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.weights_loaded = True

        # 2. Session ONNX Runtime si le modèle exporté existe
        self.ort_session: ort.InferenceSession | None = None
        if onnx_path.exists():
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.ort_session = ort.InferenceSession(
                str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )

    @property
    def engine_name(self) -> str:
        if self.ort_session is not None:
            return "ONNX Runtime (CPU) + PyTorch Grad-CAM"
        return f"PyTorch ({self.device.type.upper()})"

    def _score_window(
        self,
        audio: torch.Tensor,
        face: torch.Tensor,
        mouth: torch.Tensor,
    ) -> tuple[float, float]:
        """Retourne `(prob_fake, latency_ms)` pour une fenêtre synchronisée de 2s."""
        t0 = time.perf_counter()
        if self.ort_session is not None:
            ort_inputs = {
                "audio": audio.unsqueeze(0).cpu().numpy().astype(np.float32),
                "face": face.unsqueeze(0).cpu().numpy().astype(np.float32),
                "mouth": mouth.unsqueeze(0).cpu().numpy().astype(np.float32),
            }
            prob = float(self.ort_session.run(None, ort_inputs)[0][0])
        else:
            with torch.no_grad():
                logits = self.model(
                    audio.unsqueeze(0).to(self.device),
                    face.unsqueeze(0).to(self.device),
                    mouth.unsqueeze(0).to(self.device),
                )
                prob = float(torch.sigmoid(logits).item())
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return prob, round(latency_ms, 2)

    def analyze_video(
        self,
        video_path: str | Path,
        include_xai: bool = True,
        xai_all_windows: bool = False,
    ) -> dict[str, Any]:
        """Analyse une vidéo MP4 et renvoie la timeline des probabilités + heatmaps Grad-CAM."""
        fps = int(self.cfg["data"]["video_fps"])
        sr = int(self.cfg["data"]["audio_sample_rate"])
        win_dur = float(self.cfg["data"]["window_duration_sec"])
        overlap = float(self.cfg["data"]["window_overlap_ratio"])
        face_size = int(self.cfg["data"]["face_crop_size"])
        mouth_size = int(self.cfg["data"]["mouth_crop_size"])

        loaded = load_mp4_audio_video(video_path, target_sample_rate=sr)
        with FaceROIExtractor(
            face_size=face_size,
            mouth_size=mouth_size,
            use_mediapipe=self.use_mediapipe,
        ) as roi_extractor:
            roi = roi_extractor.extract_sequence(loaded["video_tensor"])

        face_windows = slice_synchronized_windows(
            roi.face_crops, loaded["audio_tensor"], fps, sr, win_dur, overlap, pad_short=True
        )
        mouth_windows = slice_synchronized_windows(
            roi.mouth_crops, loaded["audio_tensor"], fps, sr, win_dur, overlap, pad_short=True
        )

        if not face_windows:
            raise ValueError("Vidéo trop courte (< 1,0 seconde) pour une analyse forensique fiable.")

        timeline: list[dict[str, Any]] = []
        latencies: list[float] = []

        for fw, mw in zip(face_windows, mouth_windows, strict=True):
            prob, lat_ms = self._score_window(fw.audio, fw.video, mw.video)
            latencies.append(lat_ms)
            timeline.append(
                {
                    "window_idx": fw.window_idx,
                    "start_sec": fw.start_sec,
                    "end_sec": fw.end_sec,
                    "probability": round(prob, 4),
                    "latency_ms": lat_ms,
                    "face_heatmap_b64": None,
                    "spectrogram_heatmap_b64": None,
                }
            )

        # Génération Grad-CAM (sur la fenêtre la plus suspecte par défaut, ou toutes)
        if include_xai and timeline:
            peak_idx = int(np.argmax([t["probability"] for t in timeline]))
            target_indices = list(range(len(timeline))) if xai_all_windows else [peak_idx]
            for idx in target_indices:
                fw, mw = face_windows[idx], mouth_windows[idx]
                xai = generate_multimodal_gradcam(
                    self.model,
                    fw.audio,
                    fw.video,
                    mw.video,
                    device=self.device,
                    sample_rate=sr,
                )
                timeline[idx]["face_heatmap_b64"] = xai.face_heatmap_b64
                timeline[idx]["spectrogram_heatmap_b64"] = xai.spectrogram_heatmap_b64

        probs = [t["probability"] for t in timeline]
        overall_prob = float(max(probs))
        mean_prob = float(np.mean(probs))
        verdict = "DEEPFAKE" if overall_prob >= self.threshold else "AUTHENTIC"

        return {
            "verdict": verdict,
            "overall_probability": round(overall_prob, 4),
            "mean_probability": round(mean_prob, 4),
            "decision_threshold": self.threshold,
            "duration_sec": round(float(loaded["video_duration_sec"]), 2),
            "num_windows": len(timeline),
            "face_detection_rate": round(float(roi.detection_rate), 3),
            "engine": self.engine_name,
            "avg_window_latency_ms": round(float(np.mean(latencies)), 2),
            "peak_window_idx": int(np.argmax(probs)),
            "timeline": timeline,
        }
