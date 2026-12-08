"""Tests unitaires pour l'extraction Visage (224x224) et Bouche (96x96) (Jour 2)."""

from __future__ import annotations

from pathlib import Path

import torch

from scripts.generate_sample_video import generate_synthetic_mp4
from scripts.verify_video_load import load_mp4_audio_video
from src.data.face_roi import FaceROIExtractor


def test_face_roi_extractor_with_mediapipe_produces_exact_shapes(tmp_path: Path) -> None:
    mp4_path = tmp_path / "roi_test.mp4"
    generate_synthetic_mp4(mp4_path, duration_sec=1.0, fps=25, sample_rate=16000)
    loaded = load_mp4_audio_video(mp4_path)

    with FaceROIExtractor(face_size=224, mouth_size=96, use_mediapipe=True) as extractor:
        res = extractor.extract_sequence(loaded["video_tensor"])

    assert res.face_crops.shape == (25, 3, 224, 224)
    assert res.mouth_crops.shape == (25, 3, 96, 96)
    assert 0.0 <= res.detection_rate <= 1.0
    assert res.face_crops.min() >= 0.0 and res.face_crops.max() <= 1.0
    assert res.mouth_crops.min() >= 0.0 and res.mouth_crops.max() <= 1.0


def test_face_roi_fallback_mode_is_fast_and_valid() -> None:
    dummy_video = torch.rand((10, 3, 240, 320), dtype=torch.float32)
    with FaceROIExtractor(face_size=224, mouth_size=96, use_mediapipe=False) as extractor:
        res = extractor.extract_sequence(dummy_video)

    assert res.face_crops.shape == (10, 3, 224, 224)
    assert res.mouth_crops.shape == (10, 3, 96, 96)
    assert res.detection_rate == 0.0
