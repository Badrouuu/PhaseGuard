"""Tests de validation du Jour 1 (configuration, génération et lecture MP4 A/V)."""

from __future__ import annotations

from pathlib import Path

from scripts.generate_sample_video import generate_synthetic_mp4
from scripts.verify_video_load import load_mp4_audio_video
from src.config import load_config


def test_load_default_config() -> None:
    cfg = load_config()
    assert cfg["data"]["audio_sample_rate"] == 16000
    assert cfg["data"]["video_fps"] == 25
    assert cfg["data"]["window_duration_sec"] == 2.0
    assert abs(sum(cfg["data"]["splits"].values()) - 1.0) < 1e-6


def test_synthetic_mp4_roundtrip(tmp_path: Path) -> None:
    mp4_path = tmp_path / "unit_test.mp4"
    generate_synthetic_mp4(mp4_path, duration_sec=2.0, fps=25, sample_rate=16000)

    assert mp4_path.exists()
    data = load_mp4_audio_video(mp4_path, target_sample_rate=16000)

    # 2 secondes à 25 FPS = 50 frames RGB (T, C=3, H=240, W=320)
    assert data["video_tensor"].shape == (50, 3, 240, 320)
    assert data["video_tensor"].min() >= 0.0
    assert data["video_tensor"].max() <= 1.0

    # L'encodeur AAC ajoute parfois quelques millisecondes de padding : on tolère < 0.1s
    assert abs(data["video_duration_sec"] - 2.0) < 0.05
    assert abs(data["audio_duration_sec"] - 2.0) < 0.10
