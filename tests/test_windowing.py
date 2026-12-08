"""Tests unitaires pour le fenêtrage synchronisé Audio + Vidéo (Jour 2)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scripts.generate_sample_video import generate_synthetic_mp4
from scripts.verify_video_load import load_mp4_audio_video
from src.data.windowing import slice_synchronized_windows


def test_four_second_clip_produces_three_exact_windows() -> None:
    # 4.0s exact à 25 FPS (100 frames) et 16 kHz (+512 samples de padding AAC simulé)
    video = torch.zeros((100, 3, 96, 96), dtype=torch.float32)
    audio = torch.zeros((64512,), dtype=torch.float32)

    windows = slice_synchronized_windows(
        video=video,
        audio=audio,
        fps=25,
        sample_rate=16000,
        window_duration_sec=2.0,
        overlap_ratio=0.5,
    )

    assert len(windows) == 3
    assert [(w.start_sec, w.end_sec) for w in windows] == [(0.0, 2.0), (1.0, 3.0), (2.0, 4.0)]

    for w in windows:
        assert w.video.shape == (50, 3, 96, 96)
        assert w.audio.shape == (32000,)
        # Même durée exacte à la milliseconde près !
        assert (w.video.shape[0] / 25) == (w.audio.shape[0] / 16000) == 2.0


def test_short_video_gets_padded_to_exact_window_shape() -> None:
    # 1.4s -> 35 frames vidéo et 22 400 samples audio
    video = torch.ones((35, 3, 96, 96), dtype=torch.float32)
    audio = torch.ones((22400,), dtype=torch.float32)

    windows = slice_synchronized_windows(video, audio, pad_short=True, min_duration_sec=1.0)
    assert len(windows) == 1
    assert windows[0].video.shape == (50, 3, 96, 96)
    assert windows[0].audio.shape == (32000,)
    # Les samples ajoutés en fin d'audio doivent être du silence (0.0)
    assert float(windows[0].audio[22400:].abs().sum()) == 0.0


def test_real_synthetic_mp4_windowing_sync(tmp_path: Path) -> None:
    mp4_path = tmp_path / "sync_check.mp4"
    generate_synthetic_mp4(mp4_path, duration_sec=4.0, fps=25, sample_rate=16000)
    loaded = load_mp4_audio_video(mp4_path, target_sample_rate=16000)

    windows = slice_synchronized_windows(
        video=loaded["video_tensor"],
        audio=loaded["audio_tensor"],
        fps=25,
        sample_rate=16000,
        window_duration_sec=2.0,
        overlap_ratio=0.5,
    )

    assert len(windows) == 3
    for w in windows:
        assert w.video.shape[0] == 50
        assert w.audio.shape[0] == 32000


def test_invalid_overlap_raises() -> None:
    video = torch.zeros((50, 3, 32, 32))
    audio = torch.zeros((32000,))
    with pytest.raises(ValueError, match="overlap_ratio"):
        slice_synchronized_windows(video, audio, overlap_ratio=1.0)
