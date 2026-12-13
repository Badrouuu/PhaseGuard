"""Tests unitaires pour le pipeline de dégradations (Jour 6)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.generate_sample_video import generate_synthetic_mp4
from src.data.video_io import load_mp4_audio_video
from src.evaluation.degradations import (
    add_calibrated_ambient_noise,
    degrade_compression,
    degrade_low_res,
    degrade_noise,
)


def test_calibrated_ambient_noise_matches_target_snr() -> None:
    t = np.arange(32000, dtype=np.float32) / 16000.0
    clean = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    noisy = add_calibrated_ambient_noise(clean, snr_db=10.0, seed=42)

    noise_only = noisy - clean
    measured_snr = 10.0 * np.log10(np.mean(clean ** 2) / (np.mean(noise_only ** 2) + 1e-12))
    assert abs(measured_snr - 10.0) < 0.3


def test_all_three_degradations_produce_valid_mp4(tmp_path: Path) -> None:
    src = tmp_path / "clean.mp4"
    generate_synthetic_mp4(src, duration_sec=2.0, fps=25, sample_rate=16000)

    comp = degrade_compression(src, tmp_path / "comp.mp4", crf=32, audio_bitrate="64k")
    noisy = degrade_noise(src, tmp_path / "noisy.mp4", snr_db=10.0, seed=42)
    lowres = degrade_low_res(src, tmp_path / "lowres.mp4", target_height=144)

    for p in (comp, noisy, lowres):
        assert p.exists() and p.stat().st_size > 1000
        loaded = load_mp4_audio_video(p, target_sample_rate=16000)
        assert loaded["video_tensor"].shape[0] >= 48
        assert loaded["audio_tensor"].shape[0] >= 30000
