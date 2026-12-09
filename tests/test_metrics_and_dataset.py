"""Tests unitaires pour les métriques (AUC, EER) et le Dataset PyTorch (Jour 3)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch

from src.data.dataset import VoxSyncDataset
from src.training.metrics import compute_binary_metrics


def test_metrics_perfect_separation() -> None:
    y_true = [0, 0, 0, 1, 1, 1]
    y_probs = [0.05, 0.12, 0.20, 0.80, 0.91, 0.98]

    metrics = compute_binary_metrics(y_true, y_probs)
    assert metrics["auc_roc"] == pytest.approx(1.0)
    assert metrics["eer"] == pytest.approx(0.0)
    assert metrics["accuracy"] == pytest.approx(1.0)


def test_metrics_inverted_predictions() -> None:
    y_true = [0, 0, 1, 1]
    y_probs = [0.9, 0.8, 0.2, 0.1]

    metrics = compute_binary_metrics(y_true, y_probs)
    assert metrics["auc_roc"] == pytest.approx(0.0)
    assert metrics["eer"] == pytest.approx(1.0)


def test_metrics_partial_overlap() -> None:
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    y_probs = [0.1, 0.2, 0.4, 0.7, 0.3, 0.6, 0.8, 0.9]

    metrics = compute_binary_metrics(y_true, y_probs)
    assert 0.5 < metrics["auc_roc"] < 1.0
    assert 0.0 < metrics["eer"] < 0.5


def test_voxsync_dataset_audio_only_and_multimodal(tmp_path: Path) -> None:
    pt_path = tmp_path / "win000.pt"
    torch.save(
        {
            "face": torch.randint(0, 256, (50, 3, 224, 224), dtype=torch.uint8),
            "mouth": torch.randint(0, 256, (50, 3, 96, 96), dtype=torch.uint8),
            "audio": torch.randn((32000,), dtype=torch.float32),
            "label": 1,
            "speaker_id": "spk_001",
            "category": "RealVideo-FakeAudio",
            "fps": 25,
            "sample_rate": 16000,
        },
        pt_path,
    )
    csv_path = tmp_path / "train.csv"
    pd.DataFrame([{"tensor_path": str(pt_path), "speaker_id": "spk_001", "label": 1}]).to_csv(
        csv_path, index=False
    )

    # Mode Audio seul (rapide pour Jour 3)
    ds_audio = VoxSyncDataset(csv_path, load_audio=True, load_video=False)
    sample_a = ds_audio[0]
    assert "audio" in sample_a and "face" not in sample_a
    assert sample_a["audio"].shape == (32000,)
    assert float(sample_a["label"]) == 1.0

    # Mode Multimodal complet (Jour 5)
    ds_mm = VoxSyncDataset(csv_path, load_audio=True, load_video=True)
    sample_m = ds_mm[0]
    assert sample_m["face"].shape == (50, 3, 224, 224)
    assert sample_m["face"].dtype == torch.float32
    assert sample_m["face"].min() >= 0.0 and sample_m["face"].max() <= 1.0
    assert sample_m["mouth"].shape == (50, 3, 96, 96)
