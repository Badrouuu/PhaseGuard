"""Test d'intégration complet du Jour 2 (anti-data leakage + intégrité des tenseurs)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from scripts.generate_synthetic_dataset import generate_synthetic_dataset
from src.config import load_config
from src.data.preprocess import preprocess_dataset
from src.data.splits import verify_no_speaker_leakage


def test_end_to_end_preprocessing_and_tensor_integrity(tmp_path: Path) -> None:
    cfg = load_config()
    raw_dir = tmp_path / "raw_synth"
    processed_dir = tmp_path / "processed"

    # 4 locuteurs * 4 vidéos = 16 vidéos de 3s -> 2 fenêtres par vidéo = 32 tenseurs .pt
    manifest_raw = generate_synthetic_dataset(
        output_dir=raw_dir,
        num_speakers=4,
        duration_sec=3.0,
        fps=25,
        sample_rate=16000,
        seed=42,
    )

    split_paths = preprocess_dataset(
        raw_manifest_path=manifest_raw,
        output_dir=processed_dir,
        cfg=cfg,
        use_mediapipe=False,  # Rapide en test unitaire (MediaPipe déjà testé dans test_face_roi.py)
    )

    train_df = pd.read_csv(split_paths["train"])
    val_df = pd.read_csv(split_paths["val"])
    test_df = pd.read_csv(split_paths["test"])

    # 1. Zéro fuite de locuteur entre train / val / test
    verify_no_speaker_leakage(train_df, val_df, test_df)
    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0

    # 2. Vérification des tenseurs sauvegardés sur disque (formes + durées identiques)
    for df in (train_df, val_df, test_df):
        sample_path = Path(df.iloc[0]["tensor_path"])
        assert sample_path.exists()
        sample = torch.load(sample_path, weights_only=True)

        assert sample["face"].shape == (50, 3, 224, 224)
        assert sample["face"].dtype == torch.uint8
        assert sample["mouth"].shape == (50, 3, 96, 96)
        assert sample["mouth"].dtype == torch.uint8
        assert sample["audio"].shape == (32000,)
        assert sample["audio"].dtype == torch.float32

        # Même durée exacte (2.000 s) entre vidéo et audio
        video_dur = sample["face"].shape[0] / sample["fps"]
        audio_dur = sample["audio"].shape[0] / sample["sample_rate"]
        assert video_dur == audio_dur == 2.0
