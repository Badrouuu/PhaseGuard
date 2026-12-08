"""Tests unitaires anti-Data Leakage pour les splits Speaker-Disjoint (Jour 2)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.splits import create_speaker_disjoint_splits, verify_no_speaker_leakage


def _make_mock_manifest(num_speakers: int = 20, videos_per_speaker: int = 4) -> pd.DataFrame:
    rows = []
    for spk in range(num_speakers):
        for vid in range(videos_per_speaker):
            rows.append(
                {
                    "video_path": f"data/raw/spk_{spk:03d}_vid_{vid}.mp4",
                    "speaker_id": f"spk_{spk:03d}",
                    "label": vid % 2,  # 0 = Real, 1 = Fake
                }
            )
    return pd.DataFrame(rows)


def test_speaker_disjoint_split_has_zero_overlap() -> None:
    df = _make_mock_manifest(num_speakers=20, videos_per_speaker=4)
    train_df, val_df, test_df = create_speaker_disjoint_splits(df, seed=42)

    # Aucune vidéo perdue
    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0

    # Vérification stricte anti-fuite d'identité
    train_ids = set(train_df["speaker_id"])
    val_ids = set(val_df["speaker_id"])
    test_ids = set(test_df["speaker_id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_verify_no_speaker_leakage_catches_leaking_speaker() -> None:
    train_df = pd.DataFrame([{"video_path": "a.mp4", "speaker_id": "id001", "label": 0}])
    val_df = pd.DataFrame([{"video_path": "b.mp4", "speaker_id": "id002", "label": 1}])
    # Même locuteur id001 présent dans train ET dans test -> doit lever ValueError !
    test_df = pd.DataFrame([{"video_path": "c.mp4", "speaker_id": "id001", "label": 1}])

    with pytest.raises(ValueError, match="DATA LEAKAGE"):
        verify_no_speaker_leakage(train_df, val_df, test_df)


def test_split_is_deterministic_with_same_seed() -> None:
    df = _make_mock_manifest(num_speakers=15, videos_per_speaker=3)
    tr1, va1, te1 = create_speaker_disjoint_splits(df, seed=42)
    tr2, va2, te2 = create_speaker_disjoint_splits(df, seed=42)

    assert tr1["video_path"].tolist() == tr2["video_path"].tolist()
    assert va1["video_path"].tolist() == va2["video_path"].tolist()
    assert te1["video_path"].tolist() == te2["video_path"].tolist()
