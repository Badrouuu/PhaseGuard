"""Split strict par identité de locuteur (Speaker-Disjoint) pour éviter tout Data Leakage.

Principe clé :
- On découpe TOUJOURS par `speaker_id` AVANT de découper les vidéos en fenêtres de 2s.
- Aucun visage ni aucune voix présents dans `train` ne doivent apparaître dans `val` ou `test`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

REQUIRED_COLUMNS = ("video_path", "speaker_id", "label")


def verify_no_speaker_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    speaker_col: str = "speaker_id",
) -> None:
    """Vérifie mathématiquement que les 3 splits n'ont AUCUN locuteur en commun."""
    train_ids = set(train_df[speaker_col].astype(str))
    val_ids = set(val_df[speaker_col].astype(str))
    test_ids = set(test_df[speaker_col].astype(str))

    overlap_train_val = train_ids & val_ids
    overlap_train_test = train_ids & test_ids
    overlap_val_test = val_ids & test_ids

    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise ValueError(
            "DATA LEAKAGE DÉTECTÉ entre les splits ! "
            f"train∩val={sorted(overlap_train_val)}, "
            f"train∩test={sorted(overlap_train_test)}, "
            f"val∩test={sorted(overlap_val_test)}"
        )


def create_speaker_disjoint_splits(
    manifest_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    speaker_col: str = "speaker_id",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Découpe un manifeste vidéo en (train, val, test) sans fuite de locuteur.

    Utilise `GroupShuffleSplit` de scikit-learn en deux passes :
    1) `train` vs `(val + test)`
    2) `val` vs `test`
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in manifest_df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans le manifeste : {missing}")

    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError(
            f"La somme des ratios doit valoir 1.0 (reçu {train_ratio + val_ratio + test_ratio:.4f})"
        )

    df = manifest_df.reset_index(drop=True).copy()
    n_speakers = df[speaker_col].nunique()
    if n_speakers < 3:
        raise ValueError(
            f"Il faut au moins 3 locuteurs distincts pour créer train/val/test (trouvé : {n_speakers})."
        )

    # Passe 1 : séparation train vs (val + test) par groupe de speaker_id
    temp_ratio = val_ratio + test_ratio
    gss_train = GroupShuffleSplit(n_splits=1, test_size=temp_ratio, random_state=seed)
    train_idx, temp_idx = next(gss_train.split(df, groups=df[speaker_col]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)

    # Passe 2 : séparation val vs test parmi les locuteurs restants
    relative_test_ratio = test_ratio / temp_ratio
    gss_val_test = GroupShuffleSplit(
        n_splits=1, test_size=relative_test_ratio, random_state=seed + 1
    )
    val_idx, test_idx = next(gss_val_test.split(temp_df, groups=temp_df[speaker_col]))

    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    # Double verrou : on vérifie systématiquement l'absence de fuite
    verify_no_speaker_leakage(train_df, val_df, test_df, speaker_col=speaker_col)

    return train_df, val_df, test_df


def save_split_manifests(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Sauvegarde `train.csv`, `val.csv` et `test.csv` dans `output_dir`."""
    verify_no_speaker_leakage(train_df, val_df, test_df)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "train": out_dir / "train.csv",
        "val": out_dir / "val.csv",
        "test": out_dir / "test.csv",
    }
    train_df.to_csv(paths["train"], index=False)
    val_df.to_csv(paths["val"], index=False)
    test_df.to_csv(paths["test"], index=False)
    return paths
