"""Pipeline unifié de prétraitement Jour 2 (compatible dataset synthétique & FakeAVCeleb).

Étapes exécutées dans l'ordre strict anti-Data Leakage :
1. Lecture du manifeste brut (`video_path`, `speaker_id`, `label`, `category`).
2. Split strict par locuteur (`train`, `val`, `test`) AVANT toute découpe en fenêtres.
3. Pour chaque vidéo :
   - Décodage Audio (16 kHz mono) + Vidéo RGB (25 FPS) via PyAV.
   - Extraction des ROI Visage (224x224) et Bouche (96x96) via MediaPipe FaceLandmarker.
   - Découpage synchronisé en fenêtres exactes de 2,0s (50 frames & 32 000 samples).
   - Sauvegarde optimisée sur disque (images en `uint8` -> 4x plus léger et rapide à lire).
4. Écriture des manifestes finaux `train.csv`, `val.csv`, `test.csv` + vérification anti-leakage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from tqdm import tqdm

from src.config import load_config
from src.data.face_roi import FaceROIExtractor
from src.data.splits import (
    create_speaker_disjoint_splits,
    save_split_manifests,
    verify_no_speaker_leakage,
)
from src.data.video_io import load_mp4_audio_video
from src.data.windowing import slice_synchronized_windows


def _window_overlap_with_periods(
    start_sec: float, end_sec: float, periods: list[list[float]]
) -> float:
    """Calcule la durée totale (en s) de chevauchement entre [start_sec, end_sec] et `fake_periods`."""
    total = 0.0
    for p_start, p_end in periods:
        ov = max(0.0, min(end_sec, float(p_end)) - max(start_sec, float(p_start)))
        total += ov
    return total


def preprocess_dataset(
    raw_manifest_path: str | Path,
    output_dir: str | Path,
    cfg: dict[str, Any],
    use_mediapipe: bool = True,
    max_windows_per_video: int | None = None,
) -> dict[str, Path]:
    """Exécute le pipeline complet et sauvegarde les tenseurs `.pt` + CSV finaux."""
    raw_df = pd.read_csv(raw_manifest_path)
    if "category" not in raw_df.columns:
        raw_df["category"] = raw_df["label"].map({0: "Real", 1: "Fake"}).fillna("Unknown")

    splits_cfg = cfg["data"]["splits"]
    train_raw, val_raw, test_raw = create_speaker_disjoint_splits(
        raw_df,
        train_ratio=splits_cfg["train"],
        val_ratio=splits_cfg["val"],
        test_ratio=splits_cfg["test"],
        seed=cfg["project"]["seed"],
    )

    out_dir = Path(output_dir)
    tensors_root = out_dir / "tensors"
    tensors_root.mkdir(parents=True, exist_ok=True)

    fps = int(cfg["data"]["video_fps"])
    sample_rate = int(cfg["data"]["audio_sample_rate"])
    win_dur = float(cfg["data"]["window_duration_sec"])
    overlap = float(cfg["data"]["window_overlap_ratio"])
    face_size = int(cfg["data"]["face_crop_size"])
    mouth_size = int(cfg["data"]["mouth_crop_size"])

    split_tables: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    with FaceROIExtractor(
        face_size=face_size,
        mouth_size=mouth_size,
        use_mediapipe=use_mediapipe,
    ) as roi_extractor:
        for split_name, split_df in (("train", train_raw), ("val", val_raw), ("test", test_raw)):
            split_tensor_dir = tensors_root / split_name
            split_tensor_dir.mkdir(parents=True, exist_ok=True)

            iterator = tqdm(
                split_df.itertuples(index=False),
                total=len(split_df),
                desc=f"Prétraitement [{split_name}]",
            )
            for row in iterator:
                video_path = Path(str(row.video_path))
                loaded = load_mp4_audio_video(video_path, target_sample_rate=sample_rate)

                # Extraction des crops visage (224x224) et bouche (96x96)
                roi = roi_extractor.extract_sequence(loaded["video_tensor"])

                # Découpage synchronisé en fenêtres exactes de 2.0s sur visage & bouche
                face_windows = slice_synchronized_windows(
                    video=roi.face_crops,
                    audio=loaded["audio_tensor"],
                    fps=fps,
                    sample_rate=sample_rate,
                    window_duration_sec=win_dur,
                    overlap_ratio=overlap,
                )
                mouth_windows = slice_synchronized_windows(
                    video=roi.mouth_crops,
                    audio=loaded["audio_tensor"],
                    fps=fps,
                    sample_rate=sample_rate,
                    window_duration_sec=win_dur,
                    overlap_ratio=overlap,
                )

                raw_fp = getattr(row, "fake_periods", None)
                fake_periods: list[list[float]] | None = None
                if isinstance(raw_fp, str) and raw_fp.strip():
                    fake_periods = json.loads(raw_fp)

                paired = list(zip(face_windows, mouth_windows, strict=True))
                # Si le dataset fournit `fake_periods` (LAV-DF), on sélectionne en priorité
                # les fenêtres contenant réellement le passage truqué (évite le bruit d'étiquetage !)
                if max_windows_per_video is not None and len(paired) > max_windows_per_video:
                    if fake_periods:
                        paired.sort(
                            key=lambda pair: _window_overlap_with_periods(
                                pair[0].start_sec, pair[0].end_sec, fake_periods
                            ),
                            reverse=True,
                        )
                        paired = paired[:max_windows_per_video]
                    else:
                        step = max(1, len(paired) // max_windows_per_video)
                        paired = paired[::step][:max_windows_per_video]

                for fw, mw in paired:
                    if fake_periods is not None and int(row.label) == 1:
                        ov = _window_overlap_with_periods(fw.start_sec, fw.end_sec, fake_periods)
                        # On ignore les fenêtres d'une vidéo fake qui ne touchent pas le segment falsifié
                        if ov < 0.20:
                            continue
                        win_label = 1
                    else:
                        win_label = int(row.label)

                    tensor_file = split_tensor_dir / f"{video_path.stem}_win{fw.window_idx:03d}.pt"

                    # Stockage en uint8 (0..255) -> 4x moins d'espace disque & lecture SSD plus rapide
                    payload = {
                        "face": (fw.video * 255.0).round().byte(),      # (50, 3, 224, 224) uint8
                        "mouth": (mw.video * 255.0).round().byte(),     # (50, 3, 96, 96)   uint8
                        "audio": fw.audio.float(),                      # (32000,)          float32
                        "label": win_label,
                        "speaker_id": str(row.speaker_id),
                        "category": str(row.category),
                        "fps": fps,
                        "sample_rate": sample_rate,
                        "start_sec": fw.start_sec,
                        "end_sec": fw.end_sec,
                    }
                    torch.save(payload, tensor_file)

                    split_tables[split_name].append(
                        {
                            "tensor_path": tensor_file.as_posix(),
                            "video_path": video_path.as_posix(),
                            "speaker_id": str(row.speaker_id),
                            "label": win_label,
                            "category": str(row.category),
                            "window_idx": fw.window_idx,
                            "start_sec": fw.start_sec,
                            "end_sec": fw.end_sec,
                            "face_detection_rate": round(roi.detection_rate, 3),
                        }
                    )

    train_out = pd.DataFrame(split_tables["train"])
    val_out = pd.DataFrame(split_tables["val"])
    test_out = pd.DataFrame(split_tables["test"])

    # Ultime garde-fou anti-data leakage sur les manifestes finaux de fenêtres
    verify_no_speaker_leakage(train_out, val_out, test_out)
    return save_split_manifests(train_out, val_out, test_out, out_dir)


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Lance le prétraitement synchronisé Jour 2.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(cfg["paths"]["synthetic_data_dir"]) / "manifest_raw.csv",
        help="Chemin du manifeste brut CSV (synthétique ou FakeAVCeleb).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(cfg["paths"]["processed_data_dir"]),
        help="Dossier de sortie des tenseurs et CSV (train/val/test).",
    )
    parser.add_argument(
        "--no-mediapipe",
        action="store_true",
        help="Désactive MediaPipe (fallback rapide centré, utile sur vidéos synthétiques).",
    )
    parser.add_argument(
        "--max-windows-per-video",
        type=int,
        default=None,
        help="Limite le nombre de fenêtres extraites par vidéo (priorise `fake_periods` si présent).",
    )
    args = parser.parse_args()

    paths = preprocess_dataset(
        raw_manifest_path=args.manifest,
        output_dir=args.output_dir,
        cfg=cfg,
        use_mediapipe=not args.no_mediapipe,
        max_windows_per_video=args.max_windows_per_video,
    )
    print("\n=== Prétraitement Jour 2 terminé ===")
    for name, p in paths.items():
        df = pd.read_csv(p)
        print(
            f"  {name:<5} : {len(df):>3} fenêtres de 2s | "
            f"{df['speaker_id'].nunique():>2} locuteurs | {p}"
        )


if __name__ == "__main__":
    main()
