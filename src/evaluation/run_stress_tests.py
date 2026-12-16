"""Exécution complète de la Matrice d'Ablation & Stress-Tests (Jour 6).

Évalue les 3 modèles (Baseline A Audio, Baseline B Vidéo, Modèle C Fusion) sur 4 scénarios :
  1. Clean (données brutes du split test)
  2. Compression Réseau Social (H.264 CRF 32 + AAC 64 kbps)
  3. Environnement Bruité (SNR = 10 dB)
  4. Basse Résolution (144p -> upscale)

Sauvegarde les résultats complets + prédictions détaillées dans `docs/benchmark_results.json`
et enregistre la matrice dans MLflow.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.data.dataset import VoxSyncDataset
from src.data.face_roi import FaceROIExtractor
from src.data.video_io import load_mp4_audio_video
from src.data.windowing import slice_synchronized_windows
from src.evaluation.degradations import (
    degrade_compression,
    degrade_low_res,
    degrade_noise,
)
from src.models.audio_baseline import AudioBaselineModel
from src.models.fusion_model import MultimodalFusionModel
from src.models.video_baseline import VideoBaselineModel
from src.training.metrics import compute_binary_metrics


def build_degraded_test_manifests(
    clean_test_csv: Path,
    stress_root: Path,
    cfg: dict[str, Any],
    use_mediapipe: bool = False,
) -> dict[str, Path]:
    """Génère les 3 jeux de test dégradés (uniquement sur les vidéos du split TEST)."""
    clean_df = pd.read_csv(clean_test_csv)
    unique_videos = clean_df[["video_path", "speaker_id", "label", "category"]].drop_duplicates()
    allowed_windows_by_video = (
        clean_df.groupby("video_path")["window_idx"].apply(set).to_dict()
    )

    fps = int(cfg["data"]["video_fps"])
    sample_rate = int(cfg["data"]["audio_sample_rate"])
    win_dur = float(cfg["data"]["window_duration_sec"])
    overlap = float(cfg["data"]["window_overlap_ratio"])
    face_size = int(cfg["data"]["face_crop_size"])
    mouth_size = int(cfg["data"]["mouth_crop_size"])
    seed = int(cfg["project"]["seed"])

    scenarios: dict[str, Any] = {
        "compression": lambda src, dst: degrade_compression(
            src,
            dst,
            crf=int(cfg["stress_tests"]["compression"]["crf"]),
            audio_bitrate=str(cfg["stress_tests"]["compression"]["audio_bitrate"]),
        ),
        "noise_10db": lambda src, dst: degrade_noise(
            src,
            dst,
            snr_db=float(cfg["stress_tests"]["noise"]["snr_db"]),
            seed=seed,
        ),
        "low_res_144p": lambda src, dst: degrade_low_res(
            src,
            dst,
            target_height=int(cfg["stress_tests"]["low_res"]["target_height"]),
        ),
    }

    manifests: dict[str, Path] = {"clean": clean_test_csv}

    with FaceROIExtractor(
        face_size=face_size, mouth_size=mouth_size, use_mediapipe=use_mediapipe
    ) as roi_extractor:
        for sc_name, degrade_fn in scenarios.items():
            sc_dir = stress_root / sc_name
            vids_dir = sc_dir / "videos"
            tensors_dir = sc_dir / "tensors"
            vids_dir.mkdir(parents=True, exist_ok=True)
            tensors_dir.mkdir(parents=True, exist_ok=True)

            rows: list[dict[str, Any]] = []
            print(f"[Stress-Test] Génération du scénario '{sc_name}' ({len(unique_videos)} vidéos)...", flush=True)
            for row in unique_videos.itertuples(index=False):
                src_mp4 = Path(str(row.video_path))
                deg_mp4 = vids_dir / f"{src_mp4.stem}_{sc_name}.mp4"
                degrade_fn(src_mp4, deg_mp4)

                loaded = load_mp4_audio_video(deg_mp4, target_sample_rate=sample_rate)
                roi = roi_extractor.extract_sequence(loaded["video_tensor"])

                f_wins = slice_synchronized_windows(
                    roi.face_crops, loaded["audio_tensor"], fps, sample_rate, win_dur, overlap
                )
                m_wins = slice_synchronized_windows(
                    roi.mouth_crops, loaded["audio_tensor"], fps, sample_rate, win_dur, overlap
                )

                allowed_indices = allowed_windows_by_video.get(str(row.video_path))
                for fw, mw in zip(f_wins, m_wins, strict=True):
                    if allowed_indices is not None and fw.window_idx not in allowed_indices:
                        continue
                    t_path = tensors_dir / f"{src_mp4.stem}_win{fw.window_idx:03d}.pt"
                    torch.save(
                        {
                            "face": (fw.video * 255.0).round().byte(),
                            "mouth": (mw.video * 255.0).round().byte(),
                            "audio": fw.audio.float(),
                            "label": int(row.label),
                            "speaker_id": str(row.speaker_id),
                            "category": str(row.category),
                            "fps": fps,
                            "sample_rate": sample_rate,
                            "start_sec": fw.start_sec,
                            "end_sec": fw.end_sec,
                        },
                        t_path,
                    )
                    rows.append(
                        {
                            "tensor_path": t_path.as_posix(),
                            "video_path": deg_mp4.as_posix(),
                            "speaker_id": str(row.speaker_id),
                            "label": int(row.label),
                            "category": str(row.category),
                            "window_idx": fw.window_idx,
                            "start_sec": fw.start_sec,
                            "end_sec": fw.end_sec,
                        }
                    )

            csv_path = sc_dir / "test.csv"
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            manifests[sc_name] = csv_path

    return manifests


@torch.no_grad()
def predict_dataset(
    model: torch.nn.Module,
    mode: str,
    manifest_csv: Path,
    device: torch.device,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Exécute l'inférence et renvoie métriques + prédictions individuelles (pour Jour 7)."""
    ds = VoxSyncDataset(
        manifest_csv,
        load_audio=(mode in ("audio", "fusion")),
        load_video=(mode in ("video", "fusion")),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()

    records: list[dict[str, Any]] = []
    y_true: list[int] = []
    y_prob: list[float] = []

    for batch in loader:
        if mode == "audio":
            logits = model(batch["audio"].to(device))
        elif mode == "video":
            logits = model(batch["face"].to(device), batch["mouth"].to(device))
        elif mode == "fusion":
            logits = model(
                batch["audio"].to(device),
                batch["face"].to(device),
                batch["mouth"].to(device),
            )
        else:
            raise ValueError(f"Mode inconnu : {mode}")

        probs = torch.sigmoid(logits).detach().cpu().tolist()
        labels = [int(v) for v in batch["label"].tolist()]

        for i, (yt, yp) in enumerate(zip(labels, probs, strict=True)):
            y_true.append(yt)
            y_prob.append(float(yp))
            records.append(
                {
                    "tensor_path": str(batch["tensor_path"][i]),
                    "speaker_id": str(batch["speaker_id"][i]),
                    "category": str(batch["category"][i]),
                    "y_true": yt,
                    "y_prob": round(float(yp), 6),
                }
            )

    metrics = compute_binary_metrics(y_true, y_prob)
    return {"metrics": metrics, "predictions": records}


def run_all_stress_tests(
    cfg: dict[str, Any],
    output_json: Path = Path("docs/benchmark_results.json"),
    use_mediapipe: bool = False,
) -> dict[str, Any]:
    """Construit les 3 jeux dégradés et évalue Audio, Vidéo et Fusion sur les 4 scénarios."""
    processed_dir = Path(cfg["paths"]["processed_data_dir"])
    clean_test_csv = processed_dir / "test.csv"
    stress_root = processed_dir / "stress_tests"

    manifests = build_degraded_test_manifests(
        clean_test_csv=clean_test_csv,
        stress_root=stress_root,
        cfg=cfg,
        use_mediapipe=use_mediapipe,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Évaluation des 3 modèles sur {device} ...", flush=True)

    # Chargement des 3 meilleurs checkpoints
    audio_model = AudioBaselineModel(freeze_backbone=True, pretrained=True).to(device)
    audio_ckpt = torch.load("checkpoints/best_audio_baseline.pt", map_location=device, weights_only=True)
    audio_model.load_state_dict(audio_ckpt["model_state_dict"])

    video_model = VideoBaselineModel(freeze_backbone=True, pretrained=True).to(device)
    video_ckpt = torch.load("checkpoints/best_video_baseline.pt", map_location=device, weights_only=True)
    video_model.load_state_dict(video_ckpt["model_state_dict"])

    fusion_model = MultimodalFusionModel(freeze_backbones=True, pretrained=True).to(device)
    fusion_ckpt = torch.load("checkpoints/best_fusion_model.pt", map_location=device, weights_only=True)
    fusion_model.load_state_dict(fusion_ckpt["model_state_dict"])

    models = [
        ("baseline_a_audio", "Baseline A : Audio seul", "audio", audio_model),
        ("baseline_b_video", "Baseline B : Vidéo seule", "video", video_model),
        ("model_c_fusion", "Modèle C : Fusion Bimodale", "fusion", fusion_model),
    ]

    results: dict[str, Any] = {"scenarios": list(manifests.keys()), "models": {}}

    mlflow.set_tracking_uri(cfg["paths"]["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["paths"]["mlflow_experiment_name"])

    with mlflow.start_run(run_name="day6-stress-test-ablation-matrix"):
        for model_key, display_name, mode, net in models:
            results["models"][model_key] = {"name": display_name, "scenarios": {}}
            for sc_name, csv_path in manifests.items():
                eval_out = predict_dataset(net, mode, csv_path, device=device, batch_size=8)
                results["models"][model_key]["scenarios"][sc_name] = eval_out

                m = eval_out["metrics"]
                mlflow.log_metrics(
                    {
                        f"{model_key}_{sc_name}_auc": m["auc_roc"],
                        f"{model_key}_{sc_name}_eer": m["eer"],
                    }
                )
                print(
                    f"  {display_name:<28} | {sc_name:<14} | "
                    f"EER={m['eer'] * 100:5.2f}% | AUC={m['auc_roc']:.4f}",
                    flush=True,
                )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Résultats complets sauvegardés dans : {output_json}", flush=True)
    return results


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Lance la matrice de Stress-Tests (Jour 6).")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("docs/benchmark_results.json"),
        help="Chemin du fichier JSON de sortie.",
    )
    parser.add_argument(
        "--use-mediapipe",
        action="store_true",
        help="Active MediaPipe (recommandé sur vraies vidéos FakeAVCeleb).",
    )
    args = parser.parse_args()
    run_all_stress_tests(cfg=cfg, output_json=args.output_json, use_mediapipe=args.use_mediapipe)


if __name__ == "__main__":
    main()
