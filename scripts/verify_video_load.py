"""Charge une vidéo .mp4 (Audio + Vidéo RGB) via PyAV et vérifie sa cohérence."""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import torch

from src.config import load_config
from src.data.video_io import load_mp4_audio_video


def main() -> None:
    cfg = load_config()
    default_video = Path(cfg["paths"]["synthetic_data_dir"]) / "sample_test.mp4"

    parser = argparse.ArgumentParser(description="Vérifie le chargement d'un fichier MP4.")
    parser.add_argument("--video", type=Path, default=default_video, help="Chemin vers le MP4.")
    parser.add_argument(
        "--log-mlflow",
        action="store_true",
        help="Enregistre un run de sanity-check dans MLflow.",
    )
    args = parser.parse_args()

    result = load_mp4_audio_video(
        args.video,
        target_sample_rate=cfg["data"]["audio_sample_rate"],
    )

    print("=== Vérification Vidéo + Audio (Jour 1) ===")
    print(f"Fichier        : {result['path']}")
    print(f"Vidéo (T,C,H,W): {tuple(result['video_tensor'].shape)} @ {result['fps']:.2f} FPS")
    print(f"Audio (N,)     : {tuple(result['audio_tensor'].shape)} @ {result['sample_rate']} Hz")
    print(f"Durée vidéo    : {result['video_duration_sec']:.3f} s")
    print(f"Durée audio    : {result['audio_duration_sec']:.3f} s")
    print(f"Delta A/V      : {abs(result['video_duration_sec'] - result['audio_duration_sec']):.3f} s")
    print(f"GPU CUDA prêt  : {torch.cuda.is_available()}")

    if args.log_mlflow:
        mlflow.set_tracking_uri(cfg["paths"]["mlflow_tracking_uri"])
        mlflow.set_experiment(cfg["paths"]["mlflow_experiment_name"])
        with mlflow.start_run(run_name="day1-sanity-check"):
            mlflow.log_params(
                {
                    "fps": result["fps"],
                    "sample_rate": result["sample_rate"],
                    "window_duration_sec": cfg["data"]["window_duration_sec"],
                    "cuda_available": torch.cuda.is_available(),
                }
            )
            mlflow.log_metrics(
                {
                    "num_video_frames": float(result["video_tensor"].shape[0]),
                    "num_audio_samples": float(result["audio_tensor"].shape[0]),
                    "av_duration_delta_sec": abs(
                        result["video_duration_sec"] - result["audio_duration_sec"]
                    ),
                }
            )
        print(f"[OK] Run 'day1-sanity-check' enregistré dans MLflow ({cfg['paths']['mlflow_tracking_uri']})")


if __name__ == "__main__":
    main()
