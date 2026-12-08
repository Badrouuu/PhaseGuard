"""Génère une vidéo MP4 synthétique (Audio 16 kHz + Vidéo 25 FPS) pour les tests.

Pourquoi ce script existe :
- Permet de tester tout le pipeline (lecture, découpe 2s, tenseurs, MLflow, pytest)
  sans attendre un dataset de 30 Go.
- Le signal audio (onde modulée) est synchronisé avec l'ouverture d'une "bouche"
  dessinée dans l'image, ce qui sert de fixture propre et reproductible.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from src.config import load_config


def generate_synthetic_mp4(
    output_path: str | Path,
    duration_sec: float = 4.0,
    fps: int = 25,
    sample_rate: int = 16000,
    width: int = 320,
    height: int = 240,
) -> Path:
    """Crée un fichier .mp4 H.264 + AAC avec audio et vidéo synchronisés."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    num_frames = int(round(duration_sec * fps))
    num_samples = int(round(duration_sec * sample_rate))

    # --- 1. Synthèse de la piste audio (mono, 16 kHz) ---
    # Onde sinusoïdale 440 Hz modulée en amplitude à 2 Hz (simule des syllabes)
    t = np.arange(num_samples, dtype=np.float32) / sample_rate
    envelope = 0.5 * (1.0 + np.sin(2.0 * np.pi * 2.0 * t))
    waveform = (0.4 * envelope * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    # --- 2. Encodage simultané Vidéo (H.264) + Audio (AAC) via PyAV ---
    with av.open(str(output_path), mode="w") as container:
        video_stream = container.add_stream("libx264", rate=fps)
        video_stream.width = width
        video_stream.height = height
        video_stream.pix_fmt = "yuv420p"

        audio_stream = container.add_stream("aac", rate=sample_rate)
        audio_stream.layout = "mono"

        # Écriture des frames vidéo (RGB directement, sans piège BGR)
        for i in range(num_frames):
            sec = i / fps
            # Enveloppe synchrone avec l'audio pour ouvrir/fermer la "bouche"
            mouth_open = int(4 + 18 * 0.5 * (1.0 + np.sin(2.0 * np.pi * 2.0 * sec)))

            frame_rgb = np.full((height, width, 3), (30, 34, 44), dtype=np.uint8)
            cx, cy = width // 2, height // 2

            # Visage stylisé (cercle beige + yeux + bouche animée)
            cv2.circle(frame_rgb, (cx, cy), 72, (220, 185, 155), -1)
            cv2.circle(frame_rgb, (cx - 24, cy - 18), 7, (40, 40, 45), -1)
            cv2.circle(frame_rgb, (cx + 24, cy - 18), 7, (40, 40, 45), -1)
            cv2.ellipse(frame_rgb, (cx, cy + 28), (24, mouth_open), 0, 0, 360, (165, 55, 65), -1)
            cv2.putText(
                frame_rgb,
                f"VoxSync Test t={sec:.2f}s",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )

            video_frame = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
            for packet in video_stream.encode(video_frame):
                container.mux(packet)

        # Flush encodeur vidéo
        for packet in video_stream.encode():
            container.mux(packet)

        # Écriture de la piste audio par paquets de 1024 échantillons
        chunk_size = 1024
        pts = 0
        for start in range(0, num_samples, chunk_size):
            chunk = waveform[start : start + chunk_size]
            if chunk.size == 0:
                break
            audio_frame = av.AudioFrame.from_ndarray(
                chunk.reshape(1, -1), format="fltp", layout="mono"
            )
            audio_frame.sample_rate = sample_rate
            audio_frame.pts = pts
            audio_frame.time_base = Fraction(1, sample_rate)
            pts += chunk.shape[0]
            for packet in audio_stream.encode(audio_frame):
                container.mux(packet)

        # Flush encodeur audio
        for packet in audio_stream.encode():
            container.mux(packet)

    return output_path


def main() -> None:
    cfg = load_config()
    default_out = Path(cfg["paths"]["synthetic_data_dir"]) / "sample_test.mp4"

    parser = argparse.ArgumentParser(description="Génère un MP4 synthétique de test.")
    parser.add_argument("--output", type=Path, default=default_out, help="Chemin du fichier MP4.")
    parser.add_argument("--duration", type=float, default=4.0, help="Durée en secondes.")
    args = parser.parse_args()

    out = generate_synthetic_mp4(
        output_path=args.output,
        duration_sec=args.duration,
        fps=cfg["data"]["video_fps"],
        sample_rate=cfg["data"]["audio_sample_rate"],
    )
    print(f"[OK] Vidéo synthétique générée : {out} ({out.stat().st_size / 1024:.1f} Ko)")


if __name__ == "__main__":
    main()
