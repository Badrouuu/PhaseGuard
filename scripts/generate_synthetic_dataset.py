"""Génère un mini-dataset synthétique multimodal imitant les 4 catégories de FakeAVCeleb.

Pour chaque locuteur (identité visuelle + hauteur de voix uniques) :
  1. RealVideo-RealAudio (label=0) : bouche synchro avec la voix, signal propre.
  2. RealVideo-FakeAudio (label=1) : artefact vocodeur haute fréquence dans l'audio.
  3. FakeVideo-RealAudio (label=1) : décalage labial (lip-sync lag) + couture faciale.
  4. FakeVideo-FakeAudio (label=1) : manipulation hybride (audio + vidéo).

Cela permet de valider de bout en bout le pipeline Jour 2 -> Jour 10 localement
avant de brancher le vrai dataset FakeAVCeleb (qui suit exactement le même format).
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

from src.config import load_config

CATEGORIES = (
    ("RealVideo-RealAudio", 0, False, False),
    ("RealVideo-FakeAudio", 1, False, True),
    ("FakeVideo-RealAudio", 1, True, False),
    ("FakeVideo-FakeAudio", 1, True, True),
)


def _create_speaker_clip(
    output_path: Path,
    speaker_rng: np.random.Generator,
    fake_video: bool,
    fake_audio: bool,
    duration_sec: float = 3.0,
    fps: int = 25,
    sample_rate: int = 16000,
    width: int = 256,
    height: int = 256,
) -> None:
    """Crée un clip MP4 pour un locuteur donné avec ou sans artefacts contrôlés."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    num_frames = int(round(duration_sec * fps))
    num_samples = int(round(duration_sec * sample_rate))

    # Caractéristiques biométriques propres au locuteur (couleur, pitch, rythme)
    bg_color = tuple(int(c) for c in speaker_rng.integers(25, 70, size=3))
    skin_color = tuple(int(c) for c in speaker_rng.integers(155, 225, size=3))
    base_pitch_hz = float(speaker_rng.uniform(140.0, 290.0))
    syllable_rate_hz = float(speaker_rng.uniform(1.8, 3.2))
    phase_offset = float(speaker_rng.uniform(0.0, 2.0 * np.pi))

    # --- 1. Signal Audio (16 kHz mono) ---
    t = np.arange(num_samples, dtype=np.float32) / sample_rate
    audio_env = 0.5 * (1.0 + np.sin(2.0 * np.pi * syllable_rate_hz * t + phase_offset))
    # Voix synthétique harmonique (fondamentale + 2 harmoniques)
    voice = (
        0.55 * np.sin(2.0 * np.pi * base_pitch_hz * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * base_pitch_hz * t)
        + 0.12 * np.sin(2.0 * np.pi * 3.0 * base_pitch_hz * t)
    )
    waveform = (0.35 * audio_env * voice).astype(np.float32)

    if fake_audio:
        # Simule des artefacts haute fréquence typiques des vocodeurs neuronaux (5–7 kHz)
        shimmer = 0.09 * np.sin(2.0 * np.pi * 5800.0 * t) * np.sin(2.0 * np.pi * 35.0 * t)
        waveform = np.clip(waveform + shimmer.astype(np.float32), -0.95, 0.95)

    # --- 2. Encodage Vidéo + Audio ---
    # Si fake_video -> décalage micro-temporel des lèvres (+0.28s) + couture autour du visage
    lip_lag_sec = 0.28 if fake_video else 0.0

    with av.open(str(output_path), mode="w") as container:
        v_stream = container.add_stream("libx264", rate=fps)
        v_stream.width = width
        v_stream.height = height
        v_stream.pix_fmt = "yuv420p"

        a_stream = container.add_stream("aac", rate=sample_rate)
        a_stream.layout = "mono"

        cx, cy = width // 2, height // 2
        for i in range(num_frames):
            sec = i / fps
            env_val = 0.5 * (1.0 + np.sin(2.0 * np.pi * syllable_rate_hz * (sec - lip_lag_sec) + phase_offset))
            mouth_open = int(4 + 16 * env_val)

            frame_rgb = np.full((height, width, 3), bg_color, dtype=np.uint8)
            cv2.circle(frame_rgb, (cx, cy), 68, skin_color, -1)
            cv2.circle(frame_rgb, (cx - 22, cy - 16), 6, (35, 35, 40), -1)
            cv2.circle(frame_rgb, (cx + 22, cy - 16), 6, (35, 35, 40), -1)
            cv2.ellipse(frame_rgb, (cx, cy + 24), (22, mouth_open), 0, 0, 360, (160, 55, 65), -1)

            if fake_video:
                # Simule un artefact spatial subtil (bordure/couture + flou local bouche)
                cv2.ellipse(frame_rgb, (cx, cy + 24), (28, mouth_open + 6), 0, 0, 360, (190, 145, 135), 2)
                roi = frame_rgb[cy + 2 : cy + 48, cx - 32 : cx + 32]
                frame_rgb[cy + 2 : cy + 48, cx - 32 : cx + 32] = cv2.GaussianBlur(roi, (5, 5), 0)

            v_frame = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
            for packet in v_stream.encode(v_frame):
                container.mux(packet)

        for packet in v_stream.encode():
            container.mux(packet)

        chunk_size = 1024
        pts = 0
        for start in range(0, num_samples, chunk_size):
            chunk = waveform[start : start + chunk_size]
            if chunk.size == 0:
                break
            a_frame = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="fltp", layout="mono")
            a_frame.sample_rate = sample_rate
            a_frame.pts = pts
            a_frame.time_base = Fraction(1, sample_rate)
            pts += chunk.shape[0]
            for packet in a_stream.encode(a_frame):
                container.mux(packet)

        for packet in a_stream.encode():
            container.mux(packet)


def generate_synthetic_dataset(
    output_dir: str | Path,
    num_speakers: int = 12,
    duration_sec: float = 3.0,
    fps: int = 25,
    sample_rate: int = 16000,
    seed: int = 42,
) -> Path:
    """Génère `num_speakers * 4` vidéos MP4 et retourne le chemin vers `manifest_raw.csv`."""
    out_dir = Path(output_dir)
    videos_dir = out_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for spk_idx in range(num_speakers):
        speaker_id = f"spk_{spk_idx:03d}"
        for cat_idx, (category, label, fake_v, fake_a) in enumerate(CATEGORIES):
            # Même RNG de base par locuteur pour préserver son identité entre ses 4 vidéos
            spk_rng = np.random.default_rng(seed * 1000 + spk_idx)
            clip_name = f"{speaker_id}_{category}.mp4"
            clip_path = videos_dir / clip_name

            _create_speaker_clip(
                output_path=clip_path,
                speaker_rng=spk_rng,
                fake_video=fake_v,
                fake_audio=fake_a,
                duration_sec=duration_sec,
                fps=fps,
                sample_rate=sample_rate,
            )
            rows.append(
                {
                    "video_path": clip_path.as_posix(),
                    "speaker_id": speaker_id,
                    "label": label,
                    "category": category,
                }
            )

    manifest_path = out_dir / "manifest_raw.csv"
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    return manifest_path


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Génère le mini-dataset synthétique multimodal.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(cfg["paths"]["synthetic_data_dir"]),
        help="Dossier de destination.",
    )
    parser.add_argument("--num-speakers", type=int, default=12, help="Nombre de locuteurs.")
    parser.add_argument("--duration", type=float, default=3.0, help="Durée de chaque vidéo (s).")
    args = parser.parse_args()

    manifest = generate_synthetic_dataset(
        output_dir=args.output_dir,
        num_speakers=args.num_speakers,
        duration_sec=args.duration,
        fps=cfg["data"]["video_fps"],
        sample_rate=cfg["data"]["audio_sample_rate"],
        seed=cfg["project"]["seed"],
    )
    df = pd.read_csv(manifest)
    print(f"[OK] Mini-dataset généré : {len(df)} vidéos ({df['speaker_id'].nunique()} locuteurs)")
    print(f"[OK] Manifeste brut     : {manifest}")


if __name__ == "__main__":
    main()
