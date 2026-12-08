"""Chargement unifié Audio + Vidéo RGB depuis un fichier MP4 via PyAV (FFmpeg)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import av
import numpy as np
import torch


def load_mp4_audio_video(
    video_path: str | Path,
    target_sample_rate: int = 16000,
) -> dict[str, Any]:
    """Lit les frames RGB (T, C, H, W) et l'onde audio mono (N,) à `target_sample_rate`."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Vidéo introuvable : {video_path}")

    frames: list[np.ndarray] = []
    audio_chunks: list[np.ndarray] = []

    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise ValueError(f"Aucune piste vidéo détectée dans {video_path}")
        if not container.streams.audio:
            raise ValueError(f"Aucune piste audio détectée dans {video_path}")

        v_stream = container.streams.video[0]
        fps = float(v_stream.average_rate) if v_stream.average_rate else 25.0

        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))

        resampler = av.AudioResampler(
            format="flt",
            layout="mono",
            rate=target_sample_rate,
        )
        container.seek(0)
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray().reshape(-1)
                audio_chunks.append(arr.astype(np.float32))

    if not frames:
        raise ValueError(f"Aucune frame vidéo décodée dans {video_path}")
    if not audio_chunks:
        raise ValueError(f"Aucun échantillon audio décodé dans {video_path}")

    video_np = np.stack(frames, axis=0)  # (T, H, W, C)
    video_tensor = torch.from_numpy(video_np).permute(0, 3, 1, 2).float() / 255.0
    audio_tensor = torch.from_numpy(np.concatenate(audio_chunks, axis=0))

    return {
        "path": str(video_path),
        "video_tensor": video_tensor,
        "audio_tensor": audio_tensor,
        "fps": fps,
        "sample_rate": target_sample_rate,
        "video_duration_sec": video_tensor.shape[0] / fps,
        "audio_duration_sec": audio_tensor.shape[0] / target_sample_rate,
    }
