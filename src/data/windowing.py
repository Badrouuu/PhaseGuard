"""Découpage temporel synchronisé Audio + Vidéo en fenêtres fixes (2s, overlap 50%).

Garanties d'ingénierie :
- Chaque fenêtre produite a EXACTEMENT la même durée côté vidéo et côté audio :
  * Vidéo : `window_frames = round(window_duration_sec * fps)`  (50 frames à 25 FPS)
  * Audio : `window_samples = round(window_duration_sec * sample_rate)` (32 000 samples à 16 kHz)
- Le décalage éventuel de padding AAC en fin de fichier (ex. +32 ms) est absorbé
  proprement : on s'aligne toujours sur la durée commune exploitable.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SyncWindow:
    """Représente une tranche audio+vidéo parfaitement synchronisée."""

    window_idx: int
    start_sec: float
    end_sec: float
    video: torch.Tensor  # (T_win, C, H, W)
    audio: torch.Tensor  # (N_win,)


def _pad_video_edge(video: torch.Tensor, target_frames: int) -> torch.Tensor:
    """Complète une vidéo trop courte en répétant la dernière image (évite les écrans noirs)."""
    missing = target_frames - video.shape[0]
    if missing <= 0:
        return video[:target_frames]
    last_frame = video[-1:].expand(missing, -1, -1, -1)
    return torch.cat([video, last_frame], dim=0)


def _pad_audio_zero(audio: torch.Tensor, target_samples: int) -> torch.Tensor:
    """Complète un signal audio trop court avec du silence (zéros)."""
    missing = target_samples - audio.shape[0]
    if missing <= 0:
        return audio[:target_samples]
    return F.pad(audio, (0, missing), mode="constant", value=0.0)


def slice_synchronized_windows(
    video: torch.Tensor,
    audio: torch.Tensor,
    fps: int = 25,
    sample_rate: int = 16000,
    window_duration_sec: float = 2.0,
    overlap_ratio: float = 0.5,
    pad_short: bool = True,
    min_duration_sec: float = 1.0,
) -> list[SyncWindow]:
    """Découpe (video, audio) en fenêtres glissantes strictement synchronisées.

    Exemple (durée=4.0s, fenêtre=2.0s, overlap=0.5 -> pas=1.0s) :
      - Fenêtre 0 : [0.0s, 2.0s] -> frames 0..50   | audio 0..32000
      - Fenêtre 1 : [1.0s, 3.0s] -> frames 25..75  | audio 16000..48000
      - Fenêtre 2 : [2.0s, 4.0s] -> frames 50..100 | audio 32000..64000
    """
    if video.ndim != 4:
        raise ValueError(f"video doit avoir la forme (T, C, H, W), reçu {tuple(video.shape)}")
    if audio.ndim != 1:
        raise ValueError(f"audio doit avoir la forme (N,), reçu {tuple(audio.shape)}")
    if not (0.0 <= overlap_ratio < 1.0):
        raise ValueError(f"overlap_ratio doit être dans [0, 1[, reçu {overlap_ratio}")
    if window_duration_sec <= 0:
        raise ValueError(f"window_duration_sec doit être > 0, reçu {window_duration_sec}")

    target_frames = int(round(window_duration_sec * fps))
    target_samples = int(round(window_duration_sec * sample_rate))

    stride_sec = window_duration_sec * (1.0 - overlap_ratio)
    stride_frames = max(1, int(round(stride_sec * fps)))
    stride_samples = max(1, int(round(stride_sec * sample_rate)))

    video_dur = video.shape[0] / fps
    audio_dur = audio.shape[0] / sample_rate
    common_dur = min(video_dur, audio_dur)

    # Cas 1 : vidéo plus courte qu'une fenêtre de 2s
    if video.shape[0] < target_frames or audio.shape[0] < target_samples:
        if not pad_short or common_dur < min_duration_sec:
            return []
        return [
            SyncWindow(
                window_idx=0,
                start_sec=0.0,
                end_sec=window_duration_sec,
                video=_pad_video_edge(video, target_frames),
                audio=_pad_audio_zero(audio, target_samples),
            )
        ]

    # Cas 2 : au moins une fenêtre complète -> parcours glissant synchronisé
    max_video_windows = (video.shape[0] - target_frames) // stride_frames + 1
    max_audio_windows = (audio.shape[0] - target_samples) // stride_samples + 1
    num_windows = min(max_video_windows, max_audio_windows)

    windows: list[SyncWindow] = []
    for idx in range(num_windows):
        v_start = idx * stride_frames
        a_start = idx * stride_samples

        v_slice = video[v_start : v_start + target_frames]
        a_slice = audio[a_start : a_start + target_samples]

        start_sec = idx * stride_sec
        windows.append(
            SyncWindow(
                window_idx=idx,
                start_sec=round(start_sec, 4),
                end_sec=round(start_sec + window_duration_sec, 4),
                video=v_slice,
                audio=a_slice,
            )
        )

    return windows
