"""Pipeline de dégradations réalistes pour les Stress-Tests (Jour 6).

Génère 3 versions dégradées d'une vidéo MP4 (sans jamais toucher au split `train`) :
  1. Compression Réseau Social : H.264 CRF 32 + AAC 64 kbps
  2. Environnement Bruité      : bruit ambiant calibré à SNR = 10 dB
  3. Basse Résolution          : downscale 144p puis upscale à la résolution d'origine
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf

from src.data.video_io import load_mp4_audio_video


def _get_ffmpeg() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def _run_ffmpeg(args: list[str]) -> None:
    cmd = [_get_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg a échoué ({proc.returncode}) : {proc.stderr.strip()}")


def degrade_compression(
    input_mp4: str | Path,
    output_mp4: str | Path,
    crf: int = 32,
    audio_bitrate: str = "64k",
) -> Path:
    """Ré-encode la vidéo en H.264 CRF 32 + audio AAC 64 kbps (profil réseaux sociaux)."""
    out = Path(output_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "-i", str(input_mp4),
            "-c:v", "libx264",
            "-crf", str(crf),
            "-preset", "fast",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", audio_bitrate,
            "-ar", "16000",
            "-ac", "1",
            str(out),
        ]
    )
    return out


def add_calibrated_ambient_noise(
    waveform: np.ndarray,
    snr_db: float = 10.0,
    seed: int = 42,
) -> np.ndarray:
    """Ajoute un bruit ambiant (type rue/babble) calibré exactement à `snr_db` dB."""
    rng = np.random.default_rng(seed)
    signal = waveform.astype(np.float64)
    sig_power = float(np.mean(signal ** 2))
    if sig_power < 1e-12:
        return waveform.astype(np.float32)

    # Bruit ambiant légèrement filtré (combinaison bruit blanc + bruit basse/moyenne fréquence)
    white = rng.standard_normal(signal.shape)
    kernel = np.ones(7, dtype=np.float64) / 7.0
    babble = np.convolve(white, kernel, mode="same")
    noise = 0.5 * white + 0.5 * babble

    noise_power = float(np.mean(noise ** 2)) + 1e-12
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scaled_noise = noise * np.sqrt(target_noise_power / noise_power)

    noisy = np.clip(signal + scaled_noise, -1.0, 1.0)
    return noisy.astype(np.float32)


def degrade_noise(
    input_mp4: str | Path,
    output_mp4: str | Path,
    snr_db: float = 10.0,
    seed: int = 42,
) -> Path:
    """Ajoute un bruit ambiant à SNR = 10 dB sur la piste audio tout en gardant la vidéo."""
    out = Path(output_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)

    loaded = load_mp4_audio_video(input_mp4, target_sample_rate=16000)
    audio_np = loaded["audio_tensor"].numpy()
    noisy_audio = add_calibrated_ambient_noise(audio_np, snr_db=snr_db, seed=seed)

    with tempfile.TemporaryDirectory() as tmp_dir:
        noisy_wav = Path(tmp_dir) / "noisy.wav"
        sf.write(str(noisy_wav), noisy_audio, 16000)
        _run_ffmpeg(
            [
                "-i", str(input_mp4),
                "-i", str(noisy_wav),
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:v", "copy",
                "-c:a", "aac",
                "-b:a", "128k",
                "-shortest",
                str(out),
            ]
        )
    return out


def degrade_low_res(
    input_mp4: str | Path,
    output_mp4: str | Path,
    target_height: int = 144,
) -> Path:
    """Downscale la vidéo à `target_height`p puis upscale à sa résolution d'origine."""
    out = Path(output_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)

    loaded = load_mp4_audio_video(input_mp4, target_sample_rate=16000)
    orig_h, orig_w = int(loaded["video_tensor"].shape[2]), int(loaded["video_tensor"].shape[3])

    vf = (
        f"scale=-2:{target_height}:flags=bilinear,"
        f"scale={orig_w}:{orig_h}:flags=bilinear"
    )
    _run_ffmpeg(
        [
            "-i", str(input_mp4),
            "-vf", vf,
            "-c:v", "libx264",
            "-crf", "23",
            "-preset", "fast",
            "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            str(out),
        ]
    )
    return out
