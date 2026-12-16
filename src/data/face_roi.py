"""Extraction des régions d'intérêt (ROI) Visage (224x224) et Bouche (96x96) via MediaPipe.

Utilise l'API moderne MediaPipe Tasks (`FaceLandmarker`, compatible MediaPipe 1.x).
Stratégie de robustesse en production :
1. Détection des 478 repères faciaux (landmarks) sur chaque frame RGB.
2. Calcul de 2 boîtes carrées avec marge :
   - Visage complet (+20 % de marge) -> 224x224 (détection Face Swap / contours)
   - Bouche / lèvres (+45 % de marge) -> 96x96 (détection Lip-Sync / synchro labiale)
3. Filet de sécurité (fallback) :
   - Si 1 frame rate la détection -> réutilisation de la dernière boîte détectée (stabilité).
   - Si aucun visage réel n'est trouvé (ex. vidéo synthétique) -> recadrage centré propre,
     tout en rapportant `detection_rate` pour filtrer les vidéos corrompues sur un vrai dataset.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from src.config import PROJECT_ROOT

DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models/face_landmarker.task"

# Indices officiels MediaPipe Face Mesh pour le contour externe & interne des lèvres
MOUTH_LANDMARK_INDICES = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0,
    37, 39, 40, 185, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415,
    310, 311, 312, 13, 82, 81, 80, 191,
)


@dataclass(frozen=True)
class FaceROIResult:
    """Sortie normalisée de l'extraction visage + bouche sur une séquence vidéo."""

    face_crops: torch.Tensor   # (T, 3, face_size, face_size) dans [0, 1]
    mouth_crops: torch.Tensor  # (T, 3, mouth_size, mouth_size) dans [0, 1]
    detection_rate: float      # Proportion de frames où MediaPipe a trouvé un visage


def ensure_landmarker_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Télécharge le modèle officiel MediaPipe (~3,7 Mo) une seule fois s'il est absent."""
    path = Path(model_path)
    if path.exists() and path.stat().st_size > 100_000:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DEFAULT_MODEL_URL, str(path))
    return path


def _square_box_from_points(
    xs: np.ndarray,
    ys: np.ndarray,
    img_w: int,
    img_h: int,
    margin_ratio: float,
) -> tuple[int, int, int, int]:
    """Calcule une boîte englobante carrée (x1, y1, x2, y2) bornée à l'image."""
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())

    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    side = max(x_max - x_min, y_max - y_min) * (1.0 + margin_ratio)
    side = max(side, 16.0)

    half = 0.5 * side
    x1 = int(max(0, round(cx - half)))
    y1 = int(max(0, round(cy - half)))
    x2 = int(min(img_w, round(cx + half)))
    y2 = int(min(img_h, round(cy + half)))

    if x2 <= x1:
        x2 = min(img_w, x1 + 1)
    if y2 <= y1:
        y2 = min(img_h, y1 + 1)
    return x1, y1, x2, y2


def _fallback_boxes(img_w: int, img_h: int) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Recadrage centré de secours si aucun visage humain réel n'est détecté."""
    face_side = int(min(img_w, img_h) * 0.75)
    cx, cy = img_w // 2, img_h // 2
    fx1 = max(0, cx - face_side // 2)
    fy1 = max(0, cy - face_side // 2)
    fx2 = min(img_w, fx1 + face_side)
    fy2 = min(img_h, fy1 + face_side)

    # La bouche se situe typiquement dans le tiers inférieur du visage
    mouth_side = max(16, int(face_side * 0.40))
    m_cy = min(img_h - 1, cy + int(face_side * 0.16))
    mx1 = max(0, cx - mouth_side // 2)
    my1 = max(0, m_cy - mouth_side // 2)
    mx2 = min(img_w, mx1 + mouth_side)
    my2 = min(img_h, my1 + mouth_side)
    return (fx1, fy1, fx2, fy2), (mx1, my1, mx2, my2)


def _crop_and_resize(frame_rgb: np.ndarray, box: tuple[int, int, int, int], size: int) -> np.ndarray:
    x1, y1, x2, y2 = box
    crop = frame_rgb[y1:y2, x1:x2]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


class FaceROIExtractor:
    """Détecteur réutilisable de ROI Visage (224x224) et Bouche (96x96)."""

    def __init__(
        self,
        face_size: int = 224,
        mouth_size: int = 96,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        use_mediapipe: bool = True,
        detect_every_n: int = 5,
    ) -> None:
        self.face_size = face_size
        self.mouth_size = mouth_size
        self.use_mediapipe = use_mediapipe
        self.detect_every_n = max(1, detect_every_n)
        self._landmarker: vision.FaceLandmarker | None = None

        if self.use_mediapipe:
            resolved_model = ensure_landmarker_model(model_path)
            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(resolved_model)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.4,
                min_face_presence_confidence=0.4,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _detect_boxes(
        self, frame_rgb: np.ndarray
    ) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None:
        if self._landmarker is None:
            return None

        img_h, img_w = frame_rgb.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            return None

        landmarks = result.face_landmarks[0]
        xs = np.array([lm.x * img_w for lm in landmarks], dtype=np.float32)
        ys = np.array([lm.y * img_h for lm in landmarks], dtype=np.float32)

        face_box = _square_box_from_points(xs, ys, img_w, img_h, margin_ratio=0.20)

        m_xs = xs[list(MOUTH_LANDMARK_INDICES)]
        m_ys = ys[list(MOUTH_LANDMARK_INDICES)]
        mouth_box = _square_box_from_points(m_xs, m_ys, img_w, img_h, margin_ratio=0.45)

        return face_box, mouth_box

    def extract_sequence(self, video_tensor: torch.Tensor) -> FaceROIResult:
        """Extrait les séquences visage et bouche depuis un tenseur (T, C, H, W) dans [0, 1]."""
        if video_tensor.ndim != 4 or video_tensor.shape[1] != 3:
            raise ValueError(
                f"video_tensor doit avoir la forme (T, 3, H, W), reçu {tuple(video_tensor.shape)}"
            )

        # Conversion vers uint8 RGB (T, H, W, 3) pour MediaPipe / OpenCV
        frames_uint8 = (
            (video_tensor.clamp(0.0, 1.0) * 255.0)
            .byte()
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )

        num_frames, img_h, img_w, _ = frames_uint8.shape
        default_face_box, default_mouth_box = _fallback_boxes(img_w, img_h)
        last_boxes: tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None = None

        face_list: list[np.ndarray] = []
        mouth_list: list[np.ndarray] = []
        detected_count = 0
        sampled_count = 0

        for t in range(num_frames):
            frame = frames_uint8[t]
            if t % self.detect_every_n == 0 or last_boxes is None:
                sampled_count += 1
                boxes = self._detect_boxes(frame)
                if boxes is not None:
                    detected_count += 1
                    last_boxes = boxes
                elif last_boxes is not None:
                    boxes = last_boxes
                else:
                    boxes = (default_face_box, default_mouth_box)
            else:
                boxes = last_boxes

            face_box, mouth_box = boxes
            face_list.append(_crop_and_resize(frame, face_box, self.face_size))
            mouth_list.append(_crop_and_resize(frame, mouth_box, self.mouth_size))

        face_tensor = (
            torch.from_numpy(np.stack(face_list, axis=0)).permute(0, 3, 1, 2).float() / 255.0
        )
        mouth_tensor = (
            torch.from_numpy(np.stack(mouth_list, axis=0)).permute(0, 3, 1, 2).float() / 255.0
        )
        detection_rate = detected_count / max(1, sampled_count)

        return FaceROIResult(
            face_crops=face_tensor,
            mouth_crops=mouth_tensor,
            detection_rate=detection_rate,
        )
