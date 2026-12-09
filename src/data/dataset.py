"""PyTorch Dataset pour les fenêtres multimodales prétraitées (Audio + Visage + Bouche)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset


class VoxSyncDataset(Dataset[dict[str, Any]]):
    """Charge les tenseurs `.pt` générés au Jour 2 depuis un manifeste CSV (`train/val/test`).

    Astuce performance :
    - Pour la Baseline A (Audio seul, Jour 3), `load_video=False` évite de convertir
      les 50 images 224x224 à chaque échantillon -> entraînement beaucoup plus rapide.
    - Pour la Baseline B (Vidéo seule, Jour 4) et la Fusion (Jour 5), on active
      `load_video=True` (et `load_audio=True` pour la fusion).
    """

    def __init__(
        self,
        manifest_csv: str | Path,
        load_audio: bool = True,
        load_video: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_csv)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifeste introuvable : {self.manifest_path}")

        self.df = pd.read_csv(self.manifest_path).reset_index(drop=True)
        self.load_audio = load_audio
        self.load_video = load_video

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        tensor_path = Path(str(row["tensor_path"]))
        payload = torch.load(tensor_path, weights_only=True)

        item: dict[str, Any] = {
            "label": torch.tensor(float(payload["label"]), dtype=torch.float32),
            "speaker_id": str(payload["speaker_id"]),
            "category": str(payload.get("category", "Unknown")),
            "tensor_path": str(tensor_path),
        }

        if self.load_audio:
            item["audio"] = payload["audio"].float()  # (32000,) float32

        if self.load_video:
            # Reconversion à la volée uint8 [0..255] -> float32 [0.0..1.0]
            item["face"] = payload["face"].float() / 255.0    # (50, 3, 224, 224)
            item["mouth"] = payload["mouth"].float() / 255.0  # (50, 3, 96, 96)

        return item
