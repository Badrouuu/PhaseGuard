"""Baseline B (Jour 4) : Détecteur Visuel & Labial (ResNet-18 figé + BiGRU + MLP).

Flux des tenseurs pour une fenêtre de 2 secondes (batch_size = B) :
  1. Entrées          : face  (B, 50, 3, 224, 224)  &  mouth (B, 50, 3, 96, 96)
  2. Normalisation    : moyenne / écart-type ImageNet (standard ResNet-18)
  3. Backbone spatial : ResNet-18 figé (`timm`, 512 dims par image)
       - Branche Bouche (50 frames à 25 FPS)  -> (B, 50, 512) -> BiGRU -> (B, 50, 256)
       - Branche Visage (10 frames espacées)  -> (B, 10, 512) -> moyenne -> (B, 512)
  4. Agrégation       : [Mean(GRU 256), Std(GRU 256), Face(512)] -> (B, 1024)
  5. Tête MLP légère  : (B, 1024) -> (B,) logit brut (sigmoid -> probabilité Deepfake)

Note architecturale :
- `extract_sequence_features(face, mouth)` renvoie `(B, 50, 256)` pour que le Modèle C
  (Fusion Cross-Modale, Jour 5) puisse aligner directement les 50 pas vidéo avec les ~99 pas audio.
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn


class VideoBaselineModel(nn.Module):
    """Encodeur vidéo ResNet-18 figé + BiGRU temporel + classifieur MLP."""

    def __init__(
        self,
        backbone_name: str = "resnet18",
        freeze_backbone: bool = True,
        temporal_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        face_subsample_frames: int = 10,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.freeze_backbone = freeze_backbone
        self.face_subsample_frames = face_subsample_frames

        # Backbone spatial léger pré-entraîné sur ImageNet (num_classes=0 -> vecteur features 512)
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
        )
        self.spatial_dim = int(self.backbone.num_features)

        # Constantes de normalisation ImageNet enregistrées comme buffers (suivent .to(device))
        self.register_buffer(
            "img_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "img_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )

        if self.freeze_backbone:
            self.set_backbone_trainable(False)

        # Projection + BiGRU temporel sur la séquence labiale (50 frames = 2s à 25 FPS)
        self.mouth_proj = nn.Sequential(
            nn.Linear(self.spatial_dim, temporal_dim * 2),
            nn.LayerNorm(temporal_dim * 2),
            nn.GELU(),
        )
        self.temporal_gru = nn.GRU(
            input_size=temporal_dim * 2,
            hidden_size=temporal_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.seq_embed_dim = temporal_dim * 2  # 256 (bidirectionnel)

        # Fusion interne : [Mean(GRU), Std(GRU), Face_global] -> MLP binaire
        fused_in = self.seq_embed_dim * 2 + self.spatial_dim
        self.classifier = nn.Sequential(
            nn.Linear(fused_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Gèle ou dégèle le backbone spatial ResNet-18."""
        self.freeze_backbone = not trainable
        for param in self.backbone.parameters():
            param.requires_grad = trainable
        if not trainable:
            self.backbone.eval()

    def train(self, mode: bool = True) -> VideoBaselineModel:
        """Garde les BatchNorm de ResNet-18 en `.eval()` tant que le backbone est figé."""
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def _encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode un lot de séquences d'images `(B, T, 3, H, W)` -> `(B, T, spatial_dim)`."""
        bsz, steps, channels, height, width = frames.shape
        flat = frames.reshape(bsz * steps, channels, height, width)
        flat = (flat - self.img_mean) / self.img_std

        if self.freeze_backbone:
            with torch.no_grad():
                feats = self.backbone(flat)
        else:
            feats = self.backbone(flat)

        return feats.reshape(bsz, steps, self.spatial_dim)

    def _subsample_face(self, face: torch.Tensor) -> torch.Tensor:
        """Sélectionne `face_subsample_frames` frames uniformément réparties (économise la VRAM)."""
        total_t = face.shape[1]
        if total_t <= self.face_subsample_frames:
            return face
        indices = torch.linspace(0, total_t - 1, steps=self.face_subsample_frames, device=face.device)
        return face[:, indices.long()]

    def extract_sequence_features(
        self,
        face: torch.Tensor,
        mouth: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retourne `(mouth_seq_feats (B, T, 256), face_global_feat (B, 512))`.

        Réutilisé directement par le Modèle C (Fusion Cross-Modale, Jour 5).
        """
        if mouth.ndim != 5 or face.ndim != 5:
            raise ValueError(
                f"face et mouth doivent avoir la forme (B, T, 3, H, W), "
                f"reçu face={tuple(face.shape)}, mouth={tuple(mouth.shape)}"
            )

        # 1. Branche labiale complète (50 frames -> mouvement des lèvres à 25 FPS)
        mouth_spatial = self._encode_frames(mouth)         # (B, 50, 512)
        mouth_proj = self.mouth_proj(mouth_spatial)        # (B, 50, 256)
        mouth_seq, _ = self.temporal_gru(mouth_proj)       # (B, 50, 256)

        # 2. Branche visage complet (sous-échantillonnée à 10 frames -> artefacts spatiaux Face Swap)
        face_sub = self._subsample_face(face)              # (B, 10, 3, 224, 224)
        face_spatial = self._encode_frames(face_sub)       # (B, 10, 512)
        face_global = face_spatial.mean(dim=1)             # (B, 512)

        return mouth_seq, face_global

    def forward(self, face: torch.Tensor, mouth: torch.Tensor) -> torch.Tensor:
        """Retourne un logit binaire par fenêtre de forme `(B,)`."""
        mouth_seq, face_global = self.extract_sequence_features(face, mouth)

        # Statistics Pooling (Mean + Std) sur la dynamique labiale + contexte facial global
        mouth_mean = mouth_seq.mean(dim=1)
        mouth_std = mouth_seq.std(dim=1, unbiased=False)
        fused = torch.cat([mouth_mean, mouth_std, face_global], dim=-1)  # (B, 1024)

        return self.classifier(fused).squeeze(-1)  # (B,)
