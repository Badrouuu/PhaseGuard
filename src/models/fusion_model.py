"""Modèle C (Jour 5) : Architecture de Fusion Cross-Modale (Cross-Attention bidirectionnelle).

Flux des tenseurs pour une fenêtre de 2 secondes (batch_size = B) :
  1. Branche Audio  : audio (B, 32000) -> WavLM -> (B, ~99, 768) -> proj -> A (B, ~99, 256)
  2. Branche Vidéo  : mouth (B, 50, 3, 96, 96) + face (B, 50, 3, 224, 224)
                      -> ResNet-18 + BiGRU -> V (B, 50, 256) & F_face (B, 512) -> proj (B, 256)
  3. Cross-Attention bidirectionnelle (4 têtes) :
       - V interroge A (lèvres -> phonèmes) : V_att (B, 50, 256)
       - A interroge V (phonèmes -> lèvres) : A_att (B, ~99, 256)
  4. Alignement temporel bilinéaire (Hadamard) :
       - A ré-échantillonné à T=50 -> sync = Mean(V * A_aligned) (B, 256)
  5. Agrégation & Tête MLP :
       - [Mean/Std(A_att), Mean/Std(V_att), sync, face_proj] = (B, 1536) -> Logit (B,)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.audio_baseline import AudioBaselineModel
from src.models.video_baseline import VideoBaselineModel


class MultimodalFusionModel(nn.Module):
    """Réseau multimodal Audio + Vidéo avec Cross-Attention et alignement micro-temporel."""

    def __init__(
        self,
        audio_backbone: str = "microsoft/wavlm-base-plus",
        video_backbone: str = "resnet18",
        fusion_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.3,
        freeze_backbones: bool = True,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.fusion_dim = fusion_dim

        # Réutilisation directe de nos deux encodeurs unimodaux (Jours 3 & 4)
        self.audio_encoder = AudioBaselineModel(
            backbone_name=audio_backbone,
            freeze_backbone=freeze_backbones,
            pretrained=pretrained,
        )
        self.video_encoder = VideoBaselineModel(
            backbone_name=video_backbone,
            freeze_backbone=freeze_backbones,
            pretrained=pretrained,
        )

        # Projection des deux modalités dans le même espace latent `fusion_dim` (256)
        self.audio_proj = nn.Sequential(
            nn.Linear(self.audio_encoder.embed_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
        )
        self.video_proj = nn.Sequential(
            nn.Linear(self.video_encoder.seq_embed_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
        )
        self.face_proj = nn.Sequential(
            nn.Linear(self.video_encoder.spatial_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
        )

        # Cross-Attention bidirectionnelle (Q=Vidéo, KV=Audio) et (Q=Audio, KV=Vidéo)
        self.v2a_attn = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=num_heads,
            dropout=0.2,
            batch_first=True,
        )
        self.a2v_attn = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=num_heads,
            dropout=0.2,
            batch_first=True,
        )
        self.norm_v = nn.LayerNorm(fusion_dim)
        self.norm_a = nn.LayerNorm(fusion_dim)

        # Classifieur final : Mean/Std(A_att)=512 + Mean/Std(V_att)=512 + Sync=256 + Face=256 = 1536
        classifier_in = fusion_dim * 6
        self.classifier = nn.Sequential(
            nn.Linear(classifier_in, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 1),
        )

    def freeze_backbones(self) -> None:
        """Gèle complètement WavLM et ResNet-18 (Phase 1 d'entraînement rapide)."""
        self.audio_encoder.set_backbone_trainable(False)
        self.video_encoder.set_backbone_trainable(False)

    def unfreeze_top_layers(self) -> None:
        """Dégèle uniquement les couches hautes (2 derniers blocs WavLM + layer4 ResNet-18).

        Permet un fine-tuning léger (lr=1e-5) tout en restant sous 6 Go de VRAM.
        """
        # 1. Audio : 2 dernières couches du Transformer WavLM
        self.audio_encoder.freeze_backbone = False
        for p in self.audio_encoder.backbone.parameters():
            p.requires_grad = False
        encoder_layers = getattr(self.audio_encoder.backbone.encoder, "layers", None)
        if encoder_layers is not None and len(encoder_layers) >= 2:
            for layer in encoder_layers[-2:]:
                for p in layer.parameters():
                    p.requires_grad = True

        # 2. Vidéo : dernier bloc convolutif (`layer4`) de ResNet-18
        self.video_encoder.freeze_backbone = False
        for p in self.video_encoder.backbone.parameters():
            p.requires_grad = False
        layer4 = getattr(self.video_encoder.backbone, "layer4", None)
        if layer4 is not None:
            for p in layer4.parameters():
                p.requires_grad = True

    @staticmethod
    def _safe_std(x: torch.Tensor, dim: int = 1) -> torch.Tensor:
        """Écart-type numériquement stable (évite gradient=inf quand var == 0)."""
        return torch.sqrt(x.var(dim=dim, unbiased=False) + 1e-6)

    def forward(
        self,
        audio: torch.Tensor,
        face: torch.Tensor,
        mouth: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Retourne un logit par fenêtre `(B,)` (et optionnellement les cartes d'attention)."""
        # 1. Extraction des séquences latentes de chaque modalité (bénéficie du FP16)
        a_raw = self.audio_encoder.extract_sequence_features(audio)        # (B, T_a, 768)
        v_raw, face_raw = self.video_encoder.extract_sequence_features(face, mouth)  # (B, 50, 256), (B, 512)

        # 2. Tête de fusion en float32 pur : élimine les débordements NaN FP16 de Cross-Attention
        with torch.amp.autocast(device_type=audio.device.type, enabled=False):
            a_seq = self.audio_proj(a_raw.float())      # (B, T_a, 256)
            v_seq = self.video_proj(v_raw.float())      # (B, 50,  256)
            face_vec = self.face_proj(face_raw.float()) # (B, 256)

            # Cross-Attention bidirectionnelle avec connexions résiduelles
            v2a_out, v2a_weights = self.v2a_attn(
                query=v_seq, key=a_seq, value=a_seq, need_weights=return_attention
            )
            a2v_out, a2v_weights = self.a2v_attn(
                query=a_seq, key=v_seq, value=v_seq, need_weights=return_attention
            )
            v_att = self.norm_v(v_seq + v2a_out)  # (B, 50, 256)
            a_att = self.norm_a(a_seq + a2v_out)  # (B, T_a, 256)

            # Alignement cosinus temps-à-temps (borné dans [-1, 1], stable en précision)
            a_aligned = F.interpolate(
                a_seq.transpose(1, 2), size=v_seq.shape[1], mode="linear", align_corners=False
            ).transpose(1, 2)  # (B, 50, 256)
            sync_vec = (
                F.normalize(v_seq, dim=-1) * F.normalize(a_aligned, dim=-1)
            ).mean(dim=1)  # (B, 256)

            # Pooling & classification finale
            a_mean = a_att.mean(dim=1)
            a_std = self._safe_std(a_att, dim=1)
            v_mean = v_att.mean(dim=1)
            v_std = self._safe_std(v_att, dim=1)

            fused = torch.cat([a_mean, a_std, v_mean, v_std, sync_vec, face_vec], dim=-1)  # (B, 1536)
            logits = self.classifier(fused).squeeze(-1)  # (B,)

        if return_attention:
            return logits, {"v2a": v2a_weights, "a2v": a2v_weights}
        return logits
