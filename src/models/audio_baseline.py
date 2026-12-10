"""Baseline A (Jour 3) : Détecteur acoustique basé sur WavLM-base+ figé + MLP.

Flux des tenseurs pour une fenêtre de 2 secondes (batch_size = B) :
  1. Entrée brute      : (B, 32000)         onde audio mono 16 kHz
  2. Normalisation     : (B, 32000)         moyenne 0, écart-type 1 (standard WavLM)
  3. Backbone WavLM    : (B, ~99, 768)      1 vecteur de 768 dims toutes les 20 ms
  4. Stats Pooling     : (B, 1536)          concaténation [Moyenne(768), Écart-type(768)]
  5. Tête MLP légère   : (B, 1) -> (B,)     1 logit brut (sigmoid -> probabilité Deepfake)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import WavLMConfig, WavLMModel


class AudioBaselineModel(nn.Module):
    """Encodeur audio WavLM pré-entraîné + Statistics Pooling + tête MLP binaire."""

    def __init__(
        self,
        backbone_name: str = "microsoft/wavlm-base-plus",
        freeze_backbone: bool = True,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.freeze_backbone = freeze_backbone

        if pretrained:
            # use_kernels=False évite les appels réseau `kernels-community` de transformers 5.x
            try:
                self.backbone = WavLMModel.from_pretrained(backbone_name, use_kernels=False)
            except TypeError:
                self.backbone = WavLMModel.from_pretrained(backbone_name)
        else:
            # Mini-config aléatoire utilisée uniquement dans les tests unitaires hors-ligne
            tiny_cfg = WavLMConfig(
                hidden_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                intermediate_size=128,
            )
            self.backbone = WavLMModel(tiny_cfg)

        self.embed_dim = int(self.backbone.config.hidden_size)

        if self.freeze_backbone:
            self.set_backbone_trainable(False)

        # Statistics Pooling (Mean + Std) double la dimension d'entrée du classifieur
        self.classifier = nn.Sequential(
            nn.Linear(self.embed_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Gèle ou dégèle le backbone WavLM (utile pour le fine-tuning au Jour 5)."""
        self.freeze_backbone = not trainable
        for param in self.backbone.parameters():
            param.requires_grad = trainable
        if not trainable:
            nn.Module.train(self.backbone, False)

    def train(self, mode: bool = True) -> AudioBaselineModel:
        """Garantit le mode eval() quand figé et contourne le hook réseau `kernels_mode`."""
        self.training = mode
        for name, module in self.named_children():
            if name == "backbone":
                nn.Module.train(module, False if self.freeze_backbone else mode)
            else:
                module.train(mode)
        return self

    @staticmethod
    def _normalize_waveform(audio: torch.Tensor) -> torch.Tensor:
        """Normalisation par échantillon (moyenne 0, écart-type 1) attendue par WavLM."""
        mean = audio.mean(dim=-1, keepdim=True)
        std = audio.std(dim=-1, keepdim=True).clamp(min=1e-6)
        return (audio - mean) / std

    def extract_sequence_features(self, audio: torch.Tensor) -> torch.Tensor:
        """Retourne les embeddings temporels (B, T_a, D) — réutilisé par la Fusion (Jour 5)."""
        if audio.ndim != 2:
            raise ValueError(f"audio doit avoir la forme (B, N), reçu {tuple(audio.shape)}")

        # WavLM (biais positionnel relatif) est instable en float16 sur GPU Turing (GTX 1660 Ti) :
        # on force float32 uniquement sur ce backbone pour garantir zéro NaN.
        with torch.amp.autocast(device_type=audio.device.type, enabled=False):
            norm_audio = self._normalize_waveform(audio.float())
            if self.freeze_backbone:
                with torch.no_grad():
                    outputs = self.backbone(input_values=norm_audio)
            else:
                outputs = self.backbone(input_values=norm_audio)

        return outputs.last_hidden_state  # (B, T_a, embed_dim)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Retourne un logit par extrait de forme (B,)."""
        seq_features = self.extract_sequence_features(audio)  # (B, T_a, D)

        # Statistics Pooling : moyenne + écart-type temporels (standard anti-spoofing vocal)
        mean_pool = seq_features.mean(dim=1)
        std_pool = seq_features.std(dim=1, unbiased=False)
        pooled = torch.cat([mean_pool, std_pool], dim=-1)  # (B, 2*D)

        logits = self.classifier(pooled).squeeze(-1)  # (B,)
        return logits
