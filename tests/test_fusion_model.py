"""Tests unitaires pour le Modèle C (Fusion Cross-Modale Audio + Vidéo)."""

from __future__ import annotations

import torch

from src.models.fusion_model import MultimodalFusionModel


def test_fusion_model_forward_and_attention_weights() -> None:
    model = MultimodalFusionModel(freeze_backbones=True, pretrained=False)
    model.train()

    audio = torch.randn(2, 32000)
    face = torch.rand(2, 50, 3, 224, 224)
    mouth = torch.rand(2, 50, 3, 96, 96)

    logits, attn = model(audio, face, mouth, return_attention=True)
    assert logits.shape == (2,)
    assert "v2a" in attn and "a2v" in attn
    # v2a : 50 requêtes vidéo interrogent ~99 clés audio
    assert attn["v2a"].shape[0] == 2
    assert attn["v2a"].shape[1] == 50

    loss = logits.sum()
    loss.backward()
    assert model.classifier[0].weight.grad is not None
    assert model.classifier[0].weight.grad.abs().sum() > 0


def test_fusion_model_unfreeze_top_layers_is_selective() -> None:
    model = MultimodalFusionModel(freeze_backbones=True, pretrained=False)
    frozen_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    model.unfreeze_top_layers()
    unfrozen_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Le dégel sélectif doit augmenter les paramètres entraînables sans tout dégeler
    total_params = sum(p.numel() for p in model.parameters())
    assert frozen_trainable < unfrozen_trainable < total_params
