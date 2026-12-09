"""Tests unitaires d'architecture pour la Baseline A Audio (WavLM figé + MLP)."""

from __future__ import annotations

import torch

from src.models.audio_baseline import AudioBaselineModel


def test_audio_baseline_forward_shapes_and_frozen_backbone() -> None:
    model = AudioBaselineModel(freeze_backbone=True, pretrained=False)
    model.train()

    # Piège PyTorch vérifié : le backbone figé doit rester en eval() même après model.train()
    assert not model.backbone.training
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())

    batch_audio = torch.randn(4, 32000)
    logits = model(batch_audio)
    assert logits.shape == (4,)

    # Vérifie que la rétropropagation passe bien dans la tête MLP
    loss = logits.sum()
    loss.backward()
    assert model.classifier[0].weight.grad is not None
    assert model.classifier[0].weight.grad.abs().sum() > 0


def test_audio_baseline_extract_sequence_features_for_fusion() -> None:
    model = AudioBaselineModel(freeze_backbone=True, pretrained=False)
    batch_audio = torch.randn(2, 32000)
    seq = model.extract_sequence_features(batch_audio)
    # 2 secondes à 16 kHz -> ~99 pas temporels (1 vecteur toutes les 20 ms)
    assert seq.ndim == 3
    assert seq.shape[0] == 2
    assert 95 <= seq.shape[1] <= 105
    assert seq.shape[2] == model.embed_dim
