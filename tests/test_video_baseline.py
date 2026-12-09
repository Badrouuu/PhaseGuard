"""Tests unitaires d'architecture pour la Baseline B Vidéo (ResNet-18 figé + BiGRU)."""

from __future__ import annotations

import torch

from src.models.video_baseline import VideoBaselineModel


def test_video_baseline_forward_shapes_and_frozen_backbone() -> None:
    model = VideoBaselineModel(freeze_backbone=True, pretrained=False)
    model.train()

    # Vérifie que les BatchNorm de ResNet-18 restent figés en eval() même après model.train()
    assert not model.backbone.training
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.temporal_gru.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())

    face = torch.rand(2, 50, 3, 224, 224)
    mouth = torch.rand(2, 50, 3, 96, 96)

    logits = model(face, mouth)
    assert logits.shape == (2,)

    loss = logits.sum()
    loss.backward()
    assert model.classifier[0].weight.grad is not None
    assert model.classifier[0].weight.grad.abs().sum() > 0


def test_video_baseline_extract_sequence_features_for_fusion() -> None:
    model = VideoBaselineModel(freeze_backbone=True, pretrained=False)
    face = torch.rand(2, 50, 3, 224, 224)
    mouth = torch.rand(2, 50, 3, 96, 96)

    mouth_seq, face_global = model.extract_sequence_features(face, mouth)
    assert mouth_seq.shape == (2, 50, 256)
    assert face_global.shape == (2, 512)
