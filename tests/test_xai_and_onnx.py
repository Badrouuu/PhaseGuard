"""Tests unitaires pour Grad-CAM (XAI) et l'export ONNX (Jour 8)."""

from __future__ import annotations

import base64
from pathlib import Path

import onnxruntime as ort
import torch

from src.api.export_onnx import FusionOnnxWrapper
from src.models.fusion_model import MultimodalFusionModel
from src.xai.gradcam import generate_multimodal_gradcam


def test_multimodal_gradcam_generates_valid_png_heatmaps() -> None:
    model = MultimodalFusionModel(freeze_backbones=True, pretrained=False)
    audio = torch.randn(32000)
    face = torch.rand(50, 3, 224, 224)
    mouth = torch.rand(50, 3, 96, 96)

    xai = generate_multimodal_gradcam(model, audio, face, mouth, device=torch.device("cpu"))
    assert 0.0 <= xai.probability <= 1.0

    face_bytes = base64.b64decode(xai.face_heatmap_b64)
    spec_bytes = base64.b64decode(xai.spectrogram_heatmap_b64)
    # En-tête magique PNG : \x89PNG\r\n\x1a\n
    assert face_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert spec_bytes.startswith(b"\x89PNG\r\n\x1a\n")


def test_onnx_export_roundtrip_matches_pytorch(tmp_path: Path) -> None:
    model = MultimodalFusionModel(freeze_backbones=True, pretrained=False).eval()
    wrapper = FusionOnnxWrapper(model).eval()

    audio = torch.randn(1, 32000)
    face = torch.rand(1, 50, 3, 224, 224)
    mouth = torch.rand(1, 50, 3, 96, 96)

    with torch.no_grad():
        pt_prob = float(wrapper(audio, face, mouth).item())

    onnx_path = tmp_path / "tiny_fusion.onnx"
    torch.onnx.export(
        wrapper,
        (audio, face, mouth),
        str(onnx_path),
        input_names=["audio", "face", "mouth"],
        output_names=["fake_probability"],
        opset_version=17,
        dynamo=False,
    )
    assert onnx_path.exists()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_prob = float(
        sess.run(None, {"audio": audio.numpy(), "face": face.numpy(), "mouth": mouth.numpy()})[0][0]
    )
    assert abs(pt_prob - ort_prob) < 1e-3
