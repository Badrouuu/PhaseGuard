"""Explicabilité Forensique (XAI — Jour 8) : Grad-CAM Visage + Spectrogramme Mel Audio.

Fournit deux explications visuelles complémentaires pour chaque fenêtre de 2 secondes :
  1. **Grad-CAM Visage** : rétropropage le score 'Fake' jusqu'à la dernière couche convolutive
     (`layer4`) de ResNet-18 afin de surligner en rouge les zones faciales suspectes (lèvres,
     mâchoire, contours de Face Swap).
  2. **Saliency / Grad-CAM Spectrogramme Mel** : projette l'importance des gradients temporels
     du signal audio sur le spectrogramme Mel (temps × fréquences) afin de montrer *à quelle
     seconde* et *dans quelle bande fréquentielle* le modèle détecte un artefact vocal.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

from src.models.fusion_model import MultimodalFusionModel


@dataclass(frozen=True)
class XAIExplanation:
    """Contient les cartes de chaleur générées et leur encodage PNG base64 pour l'API/UI."""

    face_heatmap_b64: str
    spectrogram_heatmap_b64: str
    probability: float


def _rgb_to_png_base64(image_rgb_uint8: np.ndarray) -> str:
    """Encode une image RGB (H, W, 3) uint8 en chaîne PNG base64."""
    bgr = cv2.cvtColor(image_rgb_uint8, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Échec d'encodage PNG de la heatmap Grad-CAM.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _figure_to_png_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def generate_multimodal_gradcam(
    model: MultimodalFusionModel,
    audio: torch.Tensor,
    face: torch.Tensor,
    mouth: torch.Tensor,
    device: torch.device | None = None,
    sample_rate: int = 16000,
) -> XAIExplanation:
    """Calcule le Grad-CAM visage (`ResNet-18 layer4`) et la heatmap Spectrogramme Mel.

    Args:
        model: Modèle C de fusion chargé.
        audio: Tenseur `(32000,)` ou `(1, 32000)`.
        face: Tenseur `(50, 3, 224, 224)` ou `(1, 50, 3, 224, 224)`.
        mouth: Tenseur `(50, 3, 96, 96)` ou `(1, 50, 3, 96, 96)`.
    """
    dev = device or next(model.parameters()).device
    model.eval()

    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    if face.ndim == 4:
        face = face.unsqueeze(0)
    if mouth.ndim == 4:
        mouth = mouth.unsqueeze(0)

    audio_in = audio.to(dev).float().detach().clone().requires_grad_(True)
    face_in = face.to(dev).float().detach()
    mouth_in = mouth.to(dev).float().detach()

    # Sauvegarde de l'état de gel initial pour restaurer proprement après XAI
    prev_v_freeze = model.video_encoder.freeze_backbone
    prev_a_freeze = model.audio_encoder.freeze_backbone
    layer4 = model.video_encoder.backbone.layer4
    prev_l4_grads = [p.requires_grad for p in layer4.parameters()]

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _fwd_hook(_module: torch.nn.Module, _inp: object, out: torch.Tensor) -> None:
        activations.append(out)

    def _bwd_hook(_module: torch.nn.Module, _grad_in: object, grad_out: tuple[torch.Tensor, ...]) -> None:
        gradients.append(grad_out[0])

    h_fwd = layer4.register_forward_hook(_fwd_hook)
    h_bwd = layer4.register_full_backward_hook(_bwd_hook)

    try:
        # On autorise les gradients traversants (pas de mise à jour des poids !)
        model.video_encoder.freeze_backbone = False
        model.audio_encoder.freeze_backbone = False
        for p in layer4.parameters():
            p.requires_grad = True

        model.zero_grad(set_to_none=True)
        # cuDNN interdit RNN backward en mode eval() sur CUDA : désactiver cuDNN localement
        # garde tous les BatchNorm/Dropout déterministes tout en autorisant le gradient GRU.
        with torch.backends.cudnn.flags(enabled=False):
            logit = model(audio_in, face_in, mouth_in)
            prob = float(torch.sigmoid(logit).item())

            # Rétropropagation du logit 'Fake' vers layer4 (visage) et audio_in (signal sonore)
            logit.sum().backward()

        # --- 1. Grad-CAM Visage ---
        # `activations` contient d'abord l'appel sur `mouth` (50 frames) puis l'appel sur `face` (10 frames)
        face_acts = activations[-1].detach()   # (10, C, 7, 7)
        face_grads = gradients[0].detach()     # Ordre inverse en backward -> gradients[0] correspond à `face` !
        if face_grads.shape != face_acts.shape:
            # Sécurité : sélectionne le gradient correspondant à la shape de face_acts
            for g in gradients:
                if g.shape == face_acts.shape:
                    face_grads = g.detach()
                    break

        weights = face_grads.mean(dim=(2, 3), keepdim=True)                # (10, C, 1, 1)
        cam = F.relu((weights * face_acts).sum(dim=1, keepdim=True))       # (10, 1, 7, 7)
        cam_mean = cam.mean(dim=0, keepdim=True)                           # (1, 1, 7, 7)
        cam_up = F.interpolate(
            cam_mean, size=(face_in.shape[-2], face_in.shape[-1]), mode="bilinear", align_corners=False
        )[0, 0].cpu().numpy()

        cam_min, cam_max = float(cam_up.min()), float(cam_up.max())
        if cam_max - cam_min > 1e-8:
            cam_norm = (cam_up - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam_up)

        # Superposition sur la frame centrale du visage (t = 1.0s)
        mid_idx = face_in.shape[1] // 2
        base_face = (
            face_in[0, mid_idx].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0
        ).astype(np.uint8)
        heat_bgr = cv2.applyColorMap((cam_norm * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        face_overlay = cv2.addWeighted(base_face, 0.58, heat_rgb, 0.42, 0)
        face_b64 = _rgb_to_png_base64(face_overlay)

        # --- 2. Saliency / Grad-CAM Spectrogramme Mel ---
        audio_cpu = audio_in[0].detach().cpu()
        audio_grad_cpu = (
            audio_in.grad[0].detach().abs().cpu()
            if audio_in.grad is not None
            else torch.zeros_like(audio_cpu)
        )

        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=1024, hop_length=256, n_mels=64
        )
        mel_spec = mel_transform(audio_cpu)              # (64, T_mel)
        log_mel = torch.log(mel_spec + 1e-6).numpy()

        # Spectrogramme du gradient (met en évidence les bandes de fréquences & instants suspects)
        grad_mel = mel_transform(audio_grad_cpu).numpy()
        grad_norm = grad_mel / (float(grad_mel.max()) + 1e-8)

        fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=120)
        duration_sec = audio_cpu.shape[0] / float(sample_rate)
        extent = [0.0, duration_sec, 0.0, sample_rate / 2000.0]  # kHz
        ax.imshow(log_mel, origin="lower", aspect="auto", cmap="magma", extent=extent)
        ax.imshow(grad_norm, origin="lower", aspect="auto", cmap="jet", alpha=0.45, extent=extent)
        ax.set_xlabel("Temps (s)")
        ax.set_ylabel("Fréquence (kHz)")
        ax.set_title(f"XAI Audio — Spectrogramme Mel & Saliency (Score Fake : {prob * 100:.1f}%)")
        spec_b64 = _figure_to_png_base64(fig)

        return XAIExplanation(
            face_heatmap_b64=face_b64,
            spectrogram_heatmap_b64=spec_b64,
            probability=prob,
        )
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.video_encoder.freeze_backbone = prev_v_freeze
        model.audio_encoder.freeze_backbone = prev_a_freeze
        for p, prev in zip(layer4.parameters(), prev_l4_grads, strict=True):
            p.requires_grad = prev
        model.zero_grad(set_to_none=True)
