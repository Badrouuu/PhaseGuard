"""Entraînement du Modèle C (Fusion Cross-Modale Audio + Vidéo) en 2 phases avec MLflow.

Protocole conforme au Design Document (Jour 5) :
  - Phase 1 (backbones figés, lr=3e-4)  : apprentissage rapide de la Cross-Attention + MLP.
  - Phase 2 (dégel couches hautes, lr=1e-5) : léger fine-tuning conjoint audio/vidéo.

Usage :
  python -u -m src.training.train_fusion
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import load_config
from src.data.dataset import VoxSyncDataset
from src.models.fusion_model import MultimodalFusionModel
from src.training.metrics import compute_binary_metrics
from src.training.train_audio import set_seed


@torch.no_grad()
def evaluate_fusion_model(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, dict[str, float], dict[str, list[float]]]:
    """Évalue le Modèle C sur un DataLoader (loss, métriques, scores par catégorie)."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_labels: list[float] = []
    all_probs: list[float] = []
    probs_by_category: dict[str, list[float]] = {}

    for batch in loader:
        audio = batch["audio"].to(device, non_blocking=True)
        face = batch["face"].to(device, non_blocking=True)
        mouth = batch["mouth"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(audio, face, mouth)
            loss = criterion(logits, labels)

        probs = torch.sigmoid(logits).detach().cpu().tolist()
        y_list = labels.detach().cpu().tolist()
        cats = batch["category"]

        total_loss += float(loss.item()) * len(y_list)
        total_samples += len(y_list)
        all_labels.extend(y_list)
        all_probs.extend(probs)

        for cat, p in zip(cats, probs, strict=True):
            probs_by_category.setdefault(str(cat), []).append(float(p))

    avg_loss = total_loss / max(1, total_samples)
    metrics = compute_binary_metrics(all_labels, all_probs)
    return avg_loss, metrics, probs_by_category


def _run_epochs(
    model: MultimodalFusionModel,
    train_loader: DataLoader[dict[str, Any]],
    val_loader: DataLoader[dict[str, Any]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    num_epochs: int,
    start_step: int,
    phase_label: str,
    best_state: dict[str, Any],
    checkpoint_path: Path,
) -> int:
    step = start_step
    for local_epoch in range(1, num_epochs + 1):
        step += 1
        model.train()
        running_loss = 0.0
        seen = 0

        for batch in train_loader:
            audio = batch["audio"].to(device, non_blocking=True)
            face = batch["face"].to(device, non_blocking=True)
            mouth = batch["mouth"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(audio, face, mouth)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * labels.size(0)
            seen += labels.size(0)

        scheduler.step()
        train_loss = running_loss / max(1, seen)
        val_loss, val_metrics, _ = evaluate_fusion_model(
            model, val_loader, criterion, device, use_amp
        )
        val_auc = val_metrics["auc_roc"]
        val_eer = val_metrics["eer"]

        mlflow.log_metrics(
            {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_auc": val_auc,
                "val_eer": val_eer,
                "val_accuracy": val_metrics["accuracy"],
            },
            step=step,
        )

        print(
            f"[{phase_label}] Epoch {local_epoch:02d}/{num_epochs:02d} (global {step:02d}) | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_AUC={val_auc:.4f} | val_EER={val_eer * 100:.2f}%",
            flush=True,
        )

        is_better = (val_auc > best_state["val_auc"] + 1e-4) or (
            abs(val_auc - best_state["val_auc"]) <= 1e-4 and val_loss < best_state["val_loss"]
        )
        if is_better:
            best_state["val_auc"] = val_auc
            best_state["val_loss"] = val_loss
            best_state["epoch"] = step
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": step,
                    "phase": phase_label,
                    "val_auc": val_auc,
                    "val_eer": val_eer,
                },
                checkpoint_path,
            )

    return step


def train_fusion_model(
    cfg: dict[str, Any],
    frozen_epochs: int = 10,
    finetune_epochs: int = 5,
    batch_size: int | None = None,
    lr_head: float = 3e-4,
    lr_finetune: float | None = None,
    checkpoint_path: Path = Path("checkpoints/best_fusion_model.pt"),
) -> dict[str, Any]:
    """Entraîne le Modèle C en 2 phases (figé + fine-tuning) avec suivi MLflow."""
    set_seed(int(cfg["project"]["seed"]))

    processed_dir = Path(cfg["paths"]["processed_data_dir"])
    train_ds = VoxSyncDataset(processed_dir / "train.csv", load_audio=True, load_video=True)
    val_ds = VoxSyncDataset(processed_dir / "val.csv", load_audio=True, load_video=True)
    test_ds = VoxSyncDataset(processed_dir / "test.csv", load_audio=True, load_video=True)

    # Batch size prudent (6 Go VRAM avec WavLM + ResNet-18 simultanément)
    bs = batch_size or min(int(cfg["training"]["batch_size"]), 8)
    ft_lr = lr_finetune or float(cfg["training"]["finetune_learning_rate"])
    weight_decay = float(cfg["training"]["weight_decay"])

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=0)

    want_cuda = cfg["hardware"]["device"] == "cuda"
    device = torch.device("cuda" if (want_cuda and torch.cuda.is_available()) else "cpu")
    use_amp = bool(cfg["hardware"]["mixed_precision"]) and device.type == "cuda"

    n_pos = int((train_ds.df["label"] == 1).sum())
    n_neg = int((train_ds.df["label"] == 0).sum())
    pos_weight_val = n_neg / max(n_pos, 1)
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)

    print(
        f"[INFO] Device={device} | AMP FP16={use_amp} | batch_size={bs} | pos_weight={pos_weight_val:.3f}",
        flush=True,
    )
    print("[INFO] Initialisation du Modèle C (WavLM + ResNet-18 + Cross-Attention) ...", flush=True)

    model = MultimodalFusionModel(
        freeze_backbones=True,
        fusion_dim=256,
        num_heads=4,
        dropout=0.3,
        pretrained=True,
    ).to(device)

    # Initialisation maline : on réutilise les poids du BiGRU vidéo déjà appris au Jour 4 si présent
    video_ckpt = Path("checkpoints/best_video_baseline.pt")
    if video_ckpt.exists():
        v_state = torch.load(video_ckpt, map_location=device, weights_only=True)["model_state_dict"]
        model.video_encoder.load_state_dict(v_state, strict=False)
        print("[INFO] Encodeur vidéo pré-initialisé depuis best_video_baseline.pt", flush=True)

    total_params = sum(p.numel() for p in model.parameters())
    phase1_trainable = [p for p in model.parameters() if p.requires_grad]
    print(
        f"[INFO] Phase 1 (backbones figés) : {sum(p.numel() for p in phase1_trainable):,} / "
        f"{total_params:,} paramètres entraînables",
        flush=True,
    )

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(cfg["paths"]["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["paths"]["mlflow_experiment_name"])

    best_state: dict[str, Any] = {"val_auc": -1.0, "val_loss": float("inf"), "epoch": 0}

    with mlflow.start_run(run_name="model-c-fusion-cross-attention"):
        mlflow.log_params(
            {
                "model": "Model-C-Multimodal-Fusion",
                "audio_backbone": "microsoft/wavlm-base-plus",
                "video_backbone": "resnet18",
                "fusion_type": "bidirectional-cross-attention+bilinear-sync",
                "batch_size": bs,
                "frozen_epochs": frozen_epochs,
                "finetune_epochs": finetune_epochs,
                "lr_head": lr_head,
                "lr_finetune": ft_lr,
                "pos_weight": round(pos_weight_val, 4),
                "mixed_precision": use_amp,
            }
        )

        # --- Phase 1 : Backbones figés ---
        opt1 = torch.optim.AdamW(phase1_trainable, lr=lr_head, weight_decay=weight_decay)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(1, frozen_epochs))
        step = _run_epochs(
            model, train_loader, val_loader, criterion, opt1, sched1, scaler,
            device, use_amp, frozen_epochs, 0, "Phase1-Figé", best_state, checkpoint_path,
        )

        # --- Phase 2 : Fine-tuning léger des couches hautes (lr = 1e-5) ---
        if finetune_epochs > 0:
            # Recharge le meilleur état de Phase 1 avant le fine-tuning
            ckpt1 = torch.load(checkpoint_path, map_location=device, weights_only=True)
            model.load_state_dict(ckpt1["model_state_dict"])
            model.unfreeze_top_layers()
            phase2_trainable = [p for p in model.parameters() if p.requires_grad]
            print(
                f"\n[INFO] Phase 2 (fine-tuning lr={ft_lr}) : "
                f"{sum(p.numel() for p in phase2_trainable):,} / {total_params:,} paramètres entraînables",
                flush=True,
            )
            opt2 = torch.optim.AdamW(phase2_trainable, lr=ft_lr, weight_decay=weight_decay)
            sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, finetune_epochs))
            _run_epochs(
                model, train_loader, val_loader, criterion, opt2, sched2, scaler,
                device, use_amp, finetune_epochs, step, "Phase2-FT", best_state, checkpoint_path,
            )

        # --- Évaluation finale sur TEST ---
        best_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(best_ckpt["model_state_dict"])
        test_loss, test_metrics, probs_by_cat = evaluate_fusion_model(
            model, test_loader, criterion, device, use_amp
        )

        mlflow.log_metrics(
            {
                "test_loss": test_loss,
                "test_auc": test_metrics["auc_roc"],
                "test_eer": test_metrics["eer"],
                "test_accuracy": test_metrics["accuracy"],
                "test_f1": test_metrics["f1"],
            }
        )
        mlflow.set_tag("best_checkpoint", str(checkpoint_path))

    print("\n=== Résultats Finaux Modèle C (Fusion Cross-Modale) sur TEST ===", flush=True)
    print(
        f"Meilleur checkpoint : {checkpoint_path} (epoch {best_ckpt['epoch']} - {best_ckpt['phase']})",
        flush=True,
    )
    print(f"Test AUC-ROC        : {test_metrics['auc_roc']:.4f}", flush=True)
    print(f"Test EER            : {test_metrics['eer'] * 100:.2f}%", flush=True)
    print(f"Test Accuracy@0.5   : {test_metrics['accuracy'] * 100:.2f}%", flush=True)
    print("\nProbabilité moyenne prédite 'Fake' par catégorie :", flush=True)
    for cat in sorted(probs_by_cat):
        vals = probs_by_cat[cat]
        print(f"  {cat:<22} : {np.mean(vals) * 100:5.1f}%  (n={len(vals)})", flush=True)

    return {
        "test_metrics": test_metrics,
        "probs_by_category": probs_by_cat,
        "checkpoint": str(checkpoint_path),
    }


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Entraîne le Modèle C (Fusion Cross-Modale).")
    parser.add_argument("--frozen-epochs", type=int, default=10, help="Époques Phase 1 (figé).")
    parser.add_argument("--finetune-epochs", type=int, default=5, help="Époques Phase 2 (fine-tune).")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size (4 sûr sur 6 Go VRAM en Phase 2).")
    args = parser.parse_args()

    train_fusion_model(
        cfg=cfg,
        frozen_epochs=args.frozen_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
