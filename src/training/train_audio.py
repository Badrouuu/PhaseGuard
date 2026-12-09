"""Entraînement de la Baseline A (Audio seul : WavLM-base+ figé + MLP) avec suivi MLflow.

Usage :
  python -m src.training.train_audio
  python -m src.training.train_audio --epochs 15 --batch-size 8
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import load_config
from src.data.dataset import VoxSyncDataset
from src.models.audio_baseline import AudioBaselineModel
from src.training.metrics import compute_binary_metrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_audio_model(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, dict[str, float], dict[str, list[float]]]:
    """Évalue le modèle sur un DataLoader et renvoie (loss, métriques, scores par catégorie)."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_labels: list[float] = []
    all_probs: list[float] = []
    probs_by_category: dict[str, list[float]] = {}

    for batch in loader:
        audio = batch["audio"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(audio)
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


def train_audio_baseline(
    cfg: dict[str, Any],
    epochs: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    backbone_name: str = "microsoft/wavlm-base-plus",
    checkpoint_path: Path = Path("checkpoints/best_audio_baseline.pt"),
) -> dict[str, Any]:
    """Boucle d'entraînement complète de la Baseline A avec logging MLflow."""
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    processed_dir = Path(cfg["paths"]["processed_data_dir"])
    train_ds = VoxSyncDataset(processed_dir / "train.csv", load_audio=True, load_video=False)
    val_ds = VoxSyncDataset(processed_dir / "val.csv", load_audio=True, load_video=False)
    test_ds = VoxSyncDataset(processed_dir / "test.csv", load_audio=True, load_video=False)

    bs = batch_size or int(cfg["training"]["batch_size"])
    max_epochs = epochs or int(cfg["training"]["max_epochs"])
    learning_rate = lr or float(cfg["training"]["learning_rate"])
    weight_decay = float(cfg["training"]["weight_decay"])

    # num_workers=0 sous Windows évite le coût de spawn sur petits datasets locaux
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=0)

    want_cuda = cfg["hardware"]["device"] == "cuda"
    device = torch.device("cuda" if (want_cuda and torch.cuda.is_available()) else "cpu")
    use_amp = bool(cfg["hardware"]["mixed_precision"]) and device.type == "cuda"

    # Pondération automatique pour compenser le déséquilibre 25% Real / 75% Fake
    n_pos = int((train_ds.df["label"] == 1).sum())
    n_neg = int((train_ds.df["label"] == 0).sum())
    pos_weight_val = n_neg / max(n_pos, 1)
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)

    print(f"[INFO] Device={device} | AMP FP16={use_amp} | pos_weight={pos_weight_val:.3f}")
    print(f"[INFO] Chargement du backbone figé : {backbone_name} ...")

    model = AudioBaselineModel(
        backbone_name=backbone_name,
        freeze_backbone=True,
        hidden_dim=256,
        dropout=0.3,
        pretrained=True,
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in trainable_params)
    print(
        f"[INFO] Paramètres totaux : {total_params:,} | "
        f"Entraînables (tête MLP) : {n_trainable:,} ({100.0 * n_trainable / total_params:.2f} %)"
    )

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(cfg["paths"]["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["paths"]["mlflow_experiment_name"])

    best_score = -1.0
    best_val_loss = float("inf")

    with mlflow.start_run(run_name="baseline-a-audio-wavlm"):
        mlflow.log_params(
            {
                "model": "Baseline-A-Audio",
                "backbone": backbone_name,
                "freeze_backbone": True,
                "batch_size": bs,
                "epochs": max_epochs,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "pos_weight": round(pos_weight_val, 4),
                "mixed_precision": use_amp,
                "device": str(device),
                "train_windows": len(train_ds),
                "val_windows": len(val_ds),
                "test_windows": len(test_ds),
                "trainable_params": n_trainable,
            }
        )

        for epoch in range(1, max_epochs + 1):
            model.train()
            running_loss = 0.0
            seen = 0

            for batch in train_loader:
                audio = batch["audio"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(audio)
                    loss = criterion(logits, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                running_loss += float(loss.item()) * labels.size(0)
                seen += labels.size(0)

            scheduler.step()
            train_loss = running_loss / max(1, seen)

            val_loss, val_metrics, _ = evaluate_audio_model(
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
                step=epoch,
            )

            print(
                f"Epoch {epoch:02d}/{max_epochs:02d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_AUC={val_auc:.4f} | val_EER={val_eer * 100:.2f}%"
            )

            # Sauvegarde du meilleur checkpoint (meilleur val_AUC, départagé par val_loss)
            is_better = (val_auc > best_score + 1e-4) or (
                abs(val_auc - best_score) <= 1e-4 and val_loss < best_val_loss
            )
            if is_better:
                best_score = val_auc
                best_val_loss = val_loss
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "backbone_name": backbone_name,
                        "epoch": epoch,
                        "val_auc": val_auc,
                        "val_eer": val_eer,
                    },
                    checkpoint_path,
                )

        # --- Évaluation finale sur le split TEST (locuteurs jamais vus) ---
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        test_loss, test_metrics, probs_by_cat = evaluate_audio_model(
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

    print("\n=== Résultats Finaux Baseline A (Audio seul) sur TEST ===")
    print(f"Meilleur checkpoint : {checkpoint_path} (epoch {ckpt['epoch']})")
    print(f"Test AUC-ROC        : {test_metrics['auc_roc']:.4f}")
    print(f"Test EER            : {test_metrics['eer'] * 100:.2f}%")
    print(f"Test Accuracy@0.5   : {test_metrics['accuracy'] * 100:.2f}%")
    print("\nProbabilité moyenne prédite 'Fake' par catégorie :")
    for cat in sorted(probs_by_cat):
        vals = probs_by_cat[cat]
        print(f"  {cat:<22} : {np.mean(vals) * 100:5.1f}%  (n={len(vals)})")

    return {
        "test_metrics": test_metrics,
        "probs_by_category": probs_by_cat,
        "checkpoint": str(checkpoint_path),
    }


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Entraîne la Baseline A (Audio seul - WavLM).")
    parser.add_argument("--epochs", type=int, default=15, help="Nombre d'époques.")
    parser.add_argument("--batch-size", type=int, default=None, help="Taille de batch.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate de la tête MLP.")
    args = parser.parse_args()

    train_audio_baseline(cfg=cfg, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
