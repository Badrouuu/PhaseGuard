"""Métriques forensiques de référence : AUC-ROC et EER (Equal Error Rate)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> tuple[float, float]:
    """Calcule l'Equal Error Rate (EER) et le seuil associé.

    Rappel pédagogique :
    - FPR (False Positive Rate) : taux de vraies vidéos accusées à tort d'être fake.
    - FNR (False Negative Rate = 1 - TPR) : taux de deepfakes laissés passer.
    - L'EER est le point exact où FPR == FNR (plus il est proche de 0, meilleur est le modèle).
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr

    # Point le plus proche du croisement FPR == FNR
    diff = np.abs(fpr - fnr)
    idx = int(np.argmin(diff))
    eer = float(0.5 * (fpr[idx] + fnr[idx]))
    threshold = float(thresholds[idx])
    return eer, threshold


def compute_binary_metrics(
    y_true: np.ndarray | list[float],
    y_probs: np.ndarray | list[float],
) -> dict[str, float]:
    """Calcule AUC-ROC, EER, seuil EER, Accuracy@0.5 et F1@0.5."""
    y_true_arr = np.asarray(y_true, dtype=np.int32).reshape(-1)
    y_probs_arr = np.asarray(y_probs, dtype=np.float64).reshape(-1)

    if len(np.unique(y_true_arr)) < 2:
        # Sécurité si un mini-split ne contient qu'une seule classe
        return {
            "auc_roc": float("nan"),
            "eer": float("nan"),
            "eer_threshold": 0.5,
            "accuracy": float(accuracy_score(y_true_arr, (y_probs_arr >= 0.5).astype(int))),
            "f1": float("nan"),
        }

    auc = float(roc_auc_score(y_true_arr, y_probs_arr))
    eer, eer_threshold = compute_eer(y_true_arr, y_probs_arr)
    preds = (y_probs_arr >= 0.5).astype(int)

    return {
        "auc_roc": auc,
        "eer": eer,
        "eer_threshold": eer_threshold,
        "accuracy": float(accuracy_score(y_true_arr, preds)),
        "f1": float(f1_score(y_true_arr, preds, zero_division=0)),
    }
