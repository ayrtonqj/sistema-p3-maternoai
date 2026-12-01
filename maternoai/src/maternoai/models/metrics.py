"""
Módulo de cálculo de métricas de rendimiento clínico, calibración y curvas de decisión (DCA).
Cumple con las especificaciones de TRIPOD+AI y el protocolo INV-03.
"""

from __future__ import annotations

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)


def compute_clinical_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    sample_weight: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Calcula el vector completo de métricas clínicas y estadísticas de discriminación y calibración.
    Soporta ponderación muestral compleja opcional (`sample_weight`).
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    sw = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1], sample_weight=sw).ravel()

    roc_auc = float(roc_auc_score(y_true, y_prob, sample_weight=sw))
    pr_auc = float(average_precision_score(y_true, y_prob, sample_weight=sw))
    sensibilidad = float(recall_score(y_true, y_pred, sample_weight=sw, zero_division=0))
    especificidad = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(f1_score(y_true, y_pred, sample_weight=sw, zero_division=0))
    brier = float(brier_score_loss(y_true, y_prob, sample_weight=sw))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred, sample_weight=sw))

    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "sensibilidad": round(sensibilidad, 4),
        "especificidad": round(especificidad, 4),
        "f1_score": round(f1, 4),
        "brier_score": round(brier, 4),
        "balanced_accuracy": round(bal_acc, 4),
    }


def compute_dca_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calcula el Beneficio Neto Clínico (Decision Curve Analysis - DCA)
    frente a las estrategias 'Tratar a Todos' y 'Tratar a Nadie'.
    """
    if thresholds is None:
        thresholds = np.linspace(0.02, 0.60, 50)

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    N = len(y_true)
    prevalence = float(y_true.mean())

    net_benefits_model = []
    net_benefits_all = []

    for pt in thresholds:
        w = pt / (1.0 - pt)
        y_pred = (y_prob >= pt).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        nb_model = (tp / N) - (fp / N) * w
        net_benefits_model.append(nb_model)

        # Tratar a todos
        nb_all = prevalence - (1.0 - prevalence) * w
        net_benefits_all.append(nb_all)

    return thresholds, np.array(net_benefits_model), np.array(net_benefits_all)


def compute_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """Retorna las fracciones de positivos y probabilidades medias por decil."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    return prob_true, prob_pred
