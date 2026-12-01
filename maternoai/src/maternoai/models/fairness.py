"""
Módulo de evaluación de equidad algorítmica (Fairness) y disparidad territorial.
Analiza brechas de desempeño entre ámbito rural/urbano y macro-regiones peruanas.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, recall_score, roc_auc_score


def evaluate_fairness_rural_urban(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    is_rural: np.ndarray,
    threshold: float = 0.50
) -> dict[str, Any]:
    """
    Evalúa paridad estadística, igualdad de oportunidad y ratio de disparidad
    entre poblaciones rurales y urbanas.
    """
    y_pred = (y_prob >= threshold).astype(int)

    # Máscaras
    rural_mask = (is_rural == 1)
    urban_mask = (is_rural == 0)

    # TPR (Sensibilidad / Equal Opportunity)
    tpr_rural = float(recall_score(y_true[rural_mask], y_pred[rural_mask], zero_division=0))
    tpr_urban = float(recall_score(y_true[urban_mask], y_pred[urban_mask], zero_division=0))

    disparity_ratio = float(tpr_rural / tpr_urban) if tpr_urban > 0 else 1.0

    # Tasa de selección positiva (Statistical Parity)
    selection_rural = float(np.mean(y_pred[rural_mask]))
    selection_urban = float(np.mean(y_pred[urban_mask]))
    stat_parity_diff = float(selection_rural - selection_urban)

    # AUC por subgrupo
    auc_rural = float(roc_auc_score(y_true[rural_mask], y_prob[rural_mask])) if len(np.unique(y_true[rural_mask])) > 1 else 0.5
    auc_urban = float(roc_auc_score(y_true[urban_mask], y_prob[urban_mask])) if len(np.unique(y_true[urban_mask])) > 1 else 0.5

    return {
        "tpr_rural": round(tpr_rural, 4),
        "tpr_urban": round(tpr_urban, 4),
        "disparity_ratio_tpr": round(disparity_ratio, 4),
        "statistical_parity_diff": round(stat_parity_diff, 4),
        "auc_rural": round(auc_rural, 4),
        "auc_urban": round(auc_urban, 4),
        "fairness_compliant": bool(0.80 <= disparity_ratio <= 1.25),  # Regla del 80% de equidad
    }


def evaluate_regional_fairness(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray
) -> pd.DataFrame:
    """
    Desglosa el desempeño del modelo (AUC, Brier, Sensibilidad) por cada región natural.
    """
    results = []
    regiones = ["Costa", "Sierra", "Selva", "Lima"]

    for reg in regiones:
        col = f"region_{reg}"
        if col in df.columns:
            mask = (df[col] == 1)
        elif "region_natural" in df.columns:
            mask = (df["region_natural"] == reg)
        else:
            continue

        n_sub = int(np.sum(mask))
        if n_sub < 50:
            continue

        y_sub_true = y_true[mask]
        y_sub_prob = y_prob[mask]

        if len(np.unique(y_sub_true)) < 2:
            continue

        auc = roc_auc_score(y_sub_true, y_sub_prob)
        brier = brier_score_loss(y_sub_true, y_sub_prob)
        tpr = recall_score(y_sub_true, (y_sub_prob >= 0.5).astype(int), zero_division=0)

        results.append({
            "region": reg,
            "n_muestras": n_sub,
            "prevalencia": round(float(y_sub_true.mean() * 100), 2),
            "roc_auc": round(float(auc), 4),
            "brier_score": round(float(brier), 4),
            "sensibilidad": round(float(tpr), 4),
        })

    return pd.DataFrame(results)
