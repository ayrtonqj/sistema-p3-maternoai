"""
Pruebas de hipótesis estadísticas para comparación de modelos clínicos:
DeLong, McNemar, Wilcoxon y Bootstrap para intervalos de confianza al 95%.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import brier_score_loss, roc_auc_score


def delong_roc_test(
    y_true: np.ndarray,
    y_prob_a: np.ndarray,
    y_prob_b: np.ndarray
) -> tuple[float, float, float]:
    """
    Calcula la prueba de DeLong para comparar dos curvas ROC correlacionadas.
    Retorna (auc_a, auc_b, p_value).
    """
    y_true = np.asarray(y_true).astype(int)
    auc_a = float(roc_auc_score(y_true, y_prob_a))
    auc_b = float(roc_auc_score(y_true, y_prob_b))

    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    m, n = len(pos_idx), len(neg_idx)

    if m == 0 or n == 0:
        return auc_a, auc_b, 1.0

    # Funciones estructurales de colocación (placements)
    # V10[i] = (1/n) * sum_j I(X_i > Y_j)
    v10_a = np.mean(y_prob_a[pos_idx, None] > y_prob_a[neg_idx], axis=1)
    v10_b = np.mean(y_prob_b[pos_idx, None] > y_prob_b[neg_idx], axis=1)
    v01_a = np.mean(y_prob_a[pos_idx, None] < y_prob_a[neg_idx], axis=0)
    v01_b = np.mean(y_prob_b[pos_idx, None] < y_prob_b[neg_idx], axis=0)

    s10_a = np.var(v10_a, ddof=1) if m > 1 else 0
    s10_b = np.var(v10_b, ddof=1) if m > 1 else 0
    s10_ab = np.cov(v10_a, v10_b)[0, 1] if m > 1 else 0

    s01_a = np.var(v01_a, ddof=1) if n > 1 else 0
    s01_b = np.var(v01_b, ddof=1) if n > 1 else 0
    s01_ab = np.cov(v01_a, v01_b)[0, 1] if n > 1 else 0

    var_diff = (s10_a + s10_b - 2 * s10_ab) / m + (s01_a + s01_b - 2 * s01_ab) / n

    if var_diff <= 0:
        p_val = 1.0
    else:
        z = (auc_a - auc_b) / np.sqrt(var_diff)
        p_val = 2.0 * (1.0 - stats.norm.cdf(abs(z)))

    return auc_a, auc_b, float(p_val)


def mcnemar_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray
) -> tuple[float, float]:
    """
    Prueba de McNemar para evaluar diferencias pareadas en discordancia de errores de clasificación.
    Retorna (chi2_statistic, p_value).
    """
    y_true = np.asarray(y_true).astype(int)
    correct_a = (y_pred_a == y_true)
    correct_b = (y_pred_b == y_true)

    # b: correcto en A, incorrecto en B
    b = int(np.sum(correct_a & ~correct_b))
    # c: incorrecto en A, correcto en B
    c = int(np.sum(~correct_a & correct_b))

    if (b + c) == 0:
        return 0.0, 1.0

    # Corrección de continuidad de Edwards
    chi2 = ((abs(b - c) - 1) ** 2) / (b + c)
    p_val = float(1.0 - stats.chi2.cdf(chi2, df=1))
    return float(chi2), p_val


def wilcoxon_error_test(
    y_true: np.ndarray,
    y_prob_a: np.ndarray,
    y_prob_b: np.ndarray
) -> tuple[float, float]:
    """
    Prueba de rangos con signo de Wilcoxon sobre los errores absolutos |y - prob|.
    """
    err_a = np.abs(y_true - y_prob_a)
    err_b = np.abs(y_true - y_prob_b)
    diff = err_a - err_b
    diff_nonzero = diff[diff != 0]

    if len(diff_nonzero) < 10:
        return 0.0, 1.0

    # Tomar submuestra si N es muy grande para agilidad
    if len(diff_nonzero) > 5000:
        np.random.seed(42)
        diff_nonzero = np.random.choice(diff_nonzero, size=5000, replace=False)

    stat, p_val = stats.wilcoxon(diff_nonzero)
    return float(stat), float(p_val)


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstraps: int = 500,
    alpha: float = 0.05
) -> dict[str, tuple[float, float]]:
    """
    Calcula intervalos de confianza al 95% mediante remuestreo bootstrap no paramétrico.
    """
    rng = np.random.RandomState(42)
    n = len(y_true)
    auc_scores = []
    brier_scores = []

    for _ in range(n_bootstraps):
        indices = rng.randint(0, n, n)
        if len(np.unique(y_true[indices])) < 2:
            continue
        auc_scores.append(roc_auc_score(y_true[indices], y_prob[indices]))
        brier_scores.append(brier_score_loss(y_true[indices], y_prob[indices]))

    auc_lower = float(np.percentile(auc_scores, 100 * (alpha / 2)))
    auc_upper = float(np.percentile(auc_scores, 100 * (1 - alpha / 2)))

    brier_lower = float(np.percentile(brier_scores, 100 * (alpha / 2)))
    brier_upper = float(np.percentile(brier_scores, 100 * (1 - alpha / 2)))

    return {
        "roc_auc_ci95": (round(auc_lower, 4), round(auc_upper, 4)),
        "brier_ci95": (round(brier_lower, 4), round(brier_upper, 4)),
    }


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    clusters: np.ndarray,
    sample_weight: np.ndarray | None = None,
    n_bootstraps: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """
    Calcula intervalos de confianza al 95% mediante bootstrap por conglomerados (PSUs)
    para diseños muestrales complejos como ENDES, soportando ponderación muestral.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    clusters = np.asarray(clusters)
    sw = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None

    unique_clusters, inv = np.unique(clusters, return_inverse=True)
    cluster_indices = [np.where(inv == c_i)[0] for c_i in range(len(unique_clusters))]
    k = len(cluster_indices)
    if k < 2:
        return bootstrap_ci(y_true, y_prob, n_bootstraps=n_bootstraps, alpha=alpha)

    rng = np.random.RandomState(seed)
    auc_scores, brier_scores = [], []
    for _ in range(n_bootstraps):
        sampled_c = rng.randint(0, k, k)
        idx = np.concatenate([cluster_indices[c] for c in sampled_c])
        if len(np.unique(y_true[idx])) < 2:
            continue
        w_sub = sw[idx] if sw is not None else None
        auc_scores.append(roc_auc_score(y_true[idx], y_prob[idx], sample_weight=w_sub))
        brier_scores.append(brier_score_loss(y_true[idx], y_prob[idx], sample_weight=w_sub))

    if not auc_scores:
        return bootstrap_ci(y_true, y_prob, n_bootstraps=n_bootstraps, alpha=alpha)

    return {
        "roc_auc_ci95": (
            round(float(np.percentile(auc_scores, 100 * (alpha / 2))), 4),
            round(float(np.percentile(auc_scores, 100 * (1 - alpha / 2))), 4),
        ),
        "brier_ci95": (
            round(float(np.percentile(brier_scores, 100 * (alpha / 2))), 4),
            round(float(np.percentile(brier_scores, 100 * (1 - alpha / 2))), 4),
        ),
    }
