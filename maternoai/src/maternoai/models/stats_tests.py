"""
Pruebas de hipótesis estadísticas para comparación de modelos clínicos:
DeLong, McNemar, Wilcoxon (contrastes pareados no ponderados exploratorios)
y Bootstrap / Bootstrap estratificado por conglomerados (V022 × V021 × V005)
para inferencia compatible con diseños muestrales complejos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, roc_auc_score
from statsmodels.stats.multitest import multipletests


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


def generate_stratified_cluster_boot_indices(
    strata: np.ndarray,
    clusters: np.ndarray,
    n_bootstraps: int = 1000,
    seed: int = 42,
    lonely_psu: str = "pool",
) -> tuple[list[np.ndarray], dict[str, int]]:
    """
    Genera índices de remuestreo bootstrap estratificado por conglomerados (V022 × V021).

    Parámetros de lonely PSU (estratos con K_h == 1 conglomerado):
    - lonely_psu='pool': agrupa todos los conglomerados solitarios en un pseudo-estrato residual
      para estimar varianza inter-conglomerado sin anular su contribución.
    - lonely_psu='certainty': conserva los estratos solitarios como unidades de certeza (sin
      contribución adicional a la varianza de muestreo entre PSU dentro de estrato).
    """
    strata_arr = np.asarray(strata)
    clusters_arr = np.asarray(clusters)
    df_sc = pd.DataFrame({"s": strata_arr, "c": clusters_arr, "i": np.arange(len(strata_arr))})

    multi_strata: list[list[np.ndarray]] = []
    lonely_clusters: list[np.ndarray] = []
    n_strata_total = 0
    n_lonely_strata = 0

    for _, grp_s in df_sc.groupby("s", sort=False):
        n_strata_total += 1
        c_list = [grp_c["i"].to_numpy() for _, grp_c in grp_s.groupby("c", sort=False)]
        if len(c_list) >= 2:
            multi_strata.append(c_list)
        else:
            n_lonely_strata += 1
            lonely_clusters.extend(c_list)

    certainty_idx = np.concatenate(lonely_clusters) if (lonely_psu == "certainty" and lonely_clusters) else None
    if lonely_psu == "pool":
        if len(lonely_clusters) >= 2:
            multi_strata.append(lonely_clusters)
        elif len(lonely_clusters) == 1:
            certainty_idx = lonely_clusters[0]

    rng = np.random.RandomState(seed)
    boot_indices: list[np.ndarray] = []
    for _ in range(n_bootstraps):
        parts = []
        for c_list in multi_strata:
            k = len(c_list)
            chosen = rng.randint(0, k, k)
            for idx_c in chosen:
                parts.append(c_list[idx_c])
        if certainty_idx is not None:
            parts.append(certainty_idx)
        boot_indices.append(np.concatenate(parts))

    meta = {
        "n_strata_total": n_strata_total,
        "n_multi_psu_strata": n_strata_total - n_lonely_strata,
        "n_lonely_strata": n_lonely_strata,
        "n_clusters_total": int(df_sc["c"].nunique()),
    }
    return boot_indices, meta


def stratified_cluster_bootstrap_paired_test(
    y_true: np.ndarray,
    y_prob_a: np.ndarray,
    y_prob_b: np.ndarray,
    strata: np.ndarray,
    clusters: np.ndarray,
    sample_weight: np.ndarray | None = None,
    n_bootstraps: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    lonely_psu: str = "pool",
    boot_indices: list[np.ndarray] | None = None,
) -> dict[str, float | tuple[float, float]]:
    """
    Contraste pareado compatible con diseño muestral complejo (V022 × V021 × V005)
    para comparar ΔW-AUC y ΔW-Brier entre dos modelos sobre la misma muestra.
    """
    yt = np.asarray(y_true).astype(int)
    pa = np.asarray(y_prob_a, dtype=float)
    pb = np.asarray(y_prob_b, dtype=float)
    sw = np.asarray(sample_weight, dtype=float) if sample_weight is not None else np.ones(len(yt), dtype=float)
    sw = sw / max(float(sw.mean()), 1e-12)

    if boot_indices is None:
        boot_indices, _ = generate_stratified_cluster_boot_indices(
            strata, clusters, n_bootstraps=n_bootstraps, seed=seed, lonely_psu=lonely_psu
        )

    pt_auc_a = float(roc_auc_score(yt, pa, sample_weight=sw))
    pt_auc_b = float(roc_auc_score(yt, pb, sample_weight=sw))
    pt_brier_a = float(brier_score_loss(yt, pa, sample_weight=sw))
    pt_brier_b = float(brier_score_loss(yt, pb, sample_weight=sw))

    d_auc, d_brier = [], []
    for idx in boot_indices:
        yb = yt[idx]
        if len(np.unique(yb)) < 2:
            continue
        wb = sw[idx]
        wb = wb / max(float(wb.mean()), 1e-12)
        d_auc.append(roc_auc_score(yb, pa[idx], sample_weight=wb) - roc_auc_score(yb, pb[idx], sample_weight=wb))
        d_brier.append(brier_score_loss(yb, pa[idx], sample_weight=wb) - brier_score_loss(yb, pb[idx], sample_weight=wb))

    d_auc_arr = np.asarray(d_auc, dtype=float)
    d_brier_arr = np.asarray(d_brier, dtype=float)
    p_auc = float(min(1.0, 2.0 * min(np.mean(d_auc_arr <= 0), np.mean(d_auc_arr >= 0))))
    p_brier = float(min(1.0, 2.0 * min(np.mean(d_brier_arr <= 0), np.mean(d_brier_arr >= 0))))

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    return {
        "delta_w_auc": round(pt_auc_a - pt_auc_b, 4),
        "delta_w_auc_ci95": (round(float(np.percentile(d_auc_arr, lo_q)), 4), round(float(np.percentile(d_auc_arr, hi_q)), 4)),
        "p_boot_w_auc": round(p_auc, 4),
        "delta_w_brier": round(pt_brier_a - pt_brier_b, 4),
        "delta_w_brier_ci95": (round(float(np.percentile(d_brier_arr, lo_q)), 4), round(float(np.percentile(d_brier_arr, hi_q)), 4)),
        "p_boot_w_brier": round(p_brier, 4),
    }


def survey_pairwise_holm_matrix(
    y_true: np.ndarray,
    probs_map: dict[str, np.ndarray],
    strata: np.ndarray,
    clusters: np.ndarray,
    sample_weight: np.ndarray | None = None,
    n_bootstraps: int = 1000,
    seed: int = 42,
    lonely_psu: str = "pool",
) -> list[dict]:
    """
    Construye la matriz pareada completa (10 pares entre M1–M5) bajo diseño muestral complejo
    (V022 × V021 × V005) con ajuste de Holm-Bonferroni para ΔW-AUC y ΔW-Brier.
    """
    codes = list(probs_map.keys())
    boot_indices, _ = generate_stratified_cluster_boot_indices(
        strata, clusters, n_bootstraps=n_bootstraps, seed=seed, lonely_psu=lonely_psu
    )
    rows = []
    for i in range(len(codes)):
        for j in range(i + 1, len(codes)):
            c1, c2 = codes[i], codes[j]
            res = stratified_cluster_bootstrap_paired_test(
                y_true,
                probs_map[c2],
                probs_map[c1],
                strata=strata,
                clusters=clusters,
                sample_weight=sample_weight,
                n_bootstraps=n_bootstraps,
                seed=seed,
                lonely_psu=lonely_psu,
                boot_indices=boot_indices,
            )
            rows.append({
                "pair": f"{c2} vs. {c1}",
                **res,
            })

    p_aucs = [r["p_boot_w_auc"] for r in rows]
    p_briers = [r["p_boot_w_brier"] for r in rows]
    _, holm_auc, _, _ = multipletests(p_aucs, method="holm")
    _, holm_brier, _, _ = multipletests(p_briers, method="holm")
    for idx, r in enumerate(rows):
        r["p_holm_w_auc"] = round(float(holm_auc[idx]), 4)
        r["p_holm_w_brier"] = round(float(holm_brier[idx]), 4)
    return rows
