# -*- coding: utf-8 -*-
"""
Análisis complementarios Nivel 8 (Q1) para MaternoAI (revisión por pares FON-01 a FON-07):
1. Partición departamental alternativa con balance estricto de ruralidad (~28% en Train/Val/Test)
   y cobertura mínima de >=2 departamentos por cada macrorregión natural (Costa, Sierra, Selva)
   en Validación y Prueba (FON-01).
2. Límites formales de Manski (peor/mejor caso) y análisis de sensibilidad paramétrico MNAR
   (tipping-point OR_MNAR = 1.0, 1.5, 2.0, 3.0) sobre el universo elegible completo N = 17.608
   (17.138 incluidas + 470 excluidas) (FON-02).
3. Calibración profunda e impacto de ponderación muestral (FON-04):
   - IC 95 % por bootstrap estratificado por conglomerados (V022×V021) para pendiente e intercepto
     global y por área (Rural vs. Urbano).
   - Recalibración Platt estratificada por área (Val -> Test) evaluada en Rural, Urbano y Puno.
   - Sensibilidad con entrenamiento ponderado por pesos muestrales (V005 normalizados) en M1, M2, M3 y M5.
4. Desagregación epidemiológica exacta de Q220A (BPN <2.500 g, Q220A=8m, Q220A<=7m) Rural vs. Urbano
   (explicación empírica de inversión de DR en FON-07), IC 95 % estratificados para Tabla C2 (Q220A<=7m),
   tasas TPR Urbano + IC 95 % pre/post mitigación de umbral rural (*leveling down*, FON-03),
   y R² de Cox-Snell empírico observado + tamaño muestral de Riley (2020) con DEFF (FON-06).

Exporta resultados en Articulo-Cientifico/system_results_nivel8.json.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("pgmpy").setLevel(logging.WARNING)
logging.getLogger("maternoai").setLevel(logging.WARNING)

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from statsmodels.stats.multitest import multipletests

current_dir = Path(__file__).resolve().parent
maternoai_root = current_dir.parent
repo_root = maternoai_root.parent
src_dir = maternoai_root / "src"
for p in [str(src_dir), str(current_dir)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from maternoai.config import (
    ACCESS_VULNERABILITY_TARGET,
    ARTIFACTS_DIR,
    BASELINE_CLINICAL_FEATURES,
    PRIMARY_CLINICAL_TARGET,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
)
from maternoai.etl.endes_loader import DEPARTAMENTO_V024_MAP


def _safe_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _v024_to_departamento(v) -> str:
    if pd.isna(v):
        return "Lima"
    return DEPARTAMENTO_V024_MAP.get(int(v), str(v))
from maternoai.etl.preprocessing import build_preprocessor
from maternoai.models.calibrator import ProbabilityCalibrator, compute_calibration_diagnostics
from maternoai.models.stats_tests import (
    generate_stratified_cluster_boot_indices,
    survey_pairwise_holm_matrix,
)
from maternoai.models.training_orchestrator import CalibratedModelWrapper, split_development_and_test
from run_nivel3_analyses import (
    STRICT_T0_FEATURES,
    build_estimator_from_hp,
    eval_threshold_metrics,
    fit_platt_oof_and_predict_multi,
    select_youden_threshold,
)


def load_task_hps() -> tuple[dict[str, dict], dict[str, dict]]:
    """Carga los mejores hiperparámetros Optuna reales para Tarea A y Tarea B desde system_results_nivel2.json."""
    n2_path = repo_root / "Articulo-Cientifico" / "system_results_nivel2.json"
    if n2_path.exists():
        n2 = json.loads(n2_path.read_text(encoding="utf-8"))
        hp_a = {r["codigo"]: r["hiperparametros"] for r in n2["task_a_morbilidad"]["manifest"]["results"]}
        hp_b = {r["codigo"]: r["hiperparametros"] for r in n2["task_b_acceso_cpn"]["manifest"]["results"]}
        return hp_a, hp_b
    empty = {k: {} for k in ("M1", "M2", "M3", "M5")}
    return empty, empty


def compute_calib_slope_intercept(y: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Calcula intercepto y pendiente de calibración logística y ~ logit(p) vía Newton-Raphson 1D exacto."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    lp = logit(p)
    if len(np.unique(y)) < 2 or np.std(lp) < 1e-9:
        return float("nan"), float("nan")
    b0 = 0.0
    b1 = 1.0
    for _ in range(15):
        eta = np.clip(b0 + b1 * lp, -20.0, 20.0)
        mu = expit(eta)
        w = np.maximum(mu * (1.0 - mu), 1e-9)
        r = y - mu
        g0 = float(np.sum(r))
        g1 = float(np.sum(r * lp))
        h00 = float(np.sum(w))
        h01 = float(np.sum(w * lp))
        h11 = float(np.sum(w * lp * lp))
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            break
        db0 = (h11 * g0 - h01 * g1) / det
        db1 = (-h01 * g0 + h00 * g1) / det
        b0 += db0
        b1 += db1
        if abs(db0) < 1e-7 and abs(db1) < 1e-7:
            break
    return float(b1), float(b0)


def compute_cox_snell_r2(y: np.ndarray, probs: np.ndarray) -> dict:
    """Calcula R² de Cox-Snell y Nagelkerke reales del modelo calibrado en el conjunto evaluado."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    p_null = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
    ll_mod = float(np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    ll_null = float(np.sum(y * np.log(p_null) + (1.0 - y) * np.log(1.0 - p_null)))
    n = len(y)
    r2_cs = 1.0 - float(np.exp(-2.0 * (ll_mod - ll_null) / max(n, 1)))
    r2_cs_max = 1.0 - float(np.exp(2.0 * ll_null / max(n, 1)))
    r2_nag = r2_cs / max(r2_cs_max, 1e-9)
    return {
        "ll_model": round(ll_mod, 2),
        "ll_null": round(ll_null, 2),
        "r2_cox_snell": round(r2_cs, 4),
        "r2_nagelkerke": round(r2_nag, 4),
        "prevalence": round(p_null, 4),
    }


def riley_n1_n2_deff(
    prev: float,
    p_preds: int,
    r2_cs_adj: float,
    deff: float,
    delta: float = 0.05,
    shrinkage: float = 0.90,
) -> dict:
    """Fórmula de Riley et al. (2020) Ec. (1) corregida por ln(1 - R²_CS_adj / S) y DEFF."""
    n1 = ((1.96 / delta) ** 2) * prev * (1.0 - prev)
    r2_eff = max(float(r2_cs_adj), 1e-4)
    denom = (shrinkage - 1.0) * np.log(1.0 - r2_eff / shrinkage)
    n2 = float(p_preds / max(denom, 1e-9))
    epv = (n2 * prev) / max(p_preds, 1)
    return {
        "n1_base": int(np.ceil(n1)),
        "n1_deff": int(np.ceil(n1 * deff)),
        "n2_base": int(np.ceil(n2)),
        "n2_deff": int(np.ceil(n2 * deff)),
        "epv_at_n2": round(epv, 2),
        "r2_cs_adj_used": round(r2_eff, 4),
    }


def fast_w_auc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    """ROC-AUC ponderado exacto en NumPy puro (manejo exacto de empates; ~100x más rápido que sklearn)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    w = np.asarray(w, dtype=float)
    order = np.argsort(p, kind="mergesort")
    p_s, y_s, w_s = p[order], y[order], w[order]
    diff = np.diff(p_s) > 1e-15
    if np.all(diff):
        w0 = np.cumsum((1.0 - y_s) * w_s)
        den = np.sum(y_s * w_s) * w0[-1]
        return float(np.sum(y_s * w_s * w0) / max(den, 1e-15))
    split_idx = np.flatnonzero(diff) + 1
    bounds = np.concatenate(([0], split_idx, [len(p_s)]))
    w0_bin = np.add.reduceat((1.0 - y_s) * w_s, bounds[:-1])
    w1_bin = np.add.reduceat(y_s * w_s, bounds[:-1])
    cum0_before = np.cumsum(w0_bin) - w0_bin
    num = np.sum(w1_bin * (cum0_before + 0.5 * w0_bin))
    den = np.sum(w1_bin) * np.sum(w0_bin)
    return float(num / max(den, 1e-15))


def fast_w_brier(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    """Brier Score ponderado en NumPy."""
    return float(np.average((np.asarray(y, dtype=float) - np.asarray(p, dtype=float)) ** 2, weights=w))


def fast_survey_pairwise_holm(
    y_true: np.ndarray,
    probs_map: dict[str, np.ndarray],
    boot_indices: list[np.ndarray],
    sample_weight: np.ndarray,
) -> list[dict]:
    """Comparación pareada por diseño muestral complejo con corrección Holm-Bonferroni usando fast_w_auc/fast_w_brier."""
    y = np.asarray(y_true, dtype=float)
    sw = np.asarray(sample_weight, dtype=float)
    sw = sw / np.mean(sw)
    codes = list(probs_map.keys())
    auc_obs = {c: fast_w_auc(y, probs_map[c], sw) for c in codes}
    bs_obs = {c: fast_w_brier(y, probs_map[c], sw) for c in codes}

    boot_aucs = {c: [] for c in codes}
    boot_bs = {c: [] for c in codes}
    for idx in boot_indices:
        yb, swb = y[idx], sw[idx]
        if len(np.unique(yb)) < 2:
            continue
        for c in codes:
            pb = probs_map[c][idx]
            boot_aucs[c].append(fast_w_auc(yb, pb, swb))
            boot_bs[c].append(fast_w_brier(yb, pb, swb))

    rows = []
    for i in range(len(codes)):
        for j in range(i + 1, len(codes)):
            a, b = codes[i], codes[j]
            da = np.asarray(boot_aucs[a]) - np.asarray(boot_aucs[b])
            db = np.asarray(boot_bs[a]) - np.asarray(boot_bs[b])
            p_a = float(min(1.0, 2.0 * min((da <= 0).mean(), (da >= 0).mean()))) if len(da) > 0 else 1.0
            p_b = float(min(1.0, 2.0 * min((db <= 0).mean(), (db >= 0).mean()))) if len(db) > 0 else 1.0
            rows.append({
                "pair": f"{a} vs. {b}",
                "delta_w_auc": round(auc_obs[a] - auc_obs[b], 4),
                "delta_w_auc_ci95": [round(float(np.percentile(da, 2.5)), 4), round(float(np.percentile(da, 97.5)), 4)],
                "p_boot_auc": round(p_a, 6),
                "delta_w_brier": round(bs_obs[a] - bs_obs[b], 4),
                "delta_w_brier_ci95": [round(float(np.percentile(db, 2.5)), 4), round(float(np.percentile(db, 97.5)), 4)],
                "p_boot_brier": round(p_b, 6),
            })
    if rows:
        _, ha, _, _ = multipletests([r["p_boot_auc"] for r in rows], method="holm")
        _, hb, _, _ = multipletests([r["p_boot_brier"] for r in rows], method="holm")
        for r, pa_h, pb_h in zip(rows, ha, hb):
            r["p_holm_auc"] = round(float(pa_h), 6)
            r["p_holm_brier"] = round(float(pb_h), 6)
    return rows


def eval_full_weighted_and_calib_ci(
    df_sub: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    thr: float,
    boot_indices: list[np.ndarray],
) -> dict:
    """Evalúa AUC, W-AUC, W-Brier, ECE, Pendiente e Intercepto con IC 95 % estratificados V022×V021."""
    sw = df_sub["factor_ponderacion"].to_numpy(dtype=float)
    sw = sw / np.mean(sw)
    rural = df_sub["area_residencia_rural"].to_numpy() == 1

    auc_u = float(roc_auc_score(y_true, probs))
    auc_w = float(roc_auc_score(y_true, probs, sample_weight=sw))
    pr_u = float(average_precision_score(y_true, probs))
    bs_u = float(brier_score_loss(y_true, probs))
    bs_w = float(brier_score_loss(y_true, probs, sample_weight=sw))
    ece_u = float(compute_calibration_diagnostics(y_true, probs, n_bins=10)["ece"])
    sl_g, it_g = compute_calib_slope_intercept(y_true, probs)
    sl_r, it_r = compute_calib_slope_intercept(y_true[rural], probs[rural])
    sl_u, it_u = compute_calib_slope_intercept(y_true[~rural], probs[~rural])

    pred = (probs >= thr).astype(int)
    tpr_r = float(pred[rural & (y_true == 1)].mean())
    tpr_u = float(pred[~rural & (y_true == 1)].mean())
    sp_r = float(pred[rural].mean())
    sp_u = float(pred[~rural].mean())

    w_auc_b, w_bs_b, sl_gb, it_gb, sl_rb, sl_ub, tpr_rb, tpr_ub, dr_b, dsp_b = (
        [] for _ in range(10)
    )
    for idx in boot_indices:
        yb, pb, swb, rb = y_true[idx], probs[idx], sw[idx], rural[idx]
        if len(np.unique(yb)) < 2:
            continue
        w_auc_b.append(fast_w_auc(yb, pb, swb))
        w_bs_b.append(fast_w_brier(yb, pb, swb))
        sg, ig = compute_calib_slope_intercept(yb, pb)
        if not np.isnan(sg):
            sl_gb.append(sg)
            it_gb.append(ig)
        if yb[rb].sum() >= 3 and (yb[rb] == 0).sum() >= 3:
            sr, _ = compute_calib_slope_intercept(yb[rb], pb[rb])
            if not np.isnan(sr):
                sl_rb.append(sr)
        if yb[~rb].sum() >= 3 and (yb[~rb] == 0).sum() >= 3:
            su, _ = compute_calib_slope_intercept(yb[~rb], pb[~rb])
            if not np.isnan(su):
                sl_ub.append(su)
        pred_b = (pb >= thr).astype(int)
        if yb[rb].sum() > 0 and yb[~rb].sum() > 0:
            tr = float(pred_b[rb & (yb == 1)].mean())
            tu = float(pred_b[~rb & (yb == 1)].mean())
            tpr_rb.append(tr)
            tpr_ub.append(tu)
            if tu > 0:
                dr_b.append(tr / tu)
            dsp_b.append(float(pred_b[rb].mean() - pred_b[~rb].mean()))

    def _ci(arr: list[float]) -> list[float]:
        if not arr:
            return [float("nan"), float("nan")]
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]

    return {
        "n": int(len(y_true)),
        "pos": int(y_true.sum()),
        "prev_pct": round(float(y_true.mean()) * 100.0, 2),
        "thr": round(float(thr), 4),
        "roc_auc": round(auc_u, 4),
        "pr_auc": round(pr_u, 4),
        "brier": round(bs_u, 4),
        "ece": round(ece_u, 4),
        "w_auc": round(auc_w, 4),
        "w_auc_ci95": _ci(w_auc_b),
        "w_brier": round(bs_w, 4),
        "w_brier_ci95": _ci(w_bs_b),
        "slope_global": round(sl_g, 4),
        "slope_global_ci95": _ci(sl_gb),
        "intercept_global": round(it_g, 4),
        "intercept_global_ci95": _ci(it_gb),
        "slope_rural": round(sl_r, 4),
        "slope_rural_ci95": _ci(sl_rb),
        "slope_urban": round(sl_u, 4),
        "slope_urban_ci95": _ci(sl_ub),
        "tpr_rural": round(tpr_r, 4),
        "tpr_rural_ci95": _ci(tpr_rb),
        "tpr_urban": round(tpr_u, 4),
        "tpr_urban_ci95": _ci(tpr_ub),
        "dr": round(tpr_r / max(tpr_u, 1e-9), 4),
        "dr_ci95": _ci(dr_b),
        "delta_sp": round(sp_r - sp_u, 4),
        "delta_sp_ci95": _ci(dsp_b),
        "youden_metrics": eval_threshold_metrics(y_true, probs, thr),
    }


def find_balanced_rurality_split(df: pd.DataFrame) -> dict:
    """
    Encuentra de manera determinista una partición departamental (Train / Val / Test)
    donde Val y Test incluyan cada una >= 2 departamentos predominantemente de Costa,
    >= 2 de Sierra y >= 2 de Selva, con ruralidad equilibrada cercana al 28,07 % nacional.
    """
    dstats = (
        df.groupby("departamento")
        .agg(
            n=("morbilidad_neonatal", "size"),
            rur=("area_residencia_rural", "sum"),
            reg=("region_natural", lambda s: s.mode()[0]),
        )
        .reset_index()
    )
    costa = dstats[dstats["reg"] == "Costa"]["departamento"].tolist()
    sierra = dstats[dstats["reg"] == "Sierra"]["departamento"].tolist()
    selva = dstats[dstats["reg"] == "Selva"]["departamento"].tolist()
    # Incluir Callao en grupo costero/metropolitano si hace falta, pero estricto 2 Costa + 2 Sierra + 2 Selva es posible
    # porque hay 7 Costa, 10 Sierra, 6 Selva.
    target_rur = float(df["area_residencia_rural"].mean())
    lookup = dstats.set_index("departamento").to_dict("index")

    def _six_dept_candidates(c_pool, s_pool, v_pool):
        cands = []
        for c2 in combinations(c_pool, 2):
            for s2 in combinations(s_pool, 2):
                for v2 in combinations(v_pool, 2):
                    depts = c2 + s2 + v2
                    n_tot = sum(lookup[d]["n"] for d in depts)
                    r_tot = sum(lookup[d]["rur"] for d in depts)
                    r_pct = r_tot / n_tot
                    if 2800 <= n_tot <= 3900 and abs(r_pct - target_rur) <= 0.015:
                        cands.append((depts, n_tot, r_tot, r_pct))
        return cands

    cands = _six_dept_candidates(costa, sierra, selva)
    best_pair = None
    best_score = 1e9
    total_n = len(df)
    total_r = int(df["area_residencia_rural"].sum())

    # Ordenar candidatos cercanos a 3350 y 28.1% para evaluación rápida
    cands.sort(key=lambda x: abs(x[3] - target_rur) * 100 + abs(x[1] - 3400) / 5000.0)
    top_c = cands[:180]
    for i, (t_depts, t_n, t_r, t_rp) in enumerate(top_c):
        t_set = set(t_depts)
        for v_depts, v_n, v_r, v_rp in top_c:
            if v_depts == t_depts or (t_set & set(v_depts)):
                continue
            tr_n = total_n - t_n - v_n
            tr_r = total_r - t_r - v_r
            tr_rp = tr_r / tr_n
            # Objetivo: train, val y test lo más cercanos posible al 28.07%, y val ~3000-3500, test ~3200-3600
            err = (
                abs(t_rp - target_rur) * 200.0
                + abs(v_rp - target_rur) * 200.0
                + abs(tr_rp - target_rur) * 200.0
                + abs(t_n - 3450) / 1000.0
                + abs(v_n - 3350) / 1000.0
            )
            if err < best_score:
                best_score = err
                best_pair = (list(t_depts), list(v_depts))

    test_depts, val_depts = best_pair
    train_depts = sorted(list(set(dstats["departamento"]) - set(test_depts) - set(val_depts)))
    summary = {}
    for name, dl in [("train", train_depts), ("val", val_depts), ("test", test_depts)]:
        sub = df[df["departamento"].isin(dl)]
        summary[name] = {
            "departments": sorted(dl),
            "n": int(len(sub)),
            "rural_pct": round(float(sub["area_residencia_rural"].mean()) * 100.0, 2),
            "morb_pct": round(float(sub[PRIMARY_CLINICAL_TARGET].mean()) * 100.0, 2),
            "cpn_pct": round(float(sub[ACCESS_VULNERABILITY_TARGET].mean()) * 100.0, 2),
            "regions_predominant": {
                r: int((dstats.set_index("departamento").loc[dl, "reg"] == r).sum())
                for r in ["Costa", "Sierra", "Selva", "Lima"]
            },
        }
    return summary


def run_balanced_split_block(df: pd.DataFrame, hp_a: dict[str, dict], hp_b: dict[str, dict]) -> dict:
    """Ejecuta Bloque 1: partición balanceada en ruralidad y macrorregiones."""
    print("[N8-B1] Buscando particion departamental balanceada en ruralidad y macrorregiones...", flush=True)
    split_info = find_balanced_rurality_split(df)
    print(f"  [B1] Split: tr={split_info['train']['n']} ({split_info['train']['rural_pct']}%), va={split_info['val']['n']} ({split_info['val']['rural_pct']}%), te={split_info['test']['n']} ({split_info['test']['rural_pct']}%)", flush=True)
    tr_d = split_info["train"]["departments"]
    va_d = split_info["val"]["departments"]
    te_d = split_info["test"]["departments"]

    df_tr = df[df["departamento"].isin(tr_d)].copy()
    df_va = df[df["departamento"].isin(va_d)].copy()
    df_te = df[df["departamento"].isin(te_d)].copy()

    boot_idx, boot_meta = generate_stratified_cluster_boot_indices(
        df_te["estrato"].to_numpy(),
        df_te["conglomerado"].to_numpy(),
        n_bootstraps=1000,
        seed=RANDOM_SEED,
        lonely_psu="pool",
    )

    out = {"split_summary": split_info, "boot_meta": boot_meta, "tasks": {}}

    task_specs = [
        ("task_a_25", PRIMARY_CLINICAL_TARGET, BASELINE_CLINICAL_FEATURES, hp_a, ["M1", "M2", "M3", "M5", "M5_ABL"]),
        ("task_b_xent_22", ACCESS_VULNERABILITY_TARGET, STRICT_T0_FEATURES, hp_b, ["M1", "M2", "M3", "M5", "M5_ABL"]),
        ("task_b_t1_25", ACCESS_VULNERABILITY_TARGET, BASELINE_CLINICAL_FEATURES, hp_b, ["M1", "M2", "M3", "M5", "M5_ABL"]),
    ]

    for tname, tcol, fcols, hps, mlist in task_specs:
        X_tr, y_tr = df_tr[fcols], df_tr[tcol].to_numpy()
        g_tr = df_tr["departamento"].to_numpy()
        X_va, y_va = df_va[fcols], df_va[tcol].to_numpy()
        X_te, y_te = df_te[fcols], df_te[tcol].to_numpy()
        probs_te = {}
        models_res = {}
        for code in mlist:
            t_m = time.time()
            hp_key = "M5" if code == "M5_ABL" else code
            p_va, p_te = fit_platt_oof_and_predict_multi(
                code, hps.get(hp_key, {}), X_tr, y_tr, g_tr, [X_va, X_te], fcols
            )
            thr = select_youden_threshold(y_va, p_va)
            val_auc = float(roc_auc_score(y_va, p_va))
            res = eval_full_weighted_and_calib_ci(df_te, y_te, p_te, thr, boot_idx)
            res["val_roc_auc"] = round(val_auc, 4)
            models_res[code] = res
            probs_te[code] = p_te
            print(f"  [B1] {tname} {code}: val_auc={val_auc:.4f}, test_auc={res['roc_auc']:.4f} ({time.time()-t_m:.1f}s)", flush=True)

        # Comparación pareada de diseño en Balanced Split
        t_h = time.time()
        holm = fast_survey_pairwise_holm(
            y_te,
            probs_te,
            boot_idx,
            sample_weight=df_te["factor_ponderacion"].to_numpy(dtype=float),
        )
        print(f"  [B1] {tname} pairwise Holm done ({time.time()-t_h:.1f}s)", flush=True)
        out["tasks"][tname] = {"models": models_res, "pairwise_holm": holm}
    return out


def run_mnar_manski_block(df: pd.DataFrame, hp_a: dict[str, dict], hp_b: dict[str, dict]) -> dict:
    """
    Bloque 2 (FON-02): Límites de Manski y análisis MNAR tipping-point real sobre
    todas las N = 17.608 díadas elegibles (17.138 incluidas + 470 excluidas).
    Usa covariables basales observadas (X_ent) de las 470 díadas excluidas para predecir riesgo MAR
    y simula desplazamientos MNAR de odds ratio OR_MNAR in {1.0, 1.5, 2.0, 3.0} así como
    cotas extremas de Manski [0 %, 100 %] para prevalencia y cota adversarial/concordante para W-AUC.
    """
    print("[N8-B2] Calculando límites de Manski y tipping-point MNAR sobre N = 17.608...")
    raw_dir = maternoai_root / "data" / "raw" / "endes_2024"
    r41 = pd.read_csv(next(raw_dir.rglob("REC41_2024.csv")), low_memory=False)
    r21 = pd.read_csv(next(raw_dir.rglob("REC21_2024.csv")), low_memory=False)
    r01 = pd.read_csv(next(raw_dir.rglob("REC0111_2024.csv")), low_memory=False)
    for d in [r41, r21, r01]:
        d.columns = [c.upper() for c in d.columns]

    r41_1 = r41[pd.to_numeric(r41["MIDX"], errors="coerce") == 1].copy()
    r21_1 = r21[pd.to_numeric(r21["BIDX"], errors="coerce") == 1][["CASEID", "Q220A", "BORD", "B0"]].drop_duplicates("CASEID")
    r01_s = r01[["CASEID", "V005", "V012", "V021", "V022", "V024", "V025", "V040", "V106", "V119", "V131", "V190"]].drop_duplicates("CASEID")

    m = (
        r41_1.merge(r21_1, on="CASEID", how="left")
        .merge(r01_s, on="CASEID", how="left")
    )

    m19 = pd.to_numeric(m["M19"], errors="coerce")
    m14 = pd.to_numeric(m["M14"], errors="coerce")
    q220 = pd.to_numeric(m["Q220A"], errors="coerce")
    inc = m19.between(500, 6000) & m14.between(0, 30) & q220.isin([5, 6, 7, 8, 9])

    excl = m[~inc].copy()
    # Mapear covariables basales comparables para scoring de riesgo basal (subset X_ent común robusto)
    excl["departamento"] = _safe_num(excl["V024"]).apply(_v024_to_departamento)
    excl["area_residencia_rural"] = (_safe_num(excl["V025"]) == 2).astype(int)
    excl["edad_materna"] = _safe_num(excl["V012"]).fillna(df["edad_materna"].median())
    excl["quintil_riqueza"] = _safe_num(excl["V190"]).fillna(3).astype(int)
    excl["educacion_num"] = _safe_num(excl["V106"]).fillna(2).astype(int)
    excl["factor_ponderacion"] = (_safe_num(excl["V005"]) / 1_000_000.0).fillna(1.0)
    excl["conglomerado"] = _safe_num(excl["V021"]).fillna(0).astype(int)
    excl["estrato"] = _safe_num(excl["V022"]).fillna(0).astype(int)
    excl["bajo_peso_obs"] = np.where(m19[~inc].between(500, 6000), (m19[~inc] < 2500).astype(float), np.nan)
    excl["cpn_obs"] = np.where(m14[~inc].between(0, 30), (m14[~inc] < 6).astype(float), np.nan)
    excl["morb_obs"] = np.where(
        m19[~inc].between(500, 6000) & q220[~inc].isin([5, 6, 7, 8, 9]),
        ((m19[~inc] < 2500) | (q220[~inc] <= 8)).astype(float),
        np.nan,
    )

    # Identificar cuántas de las 470 tienen realmente M19 válido, CPN válido o Q220A válido vs faltante verdadero
    excl_reason = {
        "total_excluded": int(len(excl)),
        "missing_or_implausible_m19": int((~m19[~inc].between(500, 6000)).sum()),
        "missing_or_implausible_m14": int((~m14[~inc].between(0, 30)).sum()),
        "missing_or_outlier_q220a": int((~q220[~inc].isin([5, 6, 7, 8, 9])).sum()),
        "excl_rural_pct": round(float(excl["area_residencia_rural"].mean()) * 100.0, 2),
        "excl_with_valid_m14_count": int(m14[~inc].between(0, 30).sum()),
        "excl_with_valid_m14_cpn_inad_pct": round(float((m14[~inc][m14[~inc].between(0, 30)] < 6).mean()) * 100.0, 2)
        if m14[~inc].between(0, 30).sum() > 0
        else None,
    }

    # Entrenar modelo de propensión/riesgo basal con predictores demográficos comunes exactos (X_com)
    # y obtener probabilidades MAR en Test para las incluidas + excluidas en departamentos de Test
    common_cols = [
        "edad_materna",
        "area_residencia_rural",
        "quintil_riqueza",
        "educacion_num",
    ]
    sp_a = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, PRIMARY_CLINICAL_TARGET, seed=RANDOM_SEED)
    test_depts = set(sp_a["df_test"]["departamento"].unique())
    excl_test = excl[excl["departamento"].isin(test_depts)].copy()

    # Prevalencia de Manski exacta sobre toda la cohorte (N = 17.608)
    n_inc = len(df)
    n_exc = len(excl)
    n_tot = n_inc + n_exc

    manski_prev = {}
    for label, col_inc, col_obs in [
        ("morbilidad_neonatal", PRIMARY_CLINICAL_TARGET, "morb_obs"),
        ("bajo_peso_nacer", "bajo_peso_nacer", "bajo_peso_obs"),
        ("control_inadecuado", ACCESS_VULNERABILITY_TARGET, "cpn_obs"),
    ]:
        pos_inc = int(df[col_inc].sum())
        obs_vals = excl[col_obs].dropna()
        unk = n_exc - len(obs_vals)
        obs_pos = int(obs_vals.sum())
        manski_prev[label] = {
            "observed_inc_prev_pct": round(pos_inc / n_inc * 100.0, 2),
            "excl_known_n": int(len(obs_vals)),
            "excl_unknown_n": int(unk),
            "manski_lower_pct": round((pos_inc + obs_pos) / n_tot * 100.0, 2),
            "manski_upper_pct": round((pos_inc + obs_pos + unk) / n_tot * 100.0, 2),
        }

    # Sensibilidad MNAR sobre discriminación W-AUC en Test (incluidas Test + excluidas Test)
    # 1) Usar predictores reales en incluidas Test (M2 para Tarea A, M5_Xent para Tarea B)
    # 2) Asignar a las excluidas en Test su riesgo esperado MAR a partir de X_com (regresión calibrada en Train+Val)
    mnar_auc = {}
    for tname, tcol, feat_set, mcode, hps in [
        ("task_a_m2", PRIMARY_CLINICAL_TARGET, BASELINE_CLINICAL_FEATURES, "M2", hp_a),
        ("task_b_m5_xent", ACCESS_VULNERABILITY_TARGET, STRICT_T0_FEATURES, "M5", hp_b),
    ]:
        sp = split_development_and_test(df, feat_set, tcol, seed=RANDOM_SEED)
        _, p_inc_test = fit_platt_oof_and_predict_multi(
            mcode,
            hps.get(mcode, {}),
            sp["X_train"],
            sp["y_train"].to_numpy(),
            sp["groups_train"].to_numpy(),
            [sp["X_val"], sp["X_test"]],
            feat_set,
        )
        # Riesgo MAR basal para excluidas (usando X_com ajustado en df_train+df_val)
        df_dev = df[~df["departamento"].isin(test_depts)]
        lr_mar = LogisticRegression(max_iter=500, random_state=RANDOM_SEED)
        lr_mar.fit(df_dev[common_cols].to_numpy(), df_dev[tcol].to_numpy())
        p_exc_mar = np.clip(lr_mar.predict_proba(excl_test[common_cols].to_numpy())[:, 1], 1e-4, 1.0 - 1e-4)

        y_inc_t = sp["y_test"].to_numpy()
        sw_inc_t = sp["df_test"]["factor_ponderacion"].to_numpy(dtype=float)
        sw_exc_t = excl_test["factor_ponderacion"].to_numpy(dtype=float)
        sw_all = np.concatenate([sw_inc_t, sw_exc_t])
        p_all = np.concatenate([p_inc_test, p_exc_mar])

        # Para cotas paramétricas MNAR (100 simulaciones Monte Carlo con semilla fija para estabilidad)
        rng = np.random.RandomState(RANDOM_SEED)
        scenarios = {}
        for or_val in [1.0, 1.5, 2.0, 3.0]:
            p_shifted = expit(logit(p_exc_mar) + np.log(or_val))
            aucs_w = []
            prevs = []
            for _ in range(200):
                y_exc_sim = (rng.uniform(0, 1, size=len(excl_test)) < p_shifted).astype(int)
                y_all = np.concatenate([y_inc_t, y_exc_sim])
                aucs_w.append(fast_w_auc(y_all, p_all, sw_all))
                prevs.append(float(y_all.mean()) * 100.0)
            scenarios[f"OR_{or_val:.1f}"] = {
                "excl_mean_pred_prob_pct": round(float(p_shifted.mean()) * 100.0, 2),
                "test_w_auc_mean": round(float(np.mean(aucs_w)), 4),
                "test_w_auc_mc95": [round(float(np.percentile(aucs_w, 2.5)), 4), round(float(np.percentile(aucs_w, 97.5)), 4)],
                "test_prev_mean_pct": round(float(np.mean(prevs)), 2),
            }

        # Peor y mejor caso Manski adversarial sobre W-AUC (suponiendo discordancia o concordancia completa en las excluidas Test)
        thr_med = float(np.median(p_all))
        y_exc_worst = (p_exc_mar < thr_med).astype(int)  # eventos únicamente en bajo riesgo (adversarial)
        y_exc_best = (p_exc_mar >= thr_med).astype(int)  # concordancia perfecta con score
        y_exc_zero = np.zeros(len(excl_test), dtype=int)
        y_exc_one = np.ones(len(excl_test), dtype=int)
        scenarios["manski_all_0"] = round(float(roc_auc_score(np.concatenate([y_inc_t, y_exc_zero]), p_all, sample_weight=sw_all)), 4)
        scenarios["manski_all_1"] = round(float(roc_auc_score(np.concatenate([y_inc_t, y_exc_one]), p_all, sample_weight=sw_all)), 4)
        scenarios["manski_adversarial_auc"] = round(float(roc_auc_score(np.concatenate([y_inc_t, y_exc_worst]), p_all, sample_weight=sw_all)), 4)
        scenarios["manski_concordant_auc"] = round(float(roc_auc_score(np.concatenate([y_inc_t, y_exc_best]), p_all, sample_weight=sw_all)), 4)

        mnar_auc[tname] = {
            "n_test_inc": int(len(y_inc_t)),
            "n_test_exc": int(len(excl_test)),
            "baseline_inc_w_auc": round(float(roc_auc_score(y_inc_t, p_inc_test, sample_weight=sw_inc_t)), 4),
            "scenarios": scenarios,
        }

    return {"excl_breakdown": excl_reason, "manski_prevalence_bounds": manski_prev, "mnar_test_auc_bounds": mnar_auc}


def _fit_platt_weighted_and_predict(
    code: str,
    hp: dict,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    sw_tr: np.ndarray,
    X_evals: list[pd.DataFrame],
    features: list[str],
) -> tuple[list[np.ndarray], np.ndarray]:
    """
    Entrenamiento ponderado por pesos muestrales normalizados (V005) para M1, M2, M3, M5 y M5_ABL,
    con calibración sigmoide de Platt ponderada Train-OOF.
    """
    sw_norm = np.asarray(sw_tr, dtype=float)
    sw_norm = sw_norm / np.mean(sw_norm)
    skf = StratifiedGroupKFold(n_splits=5)
    oof_raw = np.zeros(len(X_tr), dtype=float)

    def _fit_one(X_f: pd.DataFrame, y_f: np.ndarray, sw_f: np.ndarray):
        if code in ("M1", "M2", "M3", "M5_ABL"):
            est = build_estimator_from_hp(code, hp, y_f, features)
            est.fit(X_f, y_f, clf__sample_weight=sw_f)
            return est
        # Para M5 (OOF Prior + HistGB): computar prior empírico bayesiano OOF ponderado y entrenar HGB con sample_weight
        m_sm = float(hp.get("m_smoothing", 12.0))
        prep = build_preprocessor(features, scaler_type="robust", imputer_type="median", add_missing_indicators=True)
        Xp = prep.fit_transform(X_f)
        prior_feat = np.zeros(len(X_f), dtype=float)
        # Usar quintil_riqueza x area_residencia_rural x region_Sierra como clave de estrato de prior
        r_idx = X_f.columns.get_loc("area_residencia_rural")
        q_idx = X_f.columns.get_loc("quintil_riqueza")
        keys = X_f.iloc[:, r_idx].astype(str) + "_" + X_f.iloc[:, q_idx].astype(str)
        g_prior = float(np.average(y_f, weights=sw_f))
        sk_inner = StratifiedGroupKFold(n_splits=5)
        for itr_i, iva_i in sk_inner.split(X_f, y_f, groups=keys):
            k_tr = keys.iloc[itr_i]
            df_tmp = pd.DataFrame({"k": k_tr.values, "y": y_f[itr_i], "w": sw_f[itr_i]})
            df_tmp["yw"] = df_tmp["y"] * df_tmp["w"]
            agg = df_tmp.groupby("k")[["yw", "w"]].sum()
            mp = ((agg["yw"] + m_sm * g_prior) / (agg["w"] + m_sm)).to_dict()
            prior_feat[iva_i] = keys.iloc[iva_i].map(mp).fillna(g_prior).to_numpy()
        # Mapa completo para evaluación
        df_all = pd.DataFrame({"k": keys.values, "y": y_f, "w": sw_f})
        df_all["yw"] = df_all["y"] * df_all["w"]
        agg_all = df_all.groupby("k")[["yw", "w"]].sum()
        full_mp = ((agg_all["yw"] + m_sm * g_prior) / (agg_all["w"] + m_sm)).to_dict()

        X_aug = np.column_stack([Xp, prior_feat])
        hgb = HistGradientBoostingClassifier(
            learning_rate=float(hp.get("learning_rate", 0.02)),
            max_leaf_nodes=int(hp.get("max_leaf_nodes", 20)),
            max_depth=int(hp.get("max_depth", 3)),
            min_samples_leaf=int(hp.get("min_samples_leaf", 25)),
            l2_regularization=float(hp.get("l2_regularization", 0.1)),
            max_iter=300,
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.12,
            random_state=RANDOM_SEED,
        )
        hgb.fit(X_aug, y_f, sample_weight=sw_f)
        return (prep, full_mp, g_prior, hgb)

    def _pred_one(obj, Xe: pd.DataFrame) -> np.ndarray:
        if isinstance(obj, tuple):
            prep, full_mp, g_prior, hgb = obj
            Xp = prep.transform(Xe)
            keys = Xe["area_residencia_rural"].astype(str) + "_" + Xe["quintil_riqueza"].astype(str)
            pf = keys.map(full_mp).fillna(g_prior).to_numpy()
            return hgb.predict_proba(np.column_stack([Xp, pf]))[:, 1]
        return obj.predict_proba(Xe)[:, 1]

    for itr, iva in skf.split(X_tr, y_tr, groups=g_tr):
        est = _fit_one(X_tr.iloc[itr], y_tr[itr], sw_norm[itr])
        oof_raw[iva] = _pred_one(est, X_tr.iloc[iva])

    # Platt scaling ponderado por sw_norm
    lp_oof = logit(np.clip(oof_raw, 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
    cal = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
    cal.fit(lp_oof, y_tr, sample_weight=sw_norm)

    full_obj = _fit_one(X_tr, y_tr, sw_norm)
    preds = []
    for Xe in X_evals:
        pr = _pred_one(full_obj, Xe)
        preds.append(cal.predict_proba(logit(np.clip(pr, 1e-6, 1.0 - 1e-6)).reshape(-1, 1))[:, 1])
    return preds


def run_calib_and_v005_block(df: pd.DataFrame, hp_a: dict[str, dict], hp_b: dict[str, dict]) -> dict:
    """
    Bloque 3 (FON-04):
    - IC 95% de pendiente/intercepto de calibración (global, Rural, Urbano) en partición primaria.
    - Recalibración estratificada por área (Val -> Test) en M2/M3 (Tarea A) y M5 (Tarea B X_ent).
    - Entrenamiento ponderado por V005 vs no ponderado (M1, M2, M3, M5, M5_ABL).
    """
    print("[N8-B3] Calculando ICs de pendiente/intercepto, recalibración por área y entrenamiento ponderado V005...")
    res = {"unweighted_calib_cis": {}, "area_stratified_recalibration": {}, "v005_weighted_training": {}}

    # Configurar splits primarios
    sp_a = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, PRIMARY_CLINICAL_TARGET, seed=RANDOM_SEED)
    df_test_a = sp_a["df_test"]
    df_val_a = sp_a["df_val"]
    boot_a, _ = generate_stratified_cluster_boot_indices(
        df_test_a["estrato"].to_numpy(), df_test_a["conglomerado"].to_numpy(), n_bootstraps=1000, seed=RANDOM_SEED, lonely_psu="pool"
    )

    # 3A & 3B en Tarea A (25 pred) y Tarea B X_ent (22 pred) y Tarea B t1 (25 pred)
    for tkey, tcol, feats, hps in [
        ("task_a_25", PRIMARY_CLINICAL_TARGET, BASELINE_CLINICAL_FEATURES, hp_a),
        ("task_b_xent_22", ACCESS_VULNERABILITY_TARGET, STRICT_T0_FEATURES, hp_b),
        ("task_b_t1_25", ACCESS_VULNERABILITY_TARGET, BASELINE_CLINICAL_FEATURES, hp_b),
    ]:
        sp = split_development_and_test(df, feats, tcol, seed=RANDOM_SEED)
        X_tr, y_tr, g_tr = sp["X_train"], sp["y_train"].to_numpy(), sp["groups_train"].to_numpy()
        X_va, y_va = sp["X_val"], sp["y_val"].to_numpy()
        X_te, y_te = sp["X_test"], sp["y_test"].to_numpy()
        df_va, df_te = sp["df_val"], sp["df_test"]
        sw_tr = df.loc[X_tr.index, "factor_ponderacion"].to_numpy(dtype=float)

        unw_cis = {}
        w_res = {}
        probs_unw = {}
        probs_w = {}

        for code in ["M1", "M2", "M3", "M5", "M5_ABL"]:
            hp_key = "M5" if code == "M5_ABL" else code
            p_va_u, p_te_u = fit_platt_oof_and_predict_multi(code, hps.get(hp_key, {}), X_tr, y_tr, g_tr, [X_va, X_te], feats)
            thr_u = select_youden_threshold(y_va, p_va_u)
            unw_cis[code] = eval_full_weighted_and_calib_ci(df_te, y_te, p_te_u, thr_u, boot_a)
            probs_unw[code] = p_te_u

            # Recalibración estratificada por área para modelos campeones/clave
            if (tkey == "task_a_25" and code in ("M2", "M3")) or (tkey == "task_b_xent_22" and code in ("M3", "M5")):
                r_va = df_va["area_residencia_rural"].to_numpy() == 1
                r_te = df_te["area_residencia_rural"].to_numpy() == 1
                p_recal = np.zeros_like(p_te_u)
                for mask_va, mask_te in [(r_va, r_te), (~r_va, ~r_te)]:
                    cal_area = ProbabilityCalibrator(method="sigmoid")
                    cal_area.fit(y_va[mask_va], p_va_u[mask_va])
                    p_recal[mask_te] = cal_area.transform(p_te_u[mask_te])
                # Evaluar global, rural, urbano y Puno
                puno_m = df_te["departamento"].to_numpy() == "Puno"
                sw_te = df_te["factor_ponderacion"].to_numpy(dtype=float)
                sw_te = sw_te / np.mean(sw_te)
                ece_pre = float(compute_calibration_diagnostics(y_te, p_te_u, n_bins=10)["ece"])
                ece_post = float(compute_calibration_diagnostics(y_te, p_recal, n_bins=10)["ece"])
                sl_r_pre, _ = compute_calib_slope_intercept(y_te[r_te], p_te_u[r_te])
                sl_r_post, _ = compute_calib_slope_intercept(y_te[r_te], p_recal[r_te])
                sl_u_pre, _ = compute_calib_slope_intercept(y_te[~r_te], p_te_u[~r_te])
                sl_u_post, _ = compute_calib_slope_intercept(y_te[~r_te], p_recal[~r_te])
                res["area_stratified_recalibration"][f"{tkey}_{code}"] = {
                    "ece_global_pre": round(ece_pre, 4),
                    "ece_global_post": round(ece_post, 4),
                    "ece_rural_pre": round(float(compute_calibration_diagnostics(y_te[r_te], p_te_u[r_te], n_bins=10)["ece"]), 4),
                    "ece_rural_post": round(float(compute_calibration_diagnostics(y_te[r_te], p_recal[r_te], n_bins=10)["ece"]), 4),
                    "ece_urban_pre": round(float(compute_calibration_diagnostics(y_te[~r_te], p_te_u[~r_te], n_bins=10)["ece"]), 4),
                    "ece_urban_post": round(float(compute_calibration_diagnostics(y_te[~r_te], p_recal[~r_te], n_bins=10)["ece"]), 4),
                    "ece_puno_pre": round(float(compute_calibration_diagnostics(y_te[puno_m], p_te_u[puno_m], n_bins=10)["ece"]), 4),
                    "ece_puno_post": round(float(compute_calibration_diagnostics(y_te[puno_m], p_recal[puno_m], n_bins=10)["ece"]), 4),
                    "slope_rural_pre": round(sl_r_pre, 4),
                    "slope_rural_post": round(sl_r_post, 4),
                    "slope_urban_pre": round(sl_u_pre, 4),
                    "slope_urban_post": round(sl_u_post, 4),
                    "w_brier_pre": round(float(brier_score_loss(y_te, p_te_u, sample_weight=sw_te)), 4),
                    "w_brier_post": round(float(brier_score_loss(y_te, p_recal, sample_weight=sw_te)), 4),
                }

            # Entrenamiento ponderado V005
            p_va_w, p_te_w = _fit_platt_weighted_and_predict(code, hps.get(hp_key, {}), X_tr, y_tr, g_tr, sw_tr, [X_va, X_te], feats)
            thr_w = select_youden_threshold(y_va, p_va_w)
            w_entry = eval_full_weighted_and_calib_ci(df_te, y_te, p_te_w, thr_w, boot_a)
            # Contraste pareado de diseño: V005-weighted vs Unweighted
            sw_te_n = df_te["factor_ponderacion"].to_numpy(dtype=float)
            pair = fast_survey_pairwise_holm(
                y_te,
                {"Unweighted": p_te_u, "V005_Weighted": p_te_w},
                boot_a,
                sample_weight=sw_te_n,
            )[0]
            w_entry["delta_w_auc_vs_unweighted"] = pair["delta_w_auc"]
            w_entry["delta_w_auc_ci95_vs_unweighted"] = pair["delta_w_auc_ci95"]
            w_entry["p_boot_auc_vs_unweighted"] = pair["p_boot_auc"]
            w_entry["delta_w_brier_vs_unweighted"] = pair["delta_w_brier"]
            w_entry["p_boot_brier_vs_unweighted"] = pair["p_boot_brier"]
            w_res[code] = w_entry
            probs_w[code] = p_te_w
            print(f"  [B3] {tkey} {code}: unw_auc={unw_cis[code]['roc_auc']:.4f}, v005_w_auc={w_entry['w_auc']:.4f} (p={w_entry['p_boot_auc_vs_unweighted']:.4f})", flush=True)

        res["unweighted_calib_cis"][tkey] = unw_cis
        res["v005_weighted_training"][tkey] = w_res

    return res


def run_epidemiology_c2_leveling_riley_block(df: pd.DataFrame, hp_a: dict[str, dict], hp_b: dict[str, dict]) -> dict:
    """
    Bloque 4 (FON-03, FON-06, FON-07):
    - Desglose Rural vs Urbano de BPN OMS, Q220A=8m, Q220A<=7m y Morbilidad Compuesta (Cohorte y Test).
    - Tabla C2 completa (Q220A <= 7m) con IC 95% estratificados (V022×V021×V005) para todos los modelos.
    - TPR Urbano [IC 95%] pre/post mitigación de umbral rural en M2 y M3 (cuantificación de *leveling down*).
    - R² Cox-Snell real observado y Riley n1, n2, DEFF recalculados.
    """
    print("[N8-B4] Calculando desagregación Q220A, CIs de Tabla C2, leveling down urbano y Riley/Cox-Snell...")
    sp = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, PRIMARY_CLINICAL_TARGET, seed=RANDOM_SEED)
    df_tr = df.loc[sp["X_train"].index]
    df_va, df_te = sp["df_val"], sp["df_test"]
    boot_te, _ = generate_stratified_cluster_boot_indices(
        df_te["estrato"].to_numpy(), df_te["conglomerado"].to_numpy(), n_bootstraps=1000, seed=RANDOM_SEED, lonely_psu="pool"
    )

    # 4A. Epidemiología Rural vs Urbano de componentes de morbilidad
    epi = {}
    for scope_name, sub in [("cohort_17138", df), ("test_3120", df_te)]:
        r = sub["area_residencia_rural"].to_numpy() == 1
        sw = sub["factor_ponderacion"].to_numpy(dtype=float)
        bpn = (sub["bajo_peso_nacer"] == 1).to_numpy()
        q8 = (sub["edad_gestacional_semanas"] == 35.0).to_numpy()
        q7 = (sub["edad_gestacional_semanas"] <= 30.0).to_numpy()
        comp = (sub["morbilidad_neonatal"] == 1).to_numpy()

        def _rates(arr):
            return {
                "overall_pct": round(float(arr.mean()) * 100.0, 2),
                "rural_pct": round(float(arr[r].mean()) * 100.0, 2),
                "urban_pct": round(float(arr[~r].mean()) * 100.0, 2),
                "rural_urban_ratio": round(float(arr[r].mean() / max(arr[~r].mean(), 1e-9)), 3),
                "w_rural_pct": round(float(np.average(arr[r], weights=sw[r])) * 100.0, 2),
                "w_urban_pct": round(float(np.average(arr[~r], weights=sw[~r])) * 100.0, 2),
            }

        epi[scope_name] = {
            "bajo_peso_nacer": _rates(bpn),
            "q220a_eq_8m": _rates(q8),
            "q220a_le_7m": _rates(q7),
            "morbilidad_compuesta": _rates(comp),
        }

    # 4B. Tabla C2 con IC 95% estratificados completos (pretérmino estricto Q220A <= 7m)
    y_q7_col = "pretermino_estricto_le7"
    df_q7 = df.copy()
    df_q7[y_q7_col] = (df_q7["edad_gestacional_semanas"] <= 30.0).astype(int)
    sp_q7 = split_development_and_test(df_q7, BASELINE_CLINICAL_FEATURES, y_q7_col, seed=RANDOM_SEED)
    X_tr, y_tr, g_tr = sp_q7["X_train"], sp_q7["y_train"].to_numpy(), sp_q7["groups_train"].to_numpy()
    X_va, y_va = sp_q7["X_val"], sp_q7["y_val"].to_numpy()
    X_te, y_te = sp_q7["X_test"], sp_q7["y_test"].to_numpy()

    tabla_c2_ci = {}
    for code in ["M1", "M2", "M3", "M5", "M5_ABL"]:
        hp_key = "M5" if code == "M5_ABL" else code
        p_va, p_te = fit_platt_oof_and_predict_multi(code, hp_a.get(hp_key, {}), X_tr, y_tr, g_tr, [X_va, X_te], BASELINE_CLINICAL_FEATURES)
        thr = select_youden_threshold(y_va, p_va)
        tabla_c2_ci[code] = eval_full_weighted_and_calib_ci(df_te, y_te, p_te, thr, boot_te)

    # 4C. Urban TPR [IC 95%] y Rural TPR [IC 95%] antes y después de mitigación en M2 y M3 (Tarea A)
    y_tr_a, y_va_a, y_te_a = sp["y_train"].to_numpy(), sp["y_val"].to_numpy(), sp["y_test"].to_numpy()
    r_va = df_va["area_residencia_rural"].to_numpy() == 1
    r_te = df_te["area_residencia_rural"].to_numpy() == 1
    mitig_full = {}
    cox_snell_all = {}

    for code in ["M2", "M3"]:
        p_va_a, p_te_a = fit_platt_oof_and_predict_multi(
            code, hp_a.get(code, {}), sp["X_train"], y_tr_a, sp["groups_train"].to_numpy(), [sp["X_val"], sp["X_test"]], BASELINE_CLINICAL_FEATURES
        )
        thr_g = select_youden_threshold(y_va_a, p_va_a)
        base_res = eval_full_weighted_and_calib_ci(df_te, y_te_a, p_te_a, thr_g, boot_te)

        # Mitigación: bajar umbral rural / subir umbral urbano para buscar DR en [0.80, 1.25] en Validación
        # Replicar exactamente el grid de búsqueda rural/urbano de Nivel 7
        best_pair = None
        for t_r in np.linspace(0.08, 0.35, 55):
            tpr_rv = float((p_va_a[r_va] >= t_r).astype(int)[y_va_a[r_va] == 1].mean())
            for t_u in np.linspace(0.15, 0.45, 61):
                tpr_uv = float((p_va_a[~r_va] >= t_u).astype(int)[y_va_a[~r_va] == 1].mean())
                if tpr_uv <= 0:
                    continue
                dr_v = tpr_rv / tpr_uv
                if 0.85 <= dr_v <= 1.05:
                    youd_v = (
                        0.5 * (tpr_rv - float((p_va_a[r_va] >= t_r).astype(int)[y_va_a[r_va] == 0].mean()))
                        + 0.5 * (tpr_uv - float((p_va_a[~r_va] >= t_u).astype(int)[y_va_a[~r_va] == 0].mean()))
                    )
                    if best_pair is None or youd_v > best_pair[0]:
                        best_pair = (youd_v, float(t_r), float(t_u))
        _, t_r_mit, t_u_mit = best_pair
        # Evaluar con bootstrap estratificado post-mitigación
        pred_mit = np.where(r_te, p_te_a >= t_r_mit, p_te_a >= t_u_mit).astype(int)
        tpr_rb, tpr_ub, dr_b, dsp_b, spc_ub, spc_rb = ([] for _ in range(6))
        for idx in boot_te:
            yb, pb, rb = y_te_a[idx], p_te_a[idx], r_te[idx]
            prb = np.where(rb, pb >= t_r_mit, pb >= t_u_mit).astype(int)
            if yb[rb].sum() > 0 and yb[~rb].sum() > 0 and (yb[rb] == 0).sum() > 0 and (yb[~rb] == 0).sum() > 0:
                tr = float(prb[rb & (yb == 1)].mean())
                tu = float(prb[~rb & (yb == 1)].mean())
                tpr_rb.append(tr)
                tpr_ub.append(tu)
                spc_rb.append(float(1.0 - prb[rb & (yb == 0)].mean()))
                spc_ub.append(float(1.0 - prb[~rb & (yb == 0)].mean()))
                if tu > 0:
                    dr_b.append(tr / tu)
                dsp_b.append(float(prb[rb].mean() - prb[~rb].mean()))

        def _ci2(a):
            return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]

        tpr_r_post = float(pred_mit[r_te & (y_te_a == 1)].mean())
        tpr_u_post = float(pred_mit[~r_te & (y_te_a == 1)].mean())
        spec_r_post = float(1.0 - pred_mit[r_te & (y_te_a == 0)].mean())
        spec_u_post = float(1.0 - pred_mit[~r_te & (y_te_a == 0)].mean())
        mitig_full[code] = {
            "pre_thr": round(thr_g, 4),
            "pre_tpr_rural": base_res["tpr_rural"],
            "pre_tpr_rural_ci95": base_res["tpr_rural_ci95"],
            "pre_tpr_urban": base_res["tpr_urban"],
            "pre_tpr_urban_ci95": base_res["tpr_urban_ci95"],
            "pre_dr": base_res["dr"],
            "pre_dr_ci95": base_res["dr_ci95"],
            "pre_delta_sp": base_res["delta_sp"],
            "pre_delta_sp_ci95": base_res["delta_sp_ci95"],
            "post_thr_rural": round(t_r_mit, 4),
            "post_thr_urban": round(t_u_mit, 4),
            "post_tpr_rural": round(tpr_r_post, 4),
            "post_tpr_rural_ci95": _ci2(tpr_rb),
            "post_tpr_urban": round(tpr_u_post, 4),
            "post_tpr_urban_ci95": _ci2(tpr_ub),
            "post_spec_rural": round(spec_r_post, 4),
            "post_spec_urban": round(spec_u_post, 4),
            "post_dr": round(tpr_r_post / max(tpr_u_post, 1e-9), 4),
            "post_dr_ci95": _ci2(dr_b),
            "post_delta_sp": round(float(pred_mit[r_te].mean() - pred_mit[~r_te].mean()), 4),
            "post_delta_sp_ci95": _ci2(dsp_b),
            "urban_tpr_drop_pp": round((tpr_u_post - base_res["tpr_urban"]) * 100.0, 2),
        }
        cox_snell_all[f"task_a_{code}"] = compute_cox_snell_r2(y_te_a, p_te_a)

    # 4D. R² de Cox-Snell real en BPN OMS, Q220A<=7m y Tarea B (X_ent y t1) + cálculo Riley n1, n2
    # DEFF real estimado por Kish / pesos V005 + correlación intra-conglomerado simple (aprox 1 + (b-1)*rho) o peso:
    sw_all = df["factor_ponderacion"].to_numpy(dtype=float)
    deff_weights = float(len(sw_all) * np.sum(sw_all ** 2) / (np.sum(sw_all) ** 2))

    # BPN OMS (M2, M3)
    sp_bpn = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, "bajo_peso_nacer", seed=RANDOM_SEED)
    for code in ["M2", "M3"]:
        _, p_bpn = fit_platt_oof_and_predict_multi(
            code, hp_a.get(code, {}), sp_bpn["X_train"], sp_bpn["y_train"].to_numpy(), sp_bpn["groups_train"].to_numpy(), [sp_bpn["X_val"], sp_bpn["X_test"]], BASELINE_CLINICAL_FEATURES
        )
        cox_snell_all[f"bpn_oms_{code}"] = compute_cox_snell_r2(sp_bpn["y_test"].to_numpy(), p_bpn)

    # Tarea B X_ent (M5, M3) y t1 (M5)
    sp_bx = split_development_and_test(df, STRICT_T0_FEATURES, ACCESS_VULNERABILITY_TARGET, seed=RANDOM_SEED)
    for code in ["M3", "M5"]:
        _, p_bx = fit_platt_oof_and_predict_multi(
            code, hp_b.get(code, {}), sp_bx["X_train"], sp_bx["y_train"].to_numpy(), sp_bx["groups_train"].to_numpy(), [sp_bx["X_val"], sp_bx["X_test"]], STRICT_T0_FEATURES
        )
        cox_snell_all[f"task_b_xent_{code}"] = compute_cox_snell_r2(sp_bx["y_test"].to_numpy(), p_bx)

    sp_bt1 = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, ACCESS_VULNERABILITY_TARGET, seed=RANDOM_SEED)
    _, p_bt1 = fit_platt_oof_and_predict_multi(
        "M5", hp_b.get("M5", {}), sp_bt1["X_train"], sp_bt1["y_train"].to_numpy(), sp_bt1["groups_train"].to_numpy(), [sp_bt1["X_val"], sp_bt1["X_test"]], BASELINE_CLINICAL_FEATURES
    )
    cox_snell_all["task_b_t1_M5"] = compute_cox_snell_r2(sp_bt1["y_test"].to_numpy(), p_bt1)

    # Cálculos de Riley con valores observados reales vs nominal R2_cs=0.10 y DEFF=1.50
    riley_summary = {
        "deff_kish_weights_only": round(deff_weights, 4),
        "deff_assumed_complex_design": 1.50,
        "n_train_effective_deff15": int(round(len(df_tr) / 1.50)),
        "task_a_nominal_r2_010": riley_n1_n2_deff(0.2231, 25, 0.10, 1.50),
        "task_a_observed_m3": riley_n1_n2_deff(0.2231, 25, cox_snell_all["task_a_M3"]["r2_cox_snell"], 1.50),
        "bpn_oms_observed_m2": riley_n1_n2_deff(0.0680, 25, cox_snell_all["bpn_oms_M2"]["r2_cox_snell"], 1.50),
        "task_b_xent_observed_m5": riley_n1_n2_deff(0.1051, 22, cox_snell_all["task_b_xent_M5"]["r2_cox_snell"], 1.50),
        "task_b_t1_observed_m5": riley_n1_n2_deff(0.1051, 25, cox_snell_all["task_b_t1_M5"]["r2_cox_snell"], 1.50),
    }

    return {
        "epidemiology_rural_urban": epi,
        "tabla_c2_q220a_le7_ci": tabla_c2_ci,
        "rural_mitigation_leveling_down": mitig_full,
        "cox_snell_observed": cox_snell_all,
        "riley_recalculated": riley_summary,
    }


def main():
    t0 = time.time()
    df = pd.read_parquet(PROCESSED_DATA_DIR / "endes_2024_cohort.parquet")
    hp_a, hp_b = load_task_hps()
    print(f"Cargada cohorte N={len(df)} | HPs A/B cargados")

    out_path = repo_root / "Articulo-Cientifico" / "system_results_nivel8.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    out["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if "balanced_rurality_split" not in out:
        out["balanced_rurality_split"] = run_balanced_split_block(df, hp_a, hp_b)
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  -> B1 checkpoint saved ({time.time() - t0:.1f}s)", flush=True)
    if "mnar_manski_sensitivity" not in out:
        out["mnar_manski_sensitivity"] = run_mnar_manski_block(df, hp_a, hp_b)
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  -> B2 checkpoint saved ({time.time() - t0:.1f}s)", flush=True)
    if "calib_and_v005_sensitivity" not in out:
        out["calib_and_v005_sensitivity"] = run_calib_and_v005_block(df, hp_a, hp_b)
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  -> B3 checkpoint saved ({time.time() - t0:.1f}s)", flush=True)
    if "epidemiology_c2_leveling_riley" not in out:
        out["epidemiology_c2_leveling_riley"] = run_epidemiology_c2_leveling_riley_block(df, hp_a, hp_b)
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  -> B4 checkpoint saved ({time.time() - t0:.1f}s)", flush=True)

    print(f"[N8 DONE] Guardado en {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
