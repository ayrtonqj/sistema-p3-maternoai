# -*- coding: utf-8 -*-
"""
Script integral Nivel 10 (respuesta rigurosa a hallazgos críticos FON-01..FON-12 y FOR-01..FOR-11):
1. Desenlace clínico primario BPN OMS (<2.500 g) y desagregación completa (Q220A <= 7, Q220A = 8, compuesto operacional)
   para M1-M5 + M5_ABL con Pre-Platt vs Post-Platt, BS_nulo_w ponderado, familia única Holm 15 pares y equidad rural/urbana.
2. Tarea B (<6 CPN) estrictamente sobre X_ent (22 predictores) como ÚNICO escenario predictivo válido:
   M1-M5 + M5_ABL completo, Score_val puro en X_ent, IECV 5-pliegues limpio en X_ent (M5 vs M5_ABL),
   y control negativo t1 (24 sin anemia vs 25 con anemia gestacional).
3. Sensibilidad de fronteras de hiperparámetros Optuna (M3 max_depth>=2, lr>=0.003; M5 max_leaf_nodes>=7, max_depth>=2)
   estrictamente en Train/Validación sin tocar Prueba.
4. Políticas de umbral justas sin confusión de volumen:
   - Youden (Validación)
   - Cuantil q70 calibrado en Validación (reportado con tasa real de alertas)
   - Capacidad estricta Top-30,0 % en Prueba (k=936 alertas exactas M2 vs M3 + test formal de DR)
   - F2 con restricción Spec_val >= 0,30 frente a F2 irrestricto (colapso trivial)
   - Mitigación rural-urbana derivada únicamente en Validación para BPN OMS y Compuesto + test formal M2 vs M3.
5. Bootstrap conjunto de conglomerados V022xV021 + MNAR tipping-point (1.000 réplicas) para BPN OMS, Compuesto y Tarea B X_ent,
   cotas de Manski ponderadas/no ponderadas con desglose de 455/15, EPV bruto/efectivo/Riley con DEFF=1,50 y Kish=1,8413,
   y protocolo reproducible de latencia CPU (n_jobs=-1 vs n_jobs=1, unitario vs lote).
"""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.getLogger("maternoai").setLevel(logging.WARNING)
logging.getLogger("pgmpy").setLevel(logging.WARNING)

import numpy as np
import optuna
import pandas as pd
from scipy import stats
from scipy.special import expit, logit
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from statsmodels.stats.multitest import multipletests
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)

repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root / "maternoai" / "src"))
sys.path.insert(0, str(repo_root / "maternoai" / "scripts"))

from maternoai.config import (  # noqa: E402
    ACCESS_VULNERABILITY_TARGET,
    BASELINE_CLINICAL_FEATURES,
    PRIMARY_CLINICAL_TARGET,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
)
from maternoai.etl.preprocessing import build_preprocessor  # noqa: E402
from maternoai.models.calibrator import ProbabilityCalibrator, compute_calibration_diagnostics  # noqa: E402
from maternoai.models.m5_oof_bayes_boost import OOFBayesBoostClassifier  # noqa: E402
from maternoai.models.stats_tests import generate_stratified_cluster_boot_indices  # noqa: E402
from maternoai.models.training_orchestrator import split_development_and_test  # noqa: E402
from run_nivel3_analyses import STRICT_T0_FEATURES, build_estimator_from_hp, select_youden_threshold  # noqa: E402
from run_nivel8_analyses import (  # noqa: E402
    _safe_num,
    _v024_to_departamento,
    compute_calib_slope_intercept,
    compute_cox_snell_r2,
    eval_threshold_metrics,
    fast_survey_pairwise_holm,
    fast_w_auc,
    fast_w_brier,
    riley_n1_n2_deff,
)

T1_WITHOUT_ANEMIA = [c for c in BASELINE_CLINICAL_FEATURES if c != "anemia_gestacional_diag"]


def score_val(y_val: np.ndarray, p_val: np.ndarray) -> float:
    pr = float(average_precision_score(y_val, p_val))
    roc = float(roc_auc_score(y_val, p_val))
    bs = float(brier_score_loss(y_val, p_val))
    return float(0.50 * pr + 0.30 * roc + 0.20 * (1.0 - bs))


def _fit_one_model(code: str, hp_map: dict[str, dict], X_f: pd.DataFrame, y_f: np.ndarray, g_f: np.ndarray, features: list[str]):
    if code in ("M1", "M2", "M3", "M5", "M5_ABL"):
        hp_key = "M5" if code == "M5_ABL" else code
        est = build_estimator_from_hp(code, hp_map.get(hp_key, {}), y_f, features)
        est.fit(X_f, y_f)
        return est
    if code == "M4":
        m1 = build_estimator_from_hp("M1", hp_map.get("M1", {}), y_f, features)
        m2 = build_estimator_from_hp("M2", hp_map.get("M2", {}), y_f, features)
        m3 = build_estimator_from_hp("M3", hp_map.get("M3", {}), y_f, features)
        if hasattr(m3, "named_steps") and "classifier" in m3.named_steps:
            m3.named_steps["classifier"].set_params(early_stopping_rounds=None)
        elif hasattr(m3, "set_params"):
            try:
                m3.set_params(early_stopping_rounds=None)
            except Exception:
                pass
        meta_hp = hp_map.get("M4", {})
        meta = LogisticRegression(
            C=float(meta_hp.get("meta_C", 0.13292918943162169)),
            max_iter=1000,
            tol=1e-4,
            random_state=RANDOM_SEED,
        )
        stk = StackingClassifier(
            estimators=[("lr", m1), ("rf", m2), ("xgb", m3)],
            final_estimator=meta,
            cv=5,
            stack_method="predict_proba",
            passthrough=bool(meta_hp.get("passthrough", False)),
            n_jobs=-1,
        )
        stk.fit(X_f, y_f)
        return stk
    raise ValueError(code)


def fit_oof_platt_raw_and_cal(
    code: str,
    hp_map: dict[str, dict],
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_evals: list[pd.DataFrame],
    features: list[str],
) -> tuple[list[np.ndarray], list[np.ndarray], object]:
    """Ajusta modelo con Platt Train-OOF y retorna probabilidades CRUDAS, CALIBRADAS y estimador final."""
    skf = StratifiedGroupKFold(n_splits=5)
    oof_raw = np.zeros(len(X_tr), dtype=float)
    for itr, iva in skf.split(X_tr, y_tr, groups=g_tr):
        est = _fit_one_model(code, hp_map, X_tr.iloc[itr], y_tr[itr], g_tr[itr], features)
        oof_raw[iva] = est.predict_proba(X_tr.iloc[iva])[:, 1]
    cal = ProbabilityCalibrator(method="sigmoid")
    cal.fit(y_tr, oof_raw)
    full_est = _fit_one_model(code, hp_map, X_tr, y_tr, g_tr, features)
    raw_list, cal_list = [], []
    for Xe in X_evals:
        pr = full_est.predict_proba(Xe)[:, 1]
        raw_list.append(pr)
        cal_list.append(cal.transform(pr))
    return raw_list, cal_list, (full_est, cal)


def eval_outcome_suite(
    name: str,
    df_sub_val: pd.DataFrame,
    df_sub_test: pd.DataFrame,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    y_te: np.ndarray,
    X_tr: pd.DataFrame,
    g_tr: np.ndarray,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame,
    features: list[str],
    hp_map: dict[str, dict],
    boot_idx: list[np.ndarray],
    codes: list[str] = ["M1", "M2", "M3", "M4", "M5", "M5_ABL"],
    run_fairness_all: bool = True,
) -> dict:
    """Evalúa M1-M5 + M5_ABL completos con pre/post Platt, BS_nulo ponderado y familia única Holm 15 pares."""
    sw_te = df_sub_test["factor_ponderacion"].to_numpy(dtype=float)
    sw_te_n = sw_te / np.mean(sw_te)
    rural_te = df_sub_test["area_residencia_rural"].to_numpy() == 1
    rural_va = df_sub_val["area_residencia_rural"].to_numpy() == 1

    # BS_nulo ponderado exacto
    p_bar_w = float(np.average(y_te, weights=sw_te_n))
    bs_null_w = float(p_bar_w * (1.0 - p_bar_w))
    p_bar_u = float(y_te.mean())
    bs_null_u = float(p_bar_u * (1.0 - p_bar_u))

    probs_cal_te, probs_raw_te, probs_cal_va = {}, {}, {}
    models_out = {}

    for c in codes:
        raws, cals, _ = fit_oof_platt_raw_and_cal(c, hp_map, X_tr, y_tr, g_tr, [X_va, X_te], features)
        pr_va, pr_te = raws
        pc_va, pc_te = cals
        probs_raw_te[c] = pr_te
        probs_cal_te[c] = pc_te
        probs_cal_va[c] = pc_va

        thr_y = select_youden_threshold(y_va, pc_va)
        auc_va = float(roc_auc_score(y_va, pc_va))
        sc_va = score_val(y_va, pc_va)

        # Métricas crudas (Pre-Platt)
        wb_raw = fast_w_brier(y_te, pr_te, sw_te_n)
        ece_raw = float(compute_calibration_diagnostics(y_te, pr_te, n_bins=10)["ece"])
        sl_raw, it_raw = compute_calib_slope_intercept(y_te, pr_te)

        # Métricas calibradas (Post-Platt)
        auc_u = float(roc_auc_score(y_te, pc_te))
        w_auc = fast_w_auc(y_te, pc_te, sw_te_n)
        pr_u = float(average_precision_score(y_te, pc_te))
        bs_u = float(brier_score_loss(y_te, pc_te))
        wb_cal = fast_w_brier(y_te, pc_te, sw_te_n)
        w_bss = float(1.0 - wb_cal / max(bs_null_w, 1e-12))
        bss_u = float(1.0 - bs_u / max(bs_null_u, 1e-12))
        ece_cal = float(compute_calibration_diagnostics(y_te, pc_te, n_bins=10)["ece"])
        sl_cal, it_cal = compute_calib_slope_intercept(y_te, pc_te)

        # Bootstrap estratificado por conglomerado V022xV021
        wa_b, pr_b, wb_b, sl_b, it_b = [], [], [], [], []
        pred = (pc_te >= thr_y).astype(int)
        tpr_r_val = float(pred[rural_te & (y_te == 1)].mean()) if (y_te[rural_te] == 1).sum() > 0 else float("nan")
        tpr_u_val = float(pred[~rural_te & (y_te == 1)].mean()) if (y_te[~rural_te] == 1).sum() > 0 else float("nan")
        dr_val = tpr_r_val / max(tpr_u_val, 1e-9) if not np.isnan(tpr_r_val) and not np.isnan(tpr_u_val) else float("nan")
        dsp_val = float(pred[rural_te].mean() - pred[~rural_te].mean())
        tr_b, tu_b, dr_b, dsp_b = [], [], [], []

        for idx in boot_idx:
            yb, pb, swb, rb = y_te[idx], pc_te[idx], sw_te_n[idx], rural_te[idx]
            if len(np.unique(yb)) < 2:
                continue
            wa_b.append(fast_w_auc(yb, pb, swb))
            pr_b.append(float(average_precision_score(yb, pb)))
            wb_b.append(fast_w_brier(yb, pb, swb))
            si, ii = compute_calib_slope_intercept(yb, pb)
            if not np.isnan(si):
                sl_b.append(si)
                it_b.append(ii)
            if run_fairness_all and yb[rb].sum() > 0 and yb[~rb].sum() > 0:
                prb = (pb >= thr_y).astype(int)
                tr = float(prb[rb & (yb == 1)].mean())
                tu = float(prb[~rb & (yb == 1)].mean())
                tr_b.append(tr)
                tu_b.append(tu)
                if tu > 0:
                    dr_b.append(tr / tu)
                dsp_b.append(float(prb[rb].mean() - prb[~rb].mean()))

        def _ci(arr):
            if not arr:
                return [None, None]
            return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]

        models_out[c] = {
            "val_score": round(sc_va, 4),
            "val_roc_auc": round(auc_va, 4),
            "thr_youden": round(thr_y, 4),
            "roc_auc": round(auc_u, 4),
            "w_auc": round(w_auc, 4),
            "w_auc_ci95": _ci(wa_b),
            "pr_auc": round(pr_u, 4),
            "pr_auc_ci95": _ci(pr_b),
            "pre_platt": {
                "w_brier": round(wb_raw, 4),
                "ece": round(ece_raw, 4),
                "slope": round(sl_raw, 4),
                "intercept": round(it_raw, 4),
            },
            "post_platt": {
                "brier": round(bs_u, 4),
                "w_brier": round(wb_cal, 4),
                "w_brier_ci95": _ci(wb_b),
                "w_bss": round(w_bss, 4),
                "bss_unweighted": round(bss_u, 4),
                "ece": round(ece_cal, 4),
                "slope": round(sl_cal, 4),
                "slope_ci95": _ci(sl_b),
                "intercept": round(it_cal, 4),
                "intercept_ci95": _ci(it_b),
            },
            "youden_test": eval_threshold_metrics(y_te, pc_te, thr_y),
            "fairness_youden": {
                "tpr_rural": round(tpr_r_val, 4),
                "tpr_rural_ci95": _ci(tr_b),
                "tpr_urban": round(tpr_u_val, 4),
                "tpr_urban_ci95": _ci(tu_b),
                "dr": round(dr_val, 4),
                "dr_ci95": _ci(dr_b),
                "delta_sp": round(dsp_val, 4),
                "delta_sp_ci95": _ci(dsp_b),
            } if run_fairness_all else None,
        }

    # Familia ÚNICA Holm-Bonferroni (15 pares sobre los 6 modelos: M1..M5 + M5_ABL)
    holm_15 = fast_survey_pairwise_holm(y_te, probs_cal_te, boot_idx, sw_te)
    # También 10 pares sobre M1..M5 primarios + ablación M5 vs M5_ABL como contraste específico de referencia
    holm_10 = (
        fast_survey_pairwise_holm(y_te, {k: probs_cal_te[k] for k in ["M1", "M2", "M3", "M4", "M5"]}, boot_idx, sw_te)
        if all(k in probs_cal_te for k in ["M1", "M2", "M3", "M4", "M5"])
        else []
    )

    champ_by_score_val = max(codes, key=lambda k: models_out[k]["val_score"])

    return {
        "name": name,
        "n_val": int(len(y_va)),
        "n_test": int(len(y_te)),
        "pos_test": int(y_te.sum()),
        "prev_test_pct": round(float(y_te.mean()) * 100.0, 2),
        "w_prev_test_pct": round(p_bar_w * 100.0, 2),
        "bs_null_unweighted": round(bs_null_u, 4),
        "bs_null_weighted": round(bs_null_w, 4),
        "champion_by_val_score": champ_by_score_val,
        "models": models_out,
        "holm_15_pairs": holm_15,
        "holm_10_primary_m1_m5": holm_10,
        "_probs_val": probs_cal_va,
        "_probs_test": probs_cal_te,
        "_rural_va": rural_va,
        "_rural_te": rural_te,
    }


def eval_threshold_policies_and_mitigation(
    suite: dict,
    y_va: np.ndarray,
    y_te: np.ndarray,
    boot_idx: list[np.ndarray],
) -> dict:
    """
    Evalúa M2 vs M3 sin confusión de volumen de alertas:
    1. Umbral cuantílico q70 calibrado en Validación
    2. Presupuesto estricto Top-30,0 % exacto en Prueba (mismo k = round(0.30*n_test) alertas en M2 y M3) + test de diferencia DR
    3. F2 irrestricto vs F2 restringido (Spec_val >= 0,30)
    4. Mitigación rural-urbana derivada únicamente en Validación (0,85 <= DR_val <= 1,05) + test formal p de diferencia DR (M2 vs M3)
    """
    p_va_map = suite["_probs_val"]
    p_te_map = suite["_probs_test"]
    r_va = suite["_rural_va"]
    r_te = suite["_rural_te"]

    out = {"models": {}}
    k_exact = int(round(0.30 * len(y_te)))

    preds_top30_exact = {}
    preds_mitig = {}
    t_r_mit_map, t_u_mit_map = {}, {}

    for c in ["M2", "M3"]:
        p_va, p_te = p_va_map[c], p_te_map[c]

        # 1) q70 calibrado en Validación
        thr_q70 = float(np.quantile(p_va, 0.70))
        pred_q70 = (p_te >= thr_q70).astype(int)

        # 2) Top-30,0 % exacto por rango en Prueba (k=936 exactos, cero confusión de volumen)
        order = np.argsort(-p_te, kind="mergesort")
        pred_top30 = np.zeros(len(y_te), dtype=int)
        pred_top30[order[:k_exact]] = 1
        thr_top30_eff = float(p_te[order[k_exact - 1]])
        preds_top30_exact[c] = pred_top30

        # 3) F2 irrestricto vs F2 con restricción Spec_val >= 0,30
        best_f2_unr = (-1.0, 0.5)
        best_f2_con = (-1.0, 0.5)
        for thr_cand in np.linspace(0.05, 0.75, 71):
            pr_c = (p_va >= thr_cand).astype(int)
            tp = float(((pr_c == 1) & (y_va == 1)).sum())
            fp = float(((pr_c == 1) & (y_va == 0)).sum())
            fn = float(((pr_c == 0) & (y_va == 1)).sum())
            tn = float(((pr_c == 0) & (y_va == 0)).sum())
            prec = tp / max(tp + fp, 1.0)
            rec = tp / max(tp + fn, 1.0)
            spec = tn / max(tn + fp, 1.0)
            f2 = (5.0 * prec * rec) / max(4.0 * prec + rec, 1e-12)
            if f2 > best_f2_unr[0]:
                best_f2_unr = (f2, float(thr_cand))
            if spec >= 0.30 and f2 > best_f2_con[0]:
                best_f2_con = (f2, float(thr_cand))

        # 4) Mitigación rural-urbana por grilla exclusivamente en Validación (0,85 <= DR_val <= 1,05)
        best_mit = None
        for t_r in np.linspace(0.04, 0.40, 73):
            if y_va[r_va].sum() == 0:
                continue
            pr_vr = p_va[r_va] >= t_r
            tpr_vr = float(pr_vr[y_va[r_va] == 1].mean())
            spec_vr = float((~pr_vr[y_va[r_va] == 0]).mean()) if (y_va[r_va] == 0).sum() > 0 else 0.0
            for t_u in np.linspace(0.06, 0.45, 79):
                if y_va[~r_va].sum() == 0:
                    continue
                pr_vu = p_va[~r_va] >= t_u
                tpr_vu = float(pr_vu[y_va[~r_va] == 1].mean())
                if tpr_vu <= 1e-6:
                    continue
                dr_v = tpr_vr / tpr_vu
                if 0.85 <= dr_v <= 1.05:
                    spec_vu = float((~pr_vu[y_va[~r_va] == 0]).mean()) if (y_va[~r_va] == 0).sum() > 0 else 0.0
                    youd_avg = 0.5 * ((tpr_vr + spec_vr - 1.0) + (tpr_vu + spec_vu - 1.0))
                    if best_mit is None or youd_avg > best_mit[0]:
                        best_mit = (youd_avg, float(t_r), float(t_u))
        if best_mit is None:
            t_r_mit = thr_q70
            t_u_mit = thr_q70
        else:
            _, t_r_mit, t_u_mit = best_mit
        t_r_mit_map[c], t_u_mit_map[c] = t_r_mit, t_u_mit
        pred_mit = np.where(r_te, p_te >= t_r_mit, p_te >= t_u_mit).astype(int)
        preds_mitig[c] = pred_mit

        def _fair_pred(pred_arr: np.ndarray) -> dict:
            tr_obs = float(pred_arr[r_te & (y_te == 1)].mean())
            tu_obs = float(pred_arr[~r_te & (y_te == 1)].mean())
            dr_obs = tr_obs / max(tu_obs, 1e-9)
            dsp_obs = float(pred_arr[r_te].mean() - pred_arr[~r_te].mean())
            alert_g = float(pred_arr.mean()) * 100.0
            alert_r = float(pred_arr[r_te].mean()) * 100.0
            alert_u = float(pred_arr[~r_te].mean()) * 100.0
            tr_b, tu_b, dr_b, dsp_b = [], [], [], []
            for idx in boot_idx:
                yb, pb_arr, rb = y_te[idx], pred_arr[idx], r_te[idx]
                if yb[rb].sum() > 0 and yb[~rb].sum() > 0:
                    tr = float(pb_arr[rb & (yb == 1)].mean())
                    tu = float(pb_arr[~rb & (yb == 1)].mean())
                    tr_b.append(tr)
                    tu_b.append(tu)
                    if tu > 0:
                        dr_b.append(tr / tu)
                    dsp_b.append(float(pb_arr[rb].mean() - pb_arr[~rb].mean()))
            return {
                "alert_global_pct": round(alert_g, 2),
                "alert_rural_pct": round(alert_r, 2),
                "alert_urban_pct": round(alert_u, 2),
                "tpr_rural": round(tr_obs, 4),
                "tpr_rural_ci95": [round(float(np.percentile(tr_b, 2.5)), 4), round(float(np.percentile(tr_b, 97.5)), 4)],
                "tpr_urban": round(tu_obs, 4),
                "tpr_urban_ci95": [round(float(np.percentile(tu_b, 2.5)), 4), round(float(np.percentile(tu_b, 97.5)), 4)],
                "dr": round(dr_obs, 4),
                "dr_ci95": [round(float(np.percentile(dr_b, 2.5)), 4), round(float(np.percentile(dr_b, 97.5)), 4)],
                "delta_sp": round(dsp_obs, 4),
                "delta_sp_ci95": [round(float(np.percentile(dsp_b, 2.5)), 4), round(float(np.percentile(dsp_b, 97.5)), 4)],
            }

        out["models"][c] = {
            "val_q70": {"thr": round(thr_q70, 4), **_fair_pred(pred_q70)},
            "exact_top30_test": {"k_alerts": k_exact, "thr_eff": round(thr_top30_eff, 4), **_fair_pred(pred_top30)},
            "f2_unconstrained": {"thr": round(best_f2_unr[1], 4), **eval_threshold_metrics(y_te, p_te, best_f2_unr[1])},
            "f2_constrained_spec30": {"thr": round(best_f2_con[1], 4), **eval_threshold_metrics(y_te, p_te, best_f2_con[1])},
            "mitigated_val_grid": {"thr_rural": round(t_r_mit, 4), "thr_urban": round(t_u_mit, 4), **_fair_pred(pred_mit)},
        }

    # Test formal bootstrap de diferencia DR (M3 - M2) tanto en exact_top30_test como en mitigated_val_grid
    for tag, pmap in [("exact_top30_m3_vs_m2", preds_top30_exact), ("mitigated_m3_vs_m2", preds_mitig)]:
        dr_obs_3 = float(pmap["M3"][r_te & (y_te == 1)].mean()) / max(float(pmap["M3"][~r_te & (y_te == 1)].mean()), 1e-9)
        dr_obs_2 = float(pmap["M2"][r_te & (y_te == 1)].mean()) / max(float(pmap["M2"][~r_te & (y_te == 1)].mean()), 1e-9)
        diff_b = []
        for idx in boot_idx:
            yb, rb = y_te[idx], r_te[idx]
            if yb[rb].sum() > 0 and yb[~rb].sum() > 0:
                p3, p2 = pmap["M3"][idx], pmap["M2"][idx]
                tu3 = float(p3[~rb & (yb == 1)].mean())
                tu2 = float(p2[~rb & (yb == 1)].mean())
                if tu3 > 0 and tu2 > 0:
                    diff_b.append((float(p3[rb & (yb == 1)].mean()) / tu3) - (float(p2[rb & (yb == 1)].mean()) / tu2))
        da = np.asarray(diff_b)
        p_val = float(min(1.0, 2.0 * min((da <= 0).mean(), (da >= 0).mean())))
        out[tag] = {
            "delta_dr_m3_minus_m2": round(dr_obs_3 - dr_obs_2, 4),
            "ci95": [round(float(np.percentile(da, 2.5)), 4), round(float(np.percentile(da, 97.5)), 4)],
            "p_boot": round(p_val, 4),
        }
    return out


def run_clean_xent_iecv(df: pd.DataFrame, hp_b: dict[str, dict]) -> dict:
    """5-fold Geographic IECV para Tarea B estrictamente sobre X_ent (22 predictores, cero anemia)."""
    folds_out = {}
    unique_depts = sorted(df["departamento"].unique())
    skf = StratifiedGroupKFold(n_splits=5)
    X_all = df[STRICT_T0_FEATURES]
    y_all = df[ACCESS_VULNERABILITY_TARGET].to_numpy()
    g_all = df["departamento"].to_numpy()

    scores = {c: [] for c in ["M1", "M2", "M3", "M5", "M5_ABL"]}
    for fold_idx, (itr, ite) in enumerate(skf.split(X_all, y_all, groups=g_all)):
        X_tr, y_tr, g_tr = X_all.iloc[itr], y_all[itr], g_all[itr]
        X_te, y_te = X_all.iloc[ite], y_all[ite]
        for c in scores:
            _, cals, _ = fit_oof_platt_raw_and_cal(c, hp_b, X_tr, y_tr, g_tr, [X_te], STRICT_T0_FEATURES)
            scores[c].append(round(float(roc_auc_score(y_te, cals[0])), 4))

    m5 = np.asarray(scores["M5"])
    abl = np.asarray(scores["M5_ABL"])
    diff = m5 - abl
    _, p_t = stats.ttest_rel(m5, abl)
    _, p_w = stats.wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
    return {
        "features_count": len(STRICT_T0_FEATURES),
        "folds": scores,
        "means": {k: round(float(np.mean(v)), 4) for k, v in scores.items()},
        "sds": {k: round(float(np.std(v, ddof=1)), 4) for k, v in scores.items()},
        "M5_vs_Abl_mean_diff": round(float(np.mean(diff)), 4),
        "M5_vs_Abl_paired_t_p": round(float(p_t), 4),
        "M5_vs_Abl_wilcoxon_p": round(float(p_w), 4),
    }


def run_boundary_hp_sensitivity(df: pd.DataFrame, hp_a: dict[str, dict], hp_b: dict[str, dict]) -> dict:
    """Amplía cotas inferiores (max_depth>=2, lr>=0.003, max_leaf_nodes>=7) solo en Train/Val (25 trials Optuna)."""
    out = {}
    specs = [
        ("bpn_oms", "bajo_peso_nacer", BASELINE_CLINICAL_FEATURES, hp_a),
        ("composite_operational", PRIMARY_CLINICAL_TARGET, BASELINE_CLINICAL_FEATURES, hp_a),
        ("task_b_xent", ACCESS_VULNERABILITY_TARGET, STRICT_T0_FEATURES, hp_b),
    ]
    for sname, tcol, fcols, hp_orig in specs:
        sp = split_development_and_test(df, fcols, tcol, seed=RANDOM_SEED)
        X_tr, y_tr, g_tr = sp["X_train"], sp["y_train"].to_numpy(), sp["groups_train"].to_numpy()
        X_va, y_va = sp["X_val"], sp["y_val"].to_numpy()
        out[sname] = {}
        for mcode in ["M3", "M5"]:
            # Baseline HP Score_val / Val AUC
            _, [pva_orig], _ = fit_oof_platt_raw_and_cal(mcode, hp_orig, X_tr, y_tr, g_tr, [X_va], fcols)
            base_val_auc = round(float(roc_auc_score(y_va, pva_orig)), 4)
            base_val_sc = round(score_val(y_va, pva_orig), 4)

            # Expanded Optuna CV on Train only -> evaluate final best strictly on Val
            skf = StratifiedGroupKFold(n_splits=5)
            pos_w = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

            def _obj(trial):
                if mcode == "M3":
                    hp_t = {
                        "n_estimators": 450,
                        "learning_rate": trial.suggest_float("learning_rate", 0.003, 0.15, log=True),
                        "max_depth": trial.suggest_int("max_depth", 2, 8),
                        "min_child_weight": trial.suggest_int("min_child_weight", 1, 30),
                        "subsample": trial.suggest_float("subsample", 0.60, 1.0),
                        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 1.0),
                        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
                        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
                        "early_stopping_rounds": 35,
                    }
                else:
                    hp_t = {
                        "m_smoothing": trial.suggest_float("m_smoothing", 2.0, 45.0),
                        "learning_rate": trial.suggest_float("learning_rate", 0.003, 0.15, log=True),
                        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 7, 63),
                        "max_depth": trial.suggest_int("max_depth", 2, 8),
                        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 80),
                        "l2_regularization": trial.suggest_float("l2_regularization", 1e-2, 15.0, log=True),
                        "max_iter": 400,
                    }
                oof = np.zeros(len(X_tr), dtype=float)
                for itr, iva in skf.split(X_tr, y_tr, groups=g_tr):
                    est = build_estimator_from_hp(mcode, hp_t, y_tr[itr], fcols)
                    est.fit(X_tr.iloc[itr], y_tr[itr])
                    oof[iva] = est.predict_proba(X_tr.iloc[iva])[:, 1]
                return float(roc_auc_score(y_tr, oof))

            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
            study.optimize(_obj, n_trials=15, show_progress_bar=False)
            best_hp = dict(study.best_params)
            if mcode == "M3":
                best_hp["n_estimators"] = 450
                best_hp["early_stopping_rounds"] = 40
            else:
                best_hp["max_iter"] = 400
            _, [pva_exp], _ = fit_oof_platt_raw_and_cal(mcode, {mcode: best_hp}, X_tr, y_tr, g_tr, [X_va], fcols)
            exp_val_auc = round(float(roc_auc_score(y_va, pva_exp)), 4)
            exp_val_sc = round(score_val(y_va, pva_exp), 4)
            out[sname][mcode] = {
                "orig_val_auc": base_val_auc,
                "orig_val_score": base_val_sc,
                "expanded_best_params": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in best_hp.items()},
                "expanded_val_auc": exp_val_auc,
                "expanded_val_score": exp_val_sc,
                "delta_val_auc": round(exp_val_auc - base_val_auc, 4),
            }
            print(f"  [HP-Sens] {sname} {mcode}: orig Val={base_val_auc:.4f} vs expanded Val={exp_val_auc:.4f} (best_params depth={best_hp.get('max_depth')}, lr={best_hp.get('learning_rate'):.4f})", flush=True)
    return out


def run_joint_mnar_and_manski(df: pd.DataFrame, hp_a: dict[str, dict], hp_b: dict[str, dict]) -> dict:
    """
    Bootstrap conjunto de conglomerados V022xV021 (1.000 réplicas) + simulación estocástica MNAR
    para BPN OMS, Compuesto Operacional y Tarea B X_ent, más cotas completas de Manski (ponderadas y sin ponderar).
    """
    raw_dir = repo_root / "maternoai" / "data" / "raw" / "endes_2024"
    r41 = pd.read_csv(next(raw_dir.rglob("REC41_2024.csv")), low_memory=False)
    r21 = pd.read_csv(next(raw_dir.rglob("REC21_2024.csv")), low_memory=False)
    r01 = pd.read_csv(next(raw_dir.rglob("REC0111_2024.csv")), low_memory=False)
    for d in [r41, r21, r01]:
        d.columns = [c.upper() for c in d.columns]
    r41_1 = r41[pd.to_numeric(r41["MIDX"], errors="coerce") == 1].copy()
    r21_1 = r21[pd.to_numeric(r21["BIDX"], errors="coerce") == 1][["CASEID", "Q220A", "BORD", "B0"]].drop_duplicates("CASEID")
    r01_s = r01[["CASEID", "V005", "V012", "V021", "V022", "V024", "V025", "V106", "V190"]].drop_duplicates("CASEID")
    m = r41_1.merge(r21_1, on="CASEID", how="left").merge(r01_s, on="CASEID", how="left")

    m19 = pd.to_numeric(m["M19"], errors="coerce")
    m14 = pd.to_numeric(m["M14"], errors="coerce")
    q220 = pd.to_numeric(m["Q220A"], errors="coerce")
    inc = m19.between(500, 6000) & m14.between(0, 30) & q220.isin([5, 6, 7, 8, 9])

    excl = m[~inc].copy()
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

    n_inc, n_exc = len(df), len(excl)
    n_tot = n_inc + n_exc

    # Manski bounds tanto sin ponderar como ponderados (y versión agnóstica 470 desconocidas)
    manski = {}
    for lbl, col_inc, col_obs in [
        ("bajo_peso_nacer", "bajo_peso_nacer", "bajo_peso_obs"),
        ("composite_operational", PRIMARY_CLINICAL_TARGET, "morb_obs"),
        ("control_inadecuado", ACCESS_VULNERABILITY_TARGET, "cpn_obs"),
    ]:
        pos_inc = int(df[col_inc].sum())
        obs_v = excl[col_obs].dropna()
        pos_obs = int(obs_v.sum())
        unk = int(n_exc - len(obs_v))
        # Ponderado
        sw_i = df["factor_ponderacion"].to_numpy(dtype=float)
        sw_e = excl["factor_ponderacion"].to_numpy(dtype=float)
        sw_tot = float(sw_i.sum() + sw_e.sum())
        w_pos_inc = float(np.sum(df[col_inc].to_numpy() * sw_i))
        mask_known = excl[col_obs].notna().to_numpy()
        w_pos_obs = float(np.sum(excl.loc[mask_known, col_obs].to_numpy() * sw_e[mask_known]))
        w_unk = float(np.sum(sw_e[~mask_known]))
        w_exc_all = float(np.sum(sw_e))
        manski[lbl] = {
            "n_inc": n_inc,
            "n_exc": n_exc,
            "pos_inc": pos_inc,
            "excl_known_n": int(len(obs_v)),
            "excl_known_pos": pos_obs,
            "excl_unknown_n": unk,
            "unweighted_observed_pct": round(pos_inc / n_inc * 100.0, 2),
            "unweighted_observed_m14_bounds_pct": [
                round((pos_inc + pos_obs) / n_tot * 100.0, 2),
                round((pos_inc + pos_obs + unk) / n_tot * 100.0, 2),
            ],
            "unweighted_full_470_agnostic_bounds_pct": [
                round(pos_inc / n_tot * 100.0, 2),
                round((pos_inc + n_exc) / n_tot * 100.0, 2),
            ],
            "weighted_observed_m14_bounds_pct": [
                round((w_pos_inc + w_pos_obs) / sw_tot * 100.0, 2),
                round((w_pos_inc + w_pos_obs + w_unk) / sw_tot * 100.0, 2),
            ],
            "weighted_full_470_agnostic_bounds_pct": [
                round(w_pos_inc / sw_tot * 100.0, 2),
                round((w_pos_inc + w_exc_all) / sw_tot * 100.0, 2),
            ],
        }

    # Joint cluster bootstrap + MNAR tipping-point on Test included + Test excluded
    sp0 = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, PRIMARY_CLINICAL_TARGET, seed=RANDOM_SEED)
    test_depts = set(sp0["df_test"]["departamento"].unique())
    excl_test = excl[excl["departamento"].isin(test_depts)].copy()
    common_cols = ["edad_materna", "area_residencia_rural", "quintil_riqueza", "educacion_num"]

    comb_est = np.concatenate([sp0["df_test"]["estrato"].to_numpy(), excl_test["estrato"].to_numpy()])
    comb_cl = np.concatenate([sp0["df_test"]["conglomerado"].to_numpy(), excl_test["conglomerado"].to_numpy()])
    boot_joint, _ = generate_stratified_cluster_boot_indices(comb_est, comb_cl, n_bootstraps=1000, seed=RANDOM_SEED, lonely_psu="pool")
    boot_inc, _ = generate_stratified_cluster_boot_indices(sp0["df_test"]["estrato"].to_numpy(), sp0["df_test"]["conglomerado"].to_numpy(), n_bootstraps=1000, seed=RANDOM_SEED, lonely_psu="pool")

    mnar_joint = {}
    for tname, tcol, feat_set, mcode, hps in [
        ("bpn_oms_m2", "bajo_peso_nacer", BASELINE_CLINICAL_FEATURES, "M2", hp_a),
        ("composite_m2", PRIMARY_CLINICAL_TARGET, BASELINE_CLINICAL_FEATURES, "M2", hp_a),
        ("task_b_xent_m3", ACCESS_VULNERABILITY_TARGET, STRICT_T0_FEATURES, "M3", hp_b),
    ]:
        sp = split_development_and_test(df, feat_set, tcol, seed=RANDOM_SEED)
        _, [_, p_inc_t], _ = fit_oof_platt_raw_and_cal(mcode, hps, sp["X_train"], sp["y_train"].to_numpy(), sp["groups_train"].to_numpy(), [sp["X_val"], sp["X_test"]], feat_set)
        df_dev = df[~df["departamento"].isin(test_depts)]
        lr_mar = LogisticRegression(max_iter=500, random_state=RANDOM_SEED)
        lr_mar.fit(df_dev[common_cols].to_numpy(), df_dev[tcol].to_numpy())
        p_exc_mar = np.clip(lr_mar.predict_proba(excl_test[common_cols].to_numpy())[:, 1], 1e-4, 1.0 - 1e-4)

        y_inc_t = sp["y_test"].to_numpy()
        sw_inc_t = sp["df_test"]["factor_ponderacion"].to_numpy(dtype=float)
        sw_exc_t = excl_test["factor_ponderacion"].to_numpy(dtype=float)
        sw_all = np.concatenate([sw_inc_t, sw_exc_t])
        sw_all_n = sw_all / np.mean(sw_all)
        p_all = np.concatenate([p_inc_t, p_exc_mar])
        n_i = len(y_inc_t)

        # Base CI on Test included
        base_b = [fast_w_auc(y_inc_t[ib], p_inc_t[ib], sw_inc_t[ib]) for ib in boot_inc if len(np.unique(y_inc_t[ib])) == 2]
        res_t = {
            "n_test_inc": int(n_i),
            "n_test_exc": int(len(excl_test)),
            "baseline_w_auc": round(fast_w_auc(y_inc_t, p_inc_t, sw_inc_t), 4),
            "baseline_w_auc_ci95": [round(float(np.percentile(base_b, 2.5)), 4), round(float(np.percentile(base_b, 97.5)), 4)],
            "scenarios": {},
        }
        rng = np.random.RandomState(RANDOM_SEED)
        for or_val in [1.0, 1.5, 2.0, 3.0]:
            p_sh = expit(logit(p_exc_mar) + np.log(or_val))
            aucs_joint = []
            for jb in boot_joint:
                y_exc_draw = (rng.uniform(0, 1, size=len(excl_test)) < p_sh).astype(int)
                y_all = np.concatenate([y_inc_t, y_exc_draw])
                yb, pb, swb = y_all[jb], p_all[jb], sw_all_n[jb]
                if len(np.unique(yb)) == 2:
                    aucs_joint.append(fast_w_auc(yb, pb, swb))
            res_t["scenarios"][f"OR_{or_val:.1f}"] = {
                "excl_mean_pred_prob_pct": round(float(p_sh.mean()) * 100.0, 2),
                "w_auc_mean_joint": round(float(np.mean(aucs_joint)), 4),
                "w_auc_joint_ci95": [round(float(np.percentile(aucs_joint, 2.5)), 4), round(float(np.percentile(aucs_joint, 97.5)), 4)],
            }
        mnar_joint[tname] = res_t

    return {"manski_prevalence_bounds": manski, "mnar_joint_cluster_boot_ci": mnar_joint}


def benchmark_latency_protocol(df: pd.DataFrame, hp_a: dict[str, dict]) -> dict:
    """Protocolo formal reproducible de latencia CPU (unitario vs lote, M2 n_jobs=-1 vs n_jobs=1)."""
    sp = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, PRIMARY_CLINICAL_TARGET, seed=RANDOM_SEED)
    X_tr, y_tr, g_tr = sp["X_train"], sp["y_train"].to_numpy(), sp["groups_train"].to_numpy()
    X_te = sp["X_test"]
    x1 = X_te.iloc[[0]]

    lat = {
        "hardware": f"{platform.system()} {platform.release()} / {platform.processor() or platform.machine()} / cores={os.cpu_count()}",
        "n_test_batch": int(len(X_te)),
        "single_row_repeats": 50,
        "batch_repeats": 20,
        "models": {},
    }
    for c in ["M1", "M2", "M3", "M4", "M5"]:
        _, _, (est, _) = fit_oof_platt_raw_and_cal(c, hp_a, X_tr, y_tr, g_tr, [X_te], BASELINE_CLINICAL_FEATURES)
        _ = est.predict_proba(x1)
        s_times = []
        for _ in range(50):
            t0 = time.perf_counter()
            _ = est.predict_proba(x1)
            s_times.append((time.perf_counter() - t0) * 1000.0)
        _ = est.predict_proba(X_te)
        b_times = []
        for _ in range(20):
            t0 = time.perf_counter()
            _ = est.predict_proba(X_te)
            b_times.append((time.perf_counter() - t0) * 1000.0)
        entry = {
            "single_median_ms": round(float(np.median(s_times)), 2),
            "single_iqr_ms": round(float(np.percentile(s_times, 75) - np.percentile(s_times, 25)), 2),
            "batch_median_ms": round(float(np.median(b_times)), 2),
            "batch_ms_per_rec": round(float(np.median(b_times) / len(X_te)), 4),
        }
        if c == "M2" and hasattr(est, "named_steps") and "classifier" in est.named_steps:
            est.named_steps["classifier"].set_params(n_jobs=1)
            _ = est.predict_proba(x1)
            s1 = []
            for _ in range(50):
                t0 = time.perf_counter()
                _ = est.predict_proba(x1)
                s1.append((time.perf_counter() - t0) * 1000.0)
            b1 = []
            for _ in range(20):
                t0 = time.perf_counter()
                _ = est.predict_proba(X_te)
                b1.append((time.perf_counter() - t0) * 1000.0)
            entry["n_jobs_1_single_median_ms"] = round(float(np.median(s1)), 2)
            entry["n_jobs_1_batch_ms_per_rec"] = round(float(np.median(b1) / len(X_te)), 4)
        lat["models"][c] = entry
    return lat


def main():
    t0 = time.time()
    df = pd.read_parquet(PROCESSED_DATA_DIR / "endes_2024_cohort.parquet")
    n2 = json.loads((repo_root / "Articulo-Cientifico" / "system_results_nivel2.json").read_text(encoding="utf-8"))
    hp_a = {r["codigo"]: r["hiperparametros"] for r in n2["task_a_morbilidad"]["manifest"]["results"]}
    hp_b = {r["codigo"]: r["hiperparametros"] for r in n2["task_b_acceso_cpn"]["manifest"]["results"]}

    out_path = repo_root / "Articulo-Cientifico" / "system_results_nivel10.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    out["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    df_work = df.copy()
    df_work["q220a_le7"] = (df_work["edad_gestacional_semanas"] <= 30.0).astype(int)
    df_work["q220a_eq8"] = (df_work["edad_gestacional_semanas"] == 35.0).astype(int)
    sp_base = split_development_and_test(df_work, BASELINE_CLINICAL_FEATURES, PRIMARY_CLINICAL_TARGET, seed=RANDOM_SEED)
    boot_a, _ = generate_stratified_cluster_boot_indices(
        sp_base["df_test"]["estrato"].to_numpy(), sp_base["df_test"]["conglomerado"].to_numpy(), n_bootstraps=1000, seed=RANDOM_SEED, lonely_psu="pool"
    )

    # 1. Tarea A desagregada completa (BPN OMS primario + Q220A<=7 + Q220A=8 + Compuesto operacional)
    if "task_a_disaggregated" not in out:
        print("[N10-1/5] Evaluando BPN OMS primario, Q220A<=7, Q220A=8 y Compuesto operacional (M1-M5+M5_ABL)...", flush=True)
        task_a_suites = {}
        policies_out = {}
        for okey, ocol in [
            ("bpn_oms", "bajo_peso_nacer"),
            ("q220a_le7", "q220a_le7"),
            ("q220a_eq8", "q220a_eq8"),
            ("composite_operational", PRIMARY_CLINICAL_TARGET),
        ]:
            sp_o = split_development_and_test(df_work, BASELINE_CLINICAL_FEATURES, ocol, seed=RANDOM_SEED)
            s_res = eval_outcome_suite(
                okey, sp_o["df_val"], sp_o["df_test"], sp_o["y_train"].to_numpy(), sp_o["y_val"].to_numpy(), sp_o["y_test"].to_numpy(),
                sp_o["X_train"], sp_o["groups_train"].to_numpy(), sp_o["X_val"], sp_o["X_test"], BASELINE_CLINICAL_FEATURES, hp_a, boot_a, run_fairness_all=True,
            )
            if okey in ("bpn_oms", "composite_operational"):
                policies_out[okey] = eval_threshold_policies_and_mitigation(s_res, sp_o["y_val"].to_numpy(), sp_o["y_test"].to_numpy(), boot_a)
            s_clean = {k: v for k, v in s_res.items() if not k.startswith("_")}
            task_a_suites[okey] = s_clean
            ch = s_clean["champion_by_val_score"]
            print(f"  [{okey}] champ_val={ch} | W-AUC={s_clean['models'][ch]['w_auc']} {s_clean['models'][ch]['w_auc_ci95']} | DR={s_clean['models'][ch]['fairness_youden']['dr']}", flush=True)
        out["task_a_disaggregated"] = task_a_suites
        out["threshold_policies_and_mitigation"] = policies_out
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print("  -> N10-1/5 checkpoint saved", flush=True)

    # 2. Tarea B (<6 CPN): X_ent (22) primario completo + IECV limpio X_ent + control negativo t1 (24 sin anemia vs 25 con anemia)
    if "task_b_clean_xent" not in out:
        print("[N10-2/5] Evaluando Tarea B (<6 CPN) estrictamente en X_ent (22) + IECV limpio + control negativo t1...", flush=True)
        sp_bx = split_development_and_test(df_work, STRICT_T0_FEATURES, ACCESS_VULNERABILITY_TARGET, seed=RANDOM_SEED)
        suite_bx = eval_outcome_suite(
            "task_b_xent_22", sp_bx["df_val"], sp_bx["df_test"], sp_bx["y_train"].to_numpy(), sp_bx["y_val"].to_numpy(), sp_bx["y_test"].to_numpy(),
            sp_bx["X_train"], sp_bx["groups_train"].to_numpy(), sp_bx["X_val"], sp_bx["X_test"], STRICT_T0_FEATURES, hp_b, boot_a, run_fairness_all=True,
        )
        suite_bx_clean = {k: v for k, v in suite_bx.items() if not k.startswith("_")}
        iecv_bx = run_clean_xent_iecv(df_work, hp_b)
        leak_decomp = {}
        for dtag, fset in [("x_ent_22", STRICT_T0_FEATURES), ("t1_no_anemia_24", T1_WITHOUT_ANEMIA), ("t1_with_anemia_25", BASELINE_CLINICAL_FEATURES)]:
            sp_d = split_development_and_test(df_work, fset, ACCESS_VULNERABILITY_TARGET, seed=RANDOM_SEED)
            sd_res = eval_outcome_suite(
                dtag, sp_d["df_val"], sp_d["df_test"], sp_d["y_train"].to_numpy(), sp_d["y_val"].to_numpy(), sp_d["y_test"].to_numpy(),
                sp_d["X_train"], sp_d["groups_train"].to_numpy(), sp_d["X_val"], sp_d["X_test"], fset, hp_b, boot_a,
                codes=["M3", "M5", "M5_ABL"], run_fairness_all=False,
            )
            leak_decomp[dtag] = {k: v for k, v in sd_res.items() if not k.startswith("_")}
        out["task_b_clean_xent"] = {"primary_suite": suite_bx_clean, "iecv_5fold_clean_xent": iecv_bx, "leakage_decomposition": leak_decomp}
        print(f"  [Task B X_ent] champ_val={suite_bx_clean['champion_by_val_score']} | IECV X_ent M5={iecv_bx['means']['M5']} vs Abl={iecv_bx['means']['M5_ABL']} (p={iecv_bx['M5_vs_Abl_paired_t_p']})", flush=True)
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print("  -> N10-2/5 checkpoint saved", flush=True)

    # 3. Sensibilidad de fronteras de hiperparámetros en Validación (M3 y M5)
    if "hp_boundary_sensitivity" not in out:
        print("[N10-3/5] Ejecutando sensibilidad de fronteras Optuna (Train/Val) para M3 y M5...", flush=True)
        out["hp_boundary_sensitivity"] = run_boundary_hp_sensitivity(df_work, hp_a, hp_b)
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print("  -> N10-3/5 checkpoint saved", flush=True)

    # 4. MNAR conjunto + Manski completo + EPV/Riley exacto
    if "mnar_and_manski" not in out:
        print("[N10-4/5] Ejecutando bootstrap conjunto V022xV021 + MNAR y cotas Manski...", flush=True)
        out["mnar_and_manski"] = run_joint_mnar_and_manski(df_work, hp_a, hp_b)
        sw_all = df_work["factor_ponderacion"].to_numpy(dtype=float)
        deff_kish = float(len(sw_all) * np.sum(sw_all ** 2) / (np.sum(sw_all) ** 2))
        epv_riley = {}
        task_a_suites = out["task_a_disaggregated"]
        suite_bx_clean = out["task_b_clean_xent"]["primary_suite"]
        for tag, suite_ref, tcol, mref, p_cnt in [
            ("bpn_oms", task_a_suites["bpn_oms"], "bajo_peso_nacer", "M2", 25),
            ("composite_operational", task_a_suites["composite_operational"], PRIMARY_CLINICAL_TARGET, "M3", 25),
            ("task_b_xent", suite_bx_clean, ACCESS_VULNERABILITY_TARGET, suite_bx_clean["champion_by_val_score"], 22),
        ]:
            sp_e = split_development_and_test(df_work, BASELINE_CLINICAL_FEATURES if p_cnt == 25 else STRICT_T0_FEATURES, tcol, seed=RANDOM_SEED)
            ev_tr = int(sp_e["y_train"].sum())
            prev_all = float(df_work[tcol].mean())
            _, [_, p_te_r], _ = fit_oof_platt_raw_and_cal(
                mref, hp_a if p_cnt == 25 else hp_b, sp_e["X_train"], sp_e["y_train"].to_numpy(), sp_e["groups_train"].to_numpy(),
                [sp_e["X_val"], sp_e["X_test"]], BASELINE_CLINICAL_FEATURES if p_cnt == 25 else STRICT_T0_FEATURES,
            )
            cs_r = compute_cox_snell_r2(sp_e["y_test"].to_numpy(), p_te_r)
            epv_riley[tag] = {
                "events_train": ev_tr,
                "n_train": int(len(sp_e["X_train"])),
                "p_predictors": p_cnt,
                "epv_observed_gross": round(ev_tr / p_cnt, 2),
                "epv_observed_deff15": round((ev_tr / 1.50) / p_cnt, 2),
                "epv_observed_kish_deff": round((ev_tr / deff_kish) / p_cnt, 2),
                "r2_cox_snell_observed": cs_r["r2_cox_snell"],
                "riley_deff_15": riley_n1_n2_deff(prev_all, p_cnt, cs_r["r2_cox_snell"], 1.50),
                "riley_deff_kish": riley_n1_n2_deff(prev_all, p_cnt, cs_r["r2_cox_snell"], deff_kish),
            }
        out["epv_and_riley"] = {"deff_kish": round(deff_kish, 4), "outcomes": epv_riley}
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print("  -> N10-4/5 checkpoint saved", flush=True)

    # 5. Protocolo reproducible de latencia CPU
    if "latency_benchmark" not in out:
        print("[N10-5/5] Ejecutando protocolo formal de latencia CPU...", flush=True)
        out["latency_benchmark"] = benchmark_latency_protocol(df_work, hp_a)
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[N10 DONE] Guardado {out_path} en {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
