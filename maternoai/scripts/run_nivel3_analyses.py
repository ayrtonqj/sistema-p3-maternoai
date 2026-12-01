# -*- coding: utf-8 -*-
"""
Análisis complementarios Nivel 3 (Q1) para MaternoAI (INV-03):
1. Sensibilidad de umbrales operativos (Youden J, Top-30 % vigilancia, F2) en Validación -> Test (n = 3.120)
   para M1-M5 en Tarea A (morbilidad_neonatal) y Tarea B (control_inadecuado), con matrices de confusión
   completas (VP, FP, VN, FN, Sens, Espec, FPR, VPP, VPN, tasa de alertas) y McNemar Holm-Bonferroni bajo Youden.
2. Evaluación integral de equidad bajo umbral Youden (Tarea A M2 y Tarea B M5): ROC-AUC, W-AUC (IC_cl),
   Brier, Brier W, ECE por subgrupo, TPR, TNR (Especificidad), FPR, VPP, DR (IC_cl), ΔFPR y ΔSP.
3. Sensibilidad temporal estricta t0_estricto (22 predictores pre-gestacionales/basales puros, excluyendo
   anemia_gestacional_diag, embarazo_multiple y embarazo_no_deseado) vs. t0_gestacional (25 predictores),
   con prueba pareada de DeLong en Test (n = 3.120).
4. Validación geográfica cruzada externa de 5 pliegues cubriendo los 25 departamentos del Perú
   (estratificada por macro-región; 5 departamentos por pliegue) para M1, M2, M3, M5 y M5-Abl (HistGB).

Exporta resultados reales en Articulo-Cientifico/system_results_nivel3.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from statsmodels.stats.multitest import multipletests
from xgboost import XGBClassifier

current_dir = Path(__file__).resolve().parent
maternoai_root = current_dir.parent
repo_root = maternoai_root.parent
src_dir = maternoai_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from maternoai.config import (
    ACCESS_VULNERABILITY_TARGET,
    ARTIFACTS_DIR,
    BASELINE_CLINICAL_FEATURES,
    PRIMARY_CLINICAL_TARGET,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
)
from maternoai.etl.preprocessing import build_preprocessor
from maternoai.models.calibrator import ProbabilityCalibrator, compute_calibration_diagnostics
from maternoai.models.m5_oof_bayes_boost import OOFBayesBoostClassifier
from maternoai.models.metrics import compute_calibration
from maternoai.models.stats_tests import cluster_bootstrap_ci, delong_roc_test, mcnemar_test
from maternoai.models.training_orchestrator import CalibratedModelWrapper, split_development_and_test

STRICT_EXCLUDED_3 = [
    "anemia_gestacional_diag",
    "embarazo_multiple",
    "embarazo_no_deseado",
]
STRICT_T0_FEATURES = [f for f in BASELINE_CLINICAL_FEATURES if f not in STRICT_EXCLUDED_3]
assert len(BASELINE_CLINICAL_FEATURES) == 25
assert len(STRICT_T0_FEATURES) == 22


def select_youden_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    grid = np.linspace(0.05, 0.75, 141)
    best_thr, best_j = 0.5, -2.0
    for thr in grid:
        pred = (p_val >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        j = sens + spec - 1.0
        if j > best_j:
            best_j = j
            best_thr = float(thr)
    return round(best_thr, 4)


def select_top_k_threshold(p_val: np.ndarray, top_frac: float = 0.30) -> float:
    return round(float(np.quantile(p_val, 1.0 - top_frac)), 4)


def eval_threshold_metrics(y_true: np.ndarray, p_cal: np.ndarray, thr: float) -> dict:
    pred = (p_cal >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    fpr = fp / max(fp + tn, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    f1 = f1_score(y_true, pred, zero_division=0)
    alert_rate = float(pred.mean())
    return {
        "threshold": round(float(thr), 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "sens": round(float(sens), 4),
        "spec": round(float(spec), 4),
        "fpr": round(float(fpr), 4),
        "ppv": round(float(ppv), 4),
        "npv": round(float(npv), 4),
        "f1": round(float(f1), 4),
        "youden_j": round(float(sens + spec - 1.0), 4),
        "alert_rate_pct": round(alert_rate * 100.0, 2),
    }


def evaluate_comprehensive_fairness(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    p_test: np.ndarray,
    thr_youden: float,
) -> dict:
    sw = df_test["factor_ponderacion"].to_numpy(dtype=float)
    cl = df_test["conglomerado"].to_numpy()
    rural = df_test["area_residencia_rural"].to_numpy() == 1
    orig = df_test["lengua_originaria"].to_numpy() == 1
    q_low = df_test["quintil_riqueza"].to_numpy() <= 2
    ed_low = df_test["educacion_num"].to_numpy() <= 1

    def _sub(mask: np.ndarray) -> dict:
        yt, pt, swm, clm = y_test[mask], p_test[mask], sw[mask], cl[mask]
        pred = (pt >= thr_youden).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
        tpr = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        fpr = fp / max(fp + tn, 1)
        ppv = tp / max(tp + fp, 1)
        w_tpr = float(swm[(yt == 1) & (pred == 1)].sum() / max(swm[yt == 1].sum(), 1e-9))
        w_spec = float(swm[(yt == 0) & (pred == 0)].sum() / max(swm[yt == 0].sum(), 1e-9))
        auc_u = float(roc_auc_score(yt, pt)) if len(np.unique(yt)) == 2 else 0.5
        auc_w = float(roc_auc_score(yt, pt, sample_weight=swm)) if len(np.unique(yt)) == 2 else 0.5
        cb = cluster_bootstrap_ci(yt, pt, clm, sample_weight=swm, n_bootstraps=1000, seed=RANDOM_SEED)
        auc_lo, auc_hi = cb["roc_auc_ci95"]
        bs_u = float(brier_score_loss(yt, pt))
        bs_w = float(brier_score_loss(yt, pt, sample_weight=swm))
        ece_u = float(compute_calibration_diagnostics(yt, pt, n_bins=10)["ece"])
        return {
            "n": int(mask.sum()),
            "pos": int(yt.sum()),
            "prev_pct": round(float(yt.mean()) * 100.0, 2),
            "roc_auc": round(auc_u, 4),
            "w_auc": round(float(auc_w), 4),
            "w_auc_ci95": [round(float(auc_lo), 4), round(float(auc_hi), 4)],
            "brier": round(bs_u, 4),
            "brier_w": round(bs_w, 4),
            "ece": round(float(ece_u), 4),
            "tpr": round(float(tpr), 4),
            "w_tpr": round(w_tpr, 4),
            "spec": round(float(spec), 4),
            "w_spec": round(w_spec, 4),
            "fpr": round(float(fpr), 4),
            "ppv": round(float(ppv), 4),
            "sel_rate": round(float(pred.mean()), 4),
        }

    # Cluster bootstrap for DR and ΔFPR rural vs urban
    u_cl, inv = np.unique(cl, return_inverse=True)
    cl_idx = [np.where(inv == i)[0] for i in range(len(u_cl))]
    rng = np.random.RandomState(RANDOM_SEED)
    dr_boot, dfpr_boot, dsp_boot = [], [], []
    for _ in range(1000):
        sc = rng.randint(0, len(cl_idx), len(cl_idx))
        idx = np.concatenate([cl_idx[c] for c in sc])
        yb, pb, rb = y_test[idx], p_test[idx], rural[idx]
        pred_b = (pb >= thr_youden).astype(int)
        if yb[rb].sum() > 0 and yb[~rb].sum() > 0 and (yb[rb] == 0).sum() > 0 and (yb[~rb] == 0).sum() > 0:
            tpr_r = pred_b[rb & (yb == 1)].mean()
            tpr_u = pred_b[~rb & (yb == 1)].mean()
            fpr_r = pred_b[rb & (yb == 0)].mean()
            fpr_u = pred_b[~rb & (yb == 0)].mean()
            if tpr_u > 0:
                dr_boot.append(tpr_r / tpr_u)
            dfpr_boot.append(fpr_r - fpr_u)
            dsp_boot.append(pred_b[rb].mean() - pred_b[~rb].mean())

    m_r = _sub(rural)
    m_u = _sub(~rural)
    regions = {}
    for reg in ["Costa", "Sierra", "Selva", "Lima"]:
        col = f"region_{reg}"
        mask = df_test[col].to_numpy() == 1
        if mask.sum() > 0:
            regions[reg] = _sub(mask)

    return {
        "threshold_youden": thr_youden,
        "rural": m_r,
        "urban": m_u,
        "dr": round(m_r["tpr"] / max(m_u["tpr"], 1e-6), 4),
        "dr_ci95": [round(float(np.percentile(dr_boot, 2.5)), 4), round(float(np.percentile(dr_boot, 97.5)), 4)],
        "delta_fpr": round(m_r["fpr"] - m_u["fpr"], 4),
        "delta_fpr_ci95": [round(float(np.percentile(dfpr_boot, 2.5)), 4), round(float(np.percentile(dfpr_boot, 97.5)), 4)],
        "delta_sp": round(m_r["sel_rate"] - m_u["sel_rate"], 4),
        "delta_sp_ci95": [round(float(np.percentile(dsp_boot, 2.5)), 4), round(float(np.percentile(dsp_boot, 97.5)), 4)],
        "regions": regions,
        "lang_orig": _sub(orig),
        "lang_cast": _sub(~orig),
        "wealth_q12": _sub(q_low),
        "wealth_q35": _sub(~q_low),
        "educ_prim": _sub(ed_low),
        "educ_sec_sup": _sub(~ed_low),
    }


def build_estimator_from_hp(code: str, hp: dict, y_dev: np.ndarray, features: list[str]):
    pos_cnt = int((y_dev == 1).sum())
    neg_cnt = int((y_dev == 0).sum())
    spw = float(neg_cnt / max(pos_cnt, 1))
    prep = build_preprocessor(features, scaler_type="robust", imputer_type="median", add_missing_indicators=True)
    if code == "M1":
        clf = LogisticRegression(
            penalty=hp.get("penalty", "elasticnet"),
            C=float(hp.get("C", 0.15)),
            l1_ratio=float(hp.get("l1_ratio", 0.5)) if hp.get("penalty") == "elasticnet" else None,
            solver="saga",
            max_iter=600,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        )
        return Pipeline([("prep", prep), ("clf", clf)])
    if code == "M2":
        clf = RandomForestClassifier(
            n_estimators=int(hp.get("n_estimators", 300)),
            max_depth=int(hp.get("max_depth", 8)),
            min_samples_leaf=int(hp.get("min_samples_leaf", 10)),
            criterion=hp.get("criterion", "log_loss"),
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )
        return Pipeline([("prep", prep), ("clf", clf)])
    if code == "M3":
        clf = XGBClassifier(
            n_estimators=350,
            learning_rate=float(hp.get("learning_rate", 0.03)),
            max_depth=int(hp.get("max_depth", 4)),
            reg_alpha=float(hp.get("reg_alpha", 0.05)),
            reg_lambda=float(hp.get("reg_lambda", 5.0)),
            subsample=float(hp.get("subsample", 0.85)),
            colsample_bytree=float(hp.get("colsample_bytree", 0.85)),
            scale_pos_weight=spw,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )
        return Pipeline([("prep", prep), ("clf", clf)])
    if code == "M5":
        return OOFBayesBoostClassifier(
            m_smoothing=float(hp.get("m_smoothing", 12.0)),
            learning_rate=float(hp.get("learning_rate", 0.02)),
            max_leaf_nodes=int(hp.get("max_leaf_nodes", 20)),
            max_depth=int(hp.get("max_depth", 3)),
            min_samples_leaf=int(hp.get("min_samples_leaf", 25)),
            l2_regularization=float(hp.get("l2_regularization", 0.1)),
            class_weight="balanced",
            n_oof_folds=5,
            random_state=RANDOM_SEED,
        )
    if code == "M5_ABL":
        clf = HistGradientBoostingClassifier(
            learning_rate=float(hp.get("learning_rate", 0.02)),
            max_leaf_nodes=int(hp.get("max_leaf_nodes", 20)),
            max_depth=int(hp.get("max_depth", 3)),
            min_samples_leaf=int(hp.get("min_samples_leaf", 25)),
            l2_regularization=float(hp.get("l2_regularization", 0.1)),
            max_iter=300,
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            random_state=RANDOM_SEED,
        )
        return Pipeline([("prep", prep), ("clf", clf)])
    raise ValueError(code)


def fit_platt_oof_and_predict_multi(
    code: str,
    hp: dict,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    g_dev: np.ndarray,
    X_evals: list[pd.DataFrame],
    features: list[str],
) -> list[np.ndarray]:
    cv = StratifiedGroupKFold(n_splits=5)
    oof_raw = np.zeros(len(y_dev), dtype=float)
    for tr_i, va_i in cv.split(X_dev, y_dev, g_dev):
        est = build_estimator_from_hp(code, hp, y_dev[tr_i], features)
        est.fit(X_dev.iloc[tr_i], y_dev[tr_i])
        oof_raw[va_i] = est.predict_proba(X_dev.iloc[va_i])[:, 1]

    cal = ProbabilityCalibrator(method="sigmoid")
    cal.fit(y_dev, oof_raw)

    full_est = build_estimator_from_hp(code, hp, y_dev, features)
    full_est.fit(X_dev, y_dev)
    return [cal.transform(full_est.predict_proba(Xe)[:, 1]) for Xe in X_evals]


def run_strict_t0_sensitivity(
    df: pd.DataFrame,
    target_col: str,
    hp_map: dict[str, dict],
    probs_25_test: dict[str, np.ndarray],
) -> dict:
    splits = split_development_and_test(df, STRICT_T0_FEATURES, target_col, group_col="departamento", seed=RANDOM_SEED)
    X_dev = splits["X_train"]
    y_dev = splits["y_train"].to_numpy()
    g_dev = splits["groups_train"].to_numpy()
    X_val = splits["X_val"]
    y_val = splits["y_val"].to_numpy()
    X_test = splits["X_test"]
    y_test = splits["y_test"].to_numpy()
    sw_test = splits["df_test"]["factor_ponderacion"].to_numpy(dtype=float)
    cl_test = splits["df_test"]["conglomerado"].to_numpy()

    out = {}
    for code in ["M1", "M2", "M3", "M5", "M5_ABL"]:
        hp_key = "M5" if code == "M5_ABL" else code
        p_val, p_test = fit_platt_oof_and_predict_multi(
            code, hp_map[hp_key], X_dev, y_dev, g_dev, [X_val, X_test], STRICT_T0_FEATURES
        )
        thr_y = select_youden_threshold(y_val, p_val)
        auc_u = float(roc_auc_score(y_test, p_test))
        auc_w = float(roc_auc_score(y_test, p_test, sample_weight=sw_test))
        cb = cluster_bootstrap_ci(y_test, p_test, cl_test, sample_weight=sw_test, n_bootstraps=1000, seed=RANDOM_SEED)
        lo, hi = cb["roc_auc_ci95"]
        pr_u = float(average_precision_score(y_test, p_test))
        bs_u = float(brier_score_loss(y_test, p_test))
        ece_u = float(compute_calibration_diagnostics(y_test, p_test, n_bins=10)["ece"])
        y_met = eval_threshold_metrics(y_test, p_test, thr_y)

        delong_p = None
        delta_auc = None
        if code in probs_25_test:
            _, _, p_dl = delong_roc_test(y_test, probs_25_test[code], p_test)
            delong_p = round(float(p_dl), 6)
            delta_auc = round(auc_u - float(roc_auc_score(y_test, probs_25_test[code])), 4)

        out[code] = {
            "roc_auc_22": round(auc_u, 4),
            "w_auc_22": round(float(auc_w), 4),
            "w_auc_22_ci95": [round(float(lo), 4), round(float(hi), 4)],
            "pr_auc_22": round(pr_u, 4),
            "brier_22": round(bs_u, 4),
            "ece_22": round(float(ece_u), 4),
            "delta_auc_vs_25": delta_auc,
            "delong_p_vs_25": delong_p,
            "youden": y_met,
        }
    return out


def make_5_macro_balanced_geo_folds(df: pd.DataFrame) -> list[list[str]]:
    """Particiona los 25 departamentos en 5 pliegues externos balanceados por macro-región (5 dptos/pliegue)."""
    reg_cols = ["region_Costa", "region_Sierra", "region_Selva", "region_Lima"]
    dept_info = []
    for dept, g in df.groupby("departamento"):
        dom = max(reg_cols, key=lambda c: g[c].mean())
        dept_info.append((dept, dom, len(g)))
    dept_df = pd.DataFrame(dept_info, columns=["dept", "macro", "n"])
    # Orden determinista por macro-región y tamaño descendente, asignando tipo serpiente a 5 pliegues
    dept_df = dept_df.sort_values(["macro", "n"], ascending=[True, False]).reset_index(drop=True)
    folds: list[list[str]] = [[] for _ in range(5)]
    for i, row in dept_df.iterrows():
        block = i // 5
        pos = i % 5
        f_idx = pos if block % 2 == 0 else (4 - pos)
        folds[f_idx].append(row["dept"])
    return folds


def run_5fold_geographic_cv(
    df: pd.DataFrame,
    target_col: str,
    hp_map: dict[str, dict],
) -> dict:
    folds = make_5_macro_balanced_geo_folds(df)
    fold_records = {c: [] for c in ["M1", "M2", "M3", "M5", "M5_ABL"]}
    fold_meta = []

    for f_idx, test_depts in enumerate(folds):
        mask_te = df["departamento"].isin(test_depts)
        df_dev = df[~mask_te].reset_index(drop=True)
        df_te = df[mask_te].reset_index(drop=True)

        X_dev = df_dev[BASELINE_CLINICAL_FEATURES]
        y_dev = df_dev[target_col].to_numpy(dtype=int)
        g_dev = df_dev["departamento"].to_numpy()
        X_te = df_te[BASELINE_CLINICAL_FEATURES]
        y_te = df_te[target_col].to_numpy(dtype=int)
        sw_te = df_te["factor_ponderacion"].to_numpy(dtype=float)

        fold_meta.append({
            "fold": f_idx + 1,
            "depts": sorted(test_depts),
            "n_test": int(len(df_te)),
            "prev_pct": round(float(y_te.mean()) * 100.0, 2),
        })

        for code in ["M1", "M2", "M3", "M5", "M5_ABL"]:
            hp_key = "M5" if code == "M5_ABL" else code
            p_te = fit_platt_oof_and_predict_multi(
                code, hp_map[hp_key], X_dev, y_dev, g_dev, [X_te], BASELINE_CLINICAL_FEATURES
            )[0]
            auc_u = float(roc_auc_score(y_te, p_te))
            auc_w = float(roc_auc_score(y_te, p_te, sample_weight=sw_te))
            bs_u = float(brier_score_loss(y_te, p_te))
            ece_u = float(compute_calibration_diagnostics(y_te, p_te, n_bins=10)["ece"])
            fold_records[code].append({
                "fold": f_idx + 1,
                "roc_auc": round(auc_u, 4),
                "w_auc": round(auc_w, 4),
                "brier": round(bs_u, 4),
                "ece": round(float(ece_u), 4),
            })

    summary = {}
    for code, recs in fold_records.items():
        aucs = [r["roc_auc"] for r in recs]
        waucs = [r["w_auc"] for r in recs]
        bss = [r["brier"] for r in recs]
        eces = [r["ece"] for r in recs]
        summary[code] = {
            "roc_auc_mean": round(float(np.mean(aucs)), 4),
            "roc_auc_sd": round(float(np.std(aucs, ddof=1)), 4),
            "roc_auc_min": round(float(np.min(aucs)), 4),
            "roc_auc_max": round(float(np.max(aucs)), 4),
            "w_auc_mean": round(float(np.mean(waucs)), 4),
            "w_auc_sd": round(float(np.std(waucs, ddof=1)), 4),
            "brier_mean": round(float(np.mean(bss)), 4),
            "brier_sd": round(float(np.std(bss, ddof=1)), 4),
            "ece_mean": round(float(np.mean(eces)), 4),
            "ece_sd": round(float(np.std(eces, ddof=1)), 4),
            "folds": recs,
        }
    return {"folds_meta": fold_meta, "summary": summary}


def analyze_task_thresholds_and_fairness(
    df: pd.DataFrame,
    target_col: str,
    task_json: dict,
    exp_dir: Path,
) -> tuple[dict, dict[str, np.ndarray]]:
    splits = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, target_col, group_col="departamento", seed=RANDOM_SEED)
    X_val = splits["X_val"]
    y_val = splits["y_val"].to_numpy()
    X_test = splits["X_test"]
    y_test = splits["y_test"].to_numpy()

    thresholds_out = {}
    probs_test_map = {}
    youden_preds_map = {}
    val_aucs = {}

    for code in ["M1", "M2", "M3", "M4", "M5"]:
        m = CalibratedModelWrapper.load(exp_dir / f"{code.lower()}_model.joblib")
        p_val = m.predict_proba(X_val)
        p_test = m.predict_proba(X_test)
        probs_test_map[code] = p_test
        val_aucs[code] = round(float(roc_auc_score(y_val, p_val)), 4)

        thr_youden = select_youden_threshold(y_val, p_val)
        thr_top30 = select_top_k_threshold(p_val, top_frac=0.30)
        thr_f2 = round(float(m.threshold), 4)

        y_met = eval_threshold_metrics(y_test, p_test, thr_youden)
        t30_met = eval_threshold_metrics(y_test, p_test, thr_top30)
        f2_met = eval_threshold_metrics(y_test, p_test, thr_f2)
        youden_preds_map[code] = (p_test >= thr_youden).astype(int)

        thresholds_out[code] = {
            "val_roc_auc": val_aucs[code],
            "youden": y_met,
            "top30": t30_met,
            "f2": f2_met,
        }

    # Pairwise McNemar under Youden threshold (Holm-Bonferroni)
    codes = ["M1", "M2", "M3", "M4", "M5"]
    pairs = []
    raw_p = []
    for i in range(len(codes)):
        for j in range(i + 1, len(codes)):
            a, b = codes[i], codes[j]
            _, pm = mcnemar_test(y_test, youden_preds_map[a], youden_preds_map[b])
            pairs.append(f"{a} vs. {b}")
            raw_p.append(float(pm))
    _, holm_p, _, _ = multipletests(raw_p, method="holm")
    youden_mcnemar = [
        {"pair": p, "mcnemar_youden_raw": round(r, 6), "mcnemar_youden_holm": round(float(h), 6)}
        for p, r, h in zip(pairs, raw_p, holm_p)
    ]

    # Comprehensive fairness for validation-selected champion under Youden
    champ = task_json["manifest"]["champion_code"]
    fair_youden = evaluate_comprehensive_fairness(
        splits["df_test"], y_test, probs_test_map[champ], thresholds_out[champ]["youden"]["threshold"]
    )
    return {
        "champion_code": champ,
        "thresholds": thresholds_out,
        "youden_mcnemar_holm": youden_mcnemar,
        "fairness_youden": fair_youden,
    }, probs_test_map


def main():
    t0 = time.perf_counter()
    df = pd.read_parquet(PROCESSED_DATA_DIR / "endes_2024_cohort.parquet")
    n2_path = repo_root / "Articulo-Cientifico" / "system_results_nivel2.json"
    n2 = json.loads(n2_path.read_text(encoding="utf-8"))

    exp_a = n2["task_a_morbilidad"]["manifest"]["experiment_id"]
    exp_b = n2["task_b_acceso_cpn"]["manifest"]["experiment_id"]
    print(f"Loaded Nivel 2 experiments: A={exp_a}, B={exp_b}")

    print("[1/4] Analyzing thresholds (Youden, Top-30%, F2) & comprehensive fairness...")
    ta_n3, probs_a_25 = analyze_task_thresholds_and_fairness(
        df, PRIMARY_CLINICAL_TARGET, n2["task_a_morbilidad"], ARTIFACTS_DIR / exp_a
    )
    tb_n3, probs_b_25 = analyze_task_thresholds_and_fairness(
        df, ACCESS_VULNERABILITY_TARGET, n2["task_b_acceso_cpn"], ARTIFACTS_DIR / exp_b
    )

    hp_a = {r["codigo"]: r["hiperparametros"] for r in n2["task_a_morbilidad"]["manifest"]["results"]}
    hp_b = {r["codigo"]: r["hiperparametros"] for r in n2["task_b_acceso_cpn"]["manifest"]["results"]}

    print("[2/4] Running strict pre-gestational t0 sensitivity (22 vs 25 features)...")
    strict_a = run_strict_t0_sensitivity(df, PRIMARY_CLINICAL_TARGET, hp_a, probs_a_25)
    strict_b = run_strict_t0_sensitivity(df, ACCESS_VULNERABILITY_TARGET, hp_b, probs_b_25)

    print("[3/4] Running 5-fold geographic external CV across all 25 Peruvian departments...")
    geocv_a = run_5fold_geographic_cv(df, PRIMARY_CLINICAL_TARGET, hp_a)
    geocv_b = run_5fold_geographic_cv(df, ACCESS_VULNERABILITY_TARGET, hp_b)

    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "nivel2_exp_a": exp_a,
        "nivel2_exp_b": exp_b,
        "strict_t0_features": STRICT_T0_FEATURES,
        "strict_t0_excluded": STRICT_EXCLUDED_3,
        "task_a": {
            **ta_n3,
            "strict_t0_22": strict_a,
            "geo_cv_5fold": geocv_a,
        },
        "task_b": {
            **tb_n3,
            "strict_t0_22": strict_b,
            "geo_cv_5fold": geocv_b,
        },
    }

    out_path = repo_root / "Articulo-Cientifico" / "system_results_nivel3.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(f"[4/4] Saved {out_path} in {elapsed:.1f}s")

    # Compact console summary
    print("\n=== TASK A (Morbilidad Neonatal) — Youden vs Top-30% vs F2 ===")
    for c in ["M1", "M2", "M3", "M4", "M5"]:
        y_m = ta_n3["thresholds"][c]["youden"]
        t30 = ta_n3["thresholds"][c]["top30"]
        print(f"  {c}: Youden thr={y_m['threshold']:.2f} Sens={y_m['sens']:.4f} Spec={y_m['spec']:.4f} FPR={y_m['fpr']:.4f} PPV={y_m['ppv']:.4f} VPN={y_m['npv']:.4f} Alert={y_m['alert_rate_pct']:.1f}% | Top30 Sens={t30['sens']:.4f} Spec={t30['spec']:.4f}")
    print("  Fairness Youden (M2): DR=", ta_n3["fairness_youden"]["dr"], ta_n3["fairness_youden"]["dr_ci95"], "dFPR=", ta_n3["fairness_youden"]["delta_fpr"], "Rural Spec=", ta_n3["fairness_youden"]["rural"]["spec"], "Urban Spec=", ta_n3["fairness_youden"]["urban"]["spec"])
    print("  Strict t0 (22 feats):", {k: (v["roc_auc_22"], v["delta_auc_vs_25"], v["delong_p_vs_25"]) for k, v in strict_a.items()})
    print("  Geo-CV 5-fold (25 dptos):", {k: f"{v['roc_auc_mean']:.4f}±{v['roc_auc_sd']:.4f}" for k, v in geocv_a["summary"].items()})

    print("\n=== TASK B (CPN <6) — Youden vs Top-30% vs F2 ===")
    for c in ["M1", "M2", "M3", "M4", "M5"]:
        y_m = tb_n3["thresholds"][c]["youden"]
        t30 = tb_n3["thresholds"][c]["top30"]
        print(f"  {c}: Youden thr={y_m['threshold']:.2f} Sens={y_m['sens']:.4f} Spec={y_m['spec']:.4f} FPR={y_m['fpr']:.4f} PPV={y_m['ppv']:.4f} VPN={y_m['npv']:.4f} Alert={y_m['alert_rate_pct']:.1f}% | Top30 Sens={t30['sens']:.4f} Spec={t30['spec']:.4f}")
    print("  Fairness Youden (M5): DR=", tb_n3["fairness_youden"]["dr"], tb_n3["fairness_youden"]["dr_ci95"], "dFPR=", tb_n3["fairness_youden"]["delta_fpr"], "Rural Spec=", tb_n3["fairness_youden"]["rural"]["spec"], "Urban Spec=", tb_n3["fairness_youden"]["urban"]["spec"])
    print("  Strict t0 (22 feats):", {k: (v["roc_auc_22"], v["delta_auc_vs_25"], v["delong_p_vs_25"]) for k, v in strict_b.items()})
    print("  Geo-CV 5-fold (25 dptos):", {k: f"{v['roc_auc_mean']:.4f}±{v['roc_auc_sd']:.4f}" for k, v in geocv_b["summary"].items()})


if __name__ == "__main__":
    main()
