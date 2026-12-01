# -*- coding: utf-8 -*-
"""
Experimento limpio Nivel 2 (Q1) para MaternoAI (INV-03):
- Elimina fuga de CPN y variables posparto (usa 25 predictores basales / tempranos).
- Desenlace primario clínico puro: morbilidad_neonatal (BPN <2500g o Pretérmino <37 sem).
- Desenlace secundario independiente de acceso: control_inadecuado (<6 CPN).
- Partición por departamentos estratificada por las 4 macro-regiones (Selva incluida en Test).
- Calibración estricta sobre Train-OOF; umbral F2 y selección de campeón estrictamente en Validación.
- Evaluación en Test independiente: métricas simples y ponderadas (V005), cluster bootstrap (V021),
  pruebas pareadas con Holm-Bonferroni, ablación M5, equidad multi-subgrupo, DCA, SHAP y latencia.
- Regenera las 6 figuras HD (600 DPI) en Articulo-Cientifico/figuras/ y exporta system_results_nivel2.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from statsmodels.stats.multitest import multipletests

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
from maternoai.etl.preprocessing import compute_file_sha256, get_leakage_free_features
from maternoai.models.calibrator import ProbabilityCalibrator, compute_calibration_diagnostics
from maternoai.models.fairness import evaluate_fairness_rural_urban
from maternoai.models.metrics import compute_calibration, compute_clinical_metrics, compute_dca_curve
from maternoai.models.optimizer import OptimizationConfig, optimize_and_fit_model
from maternoai.models.stats_tests import (
    bootstrap_ci,
    cluster_bootstrap_ci,
    delong_roc_test,
    mcnemar_test,
    wilcoxon_error_test,
)
from maternoai.models.training_orchestrator import CalibratedModelWrapper, run_modular_training, split_development_and_test
from maternoai.xai.shap_explainer import MaternoShapExplainer

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

MODEL_COLORS = {
    "M1": "#64748B",
    "M2": "#10B981",
    "M3": "#D97706",
    "M4": "#4F46E5",
    "M5": "#DC2626",
}


def compute_baseline_table(df: pd.DataFrame, target_col: str) -> list[dict]:
    pos = df[df[target_col] == 1]
    neg = df[df[target_col] == 0]
    rows = []

    cont_vars = [
        ("Edad materna (años), media ± DE", "edad_materna"),
        ("Talla materna (cm), media ± DE", "talla_materna_cm"),
        ("Altitud residencial (msnm), mediana [RIC]", "altitud_msnm"),
        ("Paridad previa (partos), media ± DE", "paridad_previa"),
        ("Tiempo de traslado (min), mediana [RIC]", "distancia_minutos"),
        ("Controles prenatales (n.°)*, media ± DE", "numero_controles_total"),
        ("Semana de primer control*, media ± DE", "semana_primer_control"),
    ]
    for label, col in cont_vars:
        s_all = df[col].dropna()
        s_pos = pos[col].dropna()
        s_neg = neg[col].dropna()
        if "mediana" in label:
            all_s = f"{s_all.median():.1f} [{s_all.quantile(0.25):.1f}–{s_all.quantile(0.75):.1f}]"
            pos_s = f"{s_pos.median():.1f} [{s_pos.quantile(0.25):.1f}–{s_pos.quantile(0.75):.1f}]"
            neg_s = f"{s_neg.median():.1f} [{s_neg.quantile(0.25):.1f}–{s_neg.quantile(0.75):.1f}]"
            _, p_val = stats.mannwhitneyu(s_pos, s_neg, alternative="two-sided")
        else:
            all_s = f"{s_all.mean():.2f} ± {s_all.std():.2f}"
            pos_s = f"{s_pos.mean():.2f} ± {s_pos.std():.2f}"
            neg_s = f"{s_neg.mean():.2f} ± {s_neg.std():.2f}"
            _, p_val = stats.ttest_ind(s_pos, s_neg, equal_var=False)
        rows.append({
            "variable": label,
            "total": all_s,
            "positivo": pos_s,
            "negativo": neg_s,
            "p_value": "< 0,001" if p_val < 0.001 else f"{p_val:.3f}".replace(".", ","),
        })

    bin_vars = [
        ("Área de residencia rural, n (%)", "area_residencia_rural", lambda s: s == 1),
        ("Quintil de riqueza inferior (Q1–Q2), n (%)", "quintil_riqueza", lambda s: s <= 2),
        ("Lengua materna originaria, n (%)", "lengua_originaria", lambda s: s == 1),
        ("Sin servicios básicos en vivienda, n (%)", "vivienda_servicios_basicos", lambda s: s == 0),
        ("Anemia diagnosticada en gestación, n (%)", "anemia_gestacional_diag", lambda s: s == 1),
        ("Pérdida gestacional previa (V228), n (%)", "perdida_gestacional_previa", lambda s: s == 1),
        ("Gestación múltiple (gemelar/múltiple), n (%)", "embarazo_multiple", lambda s: s == 1),
        ("Embarazo no deseado en concepción, n (%)", "embarazo_no_deseado", lambda s: s == 1),
        ("Periodo intergenésico corto (<24 m), n (%)", "periodo_intergenesico_corto", lambda s: s == 1),
        ("Antecedente de cesárea previa, n (%)", "antecedente_cesarea", lambda s: s == 1),
        ("Control prenatal inadecuado (<6 CPN)*, n (%)", "control_inadecuado", lambda s: s == 1),
        ("Bajo peso al nacer (<2500 g)**, n (%)", "bajo_peso_nacer", lambda s: s == 1),
        ("Parto pretérmino (<37 sem)**, n (%)", "parto_pretermino", lambda s: s == 1),
    ]
    for label, col, pred in bin_vars:
        sub_all = df[col].dropna()
        sub_pos = pos[col].dropna()
        sub_neg = neg[col].dropna()
        m_all = pred(sub_all)
        m_pos = pred(sub_pos)
        m_neg = pred(sub_neg)
        ct = np.array([[int(m_pos.sum()), int((~m_pos).sum())], [int(m_neg.sum()), int((~m_neg).sum())]])
        _, p_val, _, _ = stats.chi2_contingency(ct)
        rows.append({
            "variable": label,
            "total": f"{int(m_all.sum()):,} ({m_all.mean()*100:.1f}%)".replace(",", "."),
            "positivo": f"{int(m_pos.sum()):,} ({m_pos.mean()*100:.1f}%)".replace(",", "."),
            "negativo": f"{int(m_neg.sum()):,} ({m_neg.mean()*100:.1f}%)".replace(",", "."),
            "p_value": "< 0,001" if p_val < 0.001 else f"{p_val:.3f}".replace(".", ","),
        })
    return rows


def full_pairwise_holm(y_true: np.ndarray, probs_map: dict[str, np.ndarray], preds_map: dict[str, np.ndarray]) -> list[dict]:
    codes = ["M1", "M2", "M3", "M4", "M5"]
    pairs = [(codes[i], codes[j]) for i in range(len(codes)) for j in range(i + 1, len(codes))]
    raw_del, raw_mcn, raw_wil = [], [], []
    for a, b in pairs:
        _, _, p_d = delong_roc_test(y_true, probs_map[a], probs_map[b])
        _, p_m = mcnemar_test(y_true, preds_map[a], preds_map[b])
        _, p_w = wilcoxon_error_test(y_true, probs_map[a], probs_map[b])
        raw_del.append(p_d)
        raw_mcn.append(p_m)
        raw_wil.append(p_w)

    _, holm_del, _, _ = multipletests(raw_del, method="holm")
    _, holm_mcn, _, _ = multipletests(raw_mcn, method="holm")
    _, holm_wil, _, _ = multipletests(raw_wil, method="holm")

    out = []
    for idx, (a, b) in enumerate(pairs):
        out.append({
            "pair": f"{a} vs. {b}",
            "delong_p_raw": round(float(raw_del[idx]), 6),
            "delong_p_holm": round(float(holm_del[idx]), 6),
            "mcnemar_p_raw": round(float(raw_mcn[idx]), 6),
            "mcnemar_p_holm": round(float(holm_mcn[idx]), 6),
            "wilcoxon_p_raw": round(float(raw_wil[idx]), 6),
            "wilcoxon_p_holm": round(float(holm_wil[idx]), 6),
        })
    return out


def compute_subgroup_fairness(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    probs: np.ndarray,
    thr_global: float,
    df_val: pd.DataFrame,
    y_val: np.ndarray,
    probs_val: np.ndarray,
) -> dict:
    sw_test = df_test["factor_ponderacion"].to_numpy(dtype=float)
    cl_test = df_test["conglomerado"].to_numpy()
    rural_t = df_test["area_residencia_rural"].to_numpy() == 1
    rural_v = df_val["area_residencia_rural"].to_numpy() == 1

    # Umbrales estratificados ajustados en Validación (cuantil 0.25 de positivos para TPR objetivo ~0.75)
    pos_r_v = probs_val[rural_v & (y_val == 1)]
    pos_u_v = probs_val[(~rural_v) & (y_val == 1)]
    thr_r = float(np.quantile(pos_r_v, 0.25)) if len(pos_r_v) > 5 else thr_global
    thr_u = float(np.quantile(pos_u_v, 0.25)) if len(pos_u_v) > 5 else thr_global

    def _sub_metrics(mask: np.ndarray, thr: float) -> dict:
        yt = y_test[mask]
        yp = probs[mask]
        wt = sw_test[mask]
        cl = cl_test[mask]
        yhat = (yp >= thr).astype(int)
        auc_u = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) == 2 else 0.5
        auc_w = float(roc_auc_score(yt, yp, sample_weight=wt)) if len(np.unique(yt)) == 2 else 0.5
        bs_u = float(brier_score_loss(yt, yp))
        bs_w = float(brier_score_loss(yt, yp, sample_weight=wt))
        tpr_u = float(recall_score(yt, yhat, zero_division=0))
        tpr_w = float(recall_score(yt, yhat, sample_weight=wt, zero_division=0))
        tn, fp, fn, tp = confusion_matrix(yt, yhat, labels=[0, 1]).ravel()
        spec_u = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        ci = cluster_bootstrap_ci(yt, yp, cl, sample_weight=wt, n_bootstraps=1000) if len(np.unique(cl)) >= 5 else bootstrap_ci(yt, yp, n_bootstraps=1000)
        return {
            "n": int(mask.sum()),
            "pos": int(yt.sum()),
            "prev_pct": round(float(yt.mean() * 100), 2),
            "roc_auc": round(auc_u, 4),
            "weighted_roc_auc": round(auc_w, 4),
            "roc_auc_ci95": ci["roc_auc_ci95"],
            "brier": round(bs_u, 4),
            "weighted_brier": round(bs_w, 4),
            "tpr": round(tpr_u, 4),
            "weighted_tpr": round(tpr_w, 4),
            "spec": round(spec_u, 4),
            "sel_rate": round(float(yhat.mean()), 4),
        }

    m_rural_g = _sub_metrics(rural_t, thr_global)
    m_urban_g = _sub_metrics(~rural_t, thr_global)
    m_rural_s = _sub_metrics(rural_t, thr_r)
    m_urban_s = _sub_metrics(~rural_t, thr_u)

    # Cluster bootstrap para DR y ΔSP
    rng = np.random.RandomState(RANDOM_SEED)
    u_cl, inv = np.unique(cl_test, return_inverse=True)
    cl_idx = [np.where(inv == i)[0] for i in range(len(u_cl))]

    def _boot_dr_sp(tr: float, tu: float) -> tuple[tuple[float, float], tuple[float, float]]:
        drs, sps = [], []
        for _ in range(1000):
            s_c = rng.randint(0, len(cl_idx), len(cl_idx))
            idx = np.concatenate([cl_idx[c] for c in s_c])
            r_m = rural_t[idx]
            u_m = ~r_m
            if r_m.sum() == 0 or u_m.sum() == 0:
                continue
            yt_i, yp_i = y_test[idx], probs[idx]
            pr_r = (yp_i[r_m] >= tr).astype(int)
            pr_u = (yp_i[u_m] >= tu).astype(int)
            if yt_i[r_m].sum() == 0 or yt_i[u_m].sum() == 0:
                continue
            tr_v = recall_score(yt_i[r_m], pr_r, zero_division=0)
            tu_v = recall_score(yt_i[u_m], pr_u, zero_division=0)
            if tu_v > 0:
                drs.append(tr_v / tu_v)
            sps.append(pr_r.mean() - pr_u.mean())
        return (
            (round(float(np.percentile(drs, 2.5)), 4), round(float(np.percentile(drs, 97.5)), 4)),
            (round(float(np.percentile(sps, 2.5)), 4), round(float(np.percentile(sps, 97.5)), 4)),
        )

    dr_g_ci, sp_g_ci = _boot_dr_sp(thr_global, thr_global)
    dr_s_ci, sp_s_ci = _boot_dr_sp(thr_r, thr_u)

    regions = {}
    for reg in ["Costa", "Sierra", "Selva", "Lima"]:
        mk = (df_test["region_natural"].to_numpy() == reg)
        if mk.sum() > 0:
            regions[reg] = _sub_metrics(mk, thr_global)

    q_low = (df_test["quintil_riqueza"].to_numpy() <= 2)
    ed_low = (df_test["educacion_num"].to_numpy() <= 1)
    orig = (df_test["lengua_originaria"].to_numpy() == 1)

    return {
        "global_rural": m_rural_g,
        "global_urban": m_urban_g,
        "global_dr": round(m_rural_g["tpr"] / max(m_urban_g["tpr"], 1e-6), 4),
        "global_dr_ci95": dr_g_ci,
        "global_sp": round(m_rural_g["sel_rate"] - m_urban_g["sel_rate"], 4),
        "global_sp_ci95": sp_g_ci,
        "strat_thr_rural": round(thr_r, 4),
        "strat_thr_urban": round(thr_u, 4),
        "strat_rural": m_rural_s,
        "strat_urban": m_urban_s,
        "strat_dr": round(m_rural_s["tpr"] / max(m_urban_s["tpr"], 1e-6), 4),
        "strat_dr_ci95": dr_s_ci,
        "strat_sp": round(m_rural_s["sel_rate"] - m_urban_s["sel_rate"], 4),
        "strat_sp_ci95": sp_s_ci,
        "regions": regions,
        "wealth_q12": _sub_metrics(q_low, thr_global),
        "wealth_q35": _sub_metrics(~q_low, thr_global),
        "educ_prim": _sub_metrics(ed_low, thr_global),
        "educ_sec_sup": _sub_metrics(~ed_low, thr_global),
        "lang_orig": _sub_metrics(orig, thr_global),
        "lang_cast": _sub_metrics(~orig, thr_global),
    }


def measure_inference_and_ablation(
    df: pd.DataFrame,
    target_col: str,
    run_out: dict,
    exp_dir: Path,
    calibration_method: str,
) -> tuple[dict[str, dict], dict, dict]:
    valid_feats = run_out["manifest"]["valid_features"]
    splits = split_development_and_test(df, valid_feats, target_col, group_col="departamento", seed=RANDOM_SEED)
    X_test = splits["X_test"]
    y_test = splits["y_test"].to_numpy()
    sw_test = splits["df_test"]["factor_ponderacion"].to_numpy(dtype=float)

    latencies = {}
    probs_map, preds_map = {}, {}
    models_loaded = {}
    for code in ["M1", "M2", "M3", "M4", "M5"]:
        m = CalibratedModelWrapper.load(exp_dir / f"{code.lower()}_model.joblib")
        models_loaded[code] = m
        x1 = X_test.iloc[[0]]
        _ = m.predict_proba(x1)  # warmup
        t0 = time.perf_counter()
        for _ in range(50):
            _ = m.predict_proba(x1)
        single_ms = (time.perf_counter() - t0) / 50 * 1000.0

        t0 = time.perf_counter()
        p_all = m.predict_proba(X_test)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        probs_map[code] = p_all
        preds_map[code] = (p_all >= m.threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, preds_map[code], labels=[0, 1]).ravel()
        bs_null = float(y_test.mean() * (1.0 - y_test.mean()))
        bs_val = float(brier_score_loss(y_test, p_all))
        latencies[code] = {
            "single_ms": round(single_ms, 2),
            "batch_ms": round(batch_ms, 2),
            "ms_per_rec": round(batch_ms / len(X_test), 4),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "bss": round(1.0 - bs_val / max(bs_null, 1e-9), 4),
            "bs_null": round(bs_null, 4),
            "pr_auc_ci95": None,  # relleno abajo
        }
        # Bootstrap PR-AUC CI (1000 réplicas por conglomerados)
        cl = splits["df_test"]["conglomerado"].to_numpy()
        u_cl, inv = np.unique(cl, return_inverse=True)
        cl_idx = [np.where(inv == i)[0] for i in range(len(u_cl))]
        rng = np.random.RandomState(RANDOM_SEED)
        pr_boot = []
        for _ in range(1000):
            sc = rng.randint(0, len(cl_idx), len(cl_idx))
            idx = np.concatenate([cl_idx[c] for c in sc])
            if len(np.unique(y_test[idx])) == 2:
                pr_boot.append(average_precision_score(y_test[idx], p_all[idx], sample_weight=sw_test[idx]))
        latencies[code]["pr_auc_ci95"] = [
            round(float(np.percentile(pr_boot, 2.5)), 4),
            round(float(np.percentile(pr_boot, 97.5)), 4),
        ]

    # Ablación formal de M5: HistGradientBoosting sin bayes_prior_risk, mismos hiperparámetros + Train-OOF calibración
    m5_rec = [r for r in run_out["manifest"]["results"] if r["codigo"] == "M5"][0]
    hp = m5_rec["hiperparametros"]
    X_tr, y_tr = splits["X_train"], splits["y_train"]
    X_va, y_va = splits["X_val"], splits["y_val"]
    # OOF predictions for ablation HistGB
    from sklearn.model_selection import StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    oof_abl = np.zeros(len(X_tr), dtype=float)
    for tr_i, va_i in sgkf.split(X_tr, y_tr, splits["groups_train"]):
        h_f = HistGradientBoostingClassifier(
            learning_rate=hp.get("learning_rate", 0.05),
            max_iter=hp.get("max_iter", 700),
            max_leaf_nodes=hp.get("max_leaf_nodes", 31),
            max_depth=hp.get("max_depth", 6),
            min_samples_leaf=hp.get("min_samples_leaf", 20),
            l2_regularization=hp.get("l2_regularization", 1.0),
            early_stopping=True,
            n_iter_no_change=30,
            validation_fraction=0.15,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        )
        h_f.fit(X_tr.iloc[tr_i], y_tr.iloc[tr_i])
        oof_abl[va_i] = h_f.predict_proba(X_tr.iloc[va_i])[:, 1]
    h_full = HistGradientBoostingClassifier(
        learning_rate=hp.get("learning_rate", 0.05),
        max_iter=hp.get("max_iter", 700),
        max_leaf_nodes=hp.get("max_leaf_nodes", 31),
        max_depth=hp.get("max_depth", 6),
        min_samples_leaf=hp.get("min_samples_leaf", 20),
        l2_regularization=hp.get("l2_regularization", 1.0),
        early_stopping=True,
        n_iter_no_change=30,
        validation_fraction=0.15,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    h_full.fit(X_tr, y_tr)
    cal_abl = ProbabilityCalibrator(method=calibration_method).fit(y_tr.to_numpy(), oof_abl)
    p_abl_val = cal_abl.transform(h_full.predict_proba(X_va)[:, 1])
    thr_abl = cal_abl.select_threshold(y_va.to_numpy(), p_abl_val, criterion="f2")
    p_abl_test = cal_abl.transform(h_full.predict_proba(X_test)[:, 1])

    diag_abl = compute_calibration_diagnostics(y_test, p_abl_test)
    met_abl = compute_clinical_metrics(y_test, p_abl_test, threshold=thr_abl)
    _, _, p_del_abl = delong_roc_test(y_test, probs_map["M5"], p_abl_test)
    _, p_wil_abl = wilcoxon_error_test(y_test, probs_map["M5"], p_abl_test)
    bs_null = float(y_test.mean() * (1.0 - y_test.mean()))
    ablation = {
        "roc_auc": met_abl["roc_auc"],
        "pr_auc": met_abl["pr_auc"],
        "brier": met_abl["brier_score"],
        "bss": round(1.0 - met_abl["brier_score"] / bs_null, 4),
        "ece": diag_abl["ece"],
        "slope": diag_abl["calibration_slope"],
        "intercept": diag_abl["calibration_intercept"],
        "vs_m5_delong_p": round(p_del_abl, 4),
        "vs_m5_wilcoxon_p": round(p_wil_abl, 4),
    }
    return latencies, ablation, {"probs_map": probs_map, "preds_map": preds_map, "models": models_loaded, "splits": splits}


def generate_all_6_figures(
    fig_dir: Path,
    df_full: pd.DataFrame,
    task_a_bundle: dict,
    task_a_out: dict,
    task_b_bundle: dict,
    task_b_out: dict,
    fairness_a: dict,
) -> tuple[dict, dict]:
    # 1. Figura 1 limpia vectorial (sin viñeta duplicada)
    fig, ax = plt.subplots(figsize=(12.2, 5.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F8FAFC", ec="#1E3A8A"):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2", facecolor=fc, edgecolor=ec, lw=1.4)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top", fontsize=8.0, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h / 2 - 1.4, body, ha="center", va="center", fontsize=7.2, color="#334155", linespacing=1.35)

    def arr(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#1E3A8A", lw=1.4))

    ax.text(50, 59.5, "Flujo Metodológico Libre de Fuga: MaternoAI (ENDES 2024 • TRIPOD+AI / PROBAST+AI)", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0F2C59")
    man_a = task_a_out["manifest"]
    box(2, 39, 21, 16, "1. Cohorte y Anti-Fuga", f"N = {len(df_full):,} díadas (MIDX=1)\n25 predictores basales/tempranos\nSin CPN total ni HA57 posparto\nDiseño V005 / V021 / V022", "#EFF6FF", "#2563EB")
    box(27, 39, 21, 16, "2. Partición Macro-Regional", f"25 deptos sin solapamiento\nTrain: {man_a['n_train']:,} (16) | Val: {man_a['n_val']:,} (4)\nTest: {man_a['n_test']:,} (5; 4 macro-regiones)\nImputación y escalado por pliegue", "#F0FDF4", "#16A34A")
    box(52, 39, 22, 16, "3. Optuna TPE (30 trials)", "M1: Regresión Logística L1/L2\nM2: Random Forest | M3: XGBoost\nM4: Stacking | M5: BayesNet+HistGB\n5-fold StratifiedGroupKFold", "#FEF3C7", "#D97706")
    box(78, 39, 20, 16, "4. Calibración OOF y Val", "Calibración Platt en Train-OOF\nUmbral F2 en Validación aislada\nCampeón elegido en Val (Score_val)\nTest sellado hasta evaluación única", "#FDF2F8", "#DB2777")
    arr(23.5, 47, 26.5, 47); arr(48.5, 47, 51.5, 47); arr(74.5, 47, 77.5, 47)

    box(4, 14, 28, 17, "5. Dos Tareas Independientes", "A) Morbilidad Neonatal (22,31%)\n    BPN <2500g o Pretérmino <37s\nB) Acceso Inadecuado (<6 CPN, 10,51%)\nCluster Bootstrap (B=1000) + Holm", "#F8FAFC", "#475569")
    box(36, 14, 28, 17, "6. Explicabilidad y Equidad", "MaternoShapExplainer (25 vars)\nFairness en Costa, Sierra, Selva, Lima\nRural/Urbano, Riqueza, Lengua\nAnálisis de Decisión Clínica (DCA)", "#EEF2FF", "#4F46E5")
    box(68, 14, 29, 17, "7. Reproducibilidad Abierta", "Artefactos .joblib + manifest.json\nSHA-256 + Suite Pytest + Streamlit\nLatencia CPU medida (ms/reg)\nLicencia abierta + Guía TRIPOD+AI", "#ECFEFF", "#0891B2")
    arr(88, 38.5, 88, 32); arr(67.5, 22.5, 64.5, 22.5); arr(35.5, 22.5, 32.5, 22.5)
    ax.text(50, 5, "Nota: Los indicadores agregados OMS GHO contextualizan el tablero sin cruzarse con microdatos individuales; el cribado apoya vigilancia territorial.", ha="center", va="center", fontsize=8.0, style="italic", color="#475569")
    fig.savefig(fig_dir / "figura1_marco_metodologico.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. Figura 2 ROC dual-panel: Panel A Morbilidad Neonatal | Panel B Control Inadecuado
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.0))
    for ax, bun, out, title in [
        (ax1, task_a_bundle, task_a_out, f"A. Morbilidad Neonatal (n={len(task_a_bundle['splits']['y_test']):,})"),
        (ax2, task_b_bundle, task_b_out, f"B. CPN Inadecuado <6 (n={len(task_b_bundle['splits']['y_test']):,})"),
    ]:
        yt = bun["splits"]["y_test"].to_numpy()
        res_map = {r["codigo"]: r for r in out["manifest"]["results"]}
        for c in ["M1", "M2", "M3", "M4", "M5"]:
            fpr, tpr, _ = roc_curve(yt, bun["probs_map"][c])
            auc_v = res_map[c]["roc_auc"]
            ci_s = res_map[c]["cluster_roc_auc_ci95"]
            ax.plot(fpr, tpr, color=MODEL_COLORS[c], lw=2.3 if c == out["champion_code"] else 1.5, label=f"{c} (AUC={auc_v:.4f}; {ci_s})")
        ax.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.1, label="Azar (0.5000)")
        ax.set_xlabel("1 - Especificidad (FPR)")
        ax.set_ylabel("Sensibilidad (TPR)")
        ax.set_title(title)
        ax.grid(alpha=0.25, linestyle=":")
        ax.legend(loc="lower right", fontsize=7.6, frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "figura2_curvas_roc.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 3. Figura 3 PR + Calibración Platt en Test (Morbilidad Neonatal)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.9))
    yt_a = task_a_bundle["splits"]["y_test"].to_numpy()
    prev_a = float(yt_a.mean())
    res_a = {r["codigo"]: r for r in task_a_out["manifest"]["results"]}
    for c in ["M1", "M2", "M3", "M4", "M5"]:
        prec, rec, _ = precision_recall_curve(yt_a, task_a_bundle["probs_map"][c])
        ax1.plot(rec, prec, color=MODEL_COLORS[c], lw=2.2 if c == task_a_out["champion_code"] else 1.6, label=f"{c} (PR-AUC={res_a[c]['pr_auc']:.4f})")
    ax1.axhline(prev_a, linestyle="--", color="#94A3B8", lw=1.2, label=f"Prevalencia Test ({prev_a*100:.2f}%)")
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.grid(alpha=0.25, linestyle=":")
    ax1.set_xlabel("Sensibilidad"); ax1.set_ylabel("Precisión (VPP)"); ax1.set_title("A. Precisión-Exhaustividad (Morbilidad Neonatal)")
    ax1.legend(loc="upper right", fontsize=8.0)

    ax2.plot([0, 1], [0, 1], "--", color="#64748B", lw=1.2, label="Calibración ideal")
    for c in ["M1", "M2", "M3", "M4", "M5"]:
        pt, pp = compute_calibration(yt_a, task_a_bundle["probs_map"][c], n_bins=10)
        ax2.plot(pp, pt, marker="o", ms=4.2, color=MODEL_COLORS[c], lw=1.7, label=f"{c} (BS={res_a[c]['brier_score']:.4f}, ECE={res_a[c]['ece']:.4f})")
    ax2.set_xlim(0, 0.85); ax2.set_ylim(0, 0.85); ax2.grid(alpha=0.25, linestyle=":")
    ax2.set_xlabel("Probabilidad Predicha Media"); ax2.set_ylabel("Frecuencia Observada"); ax2.set_title("B. Calibración Platt Train-OOF en Test")
    ax2.legend(loc="upper left", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(fig_dir / "figura3_curvas_pr.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 4. Figura 4 DCA (Morbilidad Neonatal & Acceso Prenatal)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, bun, thr_arr, title in [
        (ax1, task_a_bundle, np.linspace(0.10, 0.45, 36), "A. DCA — Morbilidad Neonatal"),
        (ax2, task_b_bundle, np.linspace(0.05, 0.35, 31), "B. DCA — CPN Inadecuado (<6 CPN)"),
    ]:
        yt = bun["splits"]["y_test"].to_numpy()
        _, _, nb_all = compute_dca_curve(yt, bun["probs_map"]["M1"], thr_arr)
        ax.plot(thr_arr, nb_all, ":", color="#64748B", lw=1.5, label="Intervenir a todas")
        ax.plot(thr_arr, np.zeros_like(thr_arr), "--", color="#0F172A", lw=1.2, label="No intervenir")
        for c in ["M1", "M2", "M3", "M4", "M5"]:
            _, nb_m, _ = compute_dca_curve(yt, bun["probs_map"][c], thr_arr)
            ax.plot(thr_arr, nb_m, color=MODEL_COLORS[c], lw=2.1 if c in {"M3", "M5"} else 1.4, label=c)
        ax.set_ylim(-0.015, max(0.12, float(nb_all.max()) * 1.15))
        ax.set_xlabel("Umbral de Decisión Clínica ($p_t$)")
        ax.set_ylabel("Beneficio Neto")
        ax.set_title(title)
        ax.grid(alpha=0.25, linestyle=":")
        ax.legend(loc="upper right", fontsize=7.8)
    fig.tight_layout()
    fig.savefig(fig_dir / "figura4_curvas_dca.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 5. Figura 5 SHAP Dual Panel (A: Morbilidad Neonatal | B: CPN Inadecuado)
    social_vars = {
        "area_residencia_rural", "quintil_riqueza", "educacion_num", "lengua_originaria",
        "vivienda_servicios_basicos", "distancia_minutos", "altitud_msnm",
        "region_Costa", "region_Sierra", "region_Selva", "region_Lima",
        "seguro_SIS", "seguro_EsSalud", "seguro_Privado", "seguro_Ninguno",
    }

    def _run_shap(bun, code):
        mod = bun["models"][code]
        X_tr = bun["splits"]["X_train"]
        t0 = time.perf_counter()
        exp = MaternoShapExplainer(mod, X_tr.sample(min(200, len(X_tr)), random_state=RANDOM_SEED))
        _ = exp.explain_local(X_tr.iloc[[0]])
        loc_ms = (time.perf_counter() - t0) * 1000.0
        imp = exp.explain_global(X_tr.sample(min(250, len(X_tr)), random_state=RANDOM_SEED))
        imp["cat"] = imp["feature"].apply(lambda f: "DSS / Territorial" if f in social_vars else "Clínico-Obstétrica")
        tot = float(imp["mean_abs_shap"].sum())
        dss_pct = float(imp[imp["cat"] == "DSS / Territorial"]["mean_abs_shap"].sum() / max(tot, 1e-9) * 100.0)
        return imp, dss_pct, round(loc_ms, 2)

    imp_a, dss_a, sh_ms_a = _run_shap(task_a_bundle, task_a_out["champion_code"])
    imp_b, dss_b, sh_ms_b = _run_shap(task_b_bundle, task_b_out["champion_code"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.4))
    for ax, imp, dss_val, ttl in [
        (ax1, imp_a, dss_a, f"A. Morbilidad Neonatal ({task_a_out['champion_code']}; DSS {dss_a:.1f}%)"),
        (ax2, imp_b, dss_b, f"B. CPN Inadecuado <6 ({task_b_out['champion_code']}; DSS {dss_b:.1f}%)"),
    ]:
        top10 = imp.head(10).iloc[::-1]
        cols = ["#2563EB" if c == "DSS / Territorial" else "#DC2626" for c in top10["cat"]]
        bars = ax.barh(top10["feature"], top10["mean_abs_shap"], color=cols, edgecolor="#1E293B", lw=0.5)
        for b, v in zip(bars, top10["mean_abs_shap"]):
            ax.text(v + top10["mean_abs_shap"].max() * 0.02, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=7.6)
        ax.set_xlim(0, top10["mean_abs_shap"].max() * 1.24)
        ax.set_xlabel("|SHAP| Medio Global")
        ax.set_title(ttl)
        ax.grid(axis="x", alpha=0.25, linestyle=":")
        p1 = patches.Patch(color="#2563EB", label=f"DSS / Territorial ({dss_val:.1f}%)")
        p2 = patches.Patch(color="#DC2626", label=f"Clínico-Obstétrica ({100-dss_val:.1f}%)")
        ax.legend(handles=[p1, p2], loc="lower right", fontsize=7.6)
    fig.tight_layout()
    fig.savefig(fig_dir / "figura5_importancia_shap.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 6. Figura 6 Equidad Territorial: Gradiente Departamental (A) + 4 Macro-Regiones en Test Independiente (B)
    df_dep = (
        df_full.groupby("departamento", observed=False)
        .agg(region=("region_natural", lambda s: s.mode().iloc[0]), pct=("morbilidad_neonatal", lambda s: s.mean() * 100.0))
        .reset_index()
        .sort_values("pct", ascending=True)
    )
    reg_cols = {"Sierra": "#DC2626", "Selva": "#D97706", "Costa": "#2563EB", "Lima": "#10B981"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax1.barh(df_dep["departamento"], df_dep["pct"], color=[reg_cols[r] for r in df_dep["region"]], height=0.72)
    ax1.set_xlabel("Prevalencia de Morbilidad Neonatal Clínica (%)")
    ax1.set_title(f"A. Gradiente Departamental ENDES 2024 (N = {len(df_full):,})".replace(",", "."))
    ax1.grid(axis="x", alpha=0.25, linestyle=":")
    ax1.legend(handles=[patches.Patch(color=c, label=r) for r, c in reg_cols.items()], title="Macro-Región", loc="lower right", fontsize=8.0)

    regs_order = ["Costa", "Sierra", "Selva", "Lima"]
    aucs_r = [fairness_a["regions"][r]["weighted_roc_auc"] for r in regs_order]
    tprs_r = [fairness_a["regions"][r]["weighted_tpr"] for r in regs_order]
    ns_r = [fairness_a["regions"][r]["n"] for r in regs_order]
    x = np.arange(len(regs_order))
    w = 0.36
    ax2.bar(x - w / 2, aucs_r, width=w, color="#1E40AF", label="ROC-AUC pond. V005")
    ax2.bar(x + w / 2, tprs_r, width=w, color="#0D9488", label="Sensibilidad pond. (F2)")
    for i in range(len(regs_order)):
        ax2.text(i - w / 2, aucs_r[i] + 0.015, f"{aucs_r[i]:.3f}", ha="center", fontsize=8.0)
        ax2.text(i + w / 2, tprs_r[i] + 0.015, f"{tprs_r[i]:.3f}", ha="center", fontsize=8.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{r}\n(n={n})" for r, n in zip(regs_order, ns_r)])
    ax2.set_ylim(0, 0.95)
    ax2.set_ylabel("Métrica en Test Independiente")
    ax2.set_title(f"B. Desempeño en Test por Macro-Región ({task_a_out['champion_code']})")
    ax2.grid(axis="y", alpha=0.25, linestyle=":")
    ax2.legend(loc="upper right", fontsize=8.2)
    fig.tight_layout()
    fig.savefig(fig_dir / "figura6_disparidad_territorial.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    shap_a_info = {"dss_share_pct": round(dss_a, 2), "local_ms": sh_ms_a, "top": imp_a.head(12).to_dict("records")}
    shap_b_info = {"dss_share_pct": round(dss_b, 2), "local_ms": sh_ms_b, "top": imp_b.head(12).to_dict("records")}
    return shap_a_info, shap_b_info


def main():
    t_start = time.perf_counter()
    data_path = PROCESSED_DATA_DIR / "train.parquet"
    df = pd.read_parquet(data_path)
    dataset_sha = compute_file_sha256(data_path)

    print("=== 1. ENTRENANDO TAREA PRINCIPAL A: morbilidad_neonatal (25 vars sin fuga, 20 trials) ===", flush=True)
    out_a = run_modular_training(
        selected_models=["M1", "M2", "M3", "M4", "M5"],
        target_col=PRIMARY_CLINICAL_TARGET,
        dataset_path=data_path,
        group_col="departamento",
        feature_cols=BASELINE_CLINICAL_FEATURES,
        cv_folds=5,
        use_optuna=True,
        n_trials=20,
        timeout_seconds=120,
        imbalance_strategy="class_weight",
        calibration_method="sigmoid",
        threshold_criterion="f2",
        seed=RANDOM_SEED,
        persist_to_db=False,
        status_callback=lambda msg, pct, _: print(f"  [Task A {pct*100:5.1f}%] {msg}", flush=True),
    )
    exp_dir_a = ARTIFACTS_DIR / out_a["experiment_id"]
    lat_a, abl_a, bun_a = measure_inference_and_ablation(df, PRIMARY_CLINICAL_TARGET, out_a, exp_dir_a, "sigmoid")
    pairs_a = full_pairwise_holm(bun_a["splits"]["y_test"].to_numpy(), bun_a["probs_map"], bun_a["preds_map"])
    champ_a = out_a["champion_code"]
    fair_a = compute_subgroup_fairness(
        bun_a["splits"]["df_test"],
        bun_a["splits"]["y_test"].to_numpy(),
        bun_a["probs_map"][champ_a],
        bun_a["models"][champ_a].threshold,
        bun_a["splits"]["df_val"],
        bun_a["splits"]["y_val"].to_numpy(),
        bun_a["models"][champ_a].predict_proba(bun_a["splits"]["X_val"]),
    )

    print("=== 2. ENTRENANDO TAREA SECUNDARIA B: control_inadecuado (<6 CPN, 25 vars sin fuga, 20 trials) ===", flush=True)
    out_b = run_modular_training(
        selected_models=["M1", "M2", "M3", "M4", "M5"],
        target_col=ACCESS_VULNERABILITY_TARGET,
        dataset_path=data_path,
        group_col="departamento",
        feature_cols=BASELINE_CLINICAL_FEATURES,
        cv_folds=5,
        use_optuna=True,
        n_trials=20,
        timeout_seconds=120,
        imbalance_strategy="class_weight",
        calibration_method="sigmoid",
        threshold_criterion="f2",
        seed=RANDOM_SEED,
        persist_to_db=False,
        status_callback=lambda msg, pct, _: print(f"  [Task B {pct*100:5.1f}%] {msg}", flush=True),
    )
    exp_dir_b = ARTIFACTS_DIR / out_b["experiment_id"]
    lat_b, abl_b, bun_b = measure_inference_and_ablation(df, ACCESS_VULNERABILITY_TARGET, out_b, exp_dir_b, "sigmoid")
    pairs_b = full_pairwise_holm(bun_b["splits"]["y_test"].to_numpy(), bun_b["probs_map"], bun_b["preds_map"])
    champ_b = out_b["champion_code"]
    fair_b = compute_subgroup_fairness(
        bun_b["splits"]["df_test"],
        bun_b["splits"]["y_test"].to_numpy(),
        bun_b["probs_map"][champ_b],
        bun_b["models"][champ_b].threshold,
        bun_b["splits"]["df_val"],
        bun_b["splits"]["y_val"].to_numpy(),
        bun_b["models"][champ_b].predict_proba(bun_b["splits"]["X_val"]),
    )

    print("=== 3. COMPONENTES DESAGREGADOS (bajo_peso_nacer y parto_pretermino, 20 trials) ===")
    sub_outcomes = {}
    for comp in ["bajo_peso_nacer", "parto_pretermino"]:
        out_c = run_modular_training(
            selected_models=["M1", "M3"],
            target_col=comp,
            dataset_path=data_path,
            group_col="departamento",
            feature_cols=BASELINE_CLINICAL_FEATURES,
            cv_folds=5,
            use_optuna=True,
            n_trials=20,
            timeout_seconds=120,
            imbalance_strategy="class_weight",
            calibration_method="sigmoid",
            threshold_criterion="f2",
            seed=RANDOM_SEED,
            persist_to_db=False,
        )
        sub_outcomes[comp] = out_c["manifest"]["results"]

    print("=== 4. GENERANDO 6 FIGURAS HD (600 DPI) Y RESUMEN JSON ===")
    fig_dir = repo_root / "Articulo-Cientifico" / "figuras"
    fig_dir.mkdir(parents=True, exist_ok=True)
    shap_a, shap_b = generate_all_6_figures(fig_dir, df, bun_a, out_a, bun_b, out_b, fair_a)

    fig_checks = {}
    for p in sorted(fig_dir.glob("*.png")):
        im = Image.open(p)
        fig_checks[p.name] = {"size_px": im.size, "dpi": im.info.get("dpi")}

    # Estadísticas de partición Train / Val / Test (idénticas para ambas tareas porque dependen solo de departamento + seed)
    sp = bun_a["splits"]
    split_stats = {}
    for name, d_sub in [("Train", df.loc[sp["X_train"].index]), ("Val", sp["df_val"]), ("Test", sp["df_test"])]:
        sw = d_sub["factor_ponderacion"].to_numpy()
        split_stats[name] = {
            "n": int(len(d_sub)),
            "n_depts": int(d_sub["departamento"].nunique()),
            "depts": sorted(d_sub["departamento"].unique().tolist()),
            "rural_n": int(d_sub["area_residencia_rural"].sum()),
            "rural_pct": round(float(d_sub["area_residencia_rural"].mean() * 100), 2),
            "orig_n": int(d_sub["lengua_originaria"].sum()),
            "morb_pos": int(d_sub["morbilidad_neonatal"].sum()),
            "morb_pct": round(float(d_sub["morbilidad_neonatal"].mean() * 100), 2),
            "morb_weighted_pct": round(float(np.average(d_sub["morbilidad_neonatal"], weights=sw) * 100), 2),
            "cpn_pos": int(d_sub["control_inadecuado"].sum()),
            "cpn_pct": round(float(d_sub["control_inadecuado"].mean() * 100), 2),
            "cpn_weighted_pct": round(float(np.average(d_sub["control_inadecuado"], weights=sw) * 100), 2),
            "regions": d_sub["region_natural"].value_counts().to_dict(),
        }

    # Promover artefactos del experimento principal limpio a models/artifacts/
    for art in exp_dir_a.glob("m*_model.joblib"):
        import shutil
        shutil.copy2(art, ARTIFACTS_DIR / art.name)

    sw_all = df["factor_ponderacion"].to_numpy()
    summary = {
        "dataset_sha256": dataset_sha,
        "elapsed_total_s": round(time.perf_counter() - t_start, 2),
        "cohort_stats": {
            "n_total": int(len(df)),
            "morb_n": int(df["morbilidad_neonatal"].sum()),
            "morb_pct": round(float(df["morbilidad_neonatal"].mean() * 100), 2),
            "morb_weighted_pct": round(float(np.average(df["morbilidad_neonatal"], weights=sw_all) * 100), 2),
            "bpn_n": int(df["bajo_peso_nacer"].sum()),
            "bpn_pct": round(float(df["bajo_peso_nacer"].mean() * 100), 2),
            "ptb_n": int(df["parto_pretermino"].sum()),
            "ptb_pct": round(float(df["parto_pretermino"].mean() * 100), 2),
            "cpn_n": int(df["control_inadecuado"].sum()),
            "cpn_pct": round(float(df["control_inadecuado"].mean() * 100), 2),
            "cpn_weighted_pct": round(float(np.average(df["control_inadecuado"], weights=sw_all) * 100), 2),
            "rural_n": int(df["area_residencia_rural"].sum()),
            "rural_pct": round(float(df["area_residencia_rural"].mean() * 100), 2),
        },
        "split_stats": split_stats,
        "table2_baseline": compute_baseline_table(df, PRIMARY_CLINICAL_TARGET),
        "task_a_morbilidad": {
            "manifest": out_a["manifest"],
            "extras": lat_a,
            "ablation_m5": abl_a,
            "pairwise_holm": pairs_a,
            "fairness": fair_a,
            "shap": shap_a,
        },
        "task_b_acceso_cpn": {
            "manifest": out_b["manifest"],
            "extras": lat_b,
            "ablation_m5": abl_b,
            "pairwise_holm": pairs_b,
            "fairness": fair_b,
            "shap": shap_b,
        },
        "sub_outcomes": sub_outcomes,
        "figure_checks": fig_checks,
    }
    out_json = repo_root / "Articulo-Cientifico" / "system_results_nivel2.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("EXPERIMENTO NIVEL 2 COMPLETADO EN", summary["elapsed_total_s"], "s ->", out_json)
    print("Task A Champion:", champ_a, "| Task B Champion:", champ_b)
    for r in out_a["manifest"]["results"]:
        print(" [A]", r["codigo"], "Val AUC:", r["val_roc_auc"], "Val Score:", r["val_score"], "| Test AUC:", r["roc_auc"], "W-AUC:", r["cluster_weighted_roc_auc"], "Slope:", r["calibration_slope"], "Brier:", r["brier_score"])
    for r in out_b["manifest"]["results"]:
        print(" [B]", r["codigo"], "Val AUC:", r["val_roc_auc"], "Val Score:", r["val_score"], "| Test AUC:", r["roc_auc"], "W-AUC:", r["cluster_weighted_roc_auc"], "Slope:", r["calibration_slope"], "Brier:", r["brier_score"])


if __name__ == "__main__":
    main()