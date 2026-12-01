# -*- coding: utf-8 -*-
"""
Script rápido de verificación y métricas Nivel 9 para consistencia 100% entre Tablas, Figuras y Texto:
1. Calibración homogénea (pendiente, intercepto e IC 95% V022×V021) + W-Brier / ΔW-Brier vs M1
   para TODOS los modelos exactos del experimento maestro M1–M5 + M5_ABL (corrige Tabla 5 y M4).
2. Desempeño de equidad a presupuesto fijo de alertas (Top-30% en Validación) para M2 vs M3 (FON-07).
3. Diagnóstico departamental de prevalencia Q220A=8m y morbilidad en Val vs Test (explica Val < Test, FON-05).
4. Verificación exacta de OOFBayesBoostClassifier._build_bn_dataframe bajo X_ent (22 cols, FON-03).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root / "maternoai" / "src"))
sys.path.insert(0, str(repo_root / "maternoai" / "scripts"))

from maternoai.config import ARTIFACTS_DIR, BASELINE_CLINICAL_FEATURES, PRIMARY_CLINICAL_TARGET, PROCESSED_DATA_DIR, RANDOM_SEED
from maternoai.models.calibrator import compute_calibration_diagnostics
from maternoai.models.m5_oof_bayes_boost import OOFBayesBoostClassifier
from maternoai.models.stats_tests import generate_stratified_cluster_boot_indices
from maternoai.models.training_orchestrator import CalibratedModelWrapper, split_development_and_test
from run_nivel3_analyses import STRICT_T0_FEATURES, fit_platt_oof_and_predict_multi
from run_nivel8_analyses import compute_calib_slope_intercept, fast_survey_pairwise_holm, fast_w_brier

df = pd.read_parquet(PROCESSED_DATA_DIR / "endes_2024_cohort.parquet")
n2 = json.loads((repo_root / "Articulo-Cientifico" / "system_results_nivel2.json").read_text(encoding="utf-8"))
exp_a = n2["task_a_morbilidad"]["manifest"]["experiment_id"]
hp_a = {r["codigo"]: r["hiperparametros"] for r in n2["task_a_morbilidad"]["manifest"]["results"]}

sp = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, PRIMARY_CLINICAL_TARGET, seed=RANDOM_SEED)
df_val, df_te = sp["df_val"], sp["df_test"]
y_va, y_te = sp["y_val"].to_numpy(), sp["y_test"].to_numpy()
sw_te = df_te["factor_ponderacion"].to_numpy(dtype=float)
sw_te_n = sw_te / np.mean(sw_te)
boot_idx, _ = generate_stratified_cluster_boot_indices(
    df_te["estrato"].to_numpy(), df_te["conglomerado"].to_numpy(), n_bootstraps=1000, seed=RANDOM_SEED, lonely_psu="pool"
)

# 1. Exact predictions M1-M5 from EXP_A + M5_ABL
probs_a = {}
vals_a = {}
for c in ["M1", "M2", "M3", "M4", "M5"]:
    m = CalibratedModelWrapper.load(ARTIFACTS_DIR / exp_a / f"{c.lower()}_model.joblib")
    vals_a[c] = m.predict_proba(sp["X_val"])
    probs_a[c] = m.predict_proba(sp["X_test"])
p_va_abl, p_te_abl = fit_platt_oof_and_predict_multi(
    "M5_ABL", hp_a["M5"], sp["X_train"], sp["y_train"].to_numpy(), sp["groups_train"].to_numpy(), [sp["X_val"], sp["X_test"]], BASELINE_CLINICAL_FEATURES
)
vals_a["M5_ABL"] = p_va_abl
probs_a["M5_ABL"] = p_te_abl

holm_all = fast_survey_pairwise_holm(y_te, probs_a, boot_idx, sw_te)
vs_m1 = {r["pair"].replace(" vs. M1", ""): r for r in holm_all if r["pair"].endswith("vs. M1")}

calib_t5 = {}
for c, p in probs_a.items():
    sl_g, it_g = compute_calib_slope_intercept(y_te, p)
    bs_u = float(brier_score_loss(y_te, p))
    bs_w = fast_w_brier(y_te, p, sw_te_n)
    ece_u = float(compute_calibration_diagnostics(y_te, p, n_bins=10)["ece"])
    bs_null = float(y_te.mean() * (1.0 - y_te.mean()))
    bss = 1.0 - bs_u / bs_null
    sl_b, it_b, wb_b = [], [], []
    for idx in boot_idx:
        yb, pb, swb = y_te[idx], p[idx], sw_te_n[idx]
        if len(np.unique(yb)) < 2:
            continue
        wb_b.append(fast_w_brier(yb, pb, swb))
        s_i, i_i = compute_calib_slope_intercept(yb, pb)
        if not np.isnan(s_i):
            sl_b.append(s_i)
            it_b.append(i_i)
    entry = {
        "brier": round(bs_u, 4),
        "w_brier": round(bs_w, 4),
        "w_brier_ci95": [round(float(np.percentile(wb_b, 2.5)), 4), round(float(np.percentile(wb_b, 97.5)), 4)],
        "bss": round(bss, 4),
        "ece": round(ece_u, 4),
        "slope": round(sl_g, 4),
        "slope_ci95": [round(float(np.percentile(sl_b, 2.5)), 4), round(float(np.percentile(sl_b, 97.5)), 4)],
        "intercept": round(it_g, 4),
        "intercept_ci95": [round(float(np.percentile(it_b, 2.5)), 4), round(float(np.percentile(it_b, 97.5)), 4)],
    }
    if c != "M1" and c in vs_m1:
        # Pairwise M1 vs c stored as "M1 vs. c"
        entry["delta_w_brier_vs_m1"] = round(-vs_m1[c]["delta_w_brier"], 4) if holm_all else None
    calib_t5[c] = entry

# Corregir signo vs M1 directamente desde holm_all ("M1 vs. X")
for r in holm_all:
    if r["pair"].startswith("M1 vs. "):
        c = r["pair"].replace("M1 vs. ", "")
        calib_t5[c]["delta_w_brier_vs_m1"] = round(-r["delta_w_brier"], 4)
        calib_t5[c]["p_boot_brier_vs_m1"] = r["p_boot_brier"]
        calib_t5[c]["p_holm_brier_vs_m1"] = r["p_holm_brier"]

# 2. Fixed 30% alert-rate budget in Val -> Test fairness for M2 vs M3
r_m = df_te["area_residencia_rural"].to_numpy() == 1
top30_fair = {}
for c in ["M2", "M3"]:
    thr30 = float(np.quantile(vals_a[c], 0.70))
    pred = (probs_a[c] >= thr30).astype(int)
    tpr_r = float(pred[r_m & (y_te == 1)].mean())
    tpr_u = float(pred[~r_m & (y_te == 1)].mean())
    alert_r = float(pred[r_m].mean()) * 100.0
    alert_u = float(pred[~r_m].mean()) * 100.0
    alert_g = float(pred.mean()) * 100.0
    tr_b, tu_b, dr_b = [], [], []
    for idx in boot_idx:
        yb, pb, rb = y_te[idx], probs_a[c][idx], r_m[idx]
        prb = (pb >= thr30).astype(int)
        if yb[rb].sum() > 0 and yb[~rb].sum() > 0:
            tr = float(prb[rb & (yb == 1)].mean())
            tu = float(prb[~rb & (yb == 1)].mean())
            tr_b.append(tr)
            tu_b.append(tu)
            if tu > 0:
                dr_b.append(tr / tu)
    top30_fair[c] = {
        "thr_val_top30": round(thr30, 4),
        "test_alert_global_pct": round(alert_g, 2),
        "test_alert_rural_pct": round(alert_r, 2),
        "test_alert_urban_pct": round(alert_u, 2),
        "tpr_rural": round(tpr_r, 4),
        "tpr_rural_ci95": [round(float(np.percentile(tr_b, 2.5)), 4), round(float(np.percentile(tr_b, 97.5)), 4)],
        "tpr_urban": round(tpr_u, 4),
        "tpr_urban_ci95": [round(float(np.percentile(tu_b, 2.5)), 4), round(float(np.percentile(tu_b, 97.5)), 4)],
        "dr": round(tpr_r / max(tpr_u, 1e-9), 4),
        "dr_ci95": [round(float(np.percentile(dr_b, 2.5)), 4), round(float(np.percentile(dr_b, 97.5)), 4)],
    }

# 3. Departmental split diagnostics (Val vs Test heterogeneity)
split_diag = {}
for name, sub in [("primary_val", df_val), ("primary_test", df_te)]:
    split_diag[name] = {
        "n": int(len(sub)),
        "rural_pct": round(float(sub["area_residencia_rural"].mean()) * 100.0, 2),
        "q220a_8m_pct": round(float((sub["edad_gestacional_semanas"] == 35.0).mean()) * 100.0, 2),
        "bpn_pct": round(float(sub["bajo_peso_nacer"].mean()) * 100.0, 2),
        "morb_pct": round(float(sub["morbilidad_neonatal"].mean()) * 100.0, 2),
        "selva_pct": round(float(sub["region_Selva"].mean()) * 100.0, 2),
        "sierra_pct": round(float(sub["region_Sierra"].mean()) * 100.0, 2),
        "costa_lima_pct": round(float((sub["region_Costa"] + sub["region_Lima"]).mean()) * 100.0, 2),
    }

# 4. Verify OOFBayesBoost._build_bn_dataframe under X_ent (22 cols)
bn_xent = OOFBayesBoostClassifier._build_bn_dataframe(sp["X_train"][STRICT_T0_FEATURES])
bn_summary = {col: bn_xent[col].value_counts().to_dict() for col in bn_xent.columns}

out9 = {
    "tabla5_exact_master_calib": calib_t5,
    "fixed_30pct_budget_fairness": top30_fair,
    "val_test_heterogeneity": split_diag,
    "m5_xent_discrete_profile": bn_summary,
}
out_p = repo_root / "Articulo-Cientifico" / "system_results_nivel9.json"
out_p.write_text(json.dumps(out9, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out9, indent=2, ensure_ascii=False))
