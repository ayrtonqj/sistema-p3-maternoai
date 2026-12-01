# -*- coding: utf-8 -*-
"""
Análisis complementarios Nivel 7 (Q1) para MaternoAI (INV-03):
1. Desenlace coprimario exacto OMS: Bajo Peso al Nacer (M19 < 2.500 g) con M1–M5 completo +
   sensibilidad de prematuridad inequívoca (Q220A <= 7 meses, <35 sem) y desglose de Q220A = 8 m (FON-02).
2. Matriz pareada completa compatible con diseño muestral complejo (V022 × V021 × V005, Holm-Bonferroni)
   y análisis formal de sensibilidad de lonely PSU ('pool' vs 'certainty') (FON-07, FON-08).
3. Análisis de sensibilidad IPW (Inverse Probability Weighting) sobre las 17.608 díadas para corregir
   las 470 exclusiones diferenciales MNAR (FON-03).
4. Prueba empírica del supuesto de estabilidad socioterritorial según rezago desde el parto
   (<= 1,5 años vs > 1,5 años desde B3 hasta V008) para X_ent (FON-01, FON-04).
5. Experimento real de mitigación de subdetección rural en Tarea A (umbrales estratificados en Validación
   y reponderación rural 2,5x en Entrenamiento -> Prueba) (FON-11).
6. Estabilidad multi-semilla (5 semillas: 42, 101, 202, 303, 404) y presupuesto Optuna TPE ampliado a 50 trials (§4.5).

Exporta resultados en Articulo-Cientifico/system_results_nivel7.json.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import time
from pathlib import Path

logging.getLogger("pgmpy").setLevel(logging.WARNING)

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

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
from maternoai.etl.preprocessing import build_preprocessor
from maternoai.models.calibrator import ProbabilityCalibrator, compute_calibration_diagnostics
from maternoai.models.m5_oof_bayes_boost import OOFBayesBoostClassifier
from maternoai.models.optimizer import OptimizationConfig, optimize_and_fit_model
from maternoai.models.stats_tests import (
    delong_roc_test,
    generate_stratified_cluster_boot_indices,
    survey_pairwise_holm_matrix,
)
from maternoai.models.training_orchestrator import CalibratedModelWrapper, split_development_and_test
from run_nivel3_analyses import (
    STRICT_T0_FEATURES,
    eval_threshold_metrics,
    fit_platt_oof_and_predict_multi,
    select_youden_threshold,
)


def _eval_weighted_and_strat_ci(
    y: np.ndarray,
    p: np.ndarray,
    sw: np.ndarray,
    boot_indices: list[np.ndarray],
) -> dict:
    sw_n = sw / max(float(sw.mean()), 1e-12)
    w_auc = float(roc_auc_score(y, p, sample_weight=sw_n))
    w_brier = float(brier_score_loss(y, p, sample_weight=sw_n))
    aucs_b, bs_b = [], []
    for idx in boot_indices:
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        wb = sw_n[idx]
        wb = wb / max(float(wb.mean()), 1e-12)
        aucs_b.append(roc_auc_score(yb, p[idx], sample_weight=wb))
        bs_b.append(brier_score_loss(yb, p[idx], sample_weight=wb))
    return {
        "w_auc": round(w_auc, 4),
        "w_auc_ci95": [round(float(np.percentile(aucs_b, 2.5)), 4), round(float(np.percentile(aucs_b, 97.5)), 4)],
        "w_brier": round(w_brier, 4),
        "w_brier_ci95": [round(float(np.percentile(bs_b, 2.5)), 4), round(float(np.percentile(bs_b, 97.5)), 4)],
    }


def _eval_rural_urban_parity(
    y: np.ndarray,
    p: np.ndarray,
    rural_mask: np.ndarray,
    thr_rural: float,
    thr_urban: float,
    sw: np.ndarray,
    boot_indices: list[np.ndarray],
) -> dict:
    pred = np.where(rural_mask, p >= thr_rural, p >= thr_urban).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    def _sub(mask: np.ndarray) -> dict:
        yt, pr, swm = y[mask], pred[mask], sw[mask]
        pm = p[mask]
        tn_s, fp_s, fn_s, tp_s = confusion_matrix(yt, pr, labels=[0, 1]).ravel()
        tpr = tp_s / max(tp_s + fn_s, 1)
        spec = tn_s / max(tn_s + fp_s, 1)
        fpr = fp_s / max(fp_s + tn_s, 1)
        ppv = tp_s / max(tp_s + fp_s, 1)
        w_auc = float(roc_auc_score(yt, pm, sample_weight=swm)) if len(np.unique(yt)) == 2 else 0.5
        return {
            "n": int(mask.sum()),
            "pos": int(yt.sum()),
            "tpr": round(float(tpr), 4),
            "spec": round(float(spec), 4),
            "fpr": round(float(fpr), 4),
            "ppv": round(float(ppv), 4),
            "alert_pct": round(float(pr.mean()) * 100.0, 2),
            "w_auc": round(w_auc, 4),
        }

    r_sub = _sub(rural_mask)
    u_sub = _sub(~rural_mask)
    dr = r_sub["tpr"] / max(u_sub["tpr"], 1e-6)
    dr_b, dsp_b, tpr_r_b = [], [], []
    for idx in boot_indices:
        yb, pb, rb = y[idx], p[idx], rural_mask[idx]
        pr_b = np.where(rb, pb >= thr_rural, pb >= thr_urban).astype(int)
        if yb[rb].sum() > 0 and yb[~rb].sum() > 0:
            tr = pr_b[rb & (yb == 1)].mean()
            tu = pr_b[~rb & (yb == 1)].mean()
            tpr_r_b.append(tr)
            if tu > 0:
                dr_b.append(tr / tu)
            dsp_b.append(pr_b[rb].mean() - pr_b[~rb].mean())

    return {
        "thr_rural": round(float(thr_rural), 4),
        "thr_urban": round(float(thr_urban), 4),
        "overall_sens": round(float(tp / max(tp + fn, 1)), 4),
        "overall_spec": round(float(tn / max(tn + fp, 1)), 4),
        "overall_ppv": round(float(tp / max(tp + fp, 1)), 4),
        "overall_alert_pct": round(float(pred.mean()) * 100.0, 2),
        "rural": {**r_sub, "tpr_ci95": [round(float(np.percentile(tpr_r_b, 2.5)), 4), round(float(np.percentile(tpr_r_b, 97.5)), 4)]},
        "urban": u_sub,
        "dr": round(float(dr), 4),
        "dr_ci95": [round(float(np.percentile(dr_b, 2.5)), 4), round(float(np.percentile(dr_b, 97.5)), 4)],
        "delta_sp": round(float(r_sub["alert_pct"] / 100.0 - u_sub["alert_pct"] / 100.0), 4),
        "delta_sp_ci95": [round(float(np.percentile(dsp_b, 2.5)), 4), round(float(np.percentile(dsp_b, 97.5)), 4)],
    }


def build_raw_inclusion_and_lag_frame() -> tuple[pd.DataFrame, dict]:
    """Lee los módulos CSV oficiales de ENDES 2024 para las 17.608 díadas (incluidas + excluidas) y calcula IPW y rezago."""
    raw_dir = maternoai_root / "data" / "raw" / "endes_2024"
    r41 = pd.read_csv(next(raw_dir.rglob("REC41_2024.csv")), encoding="utf-8-sig", low_memory=False)
    r21 = pd.read_csv(next(raw_dir.rglob("REC21_2024.csv")), encoding="utf-8-sig", low_memory=False)
    r01 = pd.read_csv(next(raw_dir.rglob("REC0111_2024.csv")), encoding="utf-8-sig", low_memory=False)
    r91 = pd.read_csv(next(raw_dir.rglob("REC91_2024.csv")), encoding="utf-8-sig", low_memory=False)

    m = r41[pd.to_numeric(r41["MIDX"], errors="coerce") == 1][["CASEID", "MIDX", "M14", "M19"]].copy()
    m = m.merge(
        r21[["CASEID", "BIDX", "B3", "BORD", "Q220A"]].drop_duplicates(["CASEID", "BIDX"]),
        left_on=["CASEID", "MIDX"],
        right_on=["CASEID", "BIDX"],
        how="left",
    )
    m = m.merge(
        r01[["CASEID", "V005", "V008", "V011", "V012", "V021", "V022", "V024", "V025", "V106", "V131", "V190"]].drop_duplicates("CASEID"),
        on="CASEID",
        how="left",
    )
    m = m.merge(r91[["CASEID", "SREGION"]].drop_duplicates("CASEID"), on="CASEID", how="left")

    m19 = pd.to_numeric(m["M19"], errors="coerce")
    m14 = pd.to_numeric(m["M14"], errors="coerce")
    q220 = pd.to_numeric(m["Q220A"], errors="coerce")
    included = m19.between(500, 6000) & m14.between(0, 30) & q220.isin([5, 6, 7, 8, 9])

    m["included"] = included.astype(int)
    m["q220a_num"] = q220
    m["anos_desde_parto"] = (pd.to_numeric(m["V008"], errors="coerce") - pd.to_numeric(m["B3"], errors="coerce")) / 12.0
    m["hash_identificador"] = m["CASEID"].astype(str).apply(
        lambda cid: hashlib.sha256(f"ENDES2024-{cid}".encode("utf-8")).hexdigest()[:24]
    )

    # Propensión de inclusión P(included = 1 | X_entrevista) con cross-fitting 5-fold por departamento V024
    covs = pd.DataFrame({
        "edad": pd.to_numeric(m["V012"], errors="coerce").fillna(30.0),
        "rural": (pd.to_numeric(m["V025"], errors="coerce") == 2).astype(float),
        "q_riq": pd.to_numeric(m["V190"], errors="coerce").fillna(2.0),
        "educ": pd.to_numeric(m["V106"], errors="coerce").fillna(2.0),
        "orig": pd.to_numeric(m["V131"], errors="coerce").isin(range(1, 10)).astype(float),
        "bord": pd.to_numeric(m["BORD"], errors="coerce").fillna(1.0),
        "sreg": pd.to_numeric(m["SREGION"], errors="coerce").fillna(2.0),
    })
    X_inc = pd.get_dummies(covs, columns=["sreg"], drop_first=False).astype(float)
    y_inc = m["included"].to_numpy()
    grp_inc = pd.to_numeric(m["V024"], errors="coerce").fillna(15).to_numpy()

    oof_p_inc = np.zeros(len(m), dtype=float)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    for tr_i, va_i in sgkf.split(X_inc, y_inc, grp_inc):
        clf = Pipeline([
            ("pre", build_preprocessor(list(X_inc.columns), scaler_type="robust", imputer_type="median", add_missing_indicators=False)),
            ("lr", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_SEED)),
        ])
        clf.fit(X_inc.iloc[tr_i], y_inc[tr_i])
        oof_p_inc[va_i] = clf.predict_proba(X_inc.iloc[va_i])[:, 1]

    inc_rate = float(y_inc.mean())
    oof_p_clip = np.clip(oof_p_inc, 0.05, 0.999)
    m["ipw_stabilized"] = np.where(y_inc == 1, inc_rate / oof_p_clip, 0.0)
    inc_mask = y_inc == 1
    ipw_inc = m.loc[inc_mask, "ipw_stabilized"].to_numpy()
    p_lo, p_hi = float(np.percentile(ipw_inc, 1.0)), float(np.percentile(ipw_inc, 99.0))
    m["ipw_stabilized_trunc"] = np.where(inc_mask, np.clip(m["ipw_stabilized"], p_lo, p_hi), 0.0)

    q_counts = m.loc[inc_mask, "q220a_num"].value_counts().sort_index().to_dict()
    meta_inc = {
        "n_total_raw": int(len(m)),
        "n_included": int(inc_mask.sum()),
        "n_excluded": int((~inc_mask).sum()),
        "inclusion_model_oof_auc": round(float(roc_auc_score(y_inc, oof_p_inc)), 4),
        "ipw_min": round(float(ipw_inc.min()), 4),
        "ipw_median": round(float(np.median(ipw_inc)), 4),
        "ipw_iqr": [round(float(np.percentile(ipw_inc, 25)), 4), round(float(np.percentile(ipw_inc, 75)), 4)],
        "ipw_max": round(float(ipw_inc.max()), 4),
        "ipw_trunc_1_99": [round(p_lo, 4), round(p_hi, 4)],
        "q220a_month_counts": {str(int(k)): int(v) for k, v in q_counts.items()},
    }
    lag_df = m.loc[inc_mask, ["hash_identificador", "q220a_num", "anos_desde_parto", "ipw_stabilized", "ipw_stabilized_trunc"]].copy()
    return lag_df, meta_inc


def run_bpn_coprimary(df: pd.DataFrame) -> dict:
    """Ejecuta evaluación completa M1–M5 sobre el desenlace clínico OMS exacto Bajo Peso al Nacer (<2.500 g)."""
    results = {}
    for scen_key, feats in [("t1_25", BASELINE_CLINICAL_FEATURES), ("xent_22", STRICT_T0_FEATURES)]:
        sp = split_development_and_test(df, feats, "bajo_peso_nacer", group_col="departamento", seed=RANDOM_SEED)
        df_te = sp["df_test"]
        y_va = sp["y_val"].to_numpy()
        y_te = sp["y_test"].to_numpy()
        sw_te = df_te["factor_ponderacion"].to_numpy(dtype=float)
        rural_te = df_te["area_residencia_rural"].to_numpy() == 1
        boot_idx, _ = generate_stratified_cluster_boot_indices(
            df_te["estrato"].to_numpy(), df_te["conglomerado"].to_numpy(), n_bootstraps=1000, seed=RANDOM_SEED, lonely_psu="pool"
        )

        trained_bases = {}
        scen_res = {
            "n_train": int(len(sp["X_train"])),
            "n_val": int(len(sp["X_val"])),
            "n_test": int(len(sp["X_test"])),
            "test_pos": int(y_te.sum()),
            "test_prev_pct": round(float(y_te.mean()) * 100.0, 2),
            "models": {},
        }
        probs_te = {}
        for code in ["M1", "M2", "M3", "M4", "M5"]:
            print(f"    BPN [{scen_key}] fitting {code}...", flush=True)
            cfg = OptimizationConfig(
                model_code=code,
                cv_folds=5,
                use_group_cv=True,
                use_optuna=True,
                n_trials=8 if code == "M4" else 20,
                timeout_seconds=90,
                imbalance_strategy="class_weight",
                imputer_type="median",
                scaler_type="robust",
                seed=RANDOM_SEED,
            )
            opt = optimize_and_fit_model(
                sp["X_train"], sp["y_train"], sp["groups_train"], cfg,
                base_estimators=trained_bases if code == "M4" else None,
            )
            if code in {"M1", "M2", "M3"}:
                trained_bases[code] = opt.best_estimator
            cal = ProbabilityCalibrator(method="sigmoid").fit(sp["y_train"].to_numpy(), opt.oof_raw_probs)
            p_va = cal.transform(opt.best_estimator.predict_proba(sp["X_val"])[:, 1])
            p_te = cal.transform(opt.best_estimator.predict_proba(sp["X_test"])[:, 1])
            probs_te[code] = p_te

            thr_y = select_youden_threshold(y_va, p_va)
            val_auc = float(roc_auc_score(y_va, p_va))
            val_pr = float(average_precision_score(y_va, p_va))
            val_bs = float(brier_score_loss(y_va, p_va))
            val_score = round(0.5 * val_pr + 0.3 * val_auc + 0.2 * (1.0 - val_bs), 4)
            w_stats = _eval_weighted_and_strat_ci(y_te, p_te, sw_te, boot_idx)
            cal_d = compute_calibration_diagnostics(y_te, p_te, n_bins=10)
            ym = eval_threshold_metrics(y_te, p_te, thr_y)
            par = _eval_rural_urban_parity(y_te, p_te, rural_te, thr_y, thr_y, sw_te, boot_idx)

            scen_res["models"][code] = {
                "val_roc_auc": round(val_auc, 4),
                "val_score": val_score,
                "roc_auc": round(float(roc_auc_score(y_te, p_te)), 4),
                "pr_auc": round(float(average_precision_score(y_te, p_te)), 4),
                "ece": cal_d["ece"],
                "slope": cal_d["calibration_slope"],
                **w_stats,
                "youden": ym,
                "rural_tpr": par["rural"]["tpr"],
                "urban_tpr": par["urban"]["tpr"],
                "dr": par["dr"],
                "dr_ci95": par["dr_ci95"],
                "best_params": opt.best_params,
            }
        scen_res["champion_val"] = max(scen_res["models"], key=lambda k: scen_res["models"][k]["val_score"])
        scen_res["pairwise_design_holm"] = survey_pairwise_holm_matrix(
            y_te, probs_te, df_te["estrato"].to_numpy(), df_te["conglomerado"].to_numpy(), sample_weight=sw_te, n_bootstraps=1000, seed=RANDOM_SEED
        )
        results[scen_key] = scen_res
    return results


def main():
    t0 = time.perf_counter()
    df = pd.read_parquet(PROCESSED_DATA_DIR / "endes_2024_cohort.parquet")
    n2 = json.loads((repo_root / "Articulo-Cientifico" / "system_results_nivel2.json").read_text(encoding="utf-8"))
    n3 = json.loads((repo_root / "Articulo-Cientifico" / "system_results_nivel3.json").read_text(encoding="utf-8"))

    exp_a = ARTIFACTS_DIR / n2["task_a_morbilidad"]["manifest"]["experiment_id"]
    exp_b = ARTIFACTS_DIR / n2["task_b_acceso_cpn"]["manifest"]["experiment_id"]
    hp_a = {r["codigo"]: r["hiperparametros"] for r in n2["task_a_morbilidad"]["manifest"]["results"]}
    hp_b = {r["codigo"]: r["hiperparametros"] for r in n2["task_b_acceso_cpn"]["manifest"]["results"]}

    print("[1/6] Loading raw 17,608 dyads, IPW inclusion weights, Q220A counts & birth-interview lag...")
    lag_df, meta_inc = build_raw_inclusion_and_lag_frame()
    df = df.merge(lag_df, on="hash_identificador", how="left")
    assert df["ipw_stabilized"].notna().all()
    df["preterm_q220_le7"] = (df["q220a_num"] <= 7).astype(int)
    df["morb_strict_le7"] = ((df["bajo_peso_nacer"] == 1) | (df["preterm_q220_le7"] == 1)).astype(int)
    print("  Inclusion AUC:", meta_inc["inclusion_model_oof_auc"], "| Q220A counts:", meta_inc["q220a_month_counts"])

    print("[2/6] Computing 100% design-based pairwise Holm matrix (V022×V021×V005) & lonely PSU sensitivity...")
    pairwise_design = {}
    lonely_psu_sens = {}
    for t_key, target_col, exp_dir, key_m in [
        ("task_a", PRIMARY_CLINICAL_TARGET, exp_a, ["M2", "M3"]),
        ("task_b", ACCESS_VULNERABILITY_TARGET, exp_b, ["M5"]),
    ]:
        sp = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, target_col, group_col="departamento", seed=RANDOM_SEED)
        df_te = sp["df_test"]
        y_te = sp["y_test"].to_numpy()
        sw_te = df_te["factor_ponderacion"].to_numpy(dtype=float)
        st_te = df_te["estrato"].to_numpy()
        cl_te = df_te["conglomerado"].to_numpy()
        probs = {
            c: CalibratedModelWrapper.load(exp_dir / f"{c.lower()}_model.joblib").predict_proba(sp["X_test"])
            for c in ["M1", "M2", "M3", "M4", "M5"]
        }
        pairwise_design[t_key] = survey_pairwise_holm_matrix(
            y_te, probs, strata=st_te, clusters=cl_te, sample_weight=sw_te, n_bootstraps=1000, seed=RANDOM_SEED, lonely_psu="pool"
        )
        b_pool, meta_pool = generate_stratified_cluster_boot_indices(st_te, cl_te, 1000, RANDOM_SEED, "pool")
        b_cert, meta_cert = generate_stratified_cluster_boot_indices(st_te, cl_te, 1000, RANDOM_SEED, "certainty")
        lonely_psu_sens[t_key] = {"strata_meta": meta_pool, "models": {}}
        for c in key_m:
            lonely_psu_sens[t_key]["models"][c] = {
                "pool": _eval_weighted_and_strat_ci(y_te, probs[c], sw_te, b_pool),
                "certainty": _eval_weighted_and_strat_ci(y_te, probs[c], sw_te, b_cert),
            }
        print(f"  {t_key} strata meta: {meta_pool}")

    print("[3/6] Running BPN coprimary (M19 < 2.500 g) & strict preterm Q220A <= 7 months (<35w)...")
    bpn_res = run_bpn_coprimary(df)

    strict_le7 = {}
    for targ in ["preterm_q220_le7", "morb_strict_le7"]:
        sp = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, targ, group_col="departamento", seed=RANDOM_SEED)
        df_te = sp["df_test"]
        y_va, y_te = sp["y_val"].to_numpy(), sp["y_test"].to_numpy()
        sw_te = df_te["factor_ponderacion"].to_numpy(dtype=float)
        rural_te = df_te["area_residencia_rural"].to_numpy() == 1
        b_idx, _ = generate_stratified_cluster_boot_indices(df_te["estrato"].to_numpy(), df_te["conglomerado"].to_numpy(), 1000, RANDOM_SEED, "pool")
        strict_le7[targ] = {"test_pos": int(y_te.sum()), "test_prev_pct": round(float(y_te.mean()) * 100.0, 2), "models": {}}
        for c in ["M2", "M3"]:
            pv, pt = fit_platt_oof_and_predict_multi(
                c, hp_a[c], sp["X_train"], sp["y_train"].to_numpy(), sp["groups_train"].to_numpy(),
                [sp["X_val"], sp["X_test"]], BASELINE_CLINICAL_FEATURES,
            )
            thr = select_youden_threshold(y_va, pv)
            ws = _eval_weighted_and_strat_ci(y_te, pt, sw_te, b_idx)
            par = _eval_rural_urban_parity(y_te, pt, rural_te, thr, thr, sw_te, b_idx)
            strict_le7[targ]["models"][c] = {
                "roc_auc": round(float(roc_auc_score(y_te, pt)), 4),
                "pr_auc": round(float(average_precision_score(y_te, pt)), 4),
                **ws,
                "rural_tpr": par["rural"]["tpr"],
                "urban_tpr": par["urban"]["tpr"],
                "dr": par["dr"],
                "dr_ci95": par["dr_ci95"],
            }

    print("[4/6] Running IPW MNAR sensitivity (17,608 dyads) & interview-lag empirical check (<=1.5 vs >1.5 yrs)...")
    ipw_sens = {}
    lag_sens = {}
    sp_a = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, PRIMARY_CLINICAL_TARGET, group_col="departamento", seed=RANDOM_SEED)
    sp_b_t1 = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, ACCESS_VULNERABILITY_TARGET, group_col="departamento", seed=RANDOM_SEED)
    sp_b_xent = split_development_and_test(df, STRICT_T0_FEATURES, ACCESS_VULNERABILITY_TARGET, group_col="departamento", seed=RANDOM_SEED)

    # Precalcular M5 X_ent en sp_b_xent
    pv_b0_m5, pt_b0_m5 = fit_platt_oof_and_predict_multi(
        "M5", hp_b["M5"], sp_b_xent["X_train"], sp_b_xent["y_train"].to_numpy(), sp_b_xent["groups_train"].to_numpy(),
        [sp_b_xent["X_val"], sp_b_xent["X_test"]], STRICT_T0_FEATURES,
    )
    sp_a_xent = split_development_and_test(df, STRICT_T0_FEATURES, PRIMARY_CLINICAL_TARGET, group_col="departamento", seed=RANDOM_SEED)
    pv_a0_m2, pt_a0_m2 = fit_platt_oof_and_predict_multi(
        "M2", hp_a["M2"], sp_a_xent["X_train"], sp_a_xent["y_train"].to_numpy(), sp_a_xent["groups_train"].to_numpy(),
        [sp_a_xent["X_val"], sp_a_xent["X_test"]], STRICT_T0_FEATURES,
    )

    configs_ipw = [
        ("task_a_M2", sp_a, CalibratedModelWrapper.load(exp_a / "m2_model.joblib").predict_proba(sp_a["X_test"]), n3["task_a"]["thresholds"]["M2"]["youden"]["threshold"]),
        ("task_a_M3", sp_a, CalibratedModelWrapper.load(exp_a / "m3_model.joblib").predict_proba(sp_a["X_test"]), n3["task_a"]["thresholds"]["M3"]["youden"]["threshold"]),
        ("task_b_t1_M5", sp_b_t1, CalibratedModelWrapper.load(exp_b / "m5_model.joblib").predict_proba(sp_b_t1["X_test"]), n3["task_b"]["thresholds"]["M5"]["youden"]["threshold"]),
        ("task_b_xent_M5", sp_b_xent, pt_b0_m5, select_youden_threshold(sp_b_xent["y_val"].to_numpy(), pv_b0_m5)),
    ]
    for label, sp_obj, pt_vec, thr_val in configs_ipw:
        df_te = sp_obj["df_test"]
        yt = sp_obj["y_test"].to_numpy()
        sw_base = df_te["factor_ponderacion"].to_numpy(dtype=float)
        sw_ipw = sw_base * df_te["ipw_stabilized"].to_numpy(dtype=float)
        sw_ipw_tr = sw_base * df_te["ipw_stabilized_trunc"].to_numpy(dtype=float)
        rural_te = df_te["area_residencia_rural"].to_numpy() == 1
        b_idx, _ = generate_stratified_cluster_boot_indices(df_te["estrato"].to_numpy(), df_te["conglomerado"].to_numpy(), 1000, RANDOM_SEED, "pool")
        w_base_res = _eval_weighted_and_strat_ci(yt, pt_vec, sw_base, b_idx)
        w_ipw_res = _eval_weighted_and_strat_ci(yt, pt_vec, sw_ipw, b_idx)
        w_ipw_tr_res = _eval_weighted_and_strat_ci(yt, pt_vec, sw_ipw_tr, b_idx)
        par_base = _eval_rural_urban_parity(yt, pt_vec, rural_te, thr_val, thr_val, sw_base, b_idx)
        par_ipw = _eval_rural_urban_parity(yt, pt_vec, rural_te, thr_val, thr_val, sw_ipw, b_idx)
        ipw_sens[label] = {
            "v005": {**w_base_res, "dr": par_base["dr"], "dr_ci95": par_base["dr_ci95"]},
            "v005_x_ipw": {**w_ipw_res, "dr": par_ipw["dr"], "dr_ci95": par_ipw["dr_ci95"]},
            "v005_x_ipw_trunc": w_ipw_tr_res,
            "delta_w_auc": round(w_ipw_res["w_auc"] - w_base_res["w_auc"], 4),
        }

    # Lag <= 1.5 yrs vs > 1.5 yrs sobre X_ent (Task A M2 & Task B M5)
    for label, sp_obj, pt_vec in [
        ("task_a_xent_M2", sp_a_xent, pt_a0_m2),
        ("task_b_xent_M5", sp_b_xent, pt_b0_m5),
    ]:
        df_te = sp_obj["df_test"]
        yt = sp_obj["y_test"].to_numpy()
        sw_te = df_te["factor_ponderacion"].to_numpy(dtype=float)
        lag_yrs = df_te["anos_desde_parto"].to_numpy(dtype=float)
        sub_out = {}
        for l_key, mask in [("recent_le_1_5y", lag_yrs <= 1.5), ("delayed_gt_1_5y", lag_yrs > 1.5)]:
            b_sub, _ = generate_stratified_cluster_boot_indices(
                df_te["estrato"].to_numpy()[mask], df_te["conglomerado"].to_numpy()[mask], 1000, RANDOM_SEED, "pool"
            )
            ws = _eval_weighted_and_strat_ci(yt[mask], pt_vec[mask], sw_te[mask], b_sub)
            sub_out[l_key] = {
                "n": int(mask.sum()),
                "pos": int(yt[mask].sum()),
                "prev_pct": round(float(yt[mask].mean()) * 100.0, 2),
                "roc_auc": round(float(roc_auc_score(yt[mask], pt_vec[mask])), 4),
                **ws,
            }
        lag_sens[label] = sub_out

    print("[5/6] Running concrete rural equity mitigation experiment (Task A M2 & M3: Val -> Test)...")
    mitigation_res = {}
    df_va_a = sp_a["df_val"]
    df_te_a = sp_a["df_test"]
    y_va_a = sp_a["y_val"].to_numpy()
    y_te_a = sp_a["y_test"].to_numpy()
    rur_va_a = df_va_a["area_residencia_rural"].to_numpy() == 1
    rur_te_a = df_te_a["area_residencia_rural"].to_numpy() == 1
    sw_te_a = df_te_a["factor_ponderacion"].to_numpy(dtype=float)
    b_idx_a, _ = generate_stratified_cluster_boot_indices(df_te_a["estrato"].to_numpy(), df_te_a["conglomerado"].to_numpy(), 1000, RANDOM_SEED, "pool")

    for c in ["M2", "M3"]:
        m_cal = CalibratedModelWrapper.load(exp_a / f"{c.lower()}_model.joblib")
        p_va = m_cal.predict_proba(sp_a["X_val"])
        p_te = m_cal.predict_proba(sp_a["X_test"])

        thr_global = n3["task_a"]["thresholds"][c]["youden"]["threshold"]
        thr_rur_youden = select_youden_threshold(y_va_a[rur_va_a], p_va[rur_va_a])
        thr_urb_youden = select_youden_threshold(y_va_a[~rur_va_a], p_va[~rur_va_a])

        # Umbral rural calibrado en Validación para igualar TPR urbano objetivo (target TPR >= 0.48)
        grid = np.linspace(0.05, 0.50, 91)
        thr_rur_eq = thr_rur_youden
        for t_cand in sorted(grid, reverse=True):
            tpr_cand = (p_va[rur_va_a & (y_va_a == 1)] >= t_cand).mean()
            if tpr_cand >= 0.48:
                thr_rur_eq = round(float(t_cand), 4)
                break

        # Estrategia 3: Reponderación 2,5x rural en Entrenamiento + calibración Platt Train-OOF + Youden en Val
        X_tr_a = sp_a["X_train"]
        y_tr_a = sp_a["y_train"].to_numpy()
        g_tr_a = sp_a["groups_train"].to_numpy()
        rur_tr_w = np.where(X_tr_a["area_residencia_rural"].to_numpy() == 1, 2.5, 1.0)
        sgkf_m = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        oof_rw = np.zeros(len(X_tr_a), dtype=float)
        for tr_i, va_i in sgkf_m.split(X_tr_a, y_tr_a, g_tr_a):
            if c == "M2":
                est_rw = Pipeline([
                    ("pre", build_preprocessor(BASELINE_CLINICAL_FEATURES, "robust", "median", True)),
                    ("clf", RandomForestClassifier(
                        n_estimators=hp_a["M2"].get("n_estimators", 300),
                        max_depth=hp_a["M2"].get("max_depth", 8),
                        min_samples_split=hp_a["M2"].get("min_samples_split", 10),
                        min_samples_leaf=hp_a["M2"].get("min_samples_leaf", 10),
                        max_features=hp_a["M2"].get("max_features", "sqrt"),
                        criterion=hp_a["M2"].get("criterion", "gini"),
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_SEED,
                    )),
                ])
                est_rw.fit(X_tr_a.iloc[tr_i], y_tr_a[tr_i], clf__sample_weight=rur_tr_w[tr_i])
                oof_rw[va_i] = est_rw.predict_proba(X_tr_a.iloc[va_i])[:, 1]
            else:
                pre_rw = build_preprocessor(BASELINE_CLINICAL_FEATURES, "robust", "median", True)
                Xt = pre_rw.fit_transform(X_tr_a.iloc[tr_i], y_tr_a[tr_i])
                Xv = pre_rw.transform(X_tr_a.iloc[va_i])
                pos_w = float((y_tr_a[tr_i] == 0).sum() / max((y_tr_a[tr_i] == 1).sum(), 1))
                clf_x = XGBClassifier(
                    n_estimators=400,
                    learning_rate=hp_a["M3"].get("learning_rate", 0.03),
                    max_depth=hp_a["M3"].get("max_depth", 4),
                    min_child_weight=hp_a["M3"].get("min_child_weight", 5),
                    subsample=hp_a["M3"].get("subsample", 0.8),
                    colsample_bytree=hp_a["M3"].get("colsample_bytree", 0.8),
                    reg_alpha=hp_a["M3"].get("reg_alpha", 0.5),
                    reg_lambda=hp_a["M3"].get("reg_lambda", 2.0),
                    scale_pos_weight=pos_w,
                    tree_method="hist",
                    eval_metric="logloss",
                    n_jobs=-1,
                    random_state=RANDOM_SEED,
                )
                clf_x.fit(Xt, y_tr_a[tr_i], sample_weight=rur_tr_w[tr_i], verbose=False)
                oof_rw[va_i] = clf_x.predict_proba(Xv)[:, 1]
        if c == "M2":
            full_rw = Pipeline([
                ("pre", build_preprocessor(BASELINE_CLINICAL_FEATURES, "robust", "median", True)),
                ("clf", RandomForestClassifier(
                    n_estimators=hp_a["M2"].get("n_estimators", 300),
                    max_depth=hp_a["M2"].get("max_depth", 8),
                    min_samples_split=hp_a["M2"].get("min_samples_split", 10),
                    min_samples_leaf=hp_a["M2"].get("min_samples_leaf", 10),
                    max_features=hp_a["M2"].get("max_features", "sqrt"),
                    criterion=hp_a["M2"].get("criterion", "gini"),
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_SEED,
                )),
            ])
            full_rw.fit(X_tr_a, y_tr_a, clf__sample_weight=rur_tr_w)
            p_va_rw_raw = full_rw.predict_proba(sp_a["X_val"])[:, 1]
            p_te_rw_raw = full_rw.predict_proba(sp_a["X_test"])[:, 1]
        else:
            pre_full = build_preprocessor(BASELINE_CLINICAL_FEATURES, "robust", "median", True)
            Xt_f = pre_full.fit_transform(X_tr_a, y_tr_a)
            pos_w = float((y_tr_a == 0).sum() / max((y_tr_a == 1).sum(), 1))
            full_xgb = XGBClassifier(
                n_estimators=400,
                learning_rate=hp_a["M3"].get("learning_rate", 0.03),
                max_depth=hp_a["M3"].get("max_depth", 4),
                min_child_weight=hp_a["M3"].get("min_child_weight", 5),
                subsample=hp_a["M3"].get("subsample", 0.8),
                colsample_bytree=hp_a["M3"].get("colsample_bytree", 0.8),
                reg_alpha=hp_a["M3"].get("reg_alpha", 0.5),
                reg_lambda=hp_a["M3"].get("reg_lambda", 2.0),
                scale_pos_weight=pos_w,
                tree_method="hist",
                eval_metric="logloss",
                n_jobs=-1,
                random_state=RANDOM_SEED,
            )
            full_xgb.fit(Xt_f, y_tr_a, sample_weight=rur_tr_w, verbose=False)
            p_va_rw_raw = full_xgb.predict_proba(pre_full.transform(sp_a["X_val"]))[:, 1]
            p_te_rw_raw = full_xgb.predict_proba(pre_full.transform(sp_a["X_test"]))[:, 1]
        cal_rw = ProbabilityCalibrator(method="sigmoid").fit(y_tr_a, oof_rw)
        p_va_rw = cal_rw.transform(p_va_rw_raw)
        p_te_rw = cal_rw.transform(p_te_rw_raw)
        thr_rw = select_youden_threshold(y_va_a, p_va_rw)

        mitigation_res[c] = {
            "baseline_global_youden": _eval_rural_urban_parity(y_te_a, p_te, rur_te_a, thr_global, thr_global, sw_te_a, b_idx_a),
            "area_stratified_youden": _eval_rural_urban_parity(y_te_a, p_te, rur_te_a, thr_rur_youden, thr_urb_youden, sw_te_a, b_idx_a),
            "rural_equal_tpr_target": _eval_rural_urban_parity(y_te_a, p_te, rur_te_a, thr_rur_eq, thr_urb_youden, sw_te_a, b_idx_a),
            "rural_reweight_2_5x": {
                "w_auc": round(float(roc_auc_score(y_te_a, p_te_rw, sample_weight=sw_te_a)), 4),
                "roc_auc": round(float(roc_auc_score(y_te_a, p_te_rw)), 4),
                **_eval_rural_urban_parity(y_te_a, p_te_rw, rur_te_a, thr_rw, thr_rw, sw_te_a, b_idx_a),
            },
        }
        print(
            f"  Mitigation {c}: Base DR={mitigation_res[c]['baseline_global_youden']['dr']} -> "
            f"StratYouden DR={mitigation_res[c]['area_stratified_youden']['dr']} -> "
            f"EqTPR DR={mitigation_res[c]['rural_equal_tpr_target']['dr']} -> "
            f"Rew2.5x DR={mitigation_res[c]['rural_reweight_2_5x']['dr']}"
        )

    print("[6/6] Running 5-seed stability (42,101,202,303,404) & Optuna 50-trial sensitivity...")
    seeds = [42, 101, 202, 303, 404]
    seed_stab = {}
    for t_key, sp_obj, hp_map, codes in [
        ("task_a_t1", sp_a, hp_a, ["M2", "M3", "M5"]),
        ("task_b_t1", sp_b_t1, hp_b, ["M3", "M5"]),
        ("task_b_xent", sp_b_xent, hp_b, ["M3", "M5"]),
    ]:
        y_te = sp_obj["y_test"].to_numpy()
        sw_te = sp_obj["df_test"]["factor_ponderacion"].to_numpy(dtype=float)
        feats = list(sp_obj["X_train"].columns)
        seed_stab[t_key] = {}
        for code in codes:
            print(f"    5-seed {t_key} {code}...", flush=True)
            aucs_s, waucs_s, bs_s = [], [], []
            for s in seeds:
                hp_s = dict(hp_map[code])
                # Ajustar semilla manteniendo hiperparámetros
                if code == "M2":
                    pre = build_preprocessor(feats, "robust", "median", True)
                    clf = Pipeline([("pre", pre), ("clf", RandomForestClassifier(
                        n_estimators=hp_s.get("n_estimators", 200),
                        max_depth=hp_s.get("max_depth", 10),
                        min_samples_split=hp_s.get("min_samples_split", 10),
                        min_samples_leaf=hp_s.get("min_samples_leaf", 5),
                        max_features=hp_s.get("max_features", "sqrt"),
                        criterion=hp_s.get("criterion", "gini"),
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=s,
                    ))])
                elif code == "M3":
                    pos_w = float((sp_obj["y_train"] == 0).sum() / max((sp_obj["y_train"] == 1).sum(), 1))
                    pre = build_preprocessor(feats, "robust", "median", True)
                    clf = Pipeline([("pre", pre), ("clf", XGBClassifier(
                        n_estimators=300,
                        learning_rate=hp_s.get("learning_rate", 0.03),
                        max_depth=hp_s.get("max_depth", 4),
                        min_child_weight=hp_s.get("min_child_weight", 5),
                        subsample=hp_s.get("subsample", 0.8),
                        colsample_bytree=hp_s.get("colsample_bytree", 0.8),
                        reg_alpha=hp_s.get("reg_alpha", 0.5),
                        reg_lambda=hp_s.get("reg_lambda", 2.0),
                        scale_pos_weight=pos_w,
                        tree_method="hist",
                        eval_metric="logloss",
                        n_jobs=-1,
                        random_state=s,
                    ))])
                else:
                    pre = build_preprocessor(feats, "robust", "median", True)
                    # M5 necesita nombres de columnas en DataFrame
                    clf = OOFBayesBoostClassifier(
                        m_smoothing=hp_s.get("m_smoothing", 10.0),
                        learning_rate=hp_s.get("learning_rate", 0.05),
                        max_iter=500,
                        max_leaf_nodes=hp_s.get("max_leaf_nodes", 31),
                        max_depth=hp_s.get("max_depth", 6),
                        min_samples_leaf=hp_s.get("min_samples_leaf", 20),
                        l2_regularization=hp_s.get("l2_regularization", 1.0),
                        n_iter_no_change=30,
                        class_weight="balanced",
                        random_state=s,
                    )
                sgkf_s = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)
                oof_p = np.zeros(len(sp_obj["X_train"]), dtype=float)
                y_tr_np = sp_obj["y_train"].to_numpy()
                g_tr_np = sp_obj["groups_train"].to_numpy()
                for tr_i, va_i in sgkf_s.split(sp_obj["X_train"], y_tr_np, g_tr_np):
                    c_fold = clone(clf)
                    c_fold.fit(sp_obj["X_train"].iloc[tr_i], y_tr_np[tr_i])
                    oof_p[va_i] = c_fold.predict_proba(sp_obj["X_train"].iloc[va_i])[:, 1]
                clf_full = clone(clf)
                clf_full.fit(sp_obj["X_train"], y_tr_np)
                cal = ProbabilityCalibrator(method="sigmoid").fit(y_tr_np, oof_p)
                pt = cal.transform(clf_full.predict_proba(sp_obj["X_test"])[:, 1])
                aucs_s.append(float(roc_auc_score(y_te, pt)))
                waucs_s.append(float(roc_auc_score(y_te, pt, sample_weight=sw_te)))
                bs_s.append(float(brier_score_loss(y_te, pt)))
            seed_stab[t_key][code] = {
                "aucs": [round(x, 4) for x in aucs_s],
                "auc_mean": round(float(np.mean(aucs_s)), 4),
                "auc_sd": round(float(np.std(aucs_s, ddof=1)), 4),
                "w_auc_mean": round(float(np.mean(waucs_s)), 4),
                "w_auc_sd": round(float(np.std(waucs_s, ddof=1)), 4),
                "brier_mean": round(float(np.mean(bs_s)), 4),
            }

    # Optuna 50 trials sensitivity
    optuna50 = {}
    for t_key, sp_obj, code in [("task_a", sp_a, "M2"), ("task_a", sp_a, "M3"), ("task_b", sp_b_t1, "M5")]:
        print(f"    Optuna 50-trial {t_key} {code}...", flush=True)
        cfg50 = OptimizationConfig(
            model_code=code, cv_folds=5, use_group_cv=True, use_optuna=True, n_trials=50, timeout_seconds=120,
            imbalance_strategy="class_weight", imputer_type="median", scaler_type="robust", seed=RANDOM_SEED,
        )
        opt50 = optimize_and_fit_model(sp_obj["X_train"], sp_obj["y_train"], sp_obj["groups_train"], cfg50)
        cal50 = ProbabilityCalibrator(method="sigmoid").fit(sp_obj["y_train"].to_numpy(), opt50.oof_raw_probs)
        pt50 = cal50.transform(opt50.best_estimator.predict_proba(sp_obj["X_test"])[:, 1])
        y_te = sp_obj["y_test"].to_numpy()
        sw_te = sp_obj["df_test"]["factor_ponderacion"].to_numpy(dtype=float)
        optuna50[f"{t_key}_{code}"] = {
            "n_trials": 50,
            "roc_auc": round(float(roc_auc_score(y_te, pt50)), 4),
            "w_auc": round(float(roc_auc_score(y_te, pt50, sample_weight=sw_te)), 4),
            "pr_auc": round(float(average_precision_score(y_te, pt50)), 4),
            "brier": round(float(brier_score_loss(y_te, pt50)), 4),
            "best_params": opt50.best_params,
        }

    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "raw_inclusion_and_q220a_meta": meta_inc,
        "design_based_pairwise_holm": pairwise_design,
        "lonely_psu_sensitivity": lonely_psu_sens,
        "bpn_coprimary": bpn_res,
        "strict_preterm_le7": strict_le7,
        "ipw_mnar_sensitivity": ipw_sens,
        "temporal_lag_sensitivity_xent": lag_sens,
        "rural_equity_mitigation_task_a": mitigation_res,
        "multi_seed_stability_5seeds": seed_stab,
        "optuna_50trials_sensitivity": optuna50,
    }
    out_path = repo_root / "Articulo-Cientifico" / "system_results_nivel7.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved {out_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
