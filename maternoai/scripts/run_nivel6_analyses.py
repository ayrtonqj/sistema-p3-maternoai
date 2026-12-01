# -*- coding: utf-8 -*-
"""
Análisis complementarios Nivel 6 (Q1) para MaternoAI (INV-03):
1. Comparación basal entre registros incluidos (n = 17.138) y excluidos (n = 470) desde ENDES 2024 crudo.
2. Recálculo real de edad materna al parto/concepción desde V011 (CMC nacimiento madre) y B3 (CMC nacimiento niño)
   y análisis de sensibilidad t0 sustituyendo V012 por edad_al_concebir (DeLong en Test n = 3.120).
3. Bootstrap estratificado por conglomerados (V022 × V021 con pesos V005 y manejo de lonely PSU, 1.000 réplicas)
   para todos los modelos (W-AUC, ΔW-AUC pareado) y todos los subgrupos de Tabla 8 (W-AUC, TPR, Espec, DR, ΔFPR, ΔSP).
4. Métricas operativas completas (umbral Youden elegido en Validación) para el escenario primario t0 (22 predictores)
   en Tarea A y Tarea B (Sens, Espec, VPP, VPN, VP/FP/VN/FN, tasa de alertas).
5. Extracción de los 5 pliegues individuales de IECV (P1-P5) y contraste pareado (t pareado y Wilcoxon) entre M5 y M5-Abl.

Exporta resultados en Articulo-Cientifico/system_results_nivel6.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)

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
from maternoai.models.calibrator import compute_calibration_diagnostics
from maternoai.models.stats_tests import delong_roc_test
from maternoai.models.training_orchestrator import CalibratedModelWrapper, split_development_and_test
from run_nivel3_analyses import (
    STRICT_T0_FEATURES,
    eval_threshold_metrics,
    fit_platt_oof_and_predict_multi,
    select_youden_threshold,
)


def stratified_cluster_bootstrap_indices(
    strata: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> list[np.ndarray]:
    """
    Bootstrap estratificado por conglomerados compatible con diseño muestral complejo (V022 × V021).
    En cada estrato h con K_h >= 2 conglomerados se remuestrean K_h conglomerados con reemplazo;
    estratos con K_h == 1 (lonely PSU) se agrupan en un pseudo-estrato residual para evitar varianza nula.
    """
    strata = np.asarray(strata)
    clusters = np.asarray(clusters)
    rng = np.random.RandomState(seed)

    # Agrupar índices por (estrato, conglomerado)
    df_sc = pd.DataFrame({"s": strata, "c": clusters, "i": np.arange(len(strata))})
    stratum_clusters: dict = {}
    lonely_clusters: list[np.ndarray] = []

    for s_val, grp_s in df_sc.groupby("s", sort=False):
        c_list = [grp_c["i"].to_numpy() for _, grp_c in grp_s.groupby("c", sort=False)]
        if len(c_list) >= 2:
            stratum_clusters[s_val] = c_list
        else:
            lonely_clusters.extend(c_list)

    if len(lonely_clusters) >= 2:
        stratum_clusters["__LONELY_PSU__"] = lonely_clusters
    elif len(lonely_clusters) == 1:
        # Si queda un único PSU solitario global, incluirlo determinísticamente
        stratum_clusters["__SINGLETON__"] = lonely_clusters

    all_boot_indices = []
    stratum_list = list(stratum_clusters.values())
    for _ in range(n_boot):
        parts = []
        for c_list in stratum_list:
            k = len(c_list)
            chosen = rng.randint(0, k, k)
            for idx_c in chosen:
                parts.append(c_list[idx_c])
        all_boot_indices.append(np.concatenate(parts))
    return all_boot_indices


def compare_included_vs_excluded() -> dict:
    raw_dir = maternoai_root / "data" / "raw" / "endes_2024"
    r41 = pd.read_csv(next(raw_dir.rglob("REC41_2024.csv")), low_memory=False)
    r21 = pd.read_csv(next(raw_dir.rglob("REC21_2024.csv")), low_memory=False)
    r01 = pd.read_csv(next(raw_dir.rglob("REC0111_2024.csv")), low_memory=False)
    for d in [r41, r21, r01]:
        d.columns = [c.upper() for c in d.columns]
    r41_1 = r41[pd.to_numeric(r41["MIDX"], errors="coerce") == 1].copy()
    r21_1 = r21[pd.to_numeric(r21["BIDX"], errors="coerce") == 1][["CASEID", "Q220A", "B3"]].drop_duplicates("CASEID")
    r01_s = r01[["CASEID", "V012", "V011", "V008", "V025", "V190", "V106"]].drop_duplicates("CASEID")
    m = r41_1.merge(r21_1, on="CASEID", how="left").merge(r01_s, on="CASEID", how="left")

    m19 = pd.to_numeric(m["M19"], errors="coerce")
    m14 = pd.to_numeric(m["M14"], errors="coerce")
    q220 = pd.to_numeric(m["Q220A"], errors="coerce")
    ok_wt = m19.between(500, 6000)
    ok_cpn = m14.between(0, 30)
    ok_gest = q220.isin([5, 6, 7, 8, 9])
    included = ok_wt & ok_cpn & ok_gest

    def _stats(sub: pd.DataFrame) -> dict:
        age = pd.to_numeric(sub["V012"], errors="coerce")
        rural = (pd.to_numeric(sub["V025"], errors="coerce") == 2)
        q12 = (pd.to_numeric(sub["V190"], errors="coerce") <= 2)
        ed_low = (pd.to_numeric(sub["V106"], errors="coerce") <= 1)
        return {
            "n": int(len(sub)),
            "age_mean": round(float(age.mean()), 2),
            "age_sd": round(float(age.std()), 2),
            "rural_pct": round(float(rural.mean()) * 100.0, 2),
            "q12_pct": round(float(q12.mean()) * 100.0, 2),
            "ed_prim_pct": round(float(ed_low.mean()) * 100.0, 2),
        }

    inc_s = _stats(m[included])
    exc_s = _stats(m[~included])
    # p-values
    _, p_age = stats.ttest_ind(
        pd.to_numeric(m.loc[included, "V012"], errors="coerce").dropna(),
        pd.to_numeric(m.loc[~included, "V012"], errors="coerce").dropna(),
        equal_var=False,
    )
    _, p_rur = stats.chi2_contingency(pd.crosstab(included, pd.to_numeric(m["V025"], errors="coerce") == 2))[:2]
    _, p_q12 = stats.chi2_contingency(pd.crosstab(included, pd.to_numeric(m["V190"], errors="coerce") <= 2))[:2]
    _, p_ed = stats.chi2_contingency(pd.crosstab(included, pd.to_numeric(m["V106"], errors="coerce") <= 1))[:2]

    # También retornar mapa hash_identificador -> edad_al_concebir para recálculo real en el dataset limpio
    v011 = pd.to_numeric(m["V011"], errors="coerce")
    b3 = pd.to_numeric(m["B3"], errors="coerce")
    v008 = pd.to_numeric(m["V008"], errors="coerce")
    m["edad_al_parto"] = (b3 - v011) / 12.0
    m["edad_al_concebir"] = (b3 - v011 - 9.0) / 12.0
    m["anos_desde_parto"] = (v008 - b3) / 12.0
    m["hash_identificador"] = m["CASEID"].astype(str).apply(
        lambda cid: hashlib.sha256(f"ENDES2024-{cid}".encode("utf-8")).hexdigest()[:24]
    )
    age_df = m.loc[included, ["hash_identificador", "edad_al_parto", "edad_al_concebir", "anos_desde_parto"]].copy()

    return {
        "included": inc_s,
        "excluded": exc_s,
        "p_values": {
            "age": round(float(p_age), 4),
            "rural": round(float(p_rur), 4),
            "q12": round(float(p_q12), 4),
            "ed_prim": round(float(p_ed), 4),
        },
        "edad_al_parto_mean": round(float(age_df["edad_al_parto"].mean()), 2),
        "edad_al_parto_sd": round(float(age_df["edad_al_parto"].std()), 2),
        "edad_al_concebir_mean": round(float(age_df["edad_al_concebir"].mean()), 2),
        "edad_al_concebir_sd": round(float(age_df["edad_al_concebir"].std()), 2),
        "anos_desde_parto_median": round(float(age_df["anos_desde_parto"].median()), 2),
        "anos_desde_parto_iqr": [
            round(float(age_df["anos_desde_parto"].quantile(0.25)), 2),
            round(float(age_df["anos_desde_parto"].quantile(0.75)), 2),
        ],
    }, age_df


def eval_stratified_fairness(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    p_test: np.ndarray,
    thr: float,
) -> dict:
    sw = df_test["factor_ponderacion"].to_numpy(dtype=float)
    cl = df_test["conglomerado"].to_numpy()
    st = df_test["estrato"].to_numpy()
    rural = df_test["area_residencia_rural"].to_numpy() == 1
    orig = df_test["lengua_originaria"].to_numpy() == 1
    q_low = df_test["quintil_riqueza"].to_numpy() <= 2
    ed_low = df_test["educacion_num"].to_numpy() <= 1

    boot_idx_all = stratified_cluster_bootstrap_indices(st, cl, n_boot=1000, seed=RANDOM_SEED)

    def _sub(mask: np.ndarray) -> dict:
        yt, pt, swm = y_test[mask], p_test[mask], sw[mask]
        pred = (pt >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
        tpr = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        fpr = fp / max(fp + tn, 1)
        ppv = tp / max(tp + fp, 1)
        auc_u = float(roc_auc_score(yt, pt)) if len(np.unique(yt)) == 2 else 0.5
        auc_w = float(roc_auc_score(yt, pt, sample_weight=swm)) if len(np.unique(yt)) == 2 else 0.5
        bs_u = float(brier_score_loss(yt, pt))
        ece_u = float(compute_calibration_diagnostics(yt, pt, n_bins=10)["ece"])

        # Stratified cluster bootstrap CIs for W-AUC and TPR inside mask
        aucs_b, tprs_b = [], []
        for idx in boot_idx_all:
            m_b = mask[idx]
            if m_b.sum() < 10:
                continue
            yb = y_test[idx][m_b]
            pb = p_test[idx][m_b]
            wb = sw[idx][m_b]
            if len(np.unique(yb)) == 2:
                aucs_b.append(roc_auc_score(yb, pb, sample_weight=wb))
                tprs_b.append((pb[yb == 1] >= thr).mean())
        return {
            "n": int(mask.sum()),
            "pos": int(yt.sum()),
            "prev_pct": round(float(yt.mean()) * 100.0, 2),
            "roc_auc": round(auc_u, 4),
            "w_auc": round(auc_w, 4),
            "w_auc_ci95_strat": [
                round(float(np.percentile(aucs_b, 2.5)), 4),
                round(float(np.percentile(aucs_b, 97.5)), 4),
            ],
            "brier": round(bs_u, 4),
            "ece": round(ece_u, 4),
            "tpr": round(float(tpr), 4),
            "tpr_ci95_strat": [
                round(float(np.percentile(tprs_b, 2.5)), 4),
                round(float(np.percentile(tprs_b, 97.5)), 4),
            ],
            "spec": round(float(spec), 4),
            "fpr": round(float(fpr), 4),
            "ppv": round(float(ppv), 4),
        }

    # Global stratified cluster bootstrap for DR, ΔFPR, ΔSP rural vs urban
    dr_b, dfpr_b, dsp_b = [], [], []
    for idx in boot_idx_all:
        yb, pb, rb = y_test[idx], p_test[idx], rural[idx]
        pred_b = (pb >= thr).astype(int)
        if yb[rb].sum() > 0 and yb[~rb].sum() > 0 and (yb[rb] == 0).sum() > 0 and (yb[~rb] == 0).sum() > 0:
            tr = pred_b[rb & (yb == 1)].mean()
            tu = pred_b[~rb & (yb == 1)].mean()
            if tu > 0:
                dr_b.append(tr / tu)
            dfpr_b.append(pred_b[rb & (yb == 0)].mean() - pred_b[~rb & (yb == 0)].mean())
            dsp_b.append(pred_b[rb].mean() - pred_b[~rb].mean())

    m_r = _sub(rural)
    m_u = _sub(~rural)
    regions = {}
    for reg in ["Costa", "Sierra", "Selva", "Lima"]:
        mask = df_test[f"region_{reg}"].to_numpy() == 1
        if mask.sum() > 0:
            regions[reg] = _sub(mask)

    return {
        "threshold_youden": thr,
        "rural": m_r,
        "urban": m_u,
        "dr": round(m_r["tpr"] / max(m_u["tpr"], 1e-6), 4),
        "dr_ci95_strat": [round(float(np.percentile(dr_b, 2.5)), 4), round(float(np.percentile(dr_b, 97.5)), 4)],
        "delta_fpr": round(m_r["fpr"] - m_u["fpr"], 4),
        "delta_fpr_ci95_strat": [round(float(np.percentile(dfpr_b, 2.5)), 4), round(float(np.percentile(dfpr_b, 97.5)), 4)],
        "delta_sp": round(float((p_test[rural] >= thr).mean() - (p_test[~rural] >= thr).mean()), 4),
        "delta_sp_ci95_strat": [round(float(np.percentile(dsp_b, 2.5)), 4), round(float(np.percentile(dsp_b, 97.5)), 4)],
        "regions": regions,
        "lang_orig": _sub(orig),
        "lang_cast": _sub(~orig),
        "wealth_q12": _sub(q_low),
        "wealth_q35": _sub(~q_low),
        "educ_prim": _sub(ed_low),
        "educ_sec_sup": _sub(~ed_low),
    }


def main():
    t0 = time.perf_counter()
    df = pd.read_parquet(PROCESSED_DATA_DIR / "endes_2024_cohort.parquet")
    n2 = json.loads((repo_root / "Articulo-Cientifico" / "system_results_nivel2.json").read_text(encoding="utf-8"))
    n3 = json.loads((repo_root / "Articulo-Cientifico" / "system_results_nivel3.json").read_text(encoding="utf-8"))

    print("[1/5] Comparing included (17,138) vs excluded (470) & extracting conception age...")
    excl_comp, age_df = compare_included_vs_excluded()
    print("  Excluded comp:", excl_comp["included"], excl_comp["excluded"], excl_comp["p_values"])

    df_conc = df.copy()
    age_map = dict(zip(age_df["hash_identificador"], age_df["edad_al_concebir"]))
    mapped = df_conc["hash_identificador"].map(age_map)
    n_matched = int(mapped.notna().sum())
    assert n_matched == len(df_conc), f"Matched {n_matched}/{len(df_conc)} rows!"
    print(f"  Matched edad_al_concebir for {n_matched}/{len(df_conc)} rows (mean={mapped.mean():.2f} vs V012={df_conc['edad_materna'].mean():.2f}, median anos_desde_parto={excl_comp['anos_desde_parto_median']:.2f})")
    df_conc["edad_materna"] = mapped.astype(float)

    exp_a = ARTIFACTS_DIR / n2["task_a_morbilidad"]["manifest"]["experiment_id"]
    exp_b = ARTIFACTS_DIR / n2["task_b_acceso_cpn"]["manifest"]["experiment_id"]
    hp_a = {r["codigo"]: r["hiperparametros"] for r in n2["task_a_morbilidad"]["manifest"]["results"]}
    hp_b = {r["codigo"]: r["hiperparametros"] for r in n2["task_b_acceso_cpn"]["manifest"]["results"]}

    print("[2/5] Running t0 sensitivity with recalculated edad_al_concebir vs V012...")
    conception_sens = {}
    for t_key, target_col, hp_map, codes in [
        ("task_a", PRIMARY_CLINICAL_TARGET, hp_a, ["M2", "M3"]),
        ("task_b", ACCESS_VULNERABILITY_TARGET, hp_b, ["M3", "M5"]),
    ]:
        sp_v012 = split_development_and_test(df, STRICT_T0_FEATURES, target_col, group_col="departamento", seed=RANDOM_SEED)
        sp_conc = split_development_and_test(df_conc, STRICT_T0_FEATURES, target_col, group_col="departamento", seed=RANDOM_SEED)
        y_te = sp_v012["y_test"].to_numpy()
        y_va = sp_v012["y_val"].to_numpy()
        df_te = sp_v012["df_test"]
        sw_te = df_te["factor_ponderacion"].to_numpy(dtype=float)
        b_idx_t0 = stratified_cluster_bootstrap_indices(
            df_te["estrato"].to_numpy(), df_te["conglomerado"].to_numpy(), n_boot=1000, seed=RANDOM_SEED
        )
        conception_sens[t_key] = {}
        for code in codes:
            pv_orig, pt_orig = fit_platt_oof_and_predict_multi(
                code, hp_map[code], sp_v012["X_train"], sp_v012["y_train"].to_numpy(), sp_v012["groups_train"].to_numpy(),
                [sp_v012["X_val"], sp_v012["X_test"]], STRICT_T0_FEATURES,
            )
            pv_conc, pt_conc = fit_platt_oof_and_predict_multi(
                code, hp_map[code], sp_conc["X_train"], sp_conc["y_train"].to_numpy(), sp_conc["groups_train"].to_numpy(),
                [sp_conc["X_val"], sp_conc["X_test"]], STRICT_T0_FEATURES,
            )
            auc_o = float(roc_auc_score(y_te, pt_orig))
            auc_c = float(roc_auc_score(y_te, pt_conc))
            w_auc_o = float(roc_auc_score(y_te, pt_orig, sample_weight=sw_te))
            w_auc_c = float(roc_auc_score(y_te, pt_conc, sample_weight=sw_te))
            b_o = [roc_auc_score(y_te[i], pt_orig[i], sample_weight=sw_te[i]) for i in b_idx_t0 if len(np.unique(y_te[i])) == 2]
            b_c = [roc_auc_score(y_te[i], pt_conc[i], sample_weight=sw_te[i]) for i in b_idx_t0 if len(np.unique(y_te[i])) == 2]
            _, _, p_dl = delong_roc_test(y_te, pt_orig, pt_conc)
            thr_o = select_youden_threshold(y_va, pv_orig)
            thr_c = select_youden_threshold(y_va, pv_conc)
            conception_sens[t_key][code] = {
                "t0_v012_auc": round(auc_o, 4),
                "t0_v012_pr_auc": round(float(average_precision_score(y_te, pt_orig)), 4),
                "t0_v012_brier": round(float(brier_score_loss(y_te, pt_orig)), 4),
                "t0_v012_ece": round(float(compute_calibration_diagnostics(y_te, pt_orig, n_bins=10)["ece"]), 4),
                "t0_v012_w_auc": round(w_auc_o, 4),
                "t0_v012_w_auc_ci95_strat": [round(float(np.percentile(b_o, 2.5)), 4), round(float(np.percentile(b_o, 97.5)), 4)],
                "t0_conception_auc": round(auc_c, 4),
                "t0_conception_pr_auc": round(float(average_precision_score(y_te, pt_conc)), 4),
                "t0_conception_w_auc": round(w_auc_c, 4),
                "t0_conception_w_auc_ci95_strat": [round(float(np.percentile(b_c, 2.5)), 4), round(float(np.percentile(b_c, 97.5)), 4)],
                "delta_auc": round(auc_c - auc_o, 4),
                "delong_p": round(float(p_dl), 6),
                "t0_v012_youden": eval_threshold_metrics(y_te, pt_orig, thr_o),
                "t0_conception_youden": eval_threshold_metrics(y_te, pt_conc, thr_c),
            }
            print(f"  {t_key} {code}: V012={auc_o:.4f} (W={w_auc_o:.4f}) vs Concepcion={auc_c:.4f} (W={w_auc_c:.4f}, delta={auc_c-auc_o:+.4f}, p={p_dl:.4f})")

    print("[3/5] Computing Stratified Cluster Bootstrap (V022 × V021 × V005) CIs for models and subgroups...")
    strat_models = {}
    strat_fairness = {}
    for t_key, target_col, exp_dir, n3_t in [
        ("task_a", PRIMARY_CLINICAL_TARGET, exp_a, n3["task_a"]),
        ("task_b", ACCESS_VULNERABILITY_TARGET, exp_b, n3["task_b"]),
    ]:
        sp = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, target_col, group_col="departamento", seed=RANDOM_SEED)
        df_te = sp["df_test"]
        y_te = sp["y_test"].to_numpy()
        sw_te = df_te["factor_ponderacion"].to_numpy(dtype=float)
        st_te = df_te["estrato"].to_numpy()
        cl_te = df_te["conglomerado"].to_numpy()
        b_idx = stratified_cluster_bootstrap_indices(st_te, cl_te, n_boot=1000, seed=RANDOM_SEED)

        probs = {}
        strat_models[t_key] = {}
        for code in ["M1", "M2", "M3", "M4", "M5"]:
            m = CalibratedModelWrapper.load(exp_dir / f"{code.lower()}_model.joblib")
            p = m.predict_proba(sp["X_test"])
            probs[code] = p
            aucs_b = [roc_auc_score(y_te[i], p[i], sample_weight=sw_te[i]) for i in b_idx if len(np.unique(y_te[i])) == 2]
            bs_b = [brier_score_loss(y_te[i], p[i], sample_weight=sw_te[i]) for i in b_idx]
            strat_models[t_key][code] = {
                "w_auc": round(float(roc_auc_score(y_te, p, sample_weight=sw_te)), 4),
                "w_auc_ci95_strat": [round(float(np.percentile(aucs_b, 2.5)), 4), round(float(np.percentile(aucs_b, 97.5)), 4)],
                "w_brier": round(float(brier_score_loss(y_te, p, sample_weight=sw_te)), 4),
                "w_brier_ci95_strat": [round(float(np.percentile(bs_b, 2.5)), 4), round(float(np.percentile(bs_b, 97.5)), 4)],
            }
        # Stratified bootstrap ΔW-AUC for key comparisons (e.g., M3 vs M1, M5 vs M3 in Task B)
        diffs = {}
        for a, b in [("M2", "M1"), ("M3", "M1"), ("M4", "M1"), ("M3", "M2"), ("M5", "M1"), ("M5", "M3")]:
            db = [
                roc_auc_score(y_te[i], probs[a][i], sample_weight=sw_te[i]) - roc_auc_score(y_te[i], probs[b][i], sample_weight=sw_te[i])
                for i in b_idx if len(np.unique(y_te[i])) == 2
            ]
            p_two = 2.0 * min(np.mean(np.array(db) <= 0), np.mean(np.array(db) >= 0))
            diffs[f"{a}_vs_{b}"] = {
                "delta_w_auc": round(float(np.mean(db)), 4),
                "ci95_strat": [round(float(np.percentile(db, 2.5)), 4), round(float(np.percentile(db, 97.5)), 4)],
                "p_boot_strat": round(float(min(p_two, 1.0)), 4),
            }
        strat_models[t_key]["paired_diffs_strat"] = diffs

        champ = n3_t["champion_code"]
        thr_y = n3_t["thresholds"][champ]["youden"]["threshold"]
        strat_fairness[t_key] = eval_stratified_fairness(df_te, y_te, probs[champ], thr_y)
        print(f"  {t_key} Strat-Fairness ({champ}): DR={strat_fairness[t_key]['dr']} {strat_fairness[t_key]['dr_ci95_strat']}, dSP={strat_fairness[t_key]['delta_sp']} {strat_fairness[t_key]['delta_sp_ci95_strat']}")

    print("[4/5] Computing per-fold IECV paired statistics (M5 vs M5-Abl & M3)...")
    iecv_paired = {}
    for t_key in ["task_a", "task_b"]:
        s = n3[t_key]["geo_cv_5fold"]["summary"]
        m5_f = np.array([r["roc_auc"] for r in s["M5"]["folds"]])
        abl_f = np.array([r["roc_auc"] for r in s["M5_ABL"]["folds"]])
        m3_f = np.array([r["roc_auc"] for r in s["M3"]["folds"]])
        diff_abl = m5_f - abl_f
        t_stat, p_t = stats.ttest_rel(m5_f, abl_f)
        _, p_w = stats.wilcoxon(diff_abl) if np.any(diff_abl != 0) else (0.0, 1.0)
        iecv_paired[t_key] = {
            "M1_folds": [r["roc_auc"] for r in s["M1"]["folds"]],
            "M2_folds": [r["roc_auc"] for r in s["M2"]["folds"]],
            "M3_folds": m3_f.tolist(),
            "M5_folds": m5_f.tolist(),
            "M5_ABL_folds": abl_f.tolist(),
            "M3_sd_exact": round(float(np.std(m3_f, ddof=1)), 6),
            "M5_sd_exact": round(float(np.std(m5_f, ddof=1)), 6),
            "M5_vs_Abl_mean_diff": round(float(np.mean(diff_abl)), 4),
            "M5_vs_Abl_paired_t_p": round(float(p_t), 4),
            "M5_vs_Abl_wilcoxon_p": round(float(p_w), 4),
        }
        print(f"  {t_key} IECV M3 folds={m3_f.tolist()} (sd={np.std(m3_f, ddof=1):.6f}) | M5 folds={m5_f.tolist()} (sd={np.std(m5_f, ddof=1):.6f}) | M5-Abl={abl_f.tolist()} | t-test p={p_t:.4f}")

    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "exclusions_comparison": excl_comp,
        "conception_age_sensitivity_t0": conception_sens,
        "stratified_cluster_models": strat_models,
        "stratified_cluster_fairness": strat_fairness,
        "iecv_paired_folds": iecv_paired,
    }
    out_path = repo_root / "Articulo-Cientifico" / "system_results_nivel6.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[5/5] Saved {out_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
