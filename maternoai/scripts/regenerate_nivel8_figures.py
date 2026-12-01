# -*- coding: utf-8 -*-
"""
Regenera las 6 figuras científicas (600 DPI) para la versión NIVEL 8 del manuscrito:
- Figura 1: Marco metodológico y auditoría de sesgos (incluye 6,03 % BPN OMS en Prueba y partición dual).
- Figura 2: Curvas ROC comparativas (Panel B destaca X_ent 22 pred. primario + M5 t1 discontinuo).
- Figura 3: Curvas PR comparativas (Panel B destaca X_ent 22 pred. primario + M5 t1 discontinuo).
- Figura 4: Curvas de decisión clínica DCA (Panel B muestra ganancia acotada de X_ent vs t1).
- Figura 5: Explicabilidad SHAP en Tarea A y desglose de t1 en Tarea B (anemia como proxy de contacto).
- Figura 6: Auditoría territorial (W-AUC por subgrupos) y mitigación rural vs. urbana (*leveling down* M2 vs M3 y BPN OMS).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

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
from maternoai.models.training_orchestrator import CalibratedModelWrapper, split_development_and_test
from run_nivel3_analyses import STRICT_T0_FEATURES, fit_platt_oof_and_predict_multi

FIG_DIR = repo_root / "Articulo-Cientifico" / "figuras"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def fmt_es(val: float, decimals: int = 3) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def compute_dca(y_true: np.ndarray, probs: np.ndarray, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = float(len(y_true))
    prev = float(np.mean(y_true))
    nb_model = []
    nb_all = []
    for pt in thresholds:
        pred = probs >= pt
        tp = float(np.sum((pred == 1) & (y_true == 1)))
        fp = float(np.sum((pred == 1) & (y_true == 0)))
        w = pt / (1.0 - pt)
        nb_model.append((tp / n) - (fp / n) * w)
        nb_all.append(prev - (1.0 - prev) * w)
    return np.asarray(nb_model), np.asarray(nb_all)


def draw_fig1():
    fig, ax = plt.subplots(figsize=(12.6, 6.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        50,
        96.8,
        "Flujo metodológico de auditoría de sesgos y calibración territorial sobre ENDES 2024 (N = 17.608)",
        ha="center",
        va="center",
        fontsize=11.2,
        fontweight="bold",
        color="#0F172A",
    )

    def box(x, y, w, h, title, body, fc="#F8FAFC", ec="#334155", tc="#0F172A"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4", facecolor=fc, edgecolor=ec, linewidth=1.3)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=8.6, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + (h - 3.5) / 2, body, ha="center", va="center", fontsize=7.3, color="#1E293B", linespacing=1.32)

    box(
        2,
        69,
        29.5,
        22,
        "1. Cohorte y Sensibilidad MNAR",
        "ENDES 2024 INEI: 17.608 últimos nacimientos\n"
        "Criterios: M19 [500–6.000 g], M14 [0–30],\n"
        "Q220A {5–9 m} -> 17.138 analíticas\n"
        "470 excluidas (67,0 % rural): IPW + cotas Manski",
        fc="#EFF6FF",
        ec="#1D4ED8",
    )
    box(
        34.5,
        69,
        31.5,
        22,
        "2. Separación Temporal y Desenlaces",
        "Tarea A (25 pred.): Morbilidad neonatal\n"
        "22,31 % comp.; BPN OMS 6,03 % Prueba (6,80 % cohorte)\n"
        "Tarea B (CPN < 6; 10,51 % cohorte; 12,47 % Prueba):\n"
        "Escenario primario X_ent (22) vs. Sensib. t1 (25)",
        fc="#ECFDF5",
        ec="#047857",
    )
    box(
        69,
        69,
        29,
        22,
        "3. Partición Dual Geográfica",
        "Primaria (25 dptos): Train 11.558 (24,0 % rural)\n"
        "Val 2.460 (53,1 % rur.) | Test 3.120 (23,6 % rur.)\n"
        "Sensibilidad balanceada (~28,1 % ruralidad):\n"
        "Val 3.427 y Test 3.891 (>=2 dptos/macrorregión)",
        fc="#FEF3C7",
        ec="#B45309",
    )

    box(
        2,
        35,
        46.5,
        25,
        "4. Benchmarking M1–M3, M5 (Prior OOF+HistGB) y Ablación",
        "Preprocesamiento robusto intrapliegue + Optuna (30/50 ensayos)\n"
        "Calibración sigmoide Platt sobre crudos Train-OOF (5 pliegues)\n"
        "Ablación estricta M5 vs. HistGB solo (neutral en X_ent)\n"
        "Selección (Score_val) y umbrales Youden/F2 exclusivos en Val",
        fc="#F8FAFC",
        ec="#475569",
    )
    box(
        51.5,
        35,
        46.5,
        25,
        "5. Diseño Muestral, Calibración y Tamaño Muestral",
        "Inferencia V022×V021×V005 (1.000 répl.; pooling lonely PSU y Holm)\n"
        "Sensibilidad con pesos V005 normalizados en entrenamiento\n"
        "Pendiente/intercepto [IC 95 %] global y área; recalibración por área\n"
        "Riley et al. (2020) con R² Cox-Snell observado y DEFF = 1,50",
        fc="#F5F3FF",
        ec="#6D28D9",
    )

    box(
        7,
        4,
        86,
        22,
        "6. Utilidad Clínica (DCA), Explicabilidad (SHAP) y Equidad (Leveling Down)",
        "Curvas DCA, estabilidad 5 semillas e IECV geográfica de 5 pliegues (25 departamentos)\n"
        "SHAP en Tarea A (57,0 % DSS) y evidencia de proxy de contacto clínico en t1 (anemia gestacional diag.)\n"
        "Auditoría Rural/Urbana: explicación empírica de inversión DR (Q220A=8 urbano vs. BPN rural) y leveling down",
        fc="#FFF1F2",
        ec="#BE123C",
    )

    arrow_kw = dict(arrowstyle="-|>", lw=1.4, color="#334155")
    ax.annotate("", xy=(34.2, 80), xytext=(31.8, 80), arrowprops=arrow_kw)
    ax.annotate("", xy=(68.7, 80), xytext=(66.3, 80), arrowprops=arrow_kw)
    ax.annotate("", xy=(25, 60.6), xytext=(50.2, 68.5), arrowprops=arrow_kw)
    ax.annotate("", xy=(74.8, 60.6), xytext=(50.2, 68.5), arrowprops=arrow_kw)
    ax.annotate("", xy=(32, 26.6), xytext=(25, 34.4), arrowprops=arrow_kw)
    ax.annotate("", xy=(68, 26.6), xytext=(74.8, 34.4), arrowprops=arrow_kw)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "figura1_marco_metodologico.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    print("Cargando datos y modelos...")
    draw_fig1()

    df = pd.read_parquet(PROCESSED_DATA_DIR / "endes_2024_cohort.parquet")
    n2 = json.loads((repo_root / "Articulo-Cientifico" / "system_results_nivel2.json").read_text(encoding="utf-8"))
    n7 = json.loads((repo_root / "Articulo-Cientifico" / "system_results_nivel7.json").read_text(encoding="utf-8"))
    n8 = json.loads((repo_root / "Articulo-Cientifico" / "system_results_nivel8.json").read_text(encoding="utf-8"))

    exp_a = n2["task_a_morbilidad"]["manifest"]["experiment_id"]
    exp_b = n2["task_b_acceso_cpn"]["manifest"]["experiment_id"]
    hp_b = {r["codigo"]: r["hiperparametros"] for r in n2["task_b_acceso_cpn"]["manifest"]["results"]}

    # Tarea A predicciones en Test (25 pred) desde modelos calibrados del experimento A
    sp_a = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, PRIMARY_CLINICAL_TARGET, seed=RANDOM_SEED)
    y_te_a = sp_a["y_test"].to_numpy()
    sw_te_a = sp_a["df_test"]["factor_ponderacion"].to_numpy(dtype=float)
    probs_a = {}
    for code in ["M1", "M2", "M3", "M4", "M5"]:
        m = CalibratedModelWrapper.load(ARTIFACTS_DIR / exp_a / f"{code.lower()}_model.joblib")
        probs_a[code] = m.predict_proba(sp_a["X_test"])

    # Tarea B t1 (25 pred) M5 referencia desde experimento B
    sp_b1 = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, ACCESS_VULNERABILITY_TARGET, seed=RANDOM_SEED)
    y_te_b = sp_b1["y_test"].to_numpy()
    sw_te_b = sp_b1["df_test"]["factor_ponderacion"].to_numpy(dtype=float)
    m5_t1 = CalibratedModelWrapper.load(ARTIFACTS_DIR / exp_b / "m5_model.joblib")
    p_b_m5_t1 = m5_t1.predict_proba(sp_b1["X_test"])

    # Tarea B primaria X_ent (22 pred) con fit_platt_oof_and_predict_multi
    sp_bx = split_development_and_test(df, STRICT_T0_FEATURES, ACCESS_VULNERABILITY_TARGET, seed=RANDOM_SEED)
    probs_bx = {}
    for code in ["M1", "M2", "M3", "M5", "M5_ABL"]:
        hp_k = "M5" if code == "M5_ABL" else code
        _, probs_bx[code] = fit_platt_oof_and_predict_multi(
            code,
            hp_b[hp_k],
            sp_bx["X_train"],
            sp_bx["y_train"].to_numpy(),
            sp_bx["groups_train"].to_numpy(),
            [sp_bx["X_val"], sp_bx["X_test"]],
            STRICT_T0_FEATURES,
        )

    colors = {
        "M1": "#64748B",
        "M2": "#0072B2",
        "M3": "#D55E00",
        "M4": "#CC79A7",
        "M5": "#009E73",
        "M5_ABL": "#E69F00",
        "M5_t1": "#111827",
    }
    labels_a = {
        "M1": "M1 Reg. Logística",
        "M2": "M2 Random Forest (Ref. Val)",
        "M3": "M3 XGBoost",
        "M4": "M4 Stacking",
        "M5": "M5 Prior+HGB",
    }
    labels_bx = {
        "M1": "M1 Logística (X_ent 22)",
        "M2": "M2 Random Forest (X_ent 22)",
        "M3": "M3 XGBoost (X_ent 22)",
        "M5": "M5 Prior+HGB (X_ent 22)",
        "M5_ABL": "M5-Abl HistGB solo (X_ent 22)",
    }

    # --- FIGURA 2: ROC ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for code in ["M1", "M2", "M3", "M4", "M5"]:
        fpr, tpr, _ = roc_curve(y_te_a, probs_a[code])
        auc_u = roc_auc_score(y_te_a, probs_a[code])
        auc_w = roc_auc_score(y_te_a, probs_a[code], sample_weight=sw_te_a)
        ax1.plot(fpr, tpr, lw=2.0 if code in ("M2", "M3") else 1.4, color=colors[code],
                 label=f"{labels_a[code]} (AUC={fmt_es(auc_u)}; W={fmt_es(auc_w)})")
    ax1.plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.6)
    ax1.set_title("A) Tarea A: Desenlace neonatal compuesto (25 pred.)")
    ax1.set_xlabel("Tasa de falsos positivos (1 - Especificidad)")
    ax1.set_ylabel("Sensibilidad (TPR)")
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(alpha=0.25)

    for code in ["M3", "M5", "M5_ABL", "M2", "M1"]:
        fpr, tpr, _ = roc_curve(y_te_b, probs_bx[code])
        auc_u = roc_auc_score(y_te_b, probs_bx[code])
        auc_w = roc_auc_score(y_te_b, probs_bx[code], sample_weight=sw_te_b)
        ax2.plot(fpr, tpr, lw=1.9 if code in ("M3", "M5") else 1.4, color=colors[code],
                 label=f"{labels_bx[code]} (AUC={fmt_es(auc_u)}; W={fmt_es(auc_w)})")
    fpr_t1, tpr_t1, _ = roc_curve(y_te_b, p_b_m5_t1)
    auc_t1 = roc_auc_score(y_te_b, p_b_m5_t1)
    auc_t1_w = roc_auc_score(y_te_b, p_b_m5_t1, sample_weight=sw_te_b)
    ax2.plot(fpr_t1, tpr_t1, "--", lw=1.9, color=colors["M5_t1"],
             label=f"Sensib. t1 (25 pred., proxy anemia): M5 AUC={fmt_es(auc_t1)}; W={fmt_es(auc_t1_w)}")
    ax2.plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.6)
    ax2.set_title("B) Tarea B: CPN < 6 — Primario X_ent (22) vs. Sensib. t1")
    ax2.set_xlabel("Tasa de falsos positivos (1 - Especificidad)")
    ax2.set_ylabel("Sensibilidad (TPR)")
    ax2.legend(loc="lower right", frameon=True, fontsize=7.3)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figura2_curvas_roc.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURA 3: PR ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    prev_a = float(np.mean(y_te_a))
    for code in ["M1", "M2", "M3", "M4", "M5"]:
        prec, rec, _ = precision_recall_curve(y_te_a, probs_a[code])
        ap = average_precision_score(y_te_a, probs_a[code])
        ax1.plot(rec, prec, lw=1.9 if code in ("M2", "M3") else 1.4, color=colors[code],
                 label=f"{labels_a[code]} (PR-AUC={fmt_es(ap)})")
    ax1.axhline(prev_a, color="k", ls=":", lw=1.0, label=f"Prevalencia basal ({fmt_es(prev_a*100, 2)} %)")
    ax1.set_title("A) Tarea A: Curvas Precisión-Sensibilidad (n = 3.120)")
    ax1.set_xlabel("Sensibilidad (Recall)")
    ax1.set_ylabel("Valor predictivo positivo (Precisión)")
    ax1.set_ylim(0.15, 0.65)
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(alpha=0.25)

    prev_b = float(np.mean(y_te_b))
    for code in ["M3", "M5", "M5_ABL", "M2", "M1"]:
        prec, rec, _ = precision_recall_curve(y_te_b, probs_bx[code])
        ap = average_precision_score(y_te_b, probs_bx[code])
        ax2.plot(rec, prec, lw=1.9 if code in ("M3", "M5") else 1.4, color=colors[code],
                 label=f"{labels_bx[code]} (PR-AUC={fmt_es(ap)})")
    p_t1, r_t1, _ = precision_recall_curve(y_te_b, p_b_m5_t1)
    ap_t1 = average_precision_score(y_te_b, p_b_m5_t1)
    ax2.plot(r_t1, p_t1, "--", lw=1.9, color=colors["M5_t1"], label=f"Sensib. t1 M5 (proxy anemia): PR-AUC={fmt_es(ap_t1)}")
    ax2.axhline(prev_b, color="k", ls=":", lw=1.0, label=f"Prevalencia Prueba ({fmt_es(prev_b*100, 2)} %)")
    ax2.set_title("B) Tarea B: CPN < 6 — Primario X_ent (22) vs. Sensib. t1")
    ax2.set_xlabel("Sensibilidad (Recall)")
    ax2.set_ylabel("Valor predictivo positivo (Precisión)")
    ax2.set_ylim(0.08, 0.50)
    ax2.legend(loc="upper right", frameon=True, fontsize=7.3)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figura3_curvas_pr.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURA 4: DCA ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    thrs_a = np.linspace(0.08, 0.42, 70)
    for code in ["M1", "M2", "M3", "M5"]:
        nb, nb_all = compute_dca(y_te_a, probs_a[code], thrs_a)
        ax1.plot(thrs_a, nb, lw=2.0 if code in ("M2", "M3") else 1.5, color=colors[code], label=labels_a[code])
    ax1.plot(thrs_a, nb_all, "k:", lw=1.2, label="Intervenir a todas")
    ax1.axhline(0, color="#334155", ls="-", lw=0.9, label="Intervenir a ninguna")
    ax1.set_ylim(-0.04, 0.16)
    ax1.set_title("A) Tarea A: Beneficio neto DCA (Prueba n = 3.120)")
    ax1.set_xlabel("Probabilidad umbral de decisión (p_t)")
    ax1.set_ylabel("Beneficio neto (Net Benefit)")
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(alpha=0.25)

    thrs_b = np.linspace(0.05, 0.25, 70)
    for code in ["M3", "M5", "M1"]:
        nb, nb_all_b = compute_dca(y_te_b, probs_bx[code], thrs_b)
        ax2.plot(thrs_b, nb, lw=1.9 if code in ("M3", "M5") else 1.5, color=colors[code], label=labels_bx[code])
    nb_t1, _ = compute_dca(y_te_b, p_b_m5_t1, thrs_b)
    ax2.plot(thrs_b, nb_t1, "--", lw=1.9, color=colors["M5_t1"], label="Sensib. t1 M5 (proxy anemia)")
    ax2.plot(thrs_b, nb_all_b, "k:", lw=1.2, label="Intervenir a todas")
    ax2.axhline(0, color="#334155", ls="-", lw=0.9, label="Intervenir a ninguna")
    ax2.set_ylim(-0.02, 0.085)
    ax2.set_title("B) Tarea B: DCA Primario X_ent (22) vs. Sensib. t1")
    ax2.set_xlabel("Probabilidad umbral de decisión (p_t)")
    ax2.set_ylabel("Beneficio neto (Net Benefit)")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.6)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figura4_curvas_dca.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURA 5: SHAP ---
    name_map = {
        "region_Selva": "Región natural: Selva",
        "altitud_msnm": "Altitud residencia (m s. n. m.)",
        "antecedente_cesarea": "Antecedente de cesárea",
        "talla_materna_cm": "Talla materna (cm)",
        "edad_materna": "Edad materna (años)",
        "quintil_riqueza": "Quintil de riqueza",
        "periodo_intergenesico_meses": "Período intergenésico (meses)",
        "embarazo_multiple": "Gestación múltiple",
        "perdida_gestacional_previa": "Pérdida gestacional previa",
        "educacion_num": "Nivel educativo materno",
        "distancia_minutos": "Tiempo al establecimiento (min)",
        "seguro_SIS": "Seguro público (SIS)",
        "anemia_gestacional_diag": "Anemia gest. diag. [proxy contacto t1]",
        "embarazo_no_deseado": "Gestación no deseada",
        "paridad_previa": "Paridad previa",
        "area_residencia_rural": "Residencia rural",
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.0))
    ta_top = list(reversed(n2["task_a_morbilidad"]["shap"]["top"][:10]))
    ax1.barh(
        [name_map.get(r["feature"], r["feature"]) for r in ta_top],
        [r["mean_abs_shap"] for r in ta_top],
        color=["#0072B2" if "DSS" in r["cat"] else "#D55E00" for r in ta_top],
    )
    ax1.set_title("A) Tarea A (M2/M3, 25 ent.): Top 10 SHAP\n(Azul = DSS 57,0 %; Naranja = Clínico-Obstétricas 43,0 %)")
    ax1.set_xlabel("Impacto medio absoluto |SHAP| en predict_proba")
    ax1.grid(axis="x", alpha=0.25)

    tb_top = list(reversed(n2["task_b_acceso_cpn"]["shap"]["top"][:10]))
    ax2.barh(
        [name_map.get(r["feature"], r["feature"]) for r in tb_top],
        [r["mean_abs_shap"] for r in tb_top],
        color=["#B91C1C" if r["feature"] == "anemia_gestacional_diag" else ("#0072B2" if "DSS" in r["cat"] else "#009E73") for r in tb_top],
    )
    ax2.set_title("B) Tarea B (M5 en t1, 25 ent.): Descomposición SHAP\n(Rojo = anemia_gestacional_diag, proxy retrospectivo de contacto)")
    ax2.set_xlabel("Impacto medio absoluto |SHAP| en predict_proba")
    ax2.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figura5_importancia_shap.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURA 6: TERRITORIAL & LEVELING DOWN ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))
    # Panel A: W-AUC subgrupos de Tabla 8 (M2 Tarea A y M5 X_ent Tarea B)
    sub_labels = ["Rural\n(n=735)", "Urbano\n(n=2.385)", "Costa\n(n=1.227)", "Sierra\n(n=820)", "Selva\n(n=451)", "Lima\n(n=622)", "Lengua orig.\n(n=341)", "Q1-Q2\n(n=1.419)"]
    # Cargar datos exactos de nivel3 fairness_youden (M2)
    n3 = json.loads((repo_root / "Articulo-Cientifico" / "system_results_nivel3.json").read_text(encoding="utf-8"))
    fa_m2 = n3["task_a"]["fairness_youden"]
    # extraer exacto de M2 (fair_a usa M2 en n7 o n3)
    w_a = [
        fa_m2["rural"]["w_auc"],
        fa_m2["urban"]["w_auc"],
        fa_m2["regions"]["Costa"]["w_auc"],
        fa_m2["regions"]["Sierra"]["w_auc"],
        fa_m2["regions"]["Selva"]["w_auc"],
        fa_m2["regions"]["Lima"]["w_auc"],
        fa_m2["lang_orig"]["w_auc"],
        fa_m2["wealth_q12"]["w_auc"],
    ]
    lo_a = [x[0] for x in [
        fa_m2["rural"]["w_auc_ci95"], fa_m2["urban"]["w_auc_ci95"], fa_m2["regions"]["Costa"]["w_auc_ci95"],
        fa_m2["regions"]["Sierra"]["w_auc_ci95"], fa_m2["regions"]["Selva"]["w_auc_ci95"], fa_m2["regions"]["Lima"]["w_auc_ci95"],
        fa_m2["lang_orig"]["w_auc_ci95"], fa_m2["wealth_q12"]["w_auc_ci95"],
    ]]
    hi_a = [x[1] for x in [
        fa_m2["rural"]["w_auc_ci95"], fa_m2["urban"]["w_auc_ci95"], fa_m2["regions"]["Costa"]["w_auc_ci95"],
        fa_m2["regions"]["Sierra"]["w_auc_ci95"], fa_m2["regions"]["Selva"]["w_auc_ci95"], fa_m2["regions"]["Lima"]["w_auc_ci95"],
        fa_m2["lang_orig"]["w_auc_ci95"], fa_m2["wealth_q12"]["w_auc_ci95"],
    ]]
    xp = np.arange(len(sub_labels))
    yerr_a = [np.array(w_a) - np.array(lo_a), np.array(hi_a) - np.array(w_a)]
    ax1.errorbar(xp, w_a, yerr=yerr_a, fmt="o-", color="#0072B2", lw=1.8, capsize=4, label="Tarea A — M2 (W-AUC e IC 95 %)")
    ax1.axhline(0.50, color="gray", ls="--", lw=0.9, label="Azar (0,500)")
    ax1.axhline(0.6214, color="#0072B2", ls=":", lw=1.0, alpha=0.7, label="Global Prueba M2 (W-AUC = 0,621)")
    ax1.set_xticks(xp)
    ax1.set_xticklabels(sub_labels, rotation=22, ha="right", fontsize=8.0)
    ax1.set_ylim(0.42, 0.78)
    ax1.set_ylabel("W-AUC ponderado (IC 95 %)")
    ax1.set_title("A) Discriminación por subgrupo territorial y social (Prueba n = 3.120)")
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Rural vs Urbano TPR pre/post mitigación (*leveling down*) + BPN OMS
    mit = n7["rural_equity_mitigation_task_a"]
    bpn_r = n7["bpn_coprimary"]["t1_25"]["models"]["M2"]
    cats = [
        "M2 Base\n(DR=0,25)",
        "M2 Mitig. área\n(DR=0,78;\nleveling down)",
        "M3 Base\n(DR=0,42)",
        "M3 Mitig. área\n(DR=0,73;\nurb. estable)",
        "M2 BPN OMS\n(<2.500 g;\nDR=2,88)",
    ]
    rur_vals = [
        mit["M2"]["baseline_global_youden"]["rural"]["tpr"],
        mit["M2"]["rural_equal_tpr_target"]["rural"]["tpr"],
        mit["M3"]["baseline_global_youden"]["rural"]["tpr"],
        mit["M3"]["rural_equal_tpr_target"]["rural"]["tpr"],
        bpn_r["rural_tpr"],
    ]
    urb_vals = [
        mit["M2"]["baseline_global_youden"]["urban"]["tpr"],
        mit["M2"]["rural_equal_tpr_target"]["urban"]["tpr"],
        mit["M3"]["baseline_global_youden"]["urban"]["tpr"],
        mit["M3"]["rural_equal_tpr_target"]["urban"]["tpr"],
        bpn_r["urban_tpr"],
    ]
    x2 = np.arange(len(cats))
    w_bar = 0.36
    b1 = ax2.bar(x2 - w_bar / 2, [v * 100 for v in rur_vals], width=w_bar, color="#D55E00", label="Sensibilidad Rural (TPR %)")
    b2 = ax2.bar(x2 + w_bar / 2, [v * 100 for v in urb_vals], width=w_bar, color="#0072B2", label="Sensibilidad Urbana (TPR %)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{fmt_es(h, 1)}%", ha="center", va="bottom", fontsize=7.6)
    ax2.annotate(
        "-11,5 pp\n(leveling down)",
        xy=(1 + w_bar / 2, urb_vals[1] * 100 + 4.5),
        xytext=(1.18, 56.5),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.2),
        fontsize=7.6,
        color="#B91C1C",
        fontweight="bold",
        ha="center",
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=7.8)
    ax2.set_ylim(0, 68)
    ax2.set_ylabel("Sensibilidad — TPR (%)")
    ax2.set_title("B) Mitigación Rural vs. Urbano (leveling down) e inversión DR")
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "figura6_disparidad_territorial.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("[FIGURES DONE] Todas las figuras regeneradas a 600 DPI en Articulo-Cientifico/figuras/")


if __name__ == "__main__":
    main()
