# -*- coding: utf-8 -*-
"""
Regenera las 6 figuras científicas (600 DPI) para la versión NIVEL 10 del manuscrito:
- Figura 1: Marco metodológico con BPN OMS como desenlace clínico primario, Tarea B X_ent (22) única válida,
  t1 como control negativo de fuga y distinción explícita confirmatorio vs. post hoc.
- Figura 2: Curvas ROC comparativas: Panel A integra M1-M5 en compuesto operacional + curvas explícitas BPN OMS y Q220A<=7;
  Panel B contrasta escenario primario X_ent (22) frente a control negativo t1 (proxy de anemia).
- Figura 3: Curvas Precisión-Sensibilidad sincronizadas (compuesto + BPN OMS en Panel A; X_ent vs t1 en Panel B).
- Figura 4: Curvas DCA con punto exacto de cruce sobre "intervenir a todas" y sin sobreinterpretación clínica.
- Figura 5: Explicabilidad SHAP de M2 (Panel A) y auditoría de fuga t1 en M5 (Panel B, control negativo).
- Figura 6: Auditoría territorial W-AUC por subgrupos (Panel A, 100% alineado con Tabla 8) y disparidad rural/urbana (Panel B):
  BPN OMS base (DR=2,88) y mitigado Val (DR=0,88), Compuesto base, presupuesto exacto Top-30% (k=936: M2 0,25 vs M3 0,40, p<0,001) y mitigado Val.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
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

from maternoai.config import (  # noqa: E402
    ACCESS_VULNERABILITY_TARGET,
    ARTIFACTS_DIR,
    BASELINE_CLINICAL_FEATURES,
    PRIMARY_CLINICAL_TARGET,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
)
from maternoai.models.training_orchestrator import CalibratedModelWrapper, split_development_and_test  # noqa: E402
from run_nivel3_analyses import STRICT_T0_FEATURES, fit_platt_oof_and_predict_multi  # noqa: E402

FIG_DIR = repo_root / "Articulo-Cientifico" / "figuras"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def fmt_es(val: float, decimals: int = 3) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def compute_dca(y_true: np.ndarray, probs: np.ndarray, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = float(len(y_true))
    prev = float(np.mean(y_true))
    nb_model, nb_all = [], []
    for pt in thresholds:
        pred = probs >= pt
        tp = float(np.sum((pred == 1) & (y_true == 1)))
        fp = float(np.sum((pred == 1) & (y_true == 0)))
        w = pt / (1.0 - pt)
        nb_model.append((tp / n) - (fp / n) * w)
        nb_all.append(prev - (1.0 - prev) * w)
    return np.asarray(nb_model), np.asarray(nb_all)


def draw_fig1():
    fig, ax = plt.subplots(figsize=(12.8, 6.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        50,
        96.8,
        "Auditoría metodológica en ENDES 2024 (N = 17.608): diseño confirmatorio y análisis exploratorios",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
    )

    def box(x, y, w, h, title, body, fc="#F8FAFC", ec="#334155", tc="#0F172A"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4", facecolor=fc, edgecolor=ec, linewidth=1.3)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.4, title, ha="center", va="top", fontsize=8.5, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + (h - 3.4) / 2, body, ha="center", va="center", fontsize=7.2, color="#1E293B", linespacing=1.30)

    box(
        2,
        69,
        29.5,
        22,
        "1. Cohorte Elegible y Cotas MNAR",
        "ENDES 2024 (INEI): 17.608 últimos nacimientos\n"
        "Criterios: M19 [500–6.000 g], M14 [0–30], Q220A {5–9 m}\n"
        "Cohorte analítica: 17.138 | 470 excl. (455 M14 válido)\n"
        "IPW (MAR en X_ent) + Manski/MNAR conjunto (V022×V021)",
        fc="#EFF6FF",
        ec="#1D4ED8",
    )
    box(
        34.5,
        69,
        31.5,
        22,
        "2. Desenlaces Clínico vs. Operacional y Fuga",
        "Tarea A clínico primario: BPN OMS (<2.500 g; 6,80 % cohorte)\n"
        "Proxy estricto Q220A ≤ 7 m (3,10 %) y término temprano Q220A=8 (16,88 %)\n"
        "Compuesto encuesta: BPN o Q220A < 9 m (22,31 % operacional)\n"
        "Tarea B (<6 CPN; 10,51 %): ÚNICO válido X_ent (22) vs. control neg. t1",
        fc="#ECFDF5",
        ec="#047857",
    )
    box(
        69,
        69,
        29,
        22,
        "3. Partición Confirmatoria y Sensib. Post Hoc",
        "Primaria (25 dptos): Train 11.558 | Val 2.460 | Test 3.120\n"
        "HPs (Optuna TPE) solo en Train; umbrales y Score_val en Val\n"
        "Sensibilidades post hoc declaradas: partición balanceada\n"
        "(~28,1 % ruralidad), fronteras Optuna ampliadas y IECV 5-fold",
        fc="#FEF3C7",
        ec="#B45309",
    )

    box(
        2,
        35,
        46.5,
        25,
        "4. Modelos M1–M5, Ablación y Calibración Platt",
        "M1 LR, M2 RF, M3 XGB, M4 Stacking y M5 (Prior OOF+HGB) vs. M5-Abl\n"
        "Calibración Platt Train-OOF (reporte Pre-Platt y Post-Platt)\n"
        "Sin ventaja de M5 sobre HistGB ni en Test ni en IECV X_ent (p = 0,134)\n"
        "F2 restringido (Spec_val >= 0,30) frente al colapso trivial irrestricto",
        fc="#F8FAFC",
        ec="#475569",
    )
    box(
        51.5,
        35,
        46.5,
        25,
        "5. Inferencia Compleja, Multiplicidad y Potencia",
        "Bootstrap V022×V021×V005 (1.000 répl.; pooling 4 lonely PSU)\n"
        "Familia única Holm-Bonferroni de 15 pares en Tablas 5 y 6\n"
        "EPV observado (BPN 31,6; Comp 105,0) vs. Riley n2 (R²_CS real)\n"
        "Latencia reproducible (unitario vs. lote n = 3.120, Windows 11 CPU)",
        fc="#F5F3FF",
        ec="#6D28D9",
    )

    box(
        7,
        4,
        86,
        22,
        "6. Explicabilidad (SHAP), Utilidad (DCA) y Auditoría de Equidad Rural/Urbana",
        "SHAP en Tarea A (M2) y demostración de t1 como control negativo por proxy anemia_gestacional_diag\n"
        "Explicación empírica de inversión DR: BPN OMS mayor en rural (DR = 2,88) vs. Q220A = 8 urbano (DR = 0,24)\n"
        "Comparación no confundida a presupuesto estricto Top-30,0 % (k = 936 alertas exactas: M3 > M2 DR, p < 0,001)",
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
    print("Cargando datos y resultados Nivel 10...")
    draw_fig1()

    df = pd.read_parquet(PROCESSED_DATA_DIR / "endes_2024_cohort.parquet")
    n2 = json.loads((repo_root / "Articulo-Cientifico" / "system_results_nivel2.json").read_text(encoding="utf-8"))
    n6 = json.loads((repo_root / "Articulo-Cientifico" / "system_results_nivel6.json").read_text(encoding="utf-8"))
    n10 = json.loads((repo_root / "Articulo-Cientifico" / "system_results_nivel10.json").read_text(encoding="utf-8"))

    exp_a = n2["task_a_morbilidad"]["manifest"]["experiment_id"]
    exp_b = n2["task_b_acceso_cpn"]["manifest"]["experiment_id"]
    hp_a = {r["codigo"]: r["hiperparametros"] for r in n2["task_a_morbilidad"]["manifest"]["results"]}
    hp_b = {r["codigo"]: r["hiperparametros"] for r in n2["task_b_acceso_cpn"]["manifest"]["results"]}

    # Tarea A compuesto (25 pred)
    sp_a = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, PRIMARY_CLINICAL_TARGET, seed=RANDOM_SEED)
    y_te_a = sp_a["y_test"].to_numpy()
    sw_te_a = sp_a["df_test"]["factor_ponderacion"].to_numpy(dtype=float)
    probs_a = {}
    for code in ["M1", "M2", "M3", "M4", "M5"]:
        m = CalibratedModelWrapper.load(ARTIFACTS_DIR / exp_a / f"{code.lower()}_model.joblib")
        probs_a[code] = m.predict_proba(sp_a["X_test"])

    # BPN OMS primario (M3) y Q220A<=7 (M3) para superponer en Fig 2A / 3A
    sp_bpn = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, "bajo_peso_nacer", seed=RANDOM_SEED)
    y_te_bpn = sp_bpn["y_test"].to_numpy()
    sw_te_bpn = sp_bpn["df_test"]["factor_ponderacion"].to_numpy(dtype=float)
    _, p_bpn_m3 = fit_platt_oof_and_predict_multi(
        "M3", hp_a["M3"], sp_bpn["X_train"], sp_bpn["y_train"].to_numpy(), sp_bpn["groups_train"].to_numpy(),
        [sp_bpn["X_val"], sp_bpn["X_test"]], BASELINE_CLINICAL_FEATURES
    )

    df_q7 = df.copy()
    df_q7["q7"] = (df_q7["edad_gestacional_semanas"] <= 30.0).astype(int)
    sp_q7 = split_development_and_test(df_q7, BASELINE_CLINICAL_FEATURES, "q7", seed=RANDOM_SEED)
    y_te_q7 = sp_q7["y_test"].to_numpy()
    sw_te_q7 = sp_q7["df_test"]["factor_ponderacion"].to_numpy(dtype=float)
    _, p_q7_m3 = fit_platt_oof_and_predict_multi(
        "M3", hp_a["M3"], sp_q7["X_train"], sp_q7["y_train"].to_numpy(), sp_q7["groups_train"].to_numpy(),
        [sp_q7["X_val"], sp_q7["X_test"]], BASELINE_CLINICAL_FEATURES
    )

    # Tarea B t1 control negativo (M5)
    sp_b1 = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, ACCESS_VULNERABILITY_TARGET, seed=RANDOM_SEED)
    y_te_b = sp_b1["y_test"].to_numpy()
    sw_te_b = sp_b1["df_test"]["factor_ponderacion"].to_numpy(dtype=float)
    m5_t1 = CalibratedModelWrapper.load(ARTIFACTS_DIR / exp_b / "m5_model.joblib")
    p_b_m5_t1 = m5_t1.predict_proba(sp_b1["X_test"])

    # Tarea B primaria X_ent (22 pred)
    sp_bx = split_development_and_test(df, STRICT_T0_FEATURES, ACCESS_VULNERABILITY_TARGET, seed=RANDOM_SEED)
    probs_bx = {}
    for code in ["M1", "M2", "M3", "M5", "M5_ABL"]:
        hp_k = "M5" if code == "M5_ABL" else code
        _, probs_bx[code] = fit_platt_oof_and_predict_multi(
            code, hp_b[hp_k], sp_bx["X_train"], sp_bx["y_train"].to_numpy(), sp_bx["groups_train"].to_numpy(),
            [sp_bx["X_val"], sp_bx["X_test"]], STRICT_T0_FEATURES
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

    # --- FIGURA 2: ROC ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9))
    labels_a = {"M1": "M1 LR", "M2": "M2 RF (Val* comp.)", "M3": "M3 XGB", "M4": "M4 Stack", "M5": "M5 Prior+HGB"}
    for code in ["M1", "M2", "M3", "M4", "M5"]:
        fpr, tpr, _ = roc_curve(y_te_a, probs_a[code])
        auc_w = roc_auc_score(y_te_a, probs_a[code], sample_weight=sw_te_a)
        ax1.plot(fpr, tpr, lw=1.8 if code in ("M2", "M3") else 1.2, color=colors[code],
                 label=f"Comp. {labels_a[code]} (W-AUC={fmt_es(auc_w)})")
    fpr_b, tpr_b, _ = roc_curve(y_te_bpn, p_bpn_m3)
    w_bpn = roc_auc_score(y_te_bpn, p_bpn_m3, sample_weight=sw_te_bpn)
    ax1.plot(fpr_b, tpr_b, "--", lw=2.0, color="#7C3AED", label=f"BPN OMS (<2.500 g) M3 (W-AUC={fmt_es(w_bpn)})")
    fpr_7, tpr_7, _ = roc_curve(y_te_q7, p_q7_m3)
    w_q7 = roc_auc_score(y_te_q7, p_q7_m3, sample_weight=sw_te_q7)
    ax1.plot(fpr_7, tpr_7, "-.", lw=1.7, color="#0F172A", label=f"Q220A ≤ 7 m (<35 s) M3 (W-AUC={fmt_es(w_q7)})")
    ax1.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
    ax1.set_title("A) Tarea A: BPN OMS clínico vs. Compuesto encuesta")
    ax1.set_xlabel("Tasa de falsos positivos (1 - Especificidad)")
    ax1.set_ylabel("Sensibilidad (TPR)")
    ax1.legend(loc="lower right", frameon=True, fontsize=7.0)
    ax1.grid(alpha=0.25)

    labels_bx = {
        "M3": "M3 XGB (X_ent 22)",
        "M5": "M5 Prior+HGB (X_ent 22)",
        "M5_ABL": "M5-Abl HistGB (X_ent 22)",
        "M2": "M2 RF (X_ent 22)",
        "M1": "M1 LR (X_ent 22)",
    }
    for code in ["M3", "M5", "M5_ABL", "M2", "M1"]:
        fpr, tpr, _ = roc_curve(y_te_b, probs_bx[code])
        auc_u = roc_auc_score(y_te_b, probs_bx[code])
        auc_w = roc_auc_score(y_te_b, probs_bx[code], sample_weight=sw_te_b)
        ax2.plot(fpr, tpr, lw=1.8 if code in ("M3", "M5") else 1.3, color=colors[code],
                 label=f"{labels_bx[code]} (AUC={fmt_es(auc_u)}; W={fmt_es(auc_w)})")
    fpr_t1, tpr_t1, _ = roc_curve(y_te_b, p_b_m5_t1)
    auc_t1_w = roc_auc_score(y_te_b, p_b_m5_t1, sample_weight=sw_te_b)
    ax2.plot(fpr_t1, tpr_t1, "--", lw=1.9, color=colors["M5_t1"],
             label=f"Control neg. t1 (fuga anemia): M5 W={fmt_es(auc_t1_w)}")
    ax2.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
    ax2.set_title("B) Tarea B (<6 CPN): X_ent válido (22) vs. Control neg. t1")
    ax2.set_xlabel("Tasa de falsos positivos (1 - Especificidad)")
    ax2.set_ylabel("Sensibilidad (TPR)")
    ax2.legend(loc="lower right", frameon=True, fontsize=7.0)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figura2_curvas_roc.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURA 3: PR ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9))
    prev_a = float(np.mean(y_te_a))
    for code in ["M1", "M2", "M3", "M4", "M5"]:
        prec, rec, _ = precision_recall_curve(y_te_a, probs_a[code])
        ap = average_precision_score(y_te_a, probs_a[code])
        ax1.plot(rec, prec, lw=1.8 if code in ("M2", "M3") else 1.2, color=colors[code],
                 label=f"Comp. {labels_a[code]} (PR={fmt_es(ap, 4)})")
    prec_b, rec_b, _ = precision_recall_curve(y_te_bpn, p_bpn_m3)
    ap_b = average_precision_score(y_te_bpn, p_bpn_m3)
    ax1.plot(rec_b, prec_b, "--", lw=1.9, color="#7C3AED", label=f"BPN OMS M3 (PR={fmt_es(ap_b, 4)}; basal 6,03 %)")
    ax1.axhline(prev_a, color="k", ls=":", lw=1.0, label=f"Basal compuesto ({fmt_es(prev_a*100, 2)} %)")
    ax1.set_title("A) Tarea A: Curvas PR (Compuesto vs. BPN OMS)")
    ax1.set_xlabel("Sensibilidad (Recall)")
    ax1.set_ylabel("Valor predictivo positivo (Precisión)")
    ax1.set_ylim(0.03, 0.62)
    ax1.legend(loc="upper right", frameon=True, fontsize=7.0)
    ax1.grid(alpha=0.25)

    prev_b = float(np.mean(y_te_b))
    for code in ["M3", "M5", "M5_ABL", "M2", "M1"]:
        prec, rec, _ = precision_recall_curve(y_te_b, probs_bx[code])
        ap = average_precision_score(y_te_b, probs_bx[code])
        ax2.plot(rec, prec, lw=1.8 if code in ("M3", "M5") else 1.3, color=colors[code],
                 label=f"{labels_bx[code]} (PR={fmt_es(ap)})")
    p_t1, r_t1, _ = precision_recall_curve(y_te_b, p_b_m5_t1)
    ap_t1 = average_precision_score(y_te_b, p_b_m5_t1)
    ax2.plot(r_t1, p_t1, "--", lw=1.9, color=colors["M5_t1"], label=f"Control neg. t1 M5 (fuga anemia): PR={fmt_es(ap_t1)}")
    ax2.axhline(prev_b, color="k", ls=":", lw=1.0, label=f"Basal <6 CPN ({fmt_es(prev_b*100, 2)} %)")
    ax2.set_title("B) Tarea B: Curvas PR — X_ent válido (22) vs. t1")
    ax2.set_xlabel("Sensibilidad (Recall)")
    ax2.set_ylabel("Valor predictivo positivo (Precisión)")
    ax2.set_ylim(0.08, 0.50)
    ax2.legend(loc="upper right", frameon=True, fontsize=7.0)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figura3_curvas_pr.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURA 4: DCA + impresión de cruce exacto ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9))
    thrs_a = np.linspace(0.08, 0.42, 137)
    crossovers_a = {}
    for code in ["M1", "M2", "M3", "M5"]:
        nb, nb_all = compute_dca(y_te_a, probs_a[code], thrs_a)
        diff = nb - nb_all
        idx_c = np.where((diff > 0.0005) & (thrs_a >= 0.10))[0]
        crossovers_a[code] = round(float(thrs_a[idx_c[0]]), 3) if len(idx_c) > 0 else None
        ax1.plot(thrs_a, nb, lw=1.9 if code in ("M2", "M3") else 1.4, color=colors[code], label=f"Comp. {labels_a[code]}")
    ax1.plot(thrs_a, nb_all, "k:", lw=1.2, label="Intervenir a todas")
    ax1.axhline(0, color="#334155", ls="-", lw=0.9, label="Intervenir a ninguna")
    ax1.set_ylim(-0.04, 0.16)
    ax1.set_title("A) Tarea A: Beneficio neto DCA (Compuesto; n = 3.120)")
    ax1.set_xlabel("Probabilidad umbral de decisión (p_t)")
    ax1.set_ylabel("Beneficio neto (Net Benefit)")
    ax1.legend(loc="upper right", frameon=True, fontsize=7.3)
    ax1.grid(alpha=0.25)
    print(f"DCA Panel A exact crossover above treat-all (nb - nb_all > 0.0005): {crossovers_a}")

    thrs_b = np.linspace(0.05, 0.25, 101)
    for code in ["M3", "M5", "M1"]:
        nb, nb_all_b = compute_dca(y_te_b, probs_bx[code], thrs_b)
        ax2.plot(thrs_b, nb, lw=1.9 if code in ("M3", "M5") else 1.4, color=colors[code], label=labels_bx[code])
    nb_t1, _ = compute_dca(y_te_b, p_b_m5_t1, thrs_b)
    ax2.plot(thrs_b, nb_t1, "--", lw=1.9, color=colors["M5_t1"], label="Control neg. t1 M5 (fuga anemia)")
    ax2.plot(thrs_b, nb_all_b, "k:", lw=1.2, label="Intervenir a todas")
    ax2.axhline(0, color="#334155", ls="-", lw=0.9, label="Intervenir a ninguna")
    ax2.set_ylim(-0.02, 0.085)
    ax2.set_title("B) Tarea B: DCA — X_ent válido (22) vs. Control neg. t1")
    ax2.set_xlabel("Probabilidad umbral de decisión (p_t)")
    ax2.set_ylabel("Beneficio neto (Net Benefit)")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.3)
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
        "anemia_gestacional_diag": "Anemia gest. diag. [fuga t1]",
        "embarazo_no_deseado": "Gestación no deseada [t1]",
        "paridad_previa": "Paridad previa",
        "area_residencia_rural": "Residencia rural",
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0))
    ta_top = list(reversed(n2["task_a_morbilidad"]["shap"]["top"][:10]))
    ax1.barh(
        [name_map.get(r["feature"], r["feature"]) for r in ta_top],
        [r["mean_abs_shap"] for r in ta_top],
        color=["#0072B2" if "DSS" in r["cat"] else "#D55E00" for r in ta_top],
    )
    legend_a = [
        Patch(facecolor="#0072B2", label="DSS / Territorial (57,0 %)"),
        Patch(facecolor="#D55E00", label="Clínico-Obstétricas (43,0 %)"),
    ]
    ax1.legend(handles=legend_a, loc="lower right", frameon=True, fontsize=7.4)
    ax1.set_title("A) Compuesto operacional (M2, 25 ent.): Top 10 asociativo |SHAP|\n(Azul = DSS 57,0 %; Naranja = Clínico-Obstétricas 43,0 %)")
    ax1.set_xlabel("Impacto medio absoluto |SHAP| en predict_proba")
    ax1.grid(axis="x", alpha=0.25)

    tb_top = list(reversed(n2["task_b_acceso_cpn"]["shap"]["top"][:10]))
    ax2.barh(
        [name_map.get(r["feature"], r["feature"]) for r in tb_top],
        [r["mean_abs_shap"] for r in tb_top],
        color=["#B91C1C" if r["feature"] == "anemia_gestacional_diag" else ("#0072B2" if "DSS" in r["cat"] else "#009E73") for r in tb_top],
    )
    legend_b = [
        Patch(facecolor="#B91C1C", label="Proxy contacto t1 (anemia gest.)"),
        Patch(facecolor="#0072B2", label="DSS / Territorial (39,6 %)"),
        Patch(facecolor="#009E73", label="Clínico-Obstétricas"),
    ]
    ax2.legend(handles=legend_b, loc="lower right", frameon=True, fontsize=7.4)
    ax2.set_title("B) Control neg. t1 en Tarea B (M5): Auditoría SHAP\n(Rojo = anemia_gestacional_diag, proxy de contacto CPN)")
    ax2.set_xlabel("Impacto medio absoluto |SHAP| en predict_proba")
    ax2.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figura5_importancia_shap.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURA 6: TERRITORIAL & DISPARIDAD SIN CONFUNSIÓN DE VOLUMEN ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.3))
    sf_m2 = n6["stratified_cluster_fairness"]["task_a"]
    sm_m2 = n6["stratified_cluster_models"]["task_a"]["M2"]
    sub_entries = [
        ("Rural", sf_m2["rural"]),
        ("Urbano", sf_m2["urban"]),
        ("Costa", sf_m2["regions"]["Costa"]),
        ("Sierra", sf_m2["regions"]["Sierra"]),
        ("Selva", sf_m2["regions"]["Selva"]),
        ("Lima", sf_m2["regions"]["Lima"]),
        ("Lengua orig.", sf_m2["lang_orig"]),
        ("Q1-Q2", sf_m2["wealth_q12"]),
    ]
    sub_labels = [f"{lbl}\n(n={s['n']:,})".replace(",", ".") for lbl, s in sub_entries]
    w_a = [s["w_auc"] for _, s in sub_entries]
    lo_a = [s["w_auc_ci95_strat"][0] for _, s in sub_entries]
    hi_a = [s["w_auc_ci95_strat"][1] for _, s in sub_entries]
    xp = np.arange(len(sub_labels))
    yerr_a = [np.array(w_a) - np.array(lo_a), np.array(hi_a) - np.array(w_a)]
    ax1.errorbar(xp, w_a, yerr=yerr_a, fmt="o", color="#0072B2", markersize=6.0, elinewidth=1.8, capsize=4, label="Compuesto — M2 (W-AUC e IC 95 %)")
    ax1.axhline(0.50, color="gray", ls="--", lw=0.9, label="Azar (0,500)")
    ax1.axhline(sm_m2["w_auc"], color="#0072B2", ls=":", lw=1.1, alpha=0.8, label=f"Global Prueba M2 (W-AUC = {fmt_es(sm_m2['w_auc'])})")
    ax1.set_xticks(xp)
    ax1.set_xticklabels(sub_labels, rotation=22, ha="right", fontsize=8.0)
    ax1.set_ylim(0.42, 0.78)
    ax1.set_ylabel("W-AUC ponderado (IC 95 %)")
    ax1.set_title("A) Discriminación por subgrupo territorial y social (Prueba n = 3.120)")
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: 100 % Nivel 10 (BPN OMS Base vs Mitig. Val + Compuesto Youden vs Exact Top-30% k=936 M2 vs M3)
    bpn_m2_base = n10["task_a_disaggregated"]["bpn_oms"]["models"]["M2"]["fairness_youden"]
    bpn_m2_mit = n10["threshold_policies_and_mitigation"]["bpn_oms"]["models"]["M2"]["mitigated_val_grid"]
    cmp_m2_y = n10["task_a_disaggregated"]["composite_operational"]["models"]["M2"]["fairness_youden"]
    cmp_m2_t30 = n10["threshold_policies_and_mitigation"]["composite_operational"]["models"]["M2"]["exact_top30_test"]
    cmp_m3_t30 = n10["threshold_policies_and_mitigation"]["composite_operational"]["models"]["M3"]["exact_top30_test"]

    cats = [
        f"BPN OMS M2\nYouden base\n(DR={fmt_es(bpn_m2_base['dr'], 2)})",
        f"BPN OMS M2\nMitig. Val\n(DR={fmt_es(bpn_m2_mit['dr'], 2)})",
        f"Compuesto M2\nYouden base\n(DR={fmt_es(cmp_m2_y['dr'], 2)})",
        f"Compuesto M2\nTop-30% exacto\n(k=936; DR={fmt_es(cmp_m2_t30['dr'], 2)})",
        f"Compuesto M3\nTop-30% exacto\n(k=936; DR={fmt_es(cmp_m3_t30['dr'], 2)})",
    ]
    rur_vals = [bpn_m2_base["tpr_rural"], bpn_m2_mit["tpr_rural"], cmp_m2_y["tpr_rural"], cmp_m2_t30["tpr_rural"], cmp_m3_t30["tpr_rural"]]
    urb_vals = [bpn_m2_base["tpr_urban"], bpn_m2_mit["tpr_urban"], cmp_m2_y["tpr_urban"], cmp_m2_t30["tpr_urban"], cmp_m3_t30["tpr_urban"]]

    x2 = np.arange(len(cats))
    w_bar = 0.36
    b1 = ax2.bar(x2 - w_bar / 2, [v * 100 for v in rur_vals], width=w_bar, color="#D55E00", label="Sensibilidad Rural (TPR %)")
    b2 = ax2.bar(x2 + w_bar / 2, [v * 100 for v in urb_vals], width=w_bar, color="#0072B2", label="Sensibilidad Urbana (TPR %)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{fmt_es(h, 1)}%", ha="center", va="bottom", fontsize=7.5)
    ax2.annotate(
        "ΔDR = +0,146\n(p < 0,001; k = 936)",
        xy=(4 - w_bar / 2, rur_vals[4] * 100 + 3.8),
        xytext=(1.95, 58.0),
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.3),
        fontsize=7.3,
        color="#047857",
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#047857", lw=0.9, alpha=0.96),
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=7.5)
    ax2.set_ylim(0, 68)
    ax2.set_ylabel("Sensibilidad — TPR (%)")
    ax2.set_title("B) Inversión BPN OMS vs. Compuesto y Top-30,0 % exacto (k = 936)")
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(FIG_DIR / "figura6_disparidad_territorial.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("[FIGURES N10 DONE] 6 figuras regeneradas a 600 DPI.")


if __name__ == "__main__":
    main()
