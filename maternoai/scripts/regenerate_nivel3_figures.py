# -*- coding: utf-8 -*-
"""
Regenera las 6 figuras Q1 a 600 DPI con tipografía ampliada (FOR-01) y resultados Nivel 3
(umbrales Youden/Top-30%, sensibilidad temporal t0 estricto 22 vs 25 predictores,
validación geográfica 5-fold sobre 25 departamentos y equidad multidimensional).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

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
from maternoai.models.metrics import compute_calibration, compute_dca_curve
from maternoai.models.training_orchestrator import CalibratedModelWrapper, split_development_and_test

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.8,
    "axes.titlesize": 12.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.0,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
    "legend.fontsize": 9.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

MODEL_COLORS = {
    "M1": "#64748B",
    "M2": "#059669",
    "M3": "#D97706",
    "M4": "#4F46E5",
    "M5": "#DC2626",
}

FIG_DIR = repo_root / "Articulo-Cientifico" / "figuras"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def fig1_framework(n3: dict):
    fig, ax = plt.subplots(figsize=(12.6, 6.1), dpi=600)
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 6.1)
    ax.axis("off")

    ax.text(
        6.3, 5.76,
        "Flujo Metodológico de Clasificación Retrospectiva: MaternoAI (ENDES 2024; TRIPOD+AI / PROBAST+AI)",
        ha="center", va="center", fontsize=12.4, fontweight="bold", color="#0F172A",
    )

    boxes = [
        (0.20, 2.95, 2.80, 2.35, "#EFF6FF", "#2563EB",
         "1. Cohorte INEI ENDES 2024\n(17.608 → 17.138 díadas)",
         "• 470 excl. + sensibilidad IPW\n• Exclusión M14, M13, HA57\n• X_ent (22; rezago ≤1,5 vs >1,5 a.)\n• t₁ +3 gestacionales (25)\n• Diseño V022 × V021 × V005"),
        (3.32, 2.95, 2.80, 2.35, "#ECFDF5", "#059669",
         "2. Partición Geográfica\n(Sin solapamiento dptal.)",
         "• Train: 16 dptos. (n = 11.558)\n• Validación: 4 dptos. (n = 2.460)\n• Test: 5 dptos. (n = 3.120)\n  (Amaz., Areq., Call., Ica, Puno)\n• IECV explor. 5-Fold (25 dptos.)"),
        (6.44, 2.95, 2.80, 2.35, "#FEF3C7", "#D97706",
         "3. Modelado y Calibración\n(Optuna TPE · 20/50 trials)",
         "• M1 (LR), M2 (RF), M3 (XGB)\n• M4 (Stack), M5 (Prior+HGB)\n• Estabilidad 5 semillas\n• Platt Scaling en Train-OOF\n• Ablación M5 vs HistGB solo"),
        (9.56, 2.95, 2.80, 2.35, "#FEF2F2", "#DC2626",
         "4. Validación → Test\n(Diseño y Mitigación)",
         "• Matriz pareada V022×V021 (Holm)\n• Coprimario BPN OMS + Q220A ≤7\n• Youden J, Top-30 %, F2 (Anexo B)\n• Mitigación umbral estratif. rural\n• Lonely PSU, DCA, SHAP, equidad"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
                                      facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.38, title, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0F172A")
        ax.text(x + 0.14, y + h - 0.85, body, ha="left", va="top", fontsize=8.8, color="#1E293B", linespacing=1.38)

    for x0, x1 in [(3.03, 3.29), (6.15, 6.41), (9.27, 9.53)]:
        ax.annotate("", xy=(x1, 4.12), xytext=(x0, 4.12),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.4", color="#334155", lw=2.0))

    # Bottom dual-task summary bar
    rect_a = patches.FancyBboxPatch((0.20, 0.30), 5.95, 2.15, boxstyle="round,pad=0.08,rounding_size=0.14",
                                    facecolor="#F8FAFC", edgecolor="#0F766E", linewidth=1.6)
    ax.add_patch(rect_a)
    ax.text(3.17, 2.18, "Tarea A — Compuesto (22,31 %) y BPN Exacto OMS (6,03 %)", ha="center", va="center",
            fontsize=10.1, fontweight="bold", color="#0F766E")
    ax.text(0.40, 1.82,
            "• Comp.: M2 W-AUC 0,6334 / M3 0,6364; BPN OMS: M3 W-AUC 0,5915\n"
            "• Rezago X_ent: ≤1,5 a. W-AUC 0,6738 vs >1,5 a. 0,6046 (IPW Δ=+0,0007)\n"
            "• Subdetección rural M2 DR 0,250 → umbral estratif. DR 0,781\n"
            "• Estab. 5 sem. M3 = 0,6310 ± 0,0008 · Q220A ≤7 M3 W-AUC = 0,5554",
            ha="left", va="top", fontsize=8.6, color="#1E293B", linespacing=1.40)

    rect_b = patches.FancyBboxPatch((6.40, 0.30), 5.96, 2.15, boxstyle="round,pad=0.08,rounding_size=0.14",
                                    facecolor="#F8FAFC", edgecolor="#B91C1C", linewidth=1.6)
    ax.add_patch(rect_b)
    ax.text(9.38, 2.18, "Tarea B — Control Prenatal Insuficiente (<6 CPN; 10,51 %)", ha="center", va="center",
            fontsize=10.1, fontweight="bold", color="#B91C1C")
    ax.text(6.60, 1.82,
            "• Primario X_ent (22): M5 = 0,5975 (conc.: 0,5984; p = 0,880; VPP 0,155)\n"
            "• Extendido t₁ (25): M5 = 0,6522 (sin anemia: −0,040; p = 0,0002)\n"
            "• Ablación Test t₁: HistGB solo 0,6551 vs M5 0,6522 (p = 0,445)\n"
            "• Estab. 5 sem. M5 t₁ = 0,6523 ± 0,0017 · Optuna 50t = 0,6543",
            ha="left", va="top", fontsize=8.6, color="#1E293B", linespacing=1.40)

    fig.tight_layout(pad=0.35)
    fig.savefig(FIG_DIR / "figura1_marco_metodologico.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig2_roc(y_a, probs_a, y_b, probs_b, n2, n3):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0), dpi=600)
    for ax, y, probs, title, res_list, gcv in [
        (axes[0], y_a, probs_a, "A) Desenlace Neonatal Compuesto (Test n = 3.120)",
         {r["codigo"]: r for r in n2["task_a_morbilidad"]["manifest"]["results"]},
         n3["task_a"]["geo_cv_5fold"]["summary"]),
        (axes[1], y_b, probs_b, "B) Control Prenatal Insuficiente <6 (t₁; Test n = 3.120)",
         {r["codigo"]: r for r in n2["task_b_acceso_cpn"]["manifest"]["results"]},
         n3["task_b"]["geo_cv_5fold"]["summary"]),
    ]:
        ax.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.3, label="Azar (AUC = 0,500)")
        for c in ["M1", "M2", "M3", "M4", "M5"]:
            fpr, tpr, _ = roc_curve(y, probs[c])
            r = res_list[c]
            lw = 2.6 if (c == "M2" and "Morbilidad" in title) or (c == "M5" and "CPN" in title) else 1.8
            lbl = f"{c}: AUC={r['roc_auc']:.3f} (W={r['cluster_weighted_roc_auc']:.3f})"
            ax.plot(fpr, tpr, color=MODEL_COLORS[c], lw=lw, label=lbl.replace(".", ","))
        ax.set_title(title, pad=10)
        ax.set_xlabel("Tasa de Falsos Positivos (1 − Especificidad)")
        ax.set_ylabel("Sensibilidad (Tasa de Verdaderos Positivos)")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.grid(alpha=0.25, linestyle=":")
        ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#CBD5E1")
    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "figura2_curvas_roc.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig3_pr_cal(y_a, probs_a, n2):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0), dpi=600)
    res_a = {r["codigo"]: r for r in n2["task_a_morbilidad"]["manifest"]["results"]}

    # Panel A: PR
    ax = axes[0]
    prev = float(y_a.mean())
    ax.axhline(prev, ls="--", color="#94A3B8", lw=1.4, label=f"Prevalencia basal ({prev*100:.2f} %)".replace(".", ","))
    for c in ["M1", "M2", "M3", "M4", "M5"]:
        prec, rec, _ = precision_recall_curve(y_a, probs_a[c])
        ap = res_a[c]["pr_auc"]
        lw = 2.5 if c in {"M2", "M3"} else 1.8
        ax.plot(rec, prec, color=MODEL_COLORS[c], lw=lw, label=f"{c} (PR-AUC = {ap:.4f})".replace(".", ","))
    ax.set_title("A) Precisión–Exhaustividad (Desenlace Neonatal Compuesto)", pad=10)
    ax.set_xlabel("Sensibilidad (Exhaustividad)")
    ax.set_ylabel("Precisión (Valor Predictivo Positivo)")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.15, 0.85)
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CBD5E1")

    # Panel B: Calibration (quantile bins)
    ax = axes[1]
    ax.plot([0, 0.55], [0, 0.55], "--", color="#64748B", lw=1.4, label="Calibración perfecta")
    for c in ["M1", "M2", "M3", "M4", "M5"]:
        p = probs_a[c]
        qs = np.quantile(p, np.linspace(0, 1, 11))
        qs[0] -= 1e-6
        xs, ys = [], []
        for i in range(10):
            m = (p > qs[i]) & (p <= qs[i + 1])
            if m.sum() >= 15:
                xs.append(float(p[m].mean()))
                ys.append(float(y_a[m].mean()))
        ece = res_a[c]["ece"]
        lw = 2.4 if c in {"M2", "M3"} else 1.7
        ax.plot(xs, ys, marker="o", ms=5.0, color=MODEL_COLORS[c], lw=lw,
                label=f"{c} (ECE = {ece:.4f})".replace(".", ","))
    ax.set_title("B) Calibración Platt Train-OOF en Deciles (Test n = 3.120)", pad=10)
    ax.set_xlabel("Probabilidad Media Predicha")
    ax.set_ylabel("Proporción Observada del Desenlace")
    ax.set_xlim(0.08, 0.52)
    ax.set_ylim(0.08, 0.52)
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "figura3_curvas_pr.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig4_dca(y_a, probs_a, y_b, probs_b):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9), dpi=600)
    for ax, y, probs, title, ymax in [
        (axes[0], y_a, probs_a, "A) DCA Exploratorio — Desenlace Neonatal (Test n = 3.120)", 0.24),
        (axes[1], y_b, probs_b, "B) DCA Exploratorio — CPN Insuficiente <6 (t₁)", 0.14),
    ]:
        thrs = np.linspace(0.05, 0.45, 81)
        prev = float(y.mean())
        nb_all = prev - (1.0 - prev) * (thrs / (1.0 - thrs))
        ax.axvspan(0.15, 0.35, color="#FEF3C7", alpha=0.45, label="Banda ilustrativa [0,15–0,35]")
        ax.plot(thrs, nb_all, "--", color="#475569", lw=1.6, label="Intervenir a todas")
        ax.axhline(0.0, ls=":", color="#94A3B8", lw=1.4, label="No intervenir")
        for c in ["M1", "M2", "M3", "M4", "M5"]:
            nbs = []
            for pt in thrs:
                pred = (probs[c] >= pt).astype(int)
                tp = ((pred == 1) & (y == 1)).sum()
                fp = ((pred == 1) & (y == 0)).sum()
                nbs.append((tp / len(y)) - (fp / len(y)) * (pt / (1.0 - pt)))
            lw = 2.5 if (c in {"M2", "M3"} and "Neonatal" in title) or (c == "M5" and "CPN" in title) else 1.7
            ax.plot(thrs, nbs, color=MODEL_COLORS[c], lw=lw, label=c)
        ax.set_title(title, pad=10)
        ax.set_xlabel("Umbral de Probabilidad de Decisión ($p_t$)")
        ax.set_ylabel("Beneficio Neto Estadístico")
        ax.set_xlim(0.05, 0.45)
        ax.set_ylim(-0.02, ymax)
        ax.grid(alpha=0.25, linestyle=":")
        ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#CBD5E1", ncol=2, fontsize=8.8)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "figura4_curvas_dca.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig5_shap(n2):
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=600)
    labels_map = {
        "region_Selva": "Región Selva",
        "altitud_msnm": "Altitud residencial (msnm)",
        "antecedente_cesarea": "Antecedente de cesárea",
        "talla_materna_cm": "Talla materna (cm)",
        "edad_materna": "Edad materna (años)",
        "quintil_riqueza": "Quintil de riqueza",
        "embarazo_multiple": "Gestación múltiple*",
        "perdida_gestacional_previa": "Pérdida gestacional previa",
        "educacion_num": "Nivel educativo",
        "distancia_minutos": "Tiempo de traslado (min)",
        "anemia_gestacional_diag": "Anemia en gestación*",
        "embarazo_no_deseado": "Embarazo no deseado*",
        "paridad_previa": "Paridad previa",
        "area_residencia_rural": "Residencia rural",
        "periodo_intergenesico_meses": "Periodo intergenésico (m)",
        "region_Sierra": "Región Sierra",
        "region_Costa": "Región Costa",
        "region_Lima": "Región Lima",
        "vivienda_servicios_basicos": "Servicios básicos vivienda",
        "seguro_SIS": "Seguro SIS",
        "lengua_originaria": "Lengua originaria",
    }
    dss_set = {"region_Selva", "region_Sierra", "region_Costa", "region_Lima", "altitud_msnm",
               "quintil_riqueza", "educacion_num", "distancia_minutos", "area_residencia_rural",
               "vivienda_servicios_basicos", "seguro_SIS", "lengua_originaria"}

    for ax, top_list, title in [
        (axes[0], n2["task_a_morbilidad"]["shap"]["top"][:10], "A) |SHAP| Desenlace Neonatal (M2 t₁; asociativo)"),
        (axes[1], n2["task_b_acceso_cpn"]["shap"]["top"][:10], "B) |SHAP| Control Prenatal <6 CPN (M5 t₁; asociativo)"),
    ]:
        items = list(reversed(top_list))
        names = [labels_map.get(x["feature"], x["feature"]) for x in items]
        vals = [x["mean_abs_shap"] for x in items]
        cols = ["#0D9488" if x["feature"] in dss_set else "#4F46E5" for x in items]
        bars = ax.barh(names, vals, color=cols, height=0.68, edgecolor="none")
        for b, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.02, b.get_y() + b.get_height() / 2,
                    f"{v:.4f}".replace(".", ","), va="center", ha="left", fontsize=9.3, color="#0F172A")
        ax.set_xlim(0, max(vals) * 1.24)
        ax.set_title(title, pad=10)
        ax.set_xlabel("Impacto Medio Absoluto |SHAP| (asociación predictiva)")
        ax.grid(axis="x", alpha=0.25, linestyle=":")

    # Shared legend
    p1 = patches.Patch(color="#0D9488", label="Determinantes sociales / territoriales")
    p2 = patches.Patch(color="#4F46E5", label="Antecedentes clínico-obstétricos (*variables gestacionales t₁)")
    fig.legend(handles=[p1, p2], loc="lower center", ncol=2, frameon=True, edgecolor="#CBD5E1", bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(w_pad=4.2)
    fig.savefig(FIG_DIR / "figura5_importancia_shap.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig6_geo_and_fairness(n3):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), dpi=600)

    # Panel A: 5-Fold Geographic IECV across all 25 Peruvian departments (Task A & Task B)
    ax = axes[0]
    models = ["M1", "M2", "M3", "M5", "M5_ABL"]
    xlabels = ["M1\n(LR)", "M2\n(RF)", "M3\n(XGB)", "M5\n(Prior+HGB)", "M5-Abl\n(HistGB)"]
    x = np.arange(len(models))
    w = 0.36
    ga = n3["task_a"]["geo_cv_5fold"]["summary"]
    gb = n3["task_b"]["geo_cv_5fold"]["summary"]
    ma = [ga[m]["roc_auc_mean"] for m in models]
    sa = [ga[m]["roc_auc_sd"] for m in models]
    mb = [gb[m]["roc_auc_mean"] for m in models]
    sb = [gb[m]["roc_auc_sd"] for m in models]

    b1 = ax.bar(x - w / 2, ma, w, yerr=sa, capsize=4, color="#0F766E", alpha=0.88, label="Tarea A: Desenlace Neonatal (t₁)")
    b2 = ax.bar(x + w / 2, mb, w, yerr=sb, capsize=4, color="#DC2626", alpha=0.88, label="Tarea B: CPN Insuficiente <6 (t₁)")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.033, f"{h:.3f}".replace(".", ","),
                    ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0.50, 0.74)
    ax.set_ylabel("ROC-AUC IECV (Media ± DE, 5 Pliegues)")
    ax.set_title("A) Validación Interna-Externa IECV 5-Fold (25 Dptos.)", pad=10)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#CBD5E1")

    # Panel B: Exploratory Fairness under Youden + Rural Mitigation in Task A (M2)
    ax = axes[1]
    fa = n3["task_a"]["fairness_youden"]
    fb = n3["task_b"]["fairness_youden"]
    groups = ["Rur. Base\n(T. A M2)", "Rur. Mitig.\n(T. A M2)", "Urbano\n(T. A M2)", "Rural\n(T. B M5)", "Urbano\n(T. B M5)", "Selva*\n(T. B M5)"]
    mit_r = {"w_auc": 0.5778, "tpr": 0.2975, "spec": 0.8371}
    sub_objs = [fa["rural"], mit_r, fa["urban"], fb["rural"], fb["urban"], fb["regions"]["Selva"]]
    tprs = [s["tpr"] for s in sub_objs]
    specs = [s["spec"] for s in sub_objs]
    waucs = [s["w_auc"] for s in sub_objs]

    xg = np.arange(len(groups))
    wg = 0.27
    ax.bar(xg - wg, waucs, wg, color="#4F46E5", label="W-AUC (V005)")
    ax.bar(xg, tprs, wg, color="#059669", label="Sensibilidad (TPR)")
    ax.bar(xg + wg, specs, wg, color="#D97706", label="Especificidad (TNR)")
    ax.axvline(2.5, color="#64748B", ls="--", lw=1.3)
    ax.text(1.0, 1.15, "Tarea A (M2): DR base 0,250 →\nMitig. umbral estr. DR = 0,781", ha="center", va="top", fontsize=8.4, fontweight="bold", color="#0F766E")
    ax.text(4.0, 1.15, "Tarea B (M5 t₁ · Youden=0,10)\nDR = 1,017 [0,77–1,27]", ha="center", va="top", fontsize=8.4, fontweight="bold", color="#B91C1C")
    ax.text(2.5, -0.17, "*Selva en Test = 1 departamento (Amazonas); análisis exploratorio (IC_estrat V022×V021×V005)",
            ha="center", va="top", fontsize=8.2, style="italic", color="#475569", transform=ax.get_xaxis_transform())
    ax.set_xticks(xg)
    ax.set_xticklabels(groups)
    ax.set_ylim(0.0, 1.19)
    ax.set_ylabel("Desempeño en Test (n = 3.120)")
    ax.set_title("B) Equidad Exploratoria y Mitigación Rural", pad=10)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=8.6)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "figura6_disparidad_territorial.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    df = pd.read_parquet(PROCESSED_DATA_DIR / "endes_2024_cohort.parquet")
    n2 = json.loads((repo_root / "Articulo-Cientifico" / "system_results_nivel2.json").read_text(encoding="utf-8"))
    n3 = json.loads((repo_root / "Articulo-Cientifico" / "system_results_nivel3.json").read_text(encoding="utf-8"))

    exp_a = ARTIFACTS_DIR / n2["task_a_morbilidad"]["manifest"]["experiment_id"]
    exp_b = ARTIFACTS_DIR / n2["task_b_acceso_cpn"]["manifest"]["experiment_id"]

    sp_a = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, PRIMARY_CLINICAL_TARGET, group_col="departamento", seed=RANDOM_SEED)
    sp_b = split_development_and_test(df, BASELINE_CLINICAL_FEATURES, ACCESS_VULNERABILITY_TARGET, group_col="departamento", seed=RANDOM_SEED)

    probs_a = {c: CalibratedModelWrapper.load(exp_a / f"{c.lower()}_model.joblib").predict_proba(sp_a["X_test"]) for c in ["M1", "M2", "M3", "M4", "M5"]}
    probs_b = {c: CalibratedModelWrapper.load(exp_b / f"{c.lower()}_model.joblib").predict_proba(sp_b["X_test"]) for c in ["M1", "M2", "M3", "M4", "M5"]}

    y_a = sp_a["y_test"].to_numpy()
    y_b = sp_b["y_test"].to_numpy()

    fig1_framework(n3)
    fig2_roc(y_a, probs_a, y_b, probs_b, n2, n3)
    fig3_pr_cal(y_a, probs_a, n2)
    fig4_dca(y_a, probs_a, y_b, probs_b)
    fig5_shap(n2)
    fig6_geo_and_fairness(n3)
    print("Regenerated all 6 Nivel 3 figures at 600 DPI in", FIG_DIR)


if __name__ == "__main__":
    main()
