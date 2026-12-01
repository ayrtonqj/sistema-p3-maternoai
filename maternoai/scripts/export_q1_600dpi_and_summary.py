"""
Exporta todos los resultados numéricos reales del sistema MaternoAI ejecutado
y genera las 6 figuras científicas en calidad HD 600 DPI en Articulo-Cientifico/figuras/.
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
from PIL import Image
from scipy import stats
from sklearn.metrics import precision_recall_curve, roc_curve

current_dir = Path(__file__).resolve().parent
maternoai_root = current_dir.parent
repo_root = maternoai_root.parent
src_dir = maternoai_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from maternoai.config import ARTIFACTS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, TARGET_COLUMN
from maternoai.etl.preprocessing import get_leakage_free_features
from maternoai.models.base import BaseModel
from maternoai.models.calibrator import compute_calibration_diagnostics
from maternoai.models.fairness import evaluate_fairness_rural_urban
from maternoai.models.metrics import compute_calibration, compute_dca_curve
from maternoai.models.stats_tests import delong_roc_test, mcnemar_test, wilcoxon_error_test
from maternoai.models.training_orchestrator import list_recorded_experiments, split_development_and_test
from maternoai.xai.shap_explainer import MaternoShapExplainer

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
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

MODEL_LABELS = {
    "M1": "M1: Regresión Logística",
    "M2": "M2: Random Forest",
    "M3": "M3: XGBoost (Campeón)",
    "M4": "M4: Stacking (RF+XGB+LR)",
    "M5": "M5: BayesNet OOF + HistGB",
}


def compute_baseline_table(df: pd.DataFrame) -> list[dict]:
    """Calcula Tabla 1: características basales estratificadas por riesgo_compuesto."""
    pos = df[df[TARGET_COLUMN] == 1]
    neg = df[df[TARGET_COLUMN] == 0]
    rows = []

    cont_vars = [
        ("Edad materna (años), media ± DE", "edad_materna"),
        ("Altitud residencial (msnm), mediana [RIC]", "altitud_msnm"),
        ("Paridad previa (partos), media ± DE", "paridad_previa"),
        ("Controles prenatales (N°), media ± DE", "numero_controles_total"),
        ("Semana de primer control, media ± DE", "semana_primer_control"),
        ("Tiempo de traslado (min), mediana [RIC]", "distancia_minutos"),
    ]
    for label, col in cont_vars:
        if "mediana" in label:
            all_s = f"{df[col].median():.1f} [{df[col].quantile(0.25):.1f}–{df[col].quantile(0.75):.1f}]"
            pos_s = f"{pos[col].median():.1f} [{pos[col].quantile(0.25):.1f}–{pos[col].quantile(0.75):.1f}]"
            neg_s = f"{neg[col].median():.1f} [{neg[col].quantile(0.25):.1f}–{neg[col].quantile(0.75):.1f}]"
            _, p_val = stats.mannwhitneyu(pos[col], neg[col], alternative="two-sided")
        else:
            all_s = f"{df[col].mean():.2f} ± {df[col].std():.2f}"
            pos_s = f"{pos[col].mean():.2f} ± {pos[col].std():.2f}"
            neg_s = f"{neg[col].mean():.2f} ± {neg[col].std():.2f}"
            _, p_val = stats.ttest_ind(pos[col], neg[col], equal_var=False)
        rows.append({
            "variable": label,
            "total": all_s,
            "vulnerable": pos_s,
            "no_vulnerable": neg_s,
            "p_value": "< 0,001" if p_val < 0.001 else f"{p_val:.3f}".replace(".", ","),
        })

    bin_vars = [
        ("Área de residencia rural, n (%)", "area_residencia_rural", lambda s: s == 1),
        ("Quintil de riqueza inferior (Q1–Q2), n (%)", "quintil_riqueza", lambda s: s <= 2),
        ("Lengua materna originaria, n (%)", "lengua_originaria", lambda s: s == 1),
        ("Sin servicios básicos en vivienda, n (%)", "vivienda_servicios_basicos", lambda s: s == 0),
        ("Anemia gestacional (leve/moderada/severa), n (%)", "anemia_gestacional", lambda s: s >= 1),
        ("Inicio prenatal tardío (>14 sem), n (%)", "inicio_tardio", lambda s: s == 1),
        ("Control prenatal inadecuado (<6 CPN), n (%)", "control_inadecuado", lambda s: s == 1),
        ("Periodo intergenésico corto (<24 m), n (%)", "periodo_intergenesico_corto", lambda s: s == 1),
        ("Antecedente de cesárea previa, n (%)", "antecedente_cesarea", lambda s: s == 1),
        ("Bajo peso al nacer (<2500 g), n (%)", "bajo_peso_nacer", lambda s: s == 1),
        ("Parto pretérmino (<37 sem), n (%)", "parto_pretermino", lambda s: s == 1),
    ]
    for label, col, pred in bin_vars:
        m_all = pred(df[col])
        m_pos = pred(pos[col])
        m_neg = pred(neg[col])
        ct = np.array([[int(m_pos.sum()), int((~m_pos).sum())], [int(m_neg.sum()), int((~m_neg).sum())]])
        _, p_val, _, _ = stats.chi2_contingency(ct)
        rows.append({
            "variable": label,
            "total": f"{int(m_all.sum()):,} ({m_all.mean()*100:.1f}%)".replace(",", "."),
            "vulnerable": f"{int(m_pos.sum()):,} ({m_pos.mean()*100:.1f}%)".replace(",", "."),
            "no_vulnerable": f"{int(m_neg.sum()):,} ({m_neg.mean()*100:.1f}%)".replace(",", "."),
            "p_value": "< 0,001" if p_val < 0.001 else f"{p_val:.3f}".replace(".", ","),
        })
    return rows


def generate_fig1_architecture(out_path: Path, n_total: int, n_train: int, n_val: int, n_test: int):
    fig, ax = plt.subplots(figsize=(12.4, 5.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc="#F8FAFC", ec="#1E3A8A", title_c="#0F172A"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=1.4
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=8.1, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h / 2 - 1.5, body, ha="center", va="center", fontsize=7.5, color="#334155", linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#1E3A8A", lw=1.4))

    ax.text(
        50, 59.5,
        "Arquitectura Metodológica y Despliegue Computacional MaternoAI (INV-03 / TRIPOD+AI)",
        ha="center", va="center", fontsize=12, fontweight="bold", color="#0F2C59"
    )

    draw_box(
        2, 39, 21, 16, "1. Cohorte y Control Anti-Fuga",
        f"N = {n_total:,} díadas (24 vars)\nDSS + Clínico-Obstétricas\nExclusión automática de fuga\n(OMS GHO solo contexto)",
        fc="#EFF6FF", ec="#2563EB"
    )
    draw_box(
        27, 39, 21, 16, "2. Partición por Grupos",
        f"StratifiedGroupKFold (depto.)\nTrain: {n_train:,} | Val: {n_val:,}\nTest independiente: {n_test:,}\nColumnTransformer por pliegue",
        fc="#F0FDF4", ec="#16A34A"
    )
    draw_box(
        52, 39, 22, 16, "3. Optimización Optuna TPE",
        "M1: LogReg | M2: Random Forest\nM3: XGBoost (Early Stop)\nM4: Stacking (RF+XGB+LR)\nM5: BayesNet OOF + HistGB",
        fc="#FEF3C7", ec="#D97706"
    )
    draw_box(
        78, 39, 20, 16, "4. Calibración y Umbral",
        "Regresión Isotónica en Val.\nUmbral clínico (Youden/F2)\nECE, Slope e Intercepto\nBrier Score y DCA",
        fc="#FDF2F8", ec="#DB2777"
    )

    arrow(23.5, 47, 26.5, 47)
    arrow(48.5, 47, 51.5, 47)
    arrow(74.5, 47, 77.5, 47)

    # Fila inferior: Evaluación, XAI y Despliegue Streamlit + DB
    draw_box(
        4, 14, 28, 17, "5. Inferencia Estadística y Equidad",
        "Test Independiente (evaluación única)\nBootstrap B=1000 (IC 95%)\nDeLong, McNemar, Wilcoxon\nFairness Rural/Urbano y Macro-Región",
        fc="#F8FAFC", ec="#475569"
    )
    draw_box(
        36, 14, 28, 17, "6. Explicabilidad XAI (SHAP)",
        "MaternoShapExplainer alineado a Pipeline\nAtribución Global |SHAP| (DSS vs Clínico)\nExplicación Local por gestante\nAuditoría de paridad territorial",
        fc="#EEF2FF", ec="#4F46E5"
    )
    draw_box(
        68, 14, 29, 17, "7. Despliegue Streamlit + BD (9 Tablas)",
        "App Web: Módulos 01–09 (inc. Studio IA)\nArtefactos .joblib + manifest.json (SHA-256)\nSQLite/PostgreSQL: experimentos,\nmodelos, metricas y auditoria",
        fc="#ECFEFF", ec="#0891B2"
    )

    arrow(88, 38.5, 88, 32)
    arrow(67.5, 22.5, 64.5, 22.5)
    arrow(35.5, 22.5, 32.5, 22.5)

    ax.text(
        50, 4.5,
        "Nota ética y metodológica: los indicadores agregados de la OMS GHO contextualizan el tablero 01 sin integrarse al vector individual; "
        "la herramienta apoya vigilancia poblacional y no reemplaza el diagnóstico clínico.",
        ha="center", va="center", fontsize=8, style="italic", color="#475569"
    )

    fig.savefig(out_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_fig2_roc(out_path: Path, y_test: np.ndarray, probs_map: dict[str, np.ndarray], ci_map: dict[str, str]):
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    for code in ["M1", "M2", "M3", "M4", "M5"]:
        fpr, tpr, _ = roc_curve(y_test, probs_map[code])
        auc_v = np.trapezoid(tpr, fpr)
        lw = 2.6 if code in {"M3", "M5"} else 1.8
        ax.plot(fpr, tpr, color=MODEL_COLORS[code], lw=lw, label=f"{MODEL_LABELS[code]} (AUC={auc_v:.4f}; IC95% {ci_map[code]})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", lw=1.2, label="Referencia aleatoria (AUC=0.5000)")
    ax.set_xlabel("1 - Especificidad (Tasa de Falsos Positivos)")
    ax.set_ylabel("Sensibilidad (Tasa de Verdaderos Positivos)")
    ax.set_title(f"Curvas ROC Comparativas en Conjunto Test Independiente (n = {len(y_test):,})")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)
    fig.savefig(out_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_fig3_pr_and_cal(out_path: Path, y_test: np.ndarray, probs_map: dict[str, np.ndarray], metrics_df: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.0))
    prevalence = float(y_test.mean())

    for code in ["M1", "M2", "M3", "M4", "M5"]:
        prec, rec, _ = precision_recall_curve(y_test, probs_map[code])
        row = metrics_df[metrics_df["codigo"] == code].iloc[0]
        ax1.plot(rec, prec, color=MODEL_COLORS[code], lw=2.2 if code in {"M3", "M5"} else 1.7, label=f"{code} (PR-AUC={row['pr_auc']:.4f})")
    ax1.axhline(prevalence, linestyle="--", color="#94A3B8", lw=1.2, label=f"Prevalencia basal ({prevalence*100:.2f}%)")
    ax1.set_xlabel("Sensibilidad (Recall)")
    ax1.set_ylabel("Precisión (Valor Predictivo Positivo)")
    ax1.set_title("A. Curvas Precisión-Exhaustividad (PR-AUC)")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.grid(alpha=0.25, linestyle=":")
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    ax2.plot([0, 1], [0, 1], linestyle="--", color="#64748B", lw=1.2, label="Calibración perfecta")
    for code in ["M1", "M2", "M3", "M4", "M5"]:
        pt, pp = compute_calibration(y_test, probs_map[code], n_bins=10)
        row = metrics_df[metrics_df["codigo"] == code].iloc[0]
        ax2.plot(pp, pt, marker="o", markersize=4.5, color=MODEL_COLORS[code], lw=1.8, label=f"{code} (Brier={row['brier_score']:.4f}, ECE={row['ece']:.4f})")
    ax2.set_xlabel("Probabilidad Predicha Media (deciles)")
    ax2.set_ylabel("Fracción Observada de Eventos")
    ax2.set_title("B. Curvas de Calibración Post-Hoc (Isotónica)")
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.0)
    ax2.grid(alpha=0.25, linestyle=":")
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_fig4_dca(out_path: Path, y_test: np.ndarray, probs_map: dict[str, np.ndarray]):
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    thresholds = np.linspace(0.05, 0.50, 46)
    _, _, nb_all = compute_dca_curve(y_test, probs_map["M1"], thresholds)
    ax.plot(thresholds, nb_all, linestyle=":", color="#64748B", lw=1.6, label="Tratar a todas")
    ax.plot(thresholds, np.zeros_like(thresholds), linestyle="--", color="#0F172A", lw=1.3, label="Tratar a ninguna")

    max_nb = float(np.max(nb_all))
    for code in ["M1", "M2", "M3", "M4", "M5"]:
        _, nb_mod, _ = compute_dca_curve(y_test, probs_map[code], thresholds)
        max_nb = max(max_nb, float(np.max(nb_mod)))
        ax.plot(thresholds, nb_mod, color=MODEL_COLORS[code], lw=2.4 if code in {"M3", "M5"} else 1.7, label=f"{MODEL_LABELS[code]}")

    ax.set_xlim(0.05, 0.50)
    ax.set_ylim(-0.02, max(0.18, max_nb * 1.12))
    ax.set_xlabel("Umbral de Probabilidad de Decisión Clínica ($p_t$)")
    ax.set_ylabel("Beneficio Neto Clínico (Net Benefit)")
    ax.set_title("Análisis de Curvas de Decisión Clínica (DCA) en Test Independiente")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)
    fig.savefig(out_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_fig5_shap(out_path: Path, X_sample: pd.DataFrame, m3_model: BaseModel) -> dict:
    explainer = MaternoShapExplainer(m3_model, X_sample.sample(200, random_state=RANDOM_SEED))
    imp_df = explainer.explain_global(X_sample.sample(250, random_state=RANDOM_SEED))

    social_access_vars = {
        "area_residencia_rural", "quintil_riqueza", "educacion_num", "lengua_originaria",
        "vivienda_servicios_basicos", "distancia_minutos", "numero_controles_total",
        "semana_primer_control", "inicio_tardio", "altitud_msnm",
        "region_Costa", "region_Sierra", "region_Selva", "region_Lima",
        "seguro_SIS", "seguro_EsSalud", "seguro_Privado", "seguro_Ninguno",
    }
    imp_df["categoria"] = imp_df["feature"].apply(
        lambda f: "Determinante Social / Acceso" if f in social_access_vars else "Clínico-Obstétrica"
    )
    total_shap = float(imp_df["mean_abs_shap"].sum())
    dss_share = float(imp_df[imp_df["categoria"] == "Determinante Social / Acceso"]["mean_abs_shap"].sum() / max(total_shap, 1e-9) * 100.0)

    top12 = imp_df.head(12).iloc[::-1]
    colors = ["#2563EB" if c == "Determinante Social / Acceso" else "#DC2626" for c in top12["categoria"]]

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    bars = ax.barh(top12["feature"], top12["mean_abs_shap"], color=colors, edgecolor="#1E293B", linewidth=0.5)
    for b, val in zip(bars, top12["mean_abs_shap"]):
        ax.text(val + 0.0008, b.get_y() + b.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.2, color="#1E293B")

    p1 = patches.Patch(color="#2563EB", label=f"Determinantes Sociales y Acceso ({dss_share:.1f}% del |SHAP| total)")
    p2 = patches.Patch(color="#DC2626", label=f"Factores Clínico-Obstétricos ({100 - dss_share:.1f}% del |SHAP| total)")
    ax.legend(handles=[p1, p2], loc="lower right", fontsize=8.5, frameon=True)
    ax.set_xlabel("Importancia Media Global |SHAP| (impacto en probabilidad calibrada)")
    ax.set_title("Atribución Explicativa Global (SHAP) del Modelo Campeón (M3 XGBoost)")
    ax.set_xlim(0, top12["mean_abs_shap"].max() * 1.18)
    ax.grid(axis="x", alpha=0.25, linestyle=":")
    fig.savefig(out_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "dss_share_pct": round(dss_share, 2),
        "bio_share_pct": round(100.0 - dss_share, 2),
        "top_features": imp_df.head(12).to_dict("records"),
    }


def generate_fig6_territorial(out_path: Path, df_full: pd.DataFrame, reg_fair_df: pd.DataFrame):
    df_depto = (
        df_full.groupby("departamento", observed=False)
        .agg(
            region_natural=("region_natural", lambda s: s.mode().iloc[0]),
            pct_riesgo=("riesgo_compuesto", lambda s: s.mean() * 100.0),
        )
        .reset_index()
        .sort_values("pct_riesgo", ascending=True)
    )
    reg_colors = {"Sierra": "#DC2626", "Selva": "#D97706", "Costa": "#2563EB", "Lima": "#10B981"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    bar_c = [reg_colors.get(r, "#64748B") for r in df_depto["region_natural"]]
    ax1.barh(df_depto["departamento"], df_depto["pct_riesgo"], color=bar_c, height=0.72)
    ax1.set_xlabel("Prevalencia de Vulnerabilidad Compuesta (%)")
    ax1.set_title(f"A. Gradiente Departamental de Vulnerabilidad (N = {len(df_full):,})".replace(",", "."))
    ax1.grid(axis="x", alpha=0.25, linestyle=":")
    handles = [patches.Patch(color=c, label=reg) for reg, c in reg_colors.items()]
    ax1.legend(handles=handles, title="Macro-Región", loc="lower right", fontsize=8.0)

    x = np.arange(len(reg_fair_df))
    w = 0.36
    ax2.bar(x - w / 2, reg_fair_df["roc_auc"], width=w, color="#1E40AF", label="ROC-AUC (Test)")
    ax2.bar(x + w / 2, reg_fair_df["sensibilidad"], width=w, color="#0D9488", label="Sensibilidad (umbral operativo)")
    for i, row in reg_fair_df.iterrows():
        ax2.text(i - w / 2, row["roc_auc"] + 0.015, f"{row['roc_auc']:.3f}", ha="center", fontsize=8.0)
        ax2.text(i + w / 2, row["sensibilidad"] + 0.015, f"{row['sensibilidad']:.3f}", ha="center", fontsize=8.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(reg_fair_df["region"])
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel("Puntuación de Desempeño")
    ax2.set_title("B. Desempeño Macro-Regional (Evaluación de Equidad)")
    ax2.grid(axis="y", alpha=0.25, linestyle=":")
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    fig_dir = repo_root / "Articulo-Cientifico" / "figuras"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(PROCESSED_DATA_DIR / "train.parquet")
    manifests = list_recorded_experiments()
    latest_manifest = manifests[0]

    valid_features, _ = get_leakage_free_features(list(df.columns), TARGET_COLUMN)
    splits = split_development_and_test(df, valid_features, TARGET_COLUMN, group_col="departamento", seed=RANDOM_SEED)
    X_test = splits["X_test"]
    y_test = splits["y_test"].to_numpy()
    df_test = splits["df_test"]

    probs_map = {}
    preds_map = {}
    thresholds_map = {}
    models_map = {}
    for code in ["M1", "M2", "M3", "M4", "M5"]:
        mod = BaseModel.load(ARTIFACTS_DIR / f"{code.lower()}_model.joblib")
        models_map[code] = mod
        probs_map[code] = mod.predict_proba(X_test)
        preds_map[code] = mod.predict(X_test)
        thresholds_map[code] = float(getattr(mod, "threshold", 0.50))

    metrics_df = pd.DataFrame(latest_manifest["results"])
    ci_map = {r["codigo"]: r["roc_auc_ci95"] for r in latest_manifest["results"]}

    # Tabla 1: Basales
    table1 = compute_baseline_table(df)

    # Tabla 4: Comparaciones pareadas contra M3 (campeón) y M1 (basal) + calibración
    table4 = []
    for r in latest_manifest["results"]:
        c = r["codigo"]
        cal_d = compute_calibration_diagnostics(y_test, probs_map[c])
        if c == "M1":
            p_del_m1, p_mcn_m1, p_wil_m1 = 1.0, 1.0, 1.0
        else:
            _, _, p_del_m1 = delong_roc_test(y_test, probs_map[c], probs_map["M1"])
            _, p_mcn_m1 = mcnemar_test(y_test, preds_map[c], preds_map["M1"])
            _, p_wil_m1 = wilcoxon_error_test(y_test, probs_map[c], probs_map["M1"])
        table4.append({
            "codigo": c,
            "brier_score": cal_d["brier_score"],
            "ece": cal_d["ece"],
            "calibration_slope": cal_d["calibration_slope"],
            "calibration_intercept": cal_d["calibration_intercept"],
            "delong_vs_m1_p": round(p_del_m1, 4),
            "mcnemar_vs_m1_p": round(p_mcn_m1, 4),
            "wilcoxon_vs_m1_p": round(p_wil_m1, 4),
        })

    # Tabla 5: Equidad territorial con umbral global vs umbral estratificado por rural/urbano
    is_rural = X_test["area_residencia_rural"].to_numpy()
    fair_global = evaluate_fairness_rural_urban(y_test, probs_map["M3"], is_rural, threshold=thresholds_map["M3"])

    # Evaluar también umbral estratificado (calibración de equidad por ámbito rural/urbano en validación)
    val_rural = splits["X_val"]["area_residencia_rural"].to_numpy()
    y_val = splits["y_val"].to_numpy()
    p_val_m3 = models_map["M3"].predict_proba(splits["X_val"])
    from sklearn.metrics import recall_score
    # Buscar umbral por estrato que iguale TPR ~ 0.80 en ambos ámbitos
    thr_r = float(np.quantile(p_val_m3[(val_rural == 1) & (y_val == 1)], 0.20))
    thr_u = float(np.quantile(p_val_m3[(val_rural == 0) & (y_val == 1)], 0.20))
    tpr_r_strat = float(recall_score(y_test[is_rural == 1], (probs_map["M3"][is_rural == 1] >= thr_r).astype(int)))
    tpr_u_strat = float(recall_score(y_test[is_rural == 0], (probs_map["M3"][is_rural == 0] >= thr_u).astype(int)))
    disp_strat = float(tpr_r_strat / max(tpr_u_strat, 1e-6))

    # Regional fairness con umbral operativo de M3
    reg_rows = []
    for reg in ["Costa", "Sierra", "Selva", "Lima"]:
        mask = df_test["region_natural"].to_numpy() == reg
        if mask.sum() > 0 and len(np.unique(y_test[mask])) == 2:
            from sklearn.metrics import brier_score_loss, roc_auc_score
            yt_r = y_test[mask]
            yp_r = probs_map["M3"][mask]
            reg_rows.append({
                "region": reg,
                "n_muestras": int(mask.sum()),
                "prevalencia": round(float(yt_r.mean() * 100.0), 2),
                "roc_auc": round(float(roc_auc_score(yt_r, yp_r)), 4),
                "brier_score": round(float(brier_score_loss(yt_r, yp_r)), 4),
                "sensibilidad": round(float(recall_score(yt_r, (yp_r >= thresholds_map["M3"]).astype(int))), 4),
            })
    reg_fair_df = pd.DataFrame(reg_rows)

    # Generar las 6 figuras HD 600 DPI
    generate_fig1_architecture(
        fig_dir / "figura1_marco_metodologico.png",
        latest_manifest["n_rows"], latest_manifest["n_train"], latest_manifest["n_val"], latest_manifest["n_test"]
    )
    generate_fig2_roc(fig_dir / "figura2_curvas_roc.png", y_test, probs_map, ci_map)
    generate_fig3_pr_and_cal(fig_dir / "figura3_curvas_pr.png", y_test, probs_map, metrics_df)
    generate_fig4_dca(fig_dir / "figura4_curvas_dca.png", y_test, probs_map)
    shap_summary = generate_fig5_shap(fig_dir / "figura5_importancia_shap.png", splits["X_train"], models_map["M3"])
    generate_fig6_territorial(fig_dir / "figura6_disparidad_territorial.png", df, reg_fair_df)

    # Verificar DPI real de las 6 imágenes generadas
    fig_checks = {}
    for p in sorted(fig_dir.glob("*.png")):
        im = Image.open(p)
        fig_checks[p.name] = {"size_px": im.size, "dpi": im.info.get("dpi")}

    summary = {
        "experiment_id": latest_manifest["experiment_id"],
        "cohort_stats": {
            "n_total": len(df),
            "n_train": latest_manifest["n_train"],
            "n_val": latest_manifest["n_val"],
            "n_test": latest_manifest["n_test"],
            "prev_riesgo": round(float(df[TARGET_COLUMN].mean() * 100), 2),
            "n_riesgo": int(df[TARGET_COLUMN].sum()),
            "prev_lbw": round(float(df["bajo_peso_nacer"].mean() * 100), 2),
            "prev_preterm": round(float(df["parto_pretermino"].mean() * 100), 2),
            "prev_cpn_inad": round(float(df["control_inadecuado"].mean() * 100), 2),
            "pct_rural": round(float(df["area_residencia_rural"].mean() * 100), 2),
        },
        "table1": table1,
        "manifest": latest_manifest,
        "table4": table4,
        "fairness_global": fair_global,
        "fairness_stratified": {
            "thr_rural": round(thr_r, 4),
            "thr_urbano": round(thr_u, 4),
            "tpr_rural": round(tpr_r_strat, 4),
            "tpr_urbano": round(tpr_u_strat, 4),
            "disparity_ratio": round(disp_strat, 4),
            "compliant": bool(0.80 <= disp_strat <= 1.25),
        },
        "regional_fairness": reg_rows,
        "shap_summary": shap_summary,
        "figure_checks": fig_checks,
    }
    out_json = repo_root / "Articulo-Cientifico" / "system_results.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("EXPORTACION 600 DPI COMPLETADA:")
    for name, info in fig_checks.items():
        print(f"  • {name}: size={info['size_px']}, dpi={info['dpi']}")
    print("SHAP DSS share:", shap_summary["dss_share_pct"], "%")
    print("Fairness global vs stratified:", fair_global["disparity_ratio_tpr"], "->", summary["fairness_stratified"]["disparity_ratio"])


if __name__ == "__main__":
    main()
