"""
04 Comparación de Modelos - MaternoAI (INV-03)
Benchmarking comparativo de arquitecturas M1 a M5 con ROC, PR, DCA, Calibración y Pruebas Estadísticas.
Soporte completo Bilingüe (ES/EN) y Tema Dinámico (Claro/Oscuro).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

# Configuración de importación
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent.parent
src_dir = project_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from maternoai.config import ARTIFACTS_DIR, PROCESSED_DATA_DIR, TARGET_COLUMN
from maternoai.db.connection import engine
from maternoai.models.base import BaseModel
from maternoai.models.metrics import compute_calibration, compute_dca_curve
from maternoai.ui.i18n import t
from maternoai.ui.theme import apply_plotly_theme, setup_page_ui

st.set_page_config(page_title=t("comp_title"), page_icon="📈", layout="wide")
setup_page_ui()

st.title(t("comp_title"))
st.markdown(t("comp_desc"))


@st.cache_data(ttl=120)
def load_db_metrics():
    with engine.connect() as conn:
        query = """
        SELECT m.codigo, m.nombre, m.tipo, m.algoritmo,
               met.roc_auc, met.pr_auc, met.sensibilidad, met.especificidad,
               met.f1_score, met.brier_score, met.disparity_ratio_rural_urbano,
               met.delong_p_value, met.mcnemar_p_value
        FROM metricas met
        JOIN modelos m ON met.modelo_id = m.id_modelo
        ORDER BY met.roc_auc DESC
        """
        df_met = pd.read_sql(query, conn)
    return df_met


metrics_df = load_db_metrics()

# Tabla de Métricas
st.subheader(t("comp_tbl_title"))
st.dataframe(
    metrics_df.style.format({
        "roc_auc": "{:.4f}",
        "pr_auc": "{:.4f}",
        "sensibilidad": "{:.4f}",
        "especificidad": "{:.4f}",
        "f1_score": "{:.4f}",
        "brier_score": "{:.4f}",
        "disparity_ratio_rural_urbano": "{:.4f}",
        "delong_p_value": "{:.6f}",
        "mcnemar_p_value": "{:.6f}",
    }),
    use_container_width=True
)

st.markdown("---")


@st.cache_data
def get_test_predictions():
    parquet_path = PROCESSED_DATA_DIR / "train.parquet"
    if not parquet_path.exists():
        return None, None
    df = pd.read_parquet(parquet_path)
    from sklearn.model_selection import train_test_split

    from maternoai.config import RANDOM_SEED
    from maternoai.etl.features import prepare_features
    X, _ = prepare_features(df)
    y = df[TARGET_COLUMN]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.15, random_state=RANDOM_SEED, stratify=y)

    probs = {}
    codes = ["m1", "m2", "m3", "m4", "m5"]
    for c in codes:
        p = ARTIFACTS_DIR / f"{c}_model.joblib"
        if p.exists():
            mod = BaseModel.load(p)
            probs[c.upper()] = mod.predict_proba(X_test)

    return y_test.to_numpy(), probs


y_test, test_probs = get_test_predictions()

tab_roc, tab_pr, tab_dca, tab_cal, tab_stats = st.tabs([
    t("comp_tab_roc"), t("comp_tab_pr"), t("comp_tab_dca"), t("comp_tab_cal"), t("comp_tab_stats")
])

color_map = {
    "M1": "#64748B",
    "M2": "#10B981",
    "M3": "#F59E0B",
    "M4": "#6366F1",
    "M5": "#EC4899",
}

with tab_roc:
    st.subheader(t("comp_roc_title"))
    if test_probs:
        fig_roc = go.Figure()
        for code, pr in test_probs.items():
            fpr, tpr, _ = roc_curve(y_test, pr)
            row = metrics_df[metrics_df["codigo"] == code]
            auc_val = row["roc_auc"].values[0] if not row.empty else 0.70
            fig_roc.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines",
                name=f"{code} (AUC: {auc_val:.4f})",
                line=dict(color=color_map.get(code, "#000"), width=2)
            ))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="Random Reference"))
        fig_roc.update_layout(xaxis_title="1 - Specificity / Especificidad (FPR)", yaxis_title="Sensitivity / Sensibilidad (TPR)", height=500)
        apply_plotly_theme(fig_roc)
        st.plotly_chart(fig_roc, use_container_width=True)

with tab_pr:
    st.subheader(t("comp_pr_title"))
    if test_probs:
        fig_pr = go.Figure()
        for code, pr in test_probs.items():
            prec, rec, _ = precision_recall_curve(y_test, pr)
            row = metrics_df[metrics_df["codigo"] == code]
            pr_val = row["pr_auc"].values[0] if not row.empty else 0.38
            fig_pr.add_trace(go.Scatter(
                x=rec, y=prec, mode="lines",
                name=f"{code} (PR-AUC: {pr_val:.4f})",
                line=dict(color=color_map.get(code, "#000"), width=2)
            ))
        fig_pr.update_layout(xaxis_title="Recall / Sensibilidad", yaxis_title="Precision / Precisión", height=500)
        apply_plotly_theme(fig_pr)
        st.plotly_chart(fig_pr, use_container_width=True)

with tab_dca:
    st.subheader(t("comp_dca_title"))
    st.info(t("comp_dca_desc"))
    if test_probs:
        thresholds = np.linspace(0.05, 0.50, 40)
        fig_dca = go.Figure()
        _, _, nb_all = compute_dca_curve(y_test, test_probs["M1"], thresholds)
        fig_dca.add_trace(go.Scatter(x=thresholds, y=nb_all, mode="lines", line=dict(dash="dot", color="grey"), name="Treat All / Tratar a Todas"))
        fig_dca.add_trace(go.Scatter(x=thresholds, y=np.zeros(len(thresholds)), mode="lines", line=dict(dash="dash", color="#64748B"), name="Treat None / Tratar a Ninguna"))

        for code in ["M1", "M4", "M5"]:
            if code in test_probs:
                _, nb_mod, _ = compute_dca_curve(y_test, test_probs[code], thresholds)
                fig_dca.add_trace(go.Scatter(
                    x=thresholds, y=nb_mod, mode="lines",
                    name=f"Net Benefit {code}",
                    line=dict(color=color_map.get(code, "#000"), width=2.5)
                ))
        fig_dca.update_layout(xaxis_title="Threshold / Umbral pt", yaxis_title="Net Benefit / Beneficio Neto", height=500)
        apply_plotly_theme(fig_dca)
        st.plotly_chart(fig_dca, use_container_width=True)

with tab_cal:
    st.subheader(t("comp_cal_title"))
    if test_probs:
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="Perfect Calibration"))
        for code in ["M1", "M3", "M4", "M5"]:
            if code in test_probs:
                pt, pp = compute_calibration(y_test, test_probs[code], n_bins=10)
                fig_cal.add_trace(go.Scatter(
                    x=pp, y=pt, mode="lines+markers",
                    name=f"{code}",
                    line=dict(color=color_map.get(code, "#000"), width=2)
                ))
        fig_cal.update_layout(xaxis_title="Mean Predicted Risk / Probabilidad Media", yaxis_title="Observed Positive Fraction / Fracción Positiva", height=500)
        apply_plotly_theme(fig_cal)
        st.plotly_chart(fig_cal, use_container_width=True)

with tab_stats:
    st.subheader(t("comp_stats_title"))
    stat_cols = ["codigo", "nombre", "tipo", "roc_auc", "delong_p_value", "mcnemar_p_value"]
    df_sub = metrics_df[stat_cols].copy()
    st.dataframe(df_sub, use_container_width=True)
