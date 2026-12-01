"""
06 Análisis Territorial y Equidad Algorítmica - MaternoAI (INV-03)
Estratificación espacial por departamento, macro-región y certificación de Fairness.
Soporte completo Bilingüe (ES/EN) y Tema Dinámico (Claro/Oscuro).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# Configuración de importación
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent.parent
src_dir = project_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from maternoai.config import ARTIFACTS_DIR, PROCESSED_DATA_DIR
from maternoai.models.base import BaseModel
from maternoai.models.fairness import evaluate_fairness_rural_urban, evaluate_regional_fairness
from maternoai.ui.i18n import t
from maternoai.ui.theme import apply_plotly_theme, setup_page_ui

st.set_page_config(page_title=t("geo_title"), page_icon="🗺️", layout="wide")
setup_page_ui()

st.title(t("geo_title"))
st.markdown(t("geo_desc"))


@st.cache_data(ttl=300)
def load_geo_data():
    parquet_path = PROCESSED_DATA_DIR / "train.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    return pd.DataFrame()


df = load_geo_data()

if df.empty:
    st.error("No se encontraron datos preprocesados.")
    st.stop()

# Resumen departamental
df_depto = df.groupby("departamento").agg(
    region_natural=("region_natural", lambda s: s.mode().iloc[0]),
    n_mujeres=("id_madre", "count"),
    pct_riesgo=("riesgo_compuesto", lambda x: round(x.mean() * 100, 2)),
    pct_bajo_peso=("bajo_peso_nacer", lambda x: round(x.mean() * 100, 2)),
    pct_pretermino=("parto_pretermino", lambda x: round(x.mean() * 100, 2)),
    pct_cpn_inadecuado=("control_inadecuado", lambda x: round(x.mean() * 100, 2)),
    pct_rural=("area_residencia_rural", lambda x: round(x.mean() * 100, 2)),
    altitud_media=("altitud_msnm", "mean"),
).reset_index().sort_values(by="pct_riesgo", ascending=False)

tab_map, tab_ranking, tab_fairness = st.tabs([
    t("geo_tab_map"), t("geo_tab_ranking"), t("geo_tab_fairness")
])

with tab_map:
    st.subheader(t("geo_tab_map"))
    c1, c2 = st.columns(2)
    with c1:
        fig_bar = px.bar(
            df_depto,
            x="pct_riesgo",
            y="departamento",
            color="region_natural",
            orientation="h",
            labels={"pct_riesgo": "% Riesgo / Risk", "departamento": "Departamento", "region_natural": "Región"},
            title=t("geo_chart1_title"),
            height=700
        )
        fig_bar.update_layout(yaxis=dict(autorange="reversed"))
        apply_plotly_theme(fig_bar)
        st.plotly_chart(fig_bar, use_container_width=True)

    with c2:
        st.subheader(t("geo_chart2_title"))
        fig_scatter = px.scatter(
            df_depto,
            x="pct_rural",
            y="pct_bajo_peso",
            size="n_mujeres",
            color="region_natural",
            hover_name="departamento",
            labels={"pct_rural": "% Rural", "pct_bajo_peso": "% Bajo Peso / LBW"},
            title=t("geo_chart2_title")
        )
        apply_plotly_theme(fig_scatter)
        st.plotly_chart(fig_scatter, use_container_width=True)

with tab_ranking:
    st.subheader(t("geo_tab_ranking"))
    st.dataframe(
        df_depto.rename(columns={
            "departamento": "Departamento / State",
            "region_natural": "Región / Region",
            "n_mujeres": "N°",
            "pct_riesgo": "% Riesgo / Risk",
            "pct_bajo_peso": "% Bajo Peso / LBW",
            "pct_pretermino": "% Pretérmino / Preterm",
            "pct_cpn_inadecuado": "% CPN < 6",
            "pct_rural": "% Rural",
            "altitud_media": "Altitud (msnm)"
        }),
        use_container_width=True
    )

with tab_fairness:
    st.subheader(t("geo_tab_fairness"))
    st.write(t("geo_fairness_desc"))

    p = ARTIFACTS_DIR / "m4_model.joblib"
    if p.exists():
        mod = BaseModel.load(p)
        from maternoai.etl.features import prepare_features
        X_all, _ = prepare_features(df)
        y_all = df["riesgo_compuesto"].to_numpy()
        probs = mod.predict_proba(X_all)
        fairness = evaluate_fairness_rural_urban(y_all, probs, df["area_residencia_rural"].to_numpy())

        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1:
            st.metric(t("geo_tpr_rural"), f"{fairness['tpr_rural']:.4f}")
        with fc2:
            st.metric(t("geo_tpr_urban"), f"{fairness['tpr_urban']:.4f}")
        with fc3:
            st.metric(t("geo_disparity"), f"{fairness['disparity_ratio_tpr']:.4f}")
        with fc4:
            st.metric(t("geo_fairness_status"), "✅ Certified / Certificado" if fairness["fairness_compliant"] else "⚠️ Warning")

        st.markdown("---")
        st.subheader(t("geo_regional_perf"))
        df_reg = evaluate_regional_fairness(df, y_all, probs)
        st.dataframe(df_reg, use_container_width=True)
