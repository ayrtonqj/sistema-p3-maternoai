"""
02 Controles Prenatales - MaternoAI (INV-03)
Análisis de oportunidad, inicio tardío y barreras de acceso a la atención prenatal.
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

from maternoai.config import PROCESSED_DATA_DIR
from maternoai.ui.i18n import t
from maternoai.ui.theme import apply_plotly_theme, setup_page_ui

st.set_page_config(page_title=t("cpn_title"), page_icon="🩺", layout="wide")
setup_page_ui()

st.title(t("cpn_title"))
st.markdown(t("cpn_desc"))


@st.cache_data(ttl=300)
def load_data():
    parquet_path = PROCESSED_DATA_DIR / "train.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    return pd.DataFrame()


df = load_data()

if df.empty:
    st.error("No data found / No se encontraron datos.")
    st.stop()

# Métricas destacadas
col1, col2, col3, col4 = st.columns(4)
with col1:
    media_cpn = df["numero_controles_total"].mean()
    st.metric(t("cpn_avg_checks"), f"{media_cpn:.1f} CPN")
with col2:
    pct_inad = df["control_inadecuado"].mean() * 100
    st.metric(t("cpn_pct_inadequate"), f"{pct_inad:.1f}%")
with col3:
    pct_tardio = df["inicio_tardio"].mean() * 100
    st.metric(t("cpn_pct_late"), f"{pct_tardio:.1f}%")
with col4:
    media_dist = df["distancia_minutos"].mean()
    st.metric(t("cpn_avg_dist"), f"{media_dist:.1f} min")

st.markdown("---")

c1, c2 = st.columns(2)

with c1:
    st.subheader(t("cpn_distrib_title"))
    fig_hist = px.histogram(
        df,
        x="numero_controles_total",
        color="area_residencia",
        nbins=20,
        labels={"numero_controles_total": "CPN Total", "count": "N°"},
        color_discrete_map={"Urbana": "#2563EB", "Rural": "#D97706"},
        title=t("cpn_distrib_title")
    )
    fig_hist.add_vline(x=6, line_dash="dash", line_color="red", annotation_text="Goal: >= 6 CPN")
    apply_plotly_theme(fig_hist)
    st.plotly_chart(fig_hist, use_container_width=True)

with c2:
    st.subheader(t("cpn_start_title"))
    fig_start = px.histogram(
        df,
        x="semana_primer_control",
        color="area_residencia",
        nbins=25,
        labels={"semana_primer_control": "Semana / Week", "count": "N°"},
        color_discrete_map={"Urbana": "#0D9488", "Rural": "#DC2626"},
        title=t("cpn_start_title")
    )
    fig_start.add_vline(x=14, line_dash="dash", line_color="green", annotation_text="Limit: 14 wks")
    apply_plotly_theme(fig_start)
    st.plotly_chart(fig_start, use_container_width=True)

st.markdown("---")
st.subheader(t("cpn_geo_barriers"))

depto_group = df.groupby(["departamento", "region_natural"]).agg(
    distancia_media=("distancia_minutos", "mean"),
    pct_inadecuado=("control_inadecuado", lambda x: (x.mean() * 100)),
    pct_rural=("area_residencia_rural", lambda x: (x.mean() * 100)),
    total=("id_madre", "count")
).reset_index()

fig_scatter = px.scatter(
    depto_group,
    x="distancia_media",
    y="pct_inadecuado",
    size="total",
    color="region_natural",
    hover_name="departamento",
    labels={
        "distancia_media": "Tiempo / Time (min)",
        "pct_inadecuado": "% < 6 CPN",
        "region_natural": "Región / Region",
        "total": "Total"
    },
    title=t("cpn_geo_scatter_title")
)
apply_plotly_theme(fig_scatter)
st.plotly_chart(fig_scatter, use_container_width=True)
