"""
01 Dashboard Materno-Neonatal - MaternoAI (INV-03)
Visualización epidemiológica y vigilancia de desenlaces observables.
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
from maternoai.db.connection import engine
from maternoai.ui.i18n import t
from maternoai.ui.theme import apply_plotly_theme, setup_page_ui

st.set_page_config(page_title=t("dash_title"), page_icon="📊", layout="wide")
setup_page_ui()

st.title(t("dash_title"))
st.markdown(t("dash_desc"))


@st.cache_data(ttl=300)
def load_dashboard_data():
    parquet_path = PROCESSED_DATA_DIR / "train.parquet"
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    else:
        with engine.connect() as conn:
            query = """
            SELECT m.*, g.paridad_previa, g.anemia_gestacional, c.numero_controles_total, c.control_inadecuado,
                   n.peso_gramos, n.bajo_peso_nacer, n.parto_pretermino, n.riesgo_compuesto
            FROM mujeres_anonimizadas m
            JOIN gestaciones g ON m.id_madre = g.id_madre
            JOIN controles_prenatales c ON g.id_gestacion = c.id_gestacion
            JOIN nacimientos n ON g.id_gestacion = n.id_gestacion
            """
            df = pd.read_sql(query, conn)
    return df


df = load_dashboard_data()

# Filtros en barra lateral
st.sidebar.header(t("dash_filters"))
selected_region = st.sidebar.multiselect(
    t("dash_filter_region"),
    options=["Costa", "Sierra", "Selva", "Lima"],
    default=["Costa", "Sierra", "Selva", "Lima"]
)
selected_area = st.sidebar.multiselect(
    t("dash_filter_area"),
    options=["Urbana", "Rural"],
    default=["Urbana", "Rural"]
)

# Filtrar dataframe
df_filtered = df[
    (df["region_natural"].isin(selected_region)) &
    (df["area_residencia"].isin(selected_area))
]

# Tarjetas superiores
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric(t("dash_total_records"), f"{len(df_filtered):,}")
with col2:
    prev_comp = df_filtered["riesgo_compuesto"].mean() * 100
    st.metric(t("dash_comp_risk"), f"{prev_comp:.1f}%")
with col3:
    prev_bp = df_filtered["bajo_peso_nacer"].mean() * 100
    st.metric(t("dash_lbw"), f"{prev_bp:.1f}%")
with col4:
    prev_pret = df_filtered["parto_pretermino"].mean() * 100
    st.metric(t("dash_preterm"), f"{prev_pret:.1f}%")
with col5:
    prev_inad = df_filtered["control_inadecuado"].mean() * 100
    st.metric(t("dash_inad_cpn"), f"{prev_inad:.1f}%")

st.markdown("---")

tab1, tab2, tab3 = st.tabs([t("dash_tab_demog"), t("dash_tab_outcomes"), t("dash_tab_who")])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader(t("dash_age_dist"))
        fig_age = px.histogram(
            df_filtered,
            x="edad_materna",
            color="area_residencia",
            barmode="overlay",
            nbins=25,
            color_discrete_map={"Urbana": "#2563EB", "Rural": "#D97706"},
            labels={"edad_materna": "Edad Materna / Maternal Age", "count": "N° Gestantes"}
        )
        apply_plotly_theme(fig_age)
        st.plotly_chart(fig_age, use_container_width=True)

    with c2:
        st.subheader(t("dash_wealth_risk"))
        df_quintil = df_filtered.groupby("quintil_riqueza")["riesgo_compuesto"].mean().reset_index()
        df_quintil["riesgo_compuesto"] = df_quintil["riesgo_compuesto"] * 100
        df_quintil["Quintil"] = [f"Q{q}" for q in df_quintil["quintil_riqueza"]]
        fig_q = px.bar(
            df_quintil,
            x="Quintil",
            y="riesgo_compuesto",
            color="riesgo_compuesto",
            color_continuous_scale="Reds",
            labels={"riesgo_compuesto": "% Riesgo / Risk"}
        )
        apply_plotly_theme(fig_q)
        st.plotly_chart(fig_q, use_container_width=True)

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader(t("dash_weight_dist"))
        fig_peso = px.box(
            df_filtered,
            x="region_natural",
            y="peso_gramos",
            color="area_residencia",
            labels={"peso_gramos": "Gramos / Grams", "region_natural": "Región / Region"},
            color_discrete_map={"Urbana": "#0284C7", "Rural": "#E11D48"}
        )
        apply_plotly_theme(fig_peso)
        st.plotly_chart(fig_peso, use_container_width=True)

    with c2:
        st.subheader(t("dash_anemia_preterm"))
        anemia_labels = {0: "Normal", 1: "Leve / Mild", 2: "Moderada-Severa / Severe"}
        df_filtered_copy = df_filtered.copy()
        df_filtered_copy["anemia_label"] = df_filtered_copy["anemia_gestacional"].map(anemia_labels)
        df_anemia = df_filtered_copy.groupby("anemia_label")["parto_pretermino"].mean().reset_index()
        df_anemia["parto_pretermino"] = df_anemia["parto_pretermino"] * 100
        fig_anemia = px.bar(
            df_anemia,
            x="anemia_label",
            y="parto_pretermino",
            color="anemia_label",
            labels={"parto_pretermino": "% Pretérmino / Preterm", "anemia_label": "Anemia"}
        )
        apply_plotly_theme(fig_anemia)
        st.plotly_chart(fig_anemia, use_container_width=True)

with tab3:
    st.subheader(t("dash_who_title"))
    st.info(t("dash_who_info"))
    who_trends = pd.DataFrame({
        "Año / Year": [2000, 2005, 2010, 2015, 2018, 2020, 2022, 2023],
        "RMM (x 100k)": [140, 115, 88, 72, 68, 86, 75, 69],
        "Cobertura Parto Institucional (%)": [58.0, 71.2, 82.5, 90.8, 93.5, 92.1, 94.6, 95.2]
    })
    c1, c2 = st.columns(2)
    with c1:
        fig_who1 = px.line(
            who_trends,
            x="Año / Year",
            y="RMM (x 100k)",
            markers=True,
            title=t("dash_who_chart1")
        )
        apply_plotly_theme(fig_who1)
        st.plotly_chart(fig_who1, use_container_width=True)
    with c2:
        fig_who2 = px.line(
            who_trends,
            x="Año / Year",
            y="Cobertura Parto Institucional (%)",
            markers=True,
            title=t("dash_who_chart2"),
            color_discrete_sequence=["#10B981"]
        )
        apply_plotly_theme(fig_who2)
        st.plotly_chart(fig_who2, use_container_width=True)
