"""
08 Exportación - MaternoAI (INV-03)
Descarga de tablas analíticas en Microsoft Excel (.xlsx) e informes oficiales en PDF.
Soporte completo Bilingüe (ES/EN) y Tema Dinámico (Claro/Oscuro).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Configuración de importación
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent.parent
src_dir = project_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from maternoai.config import PROCESSED_DATA_DIR
from maternoai.db.connection import engine
from maternoai.reports.excel_export import export_to_excel
from maternoai.reports.pdf_export import export_to_pdf
from maternoai.ui.i18n import t
from maternoai.ui.theme import setup_page_ui

st.set_page_config(page_title=t("exp_title"), page_icon="📥", layout="wide")
setup_page_ui()

st.title(t("exp_title"))
st.markdown(t("exp_desc"))


@st.cache_data(ttl=120)
def get_export_data():
    with engine.connect() as conn:
        query = """
        SELECT m.codigo, m.nombre, m.tipo, m.algoritmo,
               met.roc_auc, met.pr_auc, met.sensibilidad, met.especificidad,
               met.f1_score, met.brier_score, met.disparity_ratio_rural_urbano,
               met.delong_p_value
        FROM metricas met
        JOIN modelos m ON met.modelo_id = m.id_modelo
        ORDER BY met.roc_auc DESC
        """
        metrics = pd.read_sql(query, conn)

    parquet_path = PROCESSED_DATA_DIR / "train.parquet"
    if parquet_path.exists():
        df_sample = pd.read_parquet(parquet_path).head(1000)
    else:
        df_sample = pd.DataFrame()

    return metrics, df_sample


metrics_df, cohort_sample = get_export_data()

c1, c2 = st.columns(2)

with c1:
    st.subheader(t("exp_excel_title"))
    st.write(t("exp_excel_desc"))
    if st.button(t("exp_btn_gen_excel"), key="btn_gen_excel"):
        excel_path = export_to_excel(metrics_df, cohort_sample)
        with open(excel_path, "rb") as f:
            st.download_button(
                label=t("exp_btn_dl_excel"),
                data=f,
                file_name="reporte_maternoai_completo.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

with c2:
    st.subheader(t("exp_pdf_title"))
    st.write(t("exp_pdf_desc"))
    if st.button(t("exp_btn_gen_pdf"), key="btn_gen_pdf"):
        pdf_path = export_to_pdf(metrics_df)
        with open(pdf_path, "rb") as f:
            st.download_button(
                label=t("exp_btn_dl_pdf"),
                data=f,
                file_name="informe_cientifico_maternoai.pdf",
                mime="application/pdf"
            )

st.markdown("---")
st.subheader(t("exp_csv_title"))
csv_data = cohort_sample.head(500).to_csv(index=False).encode("utf-8")
st.download_button(
    label=t("exp_btn_dl_csv"),
    data=csv_data,
    file_name="maternoai_cohorte_muestra.csv",
    mime="text/csv"
)
