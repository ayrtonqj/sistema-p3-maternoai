"""
07 Reportes Científicos - MaternoAI (INV-03)
Cumplimiento de estándares internacionales TRIPOD+AI y síntesis metodológica descargable.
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

from maternoai.db.connection import engine
from maternoai.reports.tripodb_report import generate_tripod_report
from maternoai.ui.i18n import t
from maternoai.ui.theme import setup_page_ui

st.set_page_config(page_title=t("rep_title"), page_icon="📜", layout="wide")
setup_page_ui()

st.title(t("rep_title"))
st.markdown(t("rep_desc"))


@st.cache_data(ttl=120)
def load_data_for_report():
    with engine.connect() as conn:
        query = """
        SELECT m.codigo, m.nombre, m.tipo, met.roc_auc, met.pr_auc, met.sensibilidad,
               met.especificidad, met.f1_score, met.brier_score, met.delong_p_value
        FROM metricas met
        JOIN modelos m ON met.modelo_id = m.id_modelo
        ORDER BY met.roc_auc DESC
        """
        metrics = pd.read_sql(query, conn)
    return metrics


metrics_df = load_data_for_report()

tab_checklist, tab_doc, tab_vancouver = st.tabs([
    t("rep_tab_chk"), t("rep_tab_doc"), t("rep_tab_vanc")
])

with tab_checklist:
    st.subheader(t("rep_tab_chk"))
    checklist_data = [
        {"Ítem": "1", "Sección / Section": "Title", "Criterio / Standard": "Identifies AI clinical prediction study", "Status": "✅ Complied"},
        {"Ítem": "2", "Sección / Section": "Abstract", "Criterio / Standard": "Structured: objectives, AI, metrics, results", "Status": "✅ Complied"},
        {"Ítem": "3a", "Sección / Section": "Background", "Criterio / Standard": "Clinical rationale & social determinants", "Status": "✅ Complied"},
        {"Ítem": "3b", "Sección / Section": "Objectives", "Criterio / Standard": "Explicit H0/H1 per architecture", "Status": "✅ Complied"},
        {"Ítem": "4", "Sección / Section": "Study Design", "Criterio / Standard": "Population-based retrospective cohort", "Status": "✅ Complied"},
        {"Ítem": "5", "Sección / Section": "Participants", "Criterio / Standard": "Pregnant mothers & newborns (ENDES/DHS)", "Status": "✅ Complied"},
        {"Ítem": "6", "Sección / Section": "Outcomes", "Criterio / Standard": "Observable birth outcomes & CPN adequacy", "Status": "✅ Complied"},
        {"Ítem": "8", "Sección / Section": "Sample Size", "Criterio / Standard": "Riley et al. (2020) criteria (N >= 50,000)", "Status": "✅ Complied"},
        {"Ítem": "9", "Sección / Section": "Missing Data", "Criterio / Standard": "Reported and handled via KNN / medians", "Status": "✅ Complied"},
        {"Ítem": "10", "Sección / Section": "Modeling", "Criterio / Standard": "5 architectures (M1-M5) with cross-validation", "Status": "✅ Complied"},
        {"Ítem": "12", "Sección / Section": "Evaluation", "Criterio / Standard": "ROC, PR-AUC, Brier, DCA, DeLong test", "Status": "✅ Complied"},
        {"Ítem": "13", "Sección / Section": "XAI", "Criterio / Standard": "Global & local SHAP explanations", "Status": "✅ Complied"},
        {"Ítem": "14", "Sección / Section": "Fairness", "Criterio / Standard": "Rural/urban disparity ratio audited", "Status": "✅ Complied"},
        {"Ítem": "17", "Sección / Section": "Reproducibility", "Criterio / Standard": "Open reproducible code and database schema", "Status": "✅ Complied"},
    ]
    st.dataframe(pd.DataFrame(checklist_data), use_container_width=True)

with tab_doc:
    st.subheader(t("rep_tab_doc"))
    exp_info = {
        "codigo_exp": "EXP-INV03-BENCHMARK-01",
        "nombre": "Benchmarking M1-M5 (INV-03)",
        "metodo_particion": "Stratified Train/Val/Test (70/15/15)",
        "seed": 42
    }
    tripod_md = generate_tripod_report(metrics_df, exp_info)
    st.markdown(tripod_md)

    st.download_button(
        label=t("rep_download_md"),
        data=tripod_md,
        file_name="reporte_tripod_maternoai.md",
        mime="text/markdown"
    )

with tab_vancouver:
    st.subheader(t("rep_tab_vanc"))
    st.markdown("""
    1. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use machine learning or artificial intelligence. *BMJ*. 2024;385:e078378.
    2. Riley RD, Ensor J, Snell KIE, et al. Calculating the sample size required for developing a clinical prediction model. *BMJ*. 2020;368:m441.
    3. Instituto Nacional de Estadística e Informática (INEI). Encuesta Demográfica y de Salud Familiar - ENDES 2022-2023. Lima: INEI; 2023.
    4. World Health Organization. Trends in maternal mortality 2000 to 2020: estimates by WHO, UNICEF, UNFPA, World Bank Group and UNDESA/Population Division. Geneva: WHO; 2023.
    5. Lundberg SM, Lee SI. A Unified Approach to Interpreting Model Predictions. *Adv Neural Inf Process Syst*. 2017;30:4765-4774.
    6. Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. *Med Decis Making*. 2006;26(6):565-574.
    7. DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach. *Biometrics*. 1988;44(3):837-845.
    """)
