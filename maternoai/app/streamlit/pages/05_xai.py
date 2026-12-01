"""
05 XAI - Explicabilidad Algorítmica con SHAP - MaternoAI (INV-03)
Explicaciones globales (importancia de características) y locales individualizadas.
Soporte completo Bilingüe (ES/EN) y Tema Dinámico (Claro/Oscuro).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Configuración de importación
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent.parent
src_dir = project_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from maternoai.config import ARTIFACTS_DIR, FEATURE_COLUMNS, PROCESSED_DATA_DIR
from maternoai.models.base import BaseModel
from maternoai.ui.i18n import t
from maternoai.ui.theme import apply_plotly_theme, setup_page_ui
from maternoai.xai.shap_explainer import MaternoShapExplainer

st.set_page_config(page_title=t("xai_title"), page_icon="🔍", layout="wide")
setup_page_ui()

st.title(t("xai_title"))
st.markdown(t("xai_desc"))


@st.cache_resource
def get_explainer_and_model(model_code: str = "M3"):
    art_path = ARTIFACTS_DIR / f"{model_code.lower()}_model.joblib"
    if not art_path.exists():
        return None, None
    model = BaseModel.load(art_path)
    parquet_path = PROCESSED_DATA_DIR / "train.parquet"
    if parquet_path.exists():
        from maternoai.etl.features import prepare_features
        df = pd.read_parquet(parquet_path)
        X, _ = prepare_features(df)
    else:
        X = pd.DataFrame(np.zeros((100, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)

    explainer = MaternoShapExplainer(model, X.sample(min(200, len(X)), random_state=42))
    return explainer, model


st.sidebar.header(t("xai_sidebar_model"))
chosen_model = st.sidebar.selectbox(t("xai_sidebar_model"), options=["M3 (XGBoost)", "M2 (Random Forest)", "M1 (LogReg)"], index=0)
code_prefix = chosen_model.split()[0]

explainer, model = get_explainer_and_model(code_prefix)

if explainer is None:
    st.error("No se encontró el modelo entrenado / Model not found.")
    st.stop()

tab_global, tab_local = st.tabs([t("xai_tab_global"), t("xai_tab_local")])

with tab_global:
    st.subheader(t("xai_tab_global"))
    st.write(t("xai_global_desc"))

    parquet_path = PROCESSED_DATA_DIR / "train.parquet"
    from maternoai.etl.features import prepare_features
    df_raw = pd.read_parquet(parquet_path)
    X_mat, _ = prepare_features(df_raw)

    imp_df = explainer.explain_global(X_mat.sample(min(300, len(X_mat)), random_state=42))

    fig_imp = px.bar(
        imp_df.head(12),
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        labels={"mean_abs_shap": "|SHAP value|", "feature": "Determinant / Variable"},
        color="mean_abs_shap",
        color_continuous_scale="Viridis",
        title=f"Top 12 SHAP ({chosen_model})"
    )
    fig_imp.update_layout(yaxis=dict(autorange="reversed"), height=500)
    apply_plotly_theme(fig_imp)
    st.plotly_chart(fig_imp, use_container_width=True)

with tab_local:
    st.subheader(t("xai_tab_local"))
    st.write(t("xai_local_desc"))

    c1, c2, c3 = st.columns(3)
    with c1:
        loc_cpn = st.slider("CPN Total", 0, 16, 3)
        loc_area = st.selectbox("Area", ["Rural", "Urbana / Urban"])
    with c2:
        loc_anemia = st.selectbox("Anemia", [0, 1, 2], format_func=lambda x: ["Normal", "Leve / Mild", "Severa / Severe"][x])
        loc_sem = st.slider("Semana / Week", 4, 32, 18)
    with c3:
        loc_dist = st.slider("Distancia / Distance (min)", 10, 240, 75)
        loc_q = st.select_slider("Quintil / Quintile", [1, 2, 3, 4, 5], 1)

    rec_dict = {f: 0 for f in FEATURE_COLUMNS}
    rec_dict["edad_materna"] = 24
    rec_dict["area_residencia_rural"] = 1 if "Rural" in loc_area else 0
    rec_dict["quintil_riqueza"] = loc_q
    rec_dict["anemia_gestacional"] = loc_anemia
    rec_dict["numero_controles_total"] = loc_cpn
    rec_dict["semana_primer_control"] = loc_sem
    rec_dict["inicio_tardio"] = 1 if loc_sem > 14 else 0
    rec_dict["distancia_minutos"] = loc_dist

    df_local = pd.DataFrame([rec_dict])[FEATURE_COLUMNS]
    local_exp = explainer.explain_local(df_local)

    st.markdown("---")
    res_c1, res_c2 = st.columns([1, 2])
    with res_c1:
        st.metric(t("xai_predicted_risk"), f"{local_exp['predicted_risk']*100:.1f}%")
        st.metric(t("xai_base_risk"), f"{local_exp['base_value']*100:.1f}%")

    with res_c2:
        df_contrib = pd.DataFrame(local_exp["contributions"])
        fig_waterfall = px.bar(
            df_contrib,
            x="shap_value",
            y="feature",
            orientation="h",
            color="direction",
            color_discrete_map={"Aumenta riesgo": "#EF4444", "Disminuye riesgo": "#10B981"},
            labels={"shap_value": "SHAP Contribution", "feature": "Variable"},
            title=t("xai_waterfall_title")
        )
        fig_waterfall.update_layout(yaxis=dict(autorange="reversed"), height=420)
        apply_plotly_theme(fig_waterfall)
        st.plotly_chart(fig_waterfall, use_container_width=True)
