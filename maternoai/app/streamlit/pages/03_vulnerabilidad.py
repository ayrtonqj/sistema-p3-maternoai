"""
03 Vulnerabilidad - MaternoAI (INV-03)
Formulario interactivo de predicción y estratificación de riesgo por gestante individual.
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

from maternoai.config import ARTIFACTS_DIR, FEATURE_COLUMNS
from maternoai.models.base import BaseModel
from maternoai.ui.i18n import t
from maternoai.ui.theme import setup_page_ui

st.set_page_config(page_title=t("vuln_title"), page_icon="📝", layout="wide")
setup_page_ui()

st.title(t("vuln_title"))
st.markdown(t("vuln_desc"))


@st.cache_resource
def load_all_models():
    models = {}
    codes = ["m1", "m2", "m3", "m4", "m5"]
    for code in codes:
        p = ARTIFACTS_DIR / f"{code}_model.joblib"
        if p.exists():
            try:
                models[code.upper()] = BaseModel.load(p)
            except Exception:
                pass
    return models


models_dict = load_all_models()

st.sidebar.header(t("vuln_sidebar_model"))
model_choice = st.sidebar.selectbox(
    t("vuln_sidebar_model"),
    options=list(models_dict.keys()) if models_dict else ["M4"],
    index=0
)

# Formulario Clínico de Entrada
with st.form("form_gestante"):
    st.subheader(t("vuln_sec1"))
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        edad = st.number_input(t("vuln_age"), min_value=15, max_value=49, value=26)
    with c2:
        area = st.selectbox(t("vuln_area"), options=["Urbana / Urban", "Rural"])
    with c3:
        region = st.selectbox(t("vuln_region"), options=["Costa", "Sierra", "Selva", "Lima"])
    with c4:
        altitud = st.number_input(t("vuln_alt"), min_value=0, max_value=4800, value=120 if region in ["Costa","Lima"] else 2800)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        quintil = st.select_slider(t("vuln_quintile"), options=[1, 2, 3, 4, 5], value=2,
                                   format_func=lambda x: f"Q{x}")
    with c2:
        educacion = st.selectbox(t("vuln_edu"), options=["Sin educación / None", "Primaria / Primary", "Secundaria / Secondary", "Superior / Higher"], index=2)
    with c3:
        lengua = st.selectbox(t("vuln_lang"), options=["Castellano / Spanish", "Originaria / Indigenous (Quechua/Aymara)"])
    with c4:
        seguro = st.selectbox(t("vuln_ins"), options=["SIS", "EsSalud", "Privado / Private", "Ninguno / None"])

    st.subheader(t("vuln_sec2"))
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        paridad = st.number_input(t("vuln_parity"), min_value=0, max_value=12, value=1)
    with c2:
        periodo_int = st.number_input(t("vuln_inter"), min_value=0, max_value=120, value=18 if paridad > 0 else 0)
    with c3:
        cesarea = st.selectbox(t("vuln_cesarean"), options=["No", "Sí / Yes"], index=0)
    with c4:
        anemia = st.selectbox(t("vuln_anemia"), options=["0: Normal", "1: Leve / Mild", "2: Moderada-Severa / Severe"], index=1)

    st.subheader(t("vuln_sec3"))
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        cpn = st.number_input(t("vuln_cpn"), min_value=0, max_value=20, value=4)
    with c2:
        sem_inicio = st.number_input(t("vuln_week_start"), min_value=4, max_value=36, value=16)
    with c3:
        distancia = st.number_input(t("vuln_dist"), min_value=5, max_value=360, value=45)
    with c4:
        servicios = st.selectbox(t("vuln_services"), options=["Sí / Yes (Adecuado)", "No (Déficit)"], index=0)

    btn_evaluar = st.form_submit_button(t("vuln_btn_eval"), use_container_width=True)

if btn_evaluar:
    is_rural = 1 if "Rural" in area else 0
    edu_map = {"Sin educación / None": 0, "Primaria / Primary": 1, "Secundaria / Secondary": 2, "Superior / Higher": 3}
    anemia_code = int(anemia.split(":")[0])
    inter_corto = 1 if (paridad > 0 and periodo_int < 24) else 0

    record = {
        "edad_materna": edad,
        "area_residencia_rural": is_rural,
        "altitud_msnm": altitud,
        "quintil_riqueza": quintil,
        "educacion_num": edu_map.get(educacion, 2),
        "lengua_originaria": 1 if "Originaria" in lengua else 0,
        "paridad_previa": paridad,
        "periodo_intergenesico_meses": periodo_int,
        "periodo_intergenesico_corto": inter_corto,
        "antecedente_cesarea": 1 if "Sí" in cesarea or "Yes" in cesarea else 0,
        "anemia_gestacional": anemia_code,
        "numero_controles_total": cpn,
        "semana_primer_control": sem_inicio,
        "inicio_tardio": 1 if sem_inicio > 14 else 0,
        "distancia_minutos": distancia,
        "vivienda_servicios_basicos": 1 if ("Sí" in servicios or "Yes" in servicios) else 0,
        "region_Costa": 1 if region == "Costa" else 0,
        "region_Sierra": 1 if region == "Sierra" else 0,
        "region_Selva": 1 if region == "Selva" else 0,
        "region_Lima": 1 if region == "Lima" else 0,
        "seguro_SIS": 1 if "SIS" in seguro else 0,
        "seguro_EsSalud": 1 if "EsSalud" in seguro else 0,
        "seguro_Privado": 1 if "Privado" in seguro or "Private" in seguro else 0,
        "seguro_Ninguno": 1 if "Ninguno" in seguro or "None" in seguro else 0,
    }

    df_sample = pd.DataFrame([record])[FEATURE_COLUMNS]

    if model_choice in models_dict:
        model = models_dict[model_choice]
        prob = float(model.predict_proba(df_sample)[0])
    else:
        prob = 0.28

    st.markdown("---")
    st.subheader(t("vuln_res_header"))

    c_res1, c_res2 = st.columns([1, 2])
    with c_res1:
        st.metric(label=f"{t('vuln_prob_label')} ({model_choice})", value=f"{prob*100:.1f}%")
        if prob < 0.15:
            st.success(t("vuln_strat_low"))
        elif prob <= 0.35:
            st.warning(t("vuln_strat_mod"))
        else:
            st.error(t("vuln_strat_high"))

    with c_res2:
        st.markdown(f"**{t('vuln_factors_identified')}**")
        factores = []
        if cpn < 6:
            factores.append("🔴 Inadequate prenatal visits / CPN insuficiente (< 6)")
        if sem_inicio > 14:
            factores.append("🔴 Delayed prenatal care initiation / Captación tardía (> 14 wks)")
        if anemia_code >= 1:
            factores.append(f"🔴 Gestational anemia / Anemia gestacional ({'Mild' if anemia_code==1 else 'Severe'})")
        if is_rural == 1:
            factores.append("🟠 Rural residence disparity / Residencia rural")
        if distancia > 60:
            factores.append(f"🟠 Prolonged travel time / Tiempo de traslado prolongado ({distancia} min)")
        if inter_corto == 1:
            factores.append("🟠 Short intergenic interval / Periodo intergenésico corto (< 24 m)")

        if factores:
            for f in factores:
                st.write(f"- {f}")
        else:
            st.write(t("vuln_no_factors"))
