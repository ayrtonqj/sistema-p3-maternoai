"""
MaternoAI - Aplicación de Inteligencia Artificial para Vigilancia Materno-Neonatal
Página de Inicio / Overview General
Soporte completo Bilingüe (ES/EN) y Tema Dinámico (Claro/Oscuro).
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from sqlalchemy import text

# Configurar path para importar src
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent
src_dir = project_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from maternoai.db.connection import engine
from maternoai.ui.i18n import t
from maternoai.ui.theme import setup_page_ui

st.set_page_config(
    page_title="MaternoAI",
    page_icon="🤰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configurar Tema e Idioma Globales
setup_page_ui()

# Encabezado Principal Traducible
st.markdown(f'<div class="main-header">{t("home_main_header")}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sub-header">{t("home_sub_header")}</div>', unsafe_allow_html=True)


# Verificar estado de conexión a Base de Datos
@st.cache_data(ttl=60)
def check_db_status():
    try:
        with engine.connect() as conn:
            madres = conn.execute(text("SELECT COUNT(*) FROM mujeres_anonimizadas")).scalar() or 0
            modelos = conn.execute(text("SELECT COUNT(*) FROM modelos")).scalar() or 0
            experimentos = conn.execute(text("SELECT COUNT(*) FROM experimentos")).scalar() or 0
        return True, int(madres), int(modelos), int(experimentos)
    except Exception:
        return False, 0, 0, 0


db_ok, total_madres, total_modelos, total_exps = check_db_status()

# Tarjetas superiores de KPIs
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(label=t("records_label"), value=f"{total_madres:,}")
with col2:
    st.metric(label=t("models_evaluated_label"), value=f"{total_modelos}")
with col3:
    st.metric(label=t("hybrid_models_label"), value=t("active_status"))
with col4:
    st.metric(label=t("repo_status_label"), value=t("db_status_connected") if db_ok else t("db_status_offline"))

st.markdown("---")

col_left, col_right = st.columns([3, 2])

with col_left:
    st.subheader(t("home_mission_title"))
    st.write(t("home_mission_desc"))
    st.info(t("home_tripod_alert"))

    st.subheader(t("home_arch_title"))
    st.markdown(f"""
    - {t('home_m1_desc')}
    - {t('home_m2_desc')}
    - {t('home_m3_desc')}
    - {t('home_m4_desc')}
    - {t('home_m5_desc')}
    """)

with col_right:
    st.subheader(t("home_nav_title"))
    st.markdown(f"""
    1. {t('home_nav_01')}
    2. {t('home_nav_02')}
    3. {t('home_nav_03')}
    4. {t('home_nav_04')}
    5. {t('home_nav_05')}
    6. {t('home_nav_06')}
    7. {t('home_nav_07')}
    8. {t('home_nav_08')}
    9. {t('home_nav_09')}
    """)

    st.warning(t("warning_who_ethical"))
