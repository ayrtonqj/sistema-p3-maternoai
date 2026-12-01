"""
Sistema de Temas Dinámicos (Claro / Oscuro) y Control de Interfaz para MaternoAI.
Garantiza máxima legibilidad, contraste WCAG AAA, y adaptación impecable de
textos, títulos, tablas, métricas, alertas y gráficos Plotly.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from maternoai.ui.i18n import get_current_lang, set_lang, t


def get_current_theme() -> str:
    """Retorna el tema activo ('light' o 'dark')."""
    if "theme" not in st.session_state:
        st.session_state["theme"] = "light"
    return st.session_state["theme"]


def set_theme(theme_name: str):
    """Establece el tema ('light' o 'dark')."""
    if theme_name in ["light", "dark"]:
        st.session_state["theme"] = theme_name


def get_plotly_template() -> str:
    """Retorna la plantilla de Plotly correspondiente al tema activo."""
    return "plotly_dark" if get_current_theme() == "dark" else "plotly_white"


def apply_plotly_theme(fig: go.Figure) -> go.Figure:
    """Aplica la paleta, fondo y tipografía acordes al tema activo sobre cualquier figura Plotly."""
    is_dark = (get_current_theme() == "dark")
    paper_color = "#161B22" if is_dark else "#FFFFFF"
    plot_color = "#0D1117" if is_dark else "#FFFFFF"
    font_color = "#F0F6FC" if is_dark else "#0F172A"
    grid_color = "#30363D" if is_dark else "#E2E8F0"
    zeroline_color = "#484F58" if is_dark else "#CBD5E1"

    fig.update_layout(
        template="plotly_dark" if is_dark else "plotly_white",
        paper_bgcolor=paper_color,
        plot_bgcolor=plot_color,
        font=dict(color=font_color, family="Segoe UI, -apple-system, BlinkMacSystemFont, Roboto, sans-serif"),
        xaxis=dict(
            gridcolor=grid_color,
            zerolinecolor=zeroline_color,
            tickfont=dict(color=font_color),
            title_font=dict(color=font_color, size=12),
        ),
        yaxis=dict(
            gridcolor=grid_color,
            zerolinecolor=zeroline_color,
            tickfont=dict(color=font_color),
            title_font=dict(color=font_color, size=12),
        ),
        legend=dict(
            font=dict(color=font_color),
            bgcolor="rgba(22,27,34,0.8)" if is_dark else "rgba(255,255,255,0.9)",
            bordercolor=grid_color,
            borderwidth=1,
        ),
    )
    return fig


def inject_theme_css():
    """Inyecta reglas CSS exhaustivas para garantizar nitidez, contraste y jerarquía visual."""
    is_dark = (get_current_theme() == "dark")

    if is_dark:
        css = """
        <style>
            /* ============================================================ */
            /* TEMA OSCURO - MÁXIMO CONTRASTE Y COHERENCIA VISUAL          */
            /* ============================================================ */
            .stApp,
            [data-testid="stAppViewContainer"],
            [data-testid="stMain"],
            [data-testid="stMainBlockContainer"],
            .main .block-container {
                background-color: #0E1117 !important;
                color: #F0F6FC !important;
            }
            header[data-testid="stHeader"] {
                background-color: #0E1117 !important;
            }

            /* Barra Lateral */
            section[data-testid="stSidebar"] {
                background-color: #161B22 !important;
                border-right: 1px solid #30363D !important;
            }
            section[data-testid="stSidebar"] *,
            section[data-testid="stSidebar"] p,
            section[data-testid="stSidebar"] span,
            section[data-testid="stSidebar"] label,
            section[data-testid="stSidebar"] h1,
            section[data-testid="stSidebar"] h2,
            section[data-testid="stSidebar"] h3,
            section[data-testid="stSidebar"] h4 {
                color: #F0F6FC !important;
            }
            [data-testid="stSidebarNav"] a span {
                color: #F0F6FC !important;
                font-weight: 500 !important;
            }
            [data-testid="stSidebarNav"] a:hover {
                background-color: #21262D !important;
                border-radius: 8px !important;
            }
            [data-testid="stSidebarNav"] a[aria-current="page"] {
                background-color: #1F2937 !important;
                border-left: 4px solid #38BDF8 !important;
                border-radius: 0 8px 8px 0 !important;
            }
            [data-testid="stSidebarNav"] a[aria-current="page"] span {
                color: #38BDF8 !important;
                font-weight: 700 !important;
            }

            /* Tipografía Principal */
            .main-header {
                font-size: 2.2rem;
                font-weight: 800;
                color: #60A5FA !important;
                margin-bottom: 0.2rem;
                letter-spacing: -0.02em;
            }
            .sub-header {
                font-size: 1.1rem;
                font-weight: 500;
                color: #94A3B8 !important;
                margin-bottom: 1.5rem;
            }
            h1, h2, h3, h4, h5, h6,
            .stHeading,
            [data-testid="stHeadingWithActionElements"] h1,
            [data-testid="stHeadingWithActionElements"] h2,
            [data-testid="stHeadingWithActionElements"] h3 {
                color: #F0F6FC !important;
                font-weight: 700 !important;
            }
            .stMarkdown p,
            .stMarkdown span,
            .stMarkdown li {
                color: #E2E8F0 !important;
                font-size: 1rem;
                line-height: 1.6;
            }
            .stMarkdown strong,
            .stMarkdown b {
                color: #FFFFFF !important;
                font-weight: 700 !important;
            }

            /* Tarjetas de Métricas (KPIs) */
            div[data-testid="stMetric"] {
                background-color: #1F2937 !important;
                border: 1px solid #374151 !important;
                border-radius: 12px !important;
                padding: 1.1rem 1.25rem !important;
                box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.4) !important;
            }
            div[data-testid="stMetricLabel"],
            div[data-testid="stMetricLabel"] *,
            div[data-testid="stMetricLabel"] p,
            div[data-testid="stMetricLabel"] label,
            div[data-testid="stMetricLabel"] span {
                color: #94A3B8 !important;
                font-size: 0.85rem !important;
                font-weight: 700 !important;
                text-transform: uppercase !important;
                letter-spacing: 0.03em !important;
            }
            div[data-testid="stMetricValue"],
            div[data-testid="stMetricValue"] *,
            div[data-testid="stMetricValue"] div {
                color: #38BDF8 !important;
                font-size: 1.85rem !important;
                font-weight: 800 !important;
            }

            /* Alertas y Notificaciones */
            div[data-testid="stAlert"] {
                background-color: #1F2937 !important;
                border: 1px solid #374151 !important;
                border-radius: 10px !important;
                color: #F3F4F6 !important;
            }
            div[data-testid="stAlert"] > div {
                background-color: transparent !important;
            }
            div[data-testid="stAlert"] p,
            div[data-testid="stAlert"] span,
            div[data-testid="stAlert"] div {
                color: #F3F4F6 !important;
            }

            /* Pestañas (Tabs) */
            .stTabs [data-baseweb="tab-list"] {
                border-bottom: 2px solid #30363D !important;
            }
            .stTabs [data-baseweb="tab"] {
                color: #94A3B8 !important;
                font-weight: 600 !important;
            }
            .stTabs [aria-selected="true"] {
                color: #38BDF8 !important;
                border-bottom-color: #38BDF8 !important;
                font-weight: 700 !important;
            }

            /* Desplegables (Expanders) */
            div[data-testid="stExpander"] {
                background-color: #161B22 !important;
                border: 1px solid #30363D !important;
                border-radius: 10px !important;
            }
            div[data-testid="stExpander"] summary {
                color: #F0F6FC !important;
                font-weight: 600 !important;
            }
            div[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
                background-color: #161B22 !important;
                color: #E2E8F0 !important;
            }

            /* Tablas y DataFrames */
            .stDataFrame,
            div[data-testid="stTable"],
            div[data-testid="stDataFrame"] {
                background-color: #161B22 !important;
                border: 1px solid #30363D !important;
                border-radius: 8px !important;
            }
            table th {
                background-color: #21262D !important;
                color: #F0F6FC !important;
                border-bottom: 2px solid #30363D !important;
            }
            table td {
                background-color: #161B22 !important;
                color: #E2E8F0 !important;
                border-bottom: 1px solid #30363D !important;
            }

            /* Formularios e Inputs */
            div[data-testid="stWidgetLabel"] label,
            div[data-testid="stWidgetLabel"] p {
                color: #F0F6FC !important;
                font-weight: 600 !important;
            }
            div[data-baseweb="input"] > input,
            div[data-baseweb="base-input"] > input,
            div[data-baseweb="select"] > div {
                background-color: #161B22 !important;
                color: #F0F6FC !important;
                border-color: #30363D !important;
            }
        </style>
        """
    else:
        css = """
        <style>
            /* ============================================================ */
            /* TEMA CLARO - ALTO CONTRASTE, NITIDEZ Y PULCRITUD TOTAL     */
            /* ============================================================ */
            .stApp,
            [data-testid="stAppViewContainer"],
            [data-testid="stMain"],
            [data-testid="stMainBlockContainer"],
            .main .block-container {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
            }
            header[data-testid="stHeader"] {
                background-color: #FFFFFF !important;
                border-bottom: 1px solid #E2E8F0 !important;
            }

            /* Barra Lateral (Sidebar) - Contraste Óptimo */
            section[data-testid="stSidebar"] {
                background-color: #F8FAFC !important;
                border-right: 1px solid #E2E8F0 !important;
            }
            section[data-testid="stSidebar"] *,
            section[data-testid="stSidebar"] p,
            section[data-testid="stSidebar"] span,
            section[data-testid="stSidebar"] label,
            section[data-testid="stSidebar"] div,
            section[data-testid="stSidebar"] li,
            section[data-testid="stSidebar"] h1,
            section[data-testid="stSidebar"] h2,
            section[data-testid="stSidebar"] h3,
            section[data-testid="stSidebar"] h4 {
                color: #0F172A !important;
            }

            /* Enlaces de Navegación de Páginas en Sidebar */
            [data-testid="stSidebarNav"] a {
                color: #1E293B !important;
                border-radius: 8px !important;
                transition: all 0.2s ease !important;
            }
            [data-testid="stSidebarNav"] a span {
                color: #0F172A !important;
                font-weight: 600 !important;
                font-size: 0.95rem !important;
            }
            [data-testid="stSidebarNav"] a svg {
                fill: #1E3A8A !important;
            }
            [data-testid="stSidebarNav"] a:hover {
                background-color: #E2E8F0 !important;
            }
            [data-testid="stSidebarNav"] a[aria-current="page"] {
                background-color: #EEF2FF !important;
                border-left: 4px solid #1E3A8A !important;
                border-radius: 0 8px 8px 0 !important;
            }
            [data-testid="stSidebarNav"] a[aria-current="page"] span {
                color: #1E3A8A !important;
                font-weight: 700 !important;
            }

            /* Radio Buttons y Etiquetas en Barra Lateral */
            [data-testid="stSidebar"] [data-testid="stRadio"] label p,
            [data-testid="stSidebar"] [data-testid="stRadio"] label span,
            [data-testid="stSidebar"] label[data-baseweb="radio"] span,
            [data-testid="stSidebar"] label[data-baseweb="radio"] div {
                color: #0F172A !important;
                font-weight: 600 !important;
            }

            /* Encabezados y Tipografía Principal */
            .main-header {
                font-size: 2.2rem;
                font-weight: 800;
                color: #1E3A8A !important;
                margin-bottom: 0.2rem;
                letter-spacing: -0.02em;
            }
            .sub-header {
                font-size: 1.1rem;
                font-weight: 500;
                color: #334155 !important;
                margin-bottom: 1.5rem;
            }
            h1, h2, h3, h4, h5, h6,
            .stHeading,
            [data-testid="stHeadingWithActionElements"] h1,
            [data-testid="stHeadingWithActionElements"] h2,
            [data-testid="stHeadingWithActionElements"] h3 {
                color: #0F172A !important;
                font-weight: 700 !important;
            }
            .stMarkdown p,
            .stMarkdown span,
            .stMarkdown li {
                color: #1E293B !important;
                font-size: 1rem;
                line-height: 1.6;
            }
            .stMarkdown strong,
            .stMarkdown b {
                color: #0F172A !important;
                font-weight: 700 !important;
            }
            a {
                color: #2563EB !important;
                text-decoration: none;
            }
            a:hover {
                text-decoration: underline;
            }

            /* Tarjetas de Métricas (KPIs) en Modo Claro */
            div[data-testid="stMetric"] {
                background-color: #FFFFFF !important;
                border: 1px solid #CBD5E1 !important;
                border-radius: 12px !important;
                padding: 1.1rem 1.25rem !important;
                box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -2px rgba(0, 0, 0, 0.05) !important;
            }
            div[data-testid="stMetricLabel"],
            div[data-testid="stMetricLabel"] *,
            div[data-testid="stMetricLabel"] p,
            div[data-testid="stMetricLabel"] label,
            div[data-testid="stMetricLabel"] span {
                color: #475569 !important;
                font-size: 0.85rem !important;
                font-weight: 700 !important;
                text-transform: uppercase !important;
                letter-spacing: 0.03em !important;
            }
            div[data-testid="stMetricValue"],
            div[data-testid="stMetricValue"] *,
            div[data-testid="stMetricValue"] div {
                color: #1E3A8A !important;
                font-size: 1.85rem !important;
                font-weight: 800 !important;
            }
            div[data-testid="stMetricDelta"],
            div[data-testid="stMetricDelta"] * {
                font-weight: 600 !important;
            }

            /* Alertas y Callouts en Modo Claro */
            div[data-testid="stAlert"] {
                border-radius: 10px !important;
                padding: 0.8rem 1.1rem !important;
                background-color: #F8FAFC !important;
                border: 1px solid #CBD5E1 !important;
            }
            div[data-testid="stAlert"] > div {
                background-color: transparent !important;
            }
            div[data-testid="stAlert"] p,
            div[data-testid="stAlert"] span,
            div[data-testid="stAlert"] div {
                color: #0F172A !important;
                font-weight: 500 !important;
            }

            /* Info Alert (Azul Suave con Borde y Texto Azul Marino) */
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentInfo"]),
            div[data-testid="stAlert"]:has([aria-label="info"]),
            div[data-testid="stAlert"] [data-testid="stNotificationContentInfo"] {
                background-color: #EFF6FF !important;
                border: 1px solid #BFDBFE !important;
            }
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentInfo"]) p,
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentInfo"]) span,
            div[data-testid="stAlert"] [data-testid="stNotificationContentInfo"] p {
                color: #1E40AF !important;
            }

            /* Warning Alert (Ámbar Suave con Borde y Texto Marrón/Ámbar) */
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentWarning"]),
            div[data-testid="stAlert"]:has([aria-label="warning"]),
            div[data-testid="stAlert"] [data-testid="stNotificationContentWarning"] {
                background-color: #FFFBEB !important;
                border: 1px solid #FDE68A !important;
            }
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentWarning"]) p,
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentWarning"]) span,
            div[data-testid="stAlert"] [data-testid="stNotificationContentWarning"] p {
                color: #92400E !important;
            }

            /* Success Alert (Verde Esmeralda Suave) */
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentSuccess"]),
            div[data-testid="stAlert"]:has([aria-label="success"]),
            div[data-testid="stAlert"] [data-testid="stNotificationContentSuccess"] {
                background-color: #F0FDF4 !important;
                border: 1px solid #BBF7D0 !important;
            }
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentSuccess"]) p,
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentSuccess"]) span,
            div[data-testid="stAlert"] [data-testid="stNotificationContentSuccess"] p {
                color: #166534 !important;
            }

            /* Error Alert (Rojo Coral Suave) */
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentError"]),
            div[data-testid="stAlert"]:has([aria-label="error"]),
            div[data-testid="stAlert"] [data-testid="stNotificationContentError"] {
                background-color: #FEF2F2 !important;
                border: 1px solid #FECACA !important;
            }
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentError"]) p,
            div[data-testid="stAlert"]:has([data-testid="stNotificationContentError"]) span,
            div[data-testid="stAlert"] [data-testid="stNotificationContentError"] p {
                color: #991B1B !important;
            }

            /* Pestañas (Tabs) en Modo Claro */
            .stTabs [data-baseweb="tab-list"] {
                border-bottom: 2px solid #E2E8F0 !important;
                gap: 0.5rem !important;
            }
            .stTabs [data-baseweb="tab"] {
                color: #475569 !important;
                font-weight: 600 !important;
                font-size: 0.95rem !important;
                padding: 0.6rem 1.2rem !important;
                border-radius: 6px 6px 0 0 !important;
            }
            .stTabs [data-baseweb="tab"]:hover {
                color: #1E3A8A !important;
                background-color: #F8FAFC !important;
            }
            .stTabs [aria-selected="true"] {
                color: #1E3A8A !important;
                font-weight: 700 !important;
                border-bottom: 3px solid #1E3A8A !important;
                background-color: transparent !important;
            }

            /* Desplegables (Expanders) en Modo Claro */
            div[data-testid="stExpander"] {
                background-color: #FFFFFF !important;
                border: 1px solid #CBD5E1 !important;
                border-radius: 10px !important;
                box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04) !important;
            }
            div[data-testid="stExpander"] summary {
                color: #0F172A !important;
                font-weight: 600 !important;
            }
            div[data-testid="stExpander"] summary:hover {
                color: #1E3A8A !important;
            }
            div[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
                background-color: #FFFFFF !important;
                color: #1E293B !important;
            }

            /* Tablas y DataFrames en Modo Claro */
            .stDataFrame,
            div[data-testid="stTable"],
            div[data-testid="stDataFrame"],
            div[data-testid="stTable"] table {
                background-color: #FFFFFF !important;
                border: 1px solid #CBD5E1 !important;
                border-radius: 8px !important;
                color: #0F172A !important;
            }
            table th {
                background-color: #F1F5F9 !important;
                color: #0F172A !important;
                font-weight: 700 !important;
                border-bottom: 2px solid #CBD5E1 !important;
                padding: 0.75rem 1rem !important;
            }
            table td {
                background-color: #FFFFFF !important;
                color: #1E293B !important;
                border-bottom: 1px solid #E2E8F0 !important;
                padding: 0.6rem 1rem !important;
            }
            table tr:nth-child(even) td {
                background-color: #F8FAFC !important;
            }

            /* Formularios, Selects e Inputs en Modo Claro */
            div[data-testid="stWidgetLabel"] label,
            div[data-testid="stWidgetLabel"] p,
            div[data-testid="stWidgetLabel"] span {
                color: #0F172A !important;
                font-weight: 600 !important;
                font-size: 0.95rem !important;
            }
            div[data-baseweb="input"] > input,
            div[data-baseweb="base-input"] > input,
            div[data-baseweb="select"] > div {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
                border: 1px solid #CBD5E1 !important;
                border-radius: 6px !important;
            }
            div[data-baseweb="popover"],
            ul[data-baseweb="menu"] {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
                border: 1px solid #CBD5E1 !important;
                box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1) !important;
            }
            li[data-baseweb="menu-item"] {
                color: #0F172A !important;
            }
            li[data-baseweb="menu-item"]:hover {
                background-color: #EFF6FF !important;
                color: #1E3A8A !important;
            }

            /* Etiquetas / Filtros Multiselect */
            span[data-baseweb="tag"] {
                background-color: #EFF6FF !important;
                color: #1E40AF !important;
                border: 1px solid #BFDBFE !important;
                font-weight: 600 !important;
                border-radius: 6px !important;
            }
            span[data-baseweb="tag"] span {
                color: #1E40AF !important;
            }
            span[data-baseweb="tag"] svg {
                fill: #1E40AF !important;
            }

            /* Botones de Acción */
            button[kind="primary"],
            div[data-testid="stFormSubmitButton"] > button {
                background-color: #1E3A8A !important;
                color: #FFFFFF !important;
                font-weight: 600 !important;
                border: none !important;
                border-radius: 8px !important;
                padding: 0.55rem 1.25rem !important;
                box-shadow: 0 2px 4px rgba(30, 58, 138, 0.2) !important;
                transition: background-color 0.2s ease !important;
            }
            button[kind="primary"]:hover,
            div[data-testid="stFormSubmitButton"] > button:hover {
                background-color: #172554 !important;
                color: #FFFFFF !important;
            }
            button[kind="secondary"] {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
                border: 1px solid #CBD5E1 !important;
                font-weight: 600 !important;
                border-radius: 8px !important;
                transition: all 0.2s ease !important;
            }
            button[kind="secondary"]:hover {
                background-color: #F8FAFC !important;
                border-color: #94A3B8 !important;
                color: #1E3A8A !important;
            }
        </style>
        """

    st.markdown(css, unsafe_allow_html=True)


def render_sidebar_controls():
    """Renderiza los selectores globales de Idioma y Tema en la barra lateral con estética cuidada."""
    st.sidebar.markdown(f"### {t('sidebar_settings_header')}")

    # 1. Selector de Idioma (ES / EN)
    current_lang = get_current_lang()
    lang_opts = ["🇪🇸 Español", "🇬🇧 English"]
    lang_idx = 0 if current_lang == "es" else 1

    selected_lang_str = st.sidebar.radio(
        label=t("lang_selector_label"),
        options=lang_opts,
        index=lang_idx,
        horizontal=True,
        key="global_lang_radio"
    )
    new_lang = "es" if "Español" in selected_lang_str else "en"
    if new_lang != current_lang:
        set_lang(new_lang)
        st.rerun()

    # 2. Selector de Tema (Claro / Oscuro)
    current_theme = get_current_theme()
    theme_opts = [t("theme_light"), t("theme_dark")]
    theme_idx = 0 if current_theme == "light" else 1

    selected_theme_str = st.sidebar.radio(
        label=t("theme_selector_label"),
        options=theme_opts,
        index=theme_idx,
        horizontal=True,
        key="global_theme_radio"
    )
    new_theme = "light" if "Light" in selected_theme_str or "Claro" in selected_theme_str else "dark"
    if new_theme != current_theme:
        set_theme(new_theme)
        st.rerun()

    st.sidebar.markdown("---")


def setup_page_ui(page_title: str | None = None, page_icon: str = "🤰"):
    """Configura la página, inyecta estilos y renderiza controles globales."""
    inject_theme_css()
    render_sidebar_controls()
