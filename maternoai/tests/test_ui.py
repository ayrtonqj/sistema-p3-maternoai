import plotly.graph_objects as go

from maternoai.ui.i18n import get_current_lang, set_lang, t
from maternoai.ui.theme import apply_plotly_theme, get_current_theme, get_plotly_template, set_theme


def test_i18n_translation():
    set_lang("es")
    assert get_current_lang() == "es"
    es_title = t("home_main_header")
    assert "MaternoAI" in es_title

    set_lang("en")
    assert get_current_lang() == "en"
    en_title = t("home_main_header")
    assert "Explainable" in en_title

    # Fallback to es if key not in en
    fallback_val = t("unknown_key_xyz")
    assert fallback_val == "unknown_key_xyz"

    # Reset to es
    set_lang("es")


def test_theme_toggle_and_plotly():
    set_theme("light")
    assert get_current_theme() == "light"
    assert get_plotly_template() == "plotly_white"

    fig = go.Figure()
    apply_plotly_theme(fig)
    assert fig.layout.paper_bgcolor == "#FFFFFF"

    set_theme("dark")
    assert get_current_theme() == "dark"
    assert get_plotly_template() == "plotly_dark"

    apply_plotly_theme(fig)
    assert fig.layout.paper_bgcolor == "#161B22"

    # Reset to light
    set_theme("light")
