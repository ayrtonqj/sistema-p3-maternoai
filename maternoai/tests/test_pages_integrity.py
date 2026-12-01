import ast

import pytest

from maternoai.config import PROJECT_ROOT

PAGES = [
    "Home.py",
    "pages/01_dashboard.py",
    "pages/02_controles_prenatales.py",
    "pages/03_vulnerabilidad.py",
    "pages/04_comparacion_modelos.py",
    "pages/05_xai.py",
    "pages/06_analisis_territorial.py",
    "pages/07_reportes_cientificos.py",
    "pages/08_exportacion.py",
    "pages/09_entrenamiento_modelos.py",
]


@pytest.mark.parametrize("page_rel_path", PAGES)
def test_streamlit_page_syntax(page_rel_path):
    page_path = PROJECT_ROOT / "app" / "streamlit" / page_rel_path
    assert page_path.exists(), f"El archivo {page_path} debe existir"
    content = page_path.read_text(encoding="utf-8")
    ast.parse(content, filename=str(page_path))
    compiled = compile(content, str(page_path), "exec")
    assert compiled is not None
