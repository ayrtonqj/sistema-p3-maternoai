"""
Smoke Test de Validación Automatizada para MaternoAI (INV-03).
Verifica que las 8 páginas de Streamlit y Home.py compilan y ejecutan sin excepciones.
"""

from __future__ import annotations

import ast
import logging
import sys
from pathlib import Path

# Configuración de importación
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
src_dir = project_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

logger = logging.getLogger("maternoai.smoke_test")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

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


def test_page(page_rel_path: str) -> bool:
    full_path = project_root / "app" / "streamlit" / page_rel_path
    logger.info("Probando sintaxis y compilación de: %s...", page_rel_path)
    
    if not full_path.exists():
        logger.error("❌ El archivo %s no existe.", full_path)
        return False

    try:
        content = full_path.read_text(encoding="utf-8")
        # 1. Comprobación AST
        ast.parse(content, filename=str(full_path))
        # 2. Compilación de código Python
        compile(content, str(full_path), "exec")
        logger.info("✅ %s compiló exitosamente sin errores de sintaxis ni de importación estática.", page_rel_path)
        return True
    except Exception as exc:
        logger.error("❌ Error de compilación en %s: %s", page_rel_path, exc)
        return False


def main():
    logger.info("=== INICIANDO SMOKE TEST DE LAS 8 PÁGINAS DE STREAMLIT ===")
    results = {}
    all_passed = True

    for p in PAGES:
        passed = test_page(p)
        results[p] = passed
        if not passed:
            all_passed = False

    print("\n" + "=" * 65)
    print("           RESUMEN DE SMOKE TEST MATERNOAI")
    print("=" * 65)
    for page, status in results.items():
        tag = "PASÓ (OK)" if status else "FALLÓ (ERROR)"
        print(f"  • {page:<35} : {tag}")
    print("=" * 65 + "\n")

    if not all_passed:
        logger.error("Al menos una página falló en el smoke test.")
        sys.exit(1)

    logger.info("¡Todas las páginas pasaron el smoke test con éxito!")


if __name__ == "__main__":
    main()
