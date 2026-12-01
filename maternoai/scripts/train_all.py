"""
Script principal de ejecución del pipeline de entrenamiento de MaternoAI (M1 a M5).
Entrena los 5 modelos, guarda artefactos, evalúa hipótesis estadísticas,
persiste métricas en BD e imprime la tabla comparativa oficial.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Agregar src al path
current_dir = Path(__file__).resolve().parent
src_dir = current_dir.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from maternoai.models.trainer import run_training_pipeline
from maternoai.reports.excel_export import export_to_excel
from maternoai.reports.pdf_export import export_to_pdf

logger = logging.getLogger("maternoai.scripts.train")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main():
    logger.info("=== FASE 2: ENTRENAMIENTO Y BENCHMARKING DE MODELOS MATERNOAI ===")

    metrics_df, test_bundle = run_training_pipeline()

    # Exportar reportes iniciales en Excel y PDF
    export_to_excel(metrics_df, test_bundle["df_test"])
    export_to_pdf(metrics_df)

    # Imprimir Tabla Comparativa Real de los 5 Modelos
    display_cols = [
        "codigo",
        "tipo",
        "roc_auc",
        "pr_auc",
        "sensibilidad",
        "especificidad",
        "f1_score",
        "brier_score",
        "disparity_ratio_rural_urbano",
        "delong_p_value",
    ]

    print("\n" + "=" * 105)
    print("                TABLA COMPARATIVA FINAL DE MODELOS (M1 - M5) EN TEST INDEPENDIENTE")
    print("=" * 105)
    header = f"{'Código':<8} {'Tipo':<12} {'ROC-AUC':<10} {'PR-AUC':<10} {'Sensib.':<10} {'Especif.':<10} {'F1':<8} {'Brier':<8} {'Disp.Ratio':<12} {'DeLong p':<10}"
    print(header)
    print("-" * 105)

    for _, r in metrics_df.iterrows():
        line = (
            f"{r['codigo']:<8} "
            f"{r['tipo']:<12} "
            f"{r['roc_auc']:<10.4f} "
            f"{r['pr_auc']:<10.4f} "
            f"{r['sensibilidad']:<10.4f} "
            f"{r['especificidad']:<10.4f} "
            f"{r['f1_score']:<8.4f} "
            f"{r['brier_score']:<8.4f} "
            f"{r['disparity_ratio_rural_urbano']:<12.4f} "
            f"{r['delong_p_value']:<10.6f}"
        )
        print(line)

    print("=" * 105)
    print("Nota: DeLong p-value compara cada modelo contra el modelo basal M1 (Regresión Logística).")
    print("      Disparity Ratio evalúa igualdad de oportunidad TPR(Rural) / TPR(Urbano).")
    print("=" * 105 + "\n")


if __name__ == "__main__":
    main()
