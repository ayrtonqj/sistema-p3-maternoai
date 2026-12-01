"""
Módulo de exportación avanzada a Microsoft Excel (.xlsx) para MaternoAI.
Utiliza openpyxl para formatear tablas de métricas, cohorte y equidad territorial.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from maternoai.config import REPORTS_DIR


def export_to_excel(
    metrics_df: pd.DataFrame,
    cohort_sample_df: pd.DataFrame,
    fairness_df: pd.DataFrame | None = None,
    output_path: Path | None = None,
) -> Path:
    """
    Genera un archivo Excel multipestaña con formato profesional.
    """
    if output_path is None:
        output_path = REPORTS_DIR / "reporte_maternoai_completo.xlsx"

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        metrics_df.to_excel(writer, sheet_name="Métricas_Modelos", index=False)
        cohort_sample_df.head(1000).to_excel(writer, sheet_name="Muestra_Cohorte", index=False)
        if fairness_df is not None:
            fairness_df.to_excel(writer, sheet_name="Equidad_Territorial", index=False)

    return output_path
