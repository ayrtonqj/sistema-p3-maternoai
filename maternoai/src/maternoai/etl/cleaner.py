"""
Módulo de limpieza, validación de rangos y tratamiento de datos faltantes para MaternoAI.
Cumple con las directrices TRIPOD+AI para reporte de missingness.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger("maternoai.etl.cleaner")
logging.basicConfig(level=logging.INFO)


def clean_cohort_data(
    df: pd.DataFrame,
    exclude_imputation_cols: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, dict]:
    """
    Limpia el dataframe de la cohorte, valida rangos biológicos/clínicos e imputa
    valores faltantes documentando el reporte de missingness.
    """
    logger.info("Iniciando limpieza y tratamiento de datos faltantes (n=%d)...", len(df))
    df_clean = df.copy()

    missing_report = {}
    total_rows = len(df_clean)

    # 1. Reporte y tratamiento de valores faltantes
    for col in df_clean.columns:
        null_count = int(df_clean[col].isnull().sum())
        if null_count > 0:
            missing_pct = round((null_count / total_rows) * 100, 2)
            missing_report[col] = {"null_count": null_count, "percentage": missing_pct}
            if col in exclude_imputation_cols:
                logger.info("Variable %s: %d faltantes (%.2f%%). Preservando NaN para imputación por pliegue.", col, null_count, missing_pct)
                continue
            logger.info("Variable %s: %d faltantes (%.2f%%). Aplicando imputación...", col, null_count, missing_pct)

            # Imputación según tipo
            if pd.api.types.is_numeric_dtype(df_clean[col]):
                median_val = df_clean[col].median()
                df_clean[col] = df_clean[col].fillna(median_val)
            else:
                mode_val = df_clean[col].mode()[0]
                df_clean[col] = df_clean[col].fillna(mode_val)

    # 2. Validación de rangos biológicos admisibles
    df_clean["edad_materna"] = df_clean["edad_materna"].clip(15, 49)
    df_clean["numero_controles_total"] = df_clean["numero_controles_total"].clip(0, 30)
    df_clean["semana_primer_control"] = df_clean["semana_primer_control"].clip(2, 42)
    df_clean["paridad_previa"] = df_clean["paridad_previa"].clip(0, 15)

    if "distancia_minutos" in df_clean.columns:
        df_clean["distancia_minutos"] = df_clean["distancia_minutos"].clip(1.0, 480.0)

    logger.info("Limpieza concluida. Variables con faltantes imputadas: %d", len(missing_report))
    return df_clean, missing_report
