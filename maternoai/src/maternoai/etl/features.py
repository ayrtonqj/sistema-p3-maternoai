"""
Ingeniería de características, codificación de variables y transformación de matrices para MaternoAI.
"""

from __future__ import annotations

import logging

import pandas as pd

from maternoai.config import FEATURE_COLUMNS

logger = logging.getLogger("maternoai.etl.features")
logging.basicConfig(level=logging.INFO)


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Construye la matriz de características X estandarizada y alineada con FEATURE_COLUMNS.
    """
    df_feat = df.copy()

    # One-hot encoding de región natural si existen como categorías
    for reg in ["Costa", "Sierra", "Selva", "Lima"]:
        col_name = f"region_{reg}"
        if col_name not in df_feat.columns:
            df_feat[col_name] = (df_feat["region_natural"] == reg).astype(int)

    # One-hot encoding de tipo de seguro
    for seg in ["SIS", "EsSalud", "Privado", "Ninguno"]:
        col_name = f"seguro_{seg}"
        if col_name not in df_feat.columns:
            df_feat[col_name] = (df_feat["tipo_seguro"] == seg).astype(int)

    # Asegurar que todas las columnas de características requeridas estén presentes
    missing_features = [col for col in FEATURE_COLUMNS if col not in df_feat.columns]
    if missing_features:
        raise ValueError(f"Faltan características obligatorias en el dataset: {missing_features}")

    X = df_feat[FEATURE_COLUMNS].copy()

    logger.info("Matriz de características preparada: dimensiones %s", X.shape)
    return X, FEATURE_COLUMNS
