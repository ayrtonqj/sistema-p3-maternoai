"""
Módulo de desenlaces y objetivos clínicos observables para MaternoAI.
Diferencia formalmente el desenlace primario compuesto de los desenlaces individuales.
"""

from __future__ import annotations

import logging

import pandas as pd

from maternoai.config import OUTCOME_SUB_COLUMNS, TARGET_COLUMN

logger = logging.getLogger("maternoai.etl.outcomes")
logging.basicConfig(level=logging.INFO)


def extract_outcomes(df: pd.DataFrame) -> tuple[pd.Series, dict[str, pd.Series]]:
    """
    Extrae la variable objetivo principal (riesgo_compuesto) y el diccionario
    de desenlaces observables secundarios disponibles en ENDES.
    """
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Columna objetivo principal {TARGET_COLUMN} ausente en el dataframe.")

    y = df[TARGET_COLUMN].astype(int)

    sub_outcomes = {}
    for col in OUTCOME_SUB_COLUMNS:
        if col in df.columns:
            sub_outcomes[col] = df[col].astype(int)

    prevalencia = float(y.mean() * 100)
    logger.info("Desenlace principal '%s' extraído. Prevalencia global: %.2f%%", TARGET_COLUMN, prevalencia)

    return y, sub_outcomes
