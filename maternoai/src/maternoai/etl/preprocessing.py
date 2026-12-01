"""
Preprocesamiento libre de fuga de información (Data Leakage Prevention) para MaternoAI.
Construye pipelines de scikit-learn ajustados estrictamente dentro de cada pliegue de entrenamiento.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from maternoai.config import FEATURE_COLUMNS

# Columnas prohibidas en X porque representan o derivan directamente de desenlaces neonatales
FORBIDDEN_OUTCOME_LEAK_COLS = {
    "peso_gramos",
    "edad_gestacional_semanas",
    "bajo_peso_nacer",
    "parto_pretermino",
    "morbilidad_neonatal",
    "riesgo_compuesto",
    "control_inadecuado",
}

TARGET_SPECIFIC_LEAKAGE: dict[str, set[str]] = {
    "control_inadecuado": {"numero_controles_total", "semana_primer_control", "inicio_tardio", "anemia_gestacional"},
    "bajo_peso_nacer": {"peso_gramos", "numero_controles_total", "semana_primer_control", "inicio_tardio", "anemia_gestacional"},
    "parto_pretermino": {"edad_gestacional_semanas", "numero_controles_total", "semana_primer_control", "inicio_tardio", "anemia_gestacional"},
    "morbilidad_neonatal": {
        "peso_gramos",
        "edad_gestacional_semanas",
        "bajo_peso_nacer",
        "parto_pretermino",
        "numero_controles_total",
        "semana_primer_control",
        "inicio_tardio",
        "anemia_gestacional",
    },
    "riesgo_compuesto": set(),
}

CONTINUOUS_FEATURES = [
    "edad_materna",
    "altitud_msnm",
    "paridad_previa",
    "periodo_intergenesico_meses",
    "numero_controles_total",
    "semana_primer_control",
    "distancia_minutos",
    "talla_materna_cm",
]

ORDINAL_BINARY_FEATURES = [
    "area_residencia_rural",
    "quintil_riqueza",
    "educacion_num",
    "lengua_originaria",
    "periodo_intergenesico_corto",
    "antecedente_cesarea",
    "anemia_gestacional",
    "anemia_gestacional_diag",
    "embarazo_multiple",
    "perdida_gestacional_previa",
    "embarazo_no_deseado",
    "inicio_tardio",
    "vivienda_servicios_basicos",
    "region_Costa",
    "region_Sierra",
    "region_Selva",
    "region_Lima",
    "seguro_SIS",
    "seguro_EsSalud",
    "seguro_Privado",
    "seguro_Ninguno",
]


def compute_file_sha256(filepath: Path) -> str:
    """Calcula el hash SHA-256 de un archivo de dataset para trazabilidad TRIPOD+AI."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_leakage_free_features(
    available_cols: list[str],
    target_col: str,
    requested_features: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """
    Filtra las columnas predictoras válidas eliminando cualquier variable con fuga
    respecto a `target_col`. Retorna (valid_features, excluded_features).
    """
    base_features = requested_features if requested_features is not None else list(FEATURE_COLUMNS)
    forbidden = FORBIDDEN_OUTCOME_LEAK_COLS | TARGET_SPECIFIC_LEAKAGE.get(target_col, set())

    valid = [c for c in base_features if c in available_cols and c not in forbidden]
    excluded = [c for c in available_cols if c in forbidden]
    if not valid:
        raise ValueError("No quedaron características válidas tras el filtrado de fuga.")
    return valid, excluded


def build_preprocessor(
    feature_cols: list[str],
    scaler_type: str = "robust",
    imputer_type: str = "median",
    add_missing_indicators: bool = True,
) -> ColumnTransformer:
    """
    Construye un ColumnTransformer reproducible para M1-M5.
    - Variables continuas: imputación (mediana o KNN) + bandera opcional de missingness + escalado.
    - Variables ordinales/binarias: imputación por moda.
    """
    cont_cols = [c for c in CONTINUOUS_FEATURES if c in feature_cols]
    disc_cols = [c for c in feature_cols if c not in cont_cols]

    if imputer_type == "knn":
        num_imputer = KNNImputer(n_neighbors=5, add_indicator=add_missing_indicators)
    else:
        num_imputer = SimpleImputer(strategy="median", add_indicator=add_missing_indicators)

    scaler = RobustScaler() if scaler_type == "robust" else StandardScaler()

    num_pipe = Pipeline([
        ("imputer", num_imputer),
        ("scaler", scaler),
    ])

    disc_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    transformers = []
    if cont_cols:
        transformers.append(("num", num_pipe, cont_cols))
    if disc_cols:
        transformers.append(("disc", disc_pipe, disc_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def summarize_missingness(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Genera un resumen de valores faltantes por columna para auditoría TRIPOD+AI."""
    total = max(len(df), 1)
    rows = []
    for col in columns:
        if col in df.columns:
            n_miss = int(df[col].isna().sum())
            if n_miss > 0:
                rows.append({
                    "variable": col,
                    "faltantes": n_miss,
                    "porcentaje": round((n_miss / total) * 100, 2),
                })
    return pd.DataFrame(rows)
