import numpy as np
import pandas as pd

from maternoai.config import FEATURE_COLUMNS
from maternoai.etl.cleaner import clean_cohort_data
from maternoai.etl.features import prepare_features
from maternoai.etl.outcomes import extract_outcomes
from maternoai.etl.synthetic_generator import generate_synthetic_cohort


def test_synthetic_cohort_generation():
    df = generate_synthetic_cohort(n_samples=200, save_parquet=False)
    assert len(df) == 200
    assert "id_madre" in df.columns
    assert "riesgo_compuesto" in df.columns
    assert df["es_sintetico"].iloc[0] == 1


def test_clean_cohort_missingness():
    df = pd.DataFrame({
        "edad_materna": [16, 25, 30, np.nan],
        "distancia_minutos": [20.0, np.nan, 45.0, 60.0],
        "numero_controles_total": [3, 8, np.nan, 6],
        "semana_primer_control": [12, 16, 14, 10],
        "paridad_previa": [0, 1, 2, 0]
    })
    df_clean, report = clean_cohort_data(df)
    assert df_clean["edad_materna"].isnull().sum() == 0
    assert df_clean["distancia_minutos"].isnull().sum() == 0
    assert "edad_materna" in report


def test_features_preparation():
    df = pd.DataFrame({
        "edad_materna": [22, 34],
        "area_residencia_rural": [1, 0],
        "altitud_msnm": [3200, 150],
        "quintil_riqueza": [1, 4],
        "educacion_num": [1, 3],
        "lengua_originaria": [1, 0],
        "paridad_previa": [2, 1],
        "periodo_intergenesico_meses": [18, 36],
        "periodo_intergenesico_corto": [1, 0],
        "antecedente_cesarea": [0, 1],
        "anemia_gestacional": [2, 0],
        "numero_controles_total": [4, 9],
        "semana_primer_control": [18, 10],
        "inicio_tardio": [1, 0],
        "distancia_minutos": [90.0, 15.0],
        "vivienda_servicios_basicos": [0, 1],
        "region_natural": ["Sierra", "Costa"],
        "tipo_seguro": ["SIS", "EsSalud"],
    })
    X, cols = prepare_features(df)
    assert X.shape[0] == 2
    assert all(c in X.columns for c in FEATURE_COLUMNS)


def test_outcomes_extraction():
    df = pd.DataFrame({
        "riesgo_compuesto": [0, 1, 1],
        "bajo_peso_nacer": [0, 1, 0],
        "parto_pretermino": [0, 0, 1],
        "control_inadecuado": [0, 1, 1],
    })
    y, subs = extract_outcomes(df)
    assert len(y) == 3
    assert y.sum() == 2
    assert "bajo_peso_nacer" in subs
