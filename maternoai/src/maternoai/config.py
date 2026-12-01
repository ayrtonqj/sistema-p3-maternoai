"""
Configuración global de MaternoAI (INV-03).
Manejo de variables de entorno, rutas fijas, semillas y conexión de base de datos.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Cargar variables de entorno desde .env si existe
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Semillas reproducibles
RANDOM_SEED: int = int(os.getenv("MATERNOAI_SEED", "42"))

# Rutas de datos y artefactos
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"
ARTIFACTS_DIR = PROJECT_ROOT / "models" / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Crear directorios automáticamente
for path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, SYNTHETIC_DATA_DIR, ARTIFACTS_DIR, REPORTS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

# Configuración de Base de Datos
POSTGRES_USER = os.getenv("POSTGRES_USER", "materno_user")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "materno_pass_2026")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_DB = os.getenv("POSTGRES_DB", "maternoaidb")

DEFAULT_PG_URL = f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
DEFAULT_SQLITE_PATH = PROJECT_ROOT / "maternoai.db"
DEFAULT_SQLITE_URL = f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"

DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_PG_URL)

# Constantes de dominio de investigación INV-03
TARGET_COLUMN = "riesgo_compuesto"
PRIMARY_CLINICAL_TARGET = "morbilidad_neonatal"
ACCESS_VULNERABILITY_TARGET = "control_inadecuado"
OUTCOME_SUB_COLUMNS = ["bajo_peso_nacer", "parto_pretermino", "control_inadecuado"]

# Predictores basales y de gestación temprana estrictamente libres de fuga CPN / posparto (25 variables)
BASELINE_CLINICAL_FEATURES = [
    "edad_materna",
    "area_residencia_rural",
    "altitud_msnm",
    "quintil_riqueza",
    "educacion_num",
    "lengua_originaria",
    "paridad_previa",
    "periodo_intergenesico_meses",
    "periodo_intergenesico_corto",
    "antecedente_cesarea",
    "anemia_gestacional_diag",
    "talla_materna_cm",
    "perdida_gestacional_previa",
    "embarazo_multiple",
    "embarazo_no_deseado",
    "distancia_minutos",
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

FEATURE_COLUMNS = [
    "edad_materna",
    "area_residencia_rural",
    "altitud_msnm",
    "quintil_riqueza",
    "educacion_num",
    "lengua_originaria",
    "paridad_previa",
    "periodo_intergenesico_meses",
    "periodo_intergenesico_corto",
    "antecedente_cesarea",
    "anemia_gestacional",
    "numero_controles_total",
    "semana_primer_control",
    "inicio_tardio",
    "distancia_minutos",
    "vivienda_servicios_basicos",
    "region_Costa",
    "region_Sierra",
    "region_Selva",
    "region_Lima",
    "seguro_SIS",
    "seguro_EsSalud",
    "seguro_Privado",
    "seguro_Ninguno"
]
