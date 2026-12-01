"""
Cargador y transformador de microdatos oficiales ENDES (INEI Perú).
Lee los módulos CSV descargados en data/raw/endes_2024/, realiza los cruces
por hogar (HHID), mujer (CASEID) y nacimiento (MIDX/BIDX/IDX94), y mapea las
variables al esquema estandarizado de MaternoAI (INV-03).
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from maternoai.config import RAW_DATA_DIR

logger = logging.getLogger("maternoai.etl.endes")
logging.basicConfig(level=logging.INFO)

ENDES_OPEN_DATA_URL = "https://www.datosabiertos.gob.pe/api/3/action/package_search?q=ENDES"
ENDES_2024_DIR = RAW_DATA_DIR / "endes_2024"

DEPARTAMENTO_V024_MAP = {
    1: "Amazonas",
    2: "Áncash",
    3: "Apurímac",
    4: "Arequipa",
    5: "Ayacucho",
    6: "Cajamarca",
    7: "Callao",
    8: "Cusco",
    9: "Huancavelica",
    10: "Huánuco",
    11: "Ica",
    12: "Junín",
    13: "La Libertad",
    14: "Lambayeque",
    15: "Lima",
    16: "Loreto",
    17: "Madre de Dios",
    18: "Moquegua",
    19: "Pasco",
    20: "Piura",
    21: "Puno",
    22: "San Martín",
    23: "Tacna",
    24: "Tumbes",
    25: "Ucayali",
}

SREGION_MAP = {
    1: "Lima",
    2: "Costa",
    3: "Sierra",
    4: "Selva",
}

EDUCACION_MAP = {
    0: "Sin educación",
    1: "Primaria",
    2: "Secundaria",
    3: "Superior",
}

M13_MONTHS_TO_WEEKS = {
    0: 4,
    1: 4,
    2: 9,
    3: 13,
    4: 17,
    5: 22,
    6: 26,
    7: 30,
    8: 35,
    9: 39,
}

Q220A_MONTHS_TO_WEEKS = {
    5: 22.0,
    6: 26.0,
    7: 30.0,
    8: 35.0,
    9: 39.0,
}


def _find_endes_csv(base_dir: Path, filename: str) -> Path:
    matches = list(base_dir.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"No se encontró el archivo ENDES `{filename}` dentro de {base_dir}")
    return matches[0]


def _estimate_travel_minutes_from_gps(df: pd.DataFrame) -> np.ndarray:
    """
    Estima el tiempo de traslado (min) de forma determinista a partir de las
    coordenadas reales del conglomerado (LATITUDY, LONGITUDX), el tamaño de
    localidad (V026) y la macro-región natural.
    """
    lat = pd.to_numeric(df["LATITUDY"], errors="coerce").to_numpy(dtype=float)
    lon = pd.to_numeric(df["LONGITUDX"], errors="coerce").to_numpy(dtype=float)
    v026 = pd.to_numeric(df["V026"], errors="coerce").fillna(2).to_numpy(dtype=float)

    # Centros urbanos de referencia: capitales / ciudades (V026 in {0, 1})
    urban_mask = np.isin(v026, [0, 1]) & np.isfinite(lat) & np.isfinite(lon)
    if not urban_mask.any():
        return np.where(df["area_residencia_rural"].to_numpy() == 1, 75.0, 20.0)

    u_lat_rad = np.radians(lat[urban_mask])
    u_lon_rad = np.radians(lon[urban_mask])
    u_coords = np.column_stack([u_lat_rad, u_lon_rad])

    # Búsqueda por conglomerado único para eficiencia
    c_lat_rad = np.radians(lat)
    c_lon_rad = np.radians(lon)
    min_dist_km = np.zeros(len(df), dtype=float)

    # Haversine vectorizado en bloques pequeños
    earth_r = 6371.0
    batch_size = 500
    for start in range(0, len(df), batch_size):
        end = min(start + batch_size, len(df))
        la1 = c_lat_rad[start:end, None]
        lo1 = c_lon_rad[start:end, None]
        la2 = u_coords[None, :, 0]
        lo2 = u_coords[None, :, 1]
        dlat = la2 - la1
        dlon = lo2 - lo1
        a = np.sin(dlat / 2.0) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlon / 2.0) ** 2
        dist = 2.0 * earth_r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
        min_dist_km[start:end] = np.nanmin(dist, axis=1)

    base_min = np.select(
        [v026 == 0, v026 == 1, v026 == 2, v026 == 3],
        [15.0, 22.0, 32.0, 42.0],
        default=25.0,
    )
    speed_kmh = np.where(df["region_natural"].isin(["Sierra", "Selva"]).to_numpy(), 22.0, 40.0)
    est_min = base_min + (min_dist_km / speed_kmh) * 60.0
    return np.round(np.clip(est_min, 5.0, 360.0), 1)


def _derive_insurance(df: pd.DataFrame) -> np.ndarray:
    """Mapea seguro de salud prioritario desde RECH4 (SH11*) y REC94 (S413)."""
    sis = (pd.to_numeric(df["SH11C"], errors="coerce") == 1) | (
        pd.to_numeric(df["S413"], errors="coerce") == 1
    )
    essalud = (pd.to_numeric(df["SH11A"], errors="coerce") == 1) | (
        pd.to_numeric(df["SH11B"], errors="coerce") == 1
    )
    privado = (pd.to_numeric(df["SH11D"], errors="coerce") == 1) | (
        pd.to_numeric(df["SH11E"], errors="coerce") == 1
    )
    ninguno = pd.to_numeric(df["SH11Z"], errors="coerce") == 1

    return np.select(
        [privado, essalud, sis, ninguno],
        ["Privado", "EsSalud", "SIS", "Ninguno"],
        default="Ninguno",
    )


def _derive_anemia(df: pd.DataFrame) -> np.ndarray:
    """
    Combina medición objetiva ajustada por altitud (RECH5.HA57: 1=Grave, 2=Moderado,
    3=Leve, 4=Sin anemia) y antecedente de diagnóstico gestacional (REC94.QI422A_B).
    """
    ha57 = pd.to_numeric(df["HA57"], errors="coerce")
    qi_anemia = pd.to_numeric(df["QI422A_B"], errors="coerce")

    res = np.full(len(df), np.nan, dtype=float)
    res[ha57 == 4] = 0.0
    res[ha57 == 3] = 1.0
    res[ha57.isin([1, 2])] = 2.0

    # Si no tuvo anemia en la medición actual (o faltó), incorporar diagnóstico gestacional reportado
    mask_diag_only = ((ha57 == 4) | ~ha57.isin([1, 2, 3, 4])) & (qi_anemia == 1)
    res[mask_diag_only] = 1.0
    mask_no_diag = (~ha57.isin([1, 2, 3, 4])) & (qi_anemia == 2)
    res[mask_no_diag] = 0.0
    return res


def load_endes_2024_cohort(endes_dir: Path | None = None) -> pd.DataFrame:
    """
    Construye la cohorte real de díadas madre-hijo de ENDES 2024 (último nacimiento
    en los últimos 5 años por mujer entrevistada, MIDX == 1) con desenlaces verificados.
    """
    base_dir = Path(endes_dir) if endes_dir is not None else ENDES_2024_DIR
    if not base_dir.exists():
        raise FileNotFoundError(f"No existe el directorio ENDES 2024: {base_dir}")

    logger.info("Cargando módulos CSV oficiales ENDES 2024 desde %s...", base_dir)
    rec41 = pd.read_csv(_find_endes_csv(base_dir, "REC41_2024.csv"), encoding="utf-8-sig", low_memory=False)
    rec94 = pd.read_csv(_find_endes_csv(base_dir, "REC94_2024.csv"), encoding="utf-8-sig", low_memory=False)
    rec21 = pd.read_csv(_find_endes_csv(base_dir, "REC21_2024.csv"), encoding="utf-8-sig", low_memory=False)
    re223 = pd.read_csv(_find_endes_csv(base_dir, "RE223132_2024.csv"), encoding="utf-8-sig", low_memory=False)
    rec0111 = pd.read_csv(_find_endes_csv(base_dir, "REC0111_2024.csv"), encoding="utf-8-sig", low_memory=False)
    rec91 = pd.read_csv(_find_endes_csv(base_dir, "REC91_2024.csv"), encoding="utf-8-sig", low_memory=False)
    rech0 = pd.read_csv(_find_endes_csv(base_dir, "RECH0_2024.csv"), encoding="utf-8-sig", low_memory=False)
    rech4 = pd.read_csv(_find_endes_csv(base_dir, "RECH4_2024.csv"), encoding="utf-8-sig", low_memory=False)
    rech5 = pd.read_csv(_find_endes_csv(base_dir, "RECH5_2024.csv"), encoding="utf-8-sig", low_memory=False)

    # Antecedente de cesárea estrictamente previo (nacimientos anteriores MIDX > 1 de la misma madre)
    prior_cesarea = (
        rec41[rec41["MIDX"] > 1]
        .groupby("CASEID")["M17"]
        .apply(lambda s: int((pd.to_numeric(s, errors="coerce") == 1).any()))
        .rename("antecedente_cesarea_prev")
    )

    # Cohorte analítica: último nacimiento vivo por mujer (MIDX == 1) para evitar pseudo-réplica
    # y contar con preguntas completas de CPN (M13, M14)
    df = rec41[rec41["MIDX"] == 1][["CASEID", "MIDX", "M10", "M13", "M14", "M17", "M19"]].copy()
    df = df.merge(
        rec21[["CASEID", "BIDX", "B0", "BORD", "B11", "Q220A"]],
        left_on=["CASEID", "MIDX"],
        right_on=["CASEID", "BIDX"],
        how="left",
    )
    df = df.merge(
        rec94[["CASEID", "IDX94", "S413", "QI422A_B"]],
        left_on=["CASEID", "MIDX"],
        right_on=["CASEID", "IDX94"],
        how="left",
    )
    df = df.merge(prior_cesarea, on="CASEID", how="left")
    df = df.merge(re223[["CASEID", "V228"]], on="CASEID", how="left")
    df = df.merge(
        rec0111[[
            "CASEID", "HHID", "V003", "V005", "V012", "V021", "V022",
            "V024", "V025", "V026", "V040", "V106", "V113", "V116", "V131", "V190",
        ]],
        on="CASEID",
        how="left",
    )
    df = df.merge(rec91[["CASEID", "SREGION"]], on="CASEID", how="left")
    df = df.merge(rech0[["HHID", "LATITUDY", "LONGITUDX"]], on="HHID", how="left")
    df = df.merge(
        rech4[["HHID", "IDXH4", "SH11A", "SH11B", "SH11C", "SH11D", "SH11E", "SH11Z"]],
        left_on=["HHID", "V003"],
        right_on=["HHID", "IDXH4"],
        how="left",
    )
    df = df.merge(
        rech5[["HHID", "HA0", "HA3", "HA57"]],
        left_on=["HHID", "V003"],
        right_on=["HHID", "HA0"],
        how="left",
    )

    # Filtrar registros con desenlaces observables reales válidos (peso, CPN y duración gestacional)
    m19_num = pd.to_numeric(df["M19"], errors="coerce")
    m14_num = pd.to_numeric(df["M14"], errors="coerce")
    q220a_num = pd.to_numeric(df["Q220A"], errors="coerce")
    valid_outcomes = m19_num.between(500, 6000) & m14_num.between(0, 30) & q220a_num.isin([5, 6, 7, 8, 9])
    df = df[valid_outcomes].reset_index(drop=True)

    # Re-extraer series numéricas filtradas
    m19_num = pd.to_numeric(df["M19"], errors="coerce")
    m14_num = pd.to_numeric(df["M14"], errors="coerce")
    m13_num = pd.to_numeric(df["M13"], errors="coerce")
    q220a_num = pd.to_numeric(df["Q220A"], errors="coerce")
    v012_num = pd.to_numeric(df["V012"], errors="coerce").clip(15, 49)
    v024_num = pd.to_numeric(df["V024"], errors="coerce")
    v025_num = pd.to_numeric(df["V025"], errors="coerce")
    v040_num = pd.to_numeric(df["V040"], errors="coerce")
    v190_num = pd.to_numeric(df["V190"], errors="coerce")
    v106_num = pd.to_numeric(df["V106"], errors="coerce")
    v131_num = pd.to_numeric(df["V131"], errors="coerce")
    v113_num = pd.to_numeric(df["V113"], errors="coerce")
    v116_num = pd.to_numeric(df["V116"], errors="coerce")
    bord_num = pd.to_numeric(df["BORD"], errors="coerce").fillna(1)
    b11_num = pd.to_numeric(df["B11"], errors="coerce")
    sregion_num = pd.to_numeric(df["SREGION"], errors="coerce")

    area_rural = (v025_num == 2).astype(int)
    area_str = np.where(area_rural == 1, "Rural", "Urbana")
    departamento = v024_num.map(DEPARTAMENTO_V024_MAP).fillna("Lima")
    region_natural = sregion_num.map(SREGION_MAP).fillna("Costa")

    paridad_previa = (bord_num - 1).clip(0, 15).astype(int)
    periodo_inter = np.where(paridad_previa == 0, 0.0, b11_num)
    periodo_inter_corto = np.where((paridad_previa > 0) & (pd.Series(periodo_inter).between(1, 23).to_numpy()), 1, 0)

    semana_primer = m13_num.map(M13_MONTHS_TO_WEEKS).to_numpy(dtype=float)
    semana_primer = np.where(m14_num == 0, 40.0, semana_primer)
    inicio_tardio = np.where((m14_num == 0) | (semana_primer > 14), 1, 0)

    educacion_num = v106_num.clip(0, 3)
    nivel_educativo = educacion_num.map(EDUCACION_MAP).fillna("Secundaria")

    lengua_orig = v131_num.isin(range(1, 10)).astype(int)
    lengua_materna = np.where(lengua_orig == 1, "Originaria", "Castellano")

    servicios_basicos = (v113_num.isin([11, 12, 13, 21]) & v116_num.isin([11, 12, 21, 22])).astype(int)
    tipo_seguro = _derive_insurance(df)
    anemia_gest = _derive_anemia(df)
    # Anemia clínica diagnosticada durante la gestación (REC94.QI422A_B; libre de medición posparto HA57)
    qi_an = pd.to_numeric(df["QI422A_B"], errors="coerce")
    anemia_gest_diag = np.where(qi_an == 1, 1.0, np.where(qi_an == 2, 0.0, np.nan))

    # Factores basales/obstétricos pre-parto libres de fuga
    ha3_num = pd.to_numeric(df["HA3"], errors="coerce")
    talla_materna_cm = np.where(ha3_num.between(1200, 2000), ha3_num / 10.0, np.nan)
    perdida_gest_prev = (pd.to_numeric(df["V228"], errors="coerce") == 1).astype(int)
    embarazo_multiple = (pd.to_numeric(df["B0"], errors="coerce").fillna(0) > 0).astype(int)
    embarazo_no_deseado = (pd.to_numeric(df["M10"], errors="coerce") == 3).astype(int)

    # Variables de diseño muestral complejo INEI ENDES
    factor_ponderacion = (pd.to_numeric(df["V005"], errors="coerce").fillna(1_000_000.0) / 1_000_000.0).astype(float)
    conglomerado = pd.to_numeric(df["V021"], errors="coerce").fillna(-1).astype(int)
    estrato = pd.to_numeric(df["V022"], errors="coerce").fillna(-1).astype(int)

    # Estimación geográfica de distancia (agregando columnas auxiliares temporalmente)
    geo_tmp = pd.DataFrame({
        "LATITUDY": df["LATITUDY"],
        "LONGITUDX": df["LONGITUDX"],
        "V026": df["V026"],
        "area_residencia_rural": area_rural,
        "region_natural": region_natural,
    })
    distancia_min = _estimate_travel_minutes_from_gps(geo_tmp)

    # Desenlaces reales observados en ENDES
    control_inadecuado = (m14_num < 6).astype(int)
    bajo_peso_nacer = (m19_num < 2500).astype(int)
    edad_gest_sem = q220a_num.map(Q220A_MONTHS_TO_WEEKS).astype(float)
    parto_pretermino = (edad_gest_sem < 37.0).astype(int)
    morbilidad_neonatal = ((bajo_peso_nacer == 1) | (parto_pretermino == 1)).astype(int)
    riesgo_compuesto = ((bajo_peso_nacer == 1) | (parto_pretermino == 1) | (control_inadecuado == 1)).astype(int)

    n = len(df)
    caseids = df["CASEID"].astype(str).tolist()
    hashes = [hashlib.sha256(f"ENDES2024-{cid}".encode("utf-8")).hexdigest()[:24] for cid in caseids]

    cohort = pd.DataFrame({
        "id_madre": [f"MADRE-ENDES24-{i + 1:06d}" for i in range(n)],
        "hash_identificador": hashes,
        "id_gestacion": [f"GEST-ENDES24-{i + 1:06d}" for i in range(n)],
        "id_control": [f"CPN-ENDES24-{i + 1:06d}" for i in range(n)],
        "id_nacimiento": [f"NAC-ENDES24-{i + 1:06d}" for i in range(n)],
        "edad_materna": v012_num.astype(int),
        "area_residencia": area_str,
        "area_residencia_rural": area_rural.astype(int),
        "departamento": departamento,
        "region_natural": region_natural,
        "altitud_msnm": v040_num.astype(float),
        "quintil_riqueza": v190_num.astype(int),
        "nivel_educativo": nivel_educativo,
        "educacion_num": educacion_num.astype(int),
        "lengua_materna": lengua_materna,
        "lengua_originaria": lengua_orig.astype(int),
        "tipo_seguro": tipo_seguro,
        "vivienda_servicios_basicos": servicios_basicos.astype(int),
        "paridad_previa": paridad_previa,
        "periodo_intergenesico_meses": periodo_inter,
        "periodo_intergenesico_corto": periodo_inter_corto.astype(int),
        "antecedente_cesarea": df["antecedente_cesarea_prev"].fillna(0).astype(int),
        "anemia_gestacional": anemia_gest,
        "anemia_gestacional_diag": anemia_gest_diag,
        "talla_materna_cm": talla_materna_cm,
        "perdida_gestacional_previa": perdida_gest_prev,
        "embarazo_multiple": embarazo_multiple,
        "embarazo_no_deseado": embarazo_no_deseado,
        "factor_ponderacion": factor_ponderacion,
        "conglomerado": conglomerado,
        "estrato": estrato,
        "distancia_minutos": distancia_min,
        "numero_controles_total": m14_num.astype(int),
        "semana_primer_control": semana_primer,
        "inicio_tardio": inicio_tardio.astype(int),
        "control_inadecuado": control_inadecuado.astype(int),
        "peso_gramos": m19_num.astype(float),
        "bajo_peso_nacer": bajo_peso_nacer.astype(int),
        "edad_gestacional_semanas": edad_gest_sem,
        "parto_pretermino": parto_pretermino.astype(int),
        "morbilidad_neonatal": morbilidad_neonatal.astype(int),
        "riesgo_compuesto": riesgo_compuesto.astype(int),
        "es_sintetico": 0,
        "fuente": "INEI ENDES 2024 (Microdatos Oficiales)",
    })

    logger.info(
        "Cohorte real ENDES 2024 construida: %d díadas | Riesgo compuesto=%.2f%% | BPN=%.2f%% | Pretérmino=%.2f%% | CPN<6=%.2f%%",
        len(cohort),
        cohort["riesgo_compuesto"].mean() * 100,
        cohort["bajo_peso_nacer"].mean() * 100,
        cohort["parto_pretermino"].mean() * 100,
        cohort["control_inadecuado"].mean() * 100,
    )
    return cohort


def fetch_or_load_endes(force_download: bool = False) -> pd.DataFrame | None:
    """
    Carga la cohorte real ENDES 2024 si los microdatos están disponibles localmente en
    data/raw/endes_2024/; en ausencia local, intenta consultar datosabiertos.gob.pe.
    """
    if ENDES_2024_DIR.exists() and not force_download:
        try:
            return load_endes_2024_cohort(ENDES_2024_DIR)
        except Exception as exc:
            logger.warning("No se pudo construir la cohorte desde %s: %s", ENDES_2024_DIR, exc)

    local_file = RAW_DATA_DIR / "endes_raw.parquet"
    if local_file.exists() and not force_download:
        logger.info("Cargando microdatos ENDES locales desde %s", local_file)
        return pd.read_parquet(local_file)

    logger.info("Intentando conexión a datosabiertos.gob.pe para microdatos ENDES...")
    try:
        response = requests.get(ENDES_OPEN_DATA_URL, timeout=5)
        if response.status_code == 200:
            logger.info("Conexión exitosa a datosabiertos.gob.pe (ENDES disponible).")
    except Exception as exc:
        logger.warning(
            "ALERTA METODOLÓGICA: No se pudo conectar a la API externa de ENDES (%s). "
            "Activando fallback formal a cohorte sintética calibrada con distribuciones ENDES.",
            exc,
        )

    return None
