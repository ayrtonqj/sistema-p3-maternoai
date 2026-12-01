"""
Generador de cohorte sintética de díadas madre-hijo (≥ 50,000 registros).
Basado en distribuciones empíricas de la ENDES Perú, con modelado de determinantes
sociales, disparidad territorial, tasas de faltantes realistas y etiquetado explícito como SINTÉTICO.
"""

from __future__ import annotations

import hashlib
import logging

import numpy as np
import pandas as pd
from faker import Faker

from maternoai.config import RANDOM_SEED, SYNTHETIC_DATA_DIR

logger = logging.getLogger("maternoai.etl.synthetic")
logging.basicConfig(level=logging.INFO)

fake = Faker("es_ES")
Faker.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DEPARTAMENTOS_REGION = {
    "Costa": ["Tumbes", "Piura", "Lambayeque", "La Libertad", "Ancash", "Ica", "Arequipa", "Moquegua", "Tacna"],
    "Sierra": ["Cajamarca", "Huánuco", "Pasco", "Junín", "Huancavelica", "Ayacucho", "Apurímac", "Cusco", "Puno"],
    "Selva": ["Loreto", "San Martín", "Ucayali", "Madre de Dios", "Amazonas"],
    "Lima": ["Lima Metropolitana", "Callao"]
}


def generate_synthetic_cohort(n_samples: int = 50000, save_parquet: bool = True) -> pd.DataFrame:
    """
    Genera un DataFrame con n_samples registros simulados que reproducen la estructura
    epidemiológica y de determinantes sociales de la ENDES.
    """
    logger.info("Iniciando generación de cohorte sintética de %d registros...", n_samples)

    # 1. Macro-región
    regiones = ["Costa", "Sierra", "Selva", "Lima"]
    prob_regiones = [0.32, 0.35, 0.15, 0.18]
    region_natural = np.random.choice(regiones, size=n_samples, p=prob_regiones)

    # Departamento condicionado a región
    departamento = []
    for reg in region_natural:
        depto_opts = DEPARTAMENTOS_REGION[reg]
        departamento.append(np.random.choice(depto_opts))
    departamento = np.array(departamento)

    # 2. Área de residencia (probabilidad de ruralidad condicionada a región)
    # Lima ~ 1% rural; Costa ~ 20% rural; Sierra ~ 55% rural; Selva ~ 50% rural
    p_rural_map = {"Lima": 0.01, "Costa": 0.20, "Sierra": 0.55, "Selva": 0.50}
    area_residencia = []
    area_residencia_rural = []
    for reg in region_natural:
        is_rural = np.random.rand() < p_rural_map[reg]
        area_residencia.append("Rural" if is_rural else "Urbana")
        area_residencia_rural.append(1 if is_rural else 0)
    area_residencia = np.array(area_residencia)
    area_residencia_rural = np.array(area_residencia_rural)

    # 3. Altitud (msnm)
    altitud_msnm = np.zeros(n_samples)
    for i, reg in enumerate(region_natural):
        if reg == "Costa" or reg == "Lima":
            altitud_msnm[i] = np.random.uniform(0, 300)
        elif reg == "Selva":
            altitud_msnm[i] = np.random.uniform(120, 850)
        else:  # Sierra
            altitud_msnm[i] = np.random.uniform(1800, 4200)

    # 4. Quintil de riqueza (1 a 5). Rural tiene mayor probabilidad de Q1 y Q2
    quintil_riqueza = np.zeros(n_samples, dtype=int)
    for i, is_r in enumerate(area_residencia_rural):
        if is_r == 1:
            # Sesgado hacia pobreza
            quintil_riqueza[i] = np.random.choice([1, 2, 3, 4, 5], p=[0.45, 0.30, 0.15, 0.08, 0.02])
        else:
            # Sesgado hacia clase media/alta
            quintil_riqueza[i] = np.random.choice([1, 2, 3, 4, 5], p=[0.08, 0.17, 0.25, 0.28, 0.22])

    # 5. Nivel educativo
    # 'Sin educación', 'Primaria', 'Secundaria', 'Superior'
    nivel_educativo = []
    educacion_num = []
    for q, is_r in zip(quintil_riqueza, area_residencia_rural):
        if is_r == 1 or q <= 2:
            p_edu = [0.12, 0.38, 0.42, 0.08]
        else:
            p_edu = [0.02, 0.12, 0.50, 0.36]
        choice = np.random.choice([0, 1, 2, 3], p=p_edu)
        labels = ["Sin educación", "Primaria", "Secundaria", "Superior"]
        educacion_num.append(choice)
        nivel_educativo.append(labels[choice])
    nivel_educativo = np.array(nivel_educativo)
    educacion_num = np.array(educacion_num)

    # 6. Lengua materna: Castellano vs Originaria (Quechua/Aimara/Amazónica)
    lengua_materna = []
    lengua_originaria = []
    for reg, is_r in zip(region_natural, area_residencia_rural):
        if reg == "Sierra" and is_r == 1:
            p_orig = 0.58
        elif reg == "Selva" and is_r == 1:
            p_orig = 0.35
        elif reg == "Sierra" and is_r == 0:
            p_orig = 0.15
        else:
            p_orig = 0.03
        is_orig = np.random.rand() < p_orig
        lengua_materna.append("Originaria" if is_orig else "Castellano")
        lengua_originaria.append(1 if is_orig else 0)
    lengua_materna = np.array(lengua_materna)
    lengua_originaria = np.array(lengua_originaria)

    # 7. Tipo de seguro (SIS, EsSalud, Privado, Ninguno)
    tipo_seguro = []
    for q, is_r in zip(quintil_riqueza, area_residencia_rural):
        if is_r == 1 or q <= 2:
            seg = np.random.choice(["SIS", "EsSalud", "Ninguno", "Privado"], p=[0.85, 0.08, 0.06, 0.01])
        else:
            seg = np.random.choice(["SIS", "EsSalud", "Privado", "Ninguno"], p=[0.30, 0.45, 0.18, 0.07])
        tipo_seguro.append(seg)
    tipo_seguro = np.array(tipo_seguro)

    # 8. Acceso a servicios básicos en vivienda (agua y saneamiento)
    vivienda_servicios_basicos = []
    for q, is_r in zip(quintil_riqueza, area_residencia_rural):
        p_serv = 0.95 - (0.35 * is_r) - (0.10 * (5 - q))
        p_serv = max(0.10, min(0.98, p_serv))
        vivienda_servicios_basicos.append(1 if np.random.rand() < p_serv else 0)
    vivienda_servicios_basicos = np.array(vivienda_servicios_basicos)

    # 9. Edad materna (15 a 49 años)
    edad_materna = np.random.normal(loc=27.5, scale=6.8, size=n_samples)
    edad_materna = np.clip(np.round(edad_materna), 15, 49).astype(int)

    # 10. Paridad previa (0 a 8)
    paridad_previa = []
    for age in edad_materna:
        if age < 20:
            p_par = [0.82, 0.16, 0.02, 0.0, 0.0]
        elif age < 30:
            p_par = [0.38, 0.42, 0.15, 0.04, 0.01]
        else:
            p_par = [0.15, 0.35, 0.30, 0.14, 0.06]
        par = np.random.choice([0, 1, 2, 3, 4], p=p_par)
        paridad_previa.append(par)
    paridad_previa = np.array(paridad_previa)

    # 11. Periodo intergenésico
    periodo_intergenesico_meses = np.zeros(n_samples, dtype=int)
    periodo_intergenesico_corto = np.zeros(n_samples, dtype=int)
    for i, par in enumerate(paridad_previa):
        if par > 0:
            meses = int(np.clip(np.random.gamma(shape=3.0, scale=12.0), 6, 96))
            periodo_intergenesico_meses[i] = meses
            periodo_intergenesico_corto[i] = 1 if meses < 24 else 0

    # 12. Antecedente de cesárea previa
    antecedente_cesarea = np.zeros(n_samples, dtype=int)
    for i, par in enumerate(paridad_previa):
        if par > 0:
            p_ces = 0.28 if area_residencia_rural[i] == 0 else 0.14
            antecedente_cesarea[i] = 1 if np.random.rand() < p_ces else 0

    # 13. Anemia gestacional (0: Normal, 1: Leve, 2: Moderada/Severa)
    # Afectada por ruralidad, pobreza, altitud
    anemia_gestacional = []
    for i in range(n_samples):
        score = 0.25 + 0.15 * area_residencia_rural[i] + 0.05 * (5 - quintil_riqueza[i]) + 0.00005 * altitud_msnm[i]
        p_mod_sev = min(0.35, score * 0.4)
        p_leve = min(0.40, score * 0.6)
        p_norm = max(0.20, 1.0 - p_mod_sev - p_leve)
        p_norm = 1.0 - p_mod_sev - p_leve
        choice = np.random.choice([0, 1, 2], p=[p_norm, p_leve, p_mod_sev])
        anemia_gestacional.append(choice)
    anemia_gestacional = np.array(anemia_gestacional)

    # 14. Distancia al establecimiento de salud (minutos)
    distancia_minutos = []
    for is_r, reg in zip(area_residencia_rural, region_natural):
        if is_r == 0:
            dist = np.random.exponential(scale=18.0) + 5.0
        elif reg == "Selva":
            dist = np.random.exponential(scale=75.0) + 20.0
        else:
            dist = np.random.exponential(scale=55.0) + 15.0
        distancia_minutos.append(round(min(360.0, dist), 1))
    distancia_minutos = np.array(distancia_minutos)

    # 15. Controles prenatales y semana de inicio
    # Menos controles en zonas rurales y distancias largas
    numero_controles_total = []
    semana_primer_control = []
    inicio_tardio = []
    control_inadecuado = []
    for is_r, dist, q in zip(area_residencia_rural, distancia_minutos, quintil_riqueza):
        mean_cpn = 8.5 - (1.8 * is_r) - (0.01 * min(dist, 120)) + (0.3 * q)
        cpn = int(np.clip(np.round(np.random.normal(loc=mean_cpn, scale=2.5)), 0, 18))
        numero_controles_total.append(cpn)
        control_inadecuado.append(1 if cpn < 6 else 0)

        # Semana inicio: adecuada <= 14 semanas
        mean_start = 12.0 + (3.5 * is_r) + (0.02 * min(dist, 120)) - (0.5 * q)
        start_wk = int(np.clip(np.round(np.random.normal(loc=mean_start, scale=4.0)), 4, 34))
        semana_primer_control.append(start_wk)
        inicio_tardio.append(1 if start_wk > 14 else 0)

    numero_controles_total = np.array(numero_controles_total)
    control_inadecuado = np.array(control_inadecuado)
    semana_primer_control = np.array(semana_primer_control)
    inicio_tardio = np.array(inicio_tardio)

    # 16. Desenlaces neonatales y Riesgo Compuesto Observable
    # Logit latent risk function
    logits = (
        -2.5
        + 0.65 * control_inadecuado
        + 0.40 * inicio_tardio
        + 0.50 * (anemia_gestacional >= 1).astype(int)
        + 0.35 * (anemia_gestacional == 2).astype(int)
        + 0.40 * area_residencia_rural
        + 0.25 * (quintil_riqueza <= 2).astype(int)
        + 0.35 * ((edad_materna < 18) | (edad_materna > 35)).astype(int)
        + 0.30 * antecedente_cesarea
        + 0.35 * periodo_intergenesico_corto
        + 0.001 * np.clip(distancia_minutos, 0, 180)
    )
    prob_riesgo = 1.0 / (1.0 + np.exp(-logits))
    riesgo_compuesto = (np.random.rand(n_samples) < prob_riesgo).astype(int)

    # Componentes observables: bajo peso (<2500g) y prematurez (<37 semanas)
    bajo_peso_nacer = []
    peso_gramos = []
    parto_pretermino = []
    edad_gestacional_semanas = []

    for r, ane, cpn_inad in zip(riesgo_compuesto, anemia_gestacional, control_inadecuado):
        p_bp = 0.38 if r == 1 else 0.04
        is_bp = 1 if np.random.rand() < p_bp else 0
        bajo_peso_nacer.append(is_bp)

        if is_bp:
            peso = np.random.uniform(1600.0, 2480.0)
        else:
            peso = np.random.normal(loc=3250.0, scale=380.0)
            peso = np.clip(peso, 2500.0, 4500.0)
        peso_gramos.append(round(peso, 1))

        p_pret = 0.32 if r == 1 else 0.05
        is_pret = 1 if np.random.rand() < p_pret else 0
        parto_pretermino.append(is_pret)

        if is_pret:
            eg = np.random.uniform(30.0, 36.5)
        else:
            eg = np.random.normal(loc=39.2, scale=1.1)
            eg = np.clip(eg, 37.0, 41.5)
        edad_gestacional_semanas.append(round(eg, 1))

    bajo_peso_nacer = np.array(bajo_peso_nacer)
    peso_gramos = np.array(peso_gramos)
    parto_pretermino = np.array(parto_pretermino)
    edad_gestacional_semanas = np.array(edad_gestacional_semanas)

    # Identificadores anonimizados
    id_madre = [f"MADRE-{i+1:06d}" for i in range(n_samples)]
    hash_identificador = [hashlib.sha256(f"INV03-{i}-{RANDOM_SEED}".encode()).hexdigest()[:24] for i in range(n_samples)]
    id_gestacion = [f"GEST-{i+1:06d}" for i in range(n_samples)]
    id_control = [f"CPN-{i+1:06d}" for i in range(n_samples)]
    id_nacimiento = [f"NAC-{i+1:06d}" for i in range(n_samples)]

    df = pd.DataFrame({
        "id_madre": id_madre,
        "hash_identificador": hash_identificador,
        "id_gestacion": id_gestacion,
        "id_control": id_control,
        "id_nacimiento": id_nacimiento,
        "edad_materna": edad_materna,
        "area_residencia": area_residencia,
        "area_residencia_rural": area_residencia_rural,
        "departamento": departamento,
        "region_natural": region_natural,
        "altitud_msnm": altitud_msnm,
        "quintil_riqueza": quintil_riqueza,
        "nivel_educativo": nivel_educativo,
        "educacion_num": educacion_num,
        "lengua_materna": lengua_materna,
        "lengua_originaria": lengua_originaria,
        "tipo_seguro": tipo_seguro,
        "vivienda_servicios_basicos": vivienda_servicios_basicos,
        "paridad_previa": paridad_previa,
        "periodo_intergenesico_meses": periodo_intergenesico_meses,
        "periodo_intergenesico_corto": periodo_intergenesico_corto,
        "antecedente_cesarea": antecedente_cesarea,
        "anemia_gestacional": anemia_gestacional,
        "distancia_minutos": distancia_minutos,
        "numero_controles_total": numero_controles_total,
        "semana_primer_control": semana_primer_control,
        "inicio_tardio": inicio_tardio,
        "control_inadecuado": control_inadecuado,
        "peso_gramos": peso_gramos,
        "bajo_peso_nacer": bajo_peso_nacer,
        "edad_gestacional_semanas": edad_gestacional_semanas,
        "parto_pretermino": parto_pretermino,
        "riesgo_compuesto": riesgo_compuesto,
        "es_sintetico": 1,
        "fuente": "MaternoAI Synthetic Generator (INV-03 Protocol)"
    })

    # Introducir patrón realista de valores faltantes (MCAR / MAR) en 2% a 4% de variables no críticas
    missing_indices_dist = np.random.choice(n_samples, size=int(0.03 * n_samples), replace=False)
    df.loc[missing_indices_dist, "distancia_minutos"] = np.nan

    missing_indices_alt = np.random.choice(n_samples, size=int(0.02 * n_samples), replace=False)
    df.loc[missing_indices_alt, "altitud_msnm"] = np.nan

    if save_parquet:
        out_path = SYNTHETIC_DATA_DIR / "synthetic_cohort_50k.parquet"
        df.to_parquet(out_path, index=False)
        logger.info("Cohorte sintética guardada exitosamente en %s (%d filas)", out_path, len(df))

    return df


if __name__ == "__main__":
    generate_synthetic_cohort()
