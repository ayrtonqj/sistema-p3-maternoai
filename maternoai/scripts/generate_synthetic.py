"""
Script ejecutable para generar la cohorte sintética de MaternoAI (≥ 50,000 registros),
ejecutar el pipeline ETL completo hasta data/processed/train.parquet,
e imprimir el perfil analítico (n, faltantes, prevalencias).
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

from maternoai.config import PROCESSED_DATA_DIR, RANDOM_SEED
from maternoai.db.connection import SessionLocal, init_db
from maternoai.db.models import (
    Auditoria,
    ControlPrenatal,
    Gestacion,
    MujerAnonimizada,
    Nacimiento,
)
from maternoai.etl.cleaner import clean_cohort_data
from maternoai.etl.features import prepare_features
from maternoai.etl.outcomes import extract_outcomes
from maternoai.etl.synthetic_generator import generate_synthetic_cohort

logger = logging.getLogger("maternoai.scripts.generate")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main():
    logger.info("=== FASE 1: GENERACIÓN DE DATOS Y PIPELINE ETL MATERNOAI ===")
    
    # 1. Asegurar base de datos inicializada
    init_db()

    # 2. Generar cohorte sintética protocolizada (50,000 registros)
    df_raw = generate_synthetic_cohort(n_samples=50000, save_parquet=True)

    # 3. Limpieza y manejo de faltantes
    df_clean, missing_report = clean_cohort_data(df_raw)

    # 4. Preparar características y desenlaces
    X, feature_cols = prepare_features(df_clean)
    y, sub_outcomes = extract_outcomes(df_clean)

    # 5. Guardar conjunto procesado completo y train.parquet
    train_parquet_path = PROCESSED_DATA_DIR / "train.parquet"
    df_processed = df_clean.copy()
    for col in X.columns:
        if col not in df_processed.columns:
            df_processed[col] = X[col]
    df_processed.to_parquet(train_parquet_path, index=False)
    logger.info("Dataset procesado guardado en: %s", train_parquet_path)

    # 6. Opcional: Insertar muestra estratificada representativa en DB para vistas rápidas
    logger.info("Sincronizando muestra representativa (2,000 díadas) en base de datos...")
    db = SessionLocal()
    try:
        # Verificar si ya existen registros
        existing_count = db.query(MujerAnonimizada).count()
        if existing_count < 2000:
            sample_df = df_clean.head(2000)
            for _, row in sample_df.iterrows():
                m = MujerAnonimizada(
                    id_madre=row["id_madre"],
                    hash_identificador=row["hash_identificador"],
                    edad_materna=int(row["edad_materna"]),
                    area_residencia=row["area_residencia"],
                    departamento=row["departamento"],
                    region_natural=row["region_natural"],
                    altitud_msnm=float(row["altitud_msnm"]),
                    quintil_riqueza=int(row["quintil_riqueza"]),
                    nivel_educativo=row["nivel_educativo"],
                    lengua_materna=row["lengua_materna"],
                    tipo_seguro=row["tipo_seguro"],
                    vivienda_servicios_basicos=int(row["vivienda_servicios_basicos"]),
                )
                db.add(m)
                db.flush()

                g = Gestacion(
                    id_gestacion=row["id_gestacion"],
                    id_madre=row["id_madre"],
                    anio_gestacion=2024,
                    paridad_previa=int(row["paridad_previa"]),
                    periodo_intergenesico_meses=int(row["periodo_intergenesico_meses"]),
                    periodo_intergenesico_corto=int(row["periodo_intergenesico_corto"]),
                    antecedente_cesarea=int(row["antecedente_cesarea"]),
                    anemia_gestacional=int(row["anemia_gestacional"]),
                )
                db.add(g)
                db.flush()

                c = ControlPrenatal(
                    id_control=row["id_control"],
                    id_gestacion=row["id_gestacion"],
                    numero_controles_total=int(row["numero_controles_total"]),
                    semana_primer_control=int(row["semana_primer_control"]),
                    inicio_tardio=int(row["inicio_tardio"]),
                    control_inadecuado=int(row["control_inadecuado"]),
                    lugar_atencion="Centro de Salud / Hospital MINSA",
                    distancia_minutos=float(row["distancia_minutos"]),
                )
                db.add(c)

                n = Nacimiento(
                    id_nacimiento=row["id_nacimiento"],
                    id_gestacion=row["id_gestacion"],
                    id_madre=row["id_madre"],
                    peso_gramos=float(row["peso_gramos"]),
                    bajo_peso_nacer=int(row["bajo_peso_nacer"]),
                    edad_gestacional_semanas=float(row["edad_gestacional_semanas"]),
                    parto_pretermino=int(row["parto_pretermino"]),
                    riesgo_compuesto=int(row["riesgo_compuesto"]),
                )
                db.add(n)

            audit = Auditoria(
                id_auditoria=f"AUD-GEN-{RANDOM_SEED}",
                tabla_afectada="mujeres_anonimizadas,gestaciones,controles_prenatales,nacimientos",
                operacion="INSERT",
                registro_id="COHORT-2000",
                usuario_o_proceso="generate_synthetic.py",
                detalle_json='{"status": "Sample seeded successfully", "records": 2000}',
            )
            db.add(audit)
            db.commit()
            logger.info("2,000 díadas madre-hijo insertadas exitosamente en la base de datos.")
    except Exception as e:
        db.rollback()
        logger.error("Error al persistir muestra en base de datos: %s", e)
    finally:
        db.close()

    # 7. Imprimir Perfil Epidemiológico Verificable
    print("\n" + "=" * 60)
    print("           PERFIL EPIDEMIOLÓGICO Y RESUMEN ETL")
    print("=" * 60)
    print(f"Total registros generados (N):       {len(df_clean):,}")
    print(f"Número de características (p):       {len(feature_cols)}")
    print(f"Prevalencia Riesgo Compuesto:        {y.mean()*100:.2f}% ({y.sum():,} casos)")
    print(f"Prevalencia Bajo Peso al Nacer:      {df_clean['bajo_peso_nacer'].mean()*100:.2f}%")
    print(f"Prevalencia Parto Pretérmino:        {df_clean['parto_pretermino'].mean()*100:.2f}%")
    print(f"Prevalencia CPN Inadecuado (<6):     {df_clean['control_inadecuado'].mean()*100:.2f}%")
    print(f"Proporción de Población Rural:       {df_clean['area_residencia_rural'].mean()*100:.2f}%")
    print("-" * 60)
    print("Variables con Imputación de Faltantes:")
    for k, v in missing_report.items():
        print(f"  • {k}: {v['null_count']} valores ({v['percentage']}%)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
