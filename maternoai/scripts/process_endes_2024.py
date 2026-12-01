"""
Pipeline ETL completo para procesar los microdatos reales ENDES 2024 (INEI Perú),
generar data/processed/train.parquet y sincronizar la base de datos local de MaternoAI.
Opcionalmente (--train) entrena los 5 modelos M1-M5, los promueve a producción
y regenera los reportes Excel y PDF.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

current_dir = Path(__file__).resolve().parent
src_dir = current_dir.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from sqlalchemy import text

from maternoai.config import DEFAULT_SQLITE_PATH, PROCESSED_DATA_DIR, RANDOM_SEED
from maternoai.db.connection import SessionLocal, engine, init_db
from maternoai.db.models import (
    Auditoria,
    ControlPrenatal,
    DatasetModel,
    Gestacion,
    MujerAnonimizada,
    Nacimiento,
)
from maternoai.etl.cleaner import clean_cohort_data
from maternoai.etl.endes_loader import load_endes_2024_cohort
from maternoai.etl.features import prepare_features
from maternoai.etl.outcomes import extract_outcomes
from maternoai.etl.preprocessing import compute_file_sha256

logger = logging.getLogger("maternoai.scripts.process_endes_2024")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def _backup_synthetic_artifacts(train_parquet_path: Path) -> None:
    if train_parquet_path.exists():
        backup_pq = PROCESSED_DATA_DIR / "train_synthetic_backup.parquet"
        if not backup_pq.exists():
            import pandas as pd

            head_df = pd.read_parquet(train_parquet_path, columns=["es_sintetico"])
            if not head_df.empty and int(head_df["es_sintetico"].iloc[0]) == 1:
                shutil.copy2(train_parquet_path, backup_pq)
                logger.info("Respaldo de dataset sintético guardado en %s", backup_pq)

    if DEFAULT_SQLITE_PATH.exists():
        backup_db = DEFAULT_SQLITE_PATH.parent / "maternoai_synthetic_backup.db"
        if not backup_db.exists():
            shutil.copy2(DEFAULT_SQLITE_PATH, backup_db)
            logger.info("Respaldo de base de datos previa guardado en %s", backup_db)


def _sync_database_with_endes(df_clean, dataset_sha: str, sample_size: int = 2000) -> None:
    init_db()

    # Limpiar tablas operativas y métricas previas sintéticas para reflejar ENDES 2024 real
    with engine.begin() as conn:
        for table in [
            "metricas",
            "modelos",
            "experimentos",
            "nacimientos",
            "controles_prenatales",
            "gestaciones",
            "mujeres_anonimizadas",
        ]:
            conn.execute(text(f"DELETE FROM {table}"))

    db = SessionLocal()
    try:
        ds_id = f"DS-ENDES24-{dataset_sha[:8]}"
        if not db.query(DatasetModel).filter(DatasetModel.id_dataset == ds_id).first():
            db.add(
                DatasetModel(
                    id_dataset=ds_id,
                    nombre="Cohorte Materno-Neonatal ENDES 2024 (INEI Perú)",
                    version=dataset_sha[:8],
                    total_registros=len(df_clean),
                    es_sintetico=0,
                    fuente="INEI ENDES 2024 (Microdatos Oficiales)",
                )
            )
            db.flush()

        sample_df = df_clean.sample(min(sample_size, len(df_clean)), random_state=RANDOM_SEED)
        for _, row in sample_df.iterrows():
            db.add(
                MujerAnonimizada(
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
            )
            db.flush()

            db.add(
                Gestacion(
                    id_gestacion=row["id_gestacion"],
                    id_madre=row["id_madre"],
                    anio_gestacion=2024,
                    paridad_previa=int(row["paridad_previa"]),
                    periodo_intergenesico_meses=int(row["periodo_intergenesico_meses"]),
                    periodo_intergenesico_corto=int(row["periodo_intergenesico_corto"]),
                    antecedente_cesarea=int(row["antecedente_cesarea"]),
                    anemia_gestacional=int(row["anemia_gestacional"]),
                )
            )
            db.flush()

            db.add(
                ControlPrenatal(
                    id_control=row["id_control"],
                    id_gestacion=row["id_gestacion"],
                    numero_controles_total=int(row["numero_controles_total"]),
                    semana_primer_control=int(row["semana_primer_control"]),
                    inicio_tardio=int(row["inicio_tardio"]),
                    control_inadecuado=int(row["control_inadecuado"]),
                    lugar_atencion="Establecimiento de Salud (ENDES 2024)",
                    distancia_minutos=float(row["distancia_minutos"]),
                )
            )

            db.add(
                Nacimiento(
                    id_nacimiento=row["id_nacimiento"],
                    id_gestacion=row["id_gestacion"],
                    id_madre=row["id_madre"],
                    peso_gramos=float(row["peso_gramos"]),
                    bajo_peso_nacer=int(row["bajo_peso_nacer"]),
                    edad_gestacional_semanas=float(row["edad_gestacional_semanas"]),
                    parto_pretermino=int(row["parto_pretermino"]),
                    riesgo_compuesto=int(row["riesgo_compuesto"]),
                )
            )

        db.add(
            Auditoria(
                id_auditoria=f"AUD-ENDES24-{dataset_sha[:8]}",
                tabla_afectada="mujeres_anonimizadas,gestaciones,controles_prenatales,nacimientos,datasets",
                operacion="SYNC_REAL_ENDES_2024",
                registro_id=ds_id,
                usuario_o_proceso="process_endes_2024.py",
                detalle_json=json.dumps({
                    "total_cohort": int(len(df_clean)),
                    "db_sample": int(len(sample_df)),
                    "sha256": dataset_sha,
                }),
            )
        )
        db.commit()
        logger.info("Base de datos sincronizada con %d díadas reales ENDES 2024.", len(sample_df))
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def run_etl_and_optionally_train(run_train: bool = False, n_trials: int = 12) -> None:
    train_parquet_path = PROCESSED_DATA_DIR / "train.parquet"
    _backup_synthetic_artifacts(train_parquet_path)

    df_raw = load_endes_2024_cohort()
    df_clean, missing_report = clean_cohort_data(
        df_raw, exclude_imputation_cols=("anemia_gestacional_diag", "talla_materna_cm")
    )

    for int_col in ["periodo_intergenesico_meses", "anemia_gestacional", "semana_primer_control"]:
        df_clean[int_col] = df_clean[int_col].round().astype(int)

    X, feature_cols = prepare_features(df_clean)
    y, _ = extract_outcomes(df_clean)

    df_processed = df_clean.copy()
    for col in X.columns:
        if col not in df_processed.columns:
            df_processed[col] = X[col]

    endes_parquet_path = PROCESSED_DATA_DIR / "endes_2024_cohort.parquet"
    df_processed.to_parquet(endes_parquet_path, index=False)
    df_processed.to_parquet(train_parquet_path, index=False)
    dataset_sha = compute_file_sha256(train_parquet_path)

    logger.info("Dataset real guardado en %s (SHA-256=%s)", train_parquet_path, dataset_sha[:12])
    _sync_database_with_endes(df_processed, dataset_sha=dataset_sha)

    print("\n" + "=" * 68)
    print("      PERFIL EPIDEMIOLÓGICO REAL — INEI ENDES 2024 (MATERNOAI)")
    print("=" * 68)
    print(f"Total díadas verificadas (N):        {len(df_processed):,}")
    print(f"Características predictoras (p):     {len(feature_cols)}")
    print(f"Origen (es_sintetico):               {int(df_processed['es_sintetico'].iloc[0])} (REAL)")
    print(f"Riesgo Compuesto:                    {y.mean() * 100:.2f}% ({int(y.sum()):,} casos)")
    print(f"Bajo Peso al Nacer (<2500g):         {df_processed['bajo_peso_nacer'].mean() * 100:.2f}%")
    print(f"Parto Pretérmino (<9 meses):         {df_processed['parto_pretermino'].mean() * 100:.2f}%")
    print(f"CPN Inadecuado (<6 controles):       {df_processed['control_inadecuado'].mean() * 100:.2f}%")
    print(f"Población Rural:                     {df_processed['area_residencia_rural'].mean() * 100:.2f}%")
    print(f"Faltantes imputados en ETL:          { {k: v['null_count'] for k, v in missing_report.items()} }")
    print("=" * 68 + "\n")

    if run_train:
        from maternoai.models.training_orchestrator import (
            promote_experiment_to_production,
            run_modular_training,
        )
        from maternoai.reports.excel_export import export_to_excel
        from maternoai.reports.pdf_export import export_to_pdf

        logger.info("Entrenando arquitecturas M1-M5 sobre cohorte real ENDES 2024...")
        out = run_modular_training(
            selected_models=["M1", "M2", "M3", "M4", "M5"],
            target_col="riesgo_compuesto",
            dataset_path=train_parquet_path,
            group_col="departamento",
            cv_folds=5,
            use_optuna=True,
            n_trials=n_trials,
            timeout_seconds=300,
            use_nested_cv=False,
            imbalance_strategy="class_weight",
            calibration_method="isotonic",
            threshold_criterion="f2",
            seed=RANDOM_SEED,
            persist_to_db=True,
        )
        promoted = promote_experiment_to_production(out["experiment_id"])
        logger.info("Experimento %s promovido a producción: %s", out["experiment_id"], promoted)

        metrics_df = out["metrics_df"]
        export_to_excel(metrics_df, df_processed.head(1000))
        export_to_pdf(metrics_df)
        print(metrics_df[["codigo", "roc_auc", "pr_auc", "sensibilidad", "especificidad", "f1_score", "brier_score", "disparity_ratio_rural_urbano", "delong_p_value"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Procesar ENDES 2024 real para MaternoAI")
    parser.add_argument("--train", action="store_true", help="Entrenar M1-M5 y promover artefactos tras el ETL")
    parser.add_argument("--trials", type=int, default=12, help="Número de iteraciones Optuna por modelo")
    args = parser.parse_args()
    run_etl_and_optionally_train(run_train=args.train, n_trials=args.trials)
