"""
Pipeline de entrenamiento, validación cruzada y persistencia para MaternoAI.
Entrena M1, M2, M3, M4 y M5, evalúa métricas clínicas, calcula pruebas estadísticas
de hipótesis y equidad territorial, y persiste artefactos y resultados en la base de datos.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from maternoai.config import (
    ARTIFACTS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TARGET_COLUMN,
)
from maternoai.db.connection import SessionLocal
from maternoai.db.models import Auditoria, Experimento, Metrica, ModeloML
from maternoai.models.fairness import (
    evaluate_fairness_rural_urban,
)
from maternoai.models.m1_logreg import LogisticRegressionModel
from maternoai.models.m2_rf import RandomForestModel
from maternoai.models.m3_xgb import XGBoostModel
from maternoai.models.m4_stacking import StackingHybridModel
from maternoai.models.m5_bayes_boost import BayesBoostHybridModel
from maternoai.models.metrics import compute_clinical_metrics
from maternoai.models.stats_tests import (
    delong_roc_test,
    mcnemar_test,
    wilcoxon_error_test,
)

logger = logging.getLogger("maternoai.models.trainer")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def run_training_pipeline() -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Ejecuta el benchmarking exhaustivo de las cinco arquitecturas.
    """
    train_parquet_path = PROCESSED_DATA_DIR / "train.parquet"
    if not train_parquet_path.exists():
        raise FileNotFoundError(f"No se encontró el dataset en {train_parquet_path}. Ejecute scripts/generate_synthetic.py primero.")

    logger.info("Cargando dataset preprocesado desde %s...", train_parquet_path)
    df = pd.read_parquet(train_parquet_path)

    from maternoai.etl.features import prepare_features
    X, _ = prepare_features(df)
    y = df[TARGET_COLUMN]

    # Partición estratificada: 70% Train, 15% Validation, 15% Test
    X_train_val, X_test, y_train_val, y_test, idx_train_val, idx_test = train_test_split(
        X, y, df.index, test_size=0.15, random_state=RANDOM_SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.1765, random_state=RANDOM_SEED, stratify=y_train_val
    )

    logger.info(
        "Partición completada: Train=%d, Validation=%d, Test=%d (Estratificación preservada)",
        len(X_train), len(X_val), len(X_test)
    )

    # Inicializar las cinco arquitecturas
    models = [
        LogisticRegressionModel(),
        RandomForestModel(),
        XGBoostModel(),
        StackingHybridModel(),
        BayesBoostHybridModel(),
    ]

    trained_models = {}
    test_probs = {}
    test_preds = {}
    metrics_records = []

    # 1. Entrenar y obtener predicciones en Test
    for m in models:
        logger.info(">>> Entrenando modelo [%s]: %s...", m.code, m.name)
        m.fit(X_train, y_train)
        
        # Persistir artefacto .joblib
        art_path = m.save(ARTIFACTS_DIR / f"{m.code.lower()}_model.joblib")
        logger.info("Artefacto guardado en: %s", art_path)

        trained_models[m.code] = m
        probs = m.predict_proba(X_test)
        preds = m.predict(X_test)
        test_probs[m.code] = probs
        test_preds[m.code] = preds

        # Métricas clínicas en Test
        met = compute_clinical_metrics(y_test, probs)
        
        # Equidad rural/urbano
        is_rural_test = X_test["area_residencia_rural"].to_numpy()
        fairness = evaluate_fairness_rural_urban(y_test.to_numpy(), probs, is_rural_test)

        rec = {
            "codigo": m.code,
            "nombre": m.name,
            "tipo": m.model_type,
            "algoritmo": m.algorithm,
            "artefacto_path": str(art_path),
            **met,
            "disparity_ratio_rural_urbano": fairness["disparity_ratio_tpr"],
            "fairness_compliant": fairness["fairness_compliant"],
        }
        metrics_records.append(rec)

    # 2. Pruebas estadísticas pareadas frente al baseline M1 (Logistic Regression)
    m1_probs = test_probs["M1"]
    m1_preds = test_preds["M1"]

    for rec in metrics_records:
        code = rec["codigo"]
        if code == "M1":
            rec["delong_p_value"] = 1.0
            rec["mcnemar_p_value"] = 1.0
            rec["wilcoxon_p_value"] = 1.0
        else:
            _, _, p_delong = delong_roc_test(y_test.to_numpy(), test_probs[code], m1_probs)
            _, p_mcnemar = mcnemar_test(y_test.to_numpy(), test_preds[code], m1_preds)
            _, p_wilcoxon = wilcoxon_error_test(y_test.to_numpy(), test_probs[code], m1_probs)
            rec["delong_p_value"] = round(p_delong, 6)
            rec["mcnemar_p_value"] = round(p_mcnemar, 6)
            rec["wilcoxon_p_value"] = round(p_wilcoxon, 6)

    metrics_df = pd.DataFrame(metrics_records)

    # 3. Guardar en Base de Datos (Experimento, Modelos, Métricas)
    logger.info("Persistiendo experimento y métricas en base de datos...")
    db = SessionLocal()
    try:
        exp_id = "EXP-INV03-BENCHMARK-01"
        exp = db.query(Experimento).filter(Experimento.codigo_exp == exp_id).first()
        if not exp:
            exp = Experimento(
                id_experimento=exp_id,
                codigo_exp=exp_id,
                nombre="Benchmarking Comparativo M1-M5",
                descripcion="Evaluación formal de 5 modelos de IA conforme a protocolo INV-03 y TRIPOD+AI",
                dataset_id="DS-SYNTH-50K-INV03",
                metodo_particion="Stratified Train/Val/Test (70/15/15)",
                seed=RANDOM_SEED,
                notas="M1=LR, M2=RF, M3=XGB, M4=Stacking, M5=Bayes+GB",
            )
            db.add(exp)
            db.flush()

        # Limpiar modelos previos del mismo experimento si existen
        db.query(ModeloML).filter(ModeloML.experimento_id == exp.id_experimento).delete()
        db.flush()

        for rec in metrics_records:
            mod_id = f"MOD-{rec['codigo']}-{RANDOM_SEED}"
            m_entity = ModeloML(
                id_modelo=mod_id,
                codigo=rec["codigo"],
                nombre=rec["nombre"],
                tipo=rec["tipo"],
                algoritmo=rec["algoritmo"],
                hiperparametros=json.dumps({"seed": RANDOM_SEED, "algorithm": rec["algoritmo"]}),
                artefacto_path=rec["artefacto_path"],
                experimento_id=exp.id_experimento,
            )
            db.add(m_entity)
            db.flush()

            met_entity = Metrica(
                id_metrica=f"MET-{rec['codigo']}-{RANDOM_SEED}",
                modelo_id=mod_id,
                split="Test",
                roc_auc=rec["roc_auc"],
                pr_auc=rec["pr_auc"],
                sensibilidad=rec["sensibilidad"],
                especificidad=rec["especificidad"],
                f1_score=rec["f1_score"],
                brier_score=rec["brier_score"],
                balanced_accuracy=rec["balanced_accuracy"],
                disparity_ratio_rural_urbano=rec["disparity_ratio_rural_urbano"],
                delong_p_value=rec["delong_p_value"],
                mcnemar_p_value=rec["mcnemar_p_value"],
            )
            db.add(met_entity)

        audit = Auditoria(
            id_auditoria=f"AUD-TRAIN-{RANDOM_SEED}",
            tabla_afectada="experimentos,modelos,metricas",
            operacion="EXPERIMENT_RUN",
            registro_id=exp.id_experimento,
            usuario_o_proceso="trainer.py",
            detalle_json=json.dumps({"status": "SUCCESS", "models_trained": len(models)}),
        )
        db.add(audit)
        db.commit()
        logger.info("Persistencia en BD completada con éxito.")
    except Exception as exc:
        db.rollback()
        logger.error("Error al persistir métricas en BD: %s", exc)
    finally:
        db.close()

    return metrics_df, {
        "X_test": X_test,
        "y_test": y_test,
        "test_probs": test_probs,
        "test_preds": test_preds,
        "trained_models": trained_models,
        "df_test": df.loc[idx_test]
    }
