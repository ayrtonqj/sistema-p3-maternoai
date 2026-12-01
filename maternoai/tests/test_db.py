from sqlalchemy import inspect, text

from maternoai.db.connection import SessionLocal, engine, init_db
from maternoai.db.models import DatasetModel, Metrica, ModeloML


def test_db_engine():
    assert engine is not None
    with engine.connect() as conn:
        res = conn.execute(text("SELECT 1")).scalar()
        assert res == 1


def test_nine_tables_exist():
    init_db()
    insp = inspect(engine)
    tables = insp.get_table_names()
    expected = [
        "mujeres_anonimizadas",
        "gestaciones",
        "controles_prenatales",
        "nacimientos",
        "datasets",
        "experimentos",
        "modelos",
        "metricas",
        "auditoria"
    ]
    for t in expected:
        assert t in tables, f"Falta la tabla {t}"


def test_seed_datasets_exist():
    db = SessionLocal()
    try:
        datasets = db.query(DatasetModel).all()
        assert len(datasets) >= 1
    finally:
        db.close()


def test_models_and_metrics_persisted():
    db = SessionLocal()
    try:
        models = db.query(ModeloML).all()
        assert len(models) >= 5, "Deben existir al menos los 5 modelos M1 a M5"
        metrics = db.query(Metrica).all()
        assert len(metrics) >= 5, "Deben existir métricas registradas para cada modelo"
    finally:
        db.close()
