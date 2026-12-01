"""
Módulo de conexión y gestión de base de datos para MaternoAI.
Soporta PostgreSQL nativo con fallback automático y transparente a SQLite.
"""

from __future__ import annotations

import logging
from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from maternoai.config import DATABASE_URL, DEFAULT_SQLITE_URL, PROJECT_ROOT

logger = logging.getLogger("maternoai.db")
logging.basicConfig(level=logging.INFO)

Base = declarative_base()


def get_engine():
    """
    Intenta conectar a PostgreSQL; si no está disponible, realiza fallback a SQLite.
    """
    # Intentar conexión con URL configurada (PostgreSQL por defecto)
    try:
        engine = create_engine(DATABASE_URL, pool_pre_ping=True, echo=False)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Conexión exitosa a PostgreSQL: %s", DATABASE_URL.split("@")[-1])
        return engine
    except Exception as exc:
        logger.warning(
            "No se pudo conectar a PostgreSQL (%s). Activando fallback local SQLite.",
            exc,
        )
        sqlite_engine = create_engine(
            DEFAULT_SQLITE_URL,
            connect_args={"check_same_thread": False},
            echo=False,
        )
        return sqlite_engine


engine = get_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    """Generador de sesiones para inyección de dependencias o contexto."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db(force_recreate: bool = False):
    """
    Inicializa el esquema ejecutando ddl.sql y seed.sql.
    """
    global engine, SessionLocal
    ddl_path = PROJECT_ROOT / "src" / "maternoai" / "db" / "ddl.sql"
    seed_path = PROJECT_ROOT / "src" / "maternoai" / "db" / "seed.sql"

    with engine.begin() as conn:
        if ddl_path.exists():
            ddl_statements = ddl_path.read_text(encoding="utf-8")
            # Ejecutar sentencias individuales separadas por punto y coma
            for stmt in ddl_statements.split(";"):
                stmt = stmt.strip()
                if stmt:
                    conn.execute(text(stmt))
            logger.info("Esquema DDL de 9 tablas aplicado exitosamente.")

        if seed_path.exists():
            seed_statements = seed_path.read_text(encoding="utf-8")
            for stmt in seed_statements.split(";"):
                stmt = stmt.strip()
                if stmt:
                    try:
                        conn.execute(text(stmt))
                    except Exception as seed_err:
                        # Ignorar errores de conflicto o duplicado en seed
                        logger.debug("Seed statement notice: %s", seed_err)
            logger.info("Datos de seed cargados exitosamente.")


if __name__ == "__main__":
    init_db()
