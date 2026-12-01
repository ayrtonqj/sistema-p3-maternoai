"""
Modelos ORM de SQLAlchemy para las 9 entidades de MaternoAI (INV-03).
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Column,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from maternoai.db.connection import Base


class MujerAnonimizada(Base):
    __tablename__ = "mujeres_anonimizadas"

    id_madre = Column(String(64), primary_key=True)
    hash_identificador = Column(String(128), nullable=False, unique=True)
    edad_materna = Column(Integer, nullable=False)
    area_residencia = Column(String(20), nullable=False)
    departamento = Column(String(50), nullable=False)
    region_natural = Column(String(30), nullable=False)
    altitud_msnm = Column(Numeric(6, 1), nullable=False, default=0.0)
    quintil_riqueza = Column(Integer, nullable=False)
    nivel_educativo = Column(String(30), nullable=False)
    lengua_materna = Column(String(30), nullable=False)
    tipo_seguro = Column(String(30), nullable=False)
    vivienda_servicios_basicos = Column(Integer, nullable=False, default=1)
    created_at = Column(DateTime, default=datetime.utcnow)

    gestaciones = relationship("Gestacion", back_populates="madre", cascade="all, delete-orphan")
    nacimientos = relationship("Nacimiento", back_populates="madre", cascade="all, delete-orphan")


class Gestacion(Base):
    __tablename__ = "gestaciones"

    id_gestacion = Column(String(64), primary_key=True)
    id_madre = Column(String(64), ForeignKey("mujeres_anonimizadas.id_madre", ondelete="CASCADE"), nullable=False)
    anio_gestacion = Column(Integer, nullable=False)
    paridad_previa = Column(Integer, nullable=False, default=0)
    periodo_intergenesico_meses = Column(Integer, default=0)
    periodo_intergenesico_corto = Column(Integer, default=0)
    antecedente_cesarea = Column(Integer, nullable=False, default=0)
    anemia_gestacional = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)

    madre = relationship("MujerAnonimizada", back_populates="gestaciones")
    controles = relationship("ControlPrenatal", back_populates="gestacion", cascade="all, delete-orphan")
    nacimientos = relationship("Nacimiento", back_populates="gestacion", cascade="all, delete-orphan")


class ControlPrenatal(Base):
    __tablename__ = "controles_prenatales"

    id_control = Column(String(64), primary_key=True)
    id_gestacion = Column(String(64), ForeignKey("gestaciones.id_gestacion", ondelete="CASCADE"), nullable=False)
    numero_controles_total = Column(Integer, nullable=False)
    semana_primer_control = Column(Integer, nullable=False)
    inicio_tardio = Column(Integer, nullable=False, default=0)
    control_inadecuado = Column(Integer, nullable=False, default=0)
    lugar_atencion = Column(String(50), default="Establecimiento de Salud")
    distancia_minutos = Column(Numeric(6, 1), nullable=False, default=30.0)
    created_at = Column(DateTime, default=datetime.utcnow)

    gestacion = relationship("Gestacion", back_populates="controles")


class Nacimiento(Base):
    __tablename__ = "nacimientos"

    id_nacimiento = Column(String(64), primary_key=True)
    id_gestacion = Column(String(64), ForeignKey("gestaciones.id_gestacion", ondelete="CASCADE"), nullable=False)
    id_madre = Column(String(64), ForeignKey("mujeres_anonimizadas.id_madre", ondelete="CASCADE"), nullable=False)
    fecha_nacimiento = Column(Date, nullable=True)
    sexo_recien_nacido = Column(String(10), default="Indeterminado")
    peso_gramos = Column(Numeric(6, 1), nullable=False)
    bajo_peso_nacer = Column(Integer, nullable=False, default=0)
    edad_gestacional_semanas = Column(Numeric(4, 1), nullable=False)
    parto_pretermino = Column(Integer, nullable=False, default=0)
    complicaciones_reportadas = Column(String(255), default="Ninguna")
    riesgo_compuesto = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)

    gestacion = relationship("Gestacion", back_populates="nacimientos")
    madre = relationship("MujerAnonimizada", back_populates="nacimientos")


class DatasetModel(Base):
    __tablename__ = "datasets"

    id_dataset = Column(String(64), primary_key=True)
    nombre = Column(String(100), nullable=False)
    descripcion = Column(Text, nullable=True)
    version = Column(String(20), nullable=False, default="1.0.0")
    total_registros = Column(Integer, nullable=False)
    es_sintetico = Column(Integer, nullable=False, default=0)
    fuente = Column(String(100), nullable=False)
    fecha_creacion = Column(DateTime, default=datetime.utcnow)
    file_path = Column(String(255), nullable=True)

    experimentos = relationship("Experimento", back_populates="dataset")


class Experimento(Base):
    __tablename__ = "experimentos"

    id_experimento = Column(String(64), primary_key=True)
    codigo_exp = Column(String(50), nullable=False, unique=True)
    nombre = Column(String(100), nullable=False)
    descripcion = Column(Text, nullable=True)
    dataset_id = Column(String(64), ForeignKey("datasets.id_dataset"), nullable=True)
    metodo_particion = Column(String(100), nullable=False)
    fecha_ejecucion = Column(DateTime, default=datetime.utcnow)
    seed = Column(Integer, nullable=False, default=42)
    notas = Column(Text, nullable=True)

    dataset = relationship("DatasetModel", back_populates="experimentos")
    modelos = relationship("ModeloML", back_populates="experimento", cascade="all, delete-orphan")


class ModeloML(Base):
    __tablename__ = "modelos"

    id_modelo = Column(String(64), primary_key=True)
    codigo = Column(String(10), nullable=False)  # M1, M2, M3, M4, M5
    nombre = Column(String(100), nullable=False)
    tipo = Column(String(50), nullable=False)  # 'Individual', 'Híbrido'
    algoritmo = Column(String(100), nullable=False)
    hiperparametros = Column(Text, nullable=True)
    artefacto_path = Column(String(255), nullable=True)
    experimento_id = Column(String(64), ForeignKey("experimentos.id_experimento", ondelete="CASCADE"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    experimento = relationship("Experimento", back_populates="modelos")
    metricas = relationship("Metrica", back_populates="modelo", cascade="all, delete-orphan")


class Metrica(Base):
    __tablename__ = "metricas"

    id_metrica = Column(String(64), primary_key=True)
    modelo_id = Column(String(64), ForeignKey("modelos.id_modelo", ondelete="CASCADE"), nullable=False)
    split = Column(String(20), nullable=False)  # 'Validation', 'Test'
    roc_auc = Column(Numeric(6, 4), nullable=False)
    pr_auc = Column(Numeric(6, 4), nullable=False)
    sensibilidad = Column(Numeric(6, 4), nullable=False)
    especificidad = Column(Numeric(6, 4), nullable=False)
    f1_score = Column(Numeric(6, 4), nullable=False)
    brier_score = Column(Numeric(6, 4), nullable=False)
    balanced_accuracy = Column(Numeric(6, 4), nullable=False)
    disparity_ratio_rural_urbano = Column(Numeric(6, 4), default=1.0)
    delong_p_value = Column(Numeric(8, 6), nullable=True)
    mcnemar_p_value = Column(Numeric(8, 6), nullable=True)
    fecha_evaluacion = Column(DateTime, default=datetime.utcnow)

    modelo = relationship("ModeloML", back_populates="metricas")


class Auditoria(Base):
    __tablename__ = "auditoria"

    id_auditoria = Column(String(64), primary_key=True)
    tabla_afectada = Column(String(50), nullable=False)
    operacion = Column(String(20), nullable=False)
    registro_id = Column(String(64), nullable=True)
    usuario_o_proceso = Column(String(100), nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)
    detalle_json = Column(Text, nullable=True)
