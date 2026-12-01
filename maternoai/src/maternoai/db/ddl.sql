-- DDL: 9 Entidades MaternoAI (PostgreSQL & SQLite compatible)
-- INV-03: Predicción de complicaciones maternas y neonatales

-- 1. Tabla de Mujeres Anonimizadas
CREATE TABLE IF NOT EXISTS mujeres_anonimizadas (
    id_madre VARCHAR(64) PRIMARY KEY,
    hash_identificador VARCHAR(128) NOT NULL UNIQUE,
    edad_materna INTEGER NOT NULL,
    area_residencia VARCHAR(20) NOT NULL, -- 'Urbana', 'Rural'
    departamento VARCHAR(50) NOT NULL,
    region_natural VARCHAR(30) NOT NULL, -- 'Costa', 'Sierra', 'Selva', 'Lima Metropolitana'
    altitud_msnm NUMERIC(6,1) NOT NULL DEFAULT 0.0,
    quintil_riqueza INTEGER NOT NULL CHECK (quintil_riqueza BETWEEN 1 AND 5),
    nivel_educativo VARCHAR(30) NOT NULL, -- 'Sin educación', 'Primaria', 'Secundaria', 'Superior'
    lengua_materna VARCHAR(30) NOT NULL, -- 'Castellano', 'Originaria'
    tipo_seguro VARCHAR(30) NOT NULL, -- 'SIS', 'EsSalud', 'Privado', 'Ninguno'
    vivienda_servicios_basicos INTEGER NOT NULL DEFAULT 1, -- 0: No, 1: Sí
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_mujeres_depto ON mujeres_anonimizadas(departamento);
CREATE INDEX IF NOT EXISTS idx_mujeres_area ON mujeres_anonimizadas(area_residencia);
CREATE INDEX IF NOT EXISTS idx_mujeres_region ON mujeres_anonimizadas(region_natural);

-- 2. Tabla de Gestaciones
CREATE TABLE IF NOT EXISTS gestaciones (
    id_gestacion VARCHAR(64) PRIMARY KEY,
    id_madre VARCHAR(64) NOT NULL REFERENCES mujeres_anonimizadas(id_madre) ON DELETE CASCADE,
    anio_gestacion INTEGER NOT NULL,
    paridad_previa INTEGER NOT NULL DEFAULT 0,
    periodo_intergenesico_meses INTEGER DEFAULT 0,
    periodo_intergenesico_corto INTEGER DEFAULT 0, -- 0: No, 1: Sí (< 24 meses)
    antecedente_cesarea INTEGER NOT NULL DEFAULT 0, -- 0: No, 1: Sí
    anemia_gestacional INTEGER NOT NULL DEFAULT 0, -- 0: Normal, 1: Leve, 2: Moderada/Severa
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_gestaciones_madre ON gestaciones(id_madre);

-- 3. Tabla de Controles Prenatales
CREATE TABLE IF NOT EXISTS controles_prenatales (
    id_control VARCHAR(64) PRIMARY KEY,
    id_gestacion VARCHAR(64) NOT NULL REFERENCES gestaciones(id_gestacion) ON DELETE CASCADE,
    numero_controles_total INTEGER NOT NULL,
    semana_primer_control INTEGER NOT NULL,
    inicio_tardio INTEGER NOT NULL DEFAULT 0, -- 1 si > 14 sem
    control_inadecuado INTEGER NOT NULL DEFAULT 0, -- 1 si < 6 controles
    lugar_atencion VARCHAR(50) DEFAULT 'Establecimiento de Salud',
    distancia_minutos NUMERIC(6,1) NOT NULL DEFAULT 30.0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_cpn_gestacion ON controles_prenatales(id_gestacion);

-- 4. Tabla de Nacimientos y Desenlaces
CREATE TABLE IF NOT EXISTS nacimientos (
    id_nacimiento VARCHAR(64) PRIMARY KEY,
    id_gestacion VARCHAR(64) NOT NULL REFERENCES gestaciones(id_gestacion) ON DELETE CASCADE,
    id_madre VARCHAR(64) NOT NULL REFERENCES mujeres_anonimizadas(id_madre) ON DELETE CASCADE,
    fecha_nacimiento DATE,
    sexo_recien_nacido VARCHAR(10) DEFAULT 'Indeterminado',
    peso_gramos NUMERIC(6,1) NOT NULL,
    bajo_peso_nacer INTEGER NOT NULL DEFAULT 0, -- 1 si < 2500g
    edad_gestacional_semanas NUMERIC(4,1) NOT NULL,
    parto_pretermino INTEGER NOT NULL DEFAULT 0, -- 1 si < 37 semanas
    complicaciones_reportadas VARCHAR(255) DEFAULT 'Ninguna',
    riesgo_compuesto INTEGER NOT NULL DEFAULT 0, -- 1 si vulnerable observable
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_nacimientos_gestacion ON nacimientos(id_gestacion);
CREATE INDEX IF NOT EXISTS idx_nacimientos_madre ON nacimientos(id_madre);
CREATE INDEX IF NOT EXISTS idx_nacimientos_riesgo ON nacimientos(riesgo_compuesto);

-- 5. Tabla de Datasets
CREATE TABLE IF NOT EXISTS datasets (
    id_dataset VARCHAR(64) PRIMARY KEY,
    nombre VARCHAR(100) NOT NULL,
    descripcion TEXT,
    version VARCHAR(20) NOT NULL DEFAULT '1.0.0',
    total_registros INTEGER NOT NULL,
    es_sintetico INTEGER NOT NULL DEFAULT 0, -- 0: Real, 1: Sintético
    fuente VARCHAR(100) NOT NULL,
    fecha_creacion TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    file_path VARCHAR(255)
);

-- 6. Tabla de Experimentos
CREATE TABLE IF NOT EXISTS experimentos (
    id_experimento VARCHAR(64) PRIMARY KEY,
    codigo_exp VARCHAR(50) NOT NULL UNIQUE,
    nombre VARCHAR(100) NOT NULL,
    descripcion TEXT,
    dataset_id VARCHAR(64) REFERENCES datasets(id_dataset),
    metodo_particion VARCHAR(100) NOT NULL,
    fecha_ejecucion TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    seed INTEGER NOT NULL DEFAULT 42,
    notas TEXT
);

-- 7. Tabla de Modelos
CREATE TABLE IF NOT EXISTS modelos (
    id_modelo VARCHAR(64) PRIMARY KEY,
    codigo VARCHAR(10) NOT NULL, -- M1, M2, M3, M4, M5
    nombre VARCHAR(100) NOT NULL,
    tipo VARCHAR(50) NOT NULL, -- 'Individual', 'Híbrido'
    algoritmo VARCHAR(100) NOT NULL,
    hiperparametros TEXT, -- JSON
    artefacto_path VARCHAR(255),
    experimento_id VARCHAR(64) REFERENCES experimentos(id_experimento) ON DELETE CASCADE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_modelos_exp ON modelos(experimento_id);

-- 8. Tabla de Métricas
CREATE TABLE IF NOT EXISTS metricas (
    id_metrica VARCHAR(64) PRIMARY KEY,
    modelo_id VARCHAR(64) NOT NULL REFERENCES modelos(id_modelo) ON DELETE CASCADE,
    split VARCHAR(20) NOT NULL, -- 'Validation', 'Test'
    roc_auc NUMERIC(6,4) NOT NULL,
    pr_auc NUMERIC(6,4) NOT NULL,
    sensibilidad NUMERIC(6,4) NOT NULL,
    especificidad NUMERIC(6,4) NOT NULL,
    f1_score NUMERIC(6,4) NOT NULL,
    brier_score NUMERIC(6,4) NOT NULL,
    balanced_accuracy NUMERIC(6,4) NOT NULL,
    disparity_ratio_rural_urbano NUMERIC(6,4) DEFAULT 1.0,
    delong_p_value NUMERIC(8,6),
    mcnemar_p_value NUMERIC(8,6),
    fecha_evaluacion TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_metricas_modelo ON metricas(modelo_id);

-- 9. Tabla de Auditoría
CREATE TABLE IF NOT EXISTS auditoria (
    id_auditoria VARCHAR(64) PRIMARY KEY,
    tabla_afectada VARCHAR(50) NOT NULL,
    operacion VARCHAR(20) NOT NULL, -- 'INSERT', 'UPDATE', 'DELETE', 'EXPERIMENT_RUN'
    registro_id VARCHAR(64),
    usuario_o_proceso VARCHAR(100) NOT NULL,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    detalle_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_auditoria_tabla ON auditoria(tabla_afectada);
