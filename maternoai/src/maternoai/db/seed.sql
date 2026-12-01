-- SEED DATA: MaternoAI Base de Conocimiento y Experimentos Iniciales

-- 1. Datasets Iniciales
INSERT INTO datasets (id_dataset, nombre, descripcion, version, total_registros, es_sintetico, fuente, file_path)
VALUES 
('DS-ENDES-PE-2023', 'ENDES Perú 2023 Muestreo Nacional', 'Encuesta Demográfica y de Salud Familiar INEI microdatos armonizados', '2023.1', 35240, 0, 'INEI / Datos Abiertos Perú', 'data/raw/endes_2023.parquet'),
('DS-SYNTH-50K-INV03', 'Cohorte Sintética Ampliada INV-03', 'Población sintética generada por distribuciones condicionales ENDES con etiquetado explícito', '1.0.0', 50000, 1, 'MaternoAI Generator (Faker + SciPy)', 'data/synthetic/synthetic_cohort_50k.parquet')
ON CONFLICT (id_dataset) DO NOTHING;

-- 2. Experimento Base
INSERT INTO experimentos (id_experimento, codigo_exp, nombre, descripcion, dataset_id, metodo_particion, seed, notas)
VALUES 
('EXP-001', 'EXP-INV03-BENCHMARK-01', 'Benchmarking Completo M1 a M5 con Validación por Conglomerados', 'Evaluación comparativa de 5 arquitecturas con validación estratificada por departamento y ruralidad', 'DS-SYNTH-50K-INV03', 'Stratified Group K-Fold (5 folds)', 42, 'Cumplimiento de estándares TRIPOD+AI y directrices INV-03')
ON CONFLICT (id_experimento) DO NOTHING;

-- 3. Registro Inicial de Auditoría
INSERT INTO auditoria (id_auditoria, tabla_afectada, operacion, registro_id, usuario_o_proceso, detalle_json)
VALUES 
('AUD-INIT-001', 'ALL', 'INITIAL_SEED', 'SYSTEM', 'MaternoAI Setup Engine', '{"status": "Database initialized with base tables, datasets, and experiment tracking"}')
ON CONFLICT (id_auditoria) DO NOTHING;
