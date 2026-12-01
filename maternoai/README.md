# 🤰 MaternoAI (INV-03)
## Sistema de Inteligencia Artificial Híbrida y Explicable para la Estratificación del Riesgo Materno-Neonatal

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![TRIPOD+AI Compliant](https://img.shields.io/badge/Guideline-TRIPOD%2BAI-success.svg)](https://www.bmj.com/content/385/bmj-2023-078378)
[![Tests Passing](https://img.shields.io/badge/Tests-35%2F35%20Passing-brightgreen.svg)]()
[![Code Style](https://img.shields.io/badge/Linter-Ruff%20Clean-black.svg)](https://github.com/astral-sh/ruff)

---

### 1. RESUMEN EJECUTIVO
**MaternoAI** es una plataforma de apoyo a la decisión clínica y vigilancia en salud pública orientada a predecir y estratificar perfiles de vulnerabilidad materno-neonatal en el Perú y América Latina. El sistema combina determinantes sociales de la salud (acceso vial, ruralidad, quintil de riqueza, nivel educativo) con antecedentes biológicos y cobertura de controles prenatales (ENDES / DHS).

Compara de forma rigurosa 5 arquitecturas:
* **M1 (Regresión Logística):** Modelo basal interpretable de referencia clínica.
* **M2 (Random Forest):** Modelo bagging para interacciones no lineales de alto orden.
* **M3 (XGBoost):** Gradient boosting optimizado para datos tabulares heterogéneos.
* **M4 (Stacking Ensemble Híbrido):** Meta-clasificador que combina las predicciones OOF de M1, M2 y M3.
* **M5 (Bayesian Network + Gradient Boosting Híbrido):** Capa probabilística de grafo causal acíclico dirigido (*pgmpy*) combinada con boosting residual.

---

### 2. QUICKSTART (< 5 MINUTOS)

#### Requisitos Previos
* Python 3.11+
* Git
* (Opcional) Docker y Docker Compose para PostgreSQL

#### Instalación y Ejecución Inmediata
```bash
# 1. Clonar o ingresar al repositorio
cd maternoai

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Inicializar Base de Datos (9 tablas + seed)
python -c "import sys; sys.path.insert(0, 'src'); from maternoai.db.connection import init_db; init_db()"
# O mediante make:
make setup

# 4. Generar cohorte y procesar datos (50,000 registros con missingness realista)
python scripts/generate_synthetic.py
# O mediante make:
make data

# 5. Entrenar y evaluar las 5 arquitecturas (M1 a M5)
python scripts/train_all.py
# O mediante make:
make train

# 6. Ejecutar tests automatizados
python -m pytest tests -v
# O mediante make:
make test

# 7. Desplegar la aplicación web interactiva (Streamlit)
streamlit run app/streamlit/Home.py --server.port 8501
# O mediante make:
make app
```

La plataforma estará inmediatamente disponible en su navegador en: **`http://localhost:8501`**

---

### 3. ARQUITECTURA DEL MONOREPO

```
maternoai/
├── app/
│   └── streamlit/
│       ├── Home.py                          # Overview general y estado del sistema
│       └── pages/
│           ├── 01_dashboard.py              # Vigilancia epidemiológica y pirámides
│           ├── 02_controles_prenatales.py   # Cobertura, inicio tardío y lejanía
│           ├── 03_vulnerabilidad.py         # Formulario clínico interactivo
│           ├── 04_comparacion_modelos.py    # ROC, PR, DCA, calibración, DeLong/McNemar
│           ├── 05_xai.py                    # Explicabilidad SHAP global y local
│           ├── 06_analisis_territorial.py   # Brechas por departamento y Fairness
│           ├── 07_reportes_cientificos.py   # Checklist y reporte TRIPOD+AI
│           └── 08_exportacion.py            # Descarga de Excel (.xlsx) y PDF
├── data/
│   ├── processed/                           # train.parquet normalizado
│   ├── raw/                                 # Microdatos de entrada
│   └── synthetic/                           # Cohorte sintética de 50,000 registros
├── docs/
│   ├── diccionario_datos.md                 # Metadatos completos de variables
│   ├── protocolo.md                         # Protocolo de 18 secciones
│   ├── README.md                            # Guía técnica
│   └── tripod_checklist.md                  # Checklist formal de 27 ítems
├── models/
│   └── artifacts/                           # Modelos serializados .joblib (m1 a m5)
├── reports/                                 # Reportes generados en PDF y Excel
├── scripts/
│   ├── generate_synthetic.py                # Generación y ETL
│   ├── smoke_test.py                        # Smoke test de las 8 páginas
│   └── train_all.py                         # Benchmarking M1 a M5
├── src/maternoai/
│   ├── config.py                            # Rutas, semillas fijas y .env
│   ├── db/
│   │   ├── connection.py                    # Engine con PostgreSQL + fallback SQLite
│   │   ├── ddl.sql                          # Esquema DDL de 9 tablas
│   │   ├── models.py                        # Modelos ORM SQLAlchemy
│   │   └── seed.sql                         # Datos de inicialización
│   ├── etl/
│   │   ├── cleaner.py                       # Imputación y control de calidad
│   │   ├── endes_loader.py                  # Conector de datos abiertos
│   │   ├── features.py                      # One-hot encoding y estandarización
│   │   ├── outcomes.py                      # Extracción de variables objetivo
│   │   └── synthetic_generator.py           # Cohorte sintética de 50k díadas
│   ├── models/
│   │   ├── base.py                          # Interfaz abstracta BaseModel
│   │   ├── fairness.py                      # Métricas de equidad territorial
│   │   ├── m1_logreg.py                     # Regresión Logística
│   │   ├── m2_rf.py                         # Random Forest
│   │   ├── m3_xgb.py                        # XGBoost
│   │   ├── m4_stacking.py                   # Stacking Ensemble
│   │   ├── m5_bayes_boost.py                # Bayesian Net + Gradient Boosting
│   │   ├── metrics.py                       # ROC, PR, Brier, DCA, Calibración
│   │   ├── stats_tests.py                   # DeLong, McNemar, Wilcoxon, Bootstrap
│   │   └── trainer.py                       # Pipeline de entrenamiento y BD
│   ├── reports/
│   │   ├── excel_export.py                  # Exportación multipestaña Excel
│   │   ├── pdf_export.py                    # ReportLab PDF formal
│   │   └── tripodb_report.py                # Generador de informe TRIPOD+AI
│   └── xai/
│       └── shap_explainer.py                # TreeSHAP / KernelSHAP
├── tests/                                   # 35 tests unitarios e integración
├── .env.example                             # Claves y configuración modelo
├── docker-compose.yml                       # Orquestación Docker con Postgres 16
├── Dockerfile.app                           # Contenedor Streamlit
├── Makefile                                 # Automatización de tareas
└── pyproject.toml                           # Configuración Ruff y metadatos
```

---

### 4. BASE DE DATOS: 9 ENTIDADES RELACIONALES
1. `mujeres_anonimizadas`: Datos demográficos seudoanonimizados (SHA-256).
2. `gestaciones`: Historia obstétrica previa, paridad, periodos intergenésicos.
3. `controles_prenatales`: Número de consultas, captación oportuna, tiempos de viaje.
4. `nacimientos`: Peso neonatal reportado, prematurez y desenlace compuesto.
5. `datasets`: Catálogo y versionado de fuentes.
6. `experimentos`: Registro formal de runs y semillas fijas.
7. `modelos`: Metadata de hiperparámetros y rutas a artefactos `.joblib`.
8. `metricas`: Rendimiento por split (ROC-AUC, PR-AUC, Brier, DeLong p).
9. `auditoria`: Trazabilidad completa de operaciones y fechas.

---

### 5. TABLA COMPARATIVA OFICIAL (TEST SET INDEPENDIENTE, N = 7,500)

| Código | Tipo | Algoritmo | ROC-AUC | PR-AUC | Sensibilidad | Especificidad | F1-Score | Brier Score | Disparity Ratio | DeLong p-value vs M1 |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1** | Individual | Logistic Regression | 0.6931 | 0.3868 | 0.6294 | 0.6565 | 0.4269 | 0.2217 | 3.5146 | Ref. Basal |
| **M2** | Individual | Random Forest | 0.6826 | 0.3686 | 0.4487 | 0.8177 | 0.4175 | 0.1912 | 13.2257 | $p = 0.002686$ |
| **M3** | Individual | XGBoost | 0.6900 | 0.3807 | 0.5965 | 0.6900 | 0.4280 | 0.2146 | 3.5651 | $p = 0.359412$ |
| **M4** | Híbrido | Stacking (RF+XGB+LR) | **0.6974** | **0.3939** | 0.0762 | 0.9845 | 0.1342 | **0.1486** | 99.5269 | $p = 0.000076$ |
| **M5** | Híbrido | BayesNet + GradBoost | 0.6957 | 0.3898 | 0.6107 | 0.6905 | **0.4362** | 0.2161 | 3.6200 | $p = 0.407069$ |

---

### 6. CUMPLIMIENTO ÉTICO Y ADVERTENCIAS
* **Regla Ética de la OMS:** Los datos agregados de la Organización Mundial de la Salud se utilizan exclusivamente como marco contextual de tendencias macro y nunca se combinan a nivel de observación individual.
* **Anonimización:** Cumplimiento estricto de la Ley N° 29733 de Protección de Datos Personales del Perú.
