# ==============================================================================
# MaternoAI (INV-03) - Makefile de Automatización de Tareas
# ==============================================================================

PYTHON ?= python
PIP ?= pip

.PHONY: help setup data train app test smoke lint clean

help:
	@echo "Comandos disponibles en MaternoAI:"
	@echo "  make setup   - Inicializa entorno, tablas relacionales (9 entidades) y datos de seed"
	@echo "  make data    - Genera la cohorte sintética (>=50,000 registros) y ejecuta el pipeline ETL"
	@echo "  make train   - Entrena los modelos M1 a M5, persiste métricas e imprime tabla comparativa"
	@echo "  make app     - Despliega la aplicación Streamlit en el puerto 8501"
	@echo "  make test    - Ejecuta la suite de pruebas unitarias e integración con pytest"
	@echo "  make smoke   - Ejecuta el smoke test de validación de las 8 páginas de Streamlit"
	@echo "  make lint    - Ejecuta el linter Ruff para garantizar calidad de código"

setup:
	@echo "Inicializando Base de Datos de MaternoAI..."
	$(PYTHON) -c "import sys; sys.path.insert(0, 'src'); from maternoai.db.connection import init_db; init_db()"

data:
	@echo "Generando cohorte y procesando datos..."
	$(PYTHON) scripts/generate_synthetic.py

train:
	@echo "Ejecutando benchmarking completo de modelos M1 a M5..."
	$(PYTHON) scripts/train_all.py

app:
	@echo "Levantando plataforma Streamlit MaternoAI en http://localhost:8501 ..."
	streamlit run app/streamlit/Home.py --server.port 8501

test:
	@echo "Ejecutando pruebas unitarias e integración..."
	$(PYTHON) -m pytest tests -v

smoke:
	@echo "Ejecutando smoke test sobre las 8 páginas..."
	$(PYTHON) scripts/smoke_test.py

lint:
	@echo "Ejecutando análisis de código con Ruff..."
	ruff check src scripts tests

clean:
	@echo "Limpiando archivos temporales..."
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
