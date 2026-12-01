@echo off
echo =====================================================================
echo Levantando Backend FastAPI MaternoAI en http://localhost:8000 ...
echo Documentacion Swagger en http://localhost:8000/docs
echo =====================================================================
cd /d "%~dp0maternoai"
set PYTHONPATH=%~dp0maternoai;%~dp0maternoai\src
python -m uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload
pause
