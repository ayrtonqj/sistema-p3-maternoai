@echo off
echo =====================================================================
echo Iniciando MaternoAI Fullstack (FastAPI :8000 + React :5173)
echo Para Streamlit tradicional (:8501), ejecute run_app.bat
echo =====================================================================
start "MaternoAI FastAPI" cmd /k "%~dp0run_api.bat"
start "MaternoAI React" cmd /k "%~dp0run_frontend.bat"
