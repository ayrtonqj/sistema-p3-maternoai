@echo off
echo =====================================================================
echo Levantando Aplicacion MaternoAI en http://localhost:8501 ...
echo =====================================================================
set PYTHONPATH=%~dp0maternoai\src
set PYTHON_EXE=python
if exist "%~dp0maternoai\.venv\Scripts\python.exe" set PYTHON_EXE=%~dp0maternoai\.venv\Scripts\python.exe
"%PYTHON_EXE%" -m streamlit run maternoai\app\streamlit\Home.py --server.port 8501
pause
