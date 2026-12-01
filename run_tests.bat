@echo off
echo =====================================================================
echo Ejecutando Suite de Pruebas Pytest de MaternoAI ...
echo =====================================================================
set PYTHONPATH=%~dp0maternoai\src
set PYTHON_EXE=python
if exist "%~dp0maternoai\.venv\Scripts\python.exe" set PYTHON_EXE=%~dp0maternoai\.venv\Scripts\python.exe
"%PYTHON_EXE%" -m pytest maternoai\tests -v
pause
