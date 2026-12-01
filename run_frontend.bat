@echo off
echo =====================================================================
echo Levantando Frontend React MaternoAI en http://localhost:5173 ...
echo =====================================================================
cd /d "%~dp0maternoai\app\frontend"
npm run dev
pause
