@echo off
setlocal
rem Demarre l'API puis l'interface, chacune dans sa fenetre.
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" if exist "%~dp0..\.venv\Scripts\python.exe" set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Premiere utilisation : installation des bibliotheques, patientez...
  py -3.11 -m venv .venv || goto erreur
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto erreur
)
if not defined HEMOSCAN_API_PORT set "HEMOSCAN_API_PORT=8000"
if not defined HEMOSCAN_UI_PORT set "HEMOSCAN_UI_PORT=8501"
set "API_URL=http://127.0.0.1:%HEMOSCAN_API_PORT%"
start "HemoScan API" /d backend cmd /k ""%PY%" -m uvicorn app:app --host 127.0.0.1 --port %HEMOSCAN_API_PORT%"
start "HemoScan Interface" /d interface cmd /k ""%PY%" -m streamlit run main.py --server.address 127.0.0.1 --server.port %HEMOSCAN_UI_PORT%"
exit /b 0
:erreur
echo L'installation a echoue. Consultez le fichier README.md.
pause
