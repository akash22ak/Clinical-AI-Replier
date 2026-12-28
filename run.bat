@echo off
rem Starts the backend and both screens, each in its own window.
rem First-time setup is in README.md. MongoDB and Ollama must already be running.
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=venv\Scripts\python.exe"
if not exist "%PY%" (
    echo No .venv or venv folder found. Follow "First-time setup" in README.md first.
    pause
    exit /b 1
)

set "BUSY="
for %%P in (8000 8501 8502) do call :check_port %%P
if defined BUSY (
    echo.
    echo An older copy is still running, so nothing was started.
    echo Close its windows, or run the taskkill lines above, then try again.
    pause
    exit /b 1
)

start "Clinic backend" cmd /k %PY% -m uvicorn app.api:app --port 8000
start "Patient screen" cmd /k %PY% -m streamlit run streamlit_patient.py --server.port 8501 --server.maxUploadSize 10
start "Doctor screen" cmd /k %PY% -m streamlit run streamlit_doctor.py --server.port 8502

echo Patient screen: http://localhost:8501
echo Doctor screen:  http://localhost:8502
echo Health check:   http://localhost:8000/health
exit /b 0

:check_port
for /f "tokens=5" %%I in ('netstat -ano -p TCP ^| findstr /c:":%1 " ^| findstr "LISTENING"') do (
    echo Port %1 is already in use. To stop that program:  taskkill /PID %%I /T /F
    set "BUSY=1"
)
exit /b 0
