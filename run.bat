@echo off
rem Starts the backend and both screens, each in its own window.
rem First-time setup is in README.md. MongoDB and Ollama must already be running.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo No .venv folder found. Follow "First-time setup" in README.md first.
    pause
    exit /b 1
)
set "PY=.venv\Scripts\python.exe"

start "Clinic backend" cmd /k %PY% -m uvicorn app.api:app --port 8000
start "Patient screen" cmd /k %PY% -m streamlit run streamlit_patient.py --server.port 8501
start "Doctor screen" cmd /k %PY% -m streamlit run streamlit_doctor.py --server.port 8502

echo Patient screen: http://localhost:8501
echo Doctor screen:  http://localhost:8502
echo Health check:   http://localhost:8000/health
