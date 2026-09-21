@echo off
echo Starting Clinic AI Replier Complete Environment...

:: 1. Launch FastAPI Backend
echo Launching FastAPI Backend on Port 8000...
start "Clinic AI - FastAPI Backend" cmd /k "call .venv\Scripts\activate && uvicorn app.api.main:app --reload --port 8000"

:: 2. Launch Patient Streamlit App (Default Port 8501)
echo Launching Patient Interface...
start "Clinic AI - Patient Streamlit" cmd /k "call .venv\Scripts\activate && streamlit run streamlit_patient.py"

:: 3. Launch Doctor Streamlit App (Port 8502)
echo Launching Doctor Interface on Port 8502...
start "Clinic AI - Doctor Streamlit" cmd /k "call .venv\Scripts\activate && streamlit run streamlit_doctor.py --server.port 8502"

echo All systems initialized! Keep these terminal windows open while working.