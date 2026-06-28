@echo off
setlocal

cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo Virtual environment activation script not found.
    echo Expected: .venv\Scripts\activate.bat
    exit /b 1
)

call ".venv\Scripts\activate.bat"

if not exist "logs" mkdir "logs"

python -m src.daily_pipeline >> "logs\pipeline_run.log" 2>&1

endlocal