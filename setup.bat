@echo off
setlocal
rem One-time setup on Windows (untested): needs Python 3.12 or 3.13 from python.org.
cd /d "%~dp0"
set "PYTHONPATH="
set "PYTHONHOME="
py -3.12 -c "import sys" >nul 2>&1
if errorlevel 1 (
    py -3.13 -c "import sys" >nul 2>&1
    if errorlevel 1 (
        echo The pinned dependencies require Python 3.12 or 3.13.
        exit /b 1
    )
    py -3.13 -m venv .venv || exit /b 1
) else (
    py -3.12 -m venv .venv || exit /b 1
)
.venv\Scripts\python -m pip install --upgrade pip || exit /b 1
.venv\Scripts\python -m pip install -r requirements.txt || exit /b 1
.venv\Scripts\python -m pytest -q tests\test_scene_lab.py || exit /b 1
echo Done. Start the Scene Lab with run_scene_lab.bat
