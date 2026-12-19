@echo off
rem One-time setup on Windows (untested): needs Python 3.12 from python.org (the py launcher).
cd /d %~dp0
py -3.12 -m venv .venv || py -3 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q tests\test_scene_lab.py
echo Done. Start the Scene Lab with run_scene_lab.bat
