@echo off
setlocal
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH=%~dp0"
set "WARP_CACHE_PATH=%~dp0.cache\warp"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    exit /b 1
)
.venv\Scripts\python -m cmrl.scene_lab %*
exit /b %errorlevel%
