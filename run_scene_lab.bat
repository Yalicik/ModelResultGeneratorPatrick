@echo off
cd /d %~dp0
set PYTHONPATH=%~dp0
set WARP_CACHE_PATH=%~dp0.cache\warp
.venv\Scripts\python -m cmrl.scene_lab %*
