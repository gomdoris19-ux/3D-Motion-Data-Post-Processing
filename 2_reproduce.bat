@echo off
rem [2] Rebuilds all results from the included keypoints and checks they match the submitted results (about 30 s).
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set MPLBACKEND=Agg
call tools\find_conda.bat || goto :fail
call "%CONDA%" run -n ai_ml_final --no-capture-output python scripts\run_all.py || goto :fail
echo.
echo [OK] Results rebuilt and checked. Next: 3_viewer.bat
pause
exit /b 0
:fail
echo.
echo [FAILED] If the environment is missing, run 1_setup.bat first.
pause
exit /b 1
