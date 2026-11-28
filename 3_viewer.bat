@echo off
rem [3] Opens the viser comparison viewer (raw / provided / E4 / E9 / final) in the browser.
rem     3_viewer.bat        -> main video
rem     3_viewer.bat test   -> generalization test video (E10)
rem     Close this window to stop the viewer.
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
call tools\find_conda.bat || goto :fail
set "ARGS=8090"
if /i "%~1"=="test" set "ARGS=8090 --base Jump_Squats --dir data/processed/test"
echo Starting viewer... the browser opens http://localhost:8090 in a few seconds.
start "" cmd /c "timeout /t 8 >nul & start http://localhost:8090"
call "%CONDA%" run -n ai_ml_final --no-capture-output python utils\compare_viewer.py %ARGS% || goto :fail
exit /b 0
:fail
echo.
echo [FAILED] If the environment is missing, run 1_setup.bat first.
pause
exit /b 1
