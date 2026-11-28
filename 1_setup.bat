@echo off
rem [1] Creates (or updates) the conda environment "ai_ml_final" from environment.yml. Run once (takes a few minutes).
setlocal
cd /d "%~dp0"
call tools\find_conda.bat || goto :fail
echo Using conda: "%CONDA%"
call "%CONDA%" env list | findstr /b /c:"ai_ml_final " >nul
if errorlevel 1 goto :create
echo Environment ai_ml_final already exists - updating packages to the pinned versions...
call "%CONDA%" env update -n ai_ml_final -f environment.yml || goto :fail
goto :done
:create
echo Creating environment ai_ml_final...
call "%CONDA%" env create -f environment.yml || goto :fail
:done
echo.
echo [OK] Setup finished. Next: 2_reproduce.bat
pause
exit /b 0
:fail
echo.
echo [FAILED] See the messages above.
pause
exit /b 1
