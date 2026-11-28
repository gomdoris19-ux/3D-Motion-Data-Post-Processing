@echo off
rem Finds conda and stores its path in CONDA. Used by the numbered .bat files in the repo root.
set "CONDA="
if defined CONDA_EXE if exist "%CONDA_EXE%" set "CONDA=%CONDA_EXE%"
if defined CONDA exit /b 0
for /f "delims=" %%i in ('where conda 2^>nul') do if not defined CONDA set "CONDA=%%i"
if defined CONDA exit /b 0
for %%d in ("%USERPROFILE%\miniforge3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniforge3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\miniforge3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3" "C:\miniforge3" "C:\miniconda3" "C:\anaconda3" "D:\miniforge3" "D:\miniconda3" "D:\anaconda3") do if not defined CONDA if exist "%%~d\Scripts\conda.exe" set "CONDA=%%~d\Scripts\conda.exe"
if defined CONDA exit /b 0
echo.
echo [!] conda was not found.
echo     Install Miniconda (https://docs.conda.io/projects/miniconda) and run this file again,
echo     or open "Anaconda Prompt", cd to this folder and run the same .bat file there.
echo     Without conda: see README.md section "pip only".
exit /b 1
