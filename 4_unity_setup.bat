@echo off
rem [4] Copies the Unity changes + motion CSVs into your Unity project (asks for the project folder).
rem     You can also drag the UnityProject folder onto this file.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "tools\unity_setup.ps1" "%~1"
pause
