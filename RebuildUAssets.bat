@echo off
REM Drag the uncooked output folder onto this file (or pass it as the first argument).
REM Extra options: --engine "C:\Program Files\Epic Games\UE_4.23"  --project "D:\MyProject\MyProject.uproject"
set "FOLDER=%~f1"
if "%~1"=="" set "FOLDER="
cd /d "%~dp0"
if "%FOLDER%"=="" set /p "FOLDER=Uncooked output folder: "
if "%FOLDER%"=="" goto :eof
where py >nul 2>nul && (py -3 run_lisuncook.py rebuild "%FOLDER%" %2 %3 %4 %5 %6 %7 %8 %9) || (python run_lisuncook.py rebuild "%FOLDER%" %2 %3 %4 %5 %6 %7 %8 %9)
pause
