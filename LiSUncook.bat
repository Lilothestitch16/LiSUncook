@echo off
setlocal
REM =====================================================================
REM  LiS Uncook - settings (edit with Notepad)
REM =====================================================================
REM  What to produce:
REM    uassets = ONLY uncooked .uassets (default). Nothing else is extracted:
REM              no .dds/.png/.json/.fbx, no shaders (.asm/.dxbc/.hlsl), no .html.
REM              The output folder becomes a UE 4.23 project; the .uassets are in its Content folder.
REM    extract = the extracted files (textures, meshes, json, shaders, previews) AND uncooked .uassets
REM    files   = only the extracted files, without Unreal
set "MODE=uassets"

REM  Unreal Engine 4.23 folder. Leave empty to auto-detect.
REM  Example: set "UE_ENGINE=C:\Program Files\Epic Games\UE_4.23"
set "UE_ENGINE="

REM  Rebuild into this existing project (.uproject or its folder) instead of the output folder.
set "UE_PROJECT="

REM  Output folder. Leave empty for <Content>_UncookedUAssets (MODE=uassets)
REM  or <Content>_Uncooked (MODE=extract/files) next to the Content folder.
set "OUTPUT="

REM  Any other options, e.g.  --ue-workers 2 --full --keep-work
set "EXTRA="
REM =====================================================================
REM
REM  Usage:
REM    double-click             -> window, pre-filled with the settings above
REM    drag the Content folder  -> uncook with the settings above, no window
REM    drag .uasset files       -> do just those files, output in .\Uncooked
REM    drag a MODE=files output -> only rebuild it into uncooked .uassets
REM    LiSUncook.bat "D:\LiSR\Content" [options]
REM    LiSUncook.bat rebuild "D:\LiSR\Content_Uncooked" [options]

cd /d "%~dp0"
set "PY=python"
where py >nul 2>nul && set "PY=py -3"

if "%UNCOOK_TO_UASSETS%"=="0" set "MODE=files"
set "LISUNCOOK_MODE=%MODE%"
set "LISUNCOOK_ENGINE=%UE_ENGINE%"
set "LISUNCOOK_PROJECT=%UE_PROJECT%"
set "LISUNCOOK_OUTPUT=%OUTPUT%"

if "%~1"=="" goto :window

set "UEOPTS="
if not "%UE_ENGINE%"=="" set "UEOPTS=--engine "%UE_ENGINE%""
if not "%UE_PROJECT%"=="" set "UEOPTS=%UEOPTS% --project "%UE_PROJECT%""
if /i "%~1"=="rebuild" goto :rebuild

set "MODEOPT=--mode %MODE%"
set "OUTOPT="
if not "%OUTPUT%"=="" set "OUTOPT=-o "%OUTPUT%""
set "A1=%~1"
if "%A1:~0,1%"=="-" goto :passthrough
if /i "%~x1"==".uasset" goto :files
if /i "%~x1"==".umap" goto :files
if "%~2"=="" goto :onefolder

:passthrough
%PY% run_lisuncook.py %MODEOPT% %UEOPTS% %EXTRA% %*
if errorlevel 1 pause
goto :eof

:onefolder
if exist "%~f1\_lisuncook_state.json" goto :isproject
if exist "%~f1\LiSRebuild.uproject" goto :isproject
if exist "%~f1\_uncook_report.json" goto :isfilesoutput
echo Uncooking "%~f1"
if /i "%MODE%"=="uassets" echo   into uncooked .uassets only (MODE=uassets)
if /i "%MODE%"=="extract" echo   into extracted files + uncooked .uassets (MODE=extract)
if /i "%MODE%"=="files" echo   into extracted files only (MODE=files)
echo.
%PY% run_lisuncook.py "%~f1" %OUTOPT% %MODEOPT% %UEOPTS% %EXTRA%
pause
goto :eof

:isproject
echo "%~f1" is an output of LiS Uncook (a UE 4.23 project with uncooked .uassets).
echo Drag the game's Content folder onto LiSUncook.bat instead; unchanged assets are skipped.
pause
goto :eof

:isfilesoutput
echo Rebuilding "%~f1" into uncooked .uassets
echo.
%PY% run_lisuncook.py rebuild "%~f1" %UEOPTS% %EXTRA%
pause
goto :eof

:files
set "FILES="
:nextfile
if "%~1"=="" goto :runfiles
set FILES=%FILES% -f "%~f1"
shift
goto :nextfile
:runfiles
if "%OUTOPT%"=="" set "OUTOPT=-o "%CD%\Uncooked""
echo Uncooking dropped files into %OUTOPT:~3%
echo.
%PY% run_lisuncook.py %FILES% %OUTOPT% %MODEOPT% %UEOPTS% %EXTRA%
pause
goto :eof

:rebuild
%PY% run_lisuncook.py %* %UEOPTS% %EXTRA%
pause
goto :eof

:window
%PY% run_lisuncook.py
if errorlevel 1 pause
goto :eof
