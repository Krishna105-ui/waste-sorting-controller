@echo off
rem ---------------------------------------------------------------------------
rem Shared environment for every batch entry point (train.bat, run.bat, ...).
rem Call it with:   call "%~dp0scripts\env.bat"
rem
rem Sets:
rem   WSC_ROOT     repository root, no trailing backslash
rem   WSC_PYTHON   a Python launcher command that has the project's packages
rem
rem NOTE: the project lives under a folder whose name contains parentheses
rem ("PROJECTS (Deep Learning)"). Paths are therefore always quoted and never
rem expanded inside ( ... ) blocks; keep it that way when editing.
rem ---------------------------------------------------------------------------

set "WSC_ROOT=%~dp0.."
for %%I in ("%WSC_ROOT%") do set "WSC_ROOT=%%~fI"

set "WSC_PYTHON="
call :try_python py -3.11
if not defined WSC_PYTHON call :try_python python
if not defined WSC_PYTHON call :try_python py -3
if not defined WSC_PYTHON goto :no_python
exit /b 0

:try_python
%* -c "import numpy, cv2, yaml, matplotlib, scipy, torch" >nul 2>nul
if %ERRORLEVEL% neq 0 exit /b 0
set "WSC_PYTHON=%*"
exit /b 0

:no_python
echo [env] ERROR: no Python interpreter with numpy, opencv, pyyaml, matplotlib, scipy and torch was found.
echo [env]        Tried: py -3.11, python, py -3.   Install the packages in requirements.txt.
exit /b 1
