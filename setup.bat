@echo off
rem ===========================================================================
rem  setup.bat - one-time environment check. Safe to run again at any time.
rem
rem      setup.bat            check Python, packages, GPU, datasets, disk space
rem      setup.bat install    install the Python packages first (downloads about
rem                           2.5 GB if PyTorch is not installed yet), then check
rem
rem  The project is pure Python: there is nothing to compile.
rem ===========================================================================
setlocal EnableExtensions

if /i "%~1"=="install" goto :install
goto :check

:install
py -3.11 --version >nul 2>nul
if %ERRORLEVEL% neq 0 goto :no_python
echo [setup] installing PyTorch (CUDA 12.8 build)
py -3.11 -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
if %ERRORLEVEL% neq 0 goto :install_failed
echo [setup] installing the remaining packages
py -3.11 -m pip install -r "%~dp0requirements.txt"
if %ERRORLEVEL% neq 0 goto :install_failed
goto :check

:check
call "%~dp0scripts\env.bat"
if %ERRORLEVEL% neq 0 goto :env_failed
cd /d "%WSC_ROOT%"
%WSC_PYTHON% "tools\check_env.py"
exit /b %ERRORLEVEL%

:env_failed
echo [setup] Run "setup.bat install" to install the packages, then run setup.bat again.
exit /b 1

:no_python
echo [setup] ERROR: Python 3.11 was not found ("py -3.11"). Install it from python.org first.
exit /b 1

:install_failed
echo [setup] ERROR: pip failed. Check the internet connection and run "setup.bat install" again.
exit /b 1
