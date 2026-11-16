@echo off
rem ===========================================================================
rem  gui.bat - the graphical front end (a Tauri app: Rust and a web view).
rem
rem      gui.bat              start the GUI (builds it first if it is missing)
rem      gui.bat --rebuild    build it again from gui\src-tauri, then start it
rem      gui.bat test         run the Rust unit tests of the GUI
rem
rem  The GUI runs the same Python application as run.bat (python -m wsc.app)
rem  and shows what it saved. Building needs Rust (rustup) and the Microsoft
rem  C++ build tools; the first build downloads the Rust libraries and takes
rem  about 5 to 10 minutes. Starting the built GUI needs neither.
rem
rem  NOTE: paths are never expanded inside ( ... ) blocks, because the project
rem  folder name contains parentheses.
rem ===========================================================================
setlocal EnableExtensions
cd /d "%~dp0"
set "GUI_EXE=gui\WasteSortingGUI.exe"
set "BUILT=gui\src-tauri\target\release\waste-sorting-gui.exe"

if /i "%~1"=="test" goto :test
if /i "%~1"=="--rebuild" goto :build
if exist "%GUI_EXE%" goto :start

:build
where cargo >nul 2>nul
if %ERRORLEVEL% neq 0 goto :no_cargo
echo [gui] building the GUI (the first time takes about 5 to 10 minutes) ...
pushd "gui\src-tauri"
cargo build --release
set "RC=%ERRORLEVEL%"
popd
if not "%RC%"=="0" goto :build_failed
copy /y "%BUILT%" "%GUI_EXE%" >nul
if %ERRORLEVEL% neq 0 goto :build_failed
echo [gui] built: %GUI_EXE%

:start
if not exist "models\detect\selected.json" echo [gui] note: no trained detector yet; the GUI will say what to run.
rem full path: a relative one is not found where the current folder is not searched
start "" /d "%~dp0" "%~dp0%GUI_EXE%"
exit /b 0

:test
where cargo >nul 2>nul
if %ERRORLEVEL% neq 0 goto :no_cargo
pushd "gui\src-tauri"
cargo test --release
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%

:no_cargo
echo [gui] Rust is not installed (cargo was not found), and the GUI has not been built.
echo [gui] Install Rust from https://rustup.rs and the Microsoft C++ build tools, or use run.bat.
exit /b 1

:build_failed
echo [gui] the build FAILED; the messages above say why. run.bat still works.
exit /b 1
