@echo off
rem ===========================================================================
rem  run.bat - start the application.
rem
rem      run.bat                        menu
rem      run.bat demo [--show]          a SortWaste test scene as a video, processed and saved
rem      run.bat video PATH [--show]    a video file or a folder of frames
rem      run.bat image PATH [--show]    one image (the menu shows it in a window)
rem      run.bat camera [--index N]     the webcam, live in a window
rem      run.bat dashboard [--port N]   the live plant dashboard in the browser (also dashboard.bat)
rem      add --cpu to any mode to run without the GPU
rem
rem  Needs the trained detector ("train.bat detect"); the purity forecast also
rem  needs "train.bat lstm". Outputs go to outputs\<mode>_<name>_<time>\ :
rem  annotated image or MP4, per-frame and per-detection CSV, summary JSON.
rem  The dashboard saves its runs there too, as outputs\dashboard_<mode>_<name>_<time>\.
rem
rem  NOTE: paths are never expanded inside ( ... ) blocks, because the project
rem  folder name contains parentheses.
rem ===========================================================================
setlocal EnableExtensions

call "%~dp0scripts\env.bat"
if %ERRORLEVEL% neq 0 exit /b 1
cd /d "%WSC_ROOT%"
rem The dashboard starts without a detector too: its page then says what to train.
if /i "%~1"=="dashboard" goto :dashboard
if not exist "models\detect\selected.json" goto :no_model
if "%~1"=="" goto :menu
%WSC_PYTHON% -m wsc.app %*
exit /b %ERRORLEVEL%

:menu
echo.
echo   Waste Sorting and Recycling Quality Controller
echo.
echo     1  demo: a SortWaste test scene, shown in a window and saved
echo     2  a video file or a folder of frames
echo     3  one image
echo     4  the webcam, live
echo     5  the live plant dashboard, in the browser
echo     6  quit
echo.
set "CHOICE="
set /p "CHOICE=  choose 1-6: "
if "%CHOICE%"=="1" goto :m_demo
if "%CHOICE%"=="2" goto :m_video
if "%CHOICE%"=="3" goto :m_image
if "%CHOICE%"=="4" goto :m_camera
if "%CHOICE%"=="5" goto :m_dashboard
exit /b 0

:dashboard
rem everything after the word "dashboard" goes to the dashboard (--cpu, --port N, --no-browser)
%WSC_PYTHON% -m wsc.dashboard %2 %3 %4 %5 %6
exit /b %ERRORLEVEL%

:m_dashboard
%WSC_PYTHON% -m wsc.dashboard
exit /b %ERRORLEVEL%

:m_demo
%WSC_PYTHON% -m wsc.app demo --show
exit /b %ERRORLEVEL%

:m_video
set "INPUT="
set /p "INPUT=  path to the video file or the folder of frames: "
if not defined INPUT goto :no_input
rem A path pasted with "Copy as path" or dragged into the window arrives in quotes; drop them, or the
rem quotes added below would split it at its first space.
set "INPUT=%INPUT:"=%"
%WSC_PYTHON% -m wsc.app video "%INPUT%" --show
exit /b %ERRORLEVEL%

:m_image
set "INPUT="
set /p "INPUT=  path to the image: "
if not defined INPUT goto :no_input
set "INPUT=%INPUT:"=%"
%WSC_PYTHON% -m wsc.app image "%INPUT%" --show
exit /b %ERRORLEVEL%

:no_input
echo [run] No path given.
exit /b 1

:m_camera
%WSC_PYTHON% -m wsc.app camera
exit /b %ERRORLEVEL%

:no_model
echo [run] No trained detector yet (models\detect\selected.json is missing).
echo [run] Train it first with "train.bat detect" (about 4 to 5 hours on the GPU).
exit /b 1
