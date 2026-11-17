@echo off
rem ===========================================================================
rem  dashboard.bat - the live plant dashboard, in the browser.
rem
rem      dashboard.bat                start the local server and open the page
rem      dashboard.bat --cpu          run the models on the CPU
rem      dashboard.bat --port 9000    another port (default 8765; a busy one is skipped)
rem
rem  The page runs the demo scene, a video, a folder of frames, the webcam or one
rem  image through the application chain, and shows purity, alerts, counts and
rem  Grad-CAM explanations as they are measured. CSV and PDF exports of every run.
rem  The server listens on 127.0.0.1 only. Stop it with "Quit" on the page, or
rem  with Ctrl+C in this window. Same as "run.bat dashboard".
rem ===========================================================================
call "%~dp0run.bat" dashboard %*
exit /b %ERRORLEVEL%
