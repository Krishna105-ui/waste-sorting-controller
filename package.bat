@echo off
rem ===========================================================================
rem  package.bat - build the submission zip.
rem
rem      package.bat            -> dist\WasteSortingController_<date>_<commit>.zip
rem      package.bat --check    list what would go in, write nothing
rem
rem  The zip holds every file Git tracks, the Git history, every trained weight
rem  file, the demo video and the built GUI, under WasteSortingController\, with
rem  a MANIFEST.txt. It refuses to run with uncommitted changes. Datasets,
rem  prepared data and outputs are left out (see tools\package_submission.py).
rem ===========================================================================
setlocal EnableExtensions
call "%~dp0scripts\env.bat"
if %ERRORLEVEL% neq 0 exit /b 1
cd /d "%WSC_ROOT%"
%WSC_PYTHON% "tools\package_submission.py" %*
exit /b %ERRORLEVEL%
