@echo off
rem ===========================================================================
rem  test.bat - run every unit test in tests\.
rem
rem      test.bat             all tests
rem      test.bat -k crops    only tests whose name contains "crops"
rem
rem  Tests that need the prepared data are skipped (and say so) until
rem  "train.bat prepare" has been run. Exit code 0 means no test failed.
rem ===========================================================================
setlocal EnableExtensions

call "%~dp0scripts\env.bat"
if %ERRORLEVEL% neq 0 exit /b 1
cd /d "%WSC_ROOT%"
%WSC_PYTHON% -m unittest discover -s tests -v %*
exit /b %ERRORLEVEL%
