@echo off
setlocal
cd /d "%~dp0"
title Prism - Local Sentiment Studio
py -3.12 -c "import sys" >nul 2>&1
if errorlevel 1 goto fallback
py -3.12 launch.py
goto done
:fallback
python -c "import sys;assert sys.version_info[:2]==(3,12)" >nul 2>&1
if errorlevel 1 goto missing
python launch.py
goto done
:missing
echo Install Python 3.12 x64 from python.org and include the Python launcher.
pause
exit /b 1
:done
if errorlevel 1 (
  echo Startup stopped. Check START_HERE.txt for help.
  pause
  exit /b 1
)
endlocal
