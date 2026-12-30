@echo off
cd /d "%~dp0"
if not exist ".venv\ready.txt" (
  echo First run: setting up, please wait...
  py -3.12 -m venv .venv || goto :fail
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :fail
  echo ok> ".venv\ready.txt"
)
".venv\Scripts\python.exe" -m app.main || goto :fail
exit /b 0
:fail
echo.
echo Something went wrong. Take a screenshot of this window.
pause
