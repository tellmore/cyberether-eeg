@echo off
where py >nul 2>nul
if errorlevel 1 (
  python "%~dp0tools\open_viewer.py" %*
) else (
  py -3 "%~dp0tools\open_viewer.py" %*
)
if errorlevel 1 pause
