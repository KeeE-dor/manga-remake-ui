@echo off
setlocal
chcp 65001 >nul
"%~dp0python\python.exe" -I -B -X utf8 "%~dp0boot.py" %*
exit /b %ERRORLEVEL%
