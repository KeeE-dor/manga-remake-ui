@echo off
setlocal
chcp 65001 >nul
if "%~1"=="" if exist "%~dp0python\pythonw.exe" (
    start "" "%~dp0python\pythonw.exe" -I -B -X utf8 "%~dp0boot.py"
    exit /b 0
)
"%~dp0python\python.exe" -I -B -X utf8 "%~dp0boot.py" %*
exit /b %ERRORLEVEL%
