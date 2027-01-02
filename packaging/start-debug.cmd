@echo off
setlocal
chcp 65001 >nul
"%~dp0python\python.exe" -I -B -X utf8 "%~dp0boot.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" if "%~1"=="" (
    echo.
    echo 程序异常退出（退出码 %EXIT_CODE%），请查看日志文件：logs\app.log
    pause
)
exit /b %EXIT_CODE%
