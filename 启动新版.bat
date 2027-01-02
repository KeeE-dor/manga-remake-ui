@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title Manga Remake - Python
set "PYTHON=%~dp0.venv\Scripts\python.exe"
set "PYTHONPATH=%~dp0src"
set "PYTHONUTF8=1"
set "PYTHONHOME="
set "QT_QPA_PLATFORM=windows"
set "WORKDIR=%~dp0"

if not exist "%PYTHON%" (
    echo 找不到 Python 环境 "%PYTHON%"
    echo 请按 README.md 中的说明运行 uv sync 安装环境。
    goto failed
)
if not exist "%PYTHONPATH%\manga_remake\__main__.py" (
    echo 找不到新版源码，请将此脚本放在 manga-remake-py 根目录。
    goto failed
)
if not exist "%WORKDIR%models\" (
    echo 找不到模型目录 "%WORKDIR%models"
    goto failed
)
pushd "%WORKDIR%" || goto failed
echo 正在启动新版 Manga Remake，请稍候...
"%PYTHON%" -m manga_remake gui --models "%CD%\models"
set "result=%errorlevel%"
popd
if "%result%"=="0" exit /b 0
echo 程序退出，错误码为 %result%。
:failed
echo 请保留上面的错误信息以便排查。
pause
exit /b 1
