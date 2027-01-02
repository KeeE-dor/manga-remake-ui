@echo off
setlocal
chcp 65001 >nul
set "MR_ROOT=%~dp0"
set "MR_HERE="
if /I "%~1"=="--here" set "MR_HERE=1"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); $r=$env:MR_ROOT; $w=if($r -match '^[A-Za-z]:\\$'){$r}else{$r.TrimEnd('\')}; $d=if($env:MR_HERE -eq '1'){$w}else{[Environment]::GetFolderPath('Desktop')}; $l=Join-Path $d 'Manga Remake 2.0.lnk'; $s=(New-Object -ComObject WScript.Shell).CreateShortcut($l); $exe=Join-Path $w 'MangaRemake.exe'; if([IO.File]::Exists($exe)){$s.TargetPath=$exe; $s.Arguments=''; $s.IconLocation=$exe+',0'}else{$q=[char]34; $s.TargetPath=Join-Path $w 'python\pythonw.exe'; $s.Arguments='-I -B -X utf8 '+$q+(Join-Path $w 'boot.py')+$q; $ico=Join-Path $w 'src\manga_remake\assets\app-icon.ico'; if([IO.File]::Exists($ico)){$s.IconLocation=$ico+',0'}}; $s.WorkingDirectory=$w; $s.Description='Manga Remake 2.0'; $s.Save(); Write-Host ('已创建快捷方式：'+$l)"
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" echo 创建快捷方式失败（退出码 %EXIT_CODE%）。
if "%~1"=="" pause
exit /b %EXIT_CODE%
