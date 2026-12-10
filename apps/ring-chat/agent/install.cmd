@echo off
rem Installs the Qwen agent on this PC: install.cmd [path\join-ring.json]  (see install.ps1)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
echo.
pause
