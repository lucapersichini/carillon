@echo off
rem Two-PC test, native Windows side (README.md). On both PCs the same command, only the first number differs:
rem   trial.cmd 0 ADDRESS_OF_PC0 ADDRESS_OF_PC1      (on the first PC)
rem   trial.cmd 1 ADDRESS_OF_PC0 ADDRESS_OF_PC1      (on the second)
setlocal
if "%~3"=="" (
  echo usage: trial.cmd 0^|1 ADDRESS_OF_PC0 ADDRESS_OF_PC1
  exit /b 1
)
set "HERE=%~dp0"
if not exist "%HERE%results" mkdir "%HERE%results"
set "OUT=%HERE%results\windows-pc%~1"
set /p SECRET=<"%HERE%secret.txt"
powershell -NoProfile -Command "(Get-CimInstance Win32_Processor).Name; [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB); (Get-CimInstance Win32_OperatingSystem).Version; Get-NetAdapter -Physical | Where-Object Status -eq 'Up' | ForEach-Object { $_.InterfaceDescription + ' : ' + $_.LinkSpeed }" > "%OUT%-pc.txt" 2>&1
echo 1/3  computing on one machine alone (one or two minutes)
"%HERE%windows\qwen36-node-read.exe" "%HERE%stand-in-model" --tokens 2048 --threads 2 --reps 3 --wire-int4 > "%OUT%-compute.txt" 2>&1
if errorlevel 1 goto failed
"%HERE%windows\qwen36-node-read.exe" "%HERE%stand-in-model" --tokens 576 --threads 2 --reps 3 --wire-int4 --sweep >> "%OUT%-compute.txt" 2>&1
if errorlevel 1 goto failed
rem two runs, so that a failure of one keeps the other's results
echo 2/3  writing and reading between the two PCs (waits for the other PC up to 30 minutes)
call :ring ring %~1 %~2 %~3
echo 3/3  network timings (a few minutes)
call :ring sums %~1 %~2 %~3
echo DONE. Bring back the results folder.
exit /b 0

:ring
"%HERE%windows\qwen-ring-node.exe" --model "%HERE%stand-in-model" --nodes 2 --me %2 --hosts %3,%4 --secret %SECRET% --startup-secs 1800 --scenarios "%HERE%scenarios-%1.json" --out "%OUT%-%1.json" > "%OUT%-%1.txt" 2>&1
if errorlevel 1 echo The trial '%1' FAILED: the lines already written still count
findstr /v /b "RESULT" "%OUT%-%1.txt"
exit /b 0

:failed
echo The computing FAILED: bring back the results folder anyway.
exit /b 1
