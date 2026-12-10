# PERF-295: where the CPU time of one UDP send goes: a lean kernel CPU-sampling trace (xperf) of the bare send tests. Run in an ELEVATED PowerShell,
# from this folder, after building ..\udp_bench.rs, ..\udp_bench3.rs (see ..\README.md) as ..\udp_bench.exe and ..\udp_bench3.exe. It changes no setting: it starts
# one trace, runs three short programs, stops the trace and writes lean.etl here. The trace sees every process while it runs: keep it local, never commit it.
$ErrorActionPreference = 'Continue'
$dir = $PSScriptRoot
$bin = Join-Path $PSScriptRoot '..'
if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { Write-Host 'NOT elevated: nothing was started.'; exit 2 }
# copies with different names, so the trace tells the processes apart
Copy-Item "$bin\udp_bench3.exe" "$dir\tr_loop.exe" -Force
Copy-Item "$bin\udp_bench3.exe" "$dir\tr_unix.exe" -Force
Copy-Item "$bin\udp_bench.exe" "$dir\tr_gw.exe" -Force
$gateway = (Get-NetRoute -DestinationPrefix 0.0.0.0/0 | Sort-Object RouteMetric | Select-Object -First 1).NextHop
cmd /c 'xperf -stop >nul 2>&1'
Remove-Item "$dir\lean_raw.etl", "$dir\lean.etl" -ErrorAction SilentlyContinue
& xperf.exe -on PROC_THREAD+LOADER+PROFILE -stackwalk Profile -SetProfInt 2441 -BufferSize 1024 -MinBuffers 256 -MaxBuffers 512 -f "$dir\lean_raw.etl"
if ($LASTEXITCODE -ne 0) { Write-Host "xperf could not start ($LASTEXITCODE)"; exit 3 }
try {
    Start-Sleep -Seconds 2
    & "$dir\tr_loop.exe" udp4 1378 100000 0               # UDP on the loopback, thread pinned to logical processor 0
    & "$dir\tr_gw.exe" to "${gateway}:9" 1378 60000 0       # UDP to the default gateway (nobody answers)
    & "$dir\tr_unix.exe" unix 1378 300000 0                 # a stream socket on a file path: no network stack
    Start-Sleep -Seconds 1
}
finally { & xperf.exe -d "$dir\lean.etl" }
# then, not elevated, in this folder:
#   xperf -i lean.etl -o lean_dump.txt -a dumper ; python parse_stacks.py ; python analyse_stacks.py
#   python getsyms.py   (downloads the public symbol files of the kernel and the network drivers into .\symcache) ; python resolve.py ; python loops.py ; python globals.py
#   powershell -File pooltags_order.ps1 ; python tagcheck.py
