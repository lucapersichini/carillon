<#
Removes the Qwen agent from this PC: stops the interface and the ring's program, removes the "mesh-moe ring" task and the
firewall rules (administrator rights are needed: Windows asks for a confirmation), the Start menu shortcut and the
folder %LOCALAPPDATA%\mesh-moe\agent (including the agent's sessions, which live in it).

    uninstall.ps1 [-Everything] [-NoTask] [-NoFirewall]

Without -Everything these stay: the ring's secret, the configuration, the PC's key and the logs
(%LOCALAPPDATA%\mesh-moe). With -Everything they are deleted too, and the PC will need the join file again.
The model files the PC may have received (node-files) are not touched in any case.
#>
param([switch]$Everything, [switch]$Again, [switch]$NoFirewall, [switch]$NoTask)
$ErrorActionPreference = 'Stop'
$RingHome = Join-Path $env:LOCALAPPDATA 'mesh-moe'
$Target = Join-Path $RingHome 'agent'
$Setup = Join-Path $Target 'bin\qwen-ring-setup.exe'

# this script lives in the folder it removes: it runs from a copy
if (-not $Again -and $PSScriptRoot.TrimEnd('\') -eq $Target.TrimEnd('\')) {
    $copy = Join-Path $env:TEMP 'mesh-moe-uninstall.ps1'
    Copy-Item -LiteralPath $PSCommandPath -Destination $copy -Force
    $extra = @()
    if ($Everything) { $extra += '-Everything' }
    if ($NoFirewall) { $extra += '-NoFirewall' }
    if ($NoTask) { $extra += '-NoTask' }
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $copy -Again @extra
    exit $LASTEXITCODE
}

Write-Host '== Stopping and removing the ring''s program'
if (Test-Path $Setup) {
    if (-not $NoTask) { & $Setup uninstall --apply --user-steps }
    if (-not $NoFirewall) {
        $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
        $command = "& '$Setup' uninstall --apply --admin-steps --home '$RingHome'"
        if ($isAdmin) { Invoke-Expression $command }
        else {
            Write-Host 'Windows will ask for an administrator confirmation to remove the firewall rules.'
            try { Start-Process -FilePath 'powershell.exe' -Verb RunAs -Wait -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', "$command; Start-Sleep -Seconds 3") }
            catch { Write-Host "WARNING: confirmation not given: the firewall rules stay ($($_.Exception.Message))." -ForegroundColor Yellow }
        }
    }
}
Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($Target, [StringComparison]::OrdinalIgnoreCase) } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 1

Write-Host '== Shortcut and folder'
Remove-Item -LiteralPath (Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs\Qwen Agent.lnk') -Force -ErrorAction SilentlyContinue
if (Test-Path $Target) { Remove-Item -LiteralPath $Target -Recurse -Force }
if ($Everything) {
    foreach ($name in 'ring.json', 'ring.json.old', 'ring-secret', 'local-key', 'join-ring.json', 'run-supervisor.ps1', 'logs', 'supervisor') {
        Remove-Item -LiteralPath (Join-Path $RingHome $name) -Recurse -Force -ErrorAction SilentlyContinue
    }
    Write-Host 'the secret, the configuration, the PC''s key and the logs were deleted too.'
}
Write-Host 'Done.'
