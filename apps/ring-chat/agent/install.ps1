<#
Installs the Qwen agent on this PC in one step (roadmap R4/R8). The PC stays "only asks": it does not receive the model and
takes no place in the ring; from the agent (/ring, key e) one can later decide to join it.

    install.cmd [JOIN-FILE]        (or: powershell -ExecutionPolicy Bypass -File install.ps1 [JOIN-FILE])

JOIN-FILE is the join-ring.json that the ring's administrator made with `qwen-ring-setup new-ring`: it holds the ring's
secret (carry it on a USB stick or another trusted way, and delete it after use). Without the parameter it is looked for
next to this script. A PC that already has a ring configuration (ring.json) keeps it and does not ask for the file.

What it does, in order: checks the package files against MANIFEST.sha256; copies them to %LOCALAPPDATA%\mesh-moe\agent;
takes the ring's secret (`qwen-ring-setup join --guest`); registers the program that starts when the user signs in
(the "mesh-moe ring" task of Task Scheduler, for this user only) and starts it; opens the firewall for the local
network (needs administrator rights: Windows asks for a confirmation); creates "Qwen Agent" in the Start menu.

Options for trials and for PCs where something is forbidden: -NoTask, -NoFirewall, -NoShortcut, -SkipCheck (does not check
the package), -Replace (takes the file's secret even where the PC has another), -DeleteJoinFile (deletes the join
file at the end of the installation).
#>
param(
    [string]$JoinFile,
    [switch]$Replace,
    [switch]$DeleteJoinFile,
    [switch]$NoTask,
    [switch]$NoFirewall,
    [switch]$NoShortcut,
    [switch]$SkipCheck
)
$ErrorActionPreference = 'Stop'
$Bundle = $PSScriptRoot
$RingHome = Join-Path $env:LOCALAPPDATA 'mesh-moe'
$Target = Join-Path $RingHome 'agent'
$Setup = Join-Path $Target 'bin\qwen-ring-setup.exe'
$Rules = 3

function Say($text) { Write-Host $text }
function Step($text) { Write-Host ''; Write-Host "== $text" -ForegroundColor Cyan }
function Warn($text) { Write-Host "WARNING: $text" -ForegroundColor Yellow }
function Fail($text) { Write-Host ''; Write-Host "ERROR: $text" -ForegroundColor Red; exit 1 }

function Test-Rules {
    try { return @(Get-NetFirewallRule -Group 'mesh-moe' -ErrorAction Stop).Count } catch { return 0 }
}

Step 'Checking this PC'
if ($Bundle.TrimEnd('\') -eq $Target.TrimEnd('\')) { Fail "this script is already in the installation folder: run it from the package carried to the PC." }
if (-not [Environment]::Is64BitOperatingSystem) { Fail '64-bit Windows is needed.' }
if ($PSVersionTable.PSVersion.Major -lt 5) { Fail 'PowerShell 5.1 or newer is needed.' }
foreach ($need in 'bin\qwen-ring-setup.exe', 'bin\qwen-ring-supervisor.exe', 'python\python.exe', 'node\node.exe', 'ring-chat\ring_chat.py', 'agent.ps1') {
    if (-not (Test-Path (Join-Path $Bundle $need))) { Fail "the package lacks ${need}: it is incomplete." }
}
$drive = Split-Path -Qualifier $RingHome
$free = (Get-PSDrive -Name $drive.TrimEnd(':')).Free
if ($free -lt 1.5GB) { Fail ("drive $drive has {0:N1} GB left: at least 1.5 are needed." -f ($free / 1GB)) }

$config = Join-Path $RingHome 'ring.json'
if (-not (Test-Path $config)) {
    if (-not $JoinFile) { $JoinFile = Join-Path $Bundle 'join-ring.json' }
    if (-not (Test-Path $JoinFile)) {
        Fail "the file to join the ring is missing. Ask the ring's administrator for it (join-ring.json) and run again: install.cmd PATH\join-ring.json"
    }
    $JoinFile = (Resolve-Path $JoinFile).Path
}

if (-not $SkipCheck) {
    Step 'Checking the package files'
    $manifest = Join-Path $Bundle 'MANIFEST.sha256'
    if (-not (Test-Path $manifest)) { Fail 'MANIFEST.sha256 is missing: the package is incomplete.' }
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $bad = @()
    $count = 0
    foreach ($line in [System.IO.File]::ReadLines($manifest)) {
        if (-not $line) { continue }
        $want, $name = $line -split '  ', 2
        $path = Join-Path $Bundle ($name -replace '/', '\')
        $count++
        if (-not (Test-Path -LiteralPath $path)) { $bad += "missing: $name"; continue }
        $stream = [System.IO.File]::OpenRead($path)
        try { $got = -join ($sha.ComputeHash($stream) | ForEach-Object { $_.ToString('x2') }) } finally { $stream.Dispose() }
        if ($got -ne $want) { $bad += "different: $name" }
    }
    if ($bad.Count) { Fail ("the package is damaged ({0} files of {1}); first: {2}" -f $bad.Count, $count, (($bad | Select-Object -First 5) -join '; ')) }
    Say "$count files checked: they are those of the package (this check finds a damaged copy, not a tampering with the folder and the list together)."
}

Step "Copying to $Target"
# a program of an earlier installation would hold its files
if (-not $NoTask) {
    try { Stop-ScheduledTask -TaskName 'mesh-moe ring' -ErrorAction Stop } catch { }
}
Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($Target, [StringComparison]::OrdinalIgnoreCase) } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Milliseconds 500
New-Item -ItemType Directory -Force -Path $Target | Out-Null
foreach ($folder in 'bin', 'python', 'node', 'ring-chat', 'model') {
    & robocopy (Join-Path $Bundle $folder) (Join-Path $Target $folder) /MIR /NFL /NDL /NJH /NJS /NP /R:2 /W:2 | Out-Null
    if ($LASTEXITCODE -ge 8) { Fail "copying $folder failed (robocopy $LASTEXITCODE)." }
}
# pi's own folder keeps its settings and sessions (agent\): only what pi is made of is mirrored
New-Item -ItemType Directory -Force -Path (Join-Path $Target 'pi') | Out-Null
& robocopy (Join-Path $Bundle 'pi\node_modules') (Join-Path $Target 'pi\node_modules') /MIR /NFL /NDL /NJH /NJS /NP /R:2 /W:2 | Out-Null
if ($LASTEXITCODE -ge 8) { Fail "copying pi failed (robocopy $LASTEXITCODE)." }
foreach ($file in 'agent.ps1', 'uninstall.ps1', 'install.ps1', 'install.cmd', 'VERSION.txt', 'THIRD-PARTY.txt', 'MANIFEST.sha256') {
    Copy-Item -LiteralPath (Join-Path $Bundle $file) -Destination (Join-Path $Target $file) -Force
}
Copy-Item -LiteralPath (Join-Path $Bundle 'ring-chat\pi\package.json') -Destination (Join-Path $Target 'pi\package.json') -Force
Copy-Item -LiteralPath (Join-Path $Bundle 'ring-chat\pi\package-lock.json') -Destination (Join-Path $Target 'pi\package-lock.json') -Force
Say 'copied.'

Step 'Joining the ring'
if (Test-Path $config) {
    Say "this PC already has the ring's configuration ($config): keeping it as it is."
} else {
    $arguments = @('join', $JoinFile, '--guest')
    if ($Replace) { $arguments += '--replace' }
    & $Setup @arguments
    if ($LASTEXITCODE -ne 0) { Fail "joining failed (code $LASTEXITCODE): read the message above." }
    if ($DeleteJoinFile) {
        Remove-Item -LiteralPath $JoinFile -Force
        Say 'the join file has been deleted.'
    } else {
        Warn "the join file ($JoinFile) holds the ring's secret: delete it now (or run again with -DeleteJoinFile)."
    }
}

if (-not $NoTask) {
    Step "Starting the ring's program automatically"
    & $Setup install --apply --user-steps
    if ($LASTEXITCODE -ne 0) { Warn "the automatic start did not fully succeed (code $LASTEXITCODE): see above. The agent can still start, but the ring's program has to be started by hand." }
}

if (-not $NoFirewall) {
    Step "Firewall: the local network can reach the ring's program"
    if ((Test-Rules) -ge $Rules) {
        Say 'the rules are already there.'
    } else {
        $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
        $command = "& '$Setup' install --apply --admin-steps --home '$RingHome'"
        if ($isAdmin) {
            Invoke-Expression $command
        } else {
            Say 'administrator rights are needed: Windows will ask for a confirmation (UAC). If you refuse, the PC will not hear the other PCs of the ring.'
            try {
                Start-Process -FilePath 'powershell.exe' -Verb RunAs -Wait -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', "$command; Start-Sleep -Seconds 3")
            } catch {
                Warn "confirmation not given: $($_.Exception.Message)"
            }
        }
        if ((Test-Rules) -ge $Rules) { Say 'firewall rules created (Private and domain networks, local network only).' }
        else { Warn "the firewall rules are not there. From an administrator PowerShell: $command" }
    }
}

if (-not $NoShortcut) {
    Step 'Start menu shortcut'
    $programs = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'
    New-Item -ItemType Directory -Force -Path $programs | Out-Null
    $link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $programs 'Qwen Agent.lnk'))
    $link.TargetPath = (Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe')
    $link.Arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $Target 'agent.ps1')`""
    $link.WorkingDirectory = [Environment]::GetFolderPath('MyDocuments')
    $link.Description = 'Coding agent on the Qwen ring'
    $link.Save()
    Say '"Qwen Agent" is in the Start menu; it starts in the Documents folder.'
}

Step 'Done'
Say "To use the agent: open 'Qwen Agent' from the Start menu, or from a command window, in the folder where it should work:"
Say "    powershell -ExecutionPolicy Bypass -File `"$(Join-Path $Target 'agent.ps1')`""
Say "Inside the agent, /ring shows the ring; the key e lets this PC join the ring (about 11 GB of disk are needed) or leave it."
Say "To remove everything: $(Join-Path $Target 'uninstall.ps1')"
