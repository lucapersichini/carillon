param([int]$Iterations = 100)
$ErrorActionPreference = 'Stop'
if ($Iterations -lt 1 -or $Iterations -gt 100000) { throw 'Iterations must be 1..100000' }
cargo build --release -p mesh-cli
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
$binary = Join-Path $PSScriptRoot '../target/release/mesh-cli.exe'
$scratch = Join-Path $PSScriptRoot ('../target/cache-benchmark-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $scratch | Out-Null
$results = foreach ($shape in @(@(32,128),@(128,512),@(512,2048))) {
    $d,$h = $shape
    $directory = Join-Path $scratch "d$d-h$h"
    $prepared = & $binary prepare-cache --cache-dir $directory --experts 16 --top-k 2 --input-size $d --hidden-size $h --seed 42 --disk-budget-mib 256 --memory-budget-mib 64
    if ($LASTEXITCODE -ne 0) { throw 'Preparation failed' }
    $preparation = $prepared | ConvertFrom-Json
    foreach ($slots in @(1,2)) {
        $budget = [Math]::Ceiling($slots*$preparation.expert_payload_bytes/1MB)
        $line = & $binary bench-cached --cache-dir $directory --cache-budget-mib $budget --memory-budget-mib 64 --backend matrix --iterations $Iterations
        if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed' }
        $result = $line | ConvertFrom-Json
        $result | Add-Member -NotePropertyName preparation -NotePropertyValue $preparation
        $result | Add-Member -NotePropertyName requested_payload_slots -NotePropertyValue $slots
        $result
    }
}
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name
$ram = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
$disks = @(Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType)
$report = [ordered]@{
    utc = [DateTime]::UtcNow.ToString('o'); cpu=$cpu; ram_bytes=$ram
    os=[Environment]::OSVersion.VersionString; rust=(rustc --version)
    backend='matrixmultiply 0.3.10'; precision='f32'; quantization='none'
    storage_inventory=$disks; network='none'; page_cache='uncontrolled; RAM-cache-cold is not cold physical SSD'
    scratch_directory=$scratch; iterations=$Iterations; measurements=@($results)
}
$output = Join-Path $PSScriptRoot '../docs/benchmarks/ssd-cache-results.json'
$report | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $output -Encoding utf8
Write-Output "Results: $output"
$results | Select-Object input_size,hidden_size,requested_payload_slots,ram_cache_cold_us,warm_mean_us,@{N='loads';E={$_.cache.loads}},@{N='evictions';E={$_.cache.evictions}} | Format-Table
# Stores remain in ignored target/ for inspection; each run uses a fresh directory.
