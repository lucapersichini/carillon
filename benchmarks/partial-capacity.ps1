param(
    [Parameter(Mandatory)][pscredential]$Credential,
    [Parameter(Mandatory)][string]$ComputerName,
    [Parameter(Mandatory)][string]$ServerAddress,
    [Parameter(Mandatory)][string]$ClientAddress,
    [int]$Port=7777,
    [ValidateRange(32,128)][int]$Samples=128
)
# Explicit endpoint laboratory. Credentials never enter evidence. Retain remoting.
$ErrorActionPreference='Stop'
if($Port -lt 1024 -or $Port -gt 65535){throw 'Invalid port'}
$null=[Net.IPAddress]::Parse($ServerAddress);$null=[Net.IPAddress]::Parse($ClientAddress)
$repo=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$root=Join-Path $repo ('target/capacity-'+[guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $root | Out-Null
$cli=Join-Path $repo 'target/release/mesh-cli.exe';$peer=Join-Path $repo 'target/release/mesh-peer.exe'
$watch=[Diagnostics.Stopwatch]::StartNew()
$report=[ordered]@{format_version=1;utc=[DateTime]::UtcNow.ToString('o');source_head=(git -C $repo rev-parse HEAD);source_dirty=(@(git -C $repo status --porcelain).Count -gt 0);failed=$false;application_cleanup=$false;remote_access_restored=$false;samples=$Samples;disk_budget_bytes=20MB;cache_payload_budget_bytes=3MB;limitations='Declared store creation budget, not physical RAM/disk exhaustion. Full local SSD baseline is feasible and measured first. Synthetic f32 FFN,16 experts/top2,input256/hidden1024,seed42; persistent TCP mTLS. Windows test network to virtualized VM, not physical LAN. OS page cache uncontrolled; cache budget excludes RSS/router/backend overhead. No real model, DHT or QUIC comparison.'}
$report.binary_hashes=@{cli=(Get-FileHash -LiteralPath $cli).Hash;peer=(Get-FileHash -LiteralPath $peer).Hash}
$report.requester=@{cpu=@(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfLogicalProcessors);ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;os=[Environment]::OSVersion.VersionString;rust=(& rustc --version)}
# Same bounded native process runner on both hosts; async pipes avoid deadlock.
$runner={
    param($exe,$arguments,$deadlineMs=90000)
    $p=[Diagnostics.Process]::new();$w=[Diagnostics.Stopwatch]::StartNew();$peak=0L
    $p.StartInfo.FileName=$exe;$p.StartInfo.Arguments=(@($arguments|ForEach-Object {'"'+[string]$_+'"'}) -join ' ')
    $p.StartInfo.UseShellExecute=$false;$p.StartInfo.CreateNoWindow=$true;$p.StartInfo.WindowStyle='Hidden'
    $p.StartInfo.RedirectStandardOutput=$true;$p.StartInfo.RedirectStandardError=$true
    try{
        $null=$p.Start();$out=$p.StandardOutput.ReadToEndAsync();$err=$p.StandardError.ReadToEndAsync()
        try{$p.PriorityClass='BelowNormal';$p.ProcessorAffinity=[IntPtr]1}catch{if(-not $p.HasExited){throw}}
        while(-not $p.WaitForExit(20)){
            $p.Refresh();$peak=[Math]::Max($peak,$p.WorkingSet64)
            if($w.ElapsedMilliseconds -ge $deadlineMs){$p.Kill();$p.WaitForExit();throw 'Native command watchdog expired'}
        }
        $w.Stop()
        [pscustomobject]@{exit_code=$p.ExitCode;wall_ms=$w.Elapsed.TotalMilliseconds;sampled_peak_working_set_bytes=$peak;stdout=$out.Result;stderr=$err.Result}
    }finally{if($p.Id -and -not $p.HasExited){$p.Kill();$p.WaitForExit()};$p.Dispose()}
}
function Require-Success($result){if($result.exit_code -ne 0){throw "Native exit $($result.exit_code): $($result.stderr)"}}
function Remove-Owned($path,$parent){
    $path=[IO.Path]::GetFullPath($path);$parent=[IO.Path]::GetFullPath($parent)
    if(-not $path.StartsWith($parent+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)){throw 'Cleanup outside owned root'}
    if(Test-Path -LiteralPath $path){
        $items=@(Get-Item -LiteralPath $path -Force)+@(Get-ChildItem -LiteralPath $path -Recurse -Force)
        if(@($items|Where-Object {($_.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0}).Count){throw 'Refuse reparse cleanup'}
        Remove-Item -LiteralPath $path -Recurse -Force
    }
}
$session=$null;$remoteRoot=$null;$rule='MeshMoE-Test-'+[guid]::NewGuid().ToString('N')
$full=Join-Path $root 'oracle';$local=Join-Path $root 'even';$identity=Join-Path $root 'client-id'
$shape=@('--experts','16','--top-k','2','--input-size','256','--hidden-size','1024','--seed','42','--memory-budget-mib','64')
try{
    $report.quota_rejection=& $runner $cli (@('prepare-cache','--cache-dir',$full,'--disk-budget-mib','20')+$shape)
    if($report.quota_rejection.exit_code -eq 0 -or (Test-Path -LiteralPath $full)){throw 'Full store unexpectedly passed declared quota'}
    $report.oracle_preparation=& $runner $cli (@('prepare-cache','--cache-dir',$full,'--disk-budget-mib','64')+$shape);Require-Success $report.oracle_preparation
    $manifest=(Get-FileHash -LiteralPath (Join-Path $full 'manifest.bin')).Hash
    $report.oracle=& $runner $cli @('trace-cached','--cache-dir',$full,'--cache-budget-mib','3','--iterations',"$Samples");Require-Success $report.oracle
    $expected=@($report.oracle.stdout -split '\r?\n' | Where-Object {$_} | ForEach-Object {$_|ConvertFrom-Json})
    if($expected.Count -ne $Samples){throw 'Incomplete oracle'}
    Remove-Owned $full $root
    $report.oracle_removed_before_inference=-not(Test-Path -LiteralPath $full)
    $report.local_preparation=& $runner $cli (@('prepare-cache','--cache-dir',$local,'--disk-budget-mib','20','--owned-parity','even')+$shape);Require-Success $report.local_preparation
    $report.local_inventory=@(Get-ChildItem -LiteralPath $local | Select-Object Name,Length)
    if((Get-FileHash -LiteralPath (Join-Path $local 'manifest.bin')).Hash -ne $manifest){throw 'Local manifest mismatch'}
    $session=New-PSSession -ComputerName $ComputerName -Authentication Negotiate -Credential $Credential
    $report.provider=Invoke-Command -Session $session -ScriptBlock {
        $os=Get-CimInstance Win32_OperatingSystem;$cs=Get-CimInstance Win32_ComputerSystem
        if($os.FreePhysicalMemory -lt 524288 -or (Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='C:'").FreeSpace -lt 2GB){throw 'Insufficient server headroom'}
        @{cpu=@(Get-CimInstance Win32_Processor|Select-Object Name,NumberOfCores);ram_bytes=$cs.TotalPhysicalMemory;free_ram_kib=$os.FreePhysicalMemory;os=$os.Caption;manufacturer=$cs.Manufacturer;model=$cs.Model}
    }
    $remoteRoot=Invoke-Command -Session $session -ScriptBlock {$p=Join-Path $env:ProgramData ('MeshMoE-Test-'+[guid]::NewGuid().ToString('N'));New-Item -ItemType Directory -Path $p|Out-Null;$p}
    $report.remote_root=$remoteRoot;$report.firewall_rule=$rule
    foreach($exe in @($cli,$peer)){Copy-Item -LiteralPath $exe -Destination $remoteRoot -ToSession $session}
    $report.remote_hashes=Invoke-Command -Session $session -ArgumentList $remoteRoot -ScriptBlock {param($r) @{cli=(Get-FileHash -LiteralPath (Join-Path $r 'mesh-cli.exe')).Hash;peer=(Get-FileHash -LiteralPath (Join-Path $r 'mesh-peer.exe')).Hash}}
    if($report.remote_hashes.cli -ne $report.binary_hashes.cli -or $report.remote_hashes.peer -ne $report.binary_hashes.peer){throw 'Copied executable mismatch'}
    $report.remote_preparation=Invoke-Command -Session $session -ArgumentList $remoteRoot,$runner.ToString(),($shape -join '|') -ScriptBlock {
        param($r,$run,$shapeText)
        $result=& ([scriptblock]::Create($run)) (Join-Path $r 'mesh-cli.exe') (@('prepare-cache','--cache-dir',(Join-Path $r 'odd'),'--disk-budget-mib','20','--owned-parity','odd')+($shapeText -split '\|'))
        @{process=$result;inventory=@(Get-ChildItem -LiteralPath (Join-Path $r 'odd')|Select-Object Name,Length);manifest=(Get-FileHash -LiteralPath (Join-Path $r 'odd/manifest.bin')).Hash}
    }
    Require-Success $report.remote_preparation.process
    if($report.remote_preparation.manifest -ne $manifest){throw 'Remote manifest mismatch'}
    $report.manifest_sha256=$manifest
    $idResult=& $runner $peer @('init-identity',$identity);Require-Success $idResult
    Invoke-Command -Session $session -ArgumentList $remoteRoot -ScriptBlock {param($r) & (Join-Path $r 'mesh-peer.exe') init-identity (Join-Path $r 'server-id')|Out-Null;if($LASTEXITCODE -ne 0){throw 'Remote identity failed'}}
    $cert=Join-Path $root 'server-cert.der'
    Copy-Item -LiteralPath (Join-Path $remoteRoot 'server-id/cert.der') -Destination $cert -FromSession $session
    Copy-Item -LiteralPath (Join-Path $identity 'cert.der') -Destination (Join-Path $remoteRoot 'client-cert.der') -ToSession $session
    Invoke-Command -Session $session -ArgumentList $remoteRoot,$rule,$Port,$ServerAddress,$ClientAddress -ScriptBlock {
        param($r,$rule,$port,$server,$client)
        if(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue){throw 'Port occupied'}
        New-NetFirewallRule -Name $rule -DisplayName $rule -Direction Inbound -Action Allow -Protocol TCP -LocalPort $port -LocalAddress $server -RemoteAddress $client -Program (Join-Path $r 'mesh-peer.exe') -Profile Any|Out-Null
    }
    $startProvider={
        param($r,$address,$port,$label,$connections)
        $a=@('serve',"${address}:$port",$connections,'odd','--persistent','--timeout-secs','5','--cache-dir',(Join-Path $r 'odd'),'--cache-budget-mib','3','--tls-cert',(Join-Path $r 'server-id/cert.der'),'--tls-key',(Join-Path $r 'server-id/key.der'),'--trust-cert',(Join-Path $r 'client-cert.der'))
        $p=Start-Process -FilePath (Join-Path $r 'mesh-peer.exe') -ArgumentList $a -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $r "$label.out") -RedirectStandardError (Join-Path $r "$label.err")
        $p.PriorityClass='BelowNormal';$p.ProcessorAffinity=[IntPtr]1
        $end=[DateTime]::UtcNow.AddSeconds(10)
        do{if((Get-Content -LiteralPath (Join-Path $r "$label.out") -ErrorAction SilentlyContinue|Select-Object -First 1) -like 'READY *'){return $p.Id};if($p.HasExited){throw 'Provider exited before READY'};Start-Sleep -Milliseconds 50}while([DateTime]::UtcNow -lt $end)
        throw 'Provider startup timeout'
    }
    $requests=$Samples+@($expected|ForEach-Object {$_.routes}|Where-Object {$_%2 -eq 1}).Count
    $connections=[int][Math]::Ceiling($requests/256.0)
    $providerPid=Invoke-Command -Session $session -ScriptBlock $startProvider -ArgumentList $remoteRoot,$ServerAddress,$Port,'first',$connections
    $flags=@('run-trace',"${ServerAddress}:$Port",'--persistent','--timeout-secs','5','--cache-dir',$local,'--cache-budget-mib','3','--tls-cert',(Join-Path $identity 'cert.der'),'--tls-key',(Join-Path $identity 'key.der'),'--trust-cert',$cert)
    $report.distributed=& $runner $peer ($flags+@('--iterations',"$Samples")) 120000;Require-Success $report.distributed
    $actual=@($report.distributed.stdout -split '\r?\n'|Where-Object {$_}|ForEach-Object {$_|ConvertFrom-Json})
    if($actual.Count -ne $expected.Count){throw 'Incomplete distributed trace'}
    $maxError=0.0;$seen=[Collections.Generic.HashSet[int]]::new()
    for($i=0;$i -lt $Samples;$i++){
        if($actual[$i].model_id -ne $expected[$i].model_id -or ($actual[$i].routes -join ',') -ne ($expected[$i].routes -join ',') -or $actual[$i].input_index -ne $i -or $actual[$i].output.Count -ne 256){throw 'Trace metadata mismatch'}
        foreach($id in $actual[$i].routes){$null=$seen.Add($id)}
        for($j=0;$j -lt 256;$j++){$e=[Math]::Abs($actual[$i].output[$j]-$expected[$i].output[$j]);if([double]::IsNaN($e) -or [double]::IsInfinity($e)){throw 'Non-finite output'};$maxError=[Math]::Max($maxError,$e)}
        if($actual[$i].cache.resident_bytes -gt 3MB){throw 'Cache payload budget exceeded'}
    }
    if($maxError -gt 0.00001){throw 'Output mismatch'}
    $report.validation=@{outputs=$actual.Count;max_absolute_error=$maxError;experts_seen=@($seen|Sort-Object);last_requester_cache=$actual[-1].cache}
    $report.provider_before_stop=Invoke-Command -Session $session -ArgumentList $providerPid,$remoteRoot -ScriptBlock {param($n,$r) $p=Get-Process -Id $n -ErrorAction SilentlyContinue;if($p -and $p.Path -ne (Join-Path $r 'mesh-peer.exe')){throw 'Unexpected process'};$metrics=$null;if($p){$metrics=@{working_set_bytes=$p.WorkingSet64;peak_working_set_bytes=$p.PeakWorkingSet64};if(-not $p.WaitForExit(6000)){Stop-Process -Id $n -Force}};@{metrics=$metrics;stdout=(Get-Content -LiteralPath (Join-Path $r 'first.out') -Raw);stderr=(Get-Content -LiteralPath (Join-Path $r 'first.err') -Raw)}}
    $mixed=@($expected|Where-Object {@($_.routes|Where-Object {$_%2 -eq 1}).Count -gt 0})[0].input_index
    $report.provider_offline=& $runner $peer ($flags+@('--trace-start',"$mixed",'--iterations','1')) 15000
    if($report.provider_offline.exit_code -eq 0 -or $report.provider_offline.stdout){throw 'Offline provider unexpectedly produced output'}
    $null=Invoke-Command -Session $session -ScriptBlock $startProvider -ArgumentList $remoteRoot,$ServerAddress,$Port,'restarted',1
    $report.recovered=& $runner $peer ($flags+@('--trace-start',"$mixed",'--iterations','1'));Require-Success $report.recovered
    $recovered=$report.recovered.stdout|ConvertFrom-Json
    if(($recovered.output -join ',') -ne ($expected[$mixed].output -join ',')){throw 'Recovery output mismatch'}
    $report.recovery_verified=$true
}catch{$report.failed=$true;$report.error=$_.ToString()}finally{
    if($session -and $remoteRoot){try{
        $report.remote_cleanup=Invoke-Command -Session $session -ArgumentList $remoteRoot,$rule -ScriptBlock {
            param($r,$rule)
            $r=[IO.Path]::GetFullPath($r)
            if((Split-Path $r -Parent) -ne $env:ProgramData -or (Split-Path $r -Leaf) -notmatch '^MeshMoE-Test-[0-9a-f]{32}$'){throw 'Invalid remote cleanup root'}
            $items=@(Get-Item -LiteralPath $r -Force)+@(Get-ChildItem -LiteralPath $r -Recurse -Force)
            if(@($items|Where-Object {($_.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0}).Count){throw 'Remote reparse cleanup refused'}
            foreach($p in @(Get-Process -Name mesh-peer,mesh-cli -ErrorAction SilentlyContinue|Where-Object {$_.Path -in @((Join-Path $r 'mesh-peer.exe'),(Join-Path $r 'mesh-cli.exe'))})){Stop-Process -Id $p.Id -Force}
            if(Get-NetFirewallRule -Name $rule -ErrorAction SilentlyContinue){Remove-NetFirewallRule -Name $rule}
            $bytes=($items|Where-Object {-not $_.PSIsContainer}|Measure-Object Length -Sum).Sum
            Remove-Item -LiteralPath $r -Recurse -Force
            @{removed_bytes=$bytes;directory_absent=(-not(Test-Path -LiteralPath $r));rule_absent=(-not[bool](Get-NetFirewallRule -Name $rule -ErrorAction SilentlyContinue))}
        }
        $report.application_cleanup=$report.remote_cleanup.directory_absent -and $report.remote_cleanup.rule_absent
    }catch{$report.failed=$true;$report.cleanup_error=$_.ToString()}}
    if($session){Remove-PSSession $session}
    foreach($path in @($full,$local,$identity)){Remove-Owned $path $root}
    $watch.Stop();$report.harness_wall_ms=$watch.Elapsed.TotalMilliseconds
    $destination=Join-Path $repo 'docs/benchmarks/partial-capacity-results.json';$history=@()
    if(Test-Path -LiteralPath $destination){$history=@((Get-Content -LiteralPath $destination -Raw|ConvertFrom-Json).attempts)}
    @{format_version=1;attempts=@($history)+@($report)}|ConvertTo-Json -Depth 20|Set-Content -LiteralPath $destination -Encoding utf8
    Write-Output "Evidence: $destination"
}
if($report.failed){throw $report.error}
