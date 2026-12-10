param(
    [Parameter(Mandatory)][pscredential]$Credential,
    [Parameter(Mandatory)][string]$ComputerName,
    [Parameter(Mandatory)][string]$ServerAddress,
    [Parameter(Mandatory)][string]$ClientAddress,
    [int]$Port=7777,
    [int]$Trials=3,
    [int]$Iterations=20,
    [switch]$Sized,
    [switch]$TransportComparison,
    [switch]$RoundTripComparison
)
# Explicit paired endpoints only. No credentials are written into evidence.
$ErrorActionPreference='Stop'
if ($Trials -lt 1 -or $Trials -gt 5 -or $Iterations -lt 2 -or $Iterations -gt 40 -or $Port -lt 1024 -or $Port -gt 65535) {throw 'Invalid bounded test parameters'}
if($RoundTripComparison -and $Iterations -gt 32){throw 'RoundTripComparison is bounded to <=32 iterations within one session'}
if($RoundTripComparison -and -not $TransportComparison){throw 'RoundTripComparison requires TransportComparison'}
if($TransportComparison -and -not $Sized){throw 'TransportComparison requires Sized for the matched three-shape experiment'}
$null=[Net.IPAddress]::Parse($ServerAddress);$null=[Net.IPAddress]::Parse($ClientAddress)
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot ('../target/remote-server-'+[guid]::NewGuid().ToString('N'))))
New-Item -ItemType Directory -Path $root | Out-Null
$binary=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../target/release/mesh-peer.exe')).Path
$cli=if($Sized){(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../target/release/mesh-cli.exe')).Path}else{$null}
$localStores=[Collections.Generic.List[string]]::new()
$identity=Join-Path $root 'client-id'
$report=[ordered]@{format_version=1;utc=[DateTime]::UtcNow.ToString('o');source_head=(git rev-parse HEAD);source_dirty=(@(git status --porcelain).Count -gt 0);binary_sha256=(Get-FileHash -LiteralPath $binary).Hash;server=$ComputerName;server_address=$ServerAddress;client_address=$ClientAddress;port=$Port;trials=$Trials;iterations=$Iterations;failed=$false;error=$null;remote_root=$null;application_cleanup=$false;remote_access_restored=$false;limitations='Windows test network network; server is virtual, not two physical LAN PCs. Default synthetic 16 experts/top2/input64/hidden256/seed42/reference f32; no quantization, SSD cache, DHT, QUIC or real model. One provider, one requesting peer, one CPU affinity bit and below-normal provider priority. Network path, virtualization load and power state uncontrolled. Access setup/cleanup and WinRM control traffic are not inference latency.'}
$report.requester=[ordered]@{cpu=(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name);ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;os=[Environment]::OSVersion.VersionString}
$report.sized=[bool]$Sized
$report.transport_comparison=[bool]$TransportComparison
$report.roundtrip_comparison=[bool]$RoundTripComparison
if($Sized){$report.cli_sha256=(Get-FileHash -LiteralPath $cli).Hash;$report.limitations='Three cached synthetic shapes (32/128,256/1024,1024/4096),16experts/top2/seed42/reference f32. Identical manifests verified after independent weight generation; cache budgets hold two experts, not total RSS. First application-cold observation retained/excluded from repeated summaries; OS page cache uncontrolled. Windows test network network to virtualized VM, provider one CPU affinity bit/BelowNormal. No DHT, QUIC, adaptive placement, reverse roles, real model or physical LAN. Remoting access deliberately retained by user request.'}
if($TransportComparison){$report.limitations='Matched TCP/mTLS persistent versus QUIC/mTLS on routed Windows test network to virtualized VM. Independent fresh peer processes; alternating transport order per trial; reference f32 fixed inputs,16experts/top2/seed42. Both stores complete for local baseline. One affinity bit/BelowNormal provider. First Ping includes measured successful connection setup; subsequent Ping has no expert work but includes application framing/crypto/OS scheduling. Setup excludes transport/runtime construction and failures. Cache payload is not RSS; physical storage/page cache/power/background load uncontrolled. No packet-hop/one-way attribution or physical LAN. Remoting retained by user request.'}
if($RoundTripComparison){$report.limitations+=' Roundtrip experiment rotates baseline Describe+two Execute, cached-metadata two Execute, and cached-metadata one ExecuteBatch. Metadata age <=30s with explicit preparation timers; no automatic refresh/replay after dispatch. Local full-store oracle is explicit. Batch server executes sequentially, not parallel CPU or batched GEMM.'}
$session=$null;$remoteRoot=$null;$ruleName='MeshMoE-Test-'+[guid]::NewGuid().ToString('N');$runs=[Collections.Generic.List[object]]::new();$watch=[Diagnostics.Stopwatch]::StartNew()
try {
    $session=New-PSSession -ComputerName $ComputerName -Authentication Negotiate -Credential $Credential -SessionOption (New-PSSessionOption -OpenTimeout 10000 -OperationTimeout 15000)
    $report.provider=Invoke-Command -Session $session -ScriptBlock {
        $os=Get-CimInstance Win32_OperatingSystem;$cs=Get-CimInstance Win32_ComputerSystem
        [pscustomobject]@{computer=$env:COMPUTERNAME;os=$os.Caption;version=$os.Version;manufacturer=$cs.Manufacturer;model=$cs.Model;ram_bytes=$cs.TotalPhysicalMemory;free_ram_kib=$os.FreePhysicalMemory;cpu=@(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors);disk=@(Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3' | Select-Object DeviceID,Size,FreeSpace);tools=@(Get-Command rustc,cargo,git -ErrorAction SilentlyContinue | Select-Object Name,Source)}
    }
    if ($report.provider.free_ram_kib -lt 524288) {throw 'Less than 512MiB available RAM; do not start test'}
    $remoteRoot=Invoke-Command -Session $session -ScriptBlock {
        $path=Join-Path $env:ProgramData ('MeshMoE-Test-'+[guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $path | Out-Null
        $path
    }
    $report.remote_root=$remoteRoot;$report.firewall_rule=$ruleName
    Copy-Item -LiteralPath $binary -Destination (Join-Path $remoteRoot 'mesh-peer.exe') -ToSession $session
    if($Sized){Copy-Item -LiteralPath $cli -Destination (Join-Path $remoteRoot 'mesh-cli.exe') -ToSession $session}
    & $binary init-identity $identity | Out-Null
    if ($LASTEXITCODE -ne 0) {throw 'Local identity generation failed'}
    $serverIdentity=Invoke-Command -Session $session -ArgumentList $remoteRoot -ScriptBlock {
        param($root)
        $exe=Join-Path $root 'mesh-peer.exe';$id=Join-Path $root 'server-id'
        & $exe init-identity $id | Out-Null
        if ($LASTEXITCODE -ne 0) {throw 'Remote identity generation failed'}
        [pscustomobject]@{binary_hash=(Get-FileHash -LiteralPath $exe).Hash;cert_hash=(Get-FileHash -LiteralPath (Join-Path $id 'cert.der')).Hash}
    }
    if ($serverIdentity.binary_hash -ne $report.binary_sha256) {throw 'Copied binary hash mismatch'}
    $serverCert=Join-Path $root 'server-cert.der'
    Copy-Item -LiteralPath (Join-Path $remoteRoot 'server-id/cert.der') -Destination $serverCert -FromSession $session
    if ((Get-FileHash -LiteralPath $serverCert).Hash -ne $serverIdentity.cert_hash) {throw 'Public server certificate mismatch'}
    Copy-Item -LiteralPath (Join-Path $identity 'cert.der') -Destination (Join-Path $remoteRoot 'client-cert.der') -ToSession $session
    $report.server_certificate_sha256=$serverIdentity.cert_hash
    $report.client_certificate_sha256=(Get-FileHash -LiteralPath (Join-Path $identity 'cert.der')).Hash
    Invoke-Command -Session $session -ArgumentList $ruleName,$Port,$ServerAddress,$ClientAddress,$remoteRoot,([bool]$TransportComparison) -ScriptBlock {
        param($rule,$port,$server,$client,$root,$transportComparison)
        if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {throw 'Test port already occupied'}
        if ($transportComparison -and (Get-NetUDPEndpoint -LocalPort $port -ErrorAction SilentlyContinue)) {throw 'UDP test port already occupied'}
        New-NetFirewallRule -Name $rule -DisplayName $rule -Direction Inbound -Action Allow -Protocol TCP -LocalPort $port -LocalAddress $server -RemoteAddress $client -Program (Join-Path $root 'mesh-peer.exe') -Profile Any | Out-Null
        if ($transportComparison) {New-NetFirewallRule -Name ($rule+'-UDP') -DisplayName ($rule+'-UDP') -Direction Inbound -Action Allow -Protocol UDP -LocalPort $port -LocalAddress $server -RemoteAddress $client -Program (Join-Path $root 'mesh-peer.exe') -Profile Any | Out-Null}
    }
    $shapes=@(@{input=64;hidden=256})
    if($Sized){$shapes=@(@{input=32;hidden=128},@{input=256;hidden=1024},@{input=1024;hidden=4096})}
    $report.preparations=[Collections.Generic.List[object]]::new()
    foreach($shape in $shapes){
    $cacheLocal=$null;$cacheRemote=$null;$budgetMiB=1
    if($Sized){
        $shapeLabel="d$($shape.input)-h$($shape.hidden)"
        $cacheLocal=Join-Path $root $shapeLabel;$cacheRemote=Join-Path $remoteRoot $shapeLabel
        $localStores.Add($cacheLocal)
        $preparing=[Diagnostics.Stopwatch]::StartNew()
        $prepared=(& $cli prepare-cache --cache-dir $cacheLocal --experts 16 --top-k 2 --input-size $shape.input --hidden-size $shape.hidden --seed 42 --memory-budget-mib 64 --disk-budget-mib 600) | ConvertFrom-Json
        if($LASTEXITCODE -ne 0){throw 'Local weight preparation failed'}
        $preparing.Stop();$budgetMiB=[int][Math]::Ceiling(2*$prepared.expert_payload_bytes/1MB)
        $remotePrepared=Invoke-Command -Session $session -ArgumentList $remoteRoot,$cacheRemote,$shape.input,$shape.hidden,$shapeLabel -ScriptBlock {
            param($root,$store,$inputSize,$hiddenSize,$label)
            if((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory -lt 524288){throw 'Available memory below 512MiB before preparation'}
            if((Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='C:'").FreeSpace -lt 2GB){throw 'Less than 2GiB free disk'}
            $output=Join-Path $root "$label-prepare.out";$errorFile=Join-Path $root "$label-prepare.err"
            $arguments=@('prepare-cache','--cache-dir',$store,'--experts','16','--top-k','2','--input-size',$inputSize,'--hidden-size',$hiddenSize,'--seed','42','--memory-budget-mib','64','--disk-budget-mib','600')
            $watch=[Diagnostics.Stopwatch]::StartNew()
            $p=[Diagnostics.Process]::new()
            $p.StartInfo.FileName=Join-Path $root 'mesh-cli.exe'
            $p.StartInfo.Arguments=(@($arguments | ForEach-Object {'"'+[string]$_+'"'}) -join ' ')
            $p.StartInfo.UseShellExecute=$false;$p.StartInfo.CreateNoWindow=$true
            $p.StartInfo.WindowStyle=[Diagnostics.ProcessWindowStyle]::Hidden
            $p.StartInfo.RedirectStandardOutput=$true;$p.StartInfo.RedirectStandardError=$true
            $null=$p.Start()
            try{
                $outputTask=$p.StandardOutput.ReadToEndAsync();$errorTask=$p.StandardError.ReadToEndAsync()
                try{$p.PriorityClass='BelowNormal';$p.ProcessorAffinity=[IntPtr]1}catch{if(-not $p.HasExited){throw}}
                $timedOut=-not $p.WaitForExit(90000)
                if($timedOut){$p.Kill();$p.WaitForExit()}
                $outputText=$outputTask.Result;$errorText=$errorTask.Result
                $outputText | Set-Content -LiteralPath $output;$errorText | Set-Content -LiteralPath $errorFile
                $watch.Stop();$exitCode=$p.ExitCode
                if($timedOut -or $exitCode -ne 0){throw "Weight preparation failed: exit=$exitCode timeout=$timedOut stderr=$errorText stdout=$outputText"}
                [pscustomobject]@{result=($outputText | ConvertFrom-Json);exit_code=$exitCode;wall_ms=$watch.Elapsed.TotalMilliseconds;cli_sha256=(Get-FileHash -LiteralPath (Join-Path $root 'mesh-cli.exe')).Hash;manifest_sha256=(Get-FileHash -LiteralPath (Join-Path $store 'manifest.bin')).Hash}
            }finally{if(-not $p.HasExited){$p.Kill();$p.WaitForExit()};$p.Dispose()}
        }
        $manifestHash=(Get-FileHash -LiteralPath (Join-Path $cacheLocal 'manifest.bin')).Hash
        if($remotePrepared.cli_sha256 -ne $report.cli_sha256 -or $remotePrepared.manifest_sha256 -ne $manifestHash){throw 'Prepared manifest or CLI identity mismatch'}
        $report.preparations.Add([ordered]@{input_size=$shape.input;hidden_size=$shape.hidden;cache_budget_mib=$budgetMiB;manifest_sha256=$manifestHash;local=$prepared;remote=$remotePrepared;local_wall_ms=$preparing.Elapsed.TotalMilliseconds})
    }
    for ($trial=0;$trial -lt $Trials;$trial++) {
        $modes=if ($TransportComparison) {if ($trial%2 -eq 0) {@('tcp','quic')} else {@('quic','tcp')}} elseif ($trial%2 -eq 0) {@($true,$false)} else {@($false,$true)}
        foreach ($selected in $modes) {
            $quic=$TransportComparison -and $selected -eq 'quic'
            $persistent=if($TransportComparison){-not $quic}else{[bool]$selected}
            $mode=if ($quic) {'quic'} elseif ($persistent) {'persistent'} else {'one'};$label="server-d$($shape.input)-$trial-$mode"
            Write-Output "Running remote $label"
            $pidInfo=Invoke-Command -Session $session -ArgumentList $remoteRoot,$ServerAddress,$Port,$Iterations,$persistent,$label,$cacheRemote,$budgetMiB,$quic,([bool]$RoundTripComparison) -ScriptBlock {
                param($root,$address,$port,$iterations,$persistent,$label,$cache,$budget,$quic,$roundTripComparison)
                $exe=Join-Path $root 'mesh-peer.exe';$count=if ($persistent -or $quic) {1} else {$iterations*4}
                $serverArguments=@('serve',"${address}:$port",$count,'all','--tls-cert',(Join-Path $root 'server-id/cert.der'),'--tls-key',(Join-Path $root 'server-id/key.der'),'--trust-cert',(Join-Path $root 'client-cert.der'),'--timeout-secs','5')
                if ($persistent) {$serverArguments+='--persistent'}
                if ($quic) {$serverArguments+='--quic'}
                if ($roundTripComparison) {$serverArguments+='--expert-batches'}
                if($cache){$serverArguments+=@('--cache-dir',$cache,'--cache-budget-mib',$budget)}
                $p=Start-Process -FilePath $exe -ArgumentList $serverArguments -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $root "$label.out") -RedirectStandardError (Join-Path $root "$label.err")
                $p.PriorityClass='BelowNormal';$p.ProcessorAffinity=[IntPtr]1
                $deadline=[DateTime]::UtcNow.AddSeconds(10)
                do {
                    $line=Get-Content -LiteralPath (Join-Path $root "$label.out") -ErrorAction SilentlyContinue | Select-Object -First 1
                    if ($line -and $line.StartsWith('READY ')) {return [pscustomobject]@{pid=$p.Id;ready=$line;priority=$p.PriorityClass.ToString();affinity=$p.ProcessorAffinity.ToInt64()}}
                    if ($p.HasExited) {throw "Provider exited: $(Get-Content -LiteralPath (Join-Path $root "$label.err") -Raw)"}
                    Start-Sleep -Milliseconds 50
                } while ([DateTime]::UtcNow -lt $deadline)
                throw 'Provider readiness timeout'
            }
            $outDir=Join-Path $root "d$($shape.input)-trial-$trial-$mode"
            $parameters=@{Address="${ServerAddress}:$Port";IdentityDirectory=$identity;TrustedCertificate=$serverCert;OutputDirectory=$outDir;PeerBinary=$binary;Iterations=$Iterations;TimeoutSeconds=5;CommandDeadlineSeconds=120;NetworkDescription='Windows client -> virtualized Windows, Windows test network subnets; link speed/switch topology unmeasured'}
            if ($persistent) {$parameters.Persistent=$true}
            if ($quic) {$parameters.Quic=$true}
            if ($RoundTripComparison) {$parameters.RoundTripComparison=$true}
            if($cacheLocal){$parameters.CacheDirectory=$cacheLocal;$parameters.CacheBudgetMiB=$budgetMiB}
            try {
                & (Join-Path $PSScriptRoot 'lan-peer.ps1') @parameters
                $benchmark=Get-Content -LiteralPath (Join-Path $outDir 'report.json') -Raw | ConvertFrom-Json
                $runs.Add([ordered]@{trial=$trial;mode=$mode;input_size=$shape.input;hidden_size=$shape.hidden;provider=$pidInfo;report=$benchmark})
                if ($benchmark.failed) {throw 'Requester benchmark reported failure'}
            } finally {
                if (($runs.Count -eq 0 -or $runs[-1].trial -ne $trial -or $runs[-1].mode -ne $mode) -and (Test-Path -LiteralPath (Join-Path $outDir 'report.json'))) {
                    $runs.Add([ordered]@{trial=$trial;mode=$mode;input_size=$shape.input;hidden_size=$shape.hidden;provider=$pidInfo;report=(Get-Content -LiteralPath (Join-Path $outDir 'report.json') -Raw | ConvertFrom-Json)})
                }
                $stats=Invoke-Command -Session $session -ArgumentList $remoteRoot,$pidInfo.pid,$label -ScriptBlock {
                    param($root,$pidNumber,$label)
                    $p=Get-Process -Id $pidNumber -ErrorAction SilentlyContinue
                    $metrics=$null
                    $grace=[Diagnostics.Stopwatch]::StartNew();$forced=$false
                    if ($p -and $p.Path -eq (Join-Path $root 'mesh-peer.exe')) {
                        $metrics=[pscustomobject]@{working_set_bytes=$p.WorkingSet64;peak_working_set_bytes=$p.PeakWorkingSet64;cpu_seconds=$p.CPU}
                        if(-not $p.WaitForExit(6000)) {$forced=$true;Stop-Process -Id $pidNumber -Force}
                    }
                    $grace.Stop()
                    [pscustomobject]@{metrics=$metrics;grace_wait_ms=$grace.Elapsed.TotalMilliseconds;forced_stop=$forced;stdout=(Get-Content -LiteralPath (Join-Path $root "$label.out") -Raw -ErrorAction SilentlyContinue);stderr=(Get-Content -LiteralPath (Join-Path $root "$label.err") -Raw -ErrorAction SilentlyContinue)}
                }
                $stats | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $root "$label-provider.json") -Encoding utf8
                if ($runs.Count -gt 0 -and $runs[-1].trial -eq $trial -and $runs[-1].mode -eq $mode) {$runs[-1].provider_after=$stats}
            }
        }
    }
    }
} catch {$report.failed=$true;$report.error=$_.ToString()} finally {
    if ($session -and $remoteRoot) {
        try {
            $report.cleanup=Invoke-Command -Session $session -ArgumentList $remoteRoot,$ruleName -ScriptBlock {
                param($root,$rule)
                $root=[IO.Path]::GetFullPath($root)
                if ((Split-Path $root -Parent) -ne $env:ProgramData -or (Split-Path $root -Leaf) -notmatch '^MeshMoE-Test-[0-9a-f]{32}$') {throw 'Refuse cleanup outside owned root'}
                if (((Get-Item -LiteralPath $root -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {throw 'Refuse reparse root'}
                $processes=@(Get-Process -Name mesh-peer,mesh-cli -ErrorAction SilentlyContinue | Where-Object {$_.Path -in @((Join-Path $root 'mesh-peer.exe'),(Join-Path $root 'mesh-cli.exe'))})
                foreach ($p in $processes) {Stop-Process -Id $p.Id -Force}
                foreach ($ownedRule in @($rule,($rule+'-UDP'))) {if (Get-NetFirewallRule -Name $ownedRule -ErrorAction SilentlyContinue) {Remove-NetFirewallRule -Name $ownedRule}}
                $items=@(Get-ChildItem -LiteralPath $root -Force -Recurse)
                foreach($item in $items){if(-not ([IO.Path]::GetFullPath($item.FullName)).StartsWith($root+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)){throw 'Cleanup escaped owned root'}}
                if (@($items | Where-Object {($_.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0}).Count -gt 0) {throw 'Refuse cleanup of reparse points'}
                $bytes=($items | Where-Object {-not $_.PSIsContainer} | Measure-Object Length -Sum).Sum
                Remove-Item -LiteralPath $root -Recurse -Force
                [pscustomobject]@{removed_bytes=$bytes;directory_absent=(-not(Test-Path -LiteralPath $root));rule_absent=(-not [bool](Get-NetFirewallRule -Name $rule -ErrorAction SilentlyContinue));udp_rule_absent=(-not [bool](Get-NetFirewallRule -Name ($rule+'-UDP') -ErrorAction SilentlyContinue));udp_endpoints=@(Get-NetUDPEndpoint -LocalPort $using:Port -ErrorAction SilentlyContinue).Count;port_listeners=@(Get-NetTCPConnection -LocalPort $using:Port -State Listen -ErrorAction SilentlyContinue).Count;processes_stopped=$processes.Count}
            }
            $report.application_cleanup=$report.cleanup.directory_absent -and $report.cleanup.rule_absent -and $report.cleanup.udp_rule_absent -and $report.cleanup.udp_endpoints -eq 0 -and $report.cleanup.port_listeners -eq 0
        } catch {$report.failed=$true;$report.cleanup_error=$_.ToString()}
    }
    if ($session) {Remove-PSSession $session}
    $localRemoved=0L
    foreach($store in $localStores){
        $path=[IO.Path]::GetFullPath($store)
        if(-not $path.StartsWith($root+[IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)){throw 'Local cleanup escaped owned root'}
        if(Test-Path -LiteralPath $path){
            $items=@(Get-Item -LiteralPath $path -Force)+@(Get-ChildItem -LiteralPath $path -Recurse -Force)
            if(@($items|Where-Object {($_.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0}).Count -gt 0){throw 'Refuse local reparse cleanup'}
            $localRemoved+=($items|Where-Object {-not $_.PSIsContainer}|Measure-Object Length -Sum).Sum
            Remove-Item -LiteralPath $path -Recurse -Force
        }
    }
    $report.local_weights_removed_bytes=$localRemoved
    foreach ($name in @('key.der','cert.der')) { $file=Join-Path $identity $name;if(Test-Path -LiteralPath $file){Remove-Item -LiteralPath $file -Force} }
    if ((Test-Path -LiteralPath $identity) -and @(Get-ChildItem -LiteralPath $identity -Force).Count -eq 0) {Remove-Item -LiteralPath $identity}
    $watch.Stop();$report.harness_wall_ms=$watch.Elapsed.TotalMilliseconds;$report.runs=$runs.ToArray()
    $file=if($RoundTripComparison){'routed-roundtrips-results.json'}elseif($TransportComparison){'routed-transport-results.json'}elseif($Sized){'routed-sizes-results.json'}else{'routed-server-results.json'}
    $destination=Join-Path $PSScriptRoot ('../docs/benchmarks/'+$file);$history=@()
    if(Test-Path -LiteralPath $destination){$history=@((Get-Content -LiteralPath $destination -Raw | ConvertFrom-Json).attempts)}
    [ordered]@{format_version=1;attempts=@($history)+@($report)} | ConvertTo-Json -Depth 24 | Set-Content -LiteralPath $destination -Encoding utf8
    Write-Output "Evidence: $destination"
}
if($report.failed){throw $report.error}
