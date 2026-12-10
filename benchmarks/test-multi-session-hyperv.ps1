[CmdletBinding()]
param([Parameter(Mandatory)][string]$ManifestPath,[Parameter(Mandatory)][string]$Source,
    [Parameter(Mandatory)][string]$Catalog,[Parameter(Mandatory)][string]$Output,
    [Parameter(Mandatory)][string]$ReuseDeploymentReport)
$ErrorActionPreference='Stop'
$repo=Split-Path $PSScriptRoot -Parent
$owned=[IO.Path]::GetFullPath((Join-Path $repo '.local-lab'))
$manifestFile=(Get-Item -LiteralPath $ManifestPath).FullName
$sourcePath=(Get-Item -LiteralPath $Source).FullName
$catalogPath=(Get-Item -LiteralPath $Catalog).FullName
$out=[IO.Path]::GetFullPath($Output)
if((Split-Path (Split-Path $manifestFile)) -ne $owned -or (Split-Path $out) -ne $owned -or -not $sourcePath.StartsWith($owned+'\') -or -not $catalogPath.StartsWith($owned+'\') -or (Test-Path -LiteralPath $out)){throw 'Paths must be new owned lab resources.'}
if(Test-Path -LiteralPath (Join-Path $owned 'setup.lock')){throw 'Setup still active.'}
$m=Get-Content -LiteralPath $manifestFile -Raw | ConvertFrom-Json
if($m.owner_sid -ne [Security.Principal.WindowsIdentity]::GetCurrent().User.Value -or $m.guests.Count -ne 2 -or $m.id -notmatch '^MeshMoE-W11-[0-9a-f]{8}$'){throw 'Unexpected owner/manifest.'}
$switch=Get-VMSwitch -Id ([guid]$m.switch_id)
if($switch.Name -ne $m.id -or $switch.SwitchType -ne 'Private' -or $switch.NetAdapterInterfaceDescription){throw 'Private dedicated switch required.'}
$vms=@(foreach($g in $m.guests){
    $v=Get-VM -Id ([guid]$g.id);$d=@(Get-VMHardDiskDrive -VM $v);$n=@(Get-VMNetworkAdapter -VM $v)
    if($v.Name -ne $g.name -or $g.disk -ne (Join-Path (Split-Path $manifestFile) ($g.name+'.vhdx')) -or $g.credential_file -ne ($g.name+'.credential.xml') -or $d.Count -ne 1 -or $d[0].Path -ne $g.disk -or $n.Count -ne 1 -or $n[0].SwitchId -ne $switch.Id -or $v.State -ne 'Off'){throw 'Both dedicated guests must match manifest and initially be Off.'}
    $v
})
$files=@(Get-ChildItem -LiteralPath $sourcePath -File | Where-Object Name -Match '\.safetensors$|^generation.json$|^tokenizer.json$')
$copyBytes=($files | Measure-Object Length -Sum).Sum+(Get-Item (Join-Path $catalogPath 'router.safetensors')).Length*2+100MB
$previous=$null
if($ReuseDeploymentReport){
    $previousFile=(Get-Item -LiteralPath $ReuseDeploymentReport).FullName
    if((Split-Path (Split-Path $previousFile)) -ne $owned){throw 'Recovery report outside owned lab.'}
    $previous=Get-Content -LiteralPath $previousFile -Raw | ConvertFrom-Json
    if($previous.schema -notin @('private-guest-campaign-v1','private-multi-guest-campaign-v1') -or $previous.status -notin @('passed','failed') -or
        $previous.run_id -notmatch '^sessions-[0-9a-f]{12}$' -or $previous.guest_root -ne ('C:\MeshLab\'+$previous.run_id) -or
        @($previous.final_vm_states).Count -ne 2 -or @($previous.final_vm_states | Where-Object {$_ -ne 'Off'}).Count -or
        (Get-Process -Id $previous.process_id -ErrorAction SilentlyContinue)){throw 'Reuse requires a terminated recorded campaign with both guests Off.'}
}
if((Get-PSDrive C).Free -lt $(if($previous){1GB}else{$copyBytes+1GB})){throw 'Insufficient host disk reserve.'}
$null=New-Item -ItemType Directory -Path $out
$lockPath=Join-Path $owned 'real-peer-tests.lock'
$lock=[IO.File]::Open($lockPath,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
$sessions=@();$started=@();$run='sessions-'+[guid]::NewGuid().ToString('N').Substring(0,12)
$root='C:\MeshLab\'+$run;$rule='MeshMoE-'+$run
$trialPrefix='trial-'+[guid]::NewGuid().ToString('N').Substring(0,12)
$supervisorName='multi-session-guest-'+$trialPrefix+'.ps1'
$watch=[Diagnostics.Stopwatch]::StartNew()
$report=[ordered]@{schema='private-multi-guest-campaign-v1';status='starting';process_id=$PID;run_id=$run;guest_root=$root;physical_lan=$false;xdp=$false;trials=@();stages=@();cleanup=@();error=$null;deployment_bytes=$copyBytes}
function Save { $report.elapsed_ms=$watch.Elapsed.TotalMilliseconds;$report | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath (Join-Path $out 'report.json') }
function Start-Worker([string]$Mode,[string]$Label){
    Invoke-Command -Session $sessions[$workerIndex] -ArgumentList $root,$Mode,$Label,$workerAddress -ScriptBlock {
        param($root,$mode,$label,$workerAddress)
        $args=@('serve',(Join-Path $root 'catalog'),(Join-Path $root 'expert2'),(Join-Path $root 'server/cert.der'),$workerAddress,$mode,'2','168','--private-lab')
        $stdout=Join-Path $root ($label+'.stdout');$stderr=Join-Path $root ($label+'.stderr')
        $p=Start-Process (Join-Path $root 'multi-model-peer.exe') -ArgumentList $args -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
        $timer=[Diagnostics.Stopwatch]::StartNew()
        do{$line=Get-Content -LiteralPath $stdout -ErrorAction SilentlyContinue | Select-Object -First 1;if($line){if(-not ($line | ConvertFrom-Json).ready){throw 'Invalid worker readiness.'};break};if($p.HasExited -or $timer.Elapsed.TotalSeconds -gt 30){throw 'Worker readiness deadline.'};Start-Sleep -Milliseconds 100}while($true)
        [pscustomobject]@{id=$p.Id;startup_ms=$timer.Elapsed.TotalMilliseconds}
    }
}
function Stop-Worker([int]$OwnedPid){
    Invoke-Command -Session $sessions[$workerIndex] -ArgumentList $root,$OwnedPid -ScriptBlock {
        param($root,$ownedPid)
        $p=Get-Process -Id $ownedPid -ErrorAction SilentlyContinue
        if(-not $p){throw 'Expected worker already exited.'}
        if($p.Path -ne (Join-Path $root 'multi-model-peer.exe')){throw 'Worker PID ownership changed.'}
        Stop-Process -Id $ownedPid
    }
}
try {
    Save
    foreach($g in $m.guests){
        $stage=[Diagnostics.Stopwatch]::StartNew();$v=Get-VM -Id ([guid]$g.id);Start-VM -VM $v | Out-Null;$started+=$v.Id
        $cred=Import-Clixml -LiteralPath (Join-Path (Split-Path $manifestFile) $g.credential_file)
        $session=$null
        do{try{$session=New-PSSession -VMId $v.Id -Credential $cred -ErrorAction Stop}catch{if($stage.Elapsed.TotalSeconds -gt 180){throw};Start-Sleep -Seconds 2}}while(-not $session)
        $sessions+=$session;$report.stages+=@{stage='boot-and-session';guest=$sessions.Count-1;ms=$stage.Elapsed.TotalMilliseconds};Save
    }
    foreach($name in 'server','a','b','c','unknown','expert0','expert2'){
        & (Join-Path $repo 'target/release/mesh-peer.exe') init-identity (Join-Path $out $name) | Out-Null
        if($LASTEXITCODE){throw 'Identity creation failed.'}
    }
    $report.status='deploying';Save
    for($i=0;$i -lt 2;$i++){
        $stage=[Diagnostics.Stopwatch]::StartNew()
        $inventory=Invoke-Command -Session $sessions[$i] -ArgumentList $root,$i -ScriptBlock {
            param($root,$i)
            if(-not (Get-NetIPAddress -IPAddress ('192.168.231.'+(10+$i)) -ErrorAction SilentlyContinue)){throw 'Expected private guest address missing.'}
            $null=New-Item -ItemType Directory -Path $root -Force
            foreach($name in 'catalog','generation'){$null=New-Item -ItemType Directory -Path (Join-Path $root $name) -Force}
            [pscustomobject]@{os=(Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,TotalVisibleMemorySize);cpu=(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfLogicalProcessors);disk_free=(Get-PSDrive C).Free}
        }
        $inventory | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $out ('guest-'+$i+'.json'))
        $transfers=New-Object Collections.Generic.List[object]
        # Batch immutable reuse avoids one PowerShell Direct round trip per weight.
        $immutable=@(
            foreach($name in 'catalog.json','router.safetensors'){
                [pscustomobject]@{file=('catalog/'+$name);sha256=(Get-FileHash -LiteralPath (Join-Path $catalogPath $name) -Algorithm SHA256).Hash}
            }
            foreach($f in $files){
                $relative=if($f.Name -match '^layer-(\d+)-expert-(\d+)\.safetensors$' -and [int]$Matches[2]%2 -eq 0){'catalog/expert-'+([int]$Matches[1]*64+[int]$Matches[2])+'.safetensors'}else{'generation/'+$f.Name}
                [pscustomobject]@{file=$relative;sha256=(Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash}
            }
        )
        $reusedFiles=@(Invoke-Command -Session $sessions[$i] -ArgumentList $root,$previous.guest_root,$immutable -ScriptBlock {
            param($root,$legacy,$files)
            foreach($f in $files){
                if($f.file -notmatch '^(catalog|generation)/[a-zA-Z0-9_.-]+$' -or $f.sha256 -notmatch '^[A-Fa-f0-9]{64}$'){throw 'Invalid immutable reuse manifest.'}
                $old=Join-Path $legacy $f.file
                if(Test-Path -LiteralPath $old){
                    if((Get-FileHash -LiteralPath $old -Algorithm SHA256).Hash -ne $f.sha256){throw 'Previous immutable fixture hash differs.'}
                    $null=New-Item -ItemType HardLink -Path (Join-Path $root $f.file) -Target $old
                    [string]$f.file
                }
            }
        })
        function Transfer([string]$Local,[string]$Relative){
            $hash=(Get-FileHash -LiteralPath $Local -Algorithm SHA256).Hash
            $reused=$reusedFiles -contains $Relative
            if(-not $reused){
                if((Get-PSDrive C).Free -lt (Get-Item -LiteralPath $Local).Length+1GB){throw 'Insufficient host disk reserve for transfer.'}
                Copy-Item -LiteralPath $Local -Destination (Join-Path $root $Relative) -ToSession $sessions[$i]
            }
            $transfers.Add([pscustomobject]@{file=$Relative;sha256=$hash;bytes=(Get-Item -LiteralPath $Local).Length;reused=[bool]$reused})
            if((Get-PSDrive C).Free -lt 768MB){throw 'Host disk reserve reached during deployment.'}
        }
        foreach($name in 'session-service.exe','multi-model-peer.exe'){Transfer (Join-Path $repo ('target/release/examples/'+$name)) $name}
        Transfer (Join-Path $PSScriptRoot 'multi-session-guest.ps1') $supervisorName
        foreach($name in 'catalog.json','router.safetensors'){Transfer (Join-Path $catalogPath $name) ('catalog/'+$name)}
        foreach($f in $files){
            if($f.Name -match '^layer-(\d+)-expert-(\d+)\.safetensors$'){
                $layer=[int]$Matches[1];$id=[int]$Matches[2]
                if($id%2 -ne 0){Transfer $f.FullName ('generation/'+$f.Name)}
                if($id%2 -eq 0){Transfer $f.FullName ('catalog/expert-'+($layer*64+$id)+'.safetensors')}
            }else{Transfer $f.FullName ('generation/'+$f.Name)}
        }
        # Both guests execute each role in successive directions; identities remain private.
        foreach($name in 'server','a','b','c','unknown','expert0','expert2'){
            Invoke-Command -Session $sessions[$i] -ArgumentList $root,$name -ScriptBlock {param($root,$name)$null=New-Item -ItemType Directory -Path (Join-Path $root $name) -Force}
            Transfer (Join-Path $out ($name+'/cert.der')) ($name+'/cert.der')
            Transfer (Join-Path $out ($name+'/key.der')) ($name+'/key.der')
        }
        $proof=Invoke-Command -Session $sessions[$i] -ArgumentList $root,$transfers.ToArray(),$i -ScriptBlock {
            param($root,$transfers,$i)
            foreach($f in $transfers){if((Get-FileHash -LiteralPath (Join-Path $root $f.file) -Algorithm SHA256).Hash -ne $f.sha256){throw 'Transfer integrity mismatch.'}}
            $experts=@(Get-ChildItem -LiteralPath (Join-Path $root 'generation') -Filter '*expert-*.safetensors')
            foreach($f in $experts){if($f.Name -notmatch 'expert-(\d+)\.safetensors$' -or [int]$Matches[1]%2 -eq 0){throw 'Local generation must contain odd experts only.'}}
            foreach($f in Get-ChildItem -LiteralPath (Join-Path $root 'catalog') -Filter 'expert-*.safetensors'){if($f.Name -notmatch '^expert-(\d+)\.safetensors$' -or [int]$Matches[1]%2 -ne 0){throw 'Remote catalog must contain even experts only.'}}
            $total=0L;foreach($f in $transfers){$total += [long]$f.bytes}
            [pscustomobject]@{reused_files=@($transfers | Where-Object reused).Count;verified_files=$transfers.Count;expert_files=$experts.Count;generation_catalog_parity_verified=$true;bytes=$total}
        }
        $transfers | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $out ('transfer-'+$i+'.json'))
        $report.stages+=@{stage='deployment-and-integrity';guest=$i;ms=$stage.Elapsed.TotalMilliseconds;proof=$proof};Save
    }
    for($i=0;$i -lt 2;$i++){
        Invoke-Command -Session $sessions[$i] -ArgumentList $rule,('192.168.231.'+(10+$i)),('192.168.231.'+(11-$i)) -ScriptBlock {
            param($rule,$local,$remote)
            foreach($protocol in 'TCP','UDP'){New-NetFirewallRule -Name ($rule+'-'+$protocol) -DisplayName $rule -Direction Inbound -Action Allow -Protocol $protocol -LocalAddress $local -LocalPort 17881 -RemoteAddress $remote -Profile Any | Out-Null}
        }
    }
    foreach($coordinatorIndex in 0,1){
    $workerIndex=1-$coordinatorIndex;$workerAddress='192.168.231.'+(10+$workerIndex)+':17881'
    $trialPrefix='trial-'+[guid]::NewGuid().ToString('N').Substring(0,12)
    foreach($mode in 'tls','persistent','quic'){
        $report.status='testing-'+$mode;Save
        $worker=Start-Worker $mode ($trialPrefix+'-'+$mode+'-initial');$initial=$worker;$restarted=$null;$stopEvidence=$false
        $guestProcess=Invoke-Command -Session $sessions[$coordinatorIndex] -ArgumentList $root,$mode,$trialPrefix,$supervisorName,$workerAddress -ScriptBlock {
            param($root,$mode,$prefix,$supervisor,$workerAddress)
            (Start-Process powershell.exe -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',(Join-Path $root $supervisor),'-Root',$root,'-Endpoint',$workerAddress,'-Transport',$mode,'-TrialPrefix',$prefix) -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $root ($prefix+'-'+$mode+'-console.stdout')) -RedirectStandardError (Join-Path $root ($prefix+'-'+$mode+'-console.stderr'))).Id
        }
        $trial=[Diagnostics.Stopwatch]::StartNew();$memory=New-Object Collections.Generic.List[object]
        do{
            if($trial.Elapsed.TotalSeconds -gt 900){throw 'Host trial watchdog.'}
            $state=Invoke-Command -Session $sessions[$coordinatorIndex] -ArgumentList $root,$mode,$guestProcess,$trialPrefix -ScriptBlock {param($root,$mode,$ownedPid,$prefix);$file=Join-Path $root ($prefix+'-'+$mode+'/state');[pscustomobject]@{state=$(if(Test-Path -LiteralPath $file){(Get-Content -LiteralPath $file -Raw).Trim()}else{'running'});alive=($null -ne (Get-Process -Id $ownedPid -ErrorAction SilentlyContinue))}}
            $sample=Invoke-Command -Session $sessions[$workerIndex] -ArgumentList $root,$worker.id -ScriptBlock {param($root,$ownedPid);$p=Get-Process -Id $ownedPid -ErrorAction SilentlyContinue;if($p -and $p.Path -eq (Join-Path $root 'multi-model-peer.exe')){[pscustomobject]@{resident_bytes=$p.WorkingSet64;private_bytes=$p.PrivateMemorySize64}}}
            if($sample){$memory.Add([pscustomobject]@{elapsed_ms=$trial.Elapsed.TotalMilliseconds;resident_bytes=$sample.resident_bytes;private_bytes=$sample.private_bytes})}
            if($state.state -eq 'stop-worker' -and -not $stopEvidence){Stop-Worker $worker.id;$stopEvidence=$true;Invoke-Command -Session $sessions[$coordinatorIndex] -ArgumentList $root,$mode,$trialPrefix -ScriptBlock {param($root,$mode,$prefix)[IO.File]::WriteAllText((Join-Path $root ($prefix+'-'+$mode+'/worker-stopped')),'stopped')}}
            if($state.state -eq 'restart-worker' -and -not $restarted){$worker=Start-Worker $mode ($trialPrefix+'-'+$mode+'-restarted');$restarted=$worker;Invoke-Command -Session $sessions[$coordinatorIndex] -ArgumentList $root,$mode,$trialPrefix -ScriptBlock {param($root,$mode,$prefix)[IO.File]::WriteAllText((Join-Path $root ($prefix+'-'+$mode+'/worker-restarted')),'ready')}}
            if($state.state -in @('passed','failed') -or -not $state.alive){break}
            Start-Sleep -Milliseconds 500
        }while($true)
        Copy-Item -LiteralPath (Join-Path $root ($trialPrefix+'-'+$mode)) -Destination (Join-Path $out ('direction-'+$coordinatorIndex+'-'+$mode)) -FromSession $sessions[$coordinatorIndex] -Recurse
        $memory | Export-Csv -NoTypeInformation -LiteralPath (Join-Path $out ('direction-'+$coordinatorIndex+'-'+$mode+'-worker-memory.csv'))
        $report.trials+=@{coordinator=$coordinatorIndex;transport=$mode;state=$state.state;host_wall_ms=$trial.Elapsed.TotalMilliseconds;initial_worker=$initial;restarted_worker=$restarted;worker_stop_verified=$stopEvidence;worker_samples=$memory.Count;worker_peak_resident_bytes=($memory.resident_bytes | Measure-Object -Maximum).Maximum};Save
        if($state.state -ne 'passed' -or -not $restarted -or -not $stopEvidence){throw ('Guest trial failed: '+$mode)}
        Stop-Worker $worker.id
    }
    }
    $report.status='passed'
}catch{$report.status='failed';$report.error=$_.Exception.Message;$_ | Format-List * -Force | Out-String | Set-Content -LiteralPath (Join-Path $out 'failure-detail.txt')}
finally{
    for($i=0;$i -lt $sessions.Count;$i++){
        try{
            $clean=Invoke-Command -Session $sessions[$i] -ArgumentList $root,$rule -ScriptBlock {
                param($root,$rule)
                $owned=@(Get-Process -ErrorAction SilentlyContinue | Where-Object {$_.Path -in @((Join-Path $root 'session-service.exe'),(Join-Path $root 'multi-model-peer.exe'))})
                foreach($p in $owned){Stop-Process -Id $p.Id}
                foreach($protocol in 'TCP','UDP'){if(Get-NetFirewallRule -Name ($rule+'-'+$protocol) -ErrorAction SilentlyContinue){Remove-NetFirewallRule -Name ($rule+'-'+$protocol)}}
                [pscustomobject]@{stopped_owned_processes=$owned.Count;remaining_rules=@(Get-NetFirewallRule -Name ($rule+'-*') -ErrorAction SilentlyContinue).Count}
            }
            $report.cleanup+=@{guest=$i;result=$clean}
            Copy-Item -Path (Join-Path $root '*console.*') -Destination $out -FromSession $sessions[$i] -ErrorAction SilentlyContinue
        }catch{$report.status='failed';$report.error='Cleanup: '+$_.Exception.Message}
        Remove-PSSession $sessions[$i]
    }
    foreach($id in $started){try{Get-VM -Id $id | Stop-VM -Confirm:$false}catch{$report.status='failed';$report.error='Shutdown: '+$_.Exception.Message}}
    $report.final_vm_states=@(foreach($id in $started){[string](Get-VM -Id $id).State})
    Save;$lock.Dispose();Remove-Item -LiteralPath $lockPath
}
if($report.status -ne 'passed'){throw $report.error}
