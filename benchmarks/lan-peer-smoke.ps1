$ErrorActionPreference='Stop'
& cargo build -p mesh-peer --offline
if ($LASTEXITCODE -ne 0) {throw 'Debug build failed'}
$peer=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../target/debug/mesh-peer.exe'))
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot ('../target/lan-smoke-'+[Guid]::NewGuid().ToString('N'))))
New-Item -ItemType Directory -Path $root | Out-Null
$a=Join-Path $root 'a';$b=Join-Path $root 'b';$cases=[Collections.Generic.List[object]]::new()
$report=[ordered]@{utc=[DateTime]::UtcNow.ToString('o');source_head=(git rev-parse HEAD);source_dirty=(@(git status --porcelain).Count -gt 0);validation_only=$true;physical_lan=$false;profile='debug';peer_sha256=(Get-FileHash -LiteralPath $peer -Algorithm SHA256).Hash;failed=$false;error=$null}
try {
    foreach ($identity in @($a,$b)) {
        & $peer init-identity $identity | Out-Null
        if ($LASTEXITCODE -ne 0) {throw 'Identity creation failed'}
    }
    foreach ($label in @('one-shot','persistent','no-remote-experts')) {
        $reuse=$label -eq 'persistent';$expectedFailure=$label -eq 'no-remote-experts'
        $limit=if ($reuse) {1} elseif ($expectedFailure) {6} else {12}
        $subset=if ($expectedFailure) {'none'} else {'all'}
        $serverArgs=@('serve','127.0.0.1:0',$limit,$subset,'--tls-cert',(Join-Path $b 'cert.der'),'--tls-key',(Join-Path $b 'key.der'),'--trust-cert',(Join-Path $a 'cert.der'))
        if ($reuse) {$serverArgs+='--persistent'}
        $quoted=@($serverArgs | ForEach-Object {'"'+[string]$_+'"'})
        $stdout=Join-Path $root "$label-server.out";$stderr=Join-Path $root "$label-server.err"
        $server=Start-Process -FilePath $peer -ArgumentList $quoted -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
        try {
            $watch=[Diagnostics.Stopwatch]::StartNew();$ready=$null
            do {
                if ($server.HasExited) {throw 'Server exited before READY'}
                $ready=Get-Content -LiteralPath $stdout -ErrorAction SilentlyContinue | Select-Object -First 1
                if (-not $ready) {Start-Sleep -Milliseconds 10}
            } while (-not $ready -and $watch.Elapsed.TotalSeconds -lt 10)
            if (-not $ready -or -not $ready.StartsWith('READY ')) {throw 'Server readiness deadline'}
            $output=Join-Path $root $label
            $caught=$false
            try {
                & (Join-Path $PSScriptRoot 'lan-peer.ps1') -Address $ready.Substring(6) -IdentityDirectory $a -TrustedCertificate (Join-Path $b 'cert.der') -PeerBinary $peer -OutputDirectory $output -Iterations 3 -TimeoutSeconds 3 -CommandDeadlineSeconds 30 -Persistent:$reuse -NetworkDescription 'Loopback smoke validation; no physical LAN'
            } catch {$caught=$true;if (-not $expectedFailure) {throw}}
            if (-not $server.WaitForExit(5000)) {throw 'Server completion deadline'}
            if ($server.ExitCode -ne 0) {throw 'Server did not exit successfully'}
            $result=Get-Content -LiteralPath (Join-Path $output 'report.json') -Raw | ConvertFrom-Json
            if ($caught -ne $expectedFailure -or $result.failed -ne $expectedFailure -or $result.samples.Count -ne 3) {throw 'Report status/sample invariant failed'}
            if (-not $expectedFailure -and $result.summary.repeat_samples -ne 2) {throw 'Repeat summary invariant failed'}
            if ($reuse -and ($result.samples[-1].session.connections -ne 1 -or $result.samples[-1].session.requests -ne 12)) {throw 'Unexpected reuse report'}
            $cases.Add([ordered]@{case=$label;expected_failure=$expectedFailure;report=$result;server_exit=$server.ExitCode})
        } finally {if (-not $server.HasExited) {$server.Kill();$server.WaitForExit()}}
    }
    foreach ($kind in @('operation-timeout','command-deadline')) {
        $listener=[Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,0);$listener.Start()
        try {
            $output=Join-Path $root $kind;$caught=$false
            $operation=if ($kind -eq 'operation-timeout') {1} else {60}
            try {
                & (Join-Path $PSScriptRoot 'lan-peer.ps1') -Address $listener.LocalEndpoint.ToString() -IdentityDirectory $a -TrustedCertificate (Join-Path $b 'cert.der') -PeerBinary $peer -OutputDirectory $output -Iterations 3 -TimeoutSeconds $operation -CommandDeadlineSeconds 5 -NetworkDescription 'Unpolled loopback listener; deliberate timeout validation'
            } catch {$caught=$true}
            $result=Get-Content -LiteralPath (Join-Path $output 'report.json') -Raw | ConvertFrom-Json
            if (-not $caught -or -not $result.failed -or $result.samples.Count -ne 0) {throw 'Failed attempt became success or lost its evidence'}
            if ($result.timed_out -ne ($kind -eq 'command-deadline')) {throw 'Wrong deadline attribution'}
            $cases.Add([ordered]@{case=$kind;expected_failure=$true;report=$result})
        } finally {$listener.Stop()}
    }
} catch {$report.failed=$true;$report.error=$_.ToString()} finally {
    foreach ($identity in @($a,$b)) {
        foreach ($name in @('cert.der','key.der')) {
            $file=Join-Path $identity $name
            if (Test-Path -LiteralPath $file) {Remove-Item -LiteralPath $file}
        }
        if ((Test-Path -LiteralPath $identity) -and @(Get-ChildItem -LiteralPath $identity -Force).Count -eq 0) {Remove-Item -LiteralPath $identity}
    }
    $report.cases=$cases.ToArray()
    $destination=Join-Path $PSScriptRoot '../docs/benchmarks/lan-peer-smoke-results.json'
    $history=@();if (Test-Path -LiteralPath $destination) {$history=@((Get-Content -LiteralPath $destination -Raw | ConvertFrom-Json).attempts)}
    [ordered]@{format_version=1;attempts=@($history)+@($report)} | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $destination -Encoding utf8
    Write-Output "Smoke evidence: $destination"
}
if ($report.failed) {throw $report.error}
