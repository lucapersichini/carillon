[CmdletBinding()]
param([Parameter(Mandatory)][string]$AuditDirectory,[Parameter(Mandatory)][ipaddress]$ServerAddress,[switch]$Apply)
$ErrorActionPreference='Stop'
$audit=[IO.Path]::GetFullPath($AuditDirectory)
if((Split-Path $audit -Parent) -ne $env:ProgramData -or (Split-Path $audit -Leaf) -notmatch '^MeshMoE-Remoting-[0-9a-f]{32}$'){throw 'Unexpected audit directory'}
if(((Get-Item -LiteralPath $audit -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0){throw 'Refuse reparse directory'}
$allowed=@('service-before.xml','listeners-before.xml','temporary-policy-before.xml','created-firewall-rule.txt','created-listener.txt','restore-remoting.ps1')
$items=@(Get-ChildItem -LiteralPath $audit -Force)
foreach($item in $items){if($item.PSIsContainer -or $item.Name -notin $allowed -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0){throw 'Unexpected audit contents; preserve for review'}}
if(Test-Path -LiteralPath (Join-Path $audit 'created-listener.txt')){throw 'A separate listener was created; manual review required'}
$baseline=@(Import-Clixml -LiteralPath (Join-Path $audit 'temporary-policy-before.xml'))
if($ServerAddress.AddressFamily -ne [Net.Sockets.AddressFamily]::InterNetwork){throw 'Expected an explicit IPv4 address'}
$expected=@{IPv4Filter="$ServerAddress-$ServerAddress";AllowBasic=0;AllowUnencryptedTraffic=0}
if($baseline.Count -ne 3 -or @($baseline.Name | Select-Object -Unique).Count -ne 3){throw 'Invalid baseline'}
$policy='HKLM:\SOFTWARE\Policies\Microsoft\Windows\WinRM\Service'
$current=Get-ItemProperty -LiteralPath $policy
foreach($entry in $baseline){
    if(-not $expected.ContainsKey($entry.Name)){throw 'Unexpected policy value'}
    $property=$current.PSObject.Properties[$entry.Name]
    $matchesBaseline=if($entry.Exists){$null -ne $property -and $property.Value -eq $entry.Value}else{$null -eq $property}
    if(-not $matchesBaseline -and ($null -eq $property -or $property.Value -ne $expected[$entry.Name])){throw 'Policy changed externally; do not overwrite'}
}
$ruleFile=Join-Path $audit 'created-firewall-rule.txt'
$rule=$null
if(Test-Path -LiteralPath $ruleFile){$rule=(Get-Content -LiteralPath $ruleFile -Raw).Trim();if($rule -ne 'MeshMoE-Temporary-WinRM'){throw 'Unexpected firewall rule'}}
if(-not $Apply){Write-Output 'RESTORE_READY: three saved values; remove only recorded temporary firewall rule/audit files; restart WinRM. Execute -Apply from local/RDP elevated PowerShell.';return}
if(Get-Variable -Name PSSenderInfo -ValueOnly -ErrorAction SilentlyContinue){throw 'Run -Apply from local/RDP PowerShell; it closes WinRM access'}
# Close the temporary listener before restoring the original Basic/plaintext
# policy values. Start again only after the access rule has been removed.
Stop-Service WinRM
foreach($entry in $baseline){
    if($entry.Exists){$kind=if($entry.Name -eq 'IPv4Filter'){'String'}else{'DWord'};New-ItemProperty -LiteralPath $policy -Name $entry.Name -Value $entry.Value -PropertyType $kind -Force | Out-Null}
    elseif($null -ne (Get-ItemProperty -LiteralPath $policy).PSObject.Properties[$entry.Name]){Remove-ItemProperty -LiteralPath $policy -Name $entry.Name}
}
$restored=Get-ItemProperty -LiteralPath $policy
foreach($entry in $baseline){$property=$restored.PSObject.Properties[$entry.Name];if($entry.Exists){if($null -eq $property -or $property.Value -ne $entry.Value){throw 'Policy restore mismatch'}}elseif($null -ne $property){throw 'Unexpected restored property'}}
if($rule -and (Get-NetFirewallRule -Name $rule -ErrorAction SilentlyContinue)){Remove-NetFirewallRule -Name $rule}
foreach($item in $items){Remove-Item -LiteralPath $item.FullName -Force}
Remove-Item -LiteralPath $audit
Start-Service WinRM
Write-Output 'REMOTING_BASELINE_RESTORED'
winrm enumerate winrm/config/listener
