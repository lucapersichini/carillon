# Dedicated local Hyper-V lab

**Completed validation:** [executed results](windows11-two-guests.md),120exact
outputs, six bounded faults, independent isolation/cleanup audit. Both dedicated
guests are now gracefully stopped to release8GiB RAM. The sections below retain
deployment history, prerequisites and reproduction steps; earlier pending/failure
notes describe prior attempts, not the final outcome.

Latest execution: both Windows11 guest OS installations completed and were
queried over PowerShell Direct. Initial peer launch failed because the copied
MSVC executable imports VCRUNTIME140.dll, absent in fresh guests. The official,
Microsoft-signed VC14x64 runtime14.51.36247.0 was installed in both guests, exit0,
without reboot. The host was not modified. Ordinary/fault tests are now running;
no overall test pass is established by installing prerequisites alone.

Ordinary follow-up has now passed all six TLS/persistent-TLS/QUIC direction
cases,120exact aggregate outputs. Fault tests remain pending: first fault
listener hit its5s startup deadline before any request. Startup now has30s and
captures job errors; the1s RPC timeout/10s requester watchdog are unchanged.
`resume-lab-runtime-tests.ps1 -ManifestPath <manifest> -FaultsOnly` resumes only
that campaign after a stopped failed supervisor; it does not rerun the already
passed ordinary comparisons. Do not infer overall completion from ordinary
transport success alone.

Execution follow-up: the first attempt finished downloading and verified the
official SHA256, applied the image, then failed while creating guest boot files
(`BFSVC c0000035`). No guests/switch had been created at that point. After
confirming the original process had exited, recovery was launched on the same
base disk; no second image installation/download or shared-resource change.
See PERF-030 and its retained initial failure. Recovery completion is pending.
For this specific pre-guest failure only, the elevated one-shot runner accepts
`-ResumeManifestPath <owned-lab/manifest.json>` and preserves previous reports.
It refuses an unowned path, changed owner, existing guests/switch or non-failure
manifest. Initial recovery with the image's BCDBoot failed with0xC0E90002
(Windows SDK: system integrity policy violation); no security settings were
changed. The next attempt uses the host's installed BCDBoot with `/c /offline` and an
explicit guest EFI destination `/s`; host NVRAM is not the destination, per
[Microsoft BCDBoot documentation](https://learn.microsoft.com/en-us/windows-hardware/manufacture/desktop/bcdboot-command-line-options-techref-di).

The host utility also failed (exit183), reporting a BCD00000000 registry hive
name collision. Host registry hives are not unloaded or modified to fix it.
`repair-lab-boot-in-winpe.ps1 -ManifestPath <owned-manifest>` instead creates a
temporary dedicated4GiB/2vCPU repair VM, no network adapter, using the owned base
as disk0 and a new64MiB answer/log VHDX. Official ISO WinPE executes guest-only
diskpart letter assignment and BCDBoot; no host disk is passed through. EFI and
Windows partition numbers are obtained from the owned base before guest boot.
An unattended windowsPE RunSynchronous command starts the repair; documented
Hyper-V keyboard TypeText sends spaces only to the new repair VM to boot DVD.
No host keyboard input or shared guest is controlled.

The helper waits up to600s for guest shutdown, reads its exit/log files, and
removes only the stopped repair VM registration after success. Disks/logs stay
for evidence. On failure it preserves the dedicated VM for inspection, records
failure and stops. Main provisioning requires an owned passed WinPE report,
exit0 and an existing guest EFI BCD before skipping host BCDBoot. It then resumes
the original two-guest setup and test runner. No duplicate base image is applied.
This recovery is running; outcome and ordinary guest networking remain unverified.

Follow-up: implicit fixed-disk answer-file execution did not start; a read-only
thumbnail showed Setup at its language page. The explicit
`start-lab-winpe-repair-command.ps1` validates the recorded repair VM name/ID,
exact two owned disks and no network adapter, then uses Hyper-V Shift+F10 and
types only the predetermined repair command inside that VM. It does not operate
the host desktop. The helper now performs this fallback after45s if still running.
The first command logged successful boot creation, but its exit file was empty
due to CMD output redirection syntax. Retry requires a recorded numeric exit0;
`-ResumeExistingRepair` reuses only the recorded stopped helper and its disks,
retaining previous logs/results. Current retry is not yet verified complete.

`inspect-lab-vm-console.ps1 -ManifestPath <manifest> -VMId <recorded-guid>` is
read-only, administrator-only diagnostics. It refuses unrecorded VMs and writes
state/API metadata and a640x480PNG locally in the owned lab. PNGs may show guest
data and must not be committed indiscriminately. This Hyper-V provider returns
four extra bytes beyond raw RGB565; the decoder copies only the bounded frame.
API variants are not guaranteed; unsupported responses fail explicitly.

Status2026-10-24: WinPE recovery verified exit0; both Windows11 guests and the
private switch are now registered. Guest first boot is in progress; no ordinary
network or fault-test completion observed yet. Elevated inventory succeeded. One existing Kali
Generation2 guest was listed; it is not modified or used by this lab. Existing
switches are not changed. No guest-to-guest workload or XDP benchmark is
established by the successful boot-file repair.

The host has Windows11 Enterprise26300, i7-1355U/12 logical processors, about
31.7GiB visible RAM/15.3GiB free at inspection, about53.1GiB free on C and50.0GiB
on D. Values are snapshots, not reserved capacity. The development process has
no elevated token; a separate UAC-elevated inventory process succeeded without
changing group membership or persistent PowerShell policy. An initial launch
produced no inventory; a second launch with process-scoped ExecutionPolicy
Bypass returned exit0 and valid JSON. The exact first-launch cause is unverified.
The admin inventory is local-only in `target/local-lab-admin-inventory.json`.

## Provisioning

Use two new guests and a **private** switch. This connects guest virtual NICs
without binding the switch to Wi-Fi/Ethernet or exposing the host/test network network.
See [Microsoft's switch types](https://learn.microsoft.com/en-us/windows-server/virtualization/hyper-v/plan/plan-hyper-v-networking-in-windows-server)
and [guest provisioning prerequisites](https://learn.microsoft.com/en-us/windows-server/virtualization/hyper-v/get-started/create-a-virtual-machine-in-hyper-v).
It models separate network stacks over virtual Ethernet, not independent
machines or the physical LAN's latency, bandwidth and hardware offloads.

Target: two **Windows11 client** guests, per the user's explicit direction.
Windows Server is not required by Mesh-MoE. Earlier ServerCore suggestion was
a lab proposal, not a product architecture dependency, and is superseded.
Use licensed media or [Windows11 Enterprise Evaluation](https://www.microsoft.com/en-us/evalcenter/download-windows-11-enterprise).
This is a90-day evaluation, not a permanent free Windows license. Expired or
unactivated evaluation may shut down hourly; the private lab has no internet
route and the scripts do not circumvent activation or extend the trial.
Linux media can instead be selected explicitly for ordinary runtime tests;
Linux kernel XDP results cannot establish Windows XDP performance.

The currently pinned official download is English x64 Enterprise Evaluation
26300.9457/26H2,8225329152bytes, SHA256
`BC3F24086EBADC94489066B5AD78089E2CF5C3491E90E790BB81A2B199C10E38`.
Source: [Microsoft download page](https://www.microsoft.com/en-us/evalcenter/download-windows-11-enterprise)
and [published hashes](https://support.microsoft.com/en-us/servicing/os/windows/docs/2026/09/verify-the-authenticity-of-a-windows-11-enterprise-evaluation-iso-file).
Media, credentials, virtual disks and local reports stay in ignored `.local-lab`.
The official XDP [FAQ](https://github.com/microsoft/xdp-for-windows/blob/6fda82cba9712b0a0aac132e507c0945924d5209/docs/faq.md)
lists testing on Server2019/2022. Windows11 XDP compatibility is **unverified**;
it must remain optional with ordinary TCP/TLS/QUIC available on clients.

From elevated PowerShell at the repository root, after obtaining an ISO:

```powershell
# Inspect the exact plan without provisioning.
& .\benchmarks\new-hyperv-lab.ps1 -IsoPath 'C:\path\windows11.iso' -WhatIf
# Provision new hardware and boot installation media.
& .\benchmarks\new-hyperv-lab.ps1 -IsoPath 'C:\path\windows11.iso' -Start
```

The manual script allocates two Generation2 VMs, 2vCPUs and fixed4GiB RAM each,
SecureBoot and vTPM on, separate dynamically expanding64GiB virtual disks, automatic
start disabled, automatic stop requesting guest shutdown. All resources have
unique MeshMoE names. Files live under ignored `.local-lab/<id>/`; manifest
records VM/switch IDs, paths, ISO hash and partial failures. Hash recording is
reproducibility metadata, not proof of publisher authenticity. The script checks
12GiB free RAM and32GiB free disk before creating anything. These are preflight
checks, **not disk quotas**: both virtual disks could eventually grow to128GiB.
Monitor actual free disk and keep at least15GiB free; stop guests before the
host approaches exhaustion. Do not store downloaded ISO/VHDX files in Git.

For that manual script, OS installation and initial passwords are console steps.
Use Hyper-V Manager's Connect for each newly named guest.
After installation use PowerShell Direct (Windows guests) to copy owned binaries
and configure static addresses in a verified unused subnet, e.g.192.168.231.1/24
and192.168.231.2/24 with no default gateway/DNS. Verify the subnet against guest
routes before use. Direct access requires guest credentials and supports a
private switch without host networking. Any guest firewall rule must be limited
to the test process/port and other guest IP, with its creation recorded.

## Measurement and cleanup boundaries

First run ordinary authenticated Mesh-MoE TCP/TLS and QUIC correctness/failure
tests. Verify numbered requests and outputs, capture the actual guest TX/RX path,
record vCPU/RAM/guest OS/NIC versions and host contention. Install compatible
signed XDP packages **inside disposable Windows guests only**, after snapshots,
with console recovery. A separate MsQuic adapter is still needed; confirm actual
XDP activation instead of accepting fallback. Keep host drivers/SecureBoot,
the existing Kali, production switches and external Windows hosts unchanged.

To disable the lab, shut down only the VMs recorded by ID in its manifest.
Before removal compare current VM IDs, disk attachments and switch IDs to that
manifest, and verify no unrelated guest uses the private switch. Remove only
those VMs and that switch. Removing VM registration does not remove VHDX files;
retain disks until their absolute paths are checked to be inside this specific
lab directory and no registered guest references them. No automatic recursive
cleanup is provided. Snapshot the guests before kernel changes; avoid unlimited
checkpoint chains and account for their extra disk usage.

Validation to date: read-only inventory executed under elevation; provisioning
scripts syntax parsed only. VM creation/installation, guest PowerShell Direct,
packet captures and XDP performance remain unverified pending setup completion.

## Automated Windows11 installation and runtime checks

The user authorized downloading official Windows11 Evaluation media, installing
two dedicated guests and running ordinary tests without further per-step approval.
`run-windows11-lab-setup.ps1` is a one-shot elevated background operation, not a
scheduled task or installed service. It resumes the official ISO download (up
to7200seconds per curl attempt), then invokes `deploy-windows11-lab.ps1` and
`test-hyperv-lab.ps1`. Its status is `.local-lab/setup-report.json`; read it to
distinguish downloading, provisioning, readiness, success and failure. It is
updated at phase boundaries, not continuously. Never start a second instance
while `.local-lab/setup.lock` is held. Kernel/driver installation is **not** part
of this operation. No global privileges/group membership are changed.

Deployment verifies Microsoft SHA256 before provisioning and requires35GiB free
disk after download plus11GiB free RAM (8GiB guests plus3GiB available headroom),
checked again before starting guests. A failed pre-guest recovery requires15GiB
free disk since the base image is already present. It applies the selected Enterprise Eval
WIM once to a new64GiB dynamic parent VHDX, then makes two differencing children.
Parent must remain immutable and present; deleting it breaks both children.
Partitioning is limited to the newly created/mapped VHDX with boot/system-disk
guards. Guest EFI boot files are written with an explicit guest EFI destination;
host boot settings are not the target. This disposable image has no separate
WinRE recovery partition; use guest checkpoints before later driver experiments.
vTPM, SecureBoot, 4GiB fixed RAM and2vCPU are enabled on each guest. See
[Windows11 VM requirements](https://learn.microsoft.com/en-us/windows/whats-new/windows-11-requirements).

Each guest gets a distinct generated administrator password and an installation
answer file, using Microsoft's documented [LocalAccount](https://learn.microsoft.com/en-us/windows-hardware/customize/desktop/unattend/microsoft-windows-shell-setup-useraccounts-localaccounts-localaccount)
and [enterprise account screen](https://learn.microsoft.com/en-us/windows-hardware/customize/desktop/unattend/microsoft-windows-shell-setup-oobe-hideonlineaccountscreens)
settings. Host credentials are never copied. The lab directory ACL is restricted
to the creating administrator, SYSTEM and local administrators. Credentials are
DPAPI-exported for that administrator and never printed/committed. The guest
answer file contains a plaintext password during setup; the readiness step
removes the exact guest Panther/Unattend.xml afterward. Treat guest disks,
checkpoints and any remaining Windows setup caches as sensitive.

Readiness waits up to900seconds per guest, using PowerShell Direct, not WinRM
over the production network. Runtime checks copy the existing release binary,
create separate TLS identities inside guests, exchange only public certificates
and configure192.168.231.10/.11 on the private switch (refusing an existing route
for that test subnet). Guest-only firewall rules allow TCP/UDP17777 solely from
the other guest IP. The test checks TLS, persistent TLS and QUIC in both
directions,20iterations per case, retaining JSONL and errors. Provider startup
has a10s deadline, requester process a120s deadline; ordinary RPC timeout5s.
The Rust command performs exact reference-output checks. No XDP path, loss
injection, packet capture, physical LAN speedup or twenty-node scaling is claimed.
Provider processes started by the test are stopped by owned PID/executable;
VMs remain available after testing and reserve8GiB RAM until shut down.

The experimental four-range fetch helper was tried and stopped; retained
fragments are evidence, not a validated ISO. The active one-shot runner uses a
single resumed curl transfer. No media is used until final SHA256 verification.

After the six ordinary transport cases pass, run
`test-hyperv-lab-faults.ps1 -ManifestPath <owned-manifest>` under elevation. It
uses fresh PowerShell Direct sessions to the same guests and a unique evidence
directory/rule prefix. In both directions it tests a TCP listener that accepts
but does not answer TLS, a TCP peer closing during handshake, and a scoped guest
UDP firewall drop for QUIC on17879. The requester uses1s RPC deadlines and a10s
process watchdog. A watchdog kill, exit0, successful JSONL row, absent application
error prefix, or missing TCP accept evidence fails validation. These are
handshake/unavailable-peer tests, not established-session failover or retry tests.
Record requester process elapsed time as process/CLI/transport combined; no
per-hop attribution. Finally stops only owned jobs and removes only unique guest
fault rules; baseline rules and all evidence remain. No host firewall changes.

The current setup process loaded its script before this stage was added, so its
ordinary-network success must be followed by explicit execution of the fault
harness before notifying overall completion. Future one-shot runs include it.
Guest installation and both test stages remain unverified until their raw reports
show success; prepared scripts are not execution evidence.

The completed recovery supervisor ran both stages; six ordinary cases and six
fault cases now have verified raw evidence. `summarize-hyperv-lab.ps1` revalidates
the saved evidence without starting guests. `audit-hyperv-lab.ps1 -ManifestPath
<manifest> [-Shutdown]` independently checks only the recorded guests/switch,
requires no remaining owned peer processes/listeners or temporary fault rules,
and optionally requests graceful shutdown of those guests. It was executed
with `-Shutdown`; both final VM states are Off. Files/private identities and
baseline guest firewall rules remain local for reuse; no VM disk is deleted.

## Fresh client native-runtime prerequisite

This artifact imports VCRUNTIME140.dll. Windows11 itself does not guarantee that
the Visual C++ Redistributable is installed. See
[Microsoft's supported VC runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).
`prepare-lab-vc-runtime.ps1 -ManifestPath <manifest> -PackagePath <official-exe>`
requires a valid Microsoft Authenticode signature, records installer hash/version,
verifies the copied package hash and installs it silently **only in the two
manifest-owned guests**. It creates C:\MeshLab if absent, retains install logs,
accepts native exit0/3010, and stops tests if reboot is required or the required
DLL remains absent. The package is not installed on the host or committed.
Runtime redistribution licensing is separate from Mesh-MoE's code license.
If the guest already has at least the package's VCRUNTIME140 version, the helper
records `already_present=true`, null installer exit (not an executed success),
and skips reinstalling. Earlier installation reports are archived locally.

`inspect-lab-guest-runtime.ps1` diagnoses executable startup and DLL presence,
without reading identity key contents. `resume-lab-runtime-tests.ps1` archives a
stopped failed setup report, installs prerequisites, reruns ordinary tests with
`-ResumeExistingSetup`, then the bounded fault harness. It holds the same setup
lock and records phase/failure status. Resume verifies existing guest binary hash,
address/interface/prefix and scoped firewall fields; it reuses complete identities
and removes only an empty exact identity directory. Existing keys are not printed
or replaced. New requester execution uses .NET Process.Start with concurrently
drained streams and native exit codes; null/empty startup diagnostics must not be
treated as a passed command. Logs/screenshots and credentials stay local unless
explicitly selected as non-secret evidence.
