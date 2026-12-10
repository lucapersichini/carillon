# Windows packet-path acceleration: scope correction

Research2026-10-24; no driver installed or bypass transport benchmarked. The user
meant eBPF/XDP-style packet acceleration, not ETW. Existing PERF-027/028 remain
valid **telemetry** measurements; they establish no TCP-stack bypass or network
acceleration. A proposed VM test must identify which mechanism is being measured.

|Mechanism|Purpose|Mesh-MoE status|
|---|---|---|
|ETW/TraceLogging|Observe events and durations|Optional Windows diagnostics implemented; not a data path|
|Persistent connections|Avoid repeated socket/connection setup and handshakes|Implemented TCP/TLS sessions and QUIC connection reuse|
|eBPF for Windows|Runtime/verifier and programmable hooks|Researched, no integration; not intrinsically faster TCP|
|XDP for Windows/AF_XDP|Packet redirection/user-mode I/O bypassing much of ordinary stack|Candidate, no adapter or benchmark|
|Winsock Registered I/O|Pre-registered buffers and completion queues for socket I/O|Candidate, not equivalent to stack bypass|

Pinned public source heads: microsoft/xdp-for-windows
`6fda82cba9712b0a0aac132e507c0945924d5209`, microsoft/ebpf-for-windows
`b7a8dd217a608719b03afe848cc4d5206445fbda`. Both repositories list MIT licensing;
review exact reused files and third-party dependencies before integration.

Microsoft's [XDP architecture](https://github.com/microsoft/xdp-for-windows/blob/6fda82cba9712b0a0aac132e507c0945924d5209/docs/architecture.md)
describes NDIS hooks, shared rings and raw L2 AF_XDP I/O. Generic mode needs no
NIC driver changes; native mode needs driver support. The
[eBPF guide](https://github.com/microsoft/xdp-for-windows/blob/6fda82cba9712b0a0aac132e507c0945924d5209/docs/ebpf.md)
distinguishes XDP's data path from eBPF's runtime/verifier and packet logic.
Installing eBPF alone does not transparently accelerate the current Rust TCP/TLS
or Quinn/QUIC adapters. Raw-packet integration must preserve authentication,
reliability, congestion control, MTU/fragmentation and failure behavior; it is not
just replacing socket creation. This is an engineering inference from the APIs.

[XDP usage/prerequisites](https://github.com/microsoft/xdp-for-windows/blob/6fda82cba9712b0a0aac132e507c0945924d5209/docs/usage.md)
list Server2019/2022 x64 and explain driver installation, generic/native modes
and access control. eBPF has its own OS/signing/runtime requirements; do not assume
XDP and eBPF support matrices or installation constraints are identical. The
[eBPF getting-started guide](https://github.com/microsoft/ebpf-for-windows/blob/b7a8dd217a608719b03afe848cc4d5206445fbda/docs/GettingStarted.md)
discusses driver signing/test-signing. Select a release and inspect its actual
packages before proposing any machine change. No reboot, trust-store, signing or
NIC/driver modification is needed for this read-only feasibility assessment.

Linux [AF_XDP documentation](https://www.kernel.org/doc/html/latest/networking/af_xdp.html)
also describes creating an AF_XDP **socket** and redirecting packets to user-space
buffers: the concept bypasses portions of packet processing, not necessarily the
existence of a socket. Zero-copy depends on the path/driver. Do not infer that
arbitrary Windows VM virtual NICs provide native or zero-copy acceleration.

Windows [Registered I/O](https://learn.microsoft.com/en-us/windows/win32/api/mswsock/ns-mswsock-rio_extension_function_table)
provides socket extensions discovered through WSAIoctl, available since Windows8/
Server2012; pre-registered buffers/queues can be evaluated without equating this
with replacing the TCP stack. Applicability to Rust/TLS/QUIC needs a prototype.

Decision: retain normal authenticated transport baseline. First read-only inventory
OS build, NIC/virtualization/driver, RSS and installed XDP/eBPF components on the
existing VM and client; then identify a compatible signed release and feasible
authenticated data path. Profile the attributable host stack cost before building
a kernel adapter. Use isolated/snapshotted VM for changes that affect boot,
signing or network drivers. Never disturb the shared development server to force
a benchmark. Only then compare matched sizes, connection reuse, p50/p95, CPU,
throughput, loss and correctness on the actual route; no gains assumed. Ordinary
wire/Windows virtual-peer path latency is not eliminated by bypassing local stack stages.

## Read-only inventory and a reusable transport candidate

[Local inventory](windows-network-inventory.json) records the client adapters,
driver versions and selected route. Published hostnames, endpoint addresses and
interface labels are anonymized; they are not connection instructions.
The Windows peer responded to WinRM Identify. The selected interface is virtual,
not a measured direct physical Ethernet path. No system-driver names beginning xdp/ebpf were returned; this
is not proof every related package is absent. Native XDP/zero-copy support was
not queried or demonstrated. The previously collected
[remote inventory](windows-network-server-inventory.json) identifies Windows
build20348 in virtual Windows environment, an Intel82574L virtual adapter, driver12.18.9.23,
1Gbps advertised link and RSS with two receive queues. No XDP/eBPF driver names
or bindings were returned; this is not an installation audit. This file records
the earlier read-only session, not a new server access.

Microsoft [MsQuic architecture](https://microsoft.github.io/msquic/msquicdocs/docs/Architecture.html)
documents preview XDP support on Windows, used only after successful XDP
initialization, compatible NIC/dependencies and a **non-loopback** target. This
supports the user's point that loopback cannot establish the benefit of that
path. MsQuic repository head recorded for follow-up:
`d87b6de07f63fe3db0f1204e77dd1720373649c3`. Its native transport could be a more
practical prototype than writing a reliable authenticated stack over raw L2.
This is an engineering candidate, not an implemented backend or proven benefit.
Mesh-MoE currently uses Quinn for QUIC; adding an XDP driver does not make Quinn
or TCP automatically switch to MsQuic's XDP data path.

An isolating experiment must compare the **same MsQuic build** with ordinary
socket data path versus verified XDP activation, on the same authenticated
protocol/workload, and retain Quinn/TCP baselines separately. Comparing only
Quinn versus MsQuic-XDP conflates library/runtime and packet-path effects.
Verify packet-path activation instead of trusting a requested flag or silently
accepting fallback. No speedup, test network bypass,
driver installation or packet-path benchmark has been completed in this research.

## Local two-interface / hypervisor feasibility decision

Read-only local checks2026-10-24 are reproducible with
`benchmarks/inspect-local-network-lab.ps1 -OutputPath <json>`; retained
[inventory](windows-local-lab-inventory.json). This command only inventories:
it does not send a benchmark workload, start guests, install drivers or change
routes/switches. Run in a context authorized to read networking/CIM. Hyper-V
authorization is separate from being able to read adapters.

Observed: Dell Latitude3550, hypervisor present, Hyper-V management service and
virtualized authorization service running. virtualized VMnet1/VMnet8 host interfaces are
up; Realtek physical Ethernet is disconnected. Wi-Fi, a network bridge, Hyper-V
virtual interfaces and the existing test network are also present. No running
virtualized-vmx.exe process or driver name starting xdp/ebpf was returned.
Empty process/driver queries do not prove no VM files/packages exist.
Get-VM and Get-VMSwitch both failed with authorization errors, including after
the tool sandbox restriction was lifted. Thus guest availability, ownership,
guest OS, snapshots and XDP support are **not verified**.

Find-NetRoute to VMnet1 address192.0.2.15 and VMnet8 address192.0.2.14
selects their own /32 local routes, next hop0.0.0.0. These are two addresses
owned by the same Windows network stack, not two independent endpoints.
Route selection is **not packet traversal evidence**: no capture, NIC-level
correlation or physical cable path was established. Do not report these routes
as either a measured external traversal or a measured bypass. Simply binding
two processes to different host addresses does not establish a valid XDP A/B.

An isolated hypervisor lab is architecturally feasible:
[Microsoft's Hyper-V network plan](https://learn.microsoft.com/en-us/windows-server/virtualization/hyper-v/plan/plan-hyper-v-networking-in-windows-server)
defines private switches connecting only guests on the same host. Two dedicated
Windows guests with distinct stacks and a private switch can exchange non-loopback
Ethernet frames without using the production physical NIC. Install test drivers
inside disposable guests only, using console access and snapshots; host XDP is
not required for this proposed guest-to-guest experiment. This is a proposed
topology, **not independently verified XDP compatibility** with a guest NIC.
Generic XDP may be a candidate because the upstream architecture supports NDIS
interfaces without native driver changes; actual release/guest NIC support,
MsQuic integration and active-path counters must be checked experimentally.
Virtual-switch performance does not establish physical-NIC/native-XDP gains.

Before any valid result: confirm guest ownership and compatible signed packages;
capture matching test sequence identifiers on guest TX/RX and the relevant
virtual switch/adapter; verify XDP activation and rule out socket fallback;
compare ordinary versus XDP in the same MsQuic build with equal authentication,
payloads, connection reuse and concurrency. Report guest/host CPU contention,
copying and virtualization as confounders. Our current Quinn backend has no
XDP adapter, so no ordinary Mesh-MoE flag can run this comparison today.

**Decision:** retain XDP as a documented candidate. No demonstrated external
two-interface path or accessible verified disposable guest lab is available in
this session; no driver installation or performance experiment is justified.
The user explicitly authorized this fallback rather than forcing machine changes.
Ordinary application-level tests may continue on external Windows hosts as previously authorized;
driver, boot, security, firewall or NIC changes require separate agreement.

Follow-up: user authorized a dedicated local hypervisor lab. A separate
UAC-elevated inventory succeeded and found the existing Kali guest; no VM or
switch was changed. See [lab setup and current blockers](../benchmarks/hyperv-lab.md).
Earlier authorization failures describe the ordinary development token, not a
permanent inability to administer Hyper-V. New guest provisioning still requires
OS installation media and has not been executed. XDP remains unimplemented.
# Follow-up authorization, 2026-10-24

The user requests XDP evaluation later on the dedicated local Windows client
VMs, after the real-expert experiments. These clients are the recorded Hyper-V
lab. This authorizes the isolated guest
experiment; it does not authorize changes on external Windows hosts or shared guests. Host drivers,
host SecureBoot and shared network configuration remain outside this campaign.
Compatibility, guest recovery/checkpoint, real activation versus fallback and a
matched transport adapter are still technical prerequisites, not measured gains.
Current ordinary TLS real-FFN tests install no XDP component.
That [real-weight guest baseline](../benchmarks/real-hyperv-peers.md) has now
passed in both directions, with failure/cleanup checks. Guest virtual NIC type
is observed as Microsoft Hyper-V Network Adapter; XDP compatibility remains
unverified. Earlier provisioning blockers above are historical; the existing
dedicated Windows11 clients are installed and stopped, ready for later reuse.
