# First routed-network Windows server experiment

2026-10-23. A Windows laptop requested authenticated synthetic inference from
an independently running Windows virtualized VM. This is the first
executed non-loopback host-to-host result, not two physical PCs on a controlled
LAN. Client and server are on different test-environment subnets; switches, physical
links, network path and hypervisor contention are not measured.

Requester: Intel i7-1355U, 34,029,125,632 bytes RAM, Windows10.0.26300.
Provider: Windows Standard10.0.20348, virtual Windows environment, 8,588,910,592 bytes
RAM, roughly1.14GiB free at harness admission, Xeon Silver4310 exposed through
four two-core virtual processor objects. Provider was restricted to one CPU
affinity bit and BelowNormal process priority; this is not a memory hard cap.
No Rust, Cargo, Git or system runtime was installed on the provider. The same
release executable was copied over authenticated PowerShell remoting and its
hash verified. Private TLS keys stayed on their originating hosts.

## Workload and results

Default synthetic model: 16 experts, top-k2, input64/hidden256, seed42,
reference Rust f32, no quantization or SSD cache. The provider offers all experts;
both selected expert calls run remotely. Explicit paired mutual TLS/TCP only;
this experiment does not use DHT discovery, QUIC or adaptive scheduling.

Three fresh provider/requester process pairs per mode, 20 complete inferences
per pair. Mode order persistent/one-shot is reversed for the middle trial.
Each inference alternates local/remote order and checks complete output against
the local reference. **120/120 outputs matched, maximum absolute error zero.**
Every persistent trial records one connection,80 requests,79 reused requests,
zero transport failures. One-shot trials use separate authenticated connections.

Pooled repeats exclude each trial's first observation:57 correlated samples per
mode, nearest-rank quantiles. The omitted first observations remain in raw data.

| Mode | Remote mean ms | Remote p50 ms | Remote p95 ms | Ping p50 ms | Local mean ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| One TLS connection per request | 480.032 | 474.695 | 510.799 | 157.471 | 0.07277 |
| Persistent TLS | 159.114 | 158.422 | 164.050 | 54.670 | 0.07206 |

Ping includes application/transport processing and, in one-shot mode, TLS setup;
it is not raw ICMP/link RTT. Distributed inference includes Describe and two
sequential Execute round trips, independently of the preceding measured Ping.
With experts this small, measured remote latency greatly exceeds local compute.
Persistent connections reduce observed overhead on this path, but no controlled
network-only causality, large-expert break-even or useful distributed speedup is
established. This run does not support promising low-latency twenty-PC inference.

## Reproduction and cleanup

The Windows PowerShell7 harness requires a prebuilt compatible release binary
and a caller-supplied PSCredential; it stores no passwords:

```powershell
$credential = Get-Credential
./benchmarks/remote-server.ps1 -Credential $credential -ComputerName windows-peer-b -ServerAddress 203.0.113.20 -ClientAddress 198.51.100.10 -Trials 3 -Iterations 20
```

Remoting/authentication access must already be configured. The harness creates
a unique ProgramData directory and an exact-program TCP firewall rule restricted
to the specified client/server IP/port. Existing listeners/services/rules are not
changed by the harness. File transfer, identity setup, WinRM control, process
startup/readiness and cleanup are outside invocation timings but included in
the105,809.9349ms harness wall timer. No whole-mission/setup timer exists.

The harness removed6,937,947bytes of its application/identity/log files from the
server. Verification reports application directory absent, application firewall
rule absent, no listener on test port7777; a separate remoting check found zero
mesh-peer processes and still no Rust/Cargo/Git commands. Requester private
identity files were also removed; reports and public certificates remain local.

**Access deliberately retained for follow-up:** the user subsequently requested
keeping WinRM and the client's TrustedHosts entry for further tests. Do not run
the restore helper at the end of each session. The earlier temporary
WinRM policy values, access firewall rule, audit directory and client's
TrustedHosts exception are separate from application cleanup. The narrowly
scoped restore helper was copied to the server audit directory and its dry-run
validated. Its `-Apply` operation must run in elevated local/RDP PowerShell,
because it restores the original empty IP filter and closes remote access.
It restores only recorded policy values, removes the recorded temporary access
rule/audit files, refuses unexpected changes and leaves the original GPO listener
and original WinRM service/startup intact. Full access restoration has not yet
been executed or verified; the historical raw report intentionally says false.

Subsequent [network inspection and sized experiments](routed-network-costs.md)
identify the requester interface as the anonymized Windows virtual adapter.
This clarifies the earlier unspecified routed path; it does not identify every
physical link or prove that a specific network component alone caused its delay.

Evidence: [raw attempt](routed-server-results.json),
[harness](../../benchmarks/remote-server.ps1),
[restore helper](../../benchmarks/restore-server-remoting.ps1),
[central costs](performance-index.md). Windows administrative/security event
logs are retained by the OS; cleanup does not erase them. Larger shapes, reverse
requester/provider roles, physical LAN, DHT, QUIC, live resource admission and
real-model tests remain separate experiments.
