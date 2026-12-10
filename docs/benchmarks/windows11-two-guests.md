# Two Windows11 client peers: executed validation

Completed2026-10-24. Both Windows11 Enterprise Evaluation guests installed,
booted, exchanged authenticated synthetic inference and passed bounded failure
tests. This is a **private Hyper-V virtual Ethernet network**, not loopback and
not a physical LAN. No XDP driver or acceleration is involved.

[Raw evidence and validated summary](hyperv-lab-results/summary.json),
[ordinary cases](hyperv-lab-results/network-tests.json),
[fault cases](hyperv-lab-results/fault-report.json),
[independent final audit](hyperv-lab-results/final-audit.json).
Reproduce evidence validation without starting VMs:

```powershell
& .\benchmarks\summarize-hyperv-lab.ps1 -ResultsDirectory .\docs\benchmarks\hyperv-lab-results -OutputPath .\target\hyperv-lab-summary.json
```

The validator was actually executed:120exact matched outputs, six bounded
faults, private switch without physical adapter, no remaining test listeners,
peer processes or temporary fault rules, both guests Off.
Windows CI revalidates this saved evidence and parses benchmark PowerShell
without provisioning VMs. Published raw hashes are checked; Git attributes
preserve hashed JSONL bytes across Windows line-ending conversion; unhashed
structured metadata is normalized to LF without changing its values.

## Environment and workload

Host: i7-1355U/12 logical CPUs, Windows11 Enterprise26300, approximately31.7GiB
visible RAM. Each guest: Windows11 Enterprise Evaluation26300,2vCPU,4GiB fixed
RAM, SecureBoot/vTPM, separate64GiB differencing disk over the same base image.
One Hyper-V NIC each, distinct MACs,192.168.231.10/.11, private switch, no
physical adapter binding. Guest system/CPU/address metadata is retained in the
audit. The C: lab storage maps to a512GB Micron2400A NVMe SSD, recorded in
[host metadata](hyperv-lab-results/host-environment.json). OS disks are not
expert offloading; synthetic weights are in RAM.
Host-reported toolchain: rustc1.98.1(48a229cea,2026-09-01). Copied existing
release executable SHA256:
`7AF657F7424005DDCDD79B178630DE872F96CAD7F494EC83B5C8FF83776842DA`.
The binary does not embed its source revision; artifact hash is the exact
reproduction identifier here. Runtime Rust code was not changed for this lab.

Defaults:16synthetic experts, top-k2, input64, hidden256, seed42, reference Rust
f32 backend, no quantization, protocol2, explicit mutually pinned certificates.
Both guests retain a full matching synthetic model; this is not proof of
capacity beyond one machine or an actual LLM checkpoint/decoding implementation.
The same universal peer executable serves and requests; roles reverse.

## Ordinary transport results

Each mode/direction has20samples. All120aggregate outputs match the local
reference exactly, max_abs_error0. Separate earlier20sample TLS attempt is
retained in PERF-030 but is **not pooled** into this successful campaign.

|Transport|Provider A mean distributed ms|Provider B mean distributed ms|
|---|---:|---:|
|One-shot TCP/mTLS|25.054|23.817|
|Persistent TCP/mTLS|7.431|8.093|
|Reused QUIC/mTLS|9.621|9.041|

Local-reference means87.12–120.58us across these cases. Mean application Ping
is7.38–7.93ms for one-shot TLS,1.96–2.23ms for persistent TLS and2.41–2.50ms
for QUIC. Ping is separately timed and must not be added to distributed time.
Distributed inference includes descriptor lookup, two remote expert requests,
serialization, scheduling and aggregation. One-shot mode incurs new TLS
connections; reused modes retain bounded sessions. No pure-wire timing or
per-hop breakdown is established by these application-level durations.

Mode order is fixed TLS, persistent TLS, QUIC; provider directions0then1. Guest
startup/Defender activity, shared-host CPU/storage contention, clocks/power and
cache state are uncontrolled. No affinity, injected latency/loss, repetitions
across independent machines, significance test or outlier removal. p50/p95 use
nearest rank over20samples and are available in JSON. Observed persistent TLS
beats the other modes in this batch; this is not a universal speedup claim or a
reason to change defaults. These small experts deliberately expose overhead.

## Failure behavior

Six tests, each direction independently, native requester exit2, no successful
JSONL rows and no10s watchdog kill:

|Fault|Process elapsed provider A/B ms|Verified error|
|---|---:|---|
|TCP accepted, silent TLS handshake|1255.844 /1420.103|Windows10060 timeout|
|TCP accepted, closes during handshake|167.605 /119.718|Windows10054 reset|
|Guest-only UDP drop for QUIC|1198.013 /1141.129|QUIC request deadline|

RPC deadline1s; elapsed is whole requester process wall time, including startup,
not the exact transport timer. TCP accept marker verified for all four TCP cases.
The QUIC block rule was scoped to the other guest, destination17879; all unique
fault rules were removed. These verify bounded connection/handshake failures,
not established-session failover, replay prevention, hostile data exhaustion or
multi-peer scheduling/reputation.

## Deployment findings and final state

The fresh client image lacked VCRUNTIME140.dll, required by this MSVC artifact.
Installed official Microsoft-signed VC14x64 runtime14.51.36247.0 in guests only;
no host installation. Runtime helper detects adequate installed versions and
skips reinstalling. See [prerequisite evidence](hyperv-lab-vc-runtime-install.json).
Boot deployment required guest WinPE recovery because host BCD hive creation
collided; failed attempts and costs remain in PERF-030. A requester supervision
bug and an overly short fault-listener startup timeout were fixed without
altering numerical/transport code or disabling host security.

Final audit independently verified both guest addresses/MACs and private switch,
zero remaining owned peer processes/listeners and zero temporary fault rules.
Both guests were shut down gracefully to release8GiB host RAM; VM registrations,
identities, base/differencing disks, baseline guest firewall rules and evidence
remain for reuse. Do not rerun provisioning to resume these guests. Start only
VM IDs recorded in their manifest after checking available RAM; ordinary tests
can reuse configuration with `-ResumeExistingSetup`. Windows Evaluation remains
time-limited and activation requirements are not bypassed.

external Windows hosts, the existing Kali, host NIC drivers/SecureBoot and shared switches were
not modified by this lab. Cloud provisioning, physical LAN scaling, actual
small-MoE integration and Windows11 XDP compatibility remain future work.
