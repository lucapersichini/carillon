# Two-PC authenticated inference check

Status: the Rust command and Windows PowerShell harness are implemented and
validated between independent processes on loopback and subsequently used in a
[routed laptop-to-VM experiment](routed-server.md). Physical two-PC LAN
execution remains to be performed by the operator. DHT/unified `node` policies
remain loopback-only; this procedure uses explicit authenticated endpoints.

## Build and pair the peers

Build matching binaries for each PC's OS/architecture with Rust 1.98.1:

```powershell
cargo build --release --workspace
```

The Rust CLI is cross-platform. The evidence wrapper requires PowerShell 7 on
Windows; it can run with a compatible prebuilt `mesh-peer.exe` without Cargo.
Copy the wrapper and compatible binary to the second PC as needed. For the
first experiment use the small synthetic defaults (16 experts, top-k two,
input64/hidden256, seed42, reference f32, no quantization).

Create an identity locally on each machine, using a new directory:

```powershell
# PC A
.\target\release\mesh-peer.exe init-identity .mesh-peer-lan-a
Get-FileHash .mesh-peer-lan-a/cert.der -Algorithm SHA256
# PC B, independently
.\target\release\mesh-peer.exe init-identity .mesh-peer-lan-b
Get-FileHash .mesh-peer-lan-b/cert.der -Algorithm SHA256
```

Exchange **only public cert.der**, verify the fingerprints through a trusted
channel, and save the other PC's certificate as `B-cert.der` on A and
`A-cert.der` on B. Keep each private `key.der` on its originating PC. Existing
identity directories are never overwritten. No certificate is enrolled from a
network announcement.

## First direction: B serves, A measures

Replace `B_LAN_IPV4` below with B's actual numeric LAN address. Select an explicit
interface, not a wildcard bind. Configure the host firewall for the chosen TCP
port as part of the operator's network setup; this procedure changes no firewall
rules or network policy automatically.

On B, start the opt-in foreground service:

```powershell
.\target\release\mesh-peer.exe serve B_LAN_IPV4:7777 1000 all --tls-cert .mesh-peer-lan-b/cert.der --tls-key .mesh-peer-lan-b/key.der --trust-cert A-cert.der --timeout-secs 5
```

On A:

```powershell
.\benchmarks\lan-peer.ps1 -Address 'B_LAN_IPV4:7777' -IdentityDirectory .mesh-peer-lan-a -TrustedCertificate B-cert.der -Iterations 20 -TimeoutSeconds 5 -NetworkDescription 'Two physical PCs; record link speed, switch and wired/Wi-Fi topology here'
```

The wrapper prints a new evidence directory containing `report.json`, completed
`samples.jsonl`, and `stderr.log`. The report includes binary/certificate hashes,
requester CPU/RAM/OS/storage inventory, model dimensions/fingerprint, each
matched local/remote result, phase times and sampled requester working set.
No private-key contents are recorded. It never overwrites an existing evidence
directory. A failed command preserves partial completed rows and reports failure;
it is not included as a successful latency sample.

For persistent TLS, stop the first service (Ctrl+C), then start it with the same
arguments **plus `--persistent`**. Add **`-Persistent`** to the wrapper on A.
Both ends must use the same mode. Each iteration sends Ping, Describe, then one
Execute per selected remotely available expert: four frames for the default
two-expert workload. A normal connection carries one request; a persistent
connection is bounded by 256 requests and 60 seconds, then renews without
replaying execution. Inspect the reported session counters rather than assuming
one connection for every workload.

`serve` remains in the foreground until stopped or its connection limit is
reached; 1000 is a connection limit, not a duration or frame count. Serving is
explicit and does not enable background contribution. Reverse the roles next:
A serves with its own credentials trusting B, and B runs the same check trusting
A. Both directions use the same universal peer runtime.

## Larger synthetic experts

On each PC, prepare an identical store in a new directory:

```powershell
.\target\release\mesh-cli.exe prepare-cache --cache-dir lan-weights --experts 16 --top-k 2 --input-size 1024 --hidden-size 4096 --seed 42 --disk-budget-mib 600 --memory-budget-mib 64
```

Add `--cache-dir lan-weights --cache-budget-mib 65` to the service, and
`-CacheDirectory lan-weights -CacheBudgetMiB 65` to the wrapper. Identical seeded
stores yield the same model fingerprint. The benchmark's local baseline needs
the selected weights on the requester too; it is not a manifest-only capacity
demonstration. A 65-MiB budget holds two selected expert payloads for this shape;
it is not a bound on full process memory. This store occupies about 512 MiB on
each PC; the wrapper retains user-provided stores and credentials.

Keep server metadata separately: record its binary hash, CPU/RAM/OS, storage,
contribution settings and actual link/topology. The requester report cannot
measure the server's RSS or verify its installed binary/version automatically.
Repeat modes in alternate order and several fresh processes. Start with two
PCs; follow [the 4/8/20-PC plan](../architecture/lan-validation.md) after the
two-PC correctness/failure checks work. Multi-provider parallel execution,
real-model decoding and a hard total-RAM contribution limit remain future work.

## Timing and failure semantics

`bench-peer` requires explicit mutual TLS even for loopback. It checks equal
output lengths, finite values and absolute error <=1e-6 for **every** invocation;
no successful JSON row is emitted for a failed sample. Local/remote order
alternates per iteration. Ping precedes both: in persistent mode it establishes
the first connection before inference, so distributed latency excludes that
first handshake (recorded in Ping). In one-shot mode each RPC establishes its own
connection. Ping is an application request and includes protocol/TLS work; it is
not raw Ethernet RTT or a bandwidth measurement.

`distributed_us` includes routing, authenticated metadata, sequential expert
RPCs and aggregation. `discovery_us` here means Describe metadata, not DHT;
`execution_us` includes RPC overhead and compute. Timings are nested, so do not
sum them with total time. `local_us` includes routing/cache acquisition/compute
and aggregation. No per-kernel or pure link-delay measurement is implied.

The first row is only first observed state. The wrapper excludes it from repeat
summaries without asserting cold caches. p50/p95 use nearest rank; nineteen
repeat samples do not establish a stable tail estimate. Working set is polled
every 100 ms on the requester only; short peaks can be missed or no sample may
be available. It is not a hard cap. Clock synchronization between machines is
not needed for requester durations; remote wall-clock measurements are absent.

The CLI can benchmark partial expert subsets, but this first LAN wrapper requires
all selected experts to execute remotely. A provider advertising no experts can
still return compatible metadata while inference falls back locally; the wrapper
rejects that as a LAN success and retains the completed rows as failed evidence.

`--timeout-secs` defaults to 2 and accepts 1..60 for each transport operation,
including connection/handshake/frame/response, on both serving and requesting
commands. It is not a whole-inference deadline: several sequential operations
and synchronous local compute/load can take longer. The wrapper additionally
enforces `-CommandDeadlineSeconds` (default 300) and terminates its own requester
on expiry. A remote operation may already have been received; no retry or replay
is performed. The provider's own deadline/resources still apply independently.
Synchronous server compute/load is not preempted by the requester's watchdog;
terminating the requesting process does not prove remote work was cancelled.

## Executed smoke evidence

Run `./benchmarks/lan-peer-smoke.ps1` on the development machine to test the
wrapper with real debug processes and mutual TLS on loopback. Evidence is
append-only in [raw attempts](lan-peer-smoke-results.json). Cases cover one-shot
and persistent success with three checked rows each, a one-second unpolled TLS
operation, and a five-second wrapper deadline against a sixty-second operation.
The latter two are deliberately failed commands whose failed reports/empty
rows must be retained. None constitutes physical LAN measurement or a release
performance comparison. The first retained attempt measured command wall time
through report parsing; later attempts label the corrected process-exit boundary
explicitly. Historical evidence is preserved.
A fifth smoke case checks that an authenticated provider serving no experts is
not accepted as a successful remote-execution measurement, even when its locally
computed inference outputs are correct.

Windows validation: formatting, workspace build, all **164 tests**, Clippy with
warnings denied, and a release build passed. Linux CI is tracked with the PR.
