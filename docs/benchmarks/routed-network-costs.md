# Windows network baseline and three expert sizes

2026-10-23. Follow-up to the [first routed-server test](routed-server.md).
The user explicitly retains authenticated WinRM access for future work; only
application processes, identities, weights and test firewall rules are removed.
Do not run the separate remoting restore helper until access is no longer needed.

## What network are we measuring?

The experiment uses two Windows peers. Published hostnames, addresses and
interface identifiers are anonymized; see [metadata policy](metadata-privacy.md).
The reported 2-Gbps adapter speed is virtual, not measured end-to-end bandwidth.
[Captured metadata](routed-network-environment.json) does not establish the
underlying physical links, switch topology or one-way delay.

Twenty sequential ICMP/TCP-open pairs, alternating order with 100ms pauses,
all succeeded. ICMP reported mean **51.4ms**, p50 **52ms**, p95 **55ms**, range
45..59ms. TCP-open to the already permitted WinRM port5985 had mean **54.8098ms**,
p50 **53.1314ms**, p95 **61.9120ms**. TCP-open has no TLS/application request;
its port/QoS can differ from inference. ICMP values have integer-ms resolution.
Both include network stack/scheduling effects; neither isolates individual
network components. No matched alternative-path comparison was performed.

The roughly 50ms path baseline helps explain why three serialized inference
RPCs (Describe plus two Execute) are expensive. This is consistent with the
previous ~159ms persistent result, not an exact decomposition: measurements are
not aligned per-packet/per-inference and provider compute is not isolated here.

## Sized experiment

Same release reference-f32 implementation on an i7-1355U Windows requester and
Windows virtualized VM/Xeon Silver4310 provider with 8GiB RAM. Provider
uses one CPU affinity bit and BelowNormal priority. Three synthetic shapes,
16 experts/top-k2/seed42; weights generated independently on each host using
identical CLI binaries. Matching manifest SHA256 values bind model configuration
and expert-file hashes; each runtime verifies requested expert files.

Three process trials per shape/mode, 12 complete outputs per trial, one-shot
and persistent mutual TLS. Modes reverse order in the middle trial; shapes run
ascending. Every output is compared against local inference, **216/216 passed**,
maximum absolute error zero. First observations remain raw but are excluded from
repeat summaries, giving 33 correlated repeat samples per shape/mode.

RAM cache payload budgets are 1/5/65MiB. Both peers load exactly two experts,
with no eviction, and stay within those payload budgets. This is not an RSS cap
or cold physical SSD experiment. Independent caches start empty each trial;
OS page state, hypervisor/background load and thermal state are uncontrolled.

Pooled means in milliseconds:

| Input/hidden | Local, persistent trial | Remote persistent | Local, one-shot trial | Remote one-shot |
| --- | ---: | ---: | ---: | ---: |
| 32/128 | 0.01844 | 156.11845 | 0.03402 | 477.63672 |
| 256/1024 | 1.45624 | 167.78433 | 1.31431 | 484.91213 |
| 1024/4096 | 11.76908 | 193.72840 | 12.49966 | 519.14241 |

Persistent remote p50/p95: **158.1144/160.1014ms**, **166.4545/188.1848ms**,
**193.6723/210.7755ms**. Persistent trials each use one connection for48requests,
47 reused and no failures. Inference excludes the separately timed preceding
Ping, but includes metadata and expert RPCs. Startup/preparation/verification
boundaries follow the existing [LAN wrapper](lan-peer.md).

No tested size reaches a latency break-even on this Windows virtual-peer setup. Even the large
shape remains much slower remotely. This does not show that cooperative capacity
is useless, nor establish physical LAN performance; storing a model that cannot
fit on one machine remains a different question, not demonstrated by these fits.
Do not infer that a 20-PC LAN has this RTT or that a larger model must be faster.

## Failure retained and cleanup

The first attempt stopped before any inference with a blank remote preparation
diagnostic, after29,749.8698ms. Its raw record is retained. CLI output/exit state
was not preserved well enough to prove the root cause; process-status collection
under PowerShell5.1 was suspected. The wrapper was replaced with a directly owned
Diagnostics.Process, concurrent output reads, a90s deadline and explicit exit
codes. All three subsequent preparations returned exit0 and matching manifests.

The successful harness took181,883.5885ms, including control/copy/preparation,
benchmarks and cleanup. Preparation local/server wall ms: **63.4239/276.9270**,
**215.6019/362.0691**, **2360.8583/4114.1411**. These are nested in harness time;
do not add them again. Server wall includes spawn/observed exit/file output,
while local wall wraps native invocation/JSON parsing: no symmetric speed claim.

Successful cleanup removed **578,722,661 server bytes** and **571,372,250 local
weight bytes**, plus temporary requester private credentials. The failed attempt
also cleaned its own7,824,805 server bytes and535,454 local weight bytes.
[Independent verification](routed-sizes-cleanup.json) confirms both remote roots
and both test rules absent, no mesh-peer/mesh-cli processes, no test listener,
no Rust/Cargo/Git installation, WinRM still running and its access audit retained.
An initial checker incorrectly nested the array arguments and did not test each
path individually; [invalid checker output](routed-sizes-cleanup-invalid-array-check.json)
is retained separately. The corrected check uses a structured payload and is
the cleanup evidence; the earlier false value is not evidence of leftover files.

## Reproduce and next experiments

PowerShell7 on the requester, prebuilt matching Windows executables; credentials
are supplied interactively and never saved in reports:

```powershell
./benchmarks/network-path.ps1 -Address 203.0.113.20
$credential = Get-Credential
./benchmarks/remote-server.ps1 -Credential $credential -ComputerName windows-peer-b -ServerAddress 203.0.113.20 -ClientAddress 198.51.100.10 -Sized -Trials 3 -Iterations 12
./benchmarks/summarize-routed-sizes.ps1
```

[Raw network probes](network-path-results.json),
[raw sized attempts](routed-sizes-results.json),
[central performance index](performance-index.md).

Next: test fewer validated metadata/expert round trips, gather provider-side
compute/queue time, compare QUIC under matched conditions if useful, then repeat
on genuinely local hosts before 4/8/20-PC scale-up. Automatic deployment/download
from peers, several simultaneous providers, DHT outside loopback, contribution
admission, GPUs and real-model generation remain unimplemented/unvalidated here.
