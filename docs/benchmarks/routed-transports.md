# TCP/TLS versus QUIC between the development PC and server VM

Executed 2026-10-23. [Raw](routed-transport-results.json),
[derived summary](routed-transport-summary.json),
[independent cleanup](routed-transport-cleanup.json).
The [validator](../../benchmarks/summarize-routed-transports.ps1) recomputes
summaries and checks outputs, model/transport/session/cache accounting.
Source was an uncommitted implementation on `feat/routed-quic-measurements`
based on `c2ba46110ed01c89be14ee3e987ae538f1510668`; exact release executable
hashes and matching independent manifest hashes are retained in raw evidence.
Rust1.98.1, reference f32, no quantization. No default transport change.

## Design and reproduction

```powershell
./benchmarks/network-path.ps1 -Address 203.0.113.20
./benchmarks/remote-server.ps1 -Credential $credential -ComputerName windows-peer-b -ServerAddress 203.0.113.20 -ClientAddress 198.51.100.10 -Sized -TransportComparison -Trials 3 -Iterations 20
./benchmarks/summarize-routed-transports.ps1
```

Use an in-memory PSCredential; no credentials are embedded or written to evidence.
Standalone two-host CLI harness now also accepts `lan-peer.ps1 -Quic`, mutually
exclusive with `-Persistent`. No implicit TCP fallback exists for failed QUIC.

Three shapes (input/hidden32/128,256/1024,1024/4096),16 experts/top2/seed42.
Both hosts retain full SSD stores for the alternating local correctness baseline;
the provider executes both routed experts. Payload budgets1/5/65MiB respectively
hold both experts. This is a transport comparison, not a capacity experiment.

For each shape, three matched pairs use TCP/QUIC, QUIC/TCP, TCP/QUIC order,
twenty iterations each: **18 independent process trials,360 verified outputs**.
Each iteration times Ping, then local and remote inference in alternating order.
Each transport reuses one mutually authenticated connection with identical
certificates and protocol-v2 messages, no resumption/0RTT. Every run makes80
requests (20 Ping +20 Describe +40 Execute),79 reused, no failures. All outputs
have maximum absolute error0. Each peer loads two experts, no cache errors or
evictions. Full first observations remain in raw evidence; pooled steady results
exclude the first observation of each process, yielding57 samples per group.

Requester: i7-1355U,34,029,125,632 bytes RAM, Windows build26300.
Provider: Windows build20348, virtual Windows environment, Xeon Silver4310,8,588,910,592
bytes RAM,1,316,488KiB free before preparation,12,769,755,136 bytes disk free.
Provider uses one affinity bit and BelowNormal priority; requester uses the
existing harness defaults. Current QUIC adapter owns two Tokio workers per
endpoint while TCP uses a synchronous adapter. Timings compare these actual
implementations, not isolated transport specifications. Physical SSD I/O, VM
contention, thermal/power state and background load are uncontrolled.

## Network and establishment costs

The contemporaneous20 ICMP/TCP-open probe pairs all succeed: ICMP mean**51.7ms**,
TCP-open mean**55.953615ms**. [Probe history](network-path-results.json) retains
the original and new attempts; the new loop wall is4545.4094ms including100ms
pauses. TCP-open probes use WinRM5985, not inference7777; QoS may differ.
This is the same Windows test network setup, not a physical low-latency LAN.

| Establishment metric | TCP/TLS persistent | QUIC/mTLS |
| --- | ---: | ---: |
| Successful local setup mean,9 connections | 141.7809ms | 87.9346ms |
| Setup median | 119.4435ms | 93.8498ms |
| Setup minimum..maximum | 114.8671..279.9506ms | 60.6380..128.0375ms |
| First complete authenticated Ping mean,9 | 194.8661ms | 170.1665ms |

Setup is a **nested client-side timer**, ending after local handshake and
identity/ALPN verification. It excludes runtime/endpoint construction and failed
attempts. The first Ping includes setup plus its application request/reply;
do not add the two. Final client-flight/server authentication work can affect
the first reply after local completion, particularly with an integrated QUIC
handshake. Hence first complete Ping is the comparable application outcome,
and setup means alone are not the entire user-visible startup benefit.

TCP also measures the actual TCP connect subsection. For the medium shape its
three setups average187.9112ms =99.2756ms TCP connect +88.6356ms remaining client
TLS configuration/handshake/verification. That remainder includes network waits
and OS scheduling, not just encryption CPU. Per-connection values are retained;
one TCP setup reaches279.9506ms. QUIC has no separate TCP subsection and reports
`tcp_connect_us: null`. Reused requests do not increase successful-setup counters.

## Requests on established connections

| Input/hidden | TCP Ping mean | QUIC Ping mean | TCP inference mean | QUIC inference mean |
| --- | ---: | ---: | ---: | ---: |
| 32/128 | 71.1182ms | 63.5284ms | 210.2562ms | 197.7075ms |
| 256/1024 | 55.9063ms | 54.7738ms | 164.9099ms | 167.6965ms |
| 1024/4096 | 68.3636ms | 61.8671ms | 230.6145ms | 234.2722ms |

Warm inference p95, TCP/QUIC:395.5926/350.5113ms small,
181.6421/217.5315ms medium,388.9867/375.2085ms large. Percentiles use nearest
rank; samples within three trials are correlated, not independent observations
or a confidence interval. Three ordered pairs do not establish statistical
superiority. Local baseline mean also varies by transport phase: large32.2221ms
in TCP trials versus26.4188ms in QUIC trials, demonstrating uncontrolled runtime
conditions rather than a numerical backend change.

For the medium shape the existing application split is:

| Nested phase | TCP mean | QUIC mean |
| --- | ---: | ---: |
| Describe request/reply | 52.9413ms | 55.1929ms |
| Two sequential expert RPCs | 111.9537ms | 112.4888ms |
| Complete distributed inference | 164.9099ms | 167.6965ms |

This is consistent with multiple round trips dominating this small synthetic
workload. Ping does no expert calculation or weight loading, but includes
framing, TLS/QUIC, server handling, crypto, kernel scheduling and network. It is
**not a pure physical-wire latency**. Execute includes transfer, server compute,
cache loads and queue/scheduling time; those portions were not independently
instrumented here. Serialization CPU, per-hop delay, per-direction delay, packet
loss, network component costs and physical bandwidth remain unmeasured. Do not
subtract Ping from Execute and call the remainder pure compute, split RTT in
half as a measured one-way delay, or attribute the whole RTT to a specific network component.

## Decision, failures and cleanup

QUIC improves observed connection setup and small-shape mean in this batch,
but medium/large established-session inference is slightly slower. Retain TCP
as the baseline and QUIC optional. Prioritize fewer authenticated metadata/expert
round trips, then test matched concurrent dispatch and controlled RTT/loss.
No speedup for real model decoding, physical LAN,20 peers or a public mesh follows.

Full harness wall**218,323.781ms** includes preparation/copy, control traffic,
process lifecycle, measurements and cleanup. Nested operation timers must not
be added to it. Cleanup removes578,790,005 server bytes and571,372,250 local
weight bytes, both temporary TCP/UDP firewall rules, identities and processes.
Independent verification confirms no inference TCP listeners/UDP endpoints;
authorized WinRM configuration/audit remain available.

An initial workspace test run encountered `connection timed out` in existing
`explicit_refresh_then_inference_match_reference_between_tls_processes`.
[Initial log](routed-transport-tests-initial.txt) is retained: that process-test
batch reports22 passed/1 failed in15.13s, not an isolated timeout measurement.
Cause is not established; contention is only a hypothesis. No deadline was
increased. The complete rerun [passed212 tests](routed-transport-tests-repeat.txt)
in[72,226.6535ms Cargo wall](routed-transport-tests-repeat.json). Build, fmt and
Clippy with warnings denied also passed. Tests verify successful setup counters
stay unchanged on reused TCP/QUIC connections and QUIC has no TCP-connect value.
