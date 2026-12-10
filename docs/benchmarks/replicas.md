# Two trusted replicas and a preferred-provider outage

Measured 2026-10-22 on Intel i7-1355U, approximately 32 GiB RAM, Windows build 10.0.26300, Rust 1.98.1, release profile. Raw results: [replicas-loopback.json](replicas-loopback.json). Dependency versions/checksums remain in Cargo.lock; no new dependency was added for this increment.

```powershell
$env:RUSTUP_TOOLCHAIN='stable'
$env:CARGO_INCREMENTAL='0'
./benchmarks/replicas.ps1 -Iterations 5
```

A is a loopback Kademlia bootstrap. B and C are separate unified `node` processes, each storing all sixteen identical synthetic expert artifacts and explicitly trusting requester E. E runs as a fresh independent process per command with a manifest-only catalog and an ordered certificate list B, C. All discovery uses TCP/Noise; numerical invocation uses one-shot mutual TLS, not QUIC/persistent sessions. An initial lookup confirms both signed descriptors are available. The harness performs five inferences with both replicas alive, kills B, performs five more, then kills C and checks that inference fails without output.

Shape: input 8, hidden 16, top-k two, seed42, reference Rust f32, no quantization. Each provider cache budget is 1 MiB. Providers/root use a 120-second TTL; requester configuration uses ten seconds. Offered weights are integrity-read during node startup and decoded entries are cleared; the OS page cache may be warm. Storage inventory is recorded, while physical I/O, control traffic and total process RSS are unmeasured. Background activity, CPU thermal state, scheduling and affinity are uncontrolled. The final run followed the completed workspace tests. Five samples per phase and fixed phase order are insufficient for stable tails or causal performance comparisons.

| Observation | Both replicas live | Preferred B killed |
|---|---:|---:|
| Successful, reference-matching inferences | 5 / 5 | 5 / 5 |
| Chosen provider | B | C |
| Remote experts per inference | 2 | 2 |
| Metadata probes per inference | 1 | 2 |
| Failed metadata probes per inference | 0 | 1 |
| Median DHT lookup/descriptor phase | 46.0683 ms | 2072.6940 ms |
| Median selection phase | 16.5065 ms | 2026.9487 ms |
| Median post-DHT inference, including selection | 72.7724 ms | 2082.1272 ms |
| Maximum post-DHT inference of five samples | 78.6908 ms | 2367.7817 ms |
| Maximum absolute numerical error | 0 | 0 |

Selection is included in post-DHT inference, so those columns must not be added together. Median columns are independent summaries, not one measured command. `lookup_us` excludes credential loading and requester runtime construction; neither timing is full CLI wall time. The new `inference_us` boundary includes selection and committed execution, whereas earlier discovery measurements excluded a preliminary probe and included a duplicate Describe. Do not directly compare those historical values as a transport optimization.

With both endpoints killed, the full command returned exit 2 with no result output in **6240.6233 ms**. The stopwatch was stopped immediately when the command returned, before hardware metadata collection. All live descriptors were initially valid, so liveness had to be checked directly rather than inferred from signatures/TTL. Descriptor failure counters were zero in the recorded successful phases; the stale endpoint still contributed to DHT/query latency as well as its failed TLS probe. That is an observed delay, not a guarantee that each component has exactly a two-second cost on other systems.

This experiment demonstrates bounded pre-execution availability failover. It does not demonstrate faster inference: the deliberately tiny local reference took 30.8 microseconds in its single recorded invocation, while authentication, discovery and networking dominate the distributed path. Fresh requesters repeatedly pay for B's failed probe because they have no persistent negative health cache. The result supports adding health history and calibrated scheduling, not assuming replicas reduce latency.

Correctness validation passed fmt, workspace compilation, **137 unit/integration tests**, and Clippy with warnings denied on Windows. New coverage includes five TLS trust-set tests, a real QUIC allowlist test with two permitted clients plus an unlisted client, six selection policy/deadline tests, two prevalidated-advertisement execution tests, and four replica process tests. The no-replay process test corrupts B's selected weight after startup and proves C receives no request: a later fresh Describe consumes C's only accepted connection, with its summary showing accepted=completed=1 and failed=0. Other tests reject unknown/duplicate/malformed/excess trust inputs and verify two explicitly paired requesters.

An intermediate Windows run failed while creating owner ACLs for replica test fixtures; a fresh authorized run of the complete unchanged code passed. The underlying ACL setup failure was not diagnosed. An earlier exploratory timing run preceded the duplicate-lease correction and is superseded by this final JSON. The correction itself has a deterministic no-sleep test: an older duplicate descriptor must not hide a fresher lease after another slow probe consumes time. Linux CI is verified through the PR separately.

No VM/LAN/Internet, WAN loss, large churn, restart convergence, automatic artifact replication, multi-provider top-k scheduling or mid-execution recovery result is claimed. Next investigate retained health statistics/negative caching, candidate scoring and controlled larger workloads, then validate on isolated hosts and physical LAN machines before widening the loopback discovery policy.
