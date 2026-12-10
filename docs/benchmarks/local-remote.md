# Matched local and remote expert workloads

## Decision

Increasing expert size reduces the relative communication penalty in this
experiment. It does not establish a remote latency advantage: persistent TLS
warm means exceed local warm means at all three sizes. Keep explicit remote
execution available for capacity; a future automatic scheduler must compare
measured local/remote costs and fit, rather than infer a speedup from peer count.
No production scheduler policy is changed by this benchmark.

The user's planned LAN deployment is documented in the
[2-to-20-PC validation plan](../architecture/lan-validation.md). These loopback
results do not predict its scaling or establish usable real-model capacity.

## Method and reproducibility

[Harness](../../benchmarks/local-remote.ps1),
[raw retained attempts](local-remote-results.json), and
[summary script](../../benchmarks/summarize-local-remote.ps1).
Executed 2026-10-23 on an Intel Core i7-1355U, 34,029,125,632 bytes RAM,
Windows 10.0.26300, Rust 1.98.1. Storage inventory: Micron 2400A NVMe SSD.
Release build, reference Rust backend, f32, no quantization, sixteen synthetic
FFN experts, top-k two, seed 42. No optimized backend or batching comparison is
implied. TLS uses explicit mutual certificate pairing, without plaintext fallback.

Three fresh process trials per mode/size use cyclic Latin order:
local/one-shot/persistent, one-shot/persistent/local,
persistent/local/one-shot. Sizes run in ascending order. Each local trial has
one application-cache-cold inference and twenty individually timed repeats.
Each remote trial has a fresh provider and requester, one first inference and
twenty repeats. This gives **60 warm samples per mode/size**, nested within
three process trials, and 27 trial cells overall. The first invocation is not
included in warm statistics. No extra convergence warmup is applied.

One expert bank per shape is shared on disk between sequential local/provider
trials. A manifest-only requester has no expert files and must execute both
selected experts remotely. Local/provider caches hold both selected payloads:

| Input / hidden | Expert payload bytes | Cache budget per executing process |
| --- | ---: | ---: |
| 32 / 128 | 33,408 | 1 MiB |
| 256 / 1024 | 2,102,272 | 5 MiB |
| 1024 / 4096 | 33,574,912 | 65 MiB |

All trial caches loaded exactly two experts, with zero evictions; remote
requesters loaded zero. Each persistent trial used one connection, 63 frames,
62 reused requests and zero failures. One-shot trials used 63 accepted
connections. All 378 remote invocation outputs and the nine local trial outputs
matched the separate cached reference oracle exactly (maximum absolute error 0).
Local timed repeats consume their outputs through `black_box`; they are not
individually output-checked by the harness. Engine correctness has separate tests.

The run removed **571,375,238 bytes** of known generated weights/manifests and
test credentials after measurement. Small stdout/stderr logs remain under its
unique ignored `target/` directory. No unrelated cache or repository is cleaned.
The report records source parent/dirty state and hashes of both measured release
binaries and Cargo.lock; it was generated before the final feature commit.

```powershell
$env:RUSTUP_TOOLCHAIN='stable'
$env:CARGO_INCREMENTAL='0'
./benchmarks/local-remote.ps1 -Iterations 20 -Trials 3
./benchmarks/summarize-local-remote.ps1
```

Failures are retained as failed attempts and are not silently replaced by prior
successful samples. The summary command rejects a failed latest attempt.

## Warm results

All entries are milliseconds, pooled across three processes. Percentiles use
nearest rank. With 60 samples, p99 is the maximum, not a stable tail estimate.

| Input / hidden | Mode | Mean | p50 | p95 | Maximum |
| --- | --- | ---: | ---: | ---: | ---: |
| 32 / 128 | Local | 0.0283 | 0.0280 | 0.0397 | 0.0737 |
| 32 / 128 | TLS one-shot | 14.4920 | 14.6805 | 19.5100 | 21.9496 |
| 32 / 128 | TLS persistent | 2.3203 | 2.0179 | 4.4989 | 6.0461 |
| 256 / 1024 | Local | 1.3845 | 1.0958 | 3.3177 | 4.4321 |
| 256 / 1024 | TLS one-shot | 14.0565 | 13.0300 | 20.8655 | 23.2956 |
| 256 / 1024 | TLS persistent | 5.1898 | 5.0223 | 6.8931 | 8.9816 |
| 1024 / 4096 | Local | 17.9925 | 17.0713 | 32.2337 | 42.7336 |
| 1024 / 4096 | TLS one-shot | 32.5375 | 32.3701 | 49.5376 | 73.3840 |
| 1024 / 4096 | TLS persistent | 19.2462 | 16.9636 | 32.6239 | 47.8864 |

The largest persistent pooled median is slightly lower than local, while its
mean is higher. Trial medians also vary: largest local 15.6266/18.7224/15.3191 ms,
persistent 16.6463/23.2696/13.8845 ms. This is insufficient evidence of a latency
crossover or a stable multiplier. Laptop power/thermal state, CPU scheduling,
background work and cache effects were not isolated; do not assign the variation
to any one cause. These results are not directly interchangeable with historical
benchmark runs on other shapes, cache partitions, orders or timing boundaries.

## First invocation and timing boundaries

| Input / hidden | Local first median (ms) | One-shot first median (ms) | Persistent first median (ms) |
| --- | ---: | ---: | ---: |
| 32 / 128 | 1.5822 | 22.6855 | 19.7477 |
| 256 / 1024 | 19.0068 | 49.4581 | 54.1122 |
| 1024 / 4096 | 246.3548 | 310.0584 | 269.8541 |

Application-cold includes read, integrity checking, decoding and execution. The
OS page cache is uncontrolled and files were recently generated/read. These are
not cold physical-SSD timings, and subtracting warm latency does not isolate pure
storage latency. Local initialization (opening store/router, backend and input)
is recorded separately. Preparation times were 99.4630/419.0392/6391.1970 ms.

Remote `elapsed_us` includes metadata Describe, routing, sequential expert RPCs
and aggregation. `discovery_us` here is authenticated metadata, **not DHT**;
`execution_us` includes compute and RPC overhead, not isolated server kernel time.
Those phase timers are nested inside total elapsed time. Local samples cover
routing, cache acquisition, reference kernels and aggregation. Serialization,
connection setup and server kernel time are not individually profiled here.
The first persistent invocation additionally establishes its connection.

Local repeat means now use the arithmetic mean of individually recorded
`warm_samples_us`, excluding collection/printing outside each timer; historical
`bench-cached` used one outer loop timer. No runtime speedup is claimed from this
measurement change. Remote JSON output occurs between invocations; local output
is printed after the loop. Neither timer includes printing, but inter-call pacing
can still affect host state. CLI command wall times retain construction, output
and process costs separately and must not be added to nested inference times.

The release build took 57,705.9554 ms; summed timed child-command wall time was
25,725.5889 ms, including preparation/oracles/trials. Server readiness, cleanup
and report writing are not all contained in that sum, so it is not total mission
elapsed time. These are development/validation costs, not inference latency.

## Scope and validation

Both selected experts execute sequentially on one remote CPU. This tests larger
compute-to-communication ratios, not parallel top-k execution, heterogeneous
offload, several concurrent clients, physical LAN/WAN or scaling to twenty PCs.
Payload budgets exclude allocator/workspace, router, OS pages and complete RSS.
QUIC is not remeasured here; its separate matched experiment remains historical
evidence, not a transport winner for these workloads.

Windows formatting, workspace build, all **160 tests**, and Clippy with warnings
denied passed. The CLI test checks sample count, finite values and consistency
between the emitted mean and samples. Linux CI is reported through the PR.
