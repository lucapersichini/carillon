# Three-node cloud pilot — 2026-10-26

> **Historical report.** It describes cloud orchestration scripts (provisioning, staging, launchers) that are not part of this repository. The results, hardware and limits recorded here are kept as evidence; the programs that ran on the machines are in this repository.

The first complete synthetic cloud campaign passes all nine shape/transport
cases, with zero maximum absolute error in 360 main comparisons and three
restart-recovery comparisons. The first real-model attempt hit a harness
accounting failure after one native TLS comparison succeeded. After the guard
fix, all six real coordinator/provider transport checks pass. Both stacks and
the separate source bucket are deleted and verified; actual billing remains
unavailable.

## Hardware and method

Three independent Linux `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` non-interruptible instances, each four vCPU and
32 GiB RAM, use encrypted 24 GiB gp3 root volumes. The reported processor is
Intel Xeon Platinum 8375C at 2.90 GHz. Linux.12.20261026 runs kernel
6.18.56-125.164.amzn2023.x86_64. One AZ/private subnet and a cluster placement
group are used, without public IPs, SSH, NAT or an Internet gateway. Link
bandwidth is not independently measured. This represents a cloud virtual
network, not an office desktop LAN or residential Internet.

The static x86_64-musl runtime was built with rustc 1.98.1
(48a229cea 2026-09-01), source `6bb3b2e947293613d21e182ab3e486cd3b5188e2`.
The archive SHA256 is
`441820e6b8c6115c4ad0f802770e6bbf56f5b88d68674ddf03d7aa75df850ffb`.
The operator kit is recorded at `c5105f63f033e0f480259b9a16a00466c3185505`;
its staging changes do not rebuild or change the numerical artifact.
CPU operations use the reference Rust F32 backend with no quantization.

Each synthetic model has 16 experts, top-k 2 and seed 42. Input/hidden sizes
are 64/256, 256/1024 and 1024/4096. Each case starts two concurrent independent
benchmark clients on the coordinator, one per provider, with 20 iterations each.
Each client's two selected experts execute on its single provider; the two
providers are not splitting the experts of one token. Each node has a full
synthetic weight store for the matched local baseline. Aggregate RAM is not a
shared address space, and this campaign does not prove distributed capacity.

There is one campaign with fixed shape/transport order; local/remote order
alternates per iteration. Cold samples are included in the 40-sample medians,
not discarded. Worker decoded caches are bounded to 65 MiB. Transport/process
startup, OS page-cache effects and cross-case warming are not isolated. These
measurements establish correctness and an initial comparison, not a controlled
causal speedup or scaling result.

## Synthetic latency

All values below are medians in milliseconds over 40 main samples per row,
pooled across the two providers. Per-provider rows, cold outliers and nearest-rank
p95 values are retained in the [sanitized numeric evidence](cloud-pilot-synthetic-20261026.json).

| Shape | Transport | Local inference | Remote inference | Application Ping |
|---|---|---:|---:|---:|
| Small | TLS, new connections | 0.075 | 2.728 | 0.884 |
| Small | Persistent TLS | 0.056 | 0.283 | 0.068 |
| Small | QUIC | 0.067 | 0.554 | 0.153 |
| Medium | TLS, new connections | 1.146 | 3.796 | 0.896 |
| Medium | Persistent TLS | 1.095 | 1.397 | 0.085 |
| Medium | QUIC | 1.185 | 1.654 | 0.174 |
| Large | TLS, new connections | 19.453 | 22.536 | 1.079 |
| Large | Persistent TLS | 19.413 | 19.886 | 0.133 |
| Large | QUIC | 19.338 | 20.219 | 0.205 |

`local_us`/`distributed_us` time the native inference paths. remote-command service orchestration,
outer process startup and the separately measured Ping are excluded.
`discovery_us` and `execution_us` are nested within remote inference; do not add
their medians or add Ping to infer a wire-only network cost. Application Ping
includes authentication/protocol/transport work, with fresh TLS connections or
session reuse according to the case. It is not a NIC-to-NIC RTT measurement.

The remote penalty is relatively smaller for the large expert workload in this
sample. Persistent TLS has lower observed median remote latency than the other
two paths in all three shapes. QUIC is useful and correct here, but this run does
not establish that it is faster than persistent TLS. The matched local path
remains faster in each row; this is not a test of a model too large for one node.

## Failure handling and memory

With the selected worker stopped, the native command rejects the request and
returns nonzero with no success rows. Observed process wall times are 8.227 ms
for TLS, 8.381 ms for persistent TLS and 3006.991 ms for QUIC. Each explicit
restart is followed by one numerically checked successful inference. These are
stopped-worker tests, not packet blackhole, adversarial peer or interruptible interruption
tests. They show bounded failure in this scenario, not identical failure paths.

The largest retained synthetic worker cgroup `memory.peak` snapshot is
69,185,536 bytes. This is a service-cgroup measurement, not whole-node RSS:
coordinator allocations, setup processes and page-cache charges outside the
worker cgroup are excluded. Worker services have a 4 GiB memory and 350% CPU
limit and a 20-minute maximum lifetime; these limits are not a fleet-wide
resource admission system.

## Real OLMoE recovery

The pinned `allenai/OLMoE-1B-7B-0924` revision
`6d84c48581ece794365f2b8e9cfb043c68ade9c5` uses actual selected weights,
BF16 source/F32 reference execution, all 16 decoder layers and 50,304 logits
per prediction. The fixed trace `[510,806,2181]` passes on both providers under
TLS, persistent TLS and QUIC: six successful pair checks, 12 accepted
predictions and 1,020 remote expert invocations. Of those invocations, 690 belong
to ordinary generation and 330 to deliberate rejected-append replays that verify
K/V rollback. No tolerance was changed for cloud execution. Maximum logit
absolute errors are 6.1750412e-5 and 2.5749207e-5 for the two predictions,
within the existing `1e-4 + 2e-4*abs(reference)` rule; generated token IDs match
exactly. [Native results and failure history](cloud-pilot-real-20261026.json).

| Transport | Provider 1 native check (s) | Provider 2 native check (s) |
|---|---:|---:|
| TLS, new connections | 17.812 | 17.944 |
| Persistent TLS | 17.483 | 17.606 |
| QUIC | 17.700 | 17.824 |

These times include fixture initialization and an intentionally failed/replayed
append, exclude remote-command service and prior peer catalog setup, and are **not** normal token
latency or a general tokens/second result. Remote-invocation totals range from
6.375 to 6.745 s nested within the checks, including remote loading/execution and
protocol work. They are not wire-only latency. Two pair checks per transport in
fixed order do not isolate a transport winner or establish a distributed speedup;
there is no matched full-local real-model timing in this pilot.

The coordinator retains odd selected experts; each provider has the even subset.
Each check uses one provider at a time, with sequential remote expert calls,
not the parallel/shared-session adapter or real cross-provider token sharding.
Only the fixed trace's selected files are stored, not an arbitrary-prompt full
checkpoint. Model fit beyond one node, heterogeneous desktop capacity, longer
context, multi-user cloud sessions and 20–30-node scaling remain unverified.

Each native coordinator report has 214 local decoded-cache misses, zero hits and
179 evictions, with an 840 MiB logical peak. Dense logical weight payload is
1,494,761,472 bytes; K/V payload is 524,288 bytes. These are payload accounting,
not RSS or whole-node peak. The largest captured real worker cgroup memory peak
is 452,190,208 bytes; the coordinator's OS-level peak is unmeasured. All real
node stores are on block storage after hash-verified downloads, with OS page-cache effects
uncontrolled. Decoded caches start empty, but this is not a controlled cold-SSD
benchmark. Cache budget and preparation costs deserve separate experiments
before prioritizing lower-level network changes.
For the accepted steps, measured local provider preparation spans 2.032–2.241 s,
versus 0.488–0.530 s for its local expert arithmetic. This is local preparation
(loading/hash verification/decoding), not a measured remote-side breakdown.

The new CI archive hashes to
`c3a62f4da1061e18dd73cc99f7eb121d203af125a79f13cf619d86675a75df850ffb`.
CI tested PR head `9ab18d9dfedbab06505e680492a5952be2a1dfde` via its exact merge
`f82a15666745d14e00c9aaf6858a2093fdd000c1`. All three Rust executables are
byte-identical to the earlier artifact; only the Python wrapper changed.

## Preparation and failure history

The first real TLS native process returned the expected `[510,806,2181]`
trajectory, 50,304 logits per step and 170 remote calls. The outer pilot job
incorrectly expected 115, counting 60+55 ordinary even-expert routes while
omitting another 55 from the deliberate rejected second-step append. The native
test replays that step to verify transactional K/V rollback. The wrapper failed,
retained the native JSON and triggered collection/deletion; this attempt is not
a complete real-transport pass. The corrected wrapper derives 60+2*55 from the
verified fixture instead of hardcoding either number, with regressions that
reject the missing-replay count and malformed routes. Numerical tolerances and
the native decoder are unchanged. The first stack was fully deleted before the
fresh recovery cohort was created. The failed attempt remains in the evidence;
it is not silently relabeled as a full pass.

The original CLI staging took 1,958.347 s for the 281 weight files and index.
The recovery's private SDK adapter reuses the committed object-storage copy/integrity guards:
82.621 s SDK process, 92.751 s outer invocation, 97.651 s full staging phase
including source hashing/credentials. These are nested boundaries. Both paths
use four workers and the same weights/index. Separate cohorts, client/OS/process
reuse and background load differ; this is an observed preparation improvement,
not an isolated causal speedup or faster numerical inference. The SDK helper is
a private experiment, with no shipped SDK CLI flag/default. The public CLI path
remains the functional reproduction route. See PERF-063/065 for raw samples and
method limits; productizing the persistent operator client is future work.

## Reproduction and remaining acceptance

Use the pilot runbook to prepare a fresh
private plan, preflight, launch, stage, run 20 iterations, stage the fixed real
weights, run `real`, collect, delete and verify deletion. The underlying native
measurements are in `apps/mesh-peer/src/benchmark.rs`; the orchestration and
worker commands are `cloud-pilot/campaign.py` and `node.py`.

Private raw remote-command service/native logs and exact resource identifiers remain in ignored
local storage. Published JSON uses an explicit numeric/metadata allowlist and
omits account IDs, addresses, peer IDs and local paths. The performance index
is the single index of results: see PERF-061 for transfer failures/preload.

Both exact stacks reached DELETE_COMPLETE with all resources deleted, zero
active owned instances and zero owned volumes. Fresh project-tag inventory also
returns zero active instances, volumes and VPCs in the test region. The separate
source bucket's 283 objects were removed, followed by bucket deletion and HEAD
404 verification. Two exact temporary role policies were removed after checking
their saved contents; pre-existing setup service roles remain. Recovery deletion
was verified at 1,217.020 s from its supervisor start, following collection at
989.662 s. This is observed orchestration time, not inference or billed compute.

Actual billing and credit application are not asserted. the provider's cost report's final
read still returns
DataUnavailableException. The conservative EUR 15 gross campaign envelope
remains in force independently of promotional credits.
