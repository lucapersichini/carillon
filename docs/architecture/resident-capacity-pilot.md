# Next pilot: complete distributed expert residency

Priority after PERF-087: validate capacity and resident distributed execution,
before further isolated single-node tuning. The product objective is a model
whose weights fit the admitted mesh RAM while exceeding one participant's
admitted RAM. A pool is explicit placement and remote execution, not a shared
address space. Existing local SSD measurements are one baseline for this goal.

## Four universal peers

Use four dedicated cloud nodes for real weights, preserving the existing
cloud-only model policy and cumulative EUR50 usage gate. Recent cloud resources
were deleted; they must not be described as four currently running machines.
The saved local Windows lab manifest lists two guests, not four, and is not
evidence of their current live state. No new resources are provisioned by this
document. Refresh authentication, prices, quota and cumulative cost first.

OLMoE has 1024 converted expert payloads of12MiB in original BF16:12GiB unique
expert payload, plus about1.78GiB widened dense weights at the coordinator,
router/metadata, KV cache, scratch and process overhead. Disk checkpoint size
13.8GB is not the same as decoded process RAM. Place256 experts per peer,
3GiB expert payload each, disjoint ownership, including the coordinating peer.
The coordinator is an execution role and also contributes experts.

Declare an8GiB process/cgroup memory limit per admitted node, subject to a local
synthetic admission check before using real weights. The total unique expert
payload fits four nodes but cannot reside on one8GiB node with the dense model.
This is a deliberately constrained capacity experiment, not proof that OLMoE
cannot fit a larger ordinary computer. Record total RSS/cgroup peaks and source
scratch separately from the3GiB decoded expert allowance. Stage conversion and
the independent oracle outside the inference limit with their resources stated.

## Comparisons

| Case | Execution | What it establishes |
|---|---|---|
| A | One admitted8GiB node, bounded expert cache, local SSD reloads | Feasible offloading baseline under the individual limit. |
| B | Four admitted8GiB peers, all owned experts preloaded and resident | Capacity benefit and latency/throughput relative to A. |
| C | One unconstrained32GiB reference node with all weights resident | Network/parallel-expert overhead when local RAM is available. |

Use identical weights, precision, kernels, prompts and generated-token work.
Record actual native worker count/CPU affinity: four peers using one CPU each
have more aggregate CPU than a one-CPU local baseline. Cases A/C alone do not
isolate the benefit of parallel compute; no general speedup versus an optimized
local machine with equal aggregate CPU without a further matched CPU control.
Case C must not silently serve B or escape its resource accounting.

Preload all256 owned experts on every peer, not just experts activated by a
single prompt. Authenticate and validate weights during separately timed
initialization. During measured generation require no expert cache misses,
evictions, source reads, SHA reloads or decodes at any peer. Do not disable
integrity checks to obtain these zeros: use the verified resident snapshots.
Keep the kernel/representation fixed so new cache entries cannot displace the
preloaded set. Peer inventory must reject unowned experts; no local fallback or
full checkpoint copy may satisfy missing remote experts during B.

Measure preload/startup, first-token latency, decode separately, network/queue/
expert execution, memory and failure recovery. Start with correctness samples,
then extend beyond the current four-token cloud cap for a bounded32-token warm
decode test; resource/JSON/logit limits must be revised before raising that cap.
Use multiple prompts, repeated samples and an independent original-weight
reference. Report failure if a required peer disappears; replicas are a separate
experiment with their extra RAM counted. TLS persistent and QUIC comparisons
come after equal resident placement works.

## Implementation and remaining paid-run gates

The legacy `cloud-generate` optimized parser remains local-only. New policy-aware
peer constructors, complete residency admission and a four-lane laboratory path
are implemented and covered by [authored four-process checks](../benchmarks/resident-peer-local.md).
Legacy constructors retain their reference behavior. The owned-cloud job adapter
provides constrained controls and per-peer preload/cache snapshots. Cloud
cgroup enforcement and a real-model campaign were verified live in attempt 2
(below); each further paid run is a new gate.

1. Implemented: propagate the same explicit Auto/BF16 or fixed F32 policy through the real
   peer adapter without changing model identity or activation wire dtype.
2. Implemented: add bounded preload/residency admission for an entire owned shard and expose
   per-peer load/cache counters; reject insufficient budget before serving.
3. Implemented: extend the bounded laboratory dispatcher to three remote shards plus the
   coordinator's shard; validate ownership, trust and complete nonoverlapping
   coverage. Keep all nodes on the same universal-peer runtime.
4. Synthetic four-process correctness and disconnected-owner failure passed on
   Windows/Linux. Completed for the real run: cloud cgroup limits verified,
   owned-resource supervisor with verified teardown, global budget refreshed.
   Real weights stay off the developer PC.

Attempt 1 of the cloud pilot (2026-10-30) failed during shard staging because
peers could not write archives under `assets/`; no case A, B or C was measured
([PERF-089](../benchmarks/performance-index.md)). Staging now uses
`weights/converted/` and is part of the storage admission.

Attempt 2 completed all three cases on real OLMoE with enforced 8GiB/no-swap/
one-CPU units, identical logits, an independent-reference pass and zero
expert loads, evictions, source reads, SHA-256 or decodes at all four peers
during measured generation. The model does not fit one such unit but ran from
RAM across four. See the [report](../benchmarks/resident-cloud-pilot.md) and
[PERF-090](../benchmarks/performance-index.md) for numbers and limits: four-CPU
aggregate versus one, n=1 per cell, four predictions, no cold-device or
failure-recovery claim. Further runs are new paid campaigns with a fresh quote
and cumulative budget check.

The public evidence must distinguish existing optimized local measurements,
older distributed-reference measurements, and this pilot's single-sample
four-prediction results.
After this validation, choose a larger licensed MoE for which the actual model
capacity demands the mesh; do not start a70GB download as a substitute for
proving correct residency and scheduling on the smaller checkpoint.
