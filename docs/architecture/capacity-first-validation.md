# Capacity first: what distributed inference must demonstrate

The primary objective is to execute models beyond an individual participant's
practical capacity using explicitly contributed heterogeneous resources.
Beating feasible local execution is a separate optimization goal. Synthetic
tests measure mechanisms/costs, not complete frontier-model generation. Do not
assume every small or quantized language model is infeasible on an ordinary PC.

| Workload | Question | Baseline/outcome |
| --- | --- | --- |
| Fits one node | What overhead does distribution add; does parallelism help? | Identical model/input/precision, local vs distributed; retain regressions. |
| Exceeds RAM but fits local storage | Is distribution preferable to local SSD offloading? | Bounded local RAM/SSD baseline; exceeding RAM alone does not make local inference impossible. |
| Requires distributed resources under explicit limits | Can partial peers execute correctly when one admitted node cannot? | Capacity-enabled correctness first, then latency, throughput and availability. No fabricated latency for an unavailable baseline. |
| Real MoE Transformer | Does complete inference produce correct, useful output? | Actual weights, routing, attention, embeddings, normalization, KV cache and decoding; synthetic FFNs are insufficient. |

"Local is faster" is conditional on local execution being feasible and admitted.
Otherwise compare unavailable local execution against measured distributed
execution. Report the actual limiting resource: RAM/workspace/storage/backend
support and deliberately missing files are different causes. A partial directory
demonstrates placement dependency, not a physical memory limit.

## Next capacity experiment

1. Declare per-node RAM payload, total-process memory observation, storage, CPU
   and traffic constraints before the run. Cache payload is not a hard RSS cap;
   enforce or observe the claimed limit before claiming a capacity breakthrough.
2. Give peers disjoint or explicitly replicated experts. No participant silently
   retains all expert payloads. Small shared manifests/router metadata are
   distinct from a full model copy. Record unique bytes, replicas and residency.
3. Measure a bounded single-node RAM/SSD alternative or document why it really
   cannot run. Distributed RAM is not a shared address space, and its nominal
   total alone does not establish that the mesh is necessary.
4. Exercise varying input/routes, not only a fixed expert pair. Dispatch experts
   absent locally to peers; no hidden full-model fallback may satisfy the work.
5. Verify against an oracle produced separately with declared resources. An
   unconstrained development reference must not become a hidden inference peer
   or disappear from resource/time accounting while doing actual serving work.
6. Remove a required provider: bounded failure or an explicitly available replica.
   Test recovery and account for the capacity/memory cost of replication.
7. Measure cold/warm latency, throughput, failures and resource peaks. Report
   synthetic sparse steps as such; tokens/s requires real autoregressive output.

Existing complementary partial-store integration tests establish numerical
correctness with missing expert files. The latest test network benchmarks deliberately
gave both hosts matching complete SSD stores to compare identical work. They
do not demonstrate increased model capacity. No constrained complete real-model
capacity result has been produced yet.

Prioritize constrained partial placement/local-SSD comparison alongside fewer
authenticated metadata/expert round trips, then a small real MoE checkpoint and
verified complete model execution. A locally feasible small real model is a
validation step toward the target, not the final product objective. Scale to the
planned twenty-PC LAN after these foundations; label test network/LAN/loopback separately.

Capacity-enabled inference still needs usable response times. More peers may
make a model feasible yet slow, or improve independent-session throughput without
reducing one conversation's latency. Neither synthetic speedup nor nominal RAM
aggregation proves useful frontier-model generation or verified contribution.

Executed follow-up: [partial-capacity experiment](../benchmarks/partial-capacity.md)
now gives each host disjoint eight-expert files under a20MiB creation budget,
with3MiB decoded caches and128 varying inputs covering all16 experts. Outputs
match a separately completed/deleted full-store SSD oracle. Offline provider and
explicit restart are verified. This establishes declared-budget placement
dependency; full local SSD still runs, so physical/model capacity remains open.
