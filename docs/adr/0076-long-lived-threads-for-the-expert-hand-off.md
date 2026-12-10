# ADR 0076: the experts of a layer are handed to the owners with long-lived threads

Date: 2026-11-01. Status: accepted after the measurement in [PERF-113](../benchmarks/expert-handoff.md) (one user +4.6%, identical
logits, more than the estimate below). Builds on
[ADR 0075](0075-query-key-value-rows-on-the-owners.md) and the finding of [PERF-112](../benchmarks/attention-rows.md).

## Why

For every layer of a decode step the session peer of the mesh hands the experts the router chose to the four owners at once: it starts
three threads (lanes 1 to 3), runs lane 0 itself and joins them. A token has 16 layers, so 48 threads are started and joined per
token. PERF-112 compared the same hand-off for the query, key and value rows with threads started for every call and with three
long-lived threads: **0.093ms per layer, 1.4ms per token, 3.6% of the speed**. The expert hand-off is the same pattern, and it is the
biggest part of a token (23.2ms of 41.8ms).

## What

The same long-lived threads for the experts. A `Fan` (three threads, one for each of lanes 1 to 3, started once for the generation and
ended when it is over) runs the lane's share of a layer for the jobs it is handed; the calling thread runs lane 0 and, for a layer
whose experts all belong to one lane, the lane itself. `dispatch::execute_fanned` gives the outputs, their order, the checks and the
statistics of `dispatch::execute`; every job that went out is collected before a failure is returned, so that no answer is left for a
later call. The query, key and value fan of ADR 0075 is the same `Fan`. A laboratory switch (`MESH_LAB_EXPERT_SPAWN`) starts the
threads for every layer as before, for attribution. Nothing the owners compute or send changes, so the logits are the same.

## Expected gain, honestly

About 1.4ms per token if starting threads costs as much here as it did for the rows (the expert hand-off carries a larger input and
waits for longer, so the cost may differ), which is 3.4% of the 41.8ms: 23.9 to about 24.7 tokens per second. This is an estimate
from one measurement; the cloud decides.

## How it is tested

Unit: the fanned dispatch equals the threaded one on sets of experts that use one to four lanes (outputs, order, statistics); a lane
that fails or answers with the wrong number of outputs, and a job that cannot be handed over, fail the layer after every job that
went out was collected; the checks of `execute` refuse the same bad requests before any lane is asked. Cloud: the mesh of PERF-108
to PERF-112 (four `4 vCPU / 32 GiB (AMD EPYC 9R14)`), one user, the two settings on the same nodes one after the other, the order alternating, logits
compared; two and four users once for a first look.

## Measured

[PERF-113](../benchmarks/expert-handoff.md), four `4 vCPU / 32 GiB (AMD EPYC 9R14)`, the two settings on the same nodes one after the other: one user
23.83 tokens per second with threads started for every layer, 24.85 with long-lived threads (+4.6%, 1.042-1.051 in all six pairs,
42.0 to 40.2ms per token), all logits identical. The hand-off saves 1.85ms per token, 1.75ms of it in the dispatch (0.109ms per layer),
more than the 1.4ms estimated. With two and four users (one repetition each) +2.5% and +2.6%.

## Decision

Accepted as the behavior of the session peer of the mesh (`resident-user`): the experts of a layer are handed to the owners with
long-lived threads. The laboratory control `MESH_LAB_EXPERT_SPAWN` keeps the threads-per-layer way for attribution. The other examples
are unchanged.
