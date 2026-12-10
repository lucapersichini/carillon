# PERF-086: real OLMoE expert-cache budget sweep

Status: numerical cloud checks completed and all resources deleted. The usable
capacity comparison is **inconclusive above 64 resident experts**: the measured
catalog had a hidden count bound. Corrected code is locally tested; performance
with that correction has not been measured on a real checkpoint in this campaign.

Same original-BF16 checkpoint and mathematical controls as
[PERF-085](real-auto-generation.md), with user cache budgets 420, 1536 and
4096 MiB. All native processes use one CPU; attention/head are faer in both
performance modes. Default cache remains 420 MiB in the experimental driver;
larger allocations require an explicit local-only override. This experiment
does not automatically increase contribution limits on other computers.

```sh
cloud-generate ROOT PROMPT 4 local UNUSED UNUSED --cloud-lab --cpu-backend auto --expert-cache-mib 4096
```

Build with mesh-peer `faer-cpu`. The existing cloud environment/bootstrap guard
remains mandatory; no real weights execute on the developer PC. Parser accepts
64–4096 MiB, one override, with checked byte conversion. Missing, malformed,
duplicate and remote-dispatch overrides fail before model I/O. Profiling can
be combined with it. Reported `cache_budget_bytes` is the actual configured
budget. Source, dense weights, workspace, allocator and OS cache are separate.

## Frozen work

One previously verified prompt, four generated tokens. Three native reference
controls, one per budget. Two rounds of faer/Auto at each budget: 12 primary
measurements. Reverse budget traversal and backend order in round two. Six
separate profiled measurements (faer/Auto per budget). Total: 21 generations;
profiling clocks do not enter headline performance comparisons.

Every process starts a fresh user cache. OS page-cache state is uncontrolled.
This tests within-generation weight reuse, not persistent warm reuse across
requests. Initial prediction includes prefill; later prediction clocks are
reported separately. Four tokens do not establish sustained throughput.

Each budget's pair uses equal RAM limits and the same native reference work.
Require matching catalog ID, prompt, thread count, routes and greedy IDs; all
logits use unchanged real-checkpoint tolerances. Independent original-shard
PyTorch verifies every saved sample, with gold reused for the same prompt.
Retain original failures and partial evidence. Do not infer success from setup
or a partial reference check. Both representations must respect the requested
cache budget; whole-process RSS is also recorded.

## Reproduction and limits

The lab program is
`cache_sweep.py`, packaged
in the existing owned cloud runtime with the static driver and pinned source/
oracle helpers. It provisions nothing. The operator enforces the cumulative
budget, lease and teardown; remote-command service timeout is at most 1200 seconds. No new model
upload from the PC. Python remains a laboratory/oracle dependency.

Next decisions depend on measurements: trade larger resident payload against
load/hash/import reductions, then evaluate verified immutable storage reuse and
mapping. Changing RAM budgets does not eliminate first-use integrity checks.
No multicore, multi-user, transport or distributed speedup is claimed here.

## Observed result and effective cache capacity

Same original OLMoE, Linux 4 vCPU / 32 GiB (Intel Xeon Platinum 8375C) configuration (4 vCPU/32 GiB), native one
CPU, Xeon Platinum 8375C. All 21 generations/84 predictions/4,225,536 logit
comparisons pass independent handwritten PyTorch verification, unchanged
1e-4 absolute+2e-4 relative tolerance and exact greedy IDs. Maximum absolute
error 3.3855438232421875e-5. One four-step gold run is reused, not 84 independent
gold generations. All native pair checks pass. Measured source: `c898ee5`.

Medians of two unprofiled samples per performance cell, four tokens including
prefill, excluding initialization:

| Configured MiB | Faer resident MiB | Auto resident MiB | Faer wall s | Auto wall s |
|---:|---:|---:|---:|---:|
| 420 | 408 | 420 | 29.818 | 21.331 |
| 1536 | 1536 | 768 | 28.891 | 21.111 |
| 4096 | 1536 | 768 | 28.691 | 20.831 |

`RealCatalog::open` in the measured binary constructs `ExpertCache` with 64
entries. At 24 MiB/F32 expert this caps payload at 1536 MiB; at 12 MiB/BF16,
at 768 MiB. Both larger settings saturate the same count. Auto has 211 hits/
813 misses at all three budgets on this prompt. This does not establish that
a usable 4 GiB cache cannot help. Small timing changes under the same effective
residency cannot be attributed to additional requested RAM.

RSS plateaus too: Auto approximately 2.69 million KiB and faer 3.48 million KiB
at both larger settings. The prompt activates 515 distinct experts, sufficient
to expose the bound. Equal configured byte ceilings do not guarantee residency.

## Correction and remaining validation

Catalog count now derives from registered descriptors and compiled storage
representations, capped by the existing 1024-entry metadata safety limit.
Byte-budget admission/eviction remains enforced. The correction applies
automatically within the caller's existing RAM allowance. No integrity check,
kernel precision or user contribution limit is relaxed. `cache_entry_limit()`
and a driver result field expose the independent bound.

A synthetic 70-expert regression reproduces 140 loads instead of 70 across two
traversals. After correction it gets 70 loads/70 hits/no eviction; a smaller
byte-budget case still evicts and respects its ceiling. The updated campaign
helper rejects a count bound that defeats requested byte capacity. These are
local correctness/admission checks, not a measured real-model speedup after fix.
No additional paid campaign was started after this discovery.

[Reduced evidence](real-cache-sweep-results.json) retains all 21 samples, real
residency, profiler data, vector digests and the explicit unachieved capacity
objective. [Independent checks](real-cache-sweep-independent.json) retain every
comparison. Full native JSONs remain private. The measured helper is the version
at `c898ee5`; current helper adds count-admission validation. New real-model
measurements with the corrected cache remain required.

## Operational costs and cleanup

All stack resources, owned instances/volumes and temporary role were deleted;
verification finished at 2026-10-29 20:45:49 UTC. Node lifetime bound 1250.474 s;
operator teardown approximately 286 s. Cloud receive/oracle setup 88.568 s,
conversion 97.476 s, job wall 838.907 s. These clocks nest; do not add them as
independent totals. The initial expired-login gate created no resources.

Prospective cumulative stress estimate EUR14.84 under the EUR15 gate, without
future credit deduction. Prior completed-generation serverless function cost was reconciled
from 21 invocations/308387.12 ms plus cold-init/request margins. This is a
planning envelope, not a bill. Last estimated posted usage USD3.7252674497 is
offset by credits -3.7252674496; new charges are not confirmed fully posted.
