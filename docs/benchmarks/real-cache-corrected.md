# Corrected catalog cache RAM sweep (PERF-086, 2026-10-30)

Status: numerical checks and requested effective capacity checks passed;
all temporary stack resources and execution role deleted. Measured source
`d338193`, static Linux binary SHA256 recorded in
[reduced results](real-cache-corrected-results.json). This follow-up preserves
the [earlier capacity-limited trial](real-cache-sweep.md).

## Protocol and results

One Linux 4 vCPU / 32 GiB (Intel Xeon Platinum 8375C), 4 vCPU/32 GiB, CPU Intel(R) Xeon(R) Platinum 8375C CPU @ 2.90GHz.
Native process pinned to one logical CPU, one kernel thread, full original
BF16 OLMoE-1B-7B-0924, 1024 experts. Same five-token prompt and four generated
tokens as before; fresh application cache per process, OS page cache uncontrolled.
Three reference controls, twelve unprofiled faer/Auto runs (two per cell,
reversed budget/backend order), six separate profiled runs. Exclude initialization;
include first-prediction prefill in four-token wall. No sustained decode claim.

| Configured MiB | Faer resident MiB | Auto resident MiB | Faer median s | Auto median s | Auto hits / misses |
|---:|---:|---:|---:|---:|---:|
| 420 | 408 | 420 | 27.634 | 20.636 | 211 / 813 |
| 1536 | 1536 | 1536 | 27.012 | 18.972 | 284 / 740 |
| 4096 | 4080 | 4092 | 23.694 | 16.000 | 410 / 614 |

`cache_entry_limit` is 1024 in every sample. Each measured
payload peak reaches floor(byte budget / expert payload) experts and stays
within the configured byte ceiling. F32 experts are 24 MiB and original BF16
experts 12 MiB; count admission no longer imposes the old 64-expert limit.
These are weight-payload budgets; process RSS additionally includes dense weights,
allocators and other state, as recorded separately. Auto peak RSS rises from
approximately 2.23 GiB at 420 MiB to 5.82 GiB at 4096 MiB; this is an explicit
resource tradeoff, not a free speedup or a larger default contribution limit.

## Profiled bottleneck

Separate Auto profiling samples (seconds; cache access includes its read/hash/
decode subphases, so do not sum nested columns):

| Budget MiB | Cache access inclusive s | Source read s | SHA256 s | Decode s | Expert compute s |
|---:|---:|---:|---:|---:|---:|
| 420 | 19.1782 | 4.3131 | 7.6894 | 6.6572 | 1.1865 |
| 1536 | 17.4519 | 3.8879 | 6.9980 | 6.0559 | 1.1420 |
| 4096 | 14.5342 | 3.3029 | 5.8149 | 5.0004 | 1.1416 |

The remaining measured cost is dominated by cache access and repeated weight
handling, rather than expert arithmetic in this workload. Larger RAM reduces
misses (813 to 614, about 24.5%) and four-token median wall (20.636 to 16.000s,
about 22.5%). These are within-cohort observations, not a universal estimate.
Future candidate: verified immutable weight-buffer/mapping reuse to reduce
repeated reads/verification/decode. Integrity checks must be preserved; no such
optimization or additional paid campaign is implemented by this report.

## Numerical checks and limits

All 21 generations / 84 predictions pass native comparisons and the independent
handwritten PyTorch2.5.1+cpu full-prefix reference, from pinned original BF16
shards: 4,225,536 logit comparisons, unchanged abs1e-4+rel2e-4 tolerance,
exact greedy IDs. Native routing traces also match between backends.
Maximum absolute error 3.3855438232421875e-05.
One unique four-step gold is reused across samples, not 84 independent gold
runs. This is not the official Transformers implementation. The four-thread
gold timing is not a comparable speed baseline for one-thread native execution.
[All independent checks](real-cache-corrected-independent.json) retain reuse.

Small sample (one prompt, four output tokens, n=2 per primary cell), no confidence
interval or controlled OS cold cache. Compare RAM settings within this cohort;
historical before-fix timings are a different cloud cohort. No general speedup
against a fully optimized CPU engine, no multi-node scaling or network result.
Default contribution RAM remains unchanged: the count fix applies automatically
within the explicitly supplied budget. More RAM must be requested explicitly.

## Costs and cleanup

User authorized a global cumulative EUR50 usage limit, including credit-funded
usage. Previous EUR15 gate was preserved until this authorization. Fresh launch
quote reserved USD3.37 for this campaign;
cumulative stress envelope EUR15.19, no deduction for
credits, 25% tax stress and 3% FX margin. This is not an invoice. Posted billing
and credits are incomplete and recorded separately in reduced evidence.

Cloud receive/reference install 87.715s;
conversion 97.705s; job 779.332s;
teardown 198.398s. Job includes receive/install and conversion; teardown is
separate. Do not sum nested work.
Cleanup verified 2026-10-30T07:06:08.366142+00:00: zero owned instances/volumes, all stack
components and temporary role deleted, supervisor terminated. Real weights
were downloaded directly inside cloud; none on developer PC. No further campaign
started as part of this result.
