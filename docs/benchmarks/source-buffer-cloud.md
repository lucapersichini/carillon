# Real OLMoE source-allocation comparison (PERF-087)

Status: 16 native generations /64 predictions, independent numerical checks and
cleanup verified. Source `637da03`. Both measured primary medians improve; source reuse remains enabled by default within its explicit scratch-memory scope.
[Implementation and local experiments](source-buffer-reuse.md),
[reduced evidence](source-buffer-cloud-results.json),
[independent checks](source-buffer-independent.json).

## Matched protocol

Full original OLMoE-1B-7B-0924, pinned revision and 1024 experts; no changed weights,
routing or numerical kernels. Linux 4 vCPU / 32 GiB (Intel Xeon Platinum 8375C), 4 vCPU / 32 GiB,
CPU Intel(R) Xeon(R) Platinum 8375C CPU @ 2.90GHz; native pinned one logical CPU,
Rust 1.98.1, faer 0.24.4, Python 3.9.25, original
BF16 Auto experts and faer dense components.
Same five-token prompt, four generated tokens. Only source-allocation reuse
changes between paired runs. Three primary rounds per 420 / 4096 MiB configuration,
budget/backend order reversed; four separate profiled runs. New process and fresh
application cache per sample; initial source allocation is included in inference
wall, dense initialization excluded. OS page-cache state is uncontrolled.
The fresh control uses the same exact-length/EOF reader and discards its source
allocation. This isolates reuse within the new reader; it is not a direct timing
comparison of the entire patch against the older read-to-end implementation.
Do not combine gains with different historical cloud cohorts.

| Cache MiB | Fresh source median s | Reused source median s | Less wall | Identical hits / misses |
|---:|---:|---:|---:|---:|
| 420 | 22.354 | 19.030 | 14.9% | 211 / 813 |
| 4096 | 17.681 | 14.877 | 15.9% | 410 / 614 |

Decoded cache metrics match between paired policies, as do routes, prompt and
outputs. The extra retained source allocation is separate from decoded weights,
limited by the catalog's source allowance; exact capacities and peak RSS appear
in reduced evidence. Reused source capacity is 12,583,280 bytes (about 12 MiB)
per catalog in all samples. Every miss rereads and verifies SHA256, including reuse.
No extra decoded experts or weaker integrity policy explain the comparison.
Storage was 64 GiB block storage gp3; OS cache remained uncontrolled.

## Separate profiled samples

Seconds; cache access includes source read/hash/decode, so nested columns must
not be summed with it. Source read includes allocation/zero initialization.

| Cache MiB | Policy | Source read | SHA256 | Decode | Cache access inclusive | Expert compute |
|---:|---|---:|---:|---:|---:|---:|
| 420 | fresh | 5.365 | 7.724 | 6.215 | 19.840 | 1.317 |
| 420 | reuse | 2.435 | 7.690 | 6.205 | 16.598 | 1.268 |
| 4096 | fresh | 4.071 | 5.839 | 4.678 | 14.948 | 1.314 |
| 4096 | reuse | 1.840 | 5.825 | 4.727 | 12.500 | 1.309 |

## Correctness and limitations

Eight pairs of native generations (16 runs, including profiles) preserve 32 prediction-vector
pairs bit-for-bit after F32 serialization. All 64 predictions /3,219,456 logits
also pass independent handwritten PyTorch 2.5.1+cpu comparison from original BF16
shards, unchanged abs1e-4+rel2e-4 tolerance and exact greedy IDs. Max absolute error
9.298324584960938e-06. One unique four-step gold reused across modes;
not 64 independent gold generations and not official Transformers. Gold uses four
threads and full-prefix recomputation; its time is not an optimized native speed
baseline.

One prompt, four output tokens, n=3 per primary cell, uncontrolled OS page cache
and no confidence interval: no general throughput, multi-user or distributed
scaling claim. First prediction includes prefill; later observer clocks exclude
some JSON collection work. Do not call these sustained token/s measurements.
Same decoded RAM limits, with separately retained source scratch; no default
contribution-RAM increase. Pure Rust SHA256 remains; ring was not adopted.

## Operational history and costs

The [first attempt](source-buffer-cloud-auth-gate.json) failed on authentication
before staging/inference; its [cleanup](source-buffer-cloud-recovery.json) was
verified. The [second attempt](source-buffer-partial-results.json) produced two
independently verified samples but failed on Python 3.9 zip keyword compatibility.
Both were cleaned before this final isolated retry, and their costs/lifetimes
remain included. The comparator fix retained explicit equal-length checks and
was reproduced/tested offline with legacy zip behavior; Rust runtime/binary and
numerical checks were unchanged. This final report preserves all earlier failures. Current launch prospective cumulative envelope
EUR16.35 under the global EUR50 authorization,
including credit-funded usage and without deduction of future credits; not an
invoice. Posted usage/credits remain incomplete in supporting JSON.

Receive/install 89.124s,
conversion 97.917s, job 555.868s;
job contains receive/conversion. Teardown separate 212.007s. Final verification
2026-10-30T11:17:28.567622+00:00: all stack components, zero owned instances/volumes and
externally created temporary role deleted. Supervisor exited and temporary
keep-awake guard released. Real weights downloaded within cloud only. No additional
campaign/retry launched after this result.
