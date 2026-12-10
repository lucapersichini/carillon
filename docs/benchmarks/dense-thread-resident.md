# Dense thread budget on the real resident pilot

2026-10-30, fourth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md),
indexed as [PERF-093](performance-index.md). Option and decision:
[ADR 0061](../adr/0061-opt-in-dense-projection-thread-budget.md); local synthetic baseline:
[PERF-092](dense-thread-scaling.md). Machine-readable summary:
[dense-thread-resident-results.json](dense-thread-resident-results.json); raw per-sample
files stay in ignored local storage.

## What was run

The same four non-interruptible `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` nodes (4 vCPU, 32GiB, Intel Xeon Platinum 8375C) and original-BF16
OLMoE as [PERF-091](resident-cloud-long-decode.md): Auto expert policy, TLS persistent, 32 greedy
predictions per sample. Only the dense thread budget of the coordinating process changes (1, 2, 4); its
unit gets exactly that many CPUs (`CPUQuota` and affinity), owners keep one CPU.

| Case | Execution | Samples per setting |
|---|---|---:|
| C1 | one node, all 1024 experts resident, 32GiB | 2 (prompts 0 and 1) |
| B | four nodes, 256 resident experts each, coordinator also owns a shard | 6 (three prompts, two each) |

B ran 18 rounds with the three settings rotating through the timing slots, so every setting meets every
prompt twice and no setting owns a fixed position in time.

## Results

Wall time of the 32 predictions, initialization and preload excluded. Steady rate uses steps 2-32.

| Case, dense threads | Wall median (range) | Against 1 thread | Tokens/s overall | ms per token steady | Tokens/s steady |
|---|---:|---:|---:|---:|---:|
| B, 1 | 7.039s (6.925-7.108) | - | 4.55 | 202.4 | 4.94 |
| B, 2 | 4.862s (4.825-4.963) | -30.9% | 6.58 | 138.2 | 7.23 |
| B, 4 | 4.805s (4.752-4.877) | -31.7% | 6.66 | 136.1 | 7.35 |
| C1, 1 | 9.062s (8.824-9.300) | - | 3.53 | 258.5 | 3.87 |
| C1, 2 | 7.556s (7.399-7.712) | -16.6% | 4.24 | 210.7 | 4.75 |
| C1, 4 | 7.417s (7.343-7.492) | -18.2% | 4.31 | 206.6 | 4.84 |

Where a token goes in B (median, per token including the first step): outside expert dispatch
118.7ms with one thread, 69.8ms with two (-41%), 68.1ms with four; inside expert dispatch 101.2ms,
82.1ms, 82.1ms. The first step (prompt of five tokens) falls from 705ms to 558ms. The ranges of the
settings do not overlap between one thread and two; two against four is within noise.

## Correctness and residency

- Tokens and the SHA-256 of the logits at all 32 steps are identical across every sample of a prompt,
  across the three thread settings and across C1 and B (prompt 0: 9 samples, prompt 1: 9, prompt 2: 6).
  This confirms in the real model that the row split changes no bit.
- The independent F32 PyTorch reference matched 24/24 samples (768 predictions; 120 full-logit steps,
  maximum absolute error 1.38e-5; the other steps token-checked).
- Zero new cache misses, evictions, loads, source reads, SHA-256 computations and decodes at every
  coordinator and owner, and zero transport failures. Every unit reported its enforced CPU quota.

## Reading and limits

- Two dense threads are enough: the second thread captures nearly all of the gain and four add 1-2%.
- The gain is larger than the local synthetic result (-20% of the dense pass) because the dense slice is
  larger on these server cores. The part of the dispatch time that also fell (101ms to 82ms) is not
  explained by the projection split alone; a plausible, untested cause is that the coordinator's four lane
  threads no longer compete for a single CPU. A phase profile would separate the two.
- The comparison is not equal-CPU: the coordinator gets 2 CPUs against 1 in the baseline, and the cluster
  has three further owners. A single node with the same extra CPU (C1, 2 threads) gains 17%, not 31%.
- n=2 on C1; one hardware family; short prompts; TLS only; no failure recovery or contention with a user's
  desktop work. This is the evidence for [ADR 0062](../adr/0062-default-dense-projection-threads.md), which makes
  up to two dense threads the default; contribution limits for ordinary PCs are not implemented and the
  foreground slowdown on a busy desktop is unmeasured.
- The stack lived 35.5 minutes, an upper bound of about USD 0.60 of compute from lifetime. Charges are
  unmeasured and billing is not final. Not an invoice.

## Reproduction

`resident-generate` with `MESH_RESIDENT_DENSE_THREADS` (1..4) through the owned-cloud adapter
(`controls` and `generate` with `dense_threads`, `prompts` and `round` up to 23). The private operator
script and raw captures are not published. A new paid run needs a fresh quote and a credits check.
