# BF16 dense weights on the real resident pilot

2026-10-30, sixth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md),
indexed as [PERF-095](performance-index.md). It measures the decision of
[ADR 0063](../adr/0063-bf16-dense-weights-in-the-resident-pilot.md): the attention projections and the
vocabulary head stay the original BF16 words instead of being widened to F32, so the dense pass of a token
streams half the bytes. Machine-readable summary: [dense-bf16-results.json](dense-bf16-results.json); raw
per-sample files stay in ignored local storage.

## What was run

The same four non-interruptible `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` nodes (4 vCPU, 32GiB, Intel Xeon Platinum 8375C), original-BF16
OLMoE, TLS persistent, 32 greedy predictions, kit revision `afacbad`. Nothing selects the thread count or
the weight format in the product behavior: the coordinating process runs the defaults inside a unit whose
CPU quota and affinity equal its allowance. One setting widens the dense weights to F32 through the
laboratory override, as the attribution control.

| Setting | Unit CPUs | Dense threads | Dense weights | Source |
|---|---:|---:|---|---|
| W1 | 1 | 1 | BF16 | default |
| W2 | 2 | 2 | BF16 | default |
| W3 | 2 | 2 | F32 | laboratory override, attribution only |
| W4 | 4 | 2 | BF16 | default (threads capped at two) |

B (four nodes, 256 resident experts each) ran 24 rounds, six per setting, with the slots rotated so that
every setting meets every prompt twice. C1 (one 32GiB node, all experts resident) ran W3 and W2 on two
prompts. The harness rejected any result whose reported dense threads, CPU quota or dense weight format
differed from the request.

## Results

Wall time of the 32 predictions, initialization excluded. Steady rate uses steps 2-32.

| B setting | Wall median (range) | Against W1 | Tokens/s overall | ms per token steady | Tokens/s steady | Outside dispatch ms/token | Dispatch ms/token |
|---|---:|---:|---:|---:|---:|---:|---:|
| W1, 1 CPU, BF16 | 6.250s (5.896-6.357) | - | 5.12 | 174.3 | 5.74 | 78.6 | 115.2 |
| W3, 2 CPUs, F32 | 5.385s (5.261-5.442) | -13.8% | 5.94 | 153.1 | 6.53 | 73.2 | 95.2 |
| W2, 2 CPUs, BF16 | 4.540s (4.398-4.696) | -27.4% | 7.05 | 128.6 | 7.78 | 49.1 | 92.2 |
| W4, 4 CPUs, BF16 | 4.614s (4.366-4.685) | -26.2% | 6.94 | 131.4 | 7.61 | 48.9 | 95.7 |

| C1 setting | Wall median (range) | Tokens/s overall | Tokens/s steady |
|---|---:|---:|---:|
| W3, 2 CPUs, F32 | 8.169s (8.050-8.287) | 3.92 | 4.39 |
| W2, 2 CPUs, BF16 | 7.257s (7.143-7.371) | 4.41 | 4.95 |

| Dense weights (B, medians) | F32 override | BF16 default | Change |
|---|---:|---:|---:|
| Dense bytes held | 1.776GiB | 1.084GiB | -39.0% |
| Dense initialization | 2536.6ms | 2058.3ms | -18.9% |
| Coordinator cgroup memory peak | 6.518GiB | 4.144GiB | -36.4% |

## Reading

- **Equal two-CPU allowance (W3 against W2):** BF16 weights cut the wall time by 15.7% (5.385s to
  4.540s); the ranges of the six samples do not overlap. Time outside expert dispatch falls by 32.9%
  (73.2ms to 49.1ms per token) and the steady rate rises from 6.53 to 7.78 tokens/s. Expert dispatch is
  unchanged within noise (95.2ms against 92.2ms), as it should be: experts are not touched by this change.
- **Against one CPU (W1):** the shipped defaults (W2) are 27.4% faster than one CPU with the same BF16
  weights. Four CPUs add nothing over two (W4 4.614s against W2 4.540s), as in PERF-094.
- **Where the token goes now:** outside dispatch is 49.1ms of about 142ms per token; expert dispatch across
  the three owners is about two thirds. The next dense gain is small compared with the dispatch share.
- **Single node (C1):** -11.2% (n=2). Its memory peak is dominated by the resident experts and file cache
  (21.1 and 22.1GiB), so no memory conclusion is drawn from C1.
- **Memory:** the dense weights are 39% smaller and the coordinator's cgroup peak (which includes load
  transients) falls by 2.37GiB, more than the weight difference alone; the cause is not attributed.
- **Launch-to-launch variation:** W3 runs the same F32 path as PERF-094 S2 (it reproduces that campaign's
  logit hashes exactly, below) yet took 5.385s here against 4.754s there. One owner of this launch was slow:
  owner 3 computed 1.61ms per expert call against 1.13ms for the other two (campaigns 3-5 stayed between 1.03 and
  1.24ms), and a layer waits for its slowest lane. That lengthens the expert dispatch of every setting alike, so
  the same absolute saving from BF16 weights is a smaller share of a longer wall time. Only comparisons inside this
  campaign (same nodes, rotated slots) are controlled. Do not subtract figures across campaigns. See
  [PERF-096](expert-threads.md).

## Correctness and residency

- Tokens are identical across all samples of each prompt (prompts 0 and 1: 10 samples; prompt 2: 8), for
  both weight formats and both topologies.
- The logit SHA-256 over the 32 steps is one value per prompt within each weight format and differs between
  formats: BF16 arithmetic uses the same weight values with a different accumulation order, so it is not
  bit-identical to the F32 path, as ADR 0063 states. Every BF16 sample is bit-identical to every other
  BF16 sample at any CPU allowance and thread count.
- The F32 override reproduces the logit hashes of PERF-094 for all three prompts, so the refactor left
  the F32 path unchanged.
- The independent F32 PyTorch reference matched 28/28 samples (896 predictions; 140 full-logit steps; the
  other steps token-checked). Maximum absolute error: BF16 1.14e-5 (20 samples, 100 full-logit steps), F32
  1.38e-5 (8 samples, 40 steps); tolerance 1e-4 plus 2e-4 times the reference value.
- Zero new cache misses, evictions, loads, source reads, SHA-256 computations and decodes at every
  coordinator and owner, and zero transport failures.

## Limits

n=6 per setting on B and n=2 on C1; one hardware family; short prompts; TLS only. BF16 dense weights cover
the attention projections and the vocabulary head; the router and the embedding table (0.38GiB) stay F32,
and only the owned-cloud `resident-generate` example loads BF16 weights (the product CLI is synthetic).
The remaining 49ms per token outside dispatch is not profiled by phase; the foreground slowdown on a busy
desktop and ordinary-PC CPU limits remain unmeasured (R5, R8). Experts are still single-threaded per call.
The stack lived 36.7 minutes, an upper bound of about USD 0.62 of compute from lifetime; the free-credits
ceiling was checked before launch (USD 135.30 remaining). Charges are unmeasured and billing is not final.
Not an invoice.

## Reproduction

`resident-generate` through the owned-cloud adapter (`controls` and `generate` with `cpus`, the laboratory
`dense_f32` flag, `prompts` and `round` up to 71). The private operator script and raw captures are not
published. A new paid run needs a fresh quote and a credits check.
