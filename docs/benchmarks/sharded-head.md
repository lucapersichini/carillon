# Row-sharded vocabulary head on the real resident pilot

2026-10-31, tenth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-099](performance-index.md). It measures stage 1 of [ADR 0066](../adr/0066-row-sharded-dense-projections.md):
the 206MB vocabulary head is split into four equal row ranges, each owner holds one, and the peer that runs the
session computes its own quarter while asking the other three in parallel (request `ProjectRows`, answered by the
existing `Output`). Until now that peer read the whole head from its own memory while the other three waited.
Machine-readable summary: [sharded-head-results.json](sharded-head-results.json); raw per-sample files stay in
ignored local storage.

## What was run

The same four non-interruptible `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` nodes (4 vCPU, 32GiB, Intel Xeon Platinum 8375C), original-BF16 OLMoE, BF16
dense weights, TLS persistent, pipelined expert requests, 32 greedy predictions, kit revision `bf16da9`. The only
difference between a setting and its control is where the head is computed.

| Setting | Coordinator / owner CPUs | Expert threads | Vocabulary head |
|---|---:|---:|---|
| H1 | 2 / 2 | 2 (default) | on the session peer (control) |
| H2 | 2 / 2 | 2 (default) | split over the four peers |
| H3 | 4 / 4 | 4 (laboratory override) | on the session peer (control) |
| H4 | 4 / 4 | 4 (laboratory override) | split over the four peers |

B (four nodes, 256 resident experts each) ran 24 rounds, six per setting, with the slots rotated so that every
setting meets every prompt twice. C1 (one 32GiB node, no owners, so the head cannot be split) ran the defaults at
two CPUs and four expert threads at four CPUs on two prompts. The harness rejected any result whose head mode,
request mode, threads or CPU quota differed from the request, and any owner that did not report exactly its
quarter of the rows (12,576 of 50,304, starting at `12,576 x shard`).

## Results

Wall time of the 32 predictions, initialization excluded. Steady rate uses steps 2-32. Outside dispatch is the
dense side of the session peer.

| B setting | Wall median (range) | Against its control | Tokens/s overall | Tokens/s steady | Outside dispatch ms/token | Dispatch ms/token | Head call ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| H1, 2/2 CPUs, head on the session peer | 3.402s (3.347-3.458) | - | 9.40 | 10.15 | 50.7 | 56.0 | - |
| H2, 2/2 CPUs, head split | 3.172s (3.052-3.306) | -6.8% | 10.09 | 11.08 | 43.7 | 55.3 | 4.71 |
| H3, 4/4 CPUs, 4 threads, head on the session peer | 3.053s (2.984-3.160) | - | 10.48 | 11.31 | 51.3 | 44.0 | - |
| H4, 4/4 CPUs, 4 threads, head split | 2.804s (2.770-2.942) | -8.2% | 11.41 | 12.25 | 43.9 | 43.9 | 3.16 |

| C1 setting | Wall median (range) | Tokens/s overall | Tokens/s steady |
|---|---:|---:|---:|
| 2 CPUs, defaults | 4.866s (4.850-4.882) | 6.58 | 7.42 |
| 4 CPUs, experts on 4 threads | 4.454s (4.389-4.520) | 7.19 | 8.02 |

## Reading

- **Splitting the head (H1 against H2, H3 against H4):** the wall time falls by 6.8% with two expert threads and by
  8.2% with four; the ranges of the six samples do not overlap in either pair. The whole gain is in the time outside
  expert dispatch, which falls by 7.0ms and 7.4ms per token (-13.8% and -14.4%); the expert dispatch is unchanged.
- **Against the model:** ADR 0066 estimated about 9ms from byte counts (12.3ms for the head on one peer, about 3ms
  split). The measurement is about three quarters of that. A split head call takes 3.16ms with four threads, as
  modelled, and 4.71ms with two threads; the head on the session peer therefore cost about 10.6ms to 11.7ms (the
  split call plus the saving), of which 3.2ms to 4.7ms remain.
- **The nodes of this launch were slower than those of PERF-098** (the control H1 took 3.402s against 2.908s for the
  same configuration there; the session peer's expert compute was 0.85ms per call against 0.69ms, and the third
  owner's 0.77ms against 0.62ms). Only comparisons inside one campaign are controlled; the gains above are relative
  to each setting's own control on the same nodes.
- **Single node (C1):** four CPUs and four expert threads against two CPUs and the defaults: -8.5% (n=2). It does not
  involve the head.

## Correctness and residency

- Tokens are identical across all 28 samples of each prompt (prompts 0 and 1: 10 samples; prompt 2: 8), for every
  setting and both topologies. The logit SHA-256 over the 32 steps is one value per prompt across all 28 samples and
  equal to PERF-098, so the logits assembled from four peers are bit-identical to those of the head on one peer.
- The independent F32 PyTorch reference matched 28/28 samples (896 predictions; 140 full-logit steps, maximum
  absolute error 1.14e-5; tolerance 1e-4 plus 2e-4 times the reference value).
- Zero new cache misses, evictions, loads, source reads, SHA-256 computations and decodes at every coordinator and
  owner, and zero transport failures.

## Limits

n=6 per setting on B and n=2 on C1; one hardware family; short prompts; TLS persistent only. A token now asks three
owners for 12,576 values each once (a 50KB reply) on the same connections as the experts; the gain depends on a
round trip of about 0.25ms, so on slower links it shrinks, and the owners' memory bandwidth is used by rows while the
experts are idle, not at the same time. The rows are not advertised: the layout is fixed by the pilot (ADR 0066).
The foreground slowdown on a busy desktop and the contribution limits (R5, R8) remain unmeasured. The stack lived
40.1 minutes, an upper bound of about USD 0.67 of compute from lifetime; the free-credits ceiling was checked before
launch (USD 132.32 remaining). Charges are unmeasured and billing is not final. Not an invoice.

## Reproduction

`resident-generate` and `resident-expert-peer` through the owned-cloud adapter (`controls`, `generate` and
`worker` with `cpus`, `owner_cpus`, the laboratory `expert_threads`, `prompts` and `round` up to 71). Owners receive
their quarter of the head rows in their shard, written by the adapter at conversion time. The private operator
script and raw captures are not published. A new paid run needs a fresh quote and a credits check.
