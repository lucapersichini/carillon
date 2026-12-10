# Resident pilot: equal-CPU colocated control and 32-prediction decode

2026-10-30, third campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md),
indexed as [PERF-091](performance-index.md). It follows the four-prediction
[capacity result](resident-cloud-pilot.md) (PERF-090). Machine-readable summary:
[resident-cloud-long-decode-results.json](resident-cloud-long-decode-results.json); raw
per-sample files stay in ignored local storage.

## What was run

The same four non-interruptible `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` nodes (4 vCPU, 32GiB, Intel Xeon Platinum 8375C),
original BF16 OLMoE, Auto expert policy, one numerical thread per process, 32 greedy
predictions per sample, three prompts of five tokens, two repeats, TLS persistent and
QUIC in alternating order.

| Case | Execution | Limits | Samples |
|---|---|---|---:|
| C1 | one node, all 1024 experts resident | 32GiB, no swap, 1 CPU | 3 |
| L4 | the four-peer software and sharding on ONE node, one process per CPU, over the node's private address (no physical network) | 4 x (8GiB, no swap, 1 CPU) | 6 per transport |
| B | four nodes, 256 resident experts each | 4 x (8GiB, no swap, 1 CPU) | 6 per transport |

L4 is the closest equal-CPU control available. A single process cannot run experts in
parallel today: the real catalog is serialized by a mutex and by `&mut` cache access.

## Results

Wall time of the 32 predictions, initialization and preload excluded. Overall rate
includes the prompt and first step; steady rate uses steps 2-32.

| Case | Wall median (range) | Tokens/s overall | ms per token steady | Tokens/s steady |
|---|---:|---:|---:|---:|
| C1, 1 CPU | 8.925s (8.672-9.071) | 3.59 | 256.7 | 3.90 |
| L4, TLS persistent | 6.978s (6.905-7.085) | 4.59 | 200.9 | 4.98 |
| L4, QUIC | 8.672s (8.610-9.387) | 3.69 | 256.2 | 3.90 |
| B, TLS persistent | 6.810s (6.616-6.895) | 4.70 | 195.4 | 5.12 |
| B, QUIC | 8.456s (8.123-8.867) | 3.78 | 247.8 | 4.04 |

- **Four CPUs of quota versus one:** persistent wall -22% (L4) and -24% (B), steady rate +28% and
  +31%. The gain is small because the dense work stays serial (below).
- **Physical network:** B against L4 shows no penalty (persistent -2.4%, QUIC -2.5%; QUIC ranges
  overlap). Same availability zone, cluster placement.
- **QUIC against TLS persistent:** +24% wall in both topologies, with expert dispatch at
  146-156ms per token against 94-104ms. The ranges no longer overlap (n=6), and the cost
  appears on the same node too, so it is the transport implementation, not the network.
- **Where a token goes (B, TLS persistent):** 94ms per token (44%) inside expert dispatch,
  118ms (56%) outside it on the coordinator: attention, router, output head and K/V commit.
  This outside slice is not profiled by phase. Each peer receives about two experts per
  layer per token (1.8-2.2 per group per lane, 1.2-1.6ms per expert call).

## Correctness and residency

- Tokens and the SHA-256 of the logits at every one of the 32 steps are identical across all nine
  samples of each prompt (C1, L4 and B, both transports).
- The independent F32 PyTorch full-prefix reference matched 27/27 samples. Full logits were kept
  and compared for the first four and the last step of each sample (135 steps, maximum absolute
  error 1.38e-5, tolerance 1e-4 + 2e-4 x |reference|); the other 729 steps were checked on the
  greedy token. 864 predictions in total.
- Zero new cache misses, evictions, loads, source reads, SHA-256 computations and decodes in all 99
  coordinator and owner records during measured generation, and zero transport failures.
- Memory stayed inside the limits with swap 0: owners peak at 3.03-4.08GiB, coordinators at
  4.84-7.27GiB (cgroup, including page cache); C1 at 20.3-21.7GiB.

## Not established

- **No general speedup:** four CPUs against one, same hardware family, short prompts.
- **L4 may understate colocated performance:** cloud vCPUs are hyperthreads, so four processes may share
  two physical cores. Unverified.
- **Startup is not comparable:** C1 dense initialization 6.8s and preload 97.9s against 2.5s and 4.9s
  elsewhere, because only C1's converted files are advised out of the page cache first.
- **Dense/attention time is unprofiled;** that it is memory-bandwidth bound is a hypothesis.
- No failure recovery, replicas, multi-user load, physical LAN, long contexts or sustained decode
  beyond 32 predictions.
- Charges are unmeasured; the stack lived 35.9 minutes, an upper bound of about USD 0.60 of compute
  from lifetime. Billing is not final. Not an invoice.

## Reproduction

Cloud job adapter `cloud-pilot/full_checkpoint/resident_job.py` (actions `colocated_setup`,
`colocated`, `controls` with `modes` and `steps`), native examples `resident-generate` and
`resident-expert-peer` (`mesh-peer/faer-cpu`). The private operator script and raw captures are not
published. A new paid run needs a fresh quote and cumulative budget check.
