# Default dense threads on the real resident pilot

2026-10-30, fifth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md),
indexed as [PERF-094](performance-index.md). It validates the shipped default of
[ADR 0062](../adr/0062-default-dense-projection-threads.md) and answers two questions left open by
[PERF-093](dense-thread-resident.md): how much of the gain is thread splitting at an equal CPU
allowance, and whether the automatic thread count follows the CPUs a process is granted.
Machine-readable summary: [default-dense-threads-results.json](default-dense-threads-results.json);
raw per-sample files stay in ignored local storage.

## What was run

The same four non-interruptible `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` nodes (4 vCPU, 32GiB, Intel Xeon Platinum 8375C), original-BF16
OLMoE, TLS persistent, 32 greedy predictions, kit revision `d954e3b`. Nothing selects the thread count:
the coordinating process runs the default kernel inside a unit whose CPU quota and affinity equal its
allowance. Only one setting forces a thread count, as a laboratory attribution control.

| Setting | Unit CPUs | Dense threads | Source of the thread count |
|---|---:|---:|---|
| S1 | 1 | 1 | default (one CPU) |
| S2 | 2 | 2 | default |
| S3 | 2 | 1 | laboratory override, attribution only |
| S4 | 4 | 2 | default (capped at two) |

B (four nodes, 256 resident experts each) ran 24 rounds, six per setting, with the slots rotated so that
every setting meets every prompt twice. C1 (one 32GiB node, all experts resident) ran S1 and S2 on two
prompts. Every result had to report the dense threads the allowance implies and the enforced CPU quota
or the harness rejected it.

## Results

Wall time of the 32 predictions, initialization excluded. Steady rate uses steps 2-32.

| B setting | Wall median (range) | Against S1 | Tokens/s overall | ms per token steady | Tokens/s steady | Outside dispatch ms/token | Dispatch ms/token |
|---|---:|---:|---:|---:|---:|---:|---:|
| S1, 1 CPU, 1 thread | 6.808s (6.659-6.880) | - | 4.70 | 195.8 | 5.11 | 114.6 | 98.0 |
| S3, 2 CPUs, 1 thread | 6.328s (6.210-6.402) | -7.1% | 5.06 | 184.1 | 5.43 | 115.9 | 80.5 |
| S2, 2 CPUs, 2 threads | 4.754s (4.687-4.843) | -30.2% | 6.73 | 135.1 | 7.40 | 69.1 | 79.4 |
| S4, 4 CPUs, 2 threads | 4.838s (4.726-4.874) | -28.9% | 6.61 | 136.0 | 7.35 | 69.8 | 80.6 |

| C1 setting | Wall median (range) | Against S1 | Tokens/s overall | Tokens/s steady |
|---|---:|---:|---:|---:|
| S1, 1 CPU, 1 thread | 9.080s (9.052-9.108) | - | 3.52 | 3.84 |
| S2, 2 CPUs, 2 threads | 7.544s (7.541-7.546) | -16.9% | 4.24 | 4.77 |

## Reading

- **Equal CPU allowance (S3 against S2):** two dense threads cut the wall time by 24.9% (6.328s to
  4.754s) and the time outside expert dispatch by 40% (115.9ms to 69.1ms per token). The claim no
  longer rests on the coordinator getting more CPUs.
- **CPU contention (S1 against S3):** a second CPU with the same single dense thread lowers expert
  dispatch from 98.0 to 80.5ms per token (-17.9%) and the wall time by 7.1%, while the time outside
  dispatch is unchanged. This confirms the hypothesis of PERF-093: the coordinator's four lane threads
  were competing for one CPU. Both effects add up to the 30.2% of S2.
- **Automatic count (S4):** with four CPUs the default still uses two threads and performs like S2
  (7.35 against 7.40 tokens/s); under a one-CPU quota it stays sequential and matches the earlier
  one-thread baselines (S1 6.808s, PERF-093 7.039s, PERF-091 6.810s). The harness verified the reported
  thread count and quota of every unit, so the detection of the cgroup quota and affinity works.
- **Single node (C1):** -16.9%, consistent with PERF-093 (-16.6%, n=2).

## Correctness and residency

- Tokens and the SHA-256 of the logits at all 32 steps are identical across all 28 samples of each prompt
  (prompts 0 and 1: 10 samples, prompt 2: 8), across the four settings and across C1 and B.
- The independent F32 PyTorch reference matched 28/28 samples (896 predictions; 140 full-logit steps,
  maximum absolute error 1.38e-5; the other steps token-checked).
- Zero new cache misses, evictions, loads, source reads, SHA-256 computations and decodes at every
  coordinator and owner, and zero transport failures.

## Limits

n=6 per setting on B and n=2 on C1; one hardware family; short prompts; TLS only; no phase profile of
the remaining 69ms outside dispatch; the foreground slowdown on a busy desktop and ordinary-PC CPU limits
remain unmeasured (R5, R8). Experts are still single-threaded per call. The stack lived 36.2 minutes, an
upper bound of about USD 0.61 of compute from lifetime. Charges are unmeasured and billing is not final.
Not an invoice.

## Reproduction

`resident-generate` through the owned-cloud adapter (`controls` and `generate` with `cpus`, the
laboratory `dense_threads` override, `prompts` and `round` up to 71). The private operator script and raw
captures are not published. A new paid run needs a fresh quote and a credits check.
