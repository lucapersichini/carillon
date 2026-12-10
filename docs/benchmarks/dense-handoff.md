# Dense hand-off and the expert thread curve on the real resident pilot

2026-10-31, eighth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-097](performance-index.md). It measures two things left open by
[PERF-096](expert-threads.md): whether handing the second chunk of the 65 single-token dense projections of a
token to the persistent row helper (decision [ADR 0065](../adr/0065-persistent-dense-row-hand-off.md)) instead
of starting a scoped thread each time matters on the cloud nodes, and how expert execution scales beyond two
threads. Machine-readable summary: [dense-handoff-results.json](dense-handoff-results.json); raw per-sample
files stay in ignored local storage.

## What was run

The same four non-interruptible `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` nodes (4 vCPU, 32GiB, Intel Xeon Platinum 8375C), original-BF16 OLMoE,
BF16 dense weights, TLS persistent, 32 greedy predictions, kit revision `d2b7f89`. Nothing but the laboratory
controls selects a hand-off or a thread count.

| Setting | Coordinator / owner CPUs | Dense hand-off | Expert threads | Source |
|---|---:|---|---:|---|
| Y1 | 2 / 2 | persistent | 2 | defaults |
| Y2 | 2 / 2 | scoped thread per call | 2 | laboratory override of the hand-off |
| Y3 | 4 / 4 | persistent | 4 | laboratory override of the expert threads |
| Y4 | 4 / 4 | persistent | 2 | defaults (threads capped at two) |

B (four nodes, 256 resident experts each) ran 24 rounds, six per setting, with the slots rotated so that every
setting meets every prompt twice. C1 (one 32GiB node, two CPUs) ran Y1 against Y2 on two prompts. The harness
rejected any result whose reported hand-off, dense or expert threads or CPU quota, for the coordinator and for
every owner, differed from the request.

## Results

Wall time of the 32 predictions, initialization excluded. Steady rate uses steps 2-32.

| B setting | Wall median (range) | Against Y1 | Tokens/s overall | Tokens/s steady | Outside dispatch ms/token | Dispatch ms/token | Dispatch ms/group |
|---|---:|---:|---:|---:|---:|---:|---:|
| Y1, defaults | 3.149s (3.092-3.211) | - | 10.16 | 11.13 | 44.4 | 54.2 | 2.99 |
| Y2, scoped dense hand-off | 3.193s (3.131-3.273) | +1.4% | 10.02 | 10.92 | 46.0 | 53.8 | 2.99 |
| Y4, 4 CPUs, experts 2 threads | 3.125s (3.102-3.218) | -0.8% | 10.24 | 11.05 | 45.2 | 52.6 | 2.95 |
| Y3, 4 CPUs, experts 4 threads | 2.960s (2.932-3.045) | -6.0% | 10.81 | 11.69 | 46.6 | 45.9 | 2.57 |

| Compute per expert call at the owners (ms, medians of the three owners) | 2 threads (Y4) | 4 threads (Y3) | Change |
|---|---:|---:|---:|
| Owner 1 / 2 / 3 | 0.685 / 0.675 / 0.659 | 0.561 / 0.542 / 0.549 | -18% |

| C1 setting | Wall median (range) | Tokens/s overall | Tokens/s steady |
|---|---:|---:|---:|
| Persistent dense hand-off | 4.395s (4.342-4.448) | 7.28 | 8.13 |
| Scoped dense hand-off | 4.465s (4.378-4.552) | 7.17 | 7.99 |

## Reading

- **Dense hand-off (Y1 against Y2):** the persistent helper lowers the time outside dispatch from 46.0 to 44.4ms
  per token and the wall time by 1.4% (3.193s to 3.149s). The gain is small but consistent: the time outside
  dispatch is 1.0-1.6ms lower in each of the three prompts, and expert dispatch is unchanged (53.8 and 54.2ms).
  The 1.0-1.6ms saved over the 65 hand-offs of a token imply about 15-25µs per thread start on these Linux
  nodes, against about 0.2ms measured on the Windows laptop (PERF-096): the larger gain is expected where thread
  starts are expensive, which includes ordinary Windows PCs, and was not measured there. C1: -1.6% (n=2).
- **Expert threads beyond two (Y3 against Y4):** four threads cut the compute per expert call by another 18%
  (0.67 to 0.55ms, against 1.06ms on one thread and 0.65ms on two), the expert dispatch by 12.7% and the wall time by
  5.3%, but need four CPUs at every owner. Two more CPUs for 5.3% is not adopted: the default stays at two
  threads (ADR 0064). Allowing four CPUs without changing the threads (Y4 against Y1) gains 0.8%.
- **The dense side does not move:** outside dispatch is 44-47ms per token in all four settings, whatever the CPU
  allowance, the expert threads or the hand-off. A token reads about 0.74GB of attention and vocabulary weights,
  which at 44.4ms is about 16.7GB/s, close to the 19-23GB/s that the experts reach on two to four threads. This
  points to the memory bandwidth of the coordinator, not to threads or hand-offs, as what limits the dense side
  (an inference from these timings, not a phase profile). Units: the per-token figures of this report are the wall time
  of the 32 predictions, which includes the passes over the prompt, divided by 32. Over steps 2-32 alone Y1 takes
  89.9ms per token, of which about 48ms is expert dispatch and about 42ms the dense side, which is about 17.7GB/s
  over the 0.74GB read per token.

## Correctness and residency

- Tokens are identical across all 28 samples of each prompt (prompts 0 and 1: 10 samples; prompt 2: 8), for
  every setting and both topologies. The logit SHA-256 over the 32 steps is one value per prompt across all 28
  samples and equal to PERF-096, so the hand-off, the expert thread count and the CPU allowances give identical
  bits.
- The independent F32 PyTorch reference matched 28/28 samples (896 predictions; 140 full-logit steps, maximum
  absolute error 1.14e-5; tolerance 1e-4 plus 2e-4 times the reference value).
- Zero new cache misses, evictions, loads, source reads, SHA-256 computations and decodes at every coordinator
  and owner, and zero transport failures.

## Limits

n=6 per setting on B and n=2 on C1; one hardware family; short prompts; TLS only; the persistent hand-off was
measured on Linux nodes only, where thread starts are cheap. The vCPUs of the instances are hardware threads, so
the 4-thread setting may share physical cores. No phase profile of the dense side, so the bandwidth reading is an
inference. The stack lived 39.7 minutes, an upper bound of about USD 0.67 of compute from lifetime; the
free-credits ceiling was checked before launch (USD 132.94 remaining). Charges are unmeasured and billing is not
final. Not an invoice.

## Reproduction

`resident-generate` and `resident-expert-peer` through the owned-cloud adapter (`controls`, `generate` and
`worker` with `cpus`, `owner_cpus`, the laboratory `expert_threads` and `dense_scoped`, `prompts` and `round` up to
71). The private operator script and raw captures are not published. A new paid run needs a fresh quote and a
credits check.
