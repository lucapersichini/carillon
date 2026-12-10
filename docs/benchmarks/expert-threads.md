# Expert threads on the real resident pilot

2026-10-31, seventh campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md),
indexed as [PERF-096](performance-index.md). It measures the decision of
[ADR 0064](../adr/0064-default-expert-threads.md): a BF16 expert runs on up to two threads, bounded by the
CPUs the process may use, instead of one. PERF-095 had left expert dispatch as about two thirds of a token,
and the critical path of a group is its slowest lane, which executes about 3.4 experts one after the other.
Machine-readable summary: [expert-threads-results.json](expert-threads-results.json); raw per-sample files
stay in ignored local storage.

## What was run

The same four non-interruptible `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` nodes (4 vCPU, 32GiB, Intel Xeon Platinum 8375C), original-BF16 OLMoE,
TLS persistent, 32 greedy predictions, BF16 dense weights and two dense threads (ADR 0062, ADR 0063), kit
revision `5b713a5`. The coordinator unit always had two CPUs. Only the owners' CPU allowance and, for the
attribution controls, the expert thread count changed; nothing else selects it.

| Setting | Owner CPUs | Expert threads: coordinator / owners | Source of the expert thread count |
|---|---:|---|---|
| X1 | 1 | 1 / 1 | laboratory override, the PERF-095 behavior |
| X2 | 2 | 1 / 1 | laboratory override, equal-CPU control |
| X3 | 2 | 2 / 2 | default |
| X4 | 1 | 2 / 1 | default (owners confined to one CPU) |

B (four nodes, 256 resident experts each) ran 24 rounds, six per setting, with the slots rotated so that every
setting meets every prompt twice. C1 (one 32GiB node, all experts resident, two CPUs) ran the default against
the override on two prompts. The harness rejected any result whose reported expert threads or CPU quota, for the
coordinator and for every owner, differed from the request.

## Results

Wall time of the 32 predictions, initialization excluded. Steady rate uses steps 2-32. Dispatch is the time
the coordinator waits for the experts of a layer; outside dispatch is the rest of the token.

| B setting | Wall median (range) | Against X1 | Tokens/s overall | ms per token steady | Tokens/s steady | Outside dispatch ms/token | Dispatch ms/token | Dispatch ms/group |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| X1, owners 1 CPU, sequential | 3.960s (3.867-4.059) | - | 8.08 | 112.6 | 8.88 | 47.0 | 76.5 | 4.27 |
| X2, owners 2 CPUs, sequential | 3.908s (3.827-4.005) | -1.3% | 8.19 | 111.2 | 8.99 | 46.1 | 75.7 | 4.23 |
| X4, owners 1 CPU, default | 3.832s (3.805-3.975) | -3.2% | 8.35 | 110.4 | 9.06 | 46.6 | 73.8 | 4.14 |
| X3, owners 2 CPUs, default | 3.188s (3.136-3.280) | -19.5% | 10.04 | 91.6 | 10.92 | 46.3 | 53.4 | 2.98 |

| Expert call, medians (ms) | X2 sequential | X3 default | Change |
|---|---:|---:|---:|
| Coordinator's own lane (compute per call) | 1.110 | 0.732 | -34% |
| Owner 1, compute per call | 1.027 | 0.627 | -39% |
| Owner 2, compute per call | 1.115 | 0.667 | -40% |
| Owner 3, compute per call | 1.051 | 0.653 | -38% |
| Remote lane as the coordinator sees it (owners 1-3) | 1.18, 1.27, 1.20 | 0.87, 0.91, 0.86 | -27% to -29% |

| C1 setting | Wall median (range) | Tokens/s overall | Tokens/s steady | Coordinator compute ms per call |
|---|---:|---:|---:|---:|
| Experts sequential (override) | 6.737s (6.550-6.925) | 4.75 | 5.35 | 1.111 |
| Experts default, two threads | 4.486s (4.485-4.486) | 7.13 | 7.97 | 0.628 |

## Reading

- **Equal two-CPU allowance (X2 against X3):** two expert threads cut the wall time by 18.4% (3.908s to
  3.188s; the ranges of the six samples do not overlap) and the expert dispatch by 29.5% (75.7 to 53.4ms per
  token, 4.23 to 2.98ms per layer group). The steady rate rises from 8.99 to 10.92 tokens/s. Time outside
  dispatch is unchanged (46.1 and 46.3ms), as it should be: only experts changed.
- **Against the PERF-095 behavior (X1):** the default is 19.5% faster. A second owner CPU alone (X1 against X2)
  gains 1.3%, because one call at a time still runs on one thread, and two threads only in the coordinator's own
  lane (X4) gain 3.2%: the gain needs the owners to have the second CPU.
- **Why dispatch fell less than the calls did:** the compute per call fell by about 39% but a call also carries
  about 0.2ms of network round trip, and a group still waits for its slowest lane, which still executes about
  3.4 experts in sequence. Dispatch is now 53.4 of about 99.6ms per token (54%).
- **Single node (C1):** -33.4% (n=2), because all 128 experts of a token run in the coordinator's process.
- **Across campaigns, indicative only:** the same sequential setting (X1) took 3.960s here against 4.540s for the
  PERF-095 default, and the default of this campaign took 3.188s, which is 53% below the one-CPU 6.808s of
  PERF-094. Campaign 6 had one slow owner (owner 3 computed 1.61ms per call against 1.13ms for the others;
  campaigns 3-5 and the sequential settings here stayed between 1.02 and 1.24ms), which explains most of the 13% by which its F32 control
  differed from PERF-094. Only comparisons inside one campaign are controlled.

## Correctness and residency

- Tokens are identical across all 28 samples of each prompt (prompts 0 and 1: 10 samples; prompt 2: 8), for
  every setting and both topologies. The logit SHA-256 over the 32 steps is one value per prompt across all 28
  samples, so any expert thread count and owner CPU allowance gives identical bits, and these hashes equal the
  BF16 hashes of PERF-095.
- The independent F32 PyTorch reference matched 28/28 samples (896 predictions; 140 full-logit steps, maximum
  absolute error 1.14e-5; tolerance 1e-4 plus 2e-4 times the reference value).
- Zero new cache misses, evictions, loads, source reads, SHA-256 computations and decodes at every coordinator
  and owner, and zero transport failures.

## Design note: persistent helper

The first implementation started scoped threads per projection and was slower in a local synthetic pass of the
128 experts of a token (238-247ms on two threads against 157-163ms on one, on Windows and on Linux in WSL;
[expert-thread-results.jsonl](expert-thread-results.jsonl)): a thread start costs about 0.2ms on that machine,
against about 1.1ms of work per expert. Weights are now shared through an `Arc` and the second chunk of each
projection goes to a parked helper thread started on first use (gate and up share one hand-off, down is the
second). The local benchmark machine was heavily loaded and its 1-thread baseline moved between 157 and 304ms, so
its numbers are not a valid benchmark of the final design; the cloud campaign is.

## Limits

n=6 per setting on B and n=2 on C1; one hardware family; short prompts; TLS only. The gain requires the owner
to have a second CPU to give: a business PC contributing one core gains nothing, and a contributor that grants two
cores uses them while serving, so the foreground slowdown on a busy desktop and the contribution limits (R5, R8)
remain unmeasured. The helper hand-off was measured only on Linux nodes. One call at a time still runs per owner
(the catalog stays behind its lock), a layer's experts are still sent one request each, and 46ms per token
outside dispatch are not profiled by phase. The stack lived 40.1 minutes, an upper bound of about USD 0.67 of
compute from lifetime; the free-credits ceiling was checked before launch (USD 132.94 remaining). Charges are
unmeasured and billing is not final. Not an invoice.

## Reproduction

`resident-generate` and `resident-expert-peer` through the owned-cloud adapter (`controls`, `generate` and
`worker` with `cpus`, `owner_cpus` and the laboratory `expert_threads`, `prompts` and `round` up to 71). The
private operator script and raw captures are not published. A new paid run needs a fresh quote and a credits
check. Local synthetic scaling: `cargo run --release -p mesh-engine --features bf16-cpu --example
expert-thread-bench`.
