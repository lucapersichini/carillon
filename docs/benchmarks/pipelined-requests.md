# Pipelined expert requests on the real resident pilot

2026-10-31, ninth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-098](performance-index.md). It measures the decision of [ADR 0067](../adr/0067-pipelined-expert-requests.md):
the requests that a layer sends to one owner share one operation, and the connection keeps two of them in
flight, so the owner starts the next expert as soon as it finishes the previous one instead of waiting for the
next request to travel. After [PERF-097](dense-handoff.md) the expert dispatch is about half of a token, a layer
waits for its slowest lane, and that lane runs about 3.4 experts one after the other, each with about 0.2ms of
request overhead. Machine-readable summary: [pipelined-requests-results.json](pipelined-requests-results.json);
raw per-sample files stay in ignored local storage.

## What was run

The same four non-interruptible `4 vCPU / 32 GiB (Intel Xeon Platinum 8375C)` nodes (4 vCPU, 32GiB, Intel Xeon Platinum 8375C), original-BF16 OLMoE,
BF16 dense weights, TLS persistent, 32 greedy predictions, kit revision `2d451eb`. Only the laboratory controls
change the request mode or the expert threads.

| Setting | Coordinator / owner CPUs | Expert threads | Expert requests |
|---|---:|---:|---|
| Z1 | 2 / 2 | 2 (default) | pipelined (default) |
| Z2 | 2 / 2 | 2 (default) | one at a time (laboratory control) |
| Z3 | 4 / 4 | 4 (laboratory override) | pipelined (default) |
| Z4 | 4 / 4 | 4 (laboratory override) | one at a time (laboratory control) |

B (four nodes, 256 resident experts each) ran 24 rounds, six per setting, with the slots rotated so that every
setting meets every prompt twice. C1 (one 32GiB node, no remote owner, so requests do not apply) ran the defaults
at two CPUs and four expert threads at four CPUs on two prompts. The harness rejected any result whose reported
request mode, threads or CPU quota, for the coordinator and for every owner, differed from the request.

## Results

Wall time of the 32 predictions, initialization excluded. Steady rate uses steps 2-32. Dispatch is the time the
coordinator waits for the experts of a layer.

| B setting | Wall median (range) | Against its control | Tokens/s overall | Tokens/s steady | Outside dispatch ms/token | Dispatch ms/token | Dispatch ms/group |
|---|---:|---:|---:|---:|---:|---:|---:|
| Z1, 2/2 CPUs, pipelined | 2.908s (2.872-2.995) | -5.2% (Z2) | 11.00 | 11.94 | 43.3 | 47.6 | 2.68 |
| Z2, 2/2 CPUs, one at a time | 3.068s (3.005-3.103) | - | 10.43 | 11.45 | 43.1 | 52.4 | 2.91 |
| Z3, 4/4 CPUs, 4 threads, pipelined | 2.709s (2.685-2.786) | -6.6% (Z4) | 11.81 | 12.79 | 44.7 | 40.0 | 2.22 |
| Z4, 4/4 CPUs, 4 threads, one at a time | 2.900s (2.855-2.973) | - | 11.03 | 11.99 | 45.5 | 45.1 | 2.51 |

| Remote lane time per expert call (ms, owners 1-3) | One at a time | Pipelined |
|---|---:|---:|
| 2/2 CPUs, 2 threads (Z2, Z1) | 0.89 / 0.84 / 0.80 | 0.80 / 0.74 / 0.72 |
| 4/4 CPUs, 4 threads (Z4, Z3) | 0.76 / 0.75 / 0.76 | 0.68 / 0.68 / 0.67 |

| C1 setting | Wall median (range) | Tokens/s overall | Tokens/s steady |
|---|---:|---:|---:|
| 2 CPUs, defaults | 4.216s (4.096-4.335) | 7.60 | 8.50 |
| 4 CPUs, experts on 4 threads | 3.911s (3.875-3.947) | 8.18 | 9.12 |

## Reading

- **Pipelining (Z2 against Z1, Z4 against Z3):** the wall time falls by 5.2% with two expert threads and by 6.6%
  with four; the ranges of the six samples do not overlap in either pair. The dispatch per layer falls by 0.24ms
  (8.1%) and 0.29ms (11.5%), which is 3.8ms and 4.6ms of a token; the time outside dispatch is unchanged. The
  model of PERF-097 predicted about 6% from the measured request overhead; the measurement agrees.
- **What is left:** a remote call still takes 0.11-0.14ms more than the owner's compute (0.62-0.67ms with two
  threads, 0.54-0.55ms with four) once pipelined, against 0.18-0.24ms before. The first request of a layer still
  waits for its full round trip, and the layer still waits for its slowest lane.
- **Faster experts make the overhead matter more:** with four expert threads the pipelining gain is larger, and
  the best setting measured (Z3, four CPUs per owner) is 11.81 tokens/s overall and 12.79 steady, against 10.16
  and 11.13 for the defaults of PERF-097 in a different campaign (indicative: only comparisons inside one campaign
  are controlled).
- **Single node (C1):** four CPUs and four expert threads against two CPUs and the defaults: -7.2% (n=2).

## Correctness and residency

- Tokens are identical across all 28 samples of each prompt (prompts 0 and 1: 10 samples; prompt 2: 8), for every
  setting and both topologies. The logit SHA-256 over the 32 steps is one value per prompt across all 28 samples and
  equal to PERF-097, so the request mode, the expert thread count and the CPU allowances give identical bits.
- The independent F32 PyTorch reference matched 28/28 samples (896 predictions; 140 full-logit steps, maximum
  absolute error 1.14e-5; tolerance 1e-4 plus 2e-4 times the reference value).
- Zero new cache misses, evictions, loads, source reads, SHA-256 computations and decodes at every coordinator and
  owner, and zero transport failures.

## Limits

n=6 per setting on B and n=2 on C1; one hardware family; short prompts; TLS persistent only (the QUIC transport
keeps one request at a time); the best setting needs four CPUs at every owner, which a contributing business PC may
not grant. The experts of a layer are still one request each: the existing batch request (`ExecuteBatch`, up to 16
experts in one frame) would also remove the per-request framing and was not measured here. The stack lived 37.1
minutes, an upper bound of about USD 0.62 of compute from lifetime; the free-credits ceiling was checked before
launch (USD 132.32 remaining). Charges are unmeasured and billing is not final. Not an invoice.

## Reproduction

`resident-generate` and `resident-expert-peer` through the owned-cloud adapter (`controls`, `generate` and
`worker` with `cpus`, `owner_cpus`, the laboratory `expert_threads` and `no_pipeline`, `prompts` and `round` up to
71). The private operator script and raw captures are not published. A new paid run needs a fresh quote and a
credits check.
