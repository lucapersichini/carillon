# Computing only the neurons a 3-bit copy picks keeps the next word and makes one user slower

2026-11-02, thirtieth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-121](performance-index.md).
[PERF-120](neuron-predictors.md) found one predictor of the neurons an expert needs that met a criterion fixed beforehand: a copy of gate and up at 3 bits a
weight, used only to rank the neurons, with the best 55% computed from the original BF16 weights (expert output 12.1% off, 69.6% of the bytes read). The
owner's question: does that make one user faster, with no measurable loss in the next word? This campaign builds the owner side and measures both, against a
decision rule written before the run ([ADR 0082](../adr/0082-neuron-selection-with-a-low-bit-chooser.md)). Machine-readable summary:
[neuron-selection-results.json](neuron-selection-results.json); raw files stay in ignored local storage.

## What was run

Four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (kit revision `2198887`), the fastest exact configuration so far (every expert on two owners, the session peer using the second owners,
four CPUs and four expert threads in each owner, [PERF-116](expert-replicas.md)), original BF16 OLMoE. Five settings, the owners restarted at each:
exact, 3 bits keeping 55%, 4 bits keeping 55%, 3 bits keeping 40%, exact again. For each setting the same 4,096 tokens of the project's documents were scored with
teacher forcing (3,584 positions, [PERF-118](approximate-experts.md)), then one user generated 8 times 32 tokens, three repetitions on different nodes.
Each owner builds, for every expert it holds, the copy of gate and up and the down matrix neuron by neuron (2.64 GB more for 512 experts at 3 bits, 2.82 GB at 4;
the load takes 41 seconds instead of 11). Per token the copy ranks the 1,024 neurons, the best share are computed exactly and the down projection reads only their
rows; the owners' own count of what they did is below. Everything the job checked held: each owner reported the setting asked for, an expert built for each of its 512,
the memory limit it was given, and calls made for the sessions after the warmup; no session failed, the generations of a run were identical, and the two exact runs
agree to the bit in cost and top choice at all 3,584 positions.

## Result: the next word is kept at 55%, the speed is not

| Setting | Tokens per second (3 repetitions) | Speed over the exact runs | Cost of the next word, paired (nats) | Perplexity | Top choice = exact's |
|---|---|---:|---:|---:|---:|
| Exact (first and last) | 29.41, 28.44, 29.31 and 29.47, 28.53, 29.45 | 1.000 | 0 | 1 | 100% |
| 3 bits, 55% kept | 24.60, 24.03, 24.56 | **0.838** (0.836, 0.844, 0.836) | +0.0058 +- 0.0040 | x1.0058 | 90.2% |
| 4 bits, 55% kept | 24.60, 24.05, 24.68 | **0.840** (0.836, 0.844, 0.840) | +0.0053 +- 0.0036 | x1.0053 | 91.6% |
| 3 bits, 40% kept | 26.56, 25.68, 26.47 | **0.902** (0.902, 0.902, 0.901) | +0.0352 +- 0.0061 | x1.0358 | 85.0% |

A token costs 34.1 ms exact and 40.7-41.6 ms (3 bits, 55%), 40.5-41.6 ms (4 bits, 55%) and 37.7-38.9 ms (3 bits, 40%). The speed of the first and the last exact runs
differ from their mean by at most 0.25%, so a difference of 10-16% is not the machine drifting. **Every repetition of every setting is below parity, so by the rule written
beforehand the idea is closed on speed**, whatever the cost. The cost is the interesting half: at 55% kept the next word is **not measurably worse** (+0.0058 +-
0.0040 and +0.0053 +- 0.0036 nats, +0.5-0.6% in perplexity, inside the +1% limit; how often the model's top choice is the real next token is 20.0% against 20.0% exact), although
the expert's output is 12% off. At 40% kept it is +3.6%.

## Where the time goes

The phase of a token that the session peer spends waiting for the experts (the busiest owner of each layer) is 15.7 ms exact, **22.3 ms** at 55% and 19.4 ms at 40%
(first repetition of each; the busiest owner holds 2.13 of the 8 experts of a layer and 34% of the experts are asked from a second owner in every setting, so the placement did
not change). That is +6.6 ms per token, +0.19 ms per expert call of the busiest owner, where the byte count had promised -3.0 ms. The owners timed the phases of each call
(microseconds as the calling thread saw them, owner 0 / owner 3, mean over about 155,000 calls each):

| 3 bits, 55% | setup | scores | choice | exact gate and up rows | down rows | sum | total |
|---|---:|---:|---:|---:|---:|---:|---:|
| measured | 59 / 44 | 72 / 58 | 39 / 33 | 134 / 132 | 144 / 138 | 2 / 2 | **450 / 406** |
| bytes read | | 1.96 MB | | 3.46 MB | 1.73 MB | | 7.15 MB |
| at 33 GB/s (the node's streaming speed, [PERF-107](token-breakdown.md)) | | 59 | | 105 | 52 | | 217 |

A dense expert call of the same owner took about 310 microseconds in [PERF-114](dispatch-layers.md) (another launch). The selected call takes 406-450. Read at the node's
streaming speed the 7.15 MB would take 217; of the 190-230 microseconds beyond that, **about 100 are fixed costs that no byte count includes** (waking the three helper threads,
44-59, and choosing the neurons, 33-39, which one thread does while the others wait) and **about 90 are the down rows**, read at 12 GB/s instead of 33 because each kept
neuron is a separate stream of 3 KB. The scores and the exact rows run at 26-27 GB/s, close to the node's speed: the arithmetic of the copy is not what loses here (on the laptop used to
develop it, it was). These are readings of the table, not separate experiments.

## What it means

- **The idea keeps the model**: choosing 55% of an expert's neurons per token with a 3- or 4-bit chooser, computing them in the original BF16, costs +0.5% in perplexity on 3,584
  positions, inside the noise of the measurement. The original-precision rule is not what blocks it.
- **It does not make one user faster on CPU with this design.** Even if every phase read at the node's streaming speed, 217 microseconds plus the fixed costs (at least 50) against 310
  leaves a call about 13% shorter, which is at most +5-8% tokens per second, at the edge of the +5% the rule asks for, for a design that adds 2.6 GB to an owner and a 41 second load.
  What was measured is -10% to -16%. More kernel work on this design is not worth it; a different design would have to avoid the pre-pass over a copy (a predictor that costs
  almost nothing per token) or the separate stream per neuron.
- **Nothing changes by default.** The code stays as a laboratory option (`MESH_LAB_NEURON_SELECT`, off), with its tests and the `select-bench` example.

## Limits

One text, one model, one CPU family, three repetitions per setting, one launch; the cost of the next word is measured on teacher-forced positions of a text the model predicts poorly (top
choice right 20% of the time), with a copy built by the plainest quantizer; the kernels are mine and a more careful implementation might do better than 450 microseconds, but not enough by
the arithmetic above; several tokens at once (the prompt) ran dense; the speed includes the whole mesh, not one expert. 46.7 minutes from launch to verified cleanup (compute upper bound about
USD1.0); the credit gate was checked before launch (USD114.31 remaining, estimated unposted spend USD46.16, campaign at most USD6.34); billing is not final and this is not an invoice. Cleanup
verified: no instance, no volume, no stack, temporary role deleted.
