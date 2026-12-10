# ADR 0081: measure low rank and neuron prediction on the inputs the model really sees, not on the weights alone

Date: 2026-11-01. Status: measured ([PERF-119](../benchmarks/weighted-low-rank.md)), both halves. No behavior of the engine, the protocol or the defaults changes. Builds on [ADR 0080](0080-spectrum-census-of-the-weights.md) and
[ADR 0079](0079-approximate-experts-end-to-end.md).

## Why

PERF-117 closed the weight-space forms: an expert matrix needs a rank that reads 89-94% of its bytes to keep 90% of its energy, and its Toeplitz and
circulant shares are those of random entries. But the error that matters is on the output for the inputs the model really produces,
`||(W - W') S^(1/2)||_F^2` with `S = E[x x^T]` the second moment of the inputs, and if the inputs live in a small subspace a low-rank product judged on
them can be far better than `sqrt(1 - E(k))` says (activation-weighted SVD, the idea behind ASVD and SVD-LLM). The inputs are not uniform: PERF-115
found about half of an expert's neurons holding 1% of the energy of its activation, and PERF-118 found that leaving out that half costs nothing
measurable in the next word. If a cheap summary could tell which neurons will be active, the matrix would not have to be read in full for each token:
the dense form is a convention of the hardware that frameworks were written for, not a property of the model.

## What

**Implemented (laboratory, owned pilot nodes only):**

- The session peer gathers, while it scores a text (ADR 0079), the second moment `sum x x^T` of the normalized hidden state that the query, key and value
  projections read and of the one that the gate and up projections of every expert read, at layers 0, 3, 6, 9, 12 and 15
  (`MESH_LAB_COVARIANCE_FILE`, job flag `covariance`). Inputs are batched 64 at a time and added with one f64 matrix product; chunks of the text go
  alternately to a **fitting half and a held-out half**. The sums are written once, after the timed window, to a file that is never overwritten.
- `spectrum-census --covariance FILE` (run on the coordinator, which holds the checkpoint) takes, per layer and place, the eigendecomposition of the
  fitting second moment (with a small ridge), builds for each sampled gate, up, q, k and v matrix the activation-weighted rank-`k` product
  (`mesh_engine::weighted_ranks`: SVD of `W S^(1/2)`, mapped back with `S^(-1/2)`), and reports, at ranks 64, 128, 256 and 512, the share of the
  weighted energy it keeps and the **error on the held-out inputs** of the weighted product and of the plain SVD of `W` side by side. Fitting on one
  half and measuring on the other keeps a second moment estimated from few inputs from making a matrix look more compressible than it is. It also
  reports per place how many directions hold 90% and 99% of the inputs' energy.
- Tests: closed forms (inputs in a subspace of dimension `r` make a full-rank matrix exact at rank `r` for the weighted product and not for the plain
  one; equal spread in every direction makes the two agree), the file format, the gathering against the outer products in any batching.

**Not in this measurement:** the output projection (its input, the attention output, is not seen by the session peer's closures) and the down
projection (its input is an activation, seen only by the owners). The second moment of the expert input is that of all tokens at the layer, not of the
tokens the router sends to one expert.

**Neuron prediction, in the same campaign:** how well a cheap summary predicts the active neurons. The session peer also keeps 512 expert calls per layer
from the held-out half with the experts the router chose; the coordinator evaluates, for the sampled experts, a selection of the neurons to compute by the true
`|silu(gate) x up|` (an oracle), by a random choice, by the true gate alone, and by the plain or the activation-weighted low-rank gate and up at ranks 16 to
128, at 25%, 40%, 55% and 75% of the neurons kept, and reports the error of the expert's output when only those neurons are computed, the share of the
activation's energy they hold, and the bytes that would be read. Success was a summary small enough to read in place of the gate rows that recovers most
of the 46% of neurons PERF-118 shows can be left out.

## Measured

[PERF-119](../benchmarks/weighted-low-rank.md), four `4 vCPU / 32 GiB (AMD EPYC 9R14)`, 12,288 tokens scored (10,752 positions), the second moments of six layers gathered from
5,280 fitting and 5,280 held-out inputs or more at every place, 66 matrices, 2,139 expert calls. **The inputs are not low-dimensional**: only the attention
input of layer 0 is concentrated (211 directions hold 90% of the energy); elsewhere 90% takes 675 to 1,047 of 2,048 directions and 99% 1,470 to 1,810.
**Weighting by the inputs lowers the held-out error to 0.46-0.76 of the plain SVD's energy error** (the output error by 13-32%), most for q and k, and does
not change the verdict for the experts: a rank that reads 75% of a gate or up matrix is still 22% and 29% off in the output. q and k are the most compressible
(25% of the bytes, 22-23% off; layer 0 exact). **A cheap summary does not find the active neurons**: with 55% of the neurons kept, where the oracle's expert
output is 9.4% off (the setting that cost nothing in PERF-118), the true gate gives 24.2%, the weighted low-rank gate and up at rank 128 31.1% (reading 67.5% of the
bytes) and at rank 64 37.3%, the plain ones 38% and more, a random choice 64%; at 75% kept the true gate reaches 10.2% (reading 83.3%) and the weighted rank 128 20.9%.

## Measured, second part

[PERF-120](../benchmarks/neuron-predictors.md), the same mesh and text, every expert call of six layers kept with its half, 4,818 held-out calls of 24 experts,
three more predictors and a criterion fixed before the run: with at most 55% of the neurons kept, the expert's output at most 15% off and at most 70% of
the expert's bytes read. A fixed profile of each expert (the neurons that are large on average) fails (44% off at 55% kept): which neurons matter changes with
the token. A product over the largest entries of the input fails (23% off at 512 of 2,048 entries, 71.7% read). **A copy of gate and up quantized to a few
bits, used only to rank the neurons while the computation stays in BF16, passes: 3 bits a weight, 55% of the neurons kept, 12.1% off (the oracle 9.3%), 69.6% of
the bytes read, 98.4% of the activation's energy held.** 2 bits is 18.1% off (65.4% read), 4 bits 10.1% off (73.8% read); at 40% kept 4 bits gives 17.5% off
(58.8% read) and 3 bits 19.3% (54.6%).

## Decision

First part (PERF-117 to PERF-119): closed for the linear summaries tried: low rank of the weights (PERF-117), weighted by the inputs (this ADR), and the selection of neurons by the true
gate or by low-rank summaries of the gate and up do not give a form that reads fewer bytes at a cost the next word does not notice, except a modest one: the
true gate at 75% kept (16.7% fewer bytes at an output 10% off, as much as skipping the down columns, 15.4%, PERF-118). The oracle's 46% is a bound that
a selection from linear summaries does not approach, because the size of a neuron is `silu(gate) x up` and the information is spread over the inputs. What
stays open and is not measured here: a learned predictor of the active neurons (a small network trained on the model's own activations), hashing of the
rows, lower precision of the weights, and q and k at low rank (25% of their bytes at 22-23% output error; its cost in the next word is unknown). Each needs
data, training or a change of the rule of the original BF16; none changes a default.

The second part: the criterion is met by one predictor, the 3-bit copy at 55% kept (12.1% off, 69.6% read), by a small margin on both limits, so the next step
is the end-to-end one: owners that hold the copy and a neuron-major layout of the down projection, compute only the neurons the copy chooses, and are scored on
the same text for the cost of the next word and timed in tokens per second against the exact path on the same nodes. The upper bound of the time gain is
30% of the busiest owner's reading (3.6ms of 34ms with every expert on two owners, +12%); the kernel, the extra memory (the copy is 14.6% of the expert) and
the irregular reads decide how much of it is real.

The end-to-end test of the second part ([ADR 0082](0082-neuron-selection-with-a-low-bit-chooser.md), [PERF-121](../benchmarks/neuron-selection.md)): the next word is kept
(+0.5-0.6% in perplexity at 55% of the neurons kept) but one user is **10-16% slower**, not faster; closed on speed.
