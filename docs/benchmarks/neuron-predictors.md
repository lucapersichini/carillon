# A 3-bit copy of the gate and up, used only to choose, finds the neurons an expert needs

2026-11-01, twenty-ninth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-120](performance-index.md). [PERF-118](approximate-experts.md) showed that about half of an expert's neurons can be left out without a measurable
change in the next word if one knows which, and [PERF-119](weighted-low-rank.md) that linear summaries of the gate and up do not tell which. The owner's
question: can a dense matrix be avoided by deciding, token by token, which part of it is worth reading? This campaign tries three more predictors of the
active neurons, against a criterion fixed before the run (see below). Machine-readable summary: [neuron-predictors-results.json](neuron-predictors-results.json);
raw files stay in ignored local storage.

## What was run

The mesh of PERF-119 (four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)`, original BF16 OLMoE, kit revision `67cde94`): a session peer on node 0 scored the same 12,288 tokens
of the project's documents (10,752 positions) and kept **every expert call** of layers 0, 3, 6, 9, 12 and 15 (72,576 calls: the input of the experts and the experts
the router chose), each with its half (even chunks fit, odd chunks held out). The coordinator of the node then took 24 experts (0, 21, 42, 63 of the six layers)
and, on up to 256 held-out calls of each (4,818 in all, evenly spread), ranked the 1,024 neurons by each predictor, kept a share of them, computed the expert from
those with the true activations and compared the output with the full one (relative amplitude error). 268 seconds on four threads. Predictors:

- **oracle**: the true `|silu(gate) x up|`, which no real version has; **random**; **true gate**: `|silu(gate)|` alone.
- **plain and activation-weighted low-rank gate and up**, rank 16 to 128 (PERF-119).
- **fixed profile**: the mean energy of each neuron over the fitting calls of that expert, the same for every token.
- **partial input**: gate and up evaluated over only the 128, 256 or 512 largest entries of the 2,048-entry input.
- **low-bit copy**: gate and up quantized to 1 to 4 bits per weight (groups of 32 weights with a 16-bit scale), used **only to rank the neurons**; the
  neurons that are kept are computed from the original BF16 weights.

**Criterion, fixed before the run:** a predictor passes if, with at most 55% of the neurons kept, the output of the expert is at most 15% off (the oracle is
about 9%; an expert output 10% off was not measurable in the next word in PERF-118, 22% off cost +5.6%) and at most 70% of the bytes of the expert are read.

## Result: one predictor passes

With 55% of the neurons kept (mean over the 4,818 calls; "read" counts the summary and the kept rows and columns over the bytes of the expert):

| Predictor | Size | Read | Output error | Energy held |
|---|---:|---:|---:|---:|
| Oracle | - | 55.0% | 9.3% | 99.0% |
| **Low-bit copy** | **3 bits** | **69.6%** | **12.1%** | **98.4%** |
| Low-bit copy | 4 bits | 73.8% | 10.1% | 98.9% |
| Low-bit copy | 2 bits | 65.4% | 18.1% | 96.3% |
| Low-bit copy | 1 bit | 61.3% | 30.4% | 89.5% |
| True gate | - | 70.0% | 24.1% | 93.8% |
| Partial input | 512 entries | 71.7% | 23.3% | 93.8% |
| Partial input | 256 entries | 63.3% | 32.4% | 88.2% |
| Weighted low rank | rank 128 | 67.5% | 30.8% | 89.1% |
| Plain low rank | rank 128 | 67.5% | 37.9% | 83.7% |
| Fixed profile | - | 55.0% | 44.4% | 78.2% |
| Random | - | 55.0% | 64.3% | 55.2% |

**The 3-bit copy at 55% kept meets both limits** (12.1% against 15%, 69.6% against 70%) and is the only predictor that does; 2 bits misses the error limit,
4 bits the read limit, and nothing else comes close. At fewer neurons kept (40%): 4 bits 17.5% off reading 58.8%, 3 bits 19.3% reading 54.6%, 2 bits 25.2% reading
50.4% (the oracle 16.9%). At 75% kept: 3 bits 6.1% off reading 89.6%, 2 bits 11.0% reading 85.4%, the true gate 10.0% reading 83.3% (the oracle 3.0%).

Why the others fail: the neurons that matter **change with the token**, so a fixed profile of an expert (the average of its neurons) is far from the per-token choice (44% off, against 9% for the oracle and 64% for chance); which neurons are large depends on `silu(gate) x up`, so the gate alone misses them (24%); and a few large entries of the input
carry the gate and up of a neuron only roughly (23% with a quarter of them). A copy at 3 bits keeps every weight at a coarse precision, so every neuron's gate and
up are seen, coarsely, and that is enough to rank them for a threshold at about the middle (an explanation, not a measurement of its own).

## What it would save, and what it costs

- **Bytes**: the copy is 14.6% of the expert (two matrices at 3.5 bits against the 16 of BF16 and a third matrix), the kept neurons 55% of the rest:
  69.6% read, 30.4% saved. Of the 11.9ms per token the busiest owner reads with every expert on two owners (PERF-116) that is at most **3.6ms of 34ms (+12% tokens per
  second)**, and 5.8ms of 41ms (+16%) without the second owners. These are bounds: they count bytes, not the decoding of the copy, the choice of the
  neurons, or the irregular reads of the survivors, which the kernel decides.
- **Memory**: the copy is extra (+14.6% of an expert), and the down projection has to be stored neuron by neuron (a transposed copy) for the columns of the kept neurons
  to be read contiguously.
- **Quality**: the expert's output is 12% off, between the free zone and the +5.6% of PERF-118 (22% off); the cost in the next word of this kind of error was not
  measured and is the test that decides.
- **Exactness**: the result is not bit-identical to the exact path. It is an approximation whose cost can be measured, as in PERF-118.

## Limits

One text, six of 16 layers, 24 of 1,024 experts, up to 256 held-out calls per expert; the error is that of the expert's output and not of the next word; the byte
counts are an upper bound on the gain and do not include the extra memory; the quantizer is the plainest (groups of 32, uniform levels, midpoints) and a better one
would do better; the criterion was met by small margins on both limits (12.1% against 15%, 69.6% against 70%). 36.8 minutes from launch to verified cleanup (compute
upper bound about USD0.75); the first launch of this kit stopped at launch because the cloud login had expired, its stack was running about 25 minutes (about USD0.5) and was
deleted by hand and verified; the credit gate was checked before launch (USD123.66 remaining, estimated unposted spend USD47.13, campaign at most USD5.90); billing is not
final and this is not an invoice. Cleanup verified for both launches: no instance, no volume, no stack, temporary role deleted.
