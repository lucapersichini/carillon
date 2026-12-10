# Weighting the low rank by the real inputs helps, and does not find the active neurons

2026-11-01, twenty-eighth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-119](performance-index.md). [PERF-117](spectrum-census.md) closed the forms of the weights alone (low rank, Toeplitz, circulant);
[PERF-118](approximate-experts.md) showed that about half of an expert's neurons can be left out of an expert call without a measurable change in the
next word, if one knows which. The owner's question behind both: is the dense matrix, read in full for every token, the only way to hold and use these
numbers? [ADR 0081](../adr/0081-activation-weighted-low-rank.md) asks it of the inputs the model really produces: how good is a low-rank product when it is
fitted on them, and can a summary much smaller than the gate tell which neurons will be active? Machine-readable summary:
[weighted-low-rank-results.json](weighted-low-rank-results.json); raw files stay in ignored local storage.

## What was run

Four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)`, original BF16 OLMoE, kit revision `8c1f539`. A session peer on node 0 scored 12,288 tokens of the project's own documents
(192 chunks of 64, the first 8 the prompt, the next 56 fed back as in the text; 10,752 scored positions) and, while it did, added up `x x^T` for the
inputs of the query, key and value projections (the normalized hidden state before attention, decode steps) and of the gate and up projections of
every expert (the one before the experts) at layers 0, 3, 6, 9, 12 and 15, in f64. **Even chunks are the fitting half and odd chunks the held-out half**
(5,280 inputs or more at every place in each). It also kept 512 expert calls per layer from the held-out half with the experts the router chose
(3,072). Then the coordinator of the same node ran the census for 211 seconds on four threads: for q, k, v and for the gate and up of experts 0, 21, 42 and
63 at those layers (66 matrices) the best rank-`k` product **for the fitting inputs** (SVD of `W S^(1/2)`, `S` the second moment plus a ridge of 0.001 of
its mean eigenvalue), its error **on the held-out inputs** next to the plain SVD of `W`, and, for the sampled calls, how well summaries of the gate and up
pick the neurons to compute. The output and down projections are not covered: the session peer does not see their inputs.

## Result 1: the inputs are not low-dimensional

How many of the 2,048 directions hold 90% and 99% of the energy of the inputs of a place:

| Place | Layer 0 | Layer 3 | Layer 6 | Layer 9 | Layer 12 | Layer 15 |
|---|---:|---:|---:|---:|---:|---:|
| Attention input, 90% | 211 | 710 | 764 | 781 | 675 | 689 |
| Attention input, 99% | 841 | 1,635 | 1,680 | 1,687 | 1,619 | 1,628 |
| Expert input, 90% | 798 | 1,047 | 1,032 | 937 | 875 | 811 |
| Expert input, 99% | 1,475 | 1,802 | 1,806 | 1,770 | 1,732 | 1,704 |

Only the attention input of layer 0 is concentrated (211 directions for 90%; its largest direction holds 34%). Everywhere else 90% of the energy takes
a third to a half of the directions, and 99% most of them. A low-rank product has little to gain from where the inputs are not.

## Result 2: the weighted product is better, and the experts still do not compress

The error of the rank-`k` product on the held-out inputs, as the share of the output energy left (the square of the relative error of the output, like
`1 - E(k)` of PERF-117) and, in brackets, the relative error of the output itself; medians over the matrices of a kind; bytes are those of the two factors
over the matrix:

| Kind | Bytes read | Weighted product | Plain SVD of `W` | Energy error, weighted over plain |
|---|---:|---:|---:|---:|
| q (2,048 x 2,048) | 12.5% | 8.7% (30%) | 19.4% (44%) | 0.46 |
| | 25% | 4.7% (22%) | 10.6% (33%) | 0.46 |
| | 50% | 1.8% (13%) | 3.7% (19%) | 0.47 |
| k | 12.5% | 9.0% (30%) | 18.4% (43%) | 0.46 |
| | 25% | 5.2% (23%) | 10.5% (32%) | 0.46 |
| | 50% | 2.0% (14%) | 4.4% (21%) | 0.46 |
| v | 25% | 22% (47%) | 39% (62%) | 0.56 |
| | 50% | 11% (33%) | 20% (45%) | 0.49 |
| Expert gate (1,024 x 2,048) | 18.8% | 22% (47%) | 32% (56%) | 0.70 |
| | 37.5% | 13% (36%) | 20% (45%) | 0.65 |
| | 75% | 4.8% (22%) | 7.9% (28%) | 0.62 |
| Expert up | 18.8% | 37% (61%) | 52% (72%) | 0.68 |
| | 37.5% | 22% (47%) | 34% (58%) | 0.63 |
| | 75% | 8.2% (29%) | 13% (37%) | 0.61 |

Fitting on the real inputs lowers the energy error to 0.46-0.76 of the plain SVD's (the output error by 13-32%), and the gain is the largest for q and k.
It does not change the picture of PERF-117 for the experts: a product that reads 75% of an expert matrix is still 22% (gate) and 29% (up) off in the
output, before the activation and the down projection add theirs. For scale (PERF-115 and PERF-118): an expert output 10% off was not measurable in the
next word, 22% off cost +5.6%. The q and k projections are the most compressible (25% of the bytes, 22-23% off in the output; layer 0 is exact at that rank, the
other layers 3.9-5.7% of the energy); what an error of that size in q and k does to the next word was not measured.

## Result 3: a cheap summary does not find the active neurons

For the sampled calls (2,139 expert calls of the four sampled experts): keep a share of the 1,024 neurons chosen by a score, compute the expert from them
with the true activations, and compare its output with the full one. "Oracle" ranks by the true `|silu(gate) x up|`, which no real version has. Reading is
the summary plus the rows and columns of the neurons kept, over the bytes of the expert:

| Neurons kept | Predictor | Read | Output error | Energy held |
|---|---|---:|---:|---:|
| 55% | Oracle | 55.0% | 9.4% | 99.0% |
| | True gate, then up and down of the kept | 70.0% | 24.2% | 93.6% |
| | Weighted low-rank gate and up, rank 128 | 67.5% | 31.1% | 88.6% |
| | Weighted low-rank, rank 64 | 61.3% | 37.3% | 83.7% |
| | Plain low-rank, rank 128 | 67.5% | 38.0% | 83.2% |
| | Random | 55.0% | 64.1% | 55.1% |
| 75% | Oracle | 75.0% | 3.1% | 99.9% |
| | True gate, then up and down of the kept | 83.3% | 10.2% | 98.8% |
| | Weighted low-rank, rank 128 | 87.5% | 20.9% | 94.7% |
| | Weighted low-rank, rank 64 | 81.2% | 25.7% | 92.0% |
| | Plain low-rank, rank 128 | 87.5% | 26.0% | 92.0% |
| | Random | 75.0% | 46.8% | 74.9% |

(25% and 40% are in the results file: the oracle is 29% and 17% off, the best summary 49% and 39%.) The oracle at 55% is the PERF-118 setting that cost
nothing measurable (9.4% against 9.8% in PERF-115), and no summary comes near it: even the **true gate** misses (24% against 9.4%), because the size of a neuron
is `silu(gate) x up` and the gate alone ignores the up; the low-rank summaries are worse, and weighting them by the inputs helps (31% against 38% at rank 128)
without closing the gap. By the cost scale of PERF-118 a summary 31% off is where leaving out 10% of the energy costs +12.7%, for 32% fewer bytes.
The one choice that reaches the free zone (10% off) is the true gate at 75% kept, which saves 16.7% of the bytes, the same as skipping the down columns
after reading everything (15.4%, PERF-118). That mapping is a guide, not a measurement: the errors of a wrong selection are not those of zeroing the
smallest entries.

## What this means

- **The matrix is a convention, and for these trained weights the numbers do not hide a cheaper linear form.** Not low rank (with or without the inputs),
  not Toeplitz or circulant, no duplicates, no lossless gain beyond 34%; the inputs are spread over most directions. What is real is the sparsity of the
  activation (PERF-118: 46% of the neurons are not needed for the next word), but a linear summary does not say which, so the dense form is read in full to find out.
- **Open, and not tried here**: a *learned* predictor of the active neurons (a small network trained on the activations of the model, as in the published
  work on contextual sparsity), hashing of the rows, lower precision of the weights (the best-established way to read fewer bytes, never tried here because
  the rule was the original BF16), and models trained or distilled into a structured form. None is a measurement of this campaign; each needs data or training.
- For one user the exact lever remains the placement (PERF-116): 29.4 tokens per second with every expert on two owners.

## Limits

One text (12,288 tokens of the project's documents, technical prose), the held-out half is alternate chunks of the same text and not an independent one;
six of 16 layers and four of 64 experts; the second moment is that of all tokens at the layer, not of those the router sends to one expert; the ridge was
fixed at 0.001 and not tuned; predictor ranks 16 to 128 and a selection by magnitude only; the up/gate errors are those of `W x`, not of the expert; the
effect of q and k errors on the next word and the next-word cost of a wrong selection were not measured. 33.6 minutes from launch to verified cleanup
(compute upper bound about USD0.69); the credit gate was checked before launch (USD123.66 remaining, estimated unposted spend USD45.46, campaign at most
USD5.90); billing is not final and this is not an invoice. Cleanup verified: no instance, no volume, no stack, temporary role deleted.
