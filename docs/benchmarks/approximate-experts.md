# Leaving out the small neurons of an expert: free up to 1% of the energy, then it costs

2026-11-01, indexed as [PERF-118](performance-index.md). [PERF-115](activation-census.md) counted how much of an expert could be left out and how
far one expert's output moves; it did not measure what matters, the logits. [ADR 0079](../adr/0079-approximate-experts-end-to-end.md) measures
that end to end: the same text through the same four-node mesh with the smallest entries of the activation and of the input of every expert set to
zero at eleven settings, and the cost of each next word under the model compared position by position with the exact run. The exact path is not
changed; the approximation is a laboratory switch of the owners. Machine-readable summary:
[approximate-experts-results.json](approximate-experts-results.json); raw files stay in ignored local storage.

## What was run

Four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)`, original BF16 OLMoE, persistent TLS, split layout, kit revision `919e92b`, the owners restarted for each setting. A
session peer on node 0 scored **2,240 positions** of a text: 40 chunks of 64 tokens, the first 8 of each the prompt and the next 56 fed back as they
are in the text (teacher forcing), recording for each of the 56 the cost `-log p(word)` and the model's top choice. The text is one in twelve of the
sentences of the project's own documents (`benchmarks/teacher-text.py`, 39,892 bytes, sha256 in the results), so it is
technical prose cut into pieces: its absolute perplexity (293) means nothing, and every setting scores the same positions, which is what the
comparison needs. At each setting every expert call sets to zero, before the projections, the smallest entries of its **input** (what gate and up read)
and/or of its **activation** (what down reads) that together hold the given share of the energy (sum of squares): 0.1%, 1%, 5%, 10%, 20%. Zeroing is not
skipping: nothing is read faster, this measures quality. The setting is reported by every owner and checked against what was asked.

## Result 1: exact is exact, and the activation is free up to 1%

The two runs of the exact setting, first and last, are **identical to the bit** (every cost and every top choice of 2,240 positions).

| Left out | Neurons / entries dropped | Cost per word vs exact (paired, ± standard error) | Perplexity over exact | Same top choice as exact | Expert bytes not read, at most |
|---|---:|---:|---:|---:|---:|
| Exact | - | 5.682 nats | 1.000 | 100% | - |
| Activation 0.1% | 25.6% of neurons | -0.0014 ± 0.0022 | 0.9986 | 96.2% | 8.5% |
| **Activation 1%** | **46.3%** | **+0.0016 ± 0.0043** | **1.0016** | **91.5%** | **15.4%** |
| Activation 5% | 67.1% | +0.0546 ± 0.0090 | 1.056 | 81.1% | 22.4% |
| Activation 10% | 77.1% | +0.1198 ± 0.0127 | 1.127 | 73.8% | 25.7% |
| Activation 20% | 86.9% | +0.3070 ± 0.0203 | 1.359 | 60.6% | 29.0% |
| Input 1% | 30.3% of entries | +0.0545 ± 0.0128 | 1.056 | 86.5% | 20.2% |
| Input 5% | 49.1% | +0.0589 ± 0.0130 | 1.061 | 79.0% | 32.7% |
| Input 10% | 60.1% | +0.1399 ± 0.0187 | 1.150 | 67.7% | 40.1% |
| Activation 5% and input 5% | both | +0.0850 ± 0.0135 | 1.089 | 75.2% | 55.1% |

**Leaving out the neurons that hold the smallest 1% of the energy of the activation, 46% of them, cannot be told from exact in the cost of the next
word** (+0.16% of perplexity, ± 0.4%); 5% costs +5.6% and the cost then grows steeply. The input side is worse: 1% of its energy already costs
+5.6%. At the same cost the activation side leaves out more (5%: 22.4% of the bytes at +5.6%, input 1%: 20.2% at +5.6%), and it is the only side that is
free anywhere.

## Result 2: the same cost does not mean the same words

At the free setting (activation 1%) the model's top choice differs from the exact run's in 8.5% of the positions, at 0.1% in 3.8%; the share of positions
where the top choice is the word of the text stays at 18.6-18.9% (18.7% exact). The probabilities it gives to the real words are as good on average
but spread differently: a generation (always the top choice) would not be the exact run's. Whether that matters is a decision about what the mesh
promises, not a number this test can give.

## Result 3: what it could save, and what it takes

- **Nothing was read faster**: a scored position takes 0.0400 s exact and 0.0416-0.0437 s with the approximation (the work of finding the entries to
  zero), so the speed of any real version is a separate measurement.
- **Without knowing the active neurons in advance**, only the down columns can be skipped (gate and up must be read to find the activation): at 1%
  at most 15.4% of an expert's bytes, at most 2.9ms of the 19.0ms per token the busiest owner reads (PERF-114), 1.8ms of the 11.9ms with every expert on
  two owners (PERF-116): 5% of a token of 34ms, for a kernel that skips columns, and for words that differ in 8.5% of the positions.
- **With a cheap and exact prediction of which neurons are active**, a neuron left out is a row of gate, a row of up and a column of down: 46.3% of an
  expert's bytes at 1%. That is an upper bound, with the oracle of this test (the entries are chosen from the true values); the measure that decides
  whether it can be approached is how well a summary much smaller than the gate predicts the active neurons ([ADR 0081](../adr/0081-activation-weighted-low-rank.md)).

## Limits

One text of 2,240 positions (40 chunks), technical prose of the project's documents; the standard errors are over positions and adjacent positions of a
chunk are not independent, so they are optimistic. One run per setting (the exact path is deterministic, the approximation too). The entries to leave
out are chosen from the true values of each call (an oracle, which no real version has) and zeroed, not skipped. The savings are bounds computed from
PERF-115, not measured. Laboratory owners, Linux only, no Windows end-to-end run. 46 minutes from launch to verified cleanup (compute upper bound about
USD0.94); the first launch of this campaign (23.5 minutes, about USD0.48, it also ran the spectrum census of PERF-117) scored the text and then stopped,
because the report of the session peer indexed an empty list (fixed), so its scores were lost; the credit gate was checked before launch (USD123.66
remaining, estimated unposted spend USD43.95, campaign at most USD6.34); billing is not final and this is not an invoice. Cleanup verified for both
launches: no instance, no volume, no stack, temporary role deleted.
