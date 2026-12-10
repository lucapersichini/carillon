# With the experts at 4 bits one user runs 1.28 times faster, and the plain quantizer costs 6.6% of perplexity; at 3 bits 1.30 times and 25%, at 2 bits 1.33 times and a factor 2.07: none keeps the model

2026-11-04, forty-eighth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-141](performance-index.md). The second test of [ADR 0097](../adr/0097-low-bit-weights-what-is-tested.md): what OLMoE loses on real text, and what one user gains in speed, when every expert is computed from a copy of its weights at 4, 3 or 2 bits. The first test ([PERF-140](low-bit-expert.md)) measured one expert on authored weights. Machine-readable summary: [low-bit-quality-and-speed-results.json](low-bit-quality-and-speed-results.json); the raw files stay in ignored local storage.

## What was run

Four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)`, the original BF16 OLMoE in the 12-bit split layout, every expert on two owners, the glibc set (the default), persistent TLS, the binaries of the committed tree `d13ef21` (documents only since). The kit is the current kit of the ring of four (PERF-133), with the settings below added; it replaces a copy of the PERF-118 kit that failed four times in the preparation (see the limits).
At each of five settings the four owners were restarted, a session peer on node 0 scored the **same 2,240 positions of the same text as [PERF-118](approximate-experts.md)** (40 chunks of 64 tokens, the first 8 of each the prompt, the other 56 fed back as they are in the text) and recorded for each the cost `-log p(word)` and the model's top choice, and then one user generated 8 times 32 tokens with each of three prompts (the speed, on nodes 0, 1 and 2). The settings: **exact, 4 bits, 3 bits, 2 bits, exact again.** At 4, 3 and 2 bits every expert of the 16 layers (gate, up and down, one token or several) is computed whole from a copy at that many bits a weight: groups of 32 weights, one 16-bit scale, uniform levels, the input at 16 bits; the attention, the dense matrices and the head stay BF16. The owners kept their BF16 weights as well, so the memory is not saved here; what is measured is the speed of computing from the copies. Each owner reported the setting and that it had built a copy of all 512 experts it holds (1.81, 1.58 and 1.01 GB at 4, 3 and 2 bits), and the job checked that the copies computed something (about 108,000 calls an owner in each setting).

## Result 1: the exact runs are exact, in two campaigns

The two exact runs are **identical to the bit** (every cost and every top choice of 2,240 positions), **and identical to the exact run of PERF-118** (maximum difference between the costs of a position: 0.0), which ran on a ring of four without second copies and the musl build on 2026-11-01. The six exact speed runs have the logits of the earlier campaigns (6 of 6).

## Result 2: the quality

Cost of a word under the model, paired against the exact run over the same 2,240 positions (the exact run: 5.682 nats, perplexity 293 on this technical text, whose absolute value means nothing):

| Setting | Cost against exact (nats, ± standard error) | 95% interval | Perplexity over exact | Same top choice as exact | Top choice is the real next word |
|---|---:|---|---:|---:|---:|
| Exact | 0 | | 1.000 | 100% | 18.7% |
| **4 bits** | **+0.0635 ± 0.0145** | +0.035 to +0.092 | **1.066** | 82.4% | 18.2% |
| **3 bits** | **+0.2210 ± 0.0257** | +0.171 to +0.271 | **1.247** | 68.5% | 17.3% |
| **2 bits** | **+0.7281 ± 0.0381** | +0.653 to +0.803 | **2.071** | 43.0% | 14.1% |

## Result 3: the speed

Tokens a second of one user (three runs, one for each prompt), and the speed over the mean of the two exact settings (36.45):

| Setting | Prompt 0 | Prompt 1 | Prompt 2 | Mean | Over exact |
|---|---:|---:|---:|---:|---:|
| Exact | 37.23 | 35.45 | 36.61 | 36.43 | 1.00 |
| **4 bits** | 48.22 | 45.15 | 47.14 | **46.84** | **1.285** |
| **3 bits** | 48.67 | 45.41 | 47.63 | **47.24** | **1.296** |
| **2 bits** | 49.90 | 46.56 | 48.57 | **48.35** | **1.326** |
| Exact again | 37.37 | 35.54 | 36.53 | 36.48 | 1.00 |

The two exact settings agree to within 0.1%.

## Against the prediction written first (ADR 0097)

| What | Predicted | Measured |
|---|---|---|
| Exact runs identical, equal to PERF-118 | 95% | **yes** (difference 0.0) |
| 4 bits, cost against exact / perplexity / same top choice | +0.05 (0.015 to 0.15) / 1.05 (1.015 to 1.16) / 82% (70 to 92) | **+0.0635 / 1.066 / 82.4%** |
| 3 bits | +0.17 (0.06 to 0.5) / 1.19 (1.06 to 1.65) / 65% (45 to 80) | **+0.221 / 1.247 / 68.5%** |
| 2 bits | +1.5 (0.5 to 4.0) / 4.5 (1.65 to 55) / 20% (4 to 45) | +0.728 / 2.07 / 43% (in the ranges, less broken than I expected) |
| 4 bits keeps the model | 25% | **no** |
| 3 bits keeps the model | 5% | **no** |
| Speed of the exact runs | 36.5 tokens a second (33 to 40) | **36.45** |
| Speed over exact: 4 / 3 / 2 bits | 1.20 (1.05 to 1.45) / 1.28 (1.08 to 1.55) / 1.30 (1.08 to 1.60) | **1.285 / 1.296 / 1.326** |
| The two exact runs within 3% | 85% | yes (0.1%) |

The rules written beforehand:

- **Keeps the model** (a cost against exact of at most +0.03 nats, and the upper end of the 95% interval below +0.05): **no number of bits does.** 4 bits is the closest, at +0.0635 (interval +0.035 to +0.092).
- **Speed** (a number of bits that keeps the model, at least 1.10 times faster, goes on to the ring of sixteen): nothing goes on, because nothing keeps the model. The rule says a gain without the quality is not a result.
- So, as written: **low bits are not dropped; the next test is a better quantizer, at 4 and 3 bits, with the same method.**

## What it means

- **At 4 bits the plain quantizer loses a little, not nothing.** +6.6% of perplexity is about what leaving out the smallest 5% of the activation energy cost in PERF-118 (+5.6%); the same word is on top in 82% of the positions. At 3 bits the loss is +25% and the top word changes in a third of the positions, at 2 bits the perplexity doubles. Not the lossless 3.5 bits that the authors of the learned quantizer report: the plain one is the baseline, not the limit.
- **The speed is already there.** One user on four nodes runs **28.5% faster at 4 bits**, with the BF16 weights still resident. 3 bits adds 1%, 2 bits another 3%: below 4 bits the kernel and the rest of the token, not the bytes, set the time (as PERF-140 showed). So the choice of bits is a choice about quality, not about speed: 4 bits has nearly all of the gain.
- **What to try for quality, without losing the speed.** Three changes keep the same kernel and the same bytes or close: choosing each group's scale to minimize the squared error instead of the largest weight (nothing changes in speed), using more bits for the down matrix than for gate and up (3.5 bits on average, as in the authors' headline), and a shift (zero point) for each group. Groups of 16 cost half a bit more per weight. A learned rounding that compensates the error on real inputs is the strongest and the most work. Each is a setting of the same test.
- **The whole stack reproduces.** An exact run on the ring of four with second copies and the glibc build gives the same 2,240 costs, to the last bit, as the run on one copy of each expert and musl of three days ago.

## Limits

One text of technical prose cut into pieces (2,240 positions), one model, the plainest quantizer, the original OLMoE only; the speed is one user on four nodes with the BF16 weights still resident (the memory not saved, the ring of sixteen and several users not measured), three runs a setting. The text is scored with teacher forcing, so the quality is the next-word cost, not generation quality or any task.
**This campaign came after four failed launches**, all in the preparation and none in the test: the first three from a kit copied from the PERF-118 kit (a command that made executable two binaries the kit no longer shipped, an `init` sent without the musl set, a list of members in the old place) and the fourth stopped by me when the owner asked for the current kit with glibc. Each stopped within minutes and cleaned itself up (verified each time): USD0.23, 0.22, 0.39 and 0.11 at most. This launch: 39.2 minutes from the request of the stack to verified cleanup, compute, disks and endpoints at most USD0.86; billing not final, not an invoice. The credit gate counted only what cloud had not shown yet (USD93.97 shown, 51.16 not yet taken off, 42.81 against 11.34 needed for an envelope of USD5.67). Cleanup verified twice: the supervisor's record and a separate read of the account (no instance, volume or stack, temporary role absent).
