# The attention by heads over the owners is exact and 1.28 times faster per token; verifying guessed tokens costs 17 to 21 ms a row and wins only on text that repeats verbatim: 70 tokens a second is not reached

2026-11-07, [ADR 0100](../adr/0100-seventy-tokens-a-second-for-one-user-heads-over-the-owners-several-tokens-a-pass-cpu-kernels.md) (plan, prediction and rule written before the launch). Machine-readable summary: [qwen3-heads-and-guesses-results.json](qwen3-heads-and-guesses-results.json).

## What was run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` nodes (the ring of step 7), the exact BF16 weights delivered once, every expert on two owners; three blocks of owners restarted between them, 22 rounds of 8 generations of 32 tokens, nothing scored. The first launch of the day lost an instance to an internal error of cloud (`Server.InternalError`) while the stack was being created, before any work; the stack deleted itself, the kit's cleanup was verified, about USD 0.1 was spent, and the same plan was launched again. The second launch took 60 minutes from the request of the stack to the verified cleanup (staging 37 minutes, the 22 rounds 20, the collection and the cleanup 4).

- **control** (the exact way: the session peer computes the attention, the owners give the rows of q, k, v): 1 round.
- **heads** (the owners serve two of the 32 query heads of every layer with the key and value head they read and the columns of the output matrix that read them back, in BF16; the session peer adds the sixteen parts and keeps no cache): the plain heads on five prompts (prompt 0, a plain completion, and four kinds of text: code, a list, a quotation, prose); `K = 5` guessed tokens a pass from the text's own repetitions on the same five; `K = 8` on the code; the replay (from the second generation of a round the guesses are the first generation's tokens, so every guess is right) at `K = 2, 4, 8, 15`; and 8 users with `K = 5`. 16 rounds.
- **both** (the same owners with their heads as `4,4,5,5` copies and the experts as the `4/5` copy): plain on the code, `K = 5` on the code and on the prose, the replay at `K = 5`, 8 users with `K = 5`. 5 rounds.

## Result

**The text is exact.** The text of the plain heads equals the control's, token for token (prompt 0), and the text of every run with guessed tokens equals the plain heads' on the same prompt: 12 of 12 (`K = 5` on five prompts, `K = 8`, the four replays, and the two runs with the copies), on the real weights. The logits are not bit for bit the control's (the sum of sixteen parts rounds differently), which is expected.

**Speed**, tokens a second of each user (a token is the window over the 256 generated, the prompt step included, which is long for the long prompts: 53 and 54 tokens for the code and the quotation) and the decode step (the median time of one token after the prompt):

| | tokens a second | decode step | prediction |
|---|---:|---:|---|
| control (exact) | 14.00 | 63.5 ms | 14 to 15: inside (step 7 read 14.26) |
| plain heads, BF16, prompt 0 | 16.94 | **49.5 ms** (20.2 a second) | 26 to 30: **below** |
| plain heads, prompt 8 / 9 / 10 / 11 | 9.80 / 12.11 / 9.82 / 16.48 | 50.9 / 50.5 / 50.7 / 50.6 ms | |
| plain heads with the copies, code | 11.60 | **42.9 ms** (23.3 a second) | |

The attention by heads takes the decode step from 63.5 to 49.5 ms (1.28 times) and the copies on top to 42.9 ms (1.48 times the control).

**Guessed tokens from the text's own repetitions** (`K = 5`, block heads): the tokens a pass keeps and the share of the guesses the model confirms.

| prompt | tokens a pass | confirmed | tokens a second | over the plain heads |
|---|---:|---:|---:|---:|
| plain completion | 1.48 | 28% | 15.76 | 0.93 |
| code (`K = 8`: 1.72, 8.43) | 1.72 | 23% | 9.61 | 0.98 |
| list | 1.24 | 11% | 9.87 | 0.82 |
| **quotation** | **5.17** | **100%** | **16.04** | **1.63** |
| prose | 1.07 | 12% | 15.05 | 0.91 |

A guess from the text's own repetitions is right only where the text repeats itself verbatim (the quotation repeats its opening and every guess is confirmed). On the other four it keeps 1.1 to 1.7 tokens a pass, below the 2.8 a pass has to keep to break even with the plain heads (see below), so the speed falls to 0.82 to 0.98 of the plain heads'. Predicted for prose: 1.3 to 1.8 tokens a pass, read 1.07: below.

**What a pass of `K + 1` rows costs** (the replay, every guess right; the pass time is read from the generations: the replay generations less the prompt step, over their passes; the p95 of the step times, where the passes are the largest gaps, is the check):

| rows in a pass | pass | over one token | per extra row | attention exchange, per layer call | tokens a pass (replay) | ceiling, tokens a second |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 49.5 ms | 1 | | about 450 to 530 us | 1 | 20.2 |
| 3 | 91.2 ms | 1.84 | 20.9 ms | 776 us | 2.82 | 30.9 |
| 5 | **119.5 ms** (p95 139.5) | **2.41** | 17.5 ms | 941 us | 4.43 | 37.1 |
| 9 | 179.2 ms | 3.62 | 16.2 ms | 1,263 us | 7.75 | 43.2 |
| 16 | 302.5 ms | 6.11 | 16.9 ms | 1,497 us | 15.5 | 51.2 |
| 6 (with the copies) | 82.6 ms | 1.93 (of 42.9) | 7.9 ms | | 5.17 | **62.6** |

Predicted for 5 rows: 45 to 55 ms; read **119.5**: above, by more than a factor of two. **The cost of a pass grows in proportion to its rows** (16 to 21 ms a row in BF16, 8 with the copies): a pass of 5 rows has to keep 2.4 tokens to break even, and one of 9 rows 3.6. Even with every guess right the ceiling is 37 tokens a second in BF16 at 5 rows and 62.6 with the copies at 6.

**The attention exchange** (the session peer's wall time of one ask of the sixteen owners, per layer call, plain heads, one token, prompt calls included): 457 to 741 us, 528 on prompt 0 (predicted: 164 for the exchange and 157 for the arithmetic). The owners report 112 us of arithmetic a row (BF16) and 113 with the copies (the copies' arithmetic is not smaller: the heads' arithmetic is not the cost of the layer). Of a decode step of 49.5 ms, the attention exchange is about 21 ms and the experts, the router and the head about 29 (derived from the exchange time above, 48 layers of about 430 us; not read apart).

**Eight users together** (`K = 5`): 59.5 tokens a second with the BF16 heads and 74.7 with the copies, against 54.6 for the exact model and **100.7 for step 7's CD** (the attention computed on the session peers): the owners' CPUs are shared by eight users' attention, and the attention by heads is slower in aggregate than keeping it on the session peers.

**Owners**: anonymous memory 5.6 to 5.8 GiB (heads in BF16), 2.9 to 3.3 GiB with the copies of the experts; the K/V caches of the sessions were all closed at the end (`open_sessions` 0 on every owner).

## The rules written before

(a) A pass of 5 rows above 1.6 times the single-token step: **2.41, yes** (the experts and the work per row dominate; build the multi-token expert path). (b) Fewer than 2 tokens a pass on prose: **1.07, yes** (a better draft is needed). (c) An exchange above 250 us a layer at one token: **457 to 741, yes** (the dispatch and the network of the hub, not the arithmetic). (d) The owners' arithmetic above 100 us a layer with the copies: **113 a row, yes**. Target 70 tokens a second: **not reached** in any round; the best reading with real guesses is 16.0 (the quotation), the best with every guess right 32.3 in BF16 and 15.3 with the copies on a 53-token prompt.

## Limits

**The owners computed their heads on one thread** in this launch (a defect found afterwards; see the ADR): the exchange and the pass costs above are those, and the arithmetic of the owners is about twice what four threads give at the same widths on a laptop (564 us against 320 for one row in BF16).

One ring, one launch, three blocks, 8 generations of 32 tokens per round, prompts of 5 to 54 tokens (the long prompts' speed is dominated by the prompt step: the decode step is the figure to compare), one hour, about USD 6.2 by the kit's count (the failed first launch about USD 0.1). The pass time is derived from the generations' wall time (the step times of a run with guesses are polluted by the work of reporting a token and are not used). Not an invoice.
