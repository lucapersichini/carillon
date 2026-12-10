# On the nodes' AMD cores a second token costs a quarter of a call more, a group of four tokens a decode is slower than a group of two, and the memory is the floor

2026-11-03, forty-fourth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-136](performance-index.md). The first test of [ADR 0096](../adr/0096-several-users-at-once-what-is-tested.md): `split12-bench --expert-tokens`, one expert of the real shape (authored weights, the 12-bit split layout) called with 1, 2, 4, 8 and 12 tokens at once, on three `4 vCPU / 32 GiB (AMD EPYC 9R14)` (AMD EPYC 9R14, four cores, AVX-512 present, Linux) at once. No model, no network.
The laptop had said two tokens cost about one call and could not say whether the nodes' memory agrees. Machine-readable summary: [expert-tokens-curve-results.json](expert-tokens-curve-results.json); the three nodes' raw files stay in ignored local storage.

## What was run

The bench built from the committed tree (`0b07ee7`, musl, sha256 `86b343d0b306…`), run on each of the three nodes at the same time: a bank of 16 experts (150 MB, read from memory, as an owner's experts are) and a bank of one (cached), 1, 2 and 4 threads, 31 rounds each, the split kernel with groups of 2, 3 and 4 tokens a decode timed in the same process with the rounds interleaved (the engine's switch `set_token_group`; every result is bit-identical for any group).
A first launch stopped before it created anything in the cloud: I had put one node in the plan and the pilot allows 3, 4, 8 or 16 for these runs; no role, no stack, cost zero. The second ran on three nodes.

## Result: milliseconds a call, bank of 16 experts, 4 threads (median of three nodes; the range between nodes is under 3%)

| Tokens | group 2 | per token | group 3 | group 4 | plain BF16 | predicted (group 2) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | **0.280** | 0.280 | 0.270 | 0.265 | 0.376 | 0.36 |
| 2 | **0.353** | 0.176 | 0.344 | 0.341 | 0.437 | 0.36 |
| 4 | **0.515** | 0.129 | 0.539 | 0.551 | 0.663 | 0.63 |
| 8 | **0.928** | 0.116 | 0.991 | 1.081 | 1.219 | 1.23 |
| 12 | **1.395** | 0.116 | 1.582 | 1.669 | 1.789 | 1.83 |

One token takes 0.28 ms, which is 33 GB/s over the 9.4 MB of the expert: the memory of the node, the figure PERF-111 found. **The second token costs 26% of a call** (0.353 against 0.280), the fourth 84% in all, the eighth 3.3 calls. Read once, two coinciding calls cost 37% less than two separate ones (0.353 against 0.560), four calls 54% less (0.515 against 1.12), eight 59% less.
With 1 thread the second token costs 65% (0.581 against 0.351) and with 2 threads 45% (0.407 against 0.281): the more threads share the weights, the more the memory dominates and the cheaper the extra tokens.
Cached (a bank of one): one token 0.161 ms and from the second token on 0.10 to 0.11 ms a token at 4 threads, so a call read from memory is 1.7 times as slow as one read from the cache.

### Groups of three and four tokens a decode

The group of two is the kernel as it is. At 4 threads, bank of 16: group 4 is 7% slower at 4 tokens, 16% slower at 8 and 20% slower at 12, group 3 5%, 7% and 13% slower; at 1 thread, group 4 is 40% slower at 4 tokens. Cached, it is as slow as the laptop showed. **On the nodes' cores more tokens a decode is worse, not just no better: the group stays at 2.**

## Against the prediction written first (ADR 0096)

| What | Predicted | Measured |
|---|---|---|
| Time of a call, 4 threads, 1 / 2 / 4 / 8 / 12 tokens | 0.36 / 0.36 / 0.63 / 1.23 / 1.83 ms | **0.28 / 0.35 / 0.52 / 0.93 / 1.40 ms**: the nodes are 20% faster than I assumed (compute 0.11 ms a token, not 0.15) |
| The second token costs at most a quarter of a call (55%) | time of 2 at most 1.25 times that of 1 | **1.26**: a hair over my line, so by my rule "open", in effect the favourable case |
| Cached, from the second token | 0.1 to 0.2 ms a token | 0.10 to 0.11 |
| Groups of 3 and 4 within 8% of group 2 (80%) | yes | **no: 5% to 20% slower** from 4 tokens on |

By the rule written beforehand: the grouping arm of the second test runs either way; reading an expert once for two users is a favourable case (a quarter of a call for the second token); a group of 3 or 4 tokens a decode is not at least 10% faster, so the engine's group is not raised.

## What it means

- **The gain from reading an expert once is real on the nodes** (37% of two coinciding calls, 54% of four), more than the laptop said. How often calls coincide is the other half; the queue model, with this curve in place of the assumed one, still sees nothing it can resolve up to eight users (0.53 against 0.53 for four users, 0.24 against 0.23 for eight, to within the noise), because calls for the same expert rarely meet in a queue. The measure of it is the grouping arm of the several-users campaign.
- **Compute is a quarter of what the cores can do**: 0.11 ms a token over 4 threads is about 0.45 ms a token and thread for 786,000 vector multiply-adds, about 1.7 billion a second, a quarter of two per cycle. The nodes have AVX-512, which the kernel does not use; a 512-bit version with the same partial sums (two accumulators of 16 lanes where there are four of 8) can give the same bits. It would help the batched work (the prompt, several users, a long context) and not a single-token call, which is at the memory's floor. Not tested; not possible to test on the laptop, which has no AVX-512.
- **The memory is the floor for one token** (0.28 ms, 33 GB/s): fewer bytes per token (low-bit weights) is what moves a single call, as the model said.

## Limits

Authored weights of the real shape, not the model's experts; one bench loop on idle nodes, not an owner under load; one CPU family; three nodes whose results agree to under 3%. The gate counted only what cloud had not shown yet (owner decision 2026-11-03): USD99.96 shown, 44.06 not yet taken off, 55.90 against 8.02 needed for an envelope of USD4.01.
One launch, 10.6 minutes from launch to verified cleanup (11.5 from the temporary role): compute, disks and endpoints at most USD0.17, billing not final, not an invoice. Cleanup verified twice (the supervisor's record and a separate read of the account: no instance, volume, endpoint or stack, temporary role deleted).
