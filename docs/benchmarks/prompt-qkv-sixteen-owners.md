# The prompt's rows from sixteen owners are slower than from eight, and the owners' own time shows why: it is not where the time goes

2026-11-03, thirty-eighth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-129](performance-index.md). [PERF-128](prompt-qkv-from-owners.md) asked the first 8 owners for the prompt's query, key and value rows and got an exact 1.6%, and it explained the cost as the owners' computation
growing with the tokens, without having timed the owners. This campaign times them, and also asks all 16 owners for the prompt's rows, with half the rows each ([ADR 0090](../adr/0090-prompt-rows-from-all-sixteen-owners.md); the prediction and the rule were written before the run).
Machine-readable summary: [prompt-qkv-sixteen-owners-results.json](prompt-qkv-sixteen-owners-results.json); raw files stay in ignored local storage.

## What was run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (binaries and job at `27ea153`), original BF16 OLMoE, every expert on two owners (128 experts a node), the decode steps' query, key and value rows from the first 8 owners, the output projection on the session peer, the side-by-side paths, the profile on in every run. New: every owner counts, around the computation of each
request it serves and not around the network, the calls, tokens and time of its requests of one token and of several tokens, by matrix; and the first 16 owners each hold a sixteenth of the prompt's rows under identifiers of their own, besides the eighth of the first 8. Four settings, the owners restarted between them: the prompt rows from the
session peer's **own matrices**, from the **first 8 owners**, from **all 16 owners**, from the own matrices again; in each, one user generated 8 times 32 tokens, three repetitions on nodes 0, 1 and 2 with their prompts.

## Result: exact in all twelve runs; 16 owners are slower than 8, and 8 reproduce PERF-128

| Prompt rows from | Tokens per second (nodes 0, 1, 2) | Over the own matrices |
|---|---|---:|
| own matrices (first run) | 42.37, 41.01, 42.80 | |
| own matrices (second run) | 42.52, 41.54, 43.09 | |
| first 8 owners | 43.26, 42.43, 43.63 | 1.019, 1.028, 1.016 (mean **1.021**) |
| **all 16 owners** | **42.67, 41.98, 42.79** | **1.005, 1.017, 0.996** (mean **1.006**) |

16 owners over 8 owners, repetition by repetition: 0.986, 0.989, 0.981 (mean **0.986**). **All twelve runs give the logits of the earlier runs bit for bit.** The two own-matrices runs agree within 1.3% (1.003, 1.013, 1.007).
By the rule written beforehand (1.02 on average over the own matrices, no repetition below 1.00) **the sixteen-owner prompt rows are not adopted**: 1.006 on average, and one repetition below 1.00. The 8-owner setting was the control and it reproduced PERF-128 (1.021 against 1.016, the tolerance was 0.01).
Over the six repetitions of the two campaigns the 8-owner rows are 1.013, 1.017, 1.017, 1.019, 1.028, 1.016: 1.018 on average, every one above 1.01. The decision of PERF-128 (an option, not the default) was taken by its rule and is not changed here; I can propose a new rule if you want it as the default.

## Where the time goes (the prompt step of a generation, milliseconds; the profile of three repetitions)

| | Own matrices | 8 owners | 16 owners |
|---|---:|---:|---:|
| **the prompt's rows** | 34.9 | **19.8** | **27.3** |
| per layer | 2.18 | 1.24 | 1.70 |
| **the prompt step** | **105.7** | **91.0** | **98.3** |

A decode step is the same in the four settings (21.10, 20.98, 21.09, 20.91 ms). The absolute speed of this campaign is that of PERF-127 (about 42 tokens per second from the own matrices).

## What the owners spent (new in this campaign)

| A request of the rows | Owner's computation | The ask seen by the session peer, per layer |
|---|---:|---:|
| one token, 8 owners (a decode step) | 0.074 ms (slowest owner 0.081) | 0.31 ms (the round trip of a lane 0.20) |
| five tokens, 8 owners (the prompt) | **0.22 ms** (0.24) | **1.24 ms** (the round trip of a lane about 0.8) |
| five tokens, 16 owners | 0.28 ms (0.30) | 1.70 ms |

The owners' computation is **18% of the ask for the prompt's rows from 8 owners, and 24% of the ask of a decode step**. The rest, 1.0 ms a layer for the prompt and 0.24 for a decode step, is outside the owners' computation: sending the rows and receiving the answer, waking the threads and joining them on the session peer.
The round trip of a lane (the session peer's wait for one owner) is about 0.8 ms for the prompt and 0.2 for a decode step; the remaining 0.4 ms of the prompt's ask and 0.1 of a decode step's are on the session peer's side, outside any lane (the join and the vectors it builds); these two splits come from the lanes' own counters and a subtraction, and are rougher than the owners' counters.

## The prediction and what it said

**Hypothesis 1 (the owners' computation is most of the cost) is rejected; hypothesis 2 (the time is mostly outside it) holds.** The owners' time for the five-token request was predicted at 1.0 ms and is 0.22. With 16 owners it is 0.28, not 0.5: a sixteenth of the rows is 384 x 2,048 = 786,432 elements, under the 1,048,576 below which
a projection runs on one thread, so each owner probably computes its half on one thread where its eighth (1.57 million) could use several (I read the threshold in the code; I did not count the threads); it does not matter, because the computation is not the cost. What 16 owners add is more of what is outside it: twice the messages and twice the bytes sent (the same normalized rows go to every owner), 1.70 ms against 1.24.
The prediction of 0.75 ms a layer and 1.027 over the own matrices was wrong, and the sign of the difference between 16 and 8 owners was wrong.

## Correction to PERF-128

[PERF-128](prompt-qkv-from-owners.md) explained the extra cost of the prompt's tokens as the owners' computation, "a dot product per token". It was a guess, written because the owners were not timed, and it is wrong. The measurement it rested on stands: a one-token ask took 0.33 ms a layer and a five-token ask 1.23, about 0.22 ms a layer for each extra token as the session peer sees it.
But an owner's computation grows by 0.04 ms a token (0.074 ms for one token, 0.22 for five), a sixth of that. The rest of each extra token, about 0.19 ms a layer, is the cost of moving and joining it.

## What it means

- **The cost of asking is the cost of the message, not of the work.** A decode step asks 33 times (the rows and the experts of 16 layers, and the head); the owners' computation is a quarter of the rows' ask, and the experts' ask is mostly the owners reading experts (PERF-114). The next thing worth measuring is what a request costs outside the owners' computation:
  how much is serialization and encryption of 8 KB per token, how much the wake-up of the threads (a sleeping thread on a virtual machine can take tens of microseconds to wake, and every ask wakes seven on the session peer and one on each owner; this is a guess to test, not a measurement), how much the network card, how much the join. A tiny request and answer, with one, two, four, eight and sixteen tokens and with a thread that spins instead of sleeping,
  would say it in one short campaign.
- **For the candidate "more tokens in one pass"** (verifying several guessed tokens together): each extra token costs about 0.23 ms a layer in the rows' ask as the session peer sees it (0.19 outside the owners' computation, 0.04 in it), against 0.31 for the first: about a quarter less than asking token by token, far from free. The same measurement is needed for the experts' ask before the gain can be predicted.
- **The code stays.** `MESH_LAB_PROMPT_QKV=1` (8 owners) and `MESH_LAB_PROMPT_QKV_OWNERS=N` stay as options, off by default, and the owners' counters stay on (they cost two clock reads a request).

## Limits

One CPU family, three repetitions, one launch; prompts of four to six tokens; one user, so the owners were idle during the prompt (with several users their time for these rows competes with their experts, which this campaign does not measure). The owners' counters time the computation of a request, not its wait nor the network: the part of an ask that is not computation is the difference,
not a measurement, and the split between the lane's round trip and the session peer's own side is a subtraction over counters that were not designed for it. 31.4 minutes from launch to verified cleanup (compute, disks and endpoints at most USD2.74). The credit gate was checked before the launch (USD99.96 remaining, estimated unposted spend USD67.14, campaign at most USD13.53);
billing is not final and this is not an invoice. Cleanup verified: no instance, no volume, no endpoint, no stack, temporary role deleted (the supervisor's record and a separate read of the account).
