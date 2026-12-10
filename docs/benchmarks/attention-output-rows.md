# The attention output projection asked from the owners: 1.8% slower, the same logits to the bit; the idea is closed

2026-11-02, thirty-fourth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-125](performance-index.md). After [PERF-124](qkv-owners.md) the dense work that stays on the session peer was as big as the whole expert phase,
and the biggest single piece of it was the output projection of the attention. This campaign asks it from the owners in ranges, with the method that worked for the query, key and value rows
([ADR 0086](../adr/0086-attention-output-rows-from-the-owners.md); the revised estimate, "break-even to a small loss", and the decision rule were written before the run). Machine-readable summary:
[attention-output-rows-results.json](attention-output-rows-results.json); raw files stay in ignored local storage.

## What was run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (binaries built from `3ca42ec`, job and kit at `3ca42ec`), original BF16 OLMoE, every expert on two owners (128 experts a node) and the query, key and value rows from the first 8 owners throughout
(the best of PERF-124). New is a laboratory parameter, `MESH_LAB_OUT_OWNERS=N`: the first `N` owners hold `2048 / N` rows of the output matrix of every layer (`ProjectRows` matrices 32 to 47) and the session peer asks them with long-lived
threads, one request for each owner and layer, and joins the answers in order; absent, the session peer keeps the matrix, as before. Four settings, the owners restarted between them: the output projection on the session peer (the control),
from **8** owners (256 rows each), from **2** owners (1,024 rows each) and the control again. In each, one user generated 8 times 32 tokens, three repetitions on nodes 0, 1 and 2 with their prompts, compared inside the campaign on the same nodes.
The job checked what each owner reported (its experts, the memory limit, its rows of the head and exactly the attention rows its setting says, the output rows included) and that the user asked the number of owners the spec says, once per layer
of every decode step; no owner had a session error and the generations of every run were identical.

## Result: the logits are those of the earlier runs, to the bit, and the user is slower

| Output projection | Tokens per second (nodes 0, 1, 2) | Over the control |
|---|---|---:|
| on the session peer (first run) | 37.28, 36.48, 38.47 | |
| on the session peer (second run) | 37.38, 36.65, 38.61 | |
| on the session peer (control, mean of the two) | 37.33, 36.56, 38.54 | 1.00 |
| from 8 owners | 36.84, 35.92, 37.67 | 0.987, 0.982, 0.978 (mean **0.982**) |
| from 2 owners | 36.70, 35.94, 37.81 | 0.983, 0.983, 0.981 (mean **0.982**) |

**All twelve runs give the logits of the earlier runs bit for bit.** The two control runs agree within 0.5% (1.0027, 1.0047, 1.0034). By the rule written beforehand (1.02 on average for the better of the two settings, no repetition below 1.00)
the idea is **closed**: both settings are 1.8% slower than keeping the matrix on the session peer, which is inside the prediction of ADR 0086 (0.95 to 0.99 of the control).

## Where the time goes (first repetition, milliseconds a token as the session peer saw them)

| | On the session peer (run 1 / run 2) | From 8 owners | From 2 owners |
|---|---:|---:|---:|
| Token | 26.83 / 26.75 | 27.14 | 27.24 |
| Experts (the wait for the busiest owner of each layer) | 10.80 / 10.82 | 10.65 | 10.77 |
| Query, key and value rows | 4.76 / 4.72 | 4.73 | 4.80 |
| **Attention output rows asked from the owners** | 0 | **3.29** | **3.18** |
| Head | 1.25 / 1.24 | 1.26 | 1.25 |
| Everything else on the session peer | 10.01 / 9.97 | 7.22 | 7.24 |

Taking the output projection off the session peer shortens its other work by **2.8 ms** a token (0.175 ms a layer: 6 MB of the matrix in its resident form at the node's bandwidth), less than the 3.5 ms measured in PERF-113. Asking the owners costs **3.2 to 3.3 ms**
(0.20 ms a layer), and almost the same for 2 owners and for 8: the price is the message, not the bytes. Net, the token gets 0.3 to 0.4 ms longer. The estimate of ADR 0086 for the cost of asking (3.7 to 4.8 ms) was a little high and so
was its figure for the local work (3.5 against 2.8); the verdict it predicted holds.

## What it means

- **A message to the owners costs about 0.2 ms a layer** (the round trip, the wake-up of the threads and the join), whatever the number of owners asked. A matrix pays for being asked only if the session peer needs more than that to read it:
  the query, key and value rows (three matrices, 25 MB a layer, 0.63 ms local, 0.30 asked) did; the output matrix (8 MB, 0.175 ms) cannot. This is the floor for every idea of the same kind.
- **The output projection stays on the session peer.** The laboratory parameter stays in the code, off by default, as a record of the measurement.
- **What is left of a token** (26.8 ms): the experts 10.8 (40%), the dense work of the session peer 10.0 (37%; 2.8 of it the output projection, **7.2 ms that are not matrix reads**), the query, key and value rows 4.8 (18%), the head 1.25 (5%).
  Those 7.2 ms (the norms, the router, the rotary table, the scores against the cache, the residuals, the sampling, and the prompt of every generation, which the figures include) are compute on the session peer that no owner can take over by
  asking: the next step is to profile them before anything else.
- **Nothing changes by default.**

## Limits

One CPU family, three repetitions, one launch. The first owners hold the rows (not varied); the model of ADR 0086 was a reading of measurements of other phases, and was off by 0.7 ms on the local work; the speed of a user alone is measured. No owner departed.
30.2 minutes from launch to verified cleanup (compute, disks and endpoints at most USD2.64). One earlier fix: a lint of the Linux check (a function with eight arguments) failed the first run of the check, before any launch. The credit gate was checked before the
launch (USD114.29 remaining, estimated unposted spend USD56.70, campaign at most USD13.53); billing is not final and this is not an invoice. Cleanup verified: no instance, no volume, no stack, temporary role deleted (the supervisor's record and a separate read of the account).
