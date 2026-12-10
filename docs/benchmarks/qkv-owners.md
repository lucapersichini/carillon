# Query, key and value rows from 8 of the 16 owners: 2.6% faster for one user, the same logits to the bit

2026-11-02, thirty-third campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-124](performance-index.md). [PERF-123](ring-of-sixteen.md) found that with sixteen owners the query, key and value
rows of a decode step got **longer** (5.00 to 5.94 ms a token) because every owner is asked for them, while the experts and the head still got faster. This campaign asks them from fewer owners than the experts are spread over
([ADR 0085](../adr/0085-query-key-value-rows-from-fewer-owners.md), prediction and decision rule written before the run). Machine-readable summary: [qkv-owners-results.json](qkv-owners-results.json); raw files stay in ignored local storage.

## What was run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (binaries built from `402d749`, job and kit at `402d749`), original BF16 OLMoE, the checkpoint cut by `id % 16` with every expert on two owners (128 experts, 1.21 GB resident in each node), as in PERF-123.
New is a laboratory parameter, `MESH_LAB_QKV_OWNERS=N`, read by the owner and the session peer: the first `N` owners hold `2048 / N` rows of each of the three matrices of every layer and are asked for them; the others hold none.
Four settings, the owners restarted between them: rows from **16** owners (the control), from **8**, from **4**, and from 16 again. In each, one user generated 8 times 32 tokens, three repetitions on nodes 0, 1 and 2 with their
prompts. The comparison is inside the campaign, on the same nodes, repetition by repetition. The job checked what each owner reported (its experts, the memory limit, its rows of the head and exactly the attention rows its
setting says: 16 layers of `3 * 2048 / N` rows for the first `N` owners and none for the others) and that the session peer asked the number of owners the spec says; no owner had a session error and the generations of every run were identical.

## Result: the logits are those of the earlier runs, to the bit, and the rows from 8 owners are faster

| Rows from | Rows each (of 2,048) | Tokens per second (nodes 0, 1, 2) | Over the control |
|---|---:|---|---:|
| 16 owners (first run) | 128 | 36.88, 35.86, 36.67 | |
| 16 owners (second run) | 128 | 37.16, 36.16, 37.13 | |
| 16 owners (control, mean of the two) | 128 | 37.02, 36.01, 36.90 | 1.00 |
| **8 owners** | **256** | **37.90, 36.73, 38.11** | **1.024, 1.020, 1.033** (mean **1.026**) |
| 4 owners | 512 | 35.28, 34.65, 35.93 | 0.953, 0.962, 0.974 (mean 0.963) |

**All twelve runs give the logits of the earlier runs (four, eight and sixteen owners) bit for bit.** By the rule written beforehand the rows from 8 owners are **adopted as the better way for the ring of sixteen**:
1.026 times the control on average (limit 1.02), no repetition below 1.00 (the lowest, 1.020). The two control runs differ by 0.8 to 1.3% (the second is faster), so against the faster of them the gain is 1.016 to 1.026 (mean 1.021),
against the slower 1.024 to 1.039; the rule used the mean of the two, as fixed. Rows from 4 owners are slower than the control (0.963) and 6% slower than 8 (0.939): the best number of owners for these rows is 8, as it was in the ring of eight.

## Where the time goes (first repetition, milliseconds a token as the session peer saw them)

| | Rows from 16 (run 1 / run 2) | Rows from 8 | Rows from 4 |
|---|---:|---:|---:|
| Token | 27.11 / 26.91 | 26.38 | 28.34 |
| Experts (the wait for the busiest owner of each layer) | 10.37 / 10.22 | 10.41 | 10.83 |
| Query, key and value rows | 5.88 / 5.81 | **4.82** | 6.11 |
| Head | 1.17 / 1.16 | 1.23 | 1.25 |
| Everything else | 9.69 / 9.72 | 9.92 | 10.15 |

The prediction of ADR 0085 was a rows phase of about 5.0 ms for 8 owners and 6.25 for 4, and +3.4% for 8: the phase came out at **4.82 and 6.11**, the gain at **+2.6%**. The rows phase got about 1.0 ms shorter, the token 0.5 to 0.7 ms: the owners that hold rows
now do twice the work for them while they also serve experts, and the head and the rest of the step rose by about 0.3 ms together. The experts did not change (10.4 ms; the busiest owner holds 1.156 experts of a layer in all settings).

## What it means

- **The rows want about 8 owners.** In the ring of sixteen this phase takes 6.11 ms asking 4 owners, 4.82 asking 8 and 5.88 asking all 16: the bottom of the curve is at 8, and the ring of eight, which asked 8, took 5.00 ms. Fewer rows in each owner
  shorten the read; more owners add a message and a wait for the slowest of them to every layer.
- **One user is now at 37.6 tokens per second** (the mean of 37.90, 36.73, 38.11) with 1.2 GB of experts in each of sixteen nodes. Across campaigns the controls of today are 1 to 3% above the ring of sixteen of PERF-123
  (37.02, 36.01, 36.90 against 35.94, 35.29, 36.45), so only the within-campaign ratio is read as a result; the earlier remark that campaigns on this node type repeat within 0.4% does not hold at that size.
- **What is left of a token** (26.4 ms): the experts 10.4 (39%), everything the session peer does besides asking the owners 9.9 (38%), the rows 4.8 (18%), the head 1.2 (5%). The dense work that stays on the session peer
  (the output projection of the attention, about 3.5 ms in PERF-113, the norms and the router, the rope table, the prompt) is now as big as the whole expert phase: it is the next candidate, with the same method (ask it from the owners
  in ranges, bit for bit).
- **Nothing changes by default.** The parameter is a laboratory flag; the default asks every owner, as before; the placement of the second copies is still the ring `id % n` and the previous residue; no peer leaves.

## Limits

One CPU family, three repetitions, one launch. The first eight owners hold the rows (not varied), and the nodes that run the users (0, 1, 2) are among them. The control differs by up to 1.3% between its two runs. Sixteen nodes in one availability zone and
one cluster placement group; the speed of a user alone is measured, several users on the ring are not; an owner serves at most eight different session peers during its run. No owner departed. 30.2 minutes from launch to verified cleanup
(compute, disks and endpoints at most USD2.64). The credit gate was checked before the launch (USD114.29 remaining, estimated unposted spend USD54.77, campaign at most USD13.53); billing is not final and this is not an invoice. Cleanup verified:
no instance, no volume, no stack, temporary role deleted (the supervisor's record and a separate read of the account).
