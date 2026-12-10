# ADR 0085: ask the query, key and value rows from fewer owners than the experts are spread over

Date: 2026-11-02. Status: **decided: the rule is met ([PERF-124](../benchmarks/qkv-owners.md)); the decision rule below was written before the cloud run.** Laboratory only: the default asks every owner, as before, and no protocol changes.
Builds on [ADR 0075](0075-query-key-value-rows-on-the-owners.md) (the rows of a decode step are asked from the owners) and [ADR 0084](0084-sixteen-owners-for-one-user.md) (sixteen owners: the rows got longer).

## Why

In a decode step the session peer asks every owner for its slice of the query, key and value rows of each of the 16 layers: one request per owner and layer, the slices joined in row order. Measured by the session peer
(milliseconds a token, first repetition, every expert on two owners):

| Owners asked | Rows each (of 2,048, three matrices) | Query, key and value rows | Source |
|---:|---:|---:|---|
| 4 | 512 | 6.25 | [PERF-122](../benchmarks/ring-of-eight.md) |
| 8 | 256 | 5.00 | [PERF-122](../benchmarks/ring-of-eight.md) |
| 16 | 128 | 5.94 | [PERF-123](../benchmarks/ring-of-sixteen.md) |

Fewer rows in each owner shorten the read, more owners add a message and a wait for the slowest of them to every layer: the best of the three is the middle one, and the sixteen-owner ring pays 0.94 ms a token (3.4%) over it.
The experts and the head want all sixteen owners (they got faster with each doubling); these rows do not. The experiment: spread the **experts** over sixteen owners as in PERF-123 and ask the **rows** from the first eight
(or four) of them, each holding 256 (512) rows of every matrix; the other owners hold none and are not asked.

## What is built (laboratory, the default is unchanged)

A laboratory parameter `MESH_LAB_QKV_OWNERS=N` (owned pilot nodes only; N divides 2,048 and is at most the owner count), read by the owner and by the session peer: owner `shard` holds rows `shard * 2048 / N ..` of the three matrices
of every layer if `shard < N` and none otherwise; the session peer asks owners `0 .. N`, joins their slices in row order and reports `qkv_owners`. The job takes `qkv_owners` for the owner and the user roles and checks
the rows each owner reports. With N equal to the owner count (the default) every path computes and asks what it did, to the bit.

## The run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` as in PERF-123, one conversion and one delivery of the sixteen-owner layout (every expert on two owners, 128 experts a node), then four settings, the owners restarted between them:

1. **rows from all 16 owners** (the control, 128 rows each);
2. **rows from 8 owners** (256 rows each);
3. **rows from 4 owners** (512 rows each);
4. the control again (so that a drift of the nodes shows).

For each: one user, 8 generations of 32 tokens, three repetitions, repetition `r` on node `r` with prompt `r`. The comparison is inside the campaign, on the same nodes, repetition by repetition. For context: PERF-123's runs of the ring
of sixteen (35.94, 35.29, 36.45 tokens per second) and the model below.

**Prediction (written before the run).** Asking 8 owners should take the rows phase to about what 8 owners took in PERF-122 (5.0 ms), so a token from 27.8 to about 26.9 ms: **about +3.4%** over the control. Asking 4 owners should
give about what 4 owners took (6.25 ms), slower than the control.

## Decision rule (fixed before the run)

- **Exactness.** The logits of each prompt must equal those of the earlier runs (the same hashes as PERF-122 and PERF-123): which owner computes a row must not change a bit. If they differ, nothing below is a result and the change is a bug.
- **Rows from 8 owners are adopted as the better way** if their tokens per second over the control (the mean of the two control runs, same repetition) are at least **1.02** on average, with no repetition below **1.00**.
- Rows from 4 owners are reported against the control; no threshold. If rows from 4 owners beat rows from 8 by more than 1% on average, that is reported as the better number of owners for the rows.
- If rows from 8 owners are below 1.02 the idea is **closed here** with the numbers: the sixteen-owner ring keeps asking all owners. Nothing changes a default either way.

## Limits fixed in advance

One CPU family, three repetitions, one launch (a failed launch is reported with its cause and cost, and relaunched only if the cause was ours); the owners that hold no rows still serve experts and the head; which eight owners hold the rows (the first
eight) is not varied; the nodes that run the users (0, 1, 2) are among the first eight; the model above is a reading of two measurements, not a fitted model. An owner serves at most eight different session peers during its run
and the lanes are asked in the order of the owners.

## Result and decision

[PERF-124](../benchmarks/qkv-owners.md), sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, one launch, three repetitions of one user per setting. **All twelve runs give the logits of the earlier runs bit for bit.** The control (the rows from all 16 owners, run twice) runs at 37.02, 36.01
and 36.90 tokens per second; the rows from **8 owners** at 37.90, 36.73 and 38.11: **1.026 times the control** on average (rule: 1.02 on average, no repetition below 1.00, the lowest 1.020). **The rule is met**: the rows from the first 8 owners are adopted
as the better way for the ring of sixteen, as a laboratory parameter. The rows from 4 owners are slower than the control (0.963 and 0.939 of the rows from 8). The rows phase came out as predicted (4.82 ms for 8 owners against about 5.0, 6.11 for 4 against about 6.25),
the gain smaller than predicted (+2.6% against +3.4%): the owners that hold rows do twice the work for them while they also serve experts, and the head and the rest of the step rose by about 0.3 ms. The two control runs differ by 0.8 to 1.3%; against the faster of them
the gain is 2.1% on average. Nothing changes by default. The next candidate for one user is the dense work that stays on the session peer (9.9 ms of a token of 26.4: the output projection of the attention, the norms and the router, the rope table, the prompt),
asked from the owners in ranges by the same method. The output projection was tried in [ADR 0086](0086-attention-output-rows-from-the-owners.md) and closed: a message to the owners costs about 0.2 ms a layer and the matrix takes the session peer 0.175.
