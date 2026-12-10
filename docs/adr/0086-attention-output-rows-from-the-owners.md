# ADR 0086: ask the output projection of the attention from the owners

Date: 2026-11-02. Status: **decided: closed, the rule is not met ([PERF-125](../benchmarks/attention-output-rows.md)); the decision rule below was written before the cloud run.** Laboratory only: the default keeps the matrix on the session peer and no protocol changes.
Builds on [ADR 0075](0075-query-key-value-rows-on-the-owners.md) (the query, key and value rows are asked from the owners) and [ADR 0085](0085-query-key-value-rows-from-fewer-owners.md) (from 8 of the 16).

## Why

After [PERF-124](../benchmarks/qkv-owners.md) a token of the ring of sixteen takes 26.4 ms: the experts 10.4, everything the session peer does besides asking the owners 9.9, the query, key and value rows 4.8, the head 1.2. The dense work
that stays on the session peer is as big as the whole expert phase, and the biggest single piece of it is the output projection of the attention (a 2,048 x 2,048 BF16 matrix in each of the 16 layers, 8 MB each, 134 MB a token), measured at about
3.5 ms a token in [PERF-113](../benchmarks/expert-handoff.md) on the same node type. The owners hold the other matrices of the attention already; the same method (the rows of the matrix in ranges on the first N owners, one `ProjectRows` request
for each owner and layer, the answers joined in order) gives the output projection with the same bits.

## My estimate, revised before writing the rule

I told the owner "about +3-4%, uncertain". The numbers measured since say it is more likely **no gain or a small loss**. The session peer reads those 8 MB at about 36 GB/s, the bandwidth of the node: 0.22 ms a layer. Asking the owners costs a round trip
(about 0.14 ms), the wake-up and the join of the threads (about 0.06 to 0.09 ms) and the read in the owners (8 MB / N): for 8 owners about 0.23 to 0.25 ms a layer, for 2 owners about 0.30. That is 3.7 to 4.8 ms a token against 3.5 local: **break-even to
2 ms slower, at best a few tenths of a millisecond faster.** The query, key and value rows won because they are three matrices (25 MB) and each owner reads a share; one matrix is too little to pay for a message. The experiment is cheap
(one launch of about USD3, the code is written) and it measures the floor of a message, which the next ideas need; so it is run, with a rule that does not depend on this estimate.

## What is built (laboratory, the default is unchanged)

`MESH_LAB_OUT_OWNERS=N` (owned pilot nodes only; N divides 2,048 and is at most the owner count; **absent = the session peer's own matrix**, as before), read by the owner and by the session peer: the first `N` owners hold rows
`shard * 2048 / N ..` of the output matrix of every layer (matrix identifiers 32 to 47 of `ProjectRows`) and the session peer asks them with long-lived threads and joins the answers in order. In the engine, `AttentionSession::append_with_remote`
takes the output projection of a one-token step from a caller (`OutRows`), as `append_with_qkv` takes the three rows; in the model, `generate_with_remote` and `LayerOut`. A failure, a row of another width or a non-finite value fails the step and
changes nothing. The prompt (a chunk of several tokens) always uses the local matrix. The job takes `out_owners` for the owner and user roles and checks the rows each owner reports and the number of asks the user reports.

## The run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` as in PERF-124, every expert on two owners (128 experts a node), the query, key and value rows from 8 owners throughout (the best of PERF-124), one conversion and one delivery, then four settings, the owners restarted between them:

1. **output rows on the session peer** (the control, as in PERF-124's best);
2. **output rows from 8 owners** (256 rows each);
3. **output rows from 2 owners** (1,024 rows each: fewer messages, more bytes each);
4. the control again (so that a drift of the nodes shows).

For each: one user, 8 generations of 32 tokens, three repetitions, repetition `r` on node `r` with prompt `r`; the comparison is inside the campaign, on the same nodes, repetition by repetition.

## Decision rule (fixed before the run)

- **Exactness.** The logits of each prompt must equal those of the earlier runs (the same hashes as PERF-122 to PERF-124). If they differ, nothing below is a result and the change is a bug.
- **The output rows from the owners are adopted as the better way** if the better of settings 2 and 3 has tokens per second over the control (the mean of the two control runs, same repetition) of at least **1.02** on average, with no repetition below **1.00**.
  The setting that reaches it is named; if both do, the faster one.
- If neither reaches 1.02 the idea is **closed here** with the numbers: the output projection stays on the session peer. A setting slower than the control is reported as such.
- **Prediction (written before the run):** the rule is not met; the output rows from 8 owners take 3.7 to 4.8 ms a token against 3.5 locally, so the token gets 0.2 to 1.3 ms longer (0.95 to 0.99 of the control), and 2 owners are slower still.

## Limits fixed in advance

One CPU family, three repetitions, one launch (a failed launch is reported with its cause and cost, and relaunched only if the cause was ours); the first owners hold the rows (not varied); the model above is a reading of measurements of other phases,
not a fitted model; the prompt, the scoring of a text and the batch always use the local matrix; an owner serves at most eight different session peers during its run.

## Result and decision

[PERF-125](../benchmarks/attention-output-rows.md), sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, one launch, three repetitions of one user per setting. **All twelve runs give the logits of the earlier runs bit for bit.** The control (the output projection on the session peer, run twice)
runs at 37.33, 36.56 and 38.54 tokens per second on average; with the rows from **8 owners** 36.84, 35.92 and 37.67 (**0.982** of the control), from **2 owners** 36.70, 35.94 and 37.81 (**0.982**). **The rule is not met** (1.02 on average for the better of the two,
no repetition below 1.00): the idea is **closed**, the output projection stays on the session peer. The prediction written before the run (0.95 to 0.99 of the control) held. The measure: taking the matrix off the session peer shortens its other work by
2.8 ms a token (less than the 3.5 of PERF-113), asking the owners costs 3.2 to 3.3 ms (0.20 ms a layer), the same for 2 owners and for 8: the price is the message, not the bytes. A matrix is worth asking only if the session peer needs clearly more than
0.2 ms a layer to read it; the query, key and value rows (0.63 ms local) were, the output matrix (0.175 ms) cannot be. Nothing changes by default; the parameter stays in the code, off. Of the 26.8 ms of a token, 7.2 ms of the session peer's work
are not matrix reads (the norms, the router, the rotary table, the scores against the cache, the residuals, the sampling, the prompt): they are the next thing to profile.
