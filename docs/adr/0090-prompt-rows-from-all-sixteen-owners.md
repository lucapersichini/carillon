# ADR 0090: ask all sixteen owners for the prompt's query, key and value rows, and time what the owners spend

Date: 2026-11-03. Status: **decided: the rule is not met ([PERF-129](../benchmarks/prompt-qkv-sixteen-owners.md)): the prompt rows from sixteen owners are slower than from eight and are not the default.** The prediction and the decision rule below were written before the cloud run. The switches and the owners' counters stay.
Builds on [ADR 0089](0089-prompt-rows-from-the-owners.md) ([PERF-128](../benchmarks/prompt-qkv-from-owners.md): the prompt's rows from 8 owners are exact and 1.6% faster, below the 2% margin).

## Why

PERF-128 priced the prompt's rows from the first 8 owners at 1.23 ms a layer for a prompt of five tokens, where a one-token ask of the same owners takes 0.33. I had predicted 0.4. The two numbers say that each extra token costs each owner about 0.22 ms a layer, but not **where** the time goes: the owners were not timed,
so the 1.23 ms could be the owners' computation (768 rows, a dot product for each of five tokens), the 41 KB each owner receives and the 15 KB it returns, or the wake-ups and the join on the session peer. Two things follow from that, and this ADR does both:

1. **The owners are timed.** Every set of rows an owner serves counts, around the computation alone and not the network, its requests of one token and its requests of several tokens: calls, tokens and nanoseconds, by matrix. The owner reports them with its final state. The list of the rows it holds, which the job compares exactly, is unchanged.
2. **The prompt's rows from all sixteen owners.** If the owners' computation is the cost, a sixteenth of the rows each instead of an eighth halves it. The decode steps keep their eighth (PERF-124: from 8 owners they are faster than from 16). So the first 16 owners each also hold a sixteenth of the three matrices of every layer,
   under their own identifiers (`ATTENTION_QKV_PROMPT + layer`, 48 to 63), besides the eighth that the first 8 hold for the decode steps: 3 x 128 rows x 2,048 columns x 2 bytes, 1.5 MB a layer, 25 MB an owner.

## What is built

`DenseRows` counts its service (`single_calls`, `single_nanos`, `multi_calls`, `multi_tokens`, `multi_nanos`; the owner's final state has them as `dense_service`). `MESH_LAB_PROMPT_QKV_OWNERS=N` (`prompt_qkv_owners` in the job's `owner` and `user` specs; read by the owner and by the session peer, owned Linux pilot nodes only): the owners asked for the prompt's rows.
Unset it is the decode steps' split, as in PERF-128; set to a different number the first N owners load their share under the prompt's identifiers and the session peer asks them. The job checks that each owner holds exactly the rows it should (the prompt's share only if the split differs and the owner is among the first N), and that the session peer's report names the number of owners it asked.

## Tests (exactness)

The sixteenth of the rows an owner loads for the prompt is the same rows as its sixteenth for any split, under other identifiers (bits equal); the identifiers of the head, the decode rows, the output rows and the prompt rows are all different; the counters count calls, tokens and failures; the fan of sixteen owners joins token by token in the order of the owners for two, five and sixteen tokens; the job's validation of the field, of the owner's rows
in every combination (inside and outside the decode split, with the output rows, with the same split) and of the session peer's report.

## The run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` as in PERF-128, one conversion and one delivery, then four settings, the owners restarted between them (always with the decode rows on 8 owners and the prompt's sixteenths on 16): the prompt rows from the session peer's **own matrices**, from the **first 8 owners**, from **all 16 owners**, from the own matrices again.
In each, one user, 8 generations of 32 tokens, three repetitions on nodes 0, 1 and 2 with their prompts; the profile on. The 8-owner setting is a control: it should reproduce PERF-128 and it gives the owners' time at 8 and at 16 in one campaign.

## Prediction and decision rule (fixed before the run)

- **Exactness.** The logits of each prompt equal those of the earlier runs (the same hashes as PERF-122 to PERF-128). If not, nothing below is a result and the change is a bug.
- **The control.** The 8-owner setting over the own matrices is 1.016 as in PERF-128, within 0.01.
- **Hypothesis 1 (the owners' computation is most of the 1.23 ms).** Then the owners' service time for a five-token request is about 1.0 ms at 8 owners and about 0.5 at 16, the rows seen by the session peer take about **0.75 ms a layer from 16 owners** (the fixed part grows with the lanes: +0.07 to +0.15 ms, as the decode rows did from 8 to 16 owners in PERF-123 and PERF-124),
  that is about 12 ms a generation against 19.6 from 8 and 34.5 from the own matrices, and the user is **about 1.027 over the own matrices** (range 1.02 to 1.03). The prompt step goes from about 109 to about 87 ms.
- **Hypothesis 2 (the time is mostly outside the owners' computation).** Then the owners' service time for a five-token request is under 0.4 ms at 8 owners, 16 owners are no faster than 8 (a ratio between them near 1.00, or below), and the report says where the rest is.
- **The prompt rows from 16 owners are adopted as the default** (the prompt asks the owners, each of the first 16 holding its sixteenth) if their tokens per second over the session peer's own matrices (the mean of the two own runs) are at least **1.02** on average, with no repetition below **1.00**.
  If they are exact and between 1.00 and 1.02 they stay an option; if 16 owners are slower than 8, the report says so and the 8-owner option stays as PERF-128 left it.

## Limits fixed in advance

One CPU family, three repetitions, one launch (a failed launch is reported with its cause and cost, and relaunched only if the cause was ours); prompts of four to six tokens; one user, so the owners are idle during the prompt (with several users the owners' time for these rows competes with their experts, which this campaign does not measure);
the owners' counters time the computation of a request, not the wait for it nor the network, so the part of the 1.23 ms that is not computation is the difference, not a measurement; a campaign is compared with itself, not with another in absolute terms.

## Result and decision

[PERF-129](../benchmarks/prompt-qkv-sixteen-owners.md), sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, one launch, three repetitions of one user per setting. **All twelve runs give the logits of the earlier runs bit for bit.** From the first 8 owners the prompt rows are 1.021 over the own matrices (the control: PERF-128 had 1.016, the tolerance was 0.01); **from all 16 owners 1.006**
(1.005, 1.017, 0.996), and **0.986 of the 8-owner rows** in every repetition. The rule (1.02 on average, none below 1.00) is not met. **Hypothesis 1 is rejected, hypothesis 2 holds**: the owners' computation for the five-token request is 0.22 ms (predicted 1.0), 18% of the 1.24 ms a layer that the session peer sees from 8 owners, and
0.28 ms from 16 owners (predicted 0.5; a sixteenth of the rows is under the size above which a projection is threaded); the rest is outside the computation, and 16 owners add twice the messages and twice the bytes sent to it (1.70 ms a layer). The explanation that ADR 0089's result gave (the owners' computation grows with the tokens) was a guess and is wrong:
an extra token costs an owner 0.04 ms of the 0.22 ms a layer that the session peer sees. The 16-owner prompt rows stay a laboratory option, off by default; the 8-owner option stays as ADR 0089 left it.
