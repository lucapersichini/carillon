# ADR 0089: ask the owners for the prompt's query, key and value rows, all the tokens together

Date: 2026-11-03. Status: **decided: the rule is not met ([PERF-128](../benchmarks/prompt-qkv-from-owners.md)): exact and 1.6% faster, below the margin, so the prompt rows from the owners are an option and not the default.** The prediction and the decision rule below were written before the cloud run. The switch and the session peer's own projection stay.
Builds on [ADR 0085](0085-query-key-value-rows-from-fewer-owners.md) (the rows live on the owners) and [ADR 0088](0088-exact-vector-paths-on-the-session-peer.md) ([PERF-127](../benchmarks/exact-vector-paths.md): a decode step of 21.2 ms, the prompt step of a generation 107 ms).

## Why

The speed the campaigns report blends the decode steps with the prompt step of every generation: 8 generations of 32 tokens, so the prompt step is 107 ms of the 764 ms of a generation, **3.3 ms of the 23.9 ms a reported token**. Its profile ([PERF-126](../benchmarks/step-profile.md), updated by PERF-127) has the experts at 49 ms,
the output projection at 8.5, the router at 1.6 and a few smaller phases, and **about 41 ms (38%) in no phase at all**. The one piece of a step that had no span was the query, key and value projection of the layer's own matrices, which the prompt step runs on the session peer (the decode steps ask the owners and time it in the provider).
For a prompt of five tokens that is three matrices of 2,048 x 2,048 BF16 words in the 12-bit split form, decoded and multiplied for five tokens, in each of 16 layers: about 2.5 ms a layer.

The owners already hold the rows of those matrices (the first 8 of the 16 owners, 256 rows of each matrix stacked, ADR 0085) and already serve **several tokens in one request**: `ProjectRowsTokens` reads the rows once and gives, for each token, the same bits as a request of that token alone (the vocabulary head uses it for the batches). Eight owners each
read a eighth of the rows instead of one session peer reading all of them, and the work for five tokens is split eight ways.

## What is built

1. **The request**: `Lane::project_qkv_rows_tokens` asks one owner for its rows of a layer over `tokens` normalized hidden rows laid out one after the other (at most 16 tokens a request, the frame's bound; a longer prompt takes more requests) and gets, for each token, its `3 x 256` values.
2. **The fan**: `QkvTokensFan` has the same long-lived threads as the decode step's fan (no thread is started per layer), asks all 8 owners at once, and joins their answers token by token into the three vectors of `tokens x 2,048` values. A failing owner, a short answer or a width that does not split fails the layer, and the fan stays ready.
3. **The engine**: the attention session takes an optional provider for a chunk of several tokens (`QkvTokens`, `append_with_prompt`), checks the shape and finiteness of what it returns as it does for the decode step, and commits nothing if it fails. The provider is passed down by `LayerQkvTokens`, `append_grouped_with_prompt` and
   `generate_with_prompt`; the earlier entry points are unchanged and give `None`.
4. **The switch**: `MESH_LAB_PROMPT_QKV=1` on the session peer (job field `prompt_qkv`), owned Linux pilot nodes only, off by default for the campaign. The job checks that the report says which setting ran and, when on, that the prompt asked once per layer of every generation.
5. **The measurement**: the session peer's own projection of the prompt (and of any chunk) now has the `Qkv` span in the profile, so both settings show the phase directly instead of as the time between phases.

## Tests (exactness)

The attention session with a provider that returns the layer's own projection of a chunk gives the same bits as without (two chunks, then single tokens that never ask for a chunk); a provider that fails, answers short or answers a non-finite value fails the step and leaves the cache as it was; the generation with such a provider gives the same tokens and logits and asks once per layer;
eight owners over real BF16 matrices, five tokens together, join into the bits of the whole matrices over the same five tokens and into the bits of five single-token requests; the fan's join order, errors and recovery with fake owners; the job's validation and checks.

## The run

Sixteen non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` as in PERF-127 (every expert on two owners, the query, key and value rows from the first 8 owners, the output projection on the session peer, the new side-by-side paths, the profile on so that the phases show), one conversion and one delivery, then three settings, the owners restarted between them:
the prompt rows **from the session peer's own matrices** (the present default), **from the owners** (`MESH_LAB_PROMPT_QKV=1`), from the session peer's own matrices again. In each, one user, 8 generations of 32 tokens, three repetitions on nodes 0, 1 and 2 with their prompts.

## Prediction and decision rule (fixed before the run)

- **Exactness.** The logits of each prompt equal those of the earlier runs (the same hashes as PERF-122 to PERF-127). If not, nothing below is a result and the change is a bug.
- **Prediction.** The `Qkv` phase of the prompt step, which the profile now shows, is about 38 to 42 ms a generation on the session peer's own matrices (the 41 ms that were in no phase) and about **7 ms** from the owners (16 layers at about 0.2 ms for the message and thread hand-off, which PERF-125 measured as the floor of an ask, plus about
  0.2 ms for reading the rows and the five tokens' dot products on each owner). The prompt step of a generation goes from about 107 to about **75 ms (-32 ms)**, a reported token from 23.9 to about 22.9 ms and the speed the campaigns report from about 41.8 to about **43.7 tokens per second (+4.4%)**. The decode steps do not change (21.2 ms).
  If the `Qkv` phase on the session peer's own matrices turns out to be much smaller than 38 ms, the unexplained time is elsewhere and the gain will be smaller; the report says where the time is.
- **The prompt rows from the owners are the default** if their tokens per second over the session peer's own matrices of the same repetition (the own matrices run twice: the mean of the two runs) are at least **1.02** on average, with no repetition below **1.00**.
  If they are exact and between 1.00 and 1.02 they stay in the code as an option and the report says by how much. If they are slower, they are removed from the defaults and the report says why.

## Limits fixed in advance

One CPU family, three repetitions, one launch (a failed launch is reported with its cause and cost, and relaunched only if the cause was ours); the prompts are four to six tokens (a longer prompt makes the session peer's own projection slower in proportion and the owners' cheaper in comparison, so the gain grows with the prompt; a prompt of one token is a
decode step and does not use the new path); one user, so the owners are idle during the prompt; with several users at once the owners' time for the prompt rows competes with their experts, which this campaign does not measure.

## Result and decision

[PERF-128](../benchmarks/prompt-qkv-from-owners.md), sixteen `4 vCPU / 32 GiB (AMD EPYC 9R14)`, one launch, three repetitions of one user per setting. **All nine runs give the logits of the earlier runs bit for bit.** The prompt rows from the owners run at 40.51, 39.72 and 41.14 tokens per second against 40.08, 39.05, 40.38 and 39.89, 39.04, 40.52 from the session peer's own matrices
(the mean of the two own runs): **1.0158 on average, the worst repetition 1.0131** (rule: 1.02 on average, no repetition below 1.00). **The rule is not met**: the prompt rows from the owners stay in the code as an option, off by default, as the rule said for an exact gain between 1.00 and 1.02.
The prediction missed on the owners' side. The own matrices took 34.5 ms a generation (predicted 38 to 42), but the owners took **19.6 ms, not 7** (1.23 ms a layer, where a one-token ask takes 0.33): each extra token costs about 0.22 ms a layer, which I had priced as free (PERF-129 then timed the owners: 0.04 ms of it is their computation, the rest is outside it). The prompt step went from 109.0 to 94.7 ms (predicted 75), the reported speed +1.6% (predicted +4.4%).
The decode steps are unchanged (22.37 and 22.43 ms). Candidate, not decided: the same rows asked from all 16 owners, each holding a sixteenth, would halve each owner's share; it needs its own prediction and rule.
