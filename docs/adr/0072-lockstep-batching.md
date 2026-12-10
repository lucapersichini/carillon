# ADR 0072: several sessions advance in lockstep and share one read of the weights

Date: 2026-10-31. Status: accepted and measured on the real four-peer pilot in [PERF-105](../benchmarks/lockstep-batching.md). Builds on [ADR 0066](0066-row-sharded-dense-projections.md) and
[ADR 0067](0067-pipelined-expert-requests.md).

A token step of the four-peer pilot reads the dense weights of the coordinator (attention, vocabulary head), the weights of
the eight experts every layer chooses, and pays the round trips to the owners of the experts and of the head. Serving two
users means doing all of it twice, one after the other, although the weights are the same. The aim of the project is to
use the memory and the CPUs of ordinary PCs for more than one user, so the unit that reads the weights should serve
several tokens.

Decision.

1. **A batch is N sessions that advance one token each, together.** `GreedyModel::generate_batch` prefills each prompt on
   its own (a prefill is already a multi-row computation) and then runs one lockstep step per generated token over the
   sessions still running. A session leaves at its end-of-text token or its token limit; the others go on. It is the same
   generation as `generate`, N times: the tokens and the logits of each session are those it has when generated alone.
2. **Dense projections are multi-row matrices.** `q`, `k`, `v`, `o` and the head take the N rows of the step at once
   (`Bf16Tensor::project_tokens_into`, `OutputHead::forward_rows`); the weights are read once for N rows. Every output is
   one dot product of one row with one weight row, so with the BF16 kernels it does not depend on how many rows were asked
   for, for any thread count. The F32 matrix product of the laboratory override (`MESH_LAB_DENSE_F32`) is not held to that
   and is refused for batches in the pilot job.
3. **Attention keeps one cache per session.** `CausalAttention::attend_next_tokens` rotates and attends each row at the
   position and over the cache of its own session and returns the new keys and values as a `PendingKv`; the caches are
   written only when every layer of the step has succeeded, so a failed step leaves every session as it was (a failure
   ends the whole batch: there is no per-session isolation and no replay).
4. **The router decides per token and experts are asked once per layer.** Each token keeps its own top-k. The tokens that
   chose the same expert are collected (`TokenGroup { expert, tokens }`) and the expert runs once over those rows
   (`Bf16GatedExpert::execute_tokens`, which decodes a weight once for two rows); the outputs are combined per token in
   ascending expert order as before, so the sum is the sum of a single stream.
5. **Two wire operations carry the rows.** `ExecuteTokens` (11) and `ProjectRowsTokens` (12) hold 1 to 16 rows laid one
   after the other (`MAX_BATCH_TOKENS`, which is also the largest batch, `MAX_BATCH_SESSIONS`); a single row travels as
   the old `Execute`/`ProjectRows`. The frame limit grows by eight bytes (to 262,239) to carry the
   token count. Replies are the ordinary `Output`, and a head block whose reply would exceed 65,536 elements is split by
   the caller. The operations are opt-in at the call site; there is no capability bit, so a coordinator must know that its
   owners are new enough (a peer that does not know them fails the step).
6. **The owned-cloud example runs it end to end.** `resident-batch-generate` drives the pilot's four-lane dispatch with
   token groups (`resident_support/dispatch_tokens.rs`) and the sharded head with several rows, times the batch, then
   generates each prompt alone on the same peers outside the timed window and records whether tokens and per-step logit
   hashes are identical.

Not decided. Admission of a new session while a batch runs (continuous batching), fairness and priorities between users, a
capability bit for the two operations, batched prefill, per-session failure isolation, and sharing the keys and values of a
common prefix.

Measured (PERF-105, 32 tokens per session, split layout, 4 CPUs per peer). Every one of 60 session-runs equals its prompt
generated alone. Tokens per second over all sessions: 15.64 for the single stream, 19.59, 21.42 and 22.76 for 2, 4 and 8
sessions (+25%, +37%, +46%; +60% in decode at 8), while a lockstep step takes 58, 89, 160 and 289ms for 1, 2, 4 and 8
sessions: a throughput lever for several users, not a speed-up for one. Eight sessions asked 38.5 distinct experts per
layer step for 64 expert runs (the uniform estimate below is 42). Dense work and the head barely amortize (the kernel
decodes once for two rows), prefill is serial (a fifth of the wall at 8 sessions).

Consequences. The weights of the dense projections are read once per step instead of once per session, and each owner of
an expert or a block of the head receives one request per layer (or per step) with all the rows it needs, instead of one
per token. The experts are shared only as far as the sessions choose the same ones: with eight experts of 64 chosen per
layer and uniform routing, N = 2, 4, 8 sessions would ask 16, 32, 64 expert runs per layer but only about 15, 26 and 42 distinct
experts, so the saving on the expert weights is modest and the saving on the dense weights and on round trips is the
larger part; real routing is not uniform and the example reports the groups and (expert, token) pairs it really ran.
Time per session of a step does not shrink to 1/N because attention over each cache, the router and the combination of the
experts stay per token. The code is tested by comparing each batch with the same sessions run one at a time (model, wire
and, in the cloud, the same peers), not by an independent reference of the batch itself; for the three prompts shared with
earlier campaigns the cloud run also compares with the single-stream rounds that the independent F32 reference accepted.
