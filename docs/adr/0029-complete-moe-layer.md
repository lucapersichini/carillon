# ADR0029: complete pre-norm MoE layer and transactional session

Accepted2026-10-25. The previous real-model checks executed attention for all
supplied tokens, but only the last token's MoE and no final FFN residual. Add
`mesh_model::DecoderLayer` combining existing components without checkpoint-
specific tensor names in the library:

1. Input RMSNorm, causal attention, first residual.
2. Post-attention RMSNorm, routing/expert execution/aggregation for **each row**.
3. Add each FFN aggregate to that row's first residual; validate finite output.

The layer owns immutable attention/norm/router tensors, top-k and an explicit
full/selected-softmax policy. Constructor validates widths and top-k. Expert
loading/execution stays behind the existing bounded provider callback. Dispatch
is sequential by token, then ascending selected expert ID. Failure returns no
partial output; no implicit replay, fallback, cross-token expert batching or
new network transport. The ordinary synthetic peer/CLI remains unchanged.

`forward` computes a complete supplied chunk without persistent state.
`session` borrows one layer and allocates a bounded K/V cache. `append` performs
the same block on the next contiguous chunk. Crucially, an error in a later
token's expert or the final residual must not advance attention state. Extend
`AttentionSession` with generic `append_with`: compute attention, invoke a
fallible finishing callback, then commit K/V and position only after success.
Existing attention-only `append` delegates through an identity callback.
No full-cache clone or partial position rollback is needed. Callback error types
can preserve provider errors through `From<EngineError>`.

Only K/V and position are transactional. Expert execution, cache loads, logging
or externally visible work already performed by a provider are **not undone**.
Callers decide explicitly whether another request is safe; the layer does not
retry. Several layers' caches are not coordinated atomically by this API. A
future complete decoder must admit resources and invalidate/coordinate all
sessions on partial failure before resuming a multi-layer request.

Batch one, bias-free ordinary RoPE, CPU reference,1..128 rows per call and
session capacity1..min(model context,4096), inherited from attention. Reset
logically clears the session cache. Inputs/weights are caller/layer owned.
For B=`rows*hidden*4`, the conservative workspace bound is attention workspace
plus `6*B` plus sparse workspace. This covers retained normalized input,
attention/residual/norm/final output and staged K/V during the finishing callback.
Persistent cache, weights, source snapshots, provider loading/compute workspace,
allocator metadata and RSS are separate. Provider result shape/finite checks
cannot prevent an unconstrained provider allocating oversized results first.
Admission occurs before normalization or provider calls. Checked arithmetic and
fallible allocations remain mandatory; no new dependency or unsafe code.

The development example fixes the audited OLMoE first-layer geometry and compares
full, tokenwise and mixed-chunk execution against a PyTorch oracle for every
token, including exact expert dispatch inventory and final residual. The oracle
reuses independently computed upstream attention phases and downloads only
missing demanded expert tensors from the pinned model revision. No weight or
raw activation data is committed. [Reproduction and evidence](../benchmarks/complete-layer.md).

This implements one complete layer on supplied token inputs. Remaining layers,
final norm/head, token sampling, Rust tokenization, multi-layer cache admission
and complete distributed language-model generation remain separate milestones.
Architecture source remains the pinned Transformers/OLMoE reference in ADR0027;
implementation is independent and existing Apache-2.0 model obligations remain.
