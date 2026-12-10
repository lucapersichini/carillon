# ADR0028: bounded attention sessions with K/V reuse

Accepted2026-10-25. Recomputing a complete prefix at every token repeats Q/K/V
projection work. Add an opt-in `AttentionSession` borrowing one immutable
`CausalAttention`. The reference full-sequence and cached paths share the causal
attention calculation; independent analytic tests and the existing PyTorch
checkpoint oracle remain the external correctness references.

`layer.session(capacity, cache_budget)` allocates fixed F32 K/V buffers only
after validating the total payload. Capacity is1..min(layer context,4096).
The session starts at position0 and owns its monotonic next position; callers
cannot bind it to another layer, replace weights, mutate stored keys, skip
positions or manually import a cache. No clone/serialization API is provided.

`append(input, workspace_budget)` accepts1..128 contiguous new rows and returns
only their attention outputs. It projects the new rows, applies configured Q/K
normalization and absolute RoPE positions, and attends to previous cached rows
plus the causal portion of the new chunk. Stored K is already rotated; V is
projected but not rotated. GQA stores actual KV heads, without repeating them.
The session commits new K/V and length **after** all finite output checks and
allocations succeed. Any returned error preserves the previous prefix. A full
cache rejects further input; no implicit eviction, truncation or sliding window.

For capacity C and total KV width D, persistent payload is `2*C*D*4` bytes.
With prefix P, chunk N and hidden H, append workspace admits
`4 * (N*(2*H+2*D) + P+N)` bytes. Input/weights, persistent cache, caller-retained
outputs, allocator overhead and RSS are excluded. Q is dropped before output
projection, allowing its admitted space to cover returned output while new K/V
remain live until commit. Buffers retain their fixed lengths across appends.
Construction uses checked arithmetic and fallible allocation; no unsafe or new
dependency is introduced. Exclusive mutable access serializes one session's use;
concurrent requests need separate sessions and their own aggregate admission.

`reset()` fills used cache cells with zero and restores position0, retaining the
allocation. This is logical clearing, not guaranteed cryptographic erasure or a
promise that copied activations never existed in memory. Drop releases buffers;
no background worker or network activity exists. RAM cache only, not SSD/mmap.

The existing first-layer example adds optional `--kv-check`. It compares
tokenwise/mixed cached attention to saved PyTorch outputs, measures a matched
repeated-prefix reference, and supplies cached-path last-token activations to
real top8 experts. Fixed text tokens are supplied externally: there is no
autoregressive token selection, KV support for all layers or whole-model decoder.
Normal CLI, peer transports and their cached-expert implementation are unchanged.

Architecture reference remains Transformers v4.46.0,
`c2820c94916e34baf4486accae74760972183a2f`,
[OLMoE attention](https://github.com/huggingface/transformers/blob/c2820c94916e34baf4486accae74760972183a2f/src/transformers/models/olmoe/modeling_olmoe.py).
That source updates cached K/V after rotary transformation. This Rust reference
is independently written; no source/package/weight redistribution is added.
See [actual comparison and timing boundaries](../benchmarks/kv-attention.md).
