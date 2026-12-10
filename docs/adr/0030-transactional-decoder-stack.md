# ADR0030: bounded decoder stack with nested K/V commit

Status: accepted, 2026-10-25.

## Problem

Composing individually transactional decoder sessions in a simple loop commits
early-layer caches before a later expert can fail. Retrying then uses different
positions across layers. Cloning every cache to obtain rollback would copy an
increasing prefix and consume additional persistent memory.

## Decision

`mesh_model::DecoderStack` owns 1..32 immutable `DecoderLayer` values with a
shared hidden width. An expert callback receives both layer index and expert ID;
equal expert IDs in different layers are distinct weights. Each session borrows
the stack and owns fixed per-layer K/V buffers. Validate all context capacities
and their checked aggregate payload before allocating any buffers.

An incremental append nests each downstream layer inside the current attention
session's fallible completion callback. Commit the deepest cache only after the
entire final output succeeds, then unwind through already validated, infallible
cache copies. Returned errors leave every layer's old prefix/position intact.
No cache clone, unsafe code, implicit retry or mutable shared ownership is needed.
This guarantee covers returned errors, not process termination or external
provider side effects. Expert loads, remote requests and accounting already
performed are not rolled back. Callers decide whether an explicit retry is safe.

The maximum layer count bounds recursive call depth. Use a conservative checked
sum of each layer's transient-workspace bound because outer staged K/V and
intermediate tensors stay alive during downstream callbacks. Persistent cache,
weights, caller inputs, JSON/source decoding and provider allocations are separate;
this is not a process RSS cap. Full forward uses the same conservative admission
although its sequential peak can be lower. Reset clears logical cache contents
without releasing allocation or claiming secure erasure.

## Validation and limits

Seven synthetic tests cover an independent three-layer residual formula,
full/tokenwise/mixed MHA/GQA, late last-layer failures after a committed prefix,
numeric overflow, aggregate admission, reset/isolation and the actual maximum
32-layer continuation. An opt-in [two-layer OLMoE comparison](../benchmarks/decoder-stack.md)
uses distinct pretrained layers, verifies per-layer expert dispatch and injects
a last-layer provider failure followed by explicit retry.

This is local CPU reference composition. It does not integrate multi-layer
remote providers, final normalization/head, Rust tokenization or generation.
No physical capacity/scaling claim follows. Existing transport, synthetic CLI,
decoded expert cache and public participation behavior remain separate.
