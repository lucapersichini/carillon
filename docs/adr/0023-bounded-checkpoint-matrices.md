# ADR0023: bounded Safetensors matrices and a real OLMoE expert oracle

Status: accepted for isolated component validation; M6 remains incomplete.

Add `mesh-model`, separate from numerical execution, with Safetensors0.6.2
(Apache-2.0) for structural parsing. `Checkpoint::open` requires an expected
SHA256 and an explicit source byte ceiling, hard maximum256MiB. It reads a
private owned snapshot, verifies its digest, caps header bytes at1MiB and tensor
count at1024, and lets the mature parser validate data layout. No mmap/unsafe,
remote code, download service or path supplied by network peers is introduced.
A reader racing file mutation either verifies the expected complete snapshot or
fails; read length is capped even if the file grows. Digest authority is supplied
by the caller, not inferred from an untrusted peer.

`matrices(names, decoded_limit)` preflights all selected matrices before decoding:
1..16 unique names, <=256bytes/name, positive rank-two dimensions, F32 or BF16,
checked size arithmetic and aggregate decoded f32 payload. Explicit little-endian
conversion avoids alignment assumptions; Tensor construction rejects NaN/Inf.
Memory accounting separates source bytes and decoded payload. JSON metadata,
allocator overhead, library runtime, caller-owned previous results and RSS are
outside these limits. Repeated calls require caller accounting. This is not a
process-wide memory quota, zero-copy loading, arbitrary shard streaming, or an
SSD cache replacement.

First checkpoint for this component test:
`allenai/OLMoE-1B-7B-0924`, immutable revision
`6d84c48581ece794365f2b8e9cfb043c68ade9c5`.
The [pinned model card](https://huggingface.co/allenai/OLMoE-1B-7B-0924/blob/6d84c48581ece794365f2b8e9cfb043c68ade9c5/README.md)
declares Apache-2.0. The [configuration](https://huggingface.co/allenai/OLMoE-1B-7B-0924/blob/6d84c48581ece794365f2b8e9cfb043c68ade9c5/config.json)
specifies2048input dimensions,1024expert intermediate dimensions,64experts and
top8, with no selected-weight renormalization. Only layer0/expert0's gate/up/down
and the64-row router are extracted, not the full7B model. The model is selected
for transparent expert validation; this is not a promise that its whole model
already fits the existing distributed runtime.

Primary reference equations: Transformers v4.45.2,
commit `53fad641cfdb5105e2470bcf3ef17ea8e25cc300`,
[OlmoeMLP and OlmoeSparseMoeBlock](https://github.com/huggingface/transformers/blob/53fad641cfdb5105e2470bcf3ef17ea8e25cc300/src/transformers/models/olmoe/modeling_olmoe.py).
The development harness independently composes PyTorch functional CPU operations
on decoded real BF16 weights promoted to F32. It does not import/execute remote
model code, the Transformers model class, or its full forward pass. Three input
vectors are artificial, not captured natural-token hidden states. Stable tie
ordering is explicitly shared with the Rust policy, not claimed as PyTorch topk
tie equivalence. See [executed results](../benchmarks/olmoe-expert.md).

The development downloader has a per-response byte ceiling, exact Range/header
checks, bounded metadata, fixed tensor names/shapes and an immutable revision.
An existing output directory is rejected. It writes hashes and partial progress
after each successful request. Shard LFS identifiers are documentary: extracting
authenticated HTTPS ranges does not independently verify the full shard hash.
The local subset's digest protects subsequent import of that extracted bundle.
Model data and signed redirect headers remain Gitignored; no weights are vendored.

Next: more experts and actual sparse block aggregation, captured model activations,
then a gated wire/storage representation and distributed component comparison.
Attention, embeddings, normalization, tokenizer, KV cache, decoding, production
quantization/backend selection and capacity beyond one peer remain separate work.
