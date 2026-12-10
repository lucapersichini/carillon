# ADR0027: bounded first-layer CPU prefill reference

Accepted 2026-10-25. Natural MoE inputs must include the upstream attention path;
arbitrary embeddings alone do not represent a decoder layer's expert inputs.

Add independent, model-agnostic `mesh-engine` primitives: selected embedding
lookup, weighted RMSNorm, residual addition and causal bias-free attention.
Attention takes explicit row-major Q/K/V/O matrices, optional full-projection
Q/K normalization, split-half RoPE, query/KV head counts and position bounds.
GQA maps query groups to KV heads without materializing repeated KV tensors.
No backend, production CLI, protocol or dependency default changes.

This correctness implementation supports batch one, 1..128 unpadded tokens,
even head dimensions and ordinary RoPE. It has no KV cache, decoding, attention
bias, sliding window, RoPE scaling, multimodal input or automatic model adapter.
The reference dot products accumulate in F32; RMS and softmax reductions use
F64 for numerical robustness. It is not bit-identical to every F32 backend.

All operations check shape, finite values, arithmetic overflow and explicit
payload budgets. Attention rejects the workspace request before allocating Q/K/V.
Its bound in bytes is `4 * (N * (2*H + 2*KV) + N)`, where H is hidden width and
KV is total KV projection width. Q/K/V and score scratch are released before
output projection; the bound covers either peak. Caller-owned inputs, weights,
retained pipeline stages, parser metadata and allocator/RSS remain separate.
`Checkpoint::vector` separately imports named rank-one F32/BF16 norm weights
with the same source integrity checks and a decoded output budget.

The opt-in `compare-first-layer` development example fixes one audited checkpoint
geometry and runs selected embeddings, input norm, attention, residual and post
norm. It routes the last token's **Rust-computed** activation into real top8
experts and compares the aggregate against an independent PyTorch formula.
It streams decoded experts one at a time. It does not execute every token's
MoE, the final FFN residual, remaining layers, final norm/head or generation.
The ordinary synthetic CLI remains separate.

Architecture reference: Transformers v4.46.0, immutable commit
`c2820c94916e34baf4486accae74760972183a2f`,
[modeling_olmoe.py](https://github.com/huggingface/transformers/blob/c2820c94916e34baf4486accae74760972183a2f/src/transformers/models/olmoe/modeling_olmoe.py)
and [configuration_olmoe.py](https://github.com/huggingface/transformers/blob/c2820c94916e34baf4486accae74760972183a2f/src/transformers/models/olmoe/configuration_olmoe.py).
OLMoE normalizes full projected Q/K before head splitting; input/post norms use
default epsilon1e-5. No upstream source is copied. BF16 checkpoint values are
promoted to F32; this is not a native BF16 or quantized performance experiment.

Development tokenization uses pinned tokenizers0.22.1 and the pinned model's
tokenizer.json, without added special tokens. Runtime does not depend on Python
or a tokenizer. Rust tokenization and whole-model loading remain future work.
See [executed results and reproduction](../benchmarks/olmoe-natural.md).
