# ADR0022: explicit gated expert and routing reference

Status: accepted as CPU library primitives, not a production model backend.

Subsequent work: [ADR0023](0023-bounded-checkpoint-matrices.md) adds bounded
matrix import and an executed isolated pretrained expert/router comparison.
The scope and initial validation recorded below describe this earlier increment.

The synthetic bias/ReLU FFN cannot represent the bias-free gated experts used by
many real MoEs. Add separate `mesh_engine::gated` types instead of changing the
existing synthetic weights, fingerprints, storage files or protocol2 messages.
No dependency, unsafe code, GPU or Python runtime is introduced.

`GatedExpert` accepts three checked row-major f32 matrices: gate/up [hidden,input]
and down [input,hidden]. It computes down(SiLU(gate(x))*up(x)) for one token.
Every projection and activation rejects nonfinite arithmetic. A stable sigmoid
handles large negative projections. Constructors consume existing tensors;
callers must budget weight loading separately. Execution checks an explicit
workspace payload budget before allocating. Payload estimates exclude allocator
overhead, stack, caller input and process RSS. Sorting uses no heap scratch.

The router accepts external gate weights and exposes full-bank softmax mass or
renormalization over selected experts as an explicit enum. Selecting the latter
is mathematically equivalent to softmax over the selected logits, with possible
rounding differences. Projections are f32; exponentials/denominator use f64 for
an independently understandable reference, not bitwise framework parity. Ties
choose lower IDs. This differs from unspecified framework tie ordering.

Primary architecture reference: Transformers
[v4.44.2 Mixtral implementation](https://github.com/huggingface/transformers/blob/174890280b340b89c5bfa092f6b4fb0e2dc2d7fc/src/transformers/models/mixtral/modeling_mixtral.py),
`MixtralBlockSparseTop2MLP` and `MixtralSparseMoeBlock` (Apache-2.0).
The published implementation describes three bias-free projections and selected
probability renormalization. These formulas inform an independently written Rust
implementation; no upstream source or weight files are copied. The tag's commit
`174890280b340b89c5bfa092f6b4fb0e2dc2d7fc` was verified through GitHub API.
This is architecture research, not a checkpoint selection.

Run `cargo run -p mesh-engine --example gated-oracle`. The executable uses tiny
hand-authored weights and verifies routed aggregation against an analytic f64
result. Integration tests independently calculate odd-shape projections in f64
and cover both normalization policies, ties, top-k boundaries, budgets, shape
errors, NaN/Inf and arithmetic overflow. No PyTorch/checkpoint oracle has run.

Limits: no learned checkpoint imported, tokenizer, attention, shared-expert path,
KV cache, decoding, quantization, accelerated backend or network gated execution.
This does not complete M6 and does not select Mixtral-8x7B as the initial model.
The next increment should select a small licensed checkpoint, pin immutable model
and reference-code revisions, implement bounded named-tensor loading, and compare
real expert/router tensors against an independent framework before distribution.
