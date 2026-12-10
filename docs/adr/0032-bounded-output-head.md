# ADR0032: bounded output head and downstream cache transaction

Status: accepted for CPU reference components, 2026-10-25.

Add model-agnostic `mesh_engine::OutputHead`: RMS normalization followed by a
row-major `[vocabulary, hidden]` projection into raw logits. Ownership is explicit
and immutable. No output softmax, bias, tied-weight policy, token selection or
tokenizer is implied. Use the existing reference dot product and checked tensor
representation; no new numerical dependency or unsafe code.

Accept 1..128 rows. Preflight checked normalized-hidden plus returned-logit
payload before either output is allocated; reject wrong width, insufficient
budget and nonfinite output. Input, weights, allocator metadata and process RSS
are excluded. Source snapshot/decoded-weight budgets remain independent.

Extend `DecoderStackSession` with fallible `append_with`, whose final callback
receives the last layer's hidden tensor and can return a different type. It
executes before the deepest K/V commit. If normalization/projection or another
downstream stage returns an error, every old layer prefix remains intact.
Existing `append` delegates with the identity completion. Callback allocations
need their own budget and are additional to stack workspace; external provider
work/cache/accounting are not rolled back or implicitly retried. Returned-error
atomicity does not promise process/panic recovery or distributed transactions.

Four new meaningful tests cover an independent multirow norm/projection formula,
shape/admission limits, numeric overflow and downstream failure after a nonempty
prefix followed by explicit retry. The real development comparison imports
actual OLMoE final norm and the full 50,304-row head from pinned BF16 tensors,
then checks all logits after the existing first two layers against PyTorch.

The pretrained architecture has16layers. Applying its head after only2 is a
deliberately **truncated diagnostic network**: outputs are not full-model logits
or meaningful next-token predictions. This does not establish generation quality,
full-model loading, distributed head execution or capacity/scaling. See
[reproduction and results](../benchmarks/output-head.md), PERF-045.

Next: native tokenization with pinned vocabulary semantics, then admission and
loading of all remaining layers before claiming bounded real-model generation.
Keep CPU-only execution and source/decoded/persistent/transient resource domains
explicit. Do not conflate a component oracle with an operational language model.
