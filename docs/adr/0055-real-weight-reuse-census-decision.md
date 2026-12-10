# ADR0055: retain faer for the current block reuse strategy on sampled OLMoE experts

Status: accepted experimental decision, 2026-10-29.

The single-node cloud census covers16fixed, nonrandom experts across four layers
of pinned OLMoE, not all1024experts and not a routing-weighted sample. Within each
audited expert all full rows and32-value blocks are unique; zero of16pass the
current50%block-operation reuse gate. The cloud run performs no inference or
selector calibration. Retain faer for this strategy; do not enable current block
CSE merely because authored repeated-block fixtures were faster.

Per-row exact scalar grouping, without new quantization, reduces the theoretical
multiply count by43.9982%. That is a separate opportunity with unknown execution
cost and numerical reassociation effects. Prior authored scalar execution lost
to faer despite fewer multiplications. Next measure a bounded real-expert
faer/distributive A/B under matching weights, inputs, precision, thread allowance
and cache conditions. Include representation construction/storage, index traffic,
accuracy checks and negative controls before any full-generation integration.

No conclusion about other block sizes, cross-expert sharing, larger models,
whole-model quality, tokens/second or multi-user scaling follows. Keep runtime
defaults unchanged. All resources and the temporary execution role of this one
campaign are verified deleted; no automatic paid retry is authorized.

Evidence: [PERF-078 real census](../benchmarks/reuse-audit-real.md).
