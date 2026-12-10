# ADR0057: do not promote the current exact scalar-group kernel

Status: accepted measured decision, 2026-10-29.

The matched single-node OLMoE comparison runs the same16authenticated experts as
PERF-078, with8synthetic vector inputs, sequential faer and the existing scalar
group/SwiGLU prototype. All fixed numerical checks pass, but grouped median calls
are25.69..27.47times slower than faer and payloads61.9..62.3%larger. Cold group
construction adds598..704ms per expert. Zero of16wins the measured comparison.

Retain faer as the optimized option; keep existing reference defaults and the
benchmark as optional research tooling. Do not integrate this scalar prototype
into runtime backend selection or full generation. Preserve the algebraic44%
multiply reduction separately from observed execution cost. Implementation
improvements, other models, input batches and data representations remain open
research questions requiring new measured evidence, not an assumed gain.

The study is not a full-model/token-rate, distributed or per-method RSS result.
Peak RSS includes both representations and construction. Original supervisor
exit1 from expired credentials during deletion polling is preserved; cleanup was
resumed with fresh credentials only after termination, and all owned resources
and the temporary role were verified deleted. No paid retry occurred.

Evidence: [PERF-079 results](../benchmarks/distributive-catalog.md).
