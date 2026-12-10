# ADR0053: separate adaptive decisions from decoded weights

Status: accepted for an opt-in library experiment, 2026-10-29.

Rebuilding and timing a reuse plan after each lazy weight reload could erase its
benefit. `RealCatalog` now owns bounded process-local decision metadata separately
from its existing decoded-weight LRU. Ordinary execution remains unchanged.

Under `faer-cpu`, explicit `set_adaptive(Some(config))` and
`execute_adaptive`/`infer_adaptive` enable this path. Reassociation additionally
requires `allow_reassociation: true`. Admission uses a bounded exact-block sample,
structural reuse, numerical probes and three paired timing rounds. Otherwise the
choice is faer. Selection is cold; a hot decision uses a HashMap lookup and branch.

The namespace binds catalog/model identity, architecture/ISA, fixed vector/f32/
row-major/sequential semantics, backend version and configuration. Entries bind
expert ID, authenticated file digest and ordered tensor names. Reconfiguration
drops all decisions. The catalog always obtains a verified immutable weight-cache
entry before using a decision. Index-only plans retain no tensors, pointers or
activation values; verified weight reloads can reuse them safely. Shape and layout
are fixed by catalog admission, not supplied independently by callers.

Decision LRU and plan-payload LRU have separate bounds. A plan-only eviction
retains the choice and permits rebuilding indices without repeating calibration;
a decision eviction may require selection again. Neither survives process exit.
Failed CSE execution demotes that entry and attempts faer once locally; this is
not a remote retry mechanism. Probes and reassociation tolerance do not guarantee
accuracy for every future input or a complete pretrained model.

Limits describe logical payloads/construction envelopes, not allocator or RSS
caps. Existing decoded-weight budgets remain separate; dense weights are not
compressed by this change. Calibration limits admit synchronous calls rather than
preempting them. Whole-model/peer dispatch and CLI integration are deferred until
real duplicate rates and end-to-end accuracy/performance are validated.

Evidence: [PERF-077 report](../benchmarks/runtime-adaptive-catalog.md).
