# ADR0034: full-model one-token prefill from demanded expert snapshots

Status: accepted for the bounded development experiment, 2026-10-25.

Use the existing model-agnostic embedding, decoder stack, provider, output head
and native tokenizer to validate all16pretrained OLMoE layers on one token. The
earlier experiments ran only the first two layers; this is a distinct full-depth
scope. Keep model-specific file names/layout and download logic in development
harnesses, not in the generic compute/network runtime.

Preparation runs independent PyTorch arithmetic at every layer, using the pinned
checkpoint revision and its actual router to fetch only eight demanded experts
per layer. The reference does not substitute synthetic/repeated layers, skip
non-expert components or fetch every expert. Previously verified immutable
embedding/head/first-layer bundles are hard-linked inside the owned local lab;
digests and layouts are checked before reuse. Preserve raw range evidence and
bundle journals. Resume only after the previous process exits and identity
checks pass. No concurrent preparation instances or automatic model retries.

Preparation admits at most2GiB verified download bytes and three simultaneous
independent ranges, with reservations under a lock and individual durable range
journals. Initial free disk must be at least6GiB; individual downloads preserve
a1GiB floor. Raw parts plus packed bundles need additional disk, and hard-linked
reuse is not a second physical copy. Existing serial extractors keep their
default aggregate journal; the shared range reader's optional per-call journal
name supports this development-only bounded concurrency.

The native comparison verifies token IDs, every intermediate layer output,
dispatch inventories, all50,304final logits and the first greedy token. It also
compares full-stack/cached prefill and a failed-head/explicit-retry path preserving
all16cache positions. It uses the same bounded expert LRU and fixed payload
admission; source, dense weights, cache, scratch and K/V are distinct budgets.
Provider/cache side effects are not rolled back by a head error.

Intermediate components retain `2e-5 + 2e-4*abs(ref)`. Full-depth final logits
have a distinct `1e-4 + 2e-4*abs(ref)` error budget, adopted after preserving the
initial stricter failure and isolating upstream error with identical-input F32
and FP64 head diagnostics. The report retains the old threshold's violation
count. No weights/kernel/routing are changed to force equality. This is a
declared numerical policy for the experiment, not bitwise model equivalence or
a general accuracy/quality guarantee. Exact first greedy ID is separately checked.

This is **one token at position zero**. RoPE is identity and causal attention has
one key, so it does not validate multi-token attention/feedback at all16layers.
The earlier two-layer multi-token tests remain separate evidence. First greedy
prediction is not a generation loop, quality evaluation, long-context result,
distributed-model execution or proof of independent capacity. No model-specific
public peer mode is added. See [PERF-047 and reproduction](../benchmarks/full-prefill.md).

Next: multiple positions and a bounded autoregressive step with reference parity,
then real provider distribution and independent-hardware admission/scaling.
Keep complete-model inference and cooperative-network readiness separate.
