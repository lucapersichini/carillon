# ADR0058: original-BF16 storage with an experimental opt-in CPU adapter

Status: accepted experimental library interface, 2026-10-29.

PERF-080 identifies a useful authored BF16-storage/SIMD path but leaves numerical
disagreements with the serial F32 reference. Introduce feature `bf16-cpu`, off
by default, with owned finite original BF16 tensors, bounded SwiGLU execution,
runtime AVX2/FMA dispatch and an explicitly selectable portable reduction.
Import original BF16 through the existing integrity-checked checkpoint reader;
reject implicit F32-to-BF16 rounding. Keep existing defaults and cache/protocol
paths unchanged. Do not advertise this library interface as a normal CLI option.

Preserve numerical evidence under fixed tolerances. Portable and SIMD use the
same blocked fused reduction; serial-reference equality is a separate check,
not a reason to hide failures or assert every finite input is safe numerically.
The diagnostic retains a failing overall exit when historical parity fails.
No production-default promotion, pretrained-model speedup or token-rate claim.

This isolated native prototype has no added dependency. Checked slice ranges
and runtime ISA guards justify its private unsafe intrinsic boundary, tested
with tails, signed zero/subnormals, original-bit preservation and resource/error
guards. More mature CPU integrations remain possible. Cache/catalog/real-model
integration requires further bounded, separately validated work.

See [API and numerical contracts](../architecture/bf16-cpu.md) and PERF-081.

Follow-up [ADR0059](0059-shared-typed-catalog-cache.md) implements explicit local
catalog/cache integration under the same feature. Full-model and remote
validation/default promotion remain outside these decisions.
