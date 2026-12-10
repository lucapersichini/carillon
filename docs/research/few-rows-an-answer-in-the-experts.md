# Next experiment: few rows an answer inside the experts of Qwen3-30B-A3B, and whether one user gets about three times faster (planned, nothing measured)

2026-11-12. Companion to [ADR 0100](../adr/0100-seventy-tokens-a-second-for-one-user-heads-over-the-owners-several-tokens-a-pass-cpu-kernels.md), [ADR 0082](../adr/0082-neuron-selection-with-a-low-bit-chooser.md) and proposal I5 of the [lookup-study note](lookup-study-ideas-for-the-ring.md). **Status: the next experiment, asked for by the project's owner; nothing below is measured on Qwen3-30B-A3B.** The rules are written here before anything is run.

## The idea and the hope

An expert computes all of its 768 neurons for every token (gate and up 768 x 2048, down 2048 x 768). If each answer needed only a few of them, found by a cheap marker of the input, an owner would read a fraction of the expert's bytes. The project's owner asks whether this makes one user about **three times faster**: from the 20 to 23 tokens a second of today towards 60, on CPUs only, with the 30-billion-parameter model.

## What the repository already knows

- **On OLMoE, with the weights unchanged, the idea was run end to end and closed on speed** ([ADR 0082](../adr/0082-neuron-selection-with-a-low-bit-chooser.md), [PERF-121](../benchmarks/neuron-selection.md)): keeping the 55 percent of the neurons that a 3-bit copy of gate and up ranks highest costs nothing measurable in the next word (+0.0058 +- 0.0040 nats), but one user ran at **0.838** of the exact speed. A selected call took 406 to 450 microseconds against about 310 for the dense one: about 100 are fixed (waking the helpers, choosing the neurons) and about 90 the separate stream of each kept neuron in the down projection. At 40 percent kept the cost was +0.0352 nats and the speed 0.902.
- **How few neurons the exact weights allow** ([PERF-118](../benchmarks/approximate-experts.md), [PERF-119, PERF-120](../benchmarks/neuron-predictors.md)): in OLMoE about half. The separate study read, on the dense layers of Qwen3-0.6B, that even an oracle needs 35 to 60 percent of the neurons for an output 10 percent off (outside this repository; note I5). **Not measured on the experts of Qwen3-30B-A3B.**
- **Where a token of the ring goes** (measured, [PERF-157](../benchmarks/performance-index.md), ADR 0100): of 49.24 ms, the attention exchange is 20.4 ms, the experts' ask 24.8 ms (48 layers of 517 microseconds; the busiest of sixteen owners streams about 1.6 experts of 0.31 ms a layer), the head 1.7 and the session peer's own work 2.3.

## What the measured token allows (derived, not measured)

This road works only on the experts' ask. If an owner read nothing at all, an ask would fall to about the floor of a sixteen-way exchange (164 microseconds, PERF-130): 48 x 170 = about 8 ms instead of 24.8, a token of about 33 ms, **about 1.5 times** today's speed. At 15 percent of the rows read and no fixed cost: about 35 ms, 1.4 times. At 15 percent with the fixed cost a selected call had on OLMoE (about 100 microseconds, 1.6 calls a layer at the busiest owner): about 43 ms, 1.15 times. **Three times is a token of 16 ms, and the attention exchange alone is 20.4 ms: this road cannot give three times by itself.** It would have to come together with fewer or cheaper exchanges, which ADR 0100 treats apart. With the low-bit copies an expert is already 2.7 to 3.2 times fewer bytes (PERF-143, PERF-144), so on top of them the gain is smaller still.

## What is new against ADR 0082

1. The model: experts of 768 neurons instead of 1,024, in a ring of sixteen owners instead of four.
2. The share: the hope is 10 to 20 percent of the neurons, which exact weights are not expected to allow. It would need **weights adapted for it**: the experts fine-tuned, with the original model as the teacher, until few neurons carry each answer and a marker finds them. That changes the weights. It would be an opt-in option under [optional-features](../optional-features.md) with its own report of the cost in the next word (limit +0.03 nats, [ADR 0097](../adr/0097-low-bit-weights-what-is-tested.md)), never the exact path, and fine-tuning a model of this size needs graphics cards and a budget outside this pilot's: a decision of the project's owner, not taken here.

## Steps, cheapest first, each with its rule written before

1. **Local and free: the selected call at Qwen's expert shape.** `select-bench` (crates/mesh-model/examples) with experts of 768 x 2048 from memory, keeping 10, 20, 30 and 55 percent, one to four threads on pinned cores, order rotated. *Rule:* go on only if at some share of 20 percent or less the selected call takes at most **0.6** of the dense call with four threads. On OLMoE's shape at 55 percent the same laptop read 0.98, and the nodes were slower than the dense call.
2. **In the next cloud launch that is run for other reasons, not a launch of its own: the census on real inputs.** As PERF-115 and PERF-118 did for OLMoE: by layer, the share of an expert's neurons an oracle needs for an output 5, 10 and 20 percent off, and the cost in the next word with teacher forcing when only that share is computed. *Rule:* the exact weights qualify only if 20 percent of the neurons or fewer keep the cost within **+0.010 nats** (ADR 0082's limit). If they do, the selection of ADR 0082 is run on the ring at that share with ADR 0082's speed rule (at least 1.05 times the exact runs, no repetition below 1.00).
3. **Only if step 1 passes and step 2 says the exact weights need more than 20 percent:** put the adaptation of the weights to the project's owner with a price, the derived gain above and the cost it would have to stay under. Not planned before that.

## What would count as the answer

For the owner's question ("does it give three times"): the tokens a second of one user on the ring of sixteen at a short context, selection against the exact runs on the same nodes and prompts, with the cost in the next word beside it. The derived figures above say what to expect (1.15 to 1.5 times at best); the experiment is what decides.

## Not measured

Everything about Qwen3-30B-A3B in this note: the share of neurons its experts need, the time of a selected call at its shape, the fixed costs on the nodes, any effect on the step, and whether adapted weights keep the model at 10 to 20 percent of the neurons.
