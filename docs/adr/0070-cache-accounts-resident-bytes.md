# ADR 0070: the expert cache accounts the bytes an expert really occupies

Date: 2026-10-31. Status: accepted; builds on [ADR 0069](0069-resident-split12-layout.md).

ADR 0069 made the 12-bit split layout the default resident form of qualifying BF16 matrices and left the accounting
alone: `payload_bytes` stayed the logical size (2 bytes per weight) so that cache admission and the shard budget did not
depend on which matrices qualified. The consequence is that the pilot's owners needed 24% less memory
([PERF-103](../benchmarks/split12-pilot.md)) while the cache, which exists to bound that memory, went on counting the
plain size: a peer with a given budget held the same number of experts as before. The project goal is capacity beyond
one participant, so the saving has to reach the budget.

Decision.

1. **The cache reserves the largest size and accounts the real one.** Before it loads an expert the cache still evicts
   until the expert's declared size (the plain words, the largest it can occupy) fits the budget, so a load can never
   overshoot. Once loaded, the entry is accounted at `Bf16GatedExpert::resident_bytes`, which is about three quarters of
   that for the split layout. A load that occupies more than its reservation, or nothing, is refused. A hit still
   repeats the declared reservation (a changed declaration is refused), kept apart from the accounted size.
2. **Budgets bound resident bytes.** `CacheMetrics::resident_bytes` and `ResidentReport::resident_bytes` are the bytes
   the experts occupy; `payload_bytes` of a report stays the logical size of the shard. F32 experts and plain BF16 experts
   are unchanged (both sizes are equal). The tensors still count `payload_bytes` as 2 bytes per weight; `resident_bytes`
   reports the real size.
3. **Resident shard admission plans with an estimate.** Before any I/O the shard must fit the budget with its first
   `n - 1` experts at the expected size (`mesh_engine::bf16::estimated_expert_resident_bytes`, computed from the shape
   of the expert's matrices since [ADR 0071](0071-byte-aware-expert-placement.md); it was a flat 76% of the plain size
   when PERF-104 ran, and is 75.9% for an OLMoE expert; the real experts measure 74.8-75.2%; 100% without the split
   layout or AVX2/FMA) and the last one at its full
   reservation, which the eviction rule needs. The warm-up then loads the shard without any eviction, and fails, leaving
   resident service disabled, if the real sizes do not bear the estimate out. The estimate is a planning figure, not a
   guarantee; it changes with the layout, never silently.
4. **Not decided here.** When this ADR was written peers advertised no memory capacity and the laboratory shards were
   `id % shards`; how shards are sized for peers of different memory is [ADR 0071](0071-byte-aware-expert-placement.md).
   The 2% escape limit and the estimate are revisited with data from other models.

Consequences. A peer whose budget is B holds up to about 1/0.75 of the experts it held before (33% more), and the
owners of the pilot admit their 256-expert shard with a decoded-payload budget 22% below its logical size
([PERF-104](../benchmarks/split12-capacity.md)). The cost is that a shard admission can now fail late (a checkpoint
whose experts have heavy exponent tails keeps some matrices as plain words and occupies more than the estimate), after
loading experts, rather than at preflight; the failure is loud and leaves the peer unsealed.
