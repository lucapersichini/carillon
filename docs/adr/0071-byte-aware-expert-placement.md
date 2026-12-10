# ADR 0071: experts are placed on peers by the bytes each peer admits

Date: 2026-10-31. Status: accepted; builds on [ADR 0070](0070-cache-accounts-resident-bytes.md).

The aim of the project is a model whose weights fit the memory of the mesh while exceeding that of any one
participant. Until now the shares were fixed by hand: the laboratory pilots gave peer `s` the experts `id % 4 == s`, so
four peers needed the same memory, and neither the protocol nor the scheduler knew how much a peer could hold. Ordinary
business PCs do not have the same memory, and after ADR 0070 a peer's budget counts the bytes its experts really occupy,
so a plan can finally be made in the same unit the peer enforces.

Decision.

1. **Peers state what they admit.** `Advertisement` gains an optional `memory_budget_bytes`: the decoded-payload bytes the
   peer admits for experts, with its own overhead (dense weights, KV cache, scratch) already taken out. It is the first
   eight bytes after the expert list; a frame without it is byte-for-byte the frame of before, a decoder accepts both
   lengths and refuses any other. Peers that own a real catalog or a cached store advertise their cache budget; synthetic
   peers state nothing. The figure is a claim by a peer, not a verified fact: a peer that over-states it fails its own
   residency admission, which is the enforcement, and the plan only decides who is asked to hold what.
2. **A pure planner decides.** `mesh_scheduler::placement::plan(experts, size, peers)` gives each peer a set of experts
   such that it stays within what it admits and the load (experts over weight) is as even as it can be. The rule of what
   a budget admits is the one of a resident shard's admission (ADR 0070): `n` experts fit when `expected * (n - 1) +
   reserve <= budget`, where `reserve` is the plain size the cache reserves before a load and `expected` the size an
   expert is expected to occupy resident. By default a peer's share is proportional to what it can hold; a caller can
   give weights (a measured speed, say). Experts are dealt one at a time to the peer that would then be least loaded, ties
   to the lowest index, so equal peers get `id % peers` as the laboratory shards did and unequal peers get their experts
   interleaved by identifier. The plan fails, before anything is loaded, when the peers together admit fewer experts than
   the model has.
3. **The expected size comes from the shape.** `mesh_engine::bf16::estimated_expert_resident_bytes(input, hidden)` is the
   planes, row offsets and table of the split layout of its three matrices plus 1% for escapes (75.9% of the plain words
   for an OLMoE expert, more for small matrices whose row offsets weigh more), the plain size without the layout; resident
   shard admission uses the same estimate, replacing the flat 76% of ADR 0070, which small authored experts exceeded.
4. **`mesh_peer::placement` connects them.** `plan_from_advertisements` builds the plan from peers' advertisements after
   checking they serve the same model and state their budgets; `expert_size_bf16` and `expert_size_f32` give the sizes;
   the example `plan-placement` prints a plan for budgets given on the command line.
5. **Not decided.** There is still no automatic orchestration: a coordinator that probes peers, plans, and restarts them
   with their shards is a deployment to build on these pieces (a served subset is immutable for the life of a `Peer`, so a
   peer states its budget before it holds a shard). Replicas (an expert on more than one peer), moving experts when a
   peer joins or leaves, and unequal shards in the owned-cloud staging jobs (which still build `id % 4` archives) are
   later changes. The scheduler's two-lane runtime assignment is unchanged.

Consequences. A mesh of three PCs that admit 2.34, 3 and 4GiB of expert payload holds the 1,024 experts of OLMoE as 257,
329 and 438 experts, each inside what its owner admits (`plan-placement 2400 3072 4096`), where equal shares of 342
experts would need 3.04GiB on every machine and the smallest could not take part. The protocol frame grows by eight bytes for peers that state a budget; peers that do not are
unchanged on the wire. Because the plan is advisory, a lying or mistaken budget shows up as a refused preload, not as a
wrong result; no authentication of the figure is attempted beyond the authenticated transport that carries it.
