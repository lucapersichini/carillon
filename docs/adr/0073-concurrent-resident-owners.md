# ADR 0073: a resident owner serves many session peers at once, and every node can be a session peer

Date: 2026-11-01. Status: accepted for the code and the owned-cloud example; the effect is measured in
[PERF-108](../benchmarks/mesh-users.md). Builds on [ADR 0069](0069-resident-split12-layout.md), [ADR 0070](0070-cache-accounts-resident-bytes.md)
and [ADR 0072](0072-lockstep-batching.md).

The aim of the project is a mesh in which every participant is both a user and a provider: each PC holds a share of the experts of
the model and runs the session of its own user. Until now the pilot had one session peer and three nodes that only owned experts, and
an owner served one connection at a time, its experts behind a lock that refused a second caller ("provider busy"). So two users could
not share an owner at all, whatever bandwidth it had left, and the speed of one user said nothing about the speed of several.

Decision.

1. **A sealed resident shard is read without a lock.** Once the whole shard of an original-BF16 owner has been loaded and verified, no
   request can load or evict anything any more. `RealCatalog::resident_experts` then hands out read-only shared handles to the
   decoded experts (`ResidentExperts`; the cache keeps its entries behind `Arc` and `handles()` lists them without touching the
   order or the counters), and `RealPeerModel` executes through them. Any number of connections may use them at once; each result is
   bit-identical to the locked path (tests: eight threads over the catalog, four over the peer's message handler). The locked path
   remains for everything else (offloaded experts, F32).
2. **An owner may serve several connections at once.** In the laboratory example `MESH_LAB_OWNER_CONNECTIONS` (1 to 8, honored only on
   an owned pilot node) runs that many connection threads on the same listener; a session that fails is counted in the metrics and does
   not end the owner, and the pilot job refuses a run that had any. With `MESH_LAB_OWNER_STOP_FILE` the owner serves for as long as
   session peers come, however many connections that takes, and ends when the file appears. The owner trusts a list of pinned leaves,
   not one: every node of the mesh.
3. **Every node can be a session peer.** The example `resident-user` keeps the dense weights and the router and no expert, and asks all
   four owners, its own included over the private address, for every expert and every block of the vocabulary head; it generates its
   prompt repeatedly from a given instant so that users on several nodes run at the same time. Nothing about an expert's result depends
   on who asks.
4. **Not changed.** The product node still serves one connection at a time per call of `serve_tls_persistent`; the loop that runs
   connections in parallel lives in the laboratory example. There is no admission control, no fairness between users, no limit on the
   cores or the bandwidth that users may take from the owner of the node they run on (R5, R8), no replica of an expert and no
   capability negotiation.

Consequences (PERF-108, four `4 vCPU / 32 GiB (AMD EPYC 9R14)`, 32 tokens, original BF16 OLMoE). Owners serve one to four users at once with the same
logits. One user makes 21.96 tokens per second; four users together make 50.4 (2.3 times) and each of them 12.6 (0.58 times): the
total grows, the speed of each user does not stay flat from the first extra user, because the expert dispatch grows by 8.7ms per token
for every user added. PERF-109 ruled out the cores: with the session peer on cores of its own (or on nodes of eight cores) the speed
of each user gains 1-3%, and the owners use 1.8-2.2 of their four CPUs with four users, spending the same CPU time per token whatever
the number of users; they wait while about half of their cores are idle. PERF-110 and [ADR 0074](0074-callers-do-not-queue-behind-helpers.md)
then ruled out the three process-wide helper threads that the connections of an owner share (the speed of one to four users does not
change). What is left fits requests that arrive together being served at the memory bandwidth of the node: not measured. Beyond what one mesh of this size can carry, the answer is more nodes, a replica of the mesh, or
a larger model, as decided by the owner of the project; none is built.
