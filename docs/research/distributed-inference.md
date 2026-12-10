# Distributed inference

Revisions/licenses: [repository-pins.json](repository-pins.json). This review is documentary; Petals and Hivemind were not deployed or measured.

## Petals

https://github.com/bigscience-workshop/petals ; MIT.
Read README.md, LICENSE. Relevant next source audit: src/petals inference sessions, remote sequential execution, server handlers and DHT routing.

Documented distributed Transformer block hosting, sessions and Mixtral support; GPU contribution is the main documented serving path. Clients use Python/Transformers. CPU-only serving capabilities, quantization and memory budgets need per-backend verification; a requesting CPU process is not evidence of CPU expert serving. RAM/expert SSD lifecycle was not independently established.

Reuse session lifetime, health-aware routing, replicas and unavailable-host recovery. Layer/block hosting differs from top-k experts in each layer. Intermediate activations can expose private data; README recommends trusted private swarms for sensitive work. Direct integration high because of Python/PyTorch/Hivemind. Matching models, tensor semantics, sessions and protocol is required for interoperability; generic activation exchange is insufficient. Maintenance includes model and dependency compatibility.

Source: https://github.com/bigscience-workshop/petals/blob/main/README.md

## Hivemind

https://github.com/learning-at-home/hivemind ; MIT.
Read README.md, LICENSE. Relevant next audit: hivemind/dht/, hivemind/p2p/, hivemind/moe/ and protobuf schemas.

Documented decentralized PyTorch learning, DHT discovery, intermittent-node handling, decentralized MoE and parameter averaging. CPU/GPU and quantization depend on the hosted backend. A DHT neither controls expert SSD/RAM residency nor verifies numerical contribution. Training fault tolerance does not establish autoregressive inference latency. Reuse expiring advertisements, bounded lookup and availability estimates; direct Python stack integration is high complexity. Protocol compatibility and maintenance remain independent work.

Source: https://github.com/learning-at-home/hivemind/blob/master/README.md

## Concrete transport decision

Use bounded versioned framing and static loopback peers before discovery. Tokio is an async runtime, QUIC a transport and libp2p a peer framework; they solve different problems. Synchronous std TCP is sufficient for the first sequential experiment with deadlines and bounded tensors. Evaluate Tokio when concurrent sessions justify it; evaluate QUIC/TLS before authenticated LAN deployment and libp2p only when discovery/NAT traversal is required.

Every peer should eventually request and serve through the same runtime. Use model identity/revision, expert ID, shape/dtype, request ID, explicit errors, health checks and actual advertisements. Request IDs alone are neither authentication nor replay protection. Reject non-loopback deployments until authenticated encryption and authorization exist. Do not execute arbitrary peer code or accept filesystem paths.

Optimize the slowest selected expert's completion using RTT+transfer+queue+load+compute, accounting for shared bandwidth/CPU/disk contention. Compare static/local baselines; additional peers may increase latency but enable capacity. No distributed benefit is established by local FFN results.

Resource self-reporting is not contribution proof. Separate offered, attempted and completed service; local inference is not verified service to others. Public participation must address free-riding, Sybil identities, false capacity/results, collusion, reputation and new-peer bootstrapping. Contribution is opt-in with enforceable limits; no unrestricted client-only public mode is proposed.
