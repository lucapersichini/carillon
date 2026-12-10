# ADR 0005: Run universal peers over demand-loaded experts

Status: accepted for synthetic distributed experiments.

Adapt both memory and disk-backed models through `PeerModel`, retaining transport-independent execution. The disk store's trusted full-content identity and deterministic router permit compatibility checks without reconstructing the complete expert bank. Enforce advertised subsets and malformed-input checks before storage acquisition. Reuse the pinned cache's payload accounting and failure behavior.

Use explicit static placement: all selected experts advertised by a provider execute there. The previous at-most-one remote policy cannot execute partitions with both selected experts absent locally. Preserve route-order aggregation and explicit failures. No cost-aware scheduling or automatic fallback is implied. Add `run-distributed` to avoid the full local baseline that `compare` intentionally requires.

Keep v2 wire messages; failure code 6 means pinned cache capacity, and v2 already accepts arbitrary failure codes. Local cache telemetry remains outside advertisements. Expose per-iteration requester metrics and a server shutdown summary for reproducible experiments. Update older loopback benchmark connection limits for up to two remote experts; historical recorded measurements retain their original one-remote-expert workload.

Independent-process tests with complementary missing files and TLS establish partial materialization and numerical correctness. Benchmarking still shows substantial localhost and TLS overhead, with no demonstrated latency advantage. Persistent authenticated sessions, parallel execution, calibrated placement, asynchronous I/O and independent hardware tests are the next performance work. Do not proceed to giant real-model checkpoints based on this synthetic result.
