# Real gated experts over QUIC

2026-10-24. The opt-in real-expert example now selects persistent TLS or QUIC
through the existing authenticated transports and protocol v2. TLS remains the
default. Both roles use the same universal Peer. No new kernel or protocol.

## Same-host process experiment

Reuse the pinned Apache-2.0 OLMoE weights and independent PyTorch CPU oracle from
[the real FFN experiment](olmoe-sparse.md): 14 of 64 experts, disjoint even/odd
files, input 2048, hidden 1024, top8/full-bank softmax, BF16 decoded to F32.
The two inputs are artificial hidden vectors. This is not whole-model inference.

Three trials reverse provider roles and alternate transport order. Fresh
provider/client processes and decoded caches are used per case; OS/page-cache
effects remain. Twelve process cases pass 24 inferences and 49,152 output values,
maximum absolute error 3.91155481338501e-8. Each case uses one connection and reuses
it for subsequent successful requests. A separate small automated gated-catalog
test checks three inputs against an independent scalar formula, with one local
and one remote expert and a reused QUIC session.

[Raw samples](real-transport-results/processes.json),
[environment](real-transport-results/environment.json),
[QUIC faults](real-transport-results/quic-faults.json) and
[TLS faults](real-transport-results/tls-faults.json) contain executed evidence.

| Provider / input index | TLS mean ms | QUIC mean ms | Samples per transport |
| --- | ---: | ---: | ---: |
| Even / 0 | 209.033 | 189.639 | 3 |
| Even / 1 | 172.476 | 149.071 | 3 |
| Odd / 0 | 198.715 | 186.781 | 3 |
| Odd / 1 | 160.427 | 155.410 | 3 |

Endpoint construction means: TLS 0.000167 ms, QUIC 2.4892 ms. This creates client
transport state, excluding identity/catalog/oracle loading. Describe means:
TLS 3.37747 ms, QUIC 3.0442 ms, including successful connection setup and application
handling. Inference includes routing, local/remote weight loading, arithmetic and
serialization. Client-process walls additionally include startup and teardown.
These timings overlap: do not add them or call their difference wire latency.

Observed QUIC means are lower in this small batch. Uncontrolled power state,
CPU scheduling, page cache and storage prevent a causal speedup claim. This is
not physical LAN, independent hardware capacity or a latency distribution.
Input order is fixed per process; the second input may reuse decoded experts.
Do not label these cold-SSD versus warm-cache measurements. RSS is unmeasured.

Both transports pass five negative probes: incompatible catalog, untrusted
client, missing remote weights, absent endpoint and silent handshake peer.
All return exit 2 and empty stdout. QUIC absent/silent times are 2.04770/2.05408s;
TLS 2.04802/2.04201s. The silent QUIC peer is a bound UDP socket sending nothing;
the TLS peer accepts TCP but never speaks TLS. These are per-operation transport
deadlines, not CPU preemption or recovery after mid-inference provider loss.

The first QUIC certificate probe correctly failed but its harness expected
`UnknownIssuer` instead of the observed `connection lost`. That harness assertion
was corrected and all five probes rerun. The generic error alone does not prove
the cause: the controlled test changes only the identity, and existing QUIC unit
tests separately verify mutual authentication/exact pinning. PERF-039 retains
this unsuccessful attempt. No automatic replay or insecure fallback was added.

## Reproduce and resource effects

Prepare bundles/identities using [real-peers.py](real-peers.md), then on Windows:

```powershell
cargo build -p mesh-peer --release --features real-model --example real-peer --locked
python benchmarks/real-peer-transports.py --lab .local-lab/real-peers-NEW --output .local-lab/real-transports-NEW --trials 3
python benchmarks/real-peer-faults.py --lab .local-lab/real-peers-NEW --output .local-lab/real-quic-faults-NEW --transport quic
python benchmarks/real-peer-faults.py --lab .local-lab/real-peers-NEW --output .local-lab/real-tls-faults-NEW --transport tls
```

Trials 1..8, default 3; output directories must be new. The comparator checks
identical catalog/oracle bytes and exact disjoint placement, retains partial
reports on failure, and kills only owned child processes. Source files are not
modified. Python is development-only; no Python runtime dependency is introduced.

```text
real-peer ROOT IDENTITY_DIR TRUST_CERT serve|check ADDRESS even|odd [tls|quic]
```

The optional seventh argument defaults to `tls`. Select `quic` at both endpoints;
unknown transports fail before model loading. QUIC creates a UDP endpoint on the
requester too. Stop owned processes to disable; omit `quic` for TLS or rebuild
without `real-model` to remove this example. Synthetic CLI defaults are unchanged.
The source limit is 32 MiB and decoded-cache payload budget 96 MiB; neither
includes router, source snapshots, workspace, network buffers or process RSS.
Activations remain visible to the authenticated participant. Files remain after
the harness finishes; manage ignored local weights/keys explicitly.

The dedicated-guest harness now accepts `-Transport tls|quic`, default `tls`.
PowerShell selectors are case-insensitive and normalized before the Rust invocation.
QUIC creates a temporary peer-restricted guest UDP 17881 rule instead of TCP.
Owned-VM/path/identity checks, hashes, deadlines, cleanup and initial-power
restoration remain enforced. Elevated Windows PowerShell and the existing
dedicated lab are prerequisites. No host driver, host firewall or shared network
is changed. Legacy TLS evidence remains valid; the validator rejects inconsistent
explicit transport labels. Do not interrupt active cleanup.

## Dedicated Windows client network

The existing two Hyper-V Windows 11 clients also passed real-expert QUIC in both
directions: four inferences, 8192 checked values, 16 remote expert executions,
one connection per direction, maximum absolute error 3.91155481338501e-8.
See [validated summary](real-quic-guest-results/summary.json),
[raw report](real-quic-guest-results/report.json),
[post-campaign audit](real-quic-guest-results/host-audit.json) and
[guest hardware](real-quic-guest-results/environment.json).

Even-provider inference walls were 412.297/334.514 ms; odd-provider walls
394.669/306.986 ms. First Describe took 11.364/8.989 ms; endpoint construction
2.858/5.419 ms. Catalog mismatch, missing remote weights and disconnected peer
returned exit 2 with empty stdout in 0.04828/0.09987/2.03913s. No watchdog killed
the requester. Certificate/silent-peer failures were checked in the separate
process experiment, not repeated between guests.

This campaign took 156.058s, including sequential boot/session preparation
43.925/40.155s and copy/hash preparation 22.410/20.002s. Those phases belong to
deployment rather than per-inference latency. They are nested within the campaign
wall and must not be counted twice. Cleanup verifies zero owned processes, rules
and UDP endpoints on the test port; both guests return to Off. A separate topology
check verifies owned disks/NICs/private switch, and supervisor exit is checked
before accepting saved evidence. Temporary rules are removed; per-run files remain.

Reproduce from elevated Windows PowerShell using the existing lab:

```powershell
./benchmarks/test-real-hyperv-peers.ps1 -ManifestPath MANIFEST -SourceLab SOURCE -OutputDirectory NEW_DIRECTORY -Transport quic
./benchmarks/summarize-real-hyperv-peers.ps1 -EvidenceDirectory ./docs/benchmarks/real-quic-guest-results -OutputPath ./target/real-quic-summary.json
```

The first command executes owned guests and needs elevation. The second only
checks saved evidence, needs no VM/admin/weights, and runs in CI. The guest run
is a correctness/failure baseline, not a matched A/B with the earlier TLS run:
no two-host QUIC speedup is established. Virtual Ethernet shares one physical
host and is not physical LAN, XDP acceleration or independent RAM capacity.

All costs and limitations belong to [PERF-039](performance-index.md#perf-039--real-gated-experts-over-quic).
