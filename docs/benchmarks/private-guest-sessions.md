# Shared sessions and parallel experts on two Windows guests

This development gate combines authenticated owner sessions, shared dense/K/V
coordination and disjoint expert storage on two dedicated Windows 11 clients.
The coordinator's three control clients remain local to its guest. Expert
activations/results cross the private Hyper-V switch to the other guest.
This is neither physical-LAN measurement nor capacity beyond one physical host.

## Reproduction

Build existing examples with stable pinned Rust, then use elevated PowerShell
as the owner of the existing dedicated manifest:

```powershell
cargo build -p mesh-peer --features model-generation --release --example session-service --example full-model-peer --locked
cargo build -p mesh-peer --features model-generation --release --bin mesh-peer --locked
.\benchmarks\test-session-hyperv.ps1 -ManifestPath MANIFEST -Source VERIFIED_GENERATION -Catalog VERIFIED_FLAT_CATALOG -Output NEW_PRIVATE_DIRECTORY
```

Inputs/output must be under ignored `.local-lab`; no fixture download, VM
creation, host driver/network change or cloud provisioning occurs. Both guests
must initially be Off. Approximately 3.6 GB selected BF16 bundles are copied only
once, partitioned by expert parity; dense weights go only to the coordinator.
Identical catalog metadata does not imply locally present expert files.
Copy hashes and parity checks precede execution. The harness checks disk reserves
and retains partial deployment/failures instead of silently deleting evidence.
To recover a terminated failed preparation, pass
`-ReuseDeploymentReport FAILED_REPORT` with a new output directory. Both guests
must be Off, the failed supervisor absent and the old report/deployment under
the owned namespace. Existing identities are reused; existing copied files are
accepted only after SHA256 equality, missing files copied, mismatches retained
and rejected. This avoids duplicating several GB after a verification error.
It creates new per-campaign trial folders and supervisor filenames, preserving
previous failed trials. It does not resume RPC positions or an active trial.

Each transport runs three users with two predictions each, one user delaying
1500 ms before Next. The fixed native trace remains prompt `The`/510 to 806 to 2181.
Replay, wrong-position and post-cancel checks accompany each context. An untrusted
certificate is rejected. Another context is abandoned while a healthy owner
executes; expiry is checked between synchronous callbacks. The host supervisor
stops only its owned worker, checks Fault/NotOpen, then explicitly restarts it.
A fresh context must complete the real trace with the same coordinator.

The three transports each target 10 successful predictions/503040 logits/20480 hidden
values against the existing independent oracle,575 successful remote expert
executions plus one injected failed attempt, seven admitted/removed contexts,
peak 3 contexts and at most 2 MiB K/V, finalzero contexts/K/V. These are assertions,
not a declaration that an unexecuted campaign passed. Worker restart is explicit;
the runtime does not automatically retry a failed token or reconstruct its K/V.

The optional raw examples accept trailing `--private-lab` for expert endpoints
only; default remains loopback. Reject public/wildcard/link-local destinations
and portzero. mTLS remains required and activations are visible to the trusted
worker. QUIC's ephemeral client UDP bind uses the guest routing table. Disable
by omitting the flag. No ordinary `mesh-cli` option is added. See ADR0041 and
[optional features](../optional-features.md).

## Timing and retained resources

The host report times boot/deployment/trials/cleanup; guest reports time inference
and client RPCs. These clocks are separate and nested costs must not be added.
Nominal 200 ms coordinator memory polling and 500 ms host worker polling include
observer/PowerShell Direct overhead and OS scheduling. Publish actual relative
sample timestamps, not an assumed polling precision. Resident/private peaks for
different guests are not a synchronized total; private bytes are committed memory.
No global OS CPU/RAM quota or hard kernel preemption is imposed.

All run folders, copied bundles, certificates/private keys and failure logs remain
inside dedicated ignored lab storage/guest run directories. Cleanup removes only
the trial's temporary guest rules and processes, and shuts down the initially-Off
guests. No host compaction/deletion or cleanup of unrelated resources is attempted.
Use `python benchmarks/summarize-guest-sessions.py SAVED_SUMMARY.json ...` to
validate saved numerical/lifecycle evidence without VM access or model loading.

Results and limitations are indexed in **PERF-054**. Transport ordering is fixed,
one run per mode, shared host/OS cache/thermal conditions uncontrolled; comparison
must not be presented as a transport speedup, physical capacity or long-chat test.

## Executed results (2026-10-25)

All three transports passed on 2 vCPU/4 GiB Windows 11 guests. Across them 30 native
predictions compare 1,509,120 logits/61,440 hidden values; every trial releases all
seven admitted contexts and ends withzero K/V. Untrusted identity, replay,
position/cancel, idle expiry, worker loss and fresh-context recovery are verified.
The first attempt failed during metadata verification; a second stopped at a
PowerShell process-code check despite the untrusted client returning passed.
Both failures, corrective changes and costs remain in PERF-054 and saved generic
failure summaries. Neither partial attempt is counted as a model success.

| Mode | Main six predictions | Full guest lifecycle | Worker-loss RPC |
|---|---:|---:|---:|
| TLS |28.447 s|62.794 s|10.351 s|
| Persistent TLS |27.348 s|51.311 s|0.221 s|
| QUIC |28.060 s|54.739 s|2.034 s|

Lifecycle includes 10 predictions, control/startup and intentional fault/restart;
these are not matched transport speedup measurements. Host supervision, boot
and deployment have separate times. Backend queue maxima remain around 9 s;
remote expert parallelism does not eliminate control admission delays.
Coordinator resident peak is about 2.44 GB and worker about 456-457 MB, sampled
separately without OS/VM overhead. No simultaneous-sum or memory-cap claim.
Both guests are Off and temporary rules removed after the campaign.

[Raw generic evidence and analysis](private-guest-results/analysis.json),
[campaign/deployment/cleanup](private-guest-results/campaign.json) and
[environment/binary provenance](private-guest-results/environment.json) are
committed; private logs/identities remain ignored. Exact timing boundaries,
observed polling gaps, failure costs and caveats are centralized in PERF-054.
Next is gated independent-hardware validation; no cloud resource was created.
