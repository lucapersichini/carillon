# Real OLMoE experts across two Windows11 guests

Completed2026-10-24. [Saved evidence](real-hyperv-results/report.json),
[validated summary](real-hyperv-results/summary.json),
[independent host audit](real-hyperv-results/host-audit.json),
[performance/cost index PERF-036](performance-index.md#perf-036--real-ffn-between-windows11-guests).

This extends [the real two-process prototype](real-peers.md) to separate Windows
guest kernels/NICs on a **private Hyper-V switch**. The existing dedicated lab
uses Hyper-V. No physical adapter is attached to the switch. This is
neither loopback nor a physical LAN/capacity/scaling result. No XDP, host network
driver, external Windows hosts, Kali, shared VM/switch, SecureBoot or cloud resource was changed.

Host i7-1355U/12logical CPUs,34,029,125,632bytes RAM, Windows11 Enterprise26300,
Micron2400A NVMe workspace (previous environment record). Each client guest:
Windows11 Enterprise Evaluation26300,2vCPU,4GiB fixed RAM, one Microsoft Hyper-V
Network Adapter,192.168.231.10/.11. Guest metadata is saved as
[A](real-hyperv-results/guest-0.json)/[B](real-hyperv-results/guest-1.json).
Both share host CPU/RAM/storage. Existing guest VC runtime and local protected
identities are reused; only public certificates are exchanged. Runtime binary
is Rust1.98.1 release, source `fe3dca9`, opt-in `real-model`, SHA256
`79E1CA3F09EE04C125478153130528A3E7B13FEA913F78A3FF31F08506DADAA7`.

Actual pretrained OLMoE BF16 bundles, promoted to F32/reference SwiGLU, revision
`6d84c48581ece794365f2b8e9cfb043c68ade9c5`. Same two artificial vectors,
input2048/hidden1024/64experts/top8/full-bank softmax and saved independent
PyTorch oracle as the preceding experiment. A receives eight even-ID expert
files, B six odd-ID files; neither receives the other subset. All catalog,
router, oracle, expert and executable transfers are SHA256 checked before use;
hashes are saved in the report. Identical catalog bytes, different physical files.
Only14of64 experts are materialized. Cache96MiB decoded payload/peer (four24MiB
experts), source limit32MiB; router/source/workspace/RSS excluded. Not a whole
process RAM quota. Guest files/logs remain in the recorded dedicated run folder
for reproducibility and are not deleted with the temporary firewall rule.

|Provider|Pattern inference ms / remote experts|Small inference ms / remote experts|Client process seconds|
|---|---|---|---|
|A, even IDs|268.7720 /3|210.5388 /6|0.7959899|
|B, odd IDs|263.8088 /5|191.7498 /2|0.5236650|

Four successful aggregate inferences/8192checked elements,32expert operations,
16remote. Maximum absolute error3.91155481338501e-8 (pattern) and
9.458744898438454e-11 (small), checked per element with
`abs <= 1e-5 + 1e-4*abs(reference)`. One persistent mutually pinned TLS connection
per direction,10/8requests,9/7reuses (including Describe). Provider startup
0.3952815/0.2419603s, separately measured. Inference walls exclude initial
Describe/TLS/startup; client process walls include those and oracle parsing/exit.
Both are nested in the whole campaign. No pure-wire timing or speedup claim.

Three real-provider failures, A provider/B requester: different catalog identity
0.0521889s, temporarily unavailable canonical expert14 file0.1470086s, provider
stopped2.0557122s. All native exit2, empty stdout, expected errors, no30s watchdog
kill. Two-second per-operation deadline; CPU execution is synchronous and not
preempted by this deadline. Catalog/source names are restored; no regeneration
or retry/partial output. The disconnected test occurs before connection, not
mid-token failure recovery. Certificate rejection and silent-handshake tests
were executed in the previous same-host real-peer campaign, not repeated here.

The four samples run once in fixed provider orderAthenB. Fresh decoded cache per
process, overlapping experts can benefit the second sample. Copies have just
written guest storage; OS caching/Defender, power/clocks and shared-host load are
uncontrolled. These data are insufficient for latency distributions or a matched
local/remote performance comparison. This is a real FFN sublayer; no complete
Transformer, tokenizer/text generation, natural hidden-state trace, real-model
QUIC/DHT/multi-provider scheduling, or capacity beyond one physical host.

## Reproduction and cleanup

Prepare the existing dedicated lab and real-process source bundles using the
linked procedures; build the real-peer release example. In elevated Windows
PowerShell under the recorded lab owner (credentials remain DPAPI-protected):

```powershell
& ./benchmarks/test-real-hyperv-peers.ps1 -ManifestPath .local-lab/MeshMoE-W11-4fd2d0db/manifest.json -SourceLab .local-lab/real-peers-final-20261024 -OutputDirectory "$PWD/.local-lab/real-vm-NEW"
```

Output must be new and directly under `.local-lab`. An exclusive campaign lock
and the setup lock prevent duplicate runs. Both VM IDs/names, owned disk and
credential paths, owner SID and private-switch/NIC bindings are checked first.
Only initially Off guests are started/stopped. The helper copies data through
PowerShell Direct, creates a unique run folder, and a guest-only inbound TCP17881
rule restricted to the other guest. It validates ready messages without consuming
the one TLS session. Requester process watchdog30s, provider readiness30s,
completed-session exit10s; boot retry admission180s. No driver is installed.
PowerShell Direct's own connection attempt is not preempted by that retry clock.

Finally the helper stops only owned-path processes, removes its named rule,
checks zero remaining processes/rules/listeners, and restores initial power
states. Saved evidence has both initially/still Off after graceful shutdown.
Independent host audit confirms both Off, unchanged owned disks/NICs/private
switch, no physical switch binding, supervisor exited and test lock absent.
Run-folder files are retained. Cleanup does not remove disks or shared resources.

Validate published evidence without Hyper-V, privileged access or real weights:

```powershell
& ./benchmarks/summarize-real-hyperv-peers.ps1 -EvidenceDirectory ./docs/benchmarks/real-hyperv-results -OutputPath ./target/real-hyperv-summary.json
```

Windows CI parses the harness and revalidates saved counts, placement, catalog
identity, error cases and cleanup. It does not boot VMs. The recorded initial
failed attempt and deployment costs remain in PERF-036. Next: natural hidden
states/real-model components and physical LAN capacity validation. The user also
queued a later isolated-client XDP experiment; compatibility and a matched
data-path adapter still need verification, and XDP was not part of these tests.

Follow-up: [real QUIC guest validation](real-transports.md) now also passes on
these dedicated clients. The timings above remain the original TLS campaign,
not a matched A/B comparison with that later run.
