# Real same-token execution across three lanes

`multi-model-peer` executes the fixed OLMoE trace with odd experts on the
coordinator and even experts split between two remote providers (`id % 4 == 0`
and `id % 4 == 2`). Routing uses current activations. Both remote peers contribute
to the same token; this extends the independent-pair cloud check.

This is an opt-in development example under `model-generation`, not ordinary
`mesh-cli` text generation or a public network mode. No new production dependency,
default, discovery policy, driver, VM or cloud provisioning.

## Build and reproduce

Requires pinned stable Rust/Git, existing verified generation/catalog fixtures,
and Python 3.10+ for the development supervisor (Windows PowerShell/CIM for
generic hardware metadata on Windows). Sources and output must support
hardlinks on the same filesystem. No model download, Python numerical kernel or
GPU is used. Run from repository root:

```text
cargo build -p mesh-peer --bin mesh-peer --example multi-model-peer --features model-generation --release --locked
python benchmarks/multi-provider.py --source VERIFIED_GENERATION --catalog VERIFIED_CATALOG --output .local-lab/three-lane-tls --transports tls --order parallel,serial,serial,parallel
python benchmarks/multi-provider.py --source VERIFIED_GENERATION --catalog VERIFIED_CATALOG --output .local-lab/three-lane-sessions --transports persistent,quic --order parallel
python benchmarks/multi-provider.py --source VERIFIED_GENERATION --catalog VERIFIED_CATALOG --output .local-lab/three-lane-admission --transports tls --admission-only
```

`--source`, `--catalog` and a **new** ignored `--output` directory are required.
`--binary-dir` defaults to `target/release`. `--transports` defaults to all three
unique `tls,persistent,quic` entries; `--order` defaults to
`parallel,serial,serial,parallel`, with 1–4 entries. The default complete run is
larger than the published split campaign. `--admission-only` defaults off and
checks invalid pins/inventories without running the inference/failure windows.
Normal runs also check those admissions, then each requested order, worker loss
and a fresh-process recovery. Omit the harness/example to disable; active harness
cleanup should finish. Created identities, hardlinks and private logs remain for
review; only owned processes are terminated, with no filesystem deletion.

The supervisor hash-verifies the pinned 281-file transfer inventory and creates
three disjoint configured stores, using hardlinks rather than copying gigabytes.
Original full fixture files remain elsewhere on the host. Shared physical storage
and unrestricted local processes mean this is not an OS sandbox or capacity proof.
No firewall, network adapter, host service or existing VM is modified.

Published inference windows use implementation commit `024046a`; the separate
TLS admission-only campaign exercises later supervisor guards using the same
native binary. Current normal runs additionally execute those admission checks
before each mode's timing windows. The evidence records exact native source
hashes/binary rather than claiming an identical host state on reproduction.

## Native interface

```text
multi-model-peer serve CATALOG IDENTITY TRUST_CERT ADDRESS tls|persistent|quic 0|2 [--private-lab]
multi-model-peer check GENERATION CATALOG IDENTITY CONFIG_JSON serial|parallel [--private-lab]
```

Example operator-controlled configuration (paths are explicit local inputs):

```json
{
  "format": "mesh-multi-provider-v1",
  "transport": "tls",
  "workers": [
    {"shard": 0, "address": "127.0.0.1:19181", "trust_cert": "worker0/cert.der"},
    {"shard": 2, "address": "127.0.0.1:19182", "trust_cert": "worker2/cert.der"}
  ]
}
```

Configuration is bounded to 16 KiB and exactly two distinct shards, addresses
and pinned identities. Both peers' advertisements must match the catalog model,
shape and exact shard expert list before dense decoding begins. The default
rejects non-loopback endpoints; trailing `--private-lab` explicitly opts into
RFC1918 IPv4, still rejecting public/wildcard/link-local addresses and port zero.
Activations are visible to the pinned providers. This is a laboratory trust
configuration, not verified public contribution or Sybil resistance.

Each group has at most eight outputs, three compute lanes and two joined helper
threads; transports may have their own runtime threads. Each source bundle is
limited to 33 MiB, catalog metadata to 1 MiB and each remote decoded cache to
420 MiB; local decoded cache is
840 MiB. Grouped stack workspace is admitted within 16 MiB, K/V within 1 MiB for
two positions. Budgets count logical payload, not whole-process RSS, allocator,
thread stacks or total host memory. CPU/disk work is synchronous and cannot be
preempted by the dispatcher. The harness has 300 s check and separate readiness/
failure watchdogs, with cleanup of only its exact process handles.

`serial` visits selected IDs in ascending order; `parallel` joins all lanes and
sorts results by ID before the same weighted aggregation. Local/remote returned
errors discard the group, and remote panics become errors after helpers join.
The decoder's final-completion transaction preserves K/V on failed appends.
An early constant stderr marker announces first dispatch for the failure harness;
it carries no prompt, tensor or endpoint data.

## Executed Windows observations

Windows 11, Intel Core i7-1355U, 34,029,125,632 reported RAM bytes, Rust 1.98.1.
Reference F32 computation from pinned BF16 OLMoE source; storage type unmeasured,
loopback network, one physical host. Fresh processes have fresh decoded LRUs;
verification reads warm the OS page cache, so this is not cold SSD. CPU affinity,
thermal state and background host load are uncontrolled.

| TLS order | Native full-check wall (s) |
|---|---:|
| Parallel | 14.267 |
| Serial | 19.937 |
| Serial | 20.752 |
| Parallel | 14.895 |

Means are 14.581 s parallel and 20.344 s serial: an observed **28.3% reduction**
in this small matched sample. Both modes use the same binary, three roles and
cache limits. There are two samples per variant and no confidence interval or
independent-host experiment. Native wall includes fixture initialization, two
predictions, the deliberately rejected second-step append/replay and transport
disconnect; setup/advertisement is separate. These are not ordinary per-token
latencies or general tokens/second. Lane times overlap and are nested in group/
check wall; do not sum them or call them pure CPU/network time.

Persistent TLS parallel/recovery are 11.445/11.077 s and QUIC 11.941/11.349 s.
They validate correctness without matching serial samples in those transports;
they do not establish a transport winner. TLS recovery is 13.879 s and excluded
from the matched ABBA means.

All nine completed checks produce `[510,806,2181]`, with all 16 layers and
50,304 logits per prediction passing the existing oracle/tolerances. Each check
executes 48 groups including the rejected append: 214 local calls, 82 to shard 0,
88 to shard 2. Every parallel check has 34 groups using all three lanes. Totals:
18 accepted predictions and 1,530 remote invocations including replay work.

For each transport the supervisor kills shard 0 after admission and the first
dispatch announcement. The exact failing layer is not separately traced. Clients
return nonzero with no success output in 2,348.907 ms TLS, 297.523 ms persistent
TLS and 2,202.834 ms QUIC from the kill request, including other-lane completion.
A fresh-worker/fresh-client retry passes; this is explicit restart, not resuming
a partially generated user session. Duplicate pins and swapped inventories are
rejected in TLS admission-only checks. All owned processes are verified exited.

Fixture verification/hardlink materialization and identity-bootstrap time are
not separately measured. Native peer/admission setup and outer process wall
are retained separately. Neither is added to the nested lane/decoder timings.

The scalar pre-existing generation adapter also passes its full oracle after the
shared callback refactor. [All numeric samples, hashes and actual validation
timings](real-multi-provider-results.json) are published; private paths, process
arguments, identities and logs stay in ignored local storage. PERF-067 is the
single performance index entry, including unsuccessful development checks.

Next: integrate multiple remote lanes into shared-user admission/cancellation,
measure cache budgets and dynamic placement, then run on distinct guests/physical
LAN or a separately budgeted cloud pilot. This experiment alone does not justify
20–30-node scaling or prove a model larger than one host's memory.
