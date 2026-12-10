# Controlled late-provider discovery validation

This closes the specific integration gap recorded by the
[early-discovery experiment](early-discovery.md): a healthy second provider
arrives while the first authenticated Describe is blocked. It adds correctness
and lifecycle evidence, not a release performance result or a default-policy
change. Full discovery remains the default.

## Actual paths and synchronization

The production requester uses `DiscoveryNode`, the early orchestrator,
`prepare_replicated` and prepared Execute. It communicates over real loopback
TCP/Noise/Yamux/Kademlia and mutual TLS. There is no substituted requester,
fake network response future or direct injection into its provider queue.

Two protocol-compatible DHT test fixtures provide controlled responses. A stores
only B's hint and valid signed binding and knows C's discovery address. C stores
its own hint/binding and stops polling after its initial connection setup.
B has a reserved but unpolled discovery endpoint separate from its reachable
TLS endpoint. A and C use libp2p MemoryStore fixtures, without the production
BoundedStore, Identify behaviour or loopback transport wrapper. Their job is to
control timing; existing production-policy tests cover those separate bounds.
All advertised addresses in this test are literal loopback addresses.

B's TLS fixture verifies the client's certificate and protocol and receives
Describe before releasing C's DHT actor. The production metadata-wait loop
observes a second distinct provider while its worker is pending, increments
`providers_during_metadata` and emits a bounded debug progress event. A test-local
tracing subscriber uses that observation as a synchronization gate. It does not
add a production injection API, accept a certificate or alter an expert result.
The progress event is emitted only on an increase (at most four distinct IDs),
not on every poll. The count also appears in lookup JSON.

## Cases

**Successful continuation:** B receives Describe; C resumes; the requester sees
C while B is still pending; only then is B released to return an authenticated
Failure response. The orchestrator retains C's hint, retrieves its descriptor,
prepares it and executes both routed experts there. Assertions require two
preparation rounds/two probes, B Describe=1/Execute=0, and C accepted=completed=3
with zero failures: one Describe and two expert calls. Output matches the local
reference exactly. The final query slot can be admitted again after cleanup.

**Deadline with a usable late hint:** the same arrival order is established, but
the observer does not release B. The production request deadline is two seconds,
and its worker's probe uses the remaining budget. Selection returns TimedOut,
then the fixture releases B only for cleanup, closing without a response. C has
already been seen, but receives zero inference connections; neither peer
executes an expert. The worker has returned before selection returns, and query
readmission succeeds. The fixture's three-second cleanup watchdog is distinct
from the request deadline to avoid turning intentional cancellation into a
fixture race.

The model is synthetic Rust reference f32, four experts/top-k2, input8/hidden16,
seed42, 1 MiB model payload budget. A common synthetic catalog key and valid
signed descriptors coordinate the fixture; this test does not independently
exercise CLI artifact-key derivation. Each run generates new identities and
certificate material in memory. No test credentials are stored in the report.

## Reproduction and retained evidence

```powershell
$env:RUSTUP_TOOLCHAIN='stable'
$env:CARGO_INCREMENTAL='0'
./benchmarks/controlled-discovery.ps1 -Iterations 5
```

The harness compiles once offline, then runs both tests serially in each of five
fresh test processes, with a thirty-second process watchdog. Its
[append-only attempt report](controlled-discovery-results.json) retains the
asserted event order, relative timestamps, counters, stdout/stderr, process exit,
timeouts, debug executable and lockfile hashes, source parent/dirty state and
machine metadata. Failed attempts are retained too, rather than silently replaced.
The source revision containing this report contains the exact tested sources.

Measured 2026-10-23 on Intel i7-1355U, 34,029,125,632 bytes RAM, Windows
10.0.26300 and Rust 1.98.1, **debug test profile**. All five repeated processes
passed both cases: **10/10** case executions, no process watchdog triggered.
Every success case observes the six required ordered events; every deadline
case observes the five required ordered events, including C's arrival before
deadline rejection and B's cleanup afterwards.

Process wall times include fixture construction, certificate generation, deliberate
deadline waiting, teardown and test-harness startup. Relative event timestamps
start before fixture setup. These are validation costs; they are not an inference
latency distribution, throughput result, transport RTT or speedup. Intentional
synchronization determines when C is allowed to respond. The approximately
two-second deadline wait is part of the negative test, not a newly diagnosed
production regression. No RSS, network bytes, SSD I/O, WAN loss, physical LAN or
multi-machine deployment is measured here.

Independent read-only review confirmed that the real-network interleaving gap
is covered and found no blocking issue. This does not establish arbitrary churn,
Sybil resistance, fairness, every delayed-provider ordering or optimal scheduling.
The earlier full/early release comparison remains the performance baseline.

Windows validation passed all four required checks: formatting, workspace build,
**158** unit/integration tests and Clippy with warnings denied. The dependency
change adds test-only references to libp2p and futures already present in the
lockfile; no new package/version was resolved. A preliminary single-case smoke
test also passed; its unused-import warning was removed before final Clippy.
Linux validation is tracked through the PR.
