# ADR0018: bounded direct metadata reuse and expert grouping

Status: experimental opt-in, 2026-10-23.

The routed transport baseline spends multiple round trips on one Describe and
two sequential Execute messages. Before optimizing microsecond-level encoding,
compare removing unnecessary network exchanges while preserving the reference.

`prepare_metadata_with` creates a private-field `MetadataLease`: direct endpoint,
local owner, transport cost domain, authenticated advertisement/model and a
monotonic expiry at most30 seconds from preparation start. This is a local
Describe observation, not a signed DHT lease or verified contribution. Every
use revalidates identity/model/domain/owner and expiry. A provider still checks
its current identity, model and offered expert subset for each invocation.
Certificate changes, model/subset changes or errors propagate; no automatic
refresh/replay/fallback occurs after dispatch. The direct endpoint is stored
inside the observation, not supplied again by the caller.

`infer_leased_with` uses a single absolute request/metadata deadline, checked
before dispatch, between local/remote work and before accepting aggregation.
It can retain individual Execute messages or group experts on this one provider.
Local work and server kernels/file I/O are not preempted; a late result is rejected.
This does not replace DHT trust/expiry checks or the existing parallel scheduler.

Protocol-v2 gains explicitly selected operation8 ExecuteBatch and9 BatchOutput.
Existing opcodes, ALPN, frame ceiling and single-expert paths are unchanged.
The extension requires matching upgraded endpoints in this experiment; there is
no capability negotiation. Old decoders reject unknown operations, new providers
reject groups by default with error7. Enable `serve --expert-batches` (or the
library builder) explicitly. Never downgrade/replay a dispatched unsupported batch.
General deployment needs capability negotiation and model/backend admission.

A batch carries one input and2..16 distinct expert IDs in requested order.
Total returned floats must be <=65536, preserving the existing frame ceiling.
Each expert output is returned flattened in that order, without server-side
weighted reduction. The requester preserves the original router aggregation
order, including interleaved local routes, so floating-point grouping is unchanged.
Too-large combinations reject before dispatch rather than silently chunking.

The server validates the entire envelope/subset before acquiring weights. It
executes sequentially so a one-expert payload cache still suffices. A later
loading/execution failure discards the partial response but cannot undo earlier
compute/cache effects; this is not transactional execution. No arbitrary code
or filesystem paths arrive over the network. IDs, duplicates, shapes, finite
values, output size and request correlation remain bounded/checked.

Opt-in session limits still count frames: up to16 expert computations can belong
to one frame, not one computation per request. Per-expert CPU accounting/global
admission and cancellation during kernels remain future work. Return buffers,
router/backend scratch, transport and OS pages are outside decoded cache budgets.

`bench-roundtrips` explicitly compares fresh Describe+individual executions,
cached metadata+individual executions, and cached metadata+one grouped request.
It rotates variant order each iteration, times metadata preparation separately,
and checks each output against a complete local SSD oracle. This is latency
validation, not increased capacity, token throughput, batched GEMM or CPU fusion.
The remote harness retains raw evidence and every first observation; amortize
metadata preparation explicitly rather than treating it as free.

Keep runtime defaults unchanged pending the [routed experiment](../benchmarks/roundtrips.md).
Next CPU workspace/fusion, reduced-copy codecs, mmap/prefetch and Candle trials
remain independent so their costs and effects can be attributed.
