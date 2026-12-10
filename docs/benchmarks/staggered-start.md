# Do users slow each other down because their requests arrive together?

2026-11-01, twenty-first campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as
[PERF-111](performance-index.md). [PERF-108](mesh-users.md) to [PERF-110](helper-sharing.md) ruled out shared cores and the kernel
helper threads as the reason why the speed of each user falls from the first extra user, and left one reading of the data that fitted
but was not measured: the users start together and run the same cadence, so their expert reads would reach an owner at the same
moment and be served at the memory bandwidth of the node one burst after the other. This campaign tests it directly, by starting the
users together or spread over a token step and by recording when every token of every user was done.
Machine-readable summary: [staggered-start-results.json](staggered-start-results.json); raw files stay in ignored local storage.

## What was run

Four non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` (four cores, DDR5), original BF16 OLMoE in one shard of 256 experts per node, persistent TLS, split
layout, kit revision `c1fa6c5`; the mesh of PERF-108 (an owner and at most one session peer on every node, eight connection threads per
owner, one to four users on different nodes, 32 tokens eight times in a row). For two to four users each size ran twice per
repetition: all users starting at the same instant (as before) and the starts spread over 72ms, the length of a token step with four
users (user *i* of *K* starts *i* x 72/*K* ms after the first); the order of the two alternated. Three repetitions, 21 rounds, 57 user
runs. The session peer now records the microsecond at which each of its tokens was done, from which how the users line up in time is
computed: for every token step of a user, the distance to the nearest token step of another user, in steps (0 when they finish
together, 0.25 when they are unrelated, 0.5 when they are in opposite phase). Every node was watched during each round as in PERF-109.

## Result 1: the output does not change

All 57 user runs have the 32 logit hashes of the same prompt in the single-stream campaigns. No owner reported a failed session.

## Result 2: starting apart changes nothing

Median tokens per second of each user (range in brackets):

| Users at once | Starting together | Spread over 72ms | Spread / together | Total of the mesh | Alignment, together / spread |
|---:|---:|---:|---:|---:|---:|
| 1 | 21.68 (20.93-21.77) | - | - | 21.68 | - |
| 2 | 17.39 (16.76-17.61) | 17.41 (16.77-17.63) | 1.001 | 34.75 | 0.26-0.33 / 0.30 |
| 3 | 14.65 (14.22-14.80) | 14.66 (14.16-14.83) | 1.001 | 43.67 | 0.25-0.26 / 0.27-0.28 |
| 4 | 12.64 (12.27-12.78) | 12.61 (12.34-12.77) | 0.998 | 50.35 | 0.24 / 0.25-0.28 |

The speed of each user, the step of a user (72.4ms and 72.2ms with four users), the expert dispatch (49.8ms and 49.7ms) and the CPUs
busy are the same within 0.3%. And **the users were never in step**: even when they start at the same instant, their token steps have
an alignment of 0.24 to 0.33 from the first third of the run on, which is what unrelated users give (0.25); spreading the starts does
not change it (0.25 to 0.30). Their prompts and token counts differ and their prefills take different times, so their phases drift
apart within a few tokens. Requests arriving together is not why the speed of each user divides, and the explanation offered as the
best fit in PERF-110 is wrong on that point.

## Result 3: an owner behaves like one server that the users share

What a user sees per expert call (time from sending the request to having the reply, over all its calls) and how many calls reach an
owner per second, median over the rounds:

| Users | Calls per second reaching one owner | Time per call | One shared server, model |
|---:|---:|---:|---:|
| 1 | 774 | 0.368ms | 0.408ms |
| 2 | 1,241 | 0.484ms | 0.504ms |
| 3 | 1,571 | 0.602ms | 0.604ms |
| 4 | 1,813 | 0.728ms | 0.708ms |

The model has one parameter besides the calls per second: each call takes a service time *S* of the whole node, the calls of all the
users share it, and a call lasts *S* / (1 - *rho*), where *rho* = calls per second x *S* is the share of the time the node is
serving. The least-squares value is *S* = 0.31ms, and the model is within 11% of the measurement with one user and within 0.3% to 4%
with two to four. An expert
in the split layout is about 9.5MB: 9.5MB in 0.31ms is 31GB/s, which is what one node reads at its best (33GB/s in PERF-106/107). So
the service time of a call is the time to stream its bytes through the node's memory, one user already keeps the node serving 24% of
the time, four users 56%, and the time per call is what a queue at that load gives. This is consistent with everything measured since
PERF-108: the owner's CPU time per token is constant (a call needs the same CPU time whoever else is calling, it is only slowed by
sharing the node), the cores are never saturated (the average of a server that is busy half the time), and neither separating the cores of owner
and user (PERF-109) nor serving the helper chunks in another order (PERF-110) moves the speed, because none of them changes how much
the node can stream per second.

## What this means

- **The speed of each user divides because the owners are a shared resource at about half their capacity.** More users mean more
  calls per second at the same service time; the answer is not a smarter schedule inside the owner.
- **Three things change it:** a smaller service time (fewer bytes per expert: the split layout took 25%, an expert read once for
  several callers that ask for it together would take more), more streaming capacity per node (more cores and memory channels: not
  tested, the engine runs at most four threads), or more nodes that share the calls (a replica of the mesh for every few users: the
  speed of each user then stays what it is for that number of users per replica, 21.7, 17.4, 14.7 and 12.6 tokens per second for
  one to four).
- **For the speed of one user** the node is already serving 24% of the time, which adds queueing to the user's own calls (0.41ms
  per call in the model against 0.31ms of service); and the rest of a token, outside the experts (the attention projections read by
  the session peer alone, about 20ms of 46), is the other half of the time: that is where the work on the speed of a single user goes.

## Limits

One campaign, four nodes of one AMD type in one region on Linux, three prompts of 32 tokens, three repetitions per size and start; at
most four users, one per node. The model has two free parameters (the fixed part came out at 0) fitted to four points: it is
consistent with the data, not a proof, and the 31GB/s is a derived figure. Alignment is measured from the token steps of the users,
not from the arrival of requests at the owners. The owners are a laboratory loop (the product node still serves one connection at a
time). The campaign ran 38.1 minutes from launch to verified cleanup (compute upper bound about USD0.77); the free-credits ceiling was
checked before launch (USD128.13 remaining, spend not yet posted estimated at USD33.67, new campaign at most USD5.01); billing is not
final and this is not an invoice. Cleanup verified: no instance, no volume, no stack, temporary role deleted.
