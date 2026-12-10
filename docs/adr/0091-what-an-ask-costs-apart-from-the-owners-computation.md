# ADR 0091: measure what an ask of the owners costs apart from the owners' computation

Date: 2026-11-03. Status: **decided ([PERF-130](../benchmarks/ask-floor.md)): the cost is in the product's own stack, not in the network or the threads; the predictions and the decision rules below were written before the cloud run.** Nothing in the product changed; this decides what to build next.
Builds on [ADR 0090](0090-prompt-rows-from-all-sixteen-owners.md) ([PERF-129](../benchmarks/prompt-qkv-sixteen-owners.md): the owners' computation is 18% of the ask of the prompt's rows and 24% of a decode step's).

## Why

About 15.8 ms of the 21.2 ms of a decode step are asks to the owners: the rows (16 asks, 5.05 ms), the experts (16 asks, 9.46 ms) and the head (one ask, 1.33 ms). PERF-129 timed the owners and found that an ask of the rows takes the session peer 0.311 ms a layer (a lane's round trip 0.199 ms, the rest 0.112 ms on the session peer's side) and that the owner's computation in it is 0.074 ms.
So **0.237 ms of every such ask is not computation**: framing and encrypting the rows, the network, waking threads, joining. If half of that were removed from the 33 asks of a step, a step would be about 4 ms shorter (19%). Before building anything we need to know which part it is, and the physics gives a floor to compare with:
what a round trip of the same sizes costs between two nodes of the cluster with nothing in the way (no encryption, no framing of ours, no model), what waking a thread costs on these machines, and whether the fan of threads of the session peer costs more than asking from one thread.

## What is built

`ask-floor` (an example of `mesh-peer`, standard library only, no model, no key): `ask-floor echo BIND` answers frames of zeros until a client says to stop; `ask-floor run REMOTE[,REMOTE]` measures and prints one line of JSON with the microseconds of every case (calls, minimum, 10th, 50th, 90th, 99th percentile and mean):

- **threads**: a job handed to a thread that sleeps on a channel and answers on another (the fan of the session peer, with the caller running the first job itself) for 2, 4, 8 and 16 pieces of work, and the same hand-off with both sides spinning;
- **TCP round trips** for four sizes of request and answer: a tiny one (64 B), the rows of **one token** as a decode step asks them (8,200 B out, 3,080 B back), of **five tokens** as the prompt asks (40,968 B, 15,368 B) and of **sixteen** (131,080 B, 49,160 B), on the loopback and to a remote node, and to the remote node with the socket polled instead of slept on;
- **fan-out** of an ask of the decode and of the prompt sizes to k = 1, 2, 4, 8 and 16 connections (the first on the loopback, as the owner of the session peer's own node, the others spread over the remote echoes) in three ways: **serial** (one thread, one ask after the other), **scatter** (one thread writes every request and then reads every answer in order) and **threads** (one thread for every connection but the first, as the session peer's fan does).

The job has two new actions, `floor_server` (an echo for at most 30 to 900 seconds, ended by the client's stop) and `floor_client`; the campaign is three nodes, no model, no conversion: the client on one node and the echoes on the other two, three times with the roles rotated so that every node plays each.

## Predictions (fixed before the run; medians in microseconds on `4 vCPU / 32 GiB (AMD EPYC 9R14)` in the cluster placement group)

- A remote TCP round trip, blocking: tiny 40 to 90, **decode size 55 to 110**, five tokens 100 to 220, sixteen tokens 250 to 600. On the loopback: tiny 15 to 40.
- Waking a thread: a job to one sleeping thread and back (`sleeping_fan_k2`) 15 to 60; eight pieces 40 to 150; spinning on both sides under 1.
- Fan-out to 8 connections at the decode size: **threads** about one round trip plus 50 to 150; **scatter** about one round trip plus 20 to 60; so scatter beats threads by 30 to 100.
- Polling the socket instead of sleeping saves 10 to 40 a round trip.

## Decision rules (fixed before the run)

- **D1.** If `threads` minus `scatter` at k = 8, decode size, is at least **50 microseconds** (median, in all three rotations), build a single-thread scatter and gather path for the asks of the product (the rows, the experts, the head) and compare it end to end with the thread fan in a later campaign; the gain to expect is the difference times the 33 asks of a step.
- **D2.** If that difference is under **20 microseconds**, the thread machinery is not the lever, whatever the rest says.
- **D3.** The cost of the product's stack apart from the network is the non-computation part of a lane's round trip in a decode ask, 0.125 ms (PERF-129: 0.199 ms round trip less 0.074 ms of computation), minus the remote round trip of the decode size measured here. If it is at least **40 microseconds**, the framing, encryption and allocation of the transport (not the network, not the threads) are worth timing from inside in a later campaign.
- **D4.** If polling the socket saves at least **30 microseconds** a round trip at the decode size, a bounded busy-poll on the lanes is worth an end-to-end test (its price is CPU on nodes that have four).
- **D5.** The raw cost of an extra token: (the remote round trip at five tokens minus at the decode size) / 4. Production pays about 0.19 ms a layer outside the owners' computation for each extra token (PERF-129). If the raw figure is at least **0.10 ms**, bandwidth is a real part of it and several tokens in one pass is limited by the bytes; if it is under **0.03 ms**, the extra-token cost is in the copies, the encryption or the join, not on the wire.

## Limits fixed in advance

Three nodes of one instance type, three rotations, one launch (a failed launch is reported with its cause and cost, and relaunched only if the cause was ours). The echo does no computation, no encryption and no framing beyond eight bytes, so what it shows is a floor, not the product's cost; fan-out to 16 connections puts them on two echoes, so the server side of
a 16-way ask is lighter than 16 owners would be; the polling case includes two calls that change the socket's mode; nothing here measures the experts' ask or the head's. The numbers are for these machines and this network and say nothing about a wide-area mesh.

## Result and decision

[PERF-130](../benchmarks/ask-floor.md), three `4 vCPU / 32 GiB (AMD EPYC 9R14)`, one launch, three rotations. A remote round trip of the decode size is **59.7 microseconds**, five tokens 81.2, sixteen 131.9; waking a sleeping thread **6.4**; an 8-way fan of the decode ask 123.1 with threads, 98.5 from one thread, 455.7 one after the other; polling the socket saves 2.0. **D1 does not hold** (threads minus scatter 15 to 25 us, not 50),
**D2 does not hold either** (24 us, not under 20: the threads cost a little, about 0.8 ms a step if all 33 asks gained it), **D3 holds** (the product's stack costs about 65 us a lane beyond the network, 125 us against 59.7), **D4 does not hold** (2 us) and **D5 says the extra token is not on the wire** (5.4 us here, about 190 us in the product).
So neither the threads nor the network nor the spinning of any core is what an ask loses its time to: about 114 us of the 311 of an ask of the rows are the product's own, 18% of a decode step over its 33 asks. The thread wake-up that I put forward after PERF-129 is rejected (6 us). The next step is to time the product's transport on the loopback per thousand numbers (encoding, decoding, the encrypted session, the owner's handling),
where the one-at-a-time loops of the protocol are the first suspect, and to replace what is slow with conversions that give the same bytes.
The profile was made ([PERF-131](../benchmarks/wire-codec-and-allocator.md)) and **refuted that suspect** (the codec costs 1 to 2 ns a float); it found instead that eight threads decoding together take 65 to 81 us a call on musl against 6 to 10 on glibc, which [ADR 0092](0092-nodes-binaries-against-glibc.md) takes up.
