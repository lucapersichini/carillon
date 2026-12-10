# The ring on a 1 Gbit/s LAN (started 2026-11-25)

## Why

The design is measured in a cloud placement group, where a step of the exchange is 31 to 39 microseconds and the wire is 25 Gbit/s or more. The companies the product is for have a gigabit office LAN (the owner's words, 2026-11-25).
Question: how much does the speed fall on a 1 Gbit/s Ethernet, and which change to the architecture or the packaging keeps the speed and the quality? (The tokens a second, 54 to 63 in the cloud, are acceptable as they are.)

## What is derived (not measured)

A token is 52 layers, 4 butterfly steps each: 208 steps. A message of one row is 2,688 FP16 values = 5,376 bytes. At 1 Gbit/s a byte takes 8 ns, so:

| | FP16 (today) | a row in 8 bits (+ a scale per 64 values: 2,772 bytes) |
|---|---|---|
| datagrams of 1,436 bytes of payload (an Ethernet's 1,500 MTU) | 4 | 2 |
| frames on the wire (1,538 bytes each at most) | 4 x 1,443 | 2 x about 1,535 / 1,435 |
| wire time of a message | about 46 us | about 24 us |
| a token's 208 steps | about 9.6 ms of wire | about 5.0 ms of wire |

A store-and-forward switch receives a frame whole before it sends it on, and frames follow each other, so it adds ONE frame time (11.5 us) to a message, not a second message time: 208 x 11.5 us = 2.4 ms a token for either size.
(An earlier answer in this session said about 9 ms for the switch: that was wrong, it counted a whole message.) The step is the latency of the network (30 to 50 us here, more on a real switch and real cards) plus these wire times; the compute is 8.4 ms and
the head 1.2 ms of a 15.8 ms pass. Derived pass: 8.4 + 1.2 + 208 x (latency + wire) = 17 to 26 ms of exchange, 28 to 37 tokens a second.

## The tool: an emulated network card (`LinkLimit`, commit 4c732e0)

`apps/mesh-peer/src/udp_link.rs`: every datagram a node sends takes the time its frames need at the card's speed (preamble, Ethernet header, IP and UDP headers, frame check, inter-frame gap; fragments above the MTU), one after the other for ALL the links of the node
(one card), and goes to the real network when that time is over. With `switch` the delivery waits one more frame time. The held datagrams are sent by the polls of the link (no thread), and a step ends only when its own queue is empty (`drain`).
Scenario field `link` (`{"mbps": 1000, "mtu": 1500, "switch": true}`, `mbps` 0 for none) and run flags `--link-mbps`, `--link-mtu`, `--link-switch`; the spec's `link_mbps` for the launcher. The tokens do not depend on it (a test of the butterfly on 4 nodes at 100 Mbit/s gives the tree's bits).

Not modelled: the latency and jitter of real cards, drivers and switches (the cluster's own latency stays in every figure); the receiving side (a node receives from one partner at a time in the butterfly); the kernel's work to fragment and reassemble a datagram above the MTU (the
wire time of its fragments is counted); a switch under load, other traffic, a PC in use by someone. Only two real PCs on a real LAN measure those.

## Measured on this laptop (loopback, Windows, release build, 2 nodes, 1,000 swaps a cell; microseconds, p50 of a swap; `step_time_under_a_limited_card`)

| message | no card | 10 Gbit/s | 2.5 Gbit/s | 1 Gbit/s | 1 Gbit/s + switch | 100 Mbit/s |
|---|---|---|---|---|---|---|
| 1 row FP16, 5,376 bytes (4 datagrams) | 120.4 | 123.9 | 133.4 | 140.4 | 151.9 | 1,496 (16,208 of 8,400 datagrams sent again) |
| 1 row 8 bit, 2,772 bytes (2 datagrams) | 64.9 | 66.7 | 137.3 (noisy, p90 269) | 77.6 | 91.8 | 306.5 |
| 2 rows FP16, 10,752 bytes (8 datagrams) | 453.7 | 465.1 | 473.1 | 476.9 | 502.0 | 1,060 |
| 2 rows 8 bit, 5,544 bytes (4 datagrams) | 236.6 | 219.8 | 233.7 | 241.0 | 265.1 | 536.4 |

What it says:
- The emulator works: the step grows with the card's time (1 Gbit/s: +20 us for a row in FP16 against 46 us of wire, +13 against 24 in 8 bits; 100 Mbit/s: ten times the wire time).
- On this laptop the step is the CPU's, not the wire's: about 30 us a datagram (the sealing, the system calls, the receive) against 11.5 us of wire a datagram at 1 Gbit/s, so the wire time is mostly hidden behind the work of the neighbouring datagrams. A message of 2 datagrams costs 65 us, one of 4 costs 120.
  **The count of datagrams matters at least as much as the bytes**: most of the 8 bits' gain here (120 to 65) is 4 datagrams becoming 2. In the cloud one more datagram is 5 to 8 us (PERF-229, PERF-233), a quarter of this laptop's cost: the cloud will say what a datagram costs there.
- The switch's frame adds 11 to 14 us a step, as derived.
- At 100 Mbit/s the link's retransmission timer (300 microseconds at least) fires for datagrams that are only queued in the card (each was sent again about twice, 16,208 resends for 8,400 datagrams, and each resend queues behind the others): not the case at 1 Gbit/s (36 to 88 of 8,400, 0.4 to 1 percent),
  but a LAN with a slower or busier path would need the timer to follow the queueing.
- Two rows (what speculation needs) are 8 datagrams at an MTU of 1,500: the link's window is 8, so a message of 8 datagrams waits for a retransmission's acknowledgement (PERF-228): 454 us here against 120 for one row.
- The figures are the laptop's loopback, not a LAN and not the cloud.

## Rehearsed on 16 local processes (the real programs and widths, a stand-in checkpoint; not a measurement)

The kit's launcher path (`ring-start` with the scenario field `link`) ran the ring with no card, at 1 Gbit/s and at 1 Gbit/s with a switch (`rehearse_ring_local.py`, now with `REHEARSE_KIT`): the 16 nodes agree on the tokens of every scenario and **the tokens are the
same with and without the card** (chat, 12 tokens). The times of an oversubscribed laptop (16 processes on 12 logical processors: a step to the partner at distance 8 is 2 to 3 ms of scheduling) say nothing about a LAN.

## Measured in the cloud (2026-11-25, PERF-234: 16 4 vCPU / 32 GiB (AMD EPYC 9R14), the Nano, 30 scenarios, about USD 1.2)

| configuration (one row, no drafts) | step of a row (us) | pass (ms) | exchange of a pass (ms) | tokens a second (chat, chat, code) |
|---|---|---|---|---|
| no card, 2 datagrams a message | 26 to 38 | 16.0 | 7.4 | 62.9 / 62.4 (the first decode, 53.2, was cold) |
| 10 Gbit/s, 4 datagrams of 1,436 bytes | 33 | 18.0 | 9.3 | 56.0 / 55.3 / 55.6 |
| **1 Gbit/s, 4 datagrams of 1,436 bytes** | **69** | **24.0** | **15.8** | **42.9 / 40.8 / 41.4** |
| 1 Gbit/s, 2 datagrams of 2,692 bytes (fragmented) | 70 | 24.5 | 16.1 | 41.0 / 40.1 / 41.1 |
| 1 Gbit/s + a store-and-forward switch | 81 | 27.0 | 18.7 | 37.9 / 36.2 / 36.5 |
| 1 Gbit/s, one datagram of 5.4 KB (fragmented) | 83 | 27.3 | 18.6 | 36.4 / 35.5 / 38.0 |

All the tokens are the same in the 18 passes. What it says: a gigabit LAN costs a third of the speed (62 to 41), the exchange of a pass doubles and the compute does not move; most of the wire time is not hidden behind the work (+35.5 us a step against 46 us of wire);
the number of datagrams costs even in the cloud (7 tokens a second between 2 and 4 datagrams of the same wire); a message cut into small datagrams beats one big one (the receiver works on the first while the next are on the wire); two rows (speculation) in 8 datagrams hit the link's window of 8
(142 to 147 us a step against 115 in 2 datagrams). The retransmissions are 3 percent of the datagrams, as in the cloud.

Derived, not measured (the cloud's step for the datagram count plus 77 percent of the wire time, from these points): an **8-bit wire** (a row in 2 datagrams of 2,772 bytes in all, 24 us of wire) is a step of about 44 against 69: -5 ms a pass, about **53 tokens a second** at 1 Gbit/s. It is not built in the ring and has no quality gate yet (it is a new approximation, of the messages, not of the weights).
**Pairs of layers are closed** (PERF-235, the quality run of the same day on the Nano's weights and held-out texts): the sets picked on Lightning add +0.07 to +0.21 nats, all outside the rule, so the derived 48 (pairs) and 59 (both) tokens a second are withdrawn.

## The 8-bit wire: built for the measurement, not for the network (2026-11-26, commit f04e99d)

`Wire::Q8` (`crates/mesh-engine/src/q8.rs`): a vector goes as a byte a value and an FP16 scale every 64 values (66 bytes for 64, a row of 2,688 values in 2,772 bytes against 5,376), the running sum rounded to those blocks before every swap in the butterfly (the norm scales of a Mamba-2 layer stay FP16).
The error of a value is at most 0.4 to 0.5 percent of the largest value of its block, where the FP16 wire's is 0.05 percent of each value. It exists in the in-process ring and the reference sum only: no transport sends it yet, so no speed is measured (the 53 tokens a second above are derived).
`nemotron-wire-check` runs the 16 bundles of the Nano's ring as threads of one process (the arithmetic of the real ring) and measures the FP16 and the 8-bit wires against the 4-byte wire on the same tokens (a paired difference of the negative log likelihood, the KL, the equal top tokens);
it also closes the FP16 wire's own check on the real Nemotron, which `allreduce.rs` still listed as to do. Rehearsed on 16 local processes with the node jobs `wire-fetch` and `wire-start` (stand-in bundles: the numbers say nothing about quality). The cloud run (the kit `.local-lab/nemotron-wire`, made by
`docs/benchmarks/cloud-kit-nemotron-pairs/make_wire_kit.py`; one 16 vCPU / 128 GiB (AMD EPYC 9R14)) ran on 2026-11-26 (PERF-236): **on the product the 8-bit wire adds +0.0004 nats (SE 0.0025) over 4 texts of 1,024 tokens, the FP16 wire -0.0006 (SE 0.0017); with the stack's own cost both stay inside the quality rule**, the top token the same as with 4-byte messages at 97.1 and 97.8 percent. The 8-bit wire is worth building into the network: the speed is still derived (about 53 tokens a second at 1 Gbit/s).

## The 8-bit wire in the network (2026-11-26, commit 52b1ae8)

The transport now sends it: the butterfly packs its running sum (`mesh_engine::q8`, AVX2, the same bytes as the scalar code), takes for its own the values those bytes stand for, and hands both to the link (`Exchange::swap_q8`); `UdpExchange` sends the packed message and unpacks the partner's when it is all here (a datagram may cut a block). A row is 2,772 bytes against 5,376; the norm scales of a Mamba-2 layer follow as FP16. Tests: the same bits as the plain reference on 2 to 16 nodes over the channels and over the real loopback sockets, with the group norm's tail, with datagrams that cut blocks.
The ring node takes `"wire": "q8"`.

**Measured in the cloud (PERF-237, 16 4 vCPU / 32 GiB (AMD EPYC 9R14), `lan_wire.py`), tokens a second, FP16 against 8 bits:** no card 64.1 / 67.7; 1 Gbit/s 42.4 / 51.7; 1 Gbit/s with a switch (an office's LAN) 38.3 / 45.2. The 8-bit wire gives back 43 percent of what the gigabit card takes (27 percent with the switch). The continuation parts from the FP16 wire's after a few tokens (another rounding).

Blocks of 6 and 4 bits (`Wire::Q6`, `Wire::Q4`: 31 and 7 levels) exist for the quality check only (nothing packs them; the quality kit's next run reads them against 4 bytes, `make_wire_kit.py`). By arithmetic on values spread like a normal distribution the typical error of a value is 0.6 percent at 8 bits, 2.4 at 6, 11 at 4 (a seventh of the values become zero at 4); a row at 4 bits would be 1,428 bytes, ONE datagram of 1,436. Their quality (PERF-238): 8 / 6 / 4 bits add 0.0004 / 0.0135 / 0.086 nats; 6 bits are on the edge of the quality rule and gain little (still 2 datagrams), 4 bits are outside. **8 bits is the ring's default since 2026-11-26** (the owner's decision, ADR 0101; `--wire f16` turns back).

## Half a row at a time (built 2026-11-26, off unless asked)

A step of the butterfly waits for the whole message of the partner before it sums and sends. The 8-bit message of a row can go in 2 parts of whole blocks (21 blocks each, 1,386 bytes: one datagram of an Ethernet): a PC sends
the first step's two parts and forwards each part of a later step as soon as it has summed it (the segmented all-reduce of parallel computing). The sum is value by value and the blocks are whole, so the numbers and their order
are the same: **the same bits** (`butterfly_q8_parts` in `crates/mesh-engine/src/allreduce.rs`; tests over channels and over the UDP links, 2 to 16 nodes, plain and with the group norm; `--pieces 2`, `UdpExchange::set_pieces`).

**Derived:** a layer saves `(steps - 1)` times the smaller of a part's wire time and the latency of a step: 3 x 12 us at 1 Gbit/s and 16 nodes, 1.9 ms a token (about 45 to 49 tokens a second with a switch); nothing on a fast network or on 2 nodes.

**Measured on this laptop only** ([half-row-local.txt](../benchmarks/half-row-local.txt), PERF-239; the exchange of one layer, nodes as threads, emulated cards): with the card at 100 Mbit/s, where the wire is most of the time,
17 percent less at 4 and 8 nodes (10 and 19 percent with the switch's frame); at 1 Gbit/s with a switch the laptop's own cost of a step hides it (the same at 4 nodes, 11 percent less at 8, within what two runs of an arm differ);
with no card nothing (-3 to +4 percent); on 2 nodes nothing, as derived. The kit's path rehearsed on 16 local processes (the real programs and widths, a stand-in checkpoint) gives the same tokens in all 16 passes on all 16 nodes, whole and in parts. 
**Measured on the 16-node ring (PERF-240, [summary](../benchmarks/nemotron-nano-half-row-summary.txt)): the derived gain is not there.** Tokens a second, whole against parts: no card 66.2 / 67.1; 1 Gbit/s 51.1 / 50.4; with a switch
44.9 / 46.0 (within what two runs of one arm differ); with a switch and the links' retransmission timer at 3 ms 45.7 / 48.2 (3 passes each, the readings do not overlap: a hint). The same tokens in every pass. Why the
calculation said more is not established. **The parts stay off by default**, and the timer stays at 300 microseconds.

## The first token of a long prompt (PERF-241)

A prompt goes through the ring as ONE pass: each layer computes every row and then swaps all of them (831,600 bytes a step for 300 tokens). Measured at an emulated 1 Gbit/s with a switch: 14.1 ms a token, 3.9 of compute and 10.2 of
exchange, where the wire alone would take about 4.9; 71 tokens a second, about a minute for 4,000 tokens (derived). Suspected, not established: the links' window of 8 datagrams with acknowledgements that ride only on the other side's data.
Settings to test it (`--window`, `--ack-every`, threads) and the 16-node scenarios ([lan_prefill.py](../benchmarks/cloud-kit-nemotron-lightning/lan_prefill.py)) were run (PERF-242,
[summary](../benchmarks/nemotron-nano-first-token-summary.txt)): **a window of 64 datagrams with an acknowledgement every 16 takes a prompt of 1,024 tokens from 15.1 to 11.0 s** (the exchange from 11.1 to 6.9) with the switch's card,
same tokens, generation unchanged; more threads are worse. **It is the default on ordinary networks since 2026-11-26** (the owner's decision, ADR 0101): the node's datagrams are 1,436 bytes of payload unless told, and at such a size the window is 64 with an acknowledgement every 16.
Known cost: on an oversubscribed laptop it sends 31 to 42 percent of the datagrams again (10 with the usual window), so busy PCs are an open question.

## Next

Answers to questions that have a right answer on the 8-bit wire, and drafts on it;
the packaging of datagrams on a real LAN (the kernel's fragmentation) and the whole thing on two real PCs.
