# The floor of an ask of the owners: 60 microseconds on the wire and 6 to wake a thread, against 237 that the product spends outside the owners' computation

2026-11-03, thirty-ninth campaign of the [capacity pilot](../architecture/resident-capacity-pilot.md), indexed as [PERF-130](performance-index.md). [PERF-129](prompt-qkv-sixteen-owners.md) timed the owners and found that an ask of the rows takes the session peer 0.311 ms a layer, 0.074 of it the owner's computation, so that 0.237 ms of every ask is
not computation, and 15.8 ms of the 21.2 ms of a decode step are such asks. This campaign measures what that costs when nothing of ours is in the way ([ADR 0091](../adr/0091-what-an-ask-costs-apart-from-the-owners-computation.md); the predictions and the decision rules were written before the run).
Machine-readable summary: [ask-floor-results.json](ask-floor-results.json); raw files stay in ignored local storage.

## What was run

Three non-interruptible `4 vCPU / 32 GiB (AMD EPYC 9R14)` in the cluster placement group, no model (binaries and job at `6ad9aad`). `ask-floor` is a program of the standard library only: an echo that answers frames of zeros, and a client that times (in microseconds, medians over three rotations of the roles, one node as client and the other two as echoes) what handing a job to a thread costs, what a TCP round trip costs at the sizes of one token's rows
as a decode step asks them (8,200 bytes out, 3,080 back), of five tokens (40,968 and 15,368) and of sixteen, on the loopback and to a remote node, and what fanning an ask out to 2, 4, 8 and 16 connections costs with one thread (**serial**), with one thread that writes every request and then reads every answer (**scatter**) and with a thread for every connection but the first (**threads**, as the session peer's fan does).
The first connection of a fan is on the loopback (the owner of the session peer's own node), the others on the remote echoes.

## The floor

| Round trip, median (microseconds) | tiny (64 B) | one token (decode ask) | five tokens (prompt) | sixteen tokens |
|---|---:|---:|---:|---:|
| to a remote node | 50.7 | **59.7** | 81.2 | 131.9 |
| on the loopback | 13.6 | 16.0 | 23.4 | 42.5 |
| to a remote node, socket polled | 49.1 | 57.7 | 81.8 | |

| Handing a job to threads and back, median | microseconds |
|---|---:|
| both sides spinning | 0.1 |
| one thread, sleeping on a channel (`k = 2`) | **6.4** |
| 3, 7 and 15 threads, sleeping | 7.1, 17.4, 33.0 |

| Fan-out of the decode ask, median (microseconds) | k = 2 | k = 4 | k = 8 | k = 16 |
|---|---:|---:|---:|---:|
| threads (the product's way) | 66.2 | 98.2 | **123.1** | 163.8 |
| scatter (one thread, write all then read all) | 65.8 | 97.6 | **98.5** | 169.6 |
| serial | 77.2 | 204.1 | 455.7 | 976.1 |

The same for the prompt's five tokens: threads 93.4, 135.4, 186.9, 395.3 and scatter 95.3, 146.8, 196.1, 396.8 for k = 2, 4, 8, 16; serial 107, 349, 794, 1,642. The three rotations agree (the remote decode round trip is 59.7, 59.0 and 60.4; the 99th percentile 67 to 72).

## The decisions fixed beforehand

| Rule | Result | Holds |
|---|---|:---:|
| **D1** scatter beats threads by 50 us at k = 8, decode size, in every rotation | 15.3, 24.0, 25.1 us | no |
| **D2** the thread machinery is not the lever (under 20 us) | median 24.0 us | no (it costs a little) |
| **D3** the product's stack costs 40 us or more beyond the network | 125 us (the product's non-computation part of a lane's round trip) less 59.7 us = **65 us** | **yes** |
| **D4** polling the socket saves 30 us or more | 2.0 us | no |
| **D5** an extra token costs 100 us or more on the wire | **5.4 us** (the product: about 190 us) | no: not on the wire |

## What it says

- **The network and the threads are not where the time goes.** A remote round trip of the decode size is 60 us, and fanning it to 8 nodes with threads takes 123 us in all. Waking a sleeping thread costs 6 us (I had predicted 15 to 60), polling the socket instead of sleeping on it saves 2 us, and spinning would save the 6 us for the price of a core.
  One thread that writes to everyone and then reads from everyone is 25 us faster than a thread for each at k = 8 and no faster at 16, which is 25 us times the 33 asks of a step, about 0.8 ms of 21: real, small, and a change of structure.
- **The product spends 311 us on the same ask.** Of them 74 are the owner's computation and 123 are what the floor says an 8-way ask costs with nothing in the way; **about 114 us are ours**: 65 us in the round trip of each lane (the encoding and decoding of the messages, the encryption of the session, the owner's handling, the allocations) and about 50 on the session peer's side outside any lane. At 33 asks a step that is about 3.8 ms of 21 (18%).
- **The extra token is the clearest sign.** On the wire a token more costs 5.4 us; in the product it costs about 190 us a layer outside the owners' computation (PERF-129), 35 times as much. Whatever costs that is proportional to the numbers in the message, not to the distance they travel.
- **A guess to test, not a result:** the protocol writes and reads a message one number at a time (`push_vector` extends the buffer by four bytes for each value, and the reader checks the offset, converts and tests every value for finiteness in a loop of its own), about 2,000 numbers out and 800 back for each lane of each ask of the rows. At several nanoseconds a number, with the encryption of the session, that is of the order of the 65 us. This is read from the code and can be measured in a minute on the laptop
  without the cloud; if it is true it can be made many times faster with the same bits, which is an exact change.
- **The next step I would take:** a small benchmark of the product's own transport on the loopback (encode, decode, the encrypted session, the owner's handling) per thousand numbers, to see which part the 65 us and the 190 us are. If it is the one-at-a-time loops, replace them with bulk conversions of the same bytes, test the bits against the old code, and measure end to end on the mesh.

## The predictions

Fell where I put them: the round trip at the decode size (predicted 55 to 110, measured 59.7), the fan at k = 8 with threads (a round trip plus 50 to 150, measured plus 63) and with scatter (plus 20 to 60, measured plus 39). Missed: waking a thread (predicted 15 to 60 us, measured 6.4), polling (10 to 40, measured 2), the difference between threads and scatter (30 to 100, measured 24.6). The hypothesis that sleeping threads
are where an ask loses its time, which I had put forward after PERF-129, is rejected.

## Limits

Three nodes of one instance type, three rotations, one launch. The echo does no computation, no encryption and no framing beyond eight bytes, so each figure is a floor and not the product's cost; the 16-way fan has its connections on two echoes, so the server side is lighter than 16 owners would be; the polling case includes two calls that change the mode of the socket; nothing here measures the experts' ask or the head's, whose messages are of other sizes.
The product's 311 us, 199 us and 74 us are PERF-129's, from other nodes and another campaign. 14.1 minutes from launch to verified cleanup (compute, disks and endpoints at most USD0.23). The credit gate was checked before the launch (USD99.96 remaining, estimated unposted spend USD67.92, campaign at most USD4.01); billing is not final and this is not an invoice.
Cleanup verified: no instance, no volume, no endpoint, no stack, temporary role deleted (the supervisor's record and a separate read of the account).

## Follow-up (PERF-131, same day)

The guess above, that the loops of the protocol that write and read a message one number at a time are the first suspect, is **refuted** by [PERF-131](wire-codec-and-allocator.md): the codec costs 1 to 2 ns a float, about 6 us in an ask of the rows. What that measurement found instead is that threads that allocate together take 20 times as long on musl (the libc of the binaries for the nodes) as on glibc.
