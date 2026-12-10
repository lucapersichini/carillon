# Results

Every finding of the project, grouped by topic, with the conditions it was measured under. Each line gives the result in one sentence and
points to its stable ID in the [performance index](benchmarks/performance-index.md) (the single index of observed costs and optimisation
work: hardware, timing boundaries, sample count, raw results, limits). Where something was **not measured**, the index says so and so
does this page.

## How to read these numbers

| Name used | Meaning |
|---|---|
| **the ring of 16** | 16 rented machines, **4 vCPU / 16 GiB each (AMD EPYC Zen 4)**, running the node program, the network **emulated at 1 Gbit/s** (the machines' own network is faster). The reference configuration of the project. |
| **one laptop** | one Windows 11 laptop, about 32 GB of memory, no GPU; processes talk over loopback. Used for development checks and for everything that runs a stand-in model. |
| **stand-in** | a checkpoint with random weights and the real model's widths (a few layers). It proves the machinery, never the quality of an answer. |
| **drafts** | the model's own draft head guesses several tokens ahead and the ring verifies them in one pass. Always on in the numbers below. |
| **same tokens** | the change gave the same tokens as before, so it can only change speed. |

Speed varies between launches (some rented machines were 35 to 55 % slower than others, [PERF-308](benchmarks/performance-index.md)):
compare figures **within one launch**, not across them.

## 1. The real model on the ring of 16: speed

### One user writing

| Result | ID |
|---|---|
| **65 to 69 tokens a second** on a drafted chat, the same right after the start, after 90 s idle, after a long read and after the sums. | [PERF-307](benchmarks/performance-index.md) |
| **56.6 tokens a second** greedy and 56.5 with the tokens drawn as the model card advises, on 20 coding tasks with thinking, 1,024 tokens each. Drawing costs nothing measurable. | [PERF-365](benchmarks/performance-index.md) |
| **One machine against the ring** (the same model, prompts and quality texts; one 64-vCPU / 256 GiB machine, the price and the total cores of the 16 PCs of the ring): llama.cpp with the official 4-bit file writes **81.2 tokens a second** for one user (ring 64.1 to 73.9) and **63.1** on coding tasks with thinking (ring 56.6), reads a 4,000-token prompt at **395** (ring 195) and a 16,000-token one at **295** (ring 149); ik_llama.cpp reads at 677 and 652. With 8 users each gets **11.0** (drafts on) or **15.1** (off) against the ring's **18.2**. The score on the eight quality texts is the same, **3.0267** nats a token (4-bit) and 3.0269 (8-bit) against the ring's 3.03. The ring is not faster than one machine of its size for one user or for reading; it runs the model on PCs that cannot hold it alone and keeps several users moving. An 8-vCPU machine: 25.2 tokens a second for one user, 5.6 each for 8 users; its long reads were not measured. | [PERF-401](benchmarks/performance-index.md) |
| **llama.cpp's own split against the ring** (the same 16 machines and 1 Gbit/s link, 15 RPC workers and a head that keeps 3 layers, the 4-bit file with the model's MTP head): one user writes **13.9 tokens a second** (ring 64 to 74), **12.2** on coding tasks (ring 56.6), reads 4,000 tokens at **50** (ring 195), and each of 8 users gets **2.4** (ring 18.2). It writes more slowly than one 8-vCPU machine (25.2). llama.cpp 1.1.1 aborts with 16 RPC servers. One run, not tuned. | [PERF-404](benchmarks/performance-index.md) |
| **Rings of 2, 4 and 8 PCs, measured** (the same model, the files of 16 joined into each share, emulated 1 Gbit/s, node threads 2): one user alone **22.9, 37.3 and 48.0 tokens a second** (16 PCs: 64 to 74), four users together **37.8, 66.9 and 100.9** (109 on 16), a 4,000-token prompt read at **60, 103 and 159** tokens a second (195 on 16; 100, 165 and 174 with the most threads tried). At this network speed 16 is the fastest size for one user. The earlier calculation (13-21, 26-36, 49-59) was close. A PC holds about 25 GB in a ring of 2, 19 GB in 4 and 10 GB in 8, and needs 60, 124 and 280 seconds to read its share from the 16 files. | [PERF-400](benchmarks/performance-index.md), [PERF-348](benchmarks/performance-index.md) |
| **What one PC needs, by ring size** (measured on the real model; disk = the node files a PC reads for its share, memory = the node program's peak at node 0): 16 PCs 5.3 GiB of files; 8 PCs 11.1 GB of files and 10.3 GB of memory; 4 PCs 22.0 GB and 19.2 GB; 2 PCs 37.4 GB and 25.3 GB. The ring of 16 ran on 16 GiB machines, the others on 32 or 64 GiB. Two compute threads a node; the share of its processor a node uses was **not measured**. | [PERF-400](benchmarks/performance-index.md), [PERF-351](benchmarks/performance-index.md) |
| Drafts **copied from the text already read** raise writing where the answer repeats what was read: two files rewritten from 73 and 76 to **97 and 98 tokens a second** (+32 %, +28 %), an edit asked as a tool call 78 to 91 (+17 %), new text unchanged. On by default, with a brake on copies that keep missing. | [PERF-344](benchmarks/performance-index.md), [PERF-345](benchmarks/performance-index.md) |
| The brake **halves the loss** where copies keep missing and changes nothing where they are right. | [PERF-346](benchmarks/performance-index.md) |

### Several users at once

| Result | ID |
|---|---|
| 2, 4 and 8 users wrote about **30, 20 and 13 tokens a second each** (60, 82 and 105 together); one user alone with drafts 67 to 70 on chat and 53 on code. Grouping the users' rows is slower on the ring and stays off. | [PERF-314](benchmarks/performance-index.md) |
| **Lanes** (each computing thread takes whole users' rows through the layers) cut a pass's computing by about 37 %: **8 users 125 to 146 tokens a second together (18.2 each), 16 users 134 to 169 (10.6 each)**; the network is then the limit. On by default. | [PERF-321](benchmarks/performance-index.md) |
| Sums by shares in flight help only 16 users (180 against 156 tokens a second together, 11.2 each); 4 and 8 users gain nothing. Off. | [PERF-323](benchmarks/performance-index.md) |
| Drafts for **two writers**: 33.7 to 46.1 tokens a second each (+37 %); three writers 30.4 to 34.8 (+14 %). On by default for two and three. | [PERF-342](benchmarks/performance-index.md) |
| A long text joining while others write is read in pieces between their tokens: writers keep about half their speed and wait under half a second instead of the whole read (two processes on one laptop, a stand-in; the ring was not measured for this). | [PERF-324](benchmarks/performance-index.md) |

### Reading a prompt and long contexts

| Result | ID |
|---|---|
| Reading is paced by the **CPU work of the 4-bit sums**, not by the network: about 150 tokens a second on the emulated 1 Gbit/s and on the cloud's own network. | [PERF-303](benchmarks/performance-index.md) |
| A 4,000-token read **174 tokens a second**, **199** with the reading lanes (now the default); after a 16,000-token read the first drafted round takes 0.53 s instead of 2.8 to 3.0 s. | [PERF-335](benchmarks/performance-index.md) |
| On the ring a read is bound by the sums, one after another on the exchange thread (90 to 99 % of every pass); writing with drafts falls from about 74 tokens a second at a short context to about 37 beyond the split attention's length. | [PERF-331](benchmarks/performance-index.md) |
| After a 16,000-token read a file is rewritten at **67 tokens a second against 42** with the draft head alone (+57 %); after 32,000 at 54 against 39 (+38 %). | [PERF-346](benchmarks/performance-index.md) |

## 2. Correctness against the original code

| Result | ID |
|---|---|
| **All 40 layers of Qwen3.6-35B-A3B in Rust against `transformers`' own code**, checked on one cloud node: the worst gap of any layer is **2.2e-6** (bound 1e-4), the logits 5.9e-7 (bound 2e-3), and **no row of any layer took an expert the reference did not take**. One 16-token prompt; long positions, other prompts, the draft head and the integer variants were not checked in this run. | [PERF-360](benchmarks/performance-index.md) |
| The ring's answers given to the original code token by token (float32): no sign of a fault of our engine up to 8,700 positions; the ring's token is the original's most likely one at **31,757 of 32,768** positions (96.9 %). | [PERF-363](benchmarks/performance-index.md) |
| The **shortcuts** (integer weights, 4-bit sums, groups of four, 16-bit attention cache) cost little of the model: everything on by default **+0.018 +-0.005 nats a token** against the exact ring, the same top token at 92.4 % of positions; the rule (ADR 0097) allows +0.03. The 4-bit integer wire is inside the rule, the three 4-bit floating formats are outside. 8 texts of 384 tokens of this repository's code and prose; longer contexts were not measured. | [PERF-256](benchmarks/performance-index.md), [PERF-261](benchmarks/performance-index.md), [PERF-264](benchmarks/performance-index.md) |
| The whole tiny Qwen3-style model against the Hugging Face implementation, and layer 0 of the real model. | [ADR 0098](adr/0098-a-qwen3-moe-model-what-is-built-and-tested.md) |

## 3. The model's own coding ability through the ring

**This section measures Qwen3.6, not the ring.** How good the answers are depends on the model and on the mode it is run in; what depends on this
project is that the ring gives the answers the original gives (section 2) and that its shortcuts cost nothing it can see. The check below is a
smoke test that the whole chain writes usable code, and it shows which mode the product should run in (greedy decoding loops; drawn tokens, the model card's
advice, do not). It was run with thinking off because thinking on makes every answer thousands of tokens longer; the model's published scores use
thinking on, so these numbers understate what the model does and say nothing about the ring.

The check is 40 coding tasks written for this project (four tiers: small functions, algorithms with a twist, interacting requirements,
fixing bugs), each with hidden tests: [harness and tasks](benchmarks/qwen36-coding/README.md). The tests were run by the harness.

| Result | ID |
|---|---|
| **23 of 40 tasks pass** (tier 1: 6 of 10; tier 2: 6; tier 3: 4; tier 4: 7), one answer each, thinking off. Of the 17 failures, 11 are behaviours the prompt states, and 5 answers were cut at the 2,048-token limit. | [PERF-361](benchmarks/performance-index.md) |
| With thinking **on** and greedy decoding, the thinking ended within 8,192 tokens in only **4 of 25** tasks. | [PERF-362](benchmarks/performance-index.md) |
| The loops are the model's own behaviour: the original code continues the loop too. The chat interface now closes a looping thinking. | [PERF-363](benchmarks/performance-index.md) |
| Tokens drawn as the model card advises (the default now) cost nothing measurable in speed (56.6 against 56.5 tokens a second). | [PERF-364](benchmarks/performance-index.md), [PERF-365](benchmarks/performance-index.md) |
| Over long thinkings drawn tokens write about 9 % slower than greedy and **none of 22 ends in a loop** (greedy: 3). Whether drawing passes more tasks was not measured. | [PERF-366](benchmarks/performance-index.md) |
| **The coding agent and the chat interface on the real ring of 16, end to end:** 14 of 15 hidden checks passed in one run (three small projects 3 of 3, four bug fixes 4 of 4, two users at once 2 of 2, a talk kept across an interface restart 3 of 3, three greedy thinkings 2 of 3); about 52 tokens a second written, 37 each for two users. The one miss is a thinking that did not end inside the test's own limit of 8,192 tokens. One run, each task once. | [PERF-403](benchmarks/performance-index.md) |

## 4. The product pieces

These were exercised on **one PC** with stand-in models unless a line says otherwise.

| Piece | Result | ID |
|---|---|---|
| Failure | One node killed (idle or writing): every other node exits after 10.0 to 11.1 s and the asking program gets a reset connection; nothing restarted the ring. | [PERF-347](benchmarks/performance-index.md) |
| Supervisor | A supervisor on every PC forms the ring and forms it again by itself: a PC lost while the ring wrote, the program was told after 10 s and its next request answered 24 and 27 s after the loss. A ring of all from nothing, files copied, after 43 to 64 s. | [PERF-352](benchmarks/performance-index.md) |
| Waiting for files | Where no ring could be formed before files were copied, a request waits while files arrive (an hour at most) and the fewest files that make a ring are copied first. | [PERF-353](benchmarks/performance-index.md) |
| Disk | 22 % of the 91 GB of the 16 node files is the same bytes again; **a PC needs only two of the files, about 11 GB**, to take a place of 16 or of 8. | [PERF-351](benchmarks/performance-index.md) |
| Node status | What a node says of itself costs about half a microsecond a call every 5 seconds and 37 bytes a beat. | [PERF-354](benchmarks/performance-index.md) |
| File seals | SHA-256 seals beside each node file; a file counts as held only once read through and found sound. The first check of 16 files (3.24 GB) took 4.1 s. | [PERF-355](benchmarks/performance-index.md) |
| Setup check | `qwen-ring-setup check` took 5.9 to 7.8 s on one laptop. | [PERF-356](benchmarks/performance-index.md) |
| Sealed saves | Saved conversations sealed on disk with AES-256-GCM: 1.0 to 2.6 GiB/s sealing, 0.7 to 1.5 GiB/s opening (256 MiB, one laptop). | [PERF-357](benchmarks/performance-index.md) |
| Signed list | The node files are held to a list signed by the ring's builder (Ed25519). | [PERF-358](benchmarks/performance-index.md) |
| A PC that only asks | A guest PC reaches the ring through another PC's supervisor, sealed: 14 of 14 checks on five supervisors and four real nodes; a short request took a median of 349 ms through the hop against 313 ms from the first node's PC (loopback, random weights). | [PERF-390](benchmarks/performance-index.md) |
| Installer | The coding agent's bundle is 265 MB (16,311 files); installed in 263 s the first time on one laptop, 2 s over it, removed in 18 s, the interface up 5 s after. One run each; the firewall step, a second PC and a logon task through the installer were not tried. | [PERF-391](benchmarks/performance-index.md) |

## What did not work

Unsuccessful experiments are part of the record.

| Experiment | Outcome | ID |
|---|---|---|
| The 4-bit wire's one-loop rounding for faster writing | no gain in writing (69.2 against 68.9 tokens a second, +0.4 %); the gain seen against the launch before it was not the rounding, which is worth about 1 % of reading | [PERF-306](benchmarks/performance-index.md) |
| Pinning every role of the threads to its own processor against the slow machines | does not prevent them: the same two of 16 computed the experts 23 to 43 % slower pinned or not | [PERF-309](benchmarks/performance-index.md) |
| Why two launches wrote about 15 % slower | 6 to 8 of the 16 machines computed the experts 35 to 55 % slower; why is not established | [PERF-308](benchmarks/performance-index.md) |
| Grouping several users' rows on the ring | slower on the ring (faster on one laptop node); stays off | [PERF-314](benchmarks/performance-index.md) |
| A review of writing speed within the 1 Gbit/s constraint | 1.5 times is **not reachable** for one user's general text nor for 8 to 16 users; drafts for 2 or 3 writers were the best candidate | [PERF-339](benchmarks/performance-index.md) |
| A node under WSL in mirrored networking on one laptop | long sums stop between two node processes over 127.0.0.1 in 7 of 7 runs; not seen over Linux's own loopback or natively on Windows | [PERF-337](benchmarks/performance-index.md), [PERF-338](benchmarks/performance-index.md) |
| Cheaper pairs of layers picked on another model | do not hold on the Nano's weights and held-out texts; outside the quality rule | [PERF-235](benchmarks/performance-index.md) |

## 5. Other models and the foundations

| Topic | Where |
|---|---|
| The real **Nemotron 3 Nano** on 16 machines: 54.1 tokens a second measured; its coding quality on the ring | [PERF-215](benchmarks/performance-index.md), [PERF-243](benchmarks/performance-index.md) |
| The earlier line on **OLMoE**: real experts, full-depth prefill, K/V sessions, native tokenizer, TLS/QUIC transports, two-guest Windows laboratory, cloud pilots | [research log](research-log.md) |
| Why each design choice was taken | [decision records](adr) |
| Every option, its default and its limits | [optional features](optional-features.md) |
| The roadmap from the ring to a product, step by step, with what was and was not tried | [roadmap](roadmap-qwen-product.md) |

## Not measured yet

- The ring on **office PCs**, a physical network, and mixed hardware.
- **More than one run** of the real model through the chat interface and the coding agent: one run passed 14 of 15 hidden checks on small tasks ([PERF-403](benchmarks/performance-index.md)), with no repeat, no variance and no larger projects; three earlier tries were stopped by mistakes in the test harness itself ([PERF-402](benchmarks/performance-index.md)).
- The small machine's **reads of 4,000 and 16,000 tokens** in the one-machine comparison (they did not run: [PERF-401](benchmarks/performance-index.md)).
- **llama.cpp's RPC backend tuned** (other layer splits, threads, batch sizes), rings of 2, 4 and 8 machines on RPC, the quality score over RPC, and other systems (distributed-llama, exo): not measured ([PERF-404](benchmarks/performance-index.md)).
- A second real PC joining or leaving a ring through the supervisor; the installer's firewall step.
- Whether drawing tokens passes more coding tasks than greedy decoding.
- Quality beyond 32,000 tokens of context (the model's own length is 262,144).
