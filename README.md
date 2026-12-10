# Carillon

*A carillon is many bells, each played by a different hand, ringing as one instrument.*

**Run a large language model on the PCs you already have.** Carillon splits a mixture-of-experts model across a *ring* of ordinary
CPU-only computers (workstations, PCs, small servers) on a normal network, and puts a chat interface and a coding agent on top.
Today it runs **Qwen3.6-35B-A3B**; more models are planned ([Models](#models)).

- **No GPU, no special network.** Every node is a plain x86-64 machine; the measurements use an emulated 1 Gbit/s link.
- **The ring shapes itself.** A small supervisor on every PC finds the others, copies and checks the files it needs, forms the ring and
  forms it again when a PC joins or leaves. Nothing is turned on by hand: the programs choose their own speed options at run time.
- **A coding agent on top.** [`pi`](apps/ring-chat/README.md#pi-a-coding-agent-on-it) talks to the ring through an OpenAI-compatible
  interface on `127.0.0.1`, with a screen for the ring inside it.
- **Every number is in the open.** Each result has a stable ID in the [performance index](docs/benchmarks/performance-index.md), with the
  hardware, the sample count, the raw results and what the result does *not* show.

> Carillon is a research prototype, written in Rust (the crates keep the working name *Mesh-MoE*). It has run the real model on a ring of
> 16 rented cloud machines; it has not yet been tried on physical office PCs. See [Known limits](#known-limits).

## Try it

You need the pinned Rust toolchain ([`rust-toolchain.toml`](rust-toolchain.toml)). On Windows or Linux, from PowerShell, bash or any shell:

```sh
cargo build --workspace --locked
cargo test --workspace --locked
cargo run -p mesh-cli -- run-local --experts 32 --top-k 2 --hidden-size 256 --seed 42
```

The last command runs a synthetic mixture-of-experts layer on the CPU; it does not load a language model.

- **The chat interface and the coding agent on one PC**, with a stand-in model (random weights, so the words are noise, but every part of
  the product runs): follow [`apps/ring-chat/README.md`](apps/ring-chat/README.md), *Run*, then *pi: a coding agent on it*.
- **The coding agent on a PC in one step:**
  [Installing the coding agent on a PC in one step](apps/ring-chat/README.md#installing-the-coding-agent-on-a-pc-in-one-step-agent).
- **The real model** needs the checkpoint (Qwen3.6-35B-A3B, about 70 GB), node files made from it (`qwen36-ring-bundle`) and a ring of 2, 4, 8 or
  16 PCs; see [ADR 0103](docs/adr/0103-qwen3-6-35b-a3b-on-the-ring.md) and the [roadmap](docs/roadmap-qwen-product.md).

## Models

| Model | Status |
|---|---|
| **Qwen3.6-35B-A3B** | Runs on the ring today; every result below is about it. [ADR 0103](docs/adr/0103-qwen3-6-35b-a3b-on-the-ring.md) |
| **Qwen4-35B-A3B** | Planned next. Not started. |
| Nemotron 3 Nano | Run earlier on a ring of 16 machines ([PERF-215](docs/benchmarks/performance-index.md)); not the current target. |

## Systems

| System | State |
|---|---|
| **Linux, x86-64** | Where the real model ran: every cloud ring (2, 4, 8 and 16 machines) used static Linux builds of the node. The chat interface and the coding agent ran there too, headless (no terminal screen), in the end-to-end test ([PERF-403](docs/benchmarks/performance-index.md)). Not done: a one-step installer, the supervisor on real PCs. One Rust test fails on Linux and has not been investigated ([Development and CI](docs/development.md#known-test-caveats)). |
| **Windows 11, x86-64** | Where it is developed: the Rust tests, the supervisor, the one-step installer, the coding agent with its ring screen, and rings of stand-in nodes on one PC. The real model has **not** been run on Windows. |
| macOS, ARM CPUs | Not tried. The speed work was measured on x86-64 (AVX2/FMA, with a portable fallback). |

Commands in this repository are written for PowerShell where a Windows step is needed and for plain `sh` elsewhere; the Rust build and the
node program are the same code on both systems.

## Results at a glance

Measured on a ring of **16 rented machines (4 vCPU / 16 GiB each, AMD EPYC Zen 4) with an emulated 1 Gbit/s network**, the model's own
draft head guessing ahead, unless a line says otherwise. [All results, by topic →](docs/results.md)

| What | Result | Evidence |
|---|---|---|
| One user writing | about **55 to 80 tokens a second**: 56.6 on coding tasks with thinking, 65 to 69 on chat | [PERF-365](docs/benchmarks/performance-index.md), [PERF-307](docs/benchmarks/performance-index.md) |
| Several users at once | 8 users **18.2 tokens a second each** (125 to 146 together), 16 users 10.6 each | [PERF-321](docs/benchmarks/performance-index.md) |
| Reading a long prompt | a 4,000-token prompt read at **174 tokens a second** (199 with the reading lanes) | [PERF-335](docs/benchmarks/performance-index.md) |
| Fewer PCs | rings of 8, 4 and 2 PCs write **48, 37 and 23 tokens a second** for one user; four users together 101, 67 and 38 | [PERF-400](docs/benchmarks/performance-index.md) |
| Against one big machine | one 64-core machine with the same total cores and price (llama.cpp, official files) is faster for one user (**81 tokens a second against the ring's 64 to 74**) and at reading (395 against 195); with 8 users the ring gives **18.2 each against 11 to 15**, at the same score on the eight quality texts. The ring's point is to run on PCs that cannot hold the model alone | [PERF-401](docs/benchmarks/performance-index.md) |
| Against llama.cpp's own split | on the same 16 machines and link, llama.cpp's RPC backend writes **13.9 tokens a second for one user against the ring's 64 to 74**, reads 4,000 tokens at 50 (ring 195) and gives each of 8 users 2.4 (ring 18.2). It aborts with 16 RPC servers, so 15 workers and a head were measured: one run, not tuned | [PERF-404](docs/benchmarks/performance-index.md) |
| Same answers as the original code | all **40 layers** against `transformers`: worst gap **2.2e-6**, the same experts in every row (one 16-token prompt) | [PERF-360](docs/benchmarks/performance-index.md) |
| Coding agent and chat interface | on the real ring of 16, one run of small tasks: **14 of 15 hidden checks passed** (three small projects, four bug fixes, two users at once, a talk kept across an interface restart, the loop brake). Not a pass rate | [PERF-403](docs/benchmarks/performance-index.md) |

More (the shortcuts' cost, a PC dropping out, disk, installing) and the measurements that went the other way:
[all results](docs/results.md), [what did not work](docs/results.md#what-did-not-work).

How good the answers are belongs to Qwen3.6, not to the ring: the ring's job is to give the answers the original model gives.

## What each PC needs

A ring has 2, 4, 8 or 16 PCs (powers of two today); with any other number of PCs the supervisor takes the largest ring that fits and the rest wait as
spares. A PC holds a share of every layer, so the fewer PCs in the ring, the bigger each share: more disk, more memory. Measured on the real
model (rented machines, emulated 1 Gbit/s; the bigger rings ran on 4 vCPU machines, the rings of 4 and 2 on 8 vCPU / 64 GiB):

| Ring of | Node files a PC reads (disk) | Memory, peak of the node program | One user writing | Evidence |
|---|---|---|---|---|
| **16 PCs** | one file, 5.3 GiB (91 GB for all 16) | about 6 GB by the file's size; the peak itself was not recorded. The machines had 16 GiB | 64 to 74 tokens a second | [PERF-359](docs/benchmarks/performance-index.md), [PERF-401](docs/benchmarks/performance-index.md) |
| **8 PCs** | 11.1 GB (two files) | **10.3 GB** | 48.0 | [PERF-400](docs/benchmarks/performance-index.md) |
| **4 PCs** | 22.0 GB | **19.2 GB** | 37.3 | [PERF-400](docs/benchmarks/performance-index.md) |
| **2 PCs** | 37.4 GB | **25.3 GB** | 22.9 | [PERF-400](docs/benchmarks/performance-index.md) |

- **Memory.** The peaks are node 0's, read a minute into the run. Reading them, a 16 GiB PC should do for a ring of 8 or more and a 32 GiB PC for a
  ring of 4 or 2. Only the ring of 16 ran on 16 GiB machines; the rings of 8, 4 and 2 ran on machines with 32 or 64 GiB, so those two
  sizes are an estimate.
- **Disk.** A PC that only keeps files for a later place needs about 11 GB (two files); the supervisor copies and checks them
  ([PERF-351](docs/benchmarks/performance-index.md)).
- **Processor.** The figures above use **2 compute threads in every node**, plus the thread that exchanges the sums. More threads help a
  small ring and a long read (a ring of 2 reads 4,000 tokens at 60 tokens a second with 2 threads and 100 with 8) and cost speed in a bigger
  ring (a ring of 8 writes at 48.0 with 2 threads and 41.9 with 4). On Linux a node polls the network instead of sleeping while it waits for
  the others (on by default, `--busy-poll 0` turns it off), so expect its cores to look busy while a request runs; an idle ring sends about one
  small message a second between nodes.
- **Not measured.** The percentage of its processor a node uses on the real model, how much a PC's own work slows down while it is in a
  ring, and the memory of the supervisor, the chat interface and the agent on the real ring.

## The coding agent

The agent is [`pi`](apps/ring-chat/README.md#pi-a-coding-agent-on-it) talking to the ring through an OpenAI-compatible interface on
`127.0.0.1`, with an administration screen for the ring inside it (`/ring`: the nodes, their memory and speed, and *join* or *leave* the
ring from the agent). The screens below are taken against a stand-in ring, so they show the interface, not the model's answers.

| | |
|---|---|
| ![The coding agent fixes a failing test through the ring's chat interface](docs/images/agent-session.png) | ![The agent asks before it changes a file](docs/images/agent-approval.png) |
| **A coding task.** The agent runs the tests, reads the file, edits it and runs the tests again. | **Nothing changes without a yes.** Every edit is shown as a diff and waits for approval. |
| ![The ring administration screen](docs/images/ring-admin-screen.png) | ![The question asked before a PC joins the ring](docs/images/ring-join-question.png) |
| **The ring at a glance** (`/ring`): the PCs, their files and memory, the speed of the last request. | **Joining is a choice.** A PC that only asks is told what joining would copy and use. |

The scripted session (top row) is played by a stand-in that answers with fixed text; the administration screen (bottom row) is a real
ring of four stand-in nodes with random weights on one PC, so its speeds are not the model's.

## How it works

```text
   PC 1                 PC 2                 PC 3        ...        PC n
┌───────────┐       ┌───────────┐       ┌───────────┐         ┌───────────┐
│supervisor │       │supervisor │       │supervisor │         │supervisor │   finds the others, copies and checks files,
│  + node   │◄─────►│  + node   │◄─────►│  + node   │◄── ... ►│  + node   │   forms the ring, forms it again on a change
└─────┬─────┘       └───────────┘       └───────────┘         └───────────┘
      │ OpenAI-compatible chat interface (127.0.0.1)
┌─────┴─────┐
│ coding    │   `pi`, with the ring screen `/ring`
│ agent     │
└───────────┘
```

- **Every node holds a share of every layer**: the embedding table, the norms and the routers whole, and of every matrix its share (its
  attention heads, the same neurons of every expert, its rows of the output head). At each layer the nodes add their partial outputs
  with a *butterfly* sum, so the result is the model's own, up to the order of float additions. A draft head guesses several tokens
  ahead and the ring checks them in one pass.
- **The supervisor** ([`apps/mesh-peer/src/supervisor`](apps/mesh-peer/src/supervisor)) owns the disk and the ring: which PC holds which
  files (a PC needs only about 11 GB, [more here](#what-each-pc-needs)), their SHA-256 seals, the signed list of files, the join file, and the forwarding of
  conversations from a PC that only asks.
- **The security model**: a key per account on every port the programs use, per-link keys inside the ring, sealed conversation
  forwarding between PCs, saved conversations sealed on disk. It has not had an independent audit.

More: [architecture](docs/architecture/overview.md), [roadmap to a product](docs/roadmap-qwen-product.md),
[decision records](docs/adr).

## Repository map

| Path | What is in it |
|---|---|
| [`crates/mesh-engine`](crates/mesh-engine) | the numerical engine: kernels, the ring sums, the Qwen3.6 node, the draft head |
| [`crates/mesh-model`](crates/mesh-model) | model loading, tokenizer, node-file builders, reference checks |
| [`crates/mesh-protocol`](crates/mesh-protocol), [`mesh-storage`](crates/mesh-storage), [`mesh-discovery`](crates/mesh-discovery), [`mesh-scheduler`](crates/mesh-scheduler) | wire formats, expert storage, finding peers, placement |
| [`apps/mesh-peer`](apps/mesh-peer) | the node (`qwen-ring-node`), the supervisor (`qwen-ring-supervisor`) and the setup program (`qwen-ring-setup`), plus laboratory examples |
| [`apps/ring-chat`](apps/ring-chat) | the chat interface, the coding agent `pi` and its ring screen, the one-step installer, the checks |
| [`apps/mesh-cli`](apps/mesh-cli) | a small command line for the synthetic example |
| [`docs/results.md`](docs/results.md) | **all results by topic** |
| [`docs/benchmarks`](docs/benchmarks) | the [performance index](docs/benchmarks/performance-index.md), every report, the harnesses and the raw results |
| [`docs/adr`](docs/adr) | one decision record per design choice |
| [`docs/optional-features.md`](docs/optional-features.md) | every option: default, how to turn it on or off, limits |
| [`docs/research`](docs/research) | notes and studies behind the choices |
| [`docs/research-log.md`](docs/research-log.md) | the project's running narrative, in the order it happened |

## Known limits

- **Rented machines, emulated network.** Every ring number was measured on rented cloud machines with the network limited to 1 Gbit/s.
  A physical office network, mixed hardware and Windows nodes have not been measured.
- **Prototype scope.** The supervisor, the installer and the guest role have run on one Windows PC against random-weight models. The chat
  interface and the coding agent have also run on the real ring, once ([PERF-403](docs/benchmarks/performance-index.md); three earlier
  tries were stopped by mistakes in the test harness, [PERF-402](docs/benchmarks/performance-index.md)). Not tried: a second real PC,
  the installer's firewall step, Windows 10.
- **Quality is the model's.** 23 of 40 coding tasks pass with thinking off ([PERF-361](docs/benchmarks/performance-index.md), a smoke
  test of the chain, not a benchmark of Qwen); with thinking on, most answers did not finish thinking within 8,192 tokens, and the loops
  come from the model itself. Treat it as an experiment, not a replacement for a hosted model.
- **Speed depends on the machines.** In the cloud launches some machines were 35 to 55 % slower than the others and the ring waits for
  them ([PERF-308](docs/benchmarks/performance-index.md)); compare numbers within one launch.
- **Tests.** A few timing-sensitive tests can fail on a busy machine; see [Development and CI](docs/development.md#known-test-caveats).
- **Security** has not been audited by anyone outside the project.

## Contributing, security, license

[CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [Code of conduct](CODE_OF_CONDUCT.md) ·
[Development and CI](docs/development.md) · [MIT license](LICENSE).
