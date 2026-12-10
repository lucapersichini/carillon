# A coding agent and a user interface on the Qwen ring (proposal, 2026-11-29)

The preparation of step 7 of [ADR 0103](../adr/0103-qwen3-6-35b-a3b-on-the-ring.md). The owner chose (2026-11-29):
the interface with **pi** on it. Both are built and set up in [`apps/ring-chat`](../../apps/ring-chat/README.md), tried
with stand-ins only. The chat page is not built.

## Recommendation

1. Build one **interface** on the first node's PC: the OpenAI chat protocol on one side, the ring's token protocol on
   the other. Every shape below needs it.
2. Use **pi** (an existing terminal agent) first, with a small permission gate of ours: by itself it does not ask before
   it runs a command or changes a file. What we want to add goes in as its extensions.
3. Add a plain chat page to the interface.
4. Write our own agent only if pi is not good enough in trials.

## What the ring gives today

- `qwen-ring-node --converse`: token ids in and out, one JSON line a request, one conversation at a time, loopback only,
  **not authenticated**. `append`, `read`, saved points (`mark`, `back`), `reset`, `save` and `load` to each node's disk.
- No tokenizer, chat format, tool calls or sampling: the token with the highest score is taken.
- Speed on the ring of 16 at an emulated 1 Gbit/s ([summary](../benchmarks/qwen36-ring-gigabit-summary.txt)): a
  4,000-token prompt read in 31.7 s, **about 125 tokens a second** ([PERF-262](../benchmarks/performance-index.md), now
  measured on the ring); writing 36.6 tokens a second on a short prompt, 28.6 after the 4,000 tokens. **Longer contexts
  at 1 Gbit/s: not measured.**

## How long agents' first instructions are

| Agent | Tokens before the user's text | How known | First reading at 125 a second |
|---|---|---|---|
| pi | about 1,350 | [a third party's capture of the real request](https://www.betterclaw.io/blog/pi-vs-opencode) (1.6.0, another tokenizer); our rebuild from [its sources](https://github.com/earendil-works/pi) with Qwen's tokenizer: 1,330 | about 11 s |
| OpenCode | about 7,200, plus a separate request of about 430 to title the session | the same capture (2.4.1) | about 1 minute |
| aider | about 1,500, plus a map of the repository (1,024 tokens or more) and the whole files in the chat | estimate from [its sources](https://github.com/Aider-AI/aider) | files decide |
| Cline | about 8,000 to 12,000 | other people's figures for an older version, not checked | 1 to 1.5 minutes |

Project instruction files (`AGENTS.md` and the like) come on top of all of these.

**The first instructions are not the main cost**: they are read once, then can be saved to each node's disk and loaded
back ([PERF-265](../benchmarks/performance-index.md): locally 0.02 s from the system's file cache; a cold disk read not
measured). Two things matter more:

- **A tool that rewrites earlier text makes the ring read it again.** aider puts the files of the chat *after* the
  history ([`chat_chunks.py`](https://github.com/Aider-AI/aider/blob/main/aider/coders/chat_chunks.py)), so every turn
  reads them again: a poor fit here. pi adds at the end; the rewriting its documentation describes happens when the
  context is nearly full (not checked by a run).
- **Every step** (estimate, not measured): reading a tool's result of 2,000 tokens about 16 s, writing 1,000 tokens of
  thought and answer about 30 s: under a minute a step, **15 to 20 minutes for a task of 20 steps**. A large file takes
  longer: pi cuts a result at 50 KB, about 12,000 tokens, more than 1.5 minutes of reading.

## Shapes

| | Shape | For | Against |
|---|---|---|---|
| **A (recommended)** | Interface + pi | very short instructions; MIT; open to extensions; other tools and editors can use the same interface | a download (about 104 packages, 127 MB installed, rough figure from the registry; runs on Node.js 22.19 or newer); no approval of its own, our gate is needed; its changes are not ours to decide |
| B | Interface + our own terminal agent | instructions, approval, saved points and disk used as we want; nothing to download | the most work (tools, edits, screen, long sessions); its quality unknown until tried |
| C | Interface + chat page only | the least work; good to try the model | not a coding agent |

An editor extension of our own is not proposed: existing ones can point at the same interface (none tried). OpenCode
stays possible with the same interface.

## The interface (built: [`apps/ring-chat`](../../apps/ring-chat/README.md))

- Python with libraries the project's reference environment already had (`tokenizers`, `jinja2`, the standard library):
  nothing was downloaded. Its own folder; the engine is not touched.
- The tokenizer and chat template of the pinned revision, with `preserve_thinking` on (the model card recommends it for
  agents; without it the template drops earlier thought and changes the text already read).
- **Reuse:** it keeps the ids the ring holds, puts the ring's earlier answers back as the very ids it wrote (a tool that
  does not send the thought back still matches), goes back to the last saved point before the first difference and reads
  only the rest. A saved point after the instructions and after every answer.
- **It asks for 16 tokens at a time**, so an answer is cancelled without changing the engine: on the real ring program
  the tokens are the same as asked all at once.
- It separates thought, answer and tool calls, and types the arguments by the tool's own description.
- Loopback only; it refuses requests that web pages could send. From another PC: through an encrypted tunnel.
- A stand-in ring with known texts tries it without any model; a small random checkpoint with the whole vocabulary tries
  it against the real ring program.
- **Found in trying:** on 4 nodes or more with an integer wire (the node program's default), a text read in pieces can
  give other tokens than read at once (short and long messages are rounded differently); with `--radix 2` or `--exact`
  it does not. Real model: not measured.
- **Not built:** the chat page; answering a tool's side requests (a session's title) without the ring, so such a request
  can still throw out the conversation held (pi made none in the trial).
- **With pi** (1.7.0, run over its RPC lines on the stand-in ring): its first request is 1,515 tokens with Qwen's
  tokenizer, without project instruction files; every later request found the earlier conversation held and read 18 to
  25 tokens, its very short tool result included.

## What to ask of the engine

1. **Sampling** (temperature, top-k, top-p, a seed), the same choice on every node. The model card recommends for coding
   temperature 0.6, top-p 0.95, top-k 20. Today only the highest score is taken; how Qwen does as an agent that way is
   not measured, and such writing can fall into repeating itself.
2. Cancelling: not needed so far, asking a few tokens at a time does it.
3. Nice to have: asking what the ring holds (positions, saved points); forgetting old saved points (each copies the
   linear layers' states, a few MB a node, estimate). A restarted interface can go on with `--save-talks` (since
   2026-11-30), with a node program from commit `acfb55d` on, which loads only files of one saving
   ([PERF-274](../benchmarks/performance-index.md)).
4. **Before real code goes over a network:** the links repeat AES-GCM keys and nonces (noted at
   [PERF-188](../benchmarks/performance-index.md), not fixed).

## Not known

- How good the model is as an agent on this engine: not measured. The engine on the real weights has not been compared
  with the model's own code layer by layer (ADR 0103).
- Speed with long contexts, and what the 8-bit and integer shortcuts do to quality over them.
- A trial on the real model needs a cloud ring and the owner's go, with the cost. Code the model writes is read and
  approved by the owner before it runs.

## Decided, and open

- Decided by the owner: pi on the interface, installed from the npm registry (pinned in `apps/ring-chat/pi`).
- Open: used on one's own PC only (assumed), or also by others on the network (needs authentication and the links' fix).
- Open: a first trial on the real model (cloud ring, with the cost and the owner's go).
