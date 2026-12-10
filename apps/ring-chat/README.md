# ring-chat: chat programs and coding agents on the Qwen ring

The OpenAI chat protocol on one side, `qwen-ring-node --converse` (or [the ring supervisor](#behind-the-supervisor)) on
the other, and the coding agent
[pi](#pi-a-coding-agent-on-it) set up on it, with an [administration screen](#the-administration-screen-ring) for the
ring in it. **Experimental: tried on one PC with stand-ins and with the node program
on a small random checkpoint (up to the model's own length), never with the real model.** Why it has this shape:
[the proposal](../../docs/research/coding-agent-interface.md).

## Run

Needs Python 3 with `tokenizers` and `jinja2` (tried with 3.13, 0.23 and 3.1), and a folder holding `tokenizer.json`
and `chat_template.jinja` of the model's revision ([ADR 0103](../../docs/adr/0103-qwen3-6-35b-a3b-on-the-ring.md)).

1. Start the ring with a conversation open: every node with `--converse 127.0.0.1:7000`, all started alike. The speed
   options are the node program's own choice (from commit `edb854f`,
   [PERF-277](../../docs/benchmarks/performance-index.md)): none is given here or by this program.
2. On the first node's PC: `python ring_chat.py --model FOLDER --ring 127.0.0.1:7000`
3. Point a program at `http://127.0.0.1:8080/v1`, model `qwen3.6-35b-a3b`, with the PC's key as its key
   (`Authorization: Bearer KEY`; [the key](#the-pcs-key) is made on the first start, and the coding agent's launcher
   sends it by itself).

Where [`qwen-ring-supervisor`](#behind-the-supervisor) forms the ring instead, step 1 is one supervisor on every PC, and
the interface is started the same way on the PC whose supervisor was given `--converse 127.0.0.1:7000`.

Without a ring, with known texts instead of a model: `python fake_ring.py --model FOLDER --listen 127.0.0.1:7000`.

It listens on a loopback address only. From another PC, forward the port through an encrypted tunnel.

| Option | Default | What it does |
|---|---|---|
| `--listen HOST:PORT` | `127.0.0.1:8080` | loopback only |
| `--context N` | 262144 | the longest conversation in tokens (1024 to 262144, the model's own). A limit, not memory taken at the start ([below](#long-conversations)) |
| `--max-tokens N` | none | the longest answer of a request that gives none. Unless given, such an answer ends where the model ends it, at the latest when the context is full ([below](#how-long-an-answer-may-be)); until 2026-12-07 the default was 8,192 |
| `--chunk N` | 16 | tokens asked of the ring at a time; cancelling happens between two |
| `--slots N` | 4 | [requests answered at once](#several-requests-at-once---slots), each with a conversation of its own on the ring (1 to 8; the node's `--conversations` must be at least this). `--slots 1` answers one at a time, as before |
| `--save-instructions` | off | instructions read once are saved on every node's disk and loaded back later (nodes started with `--state-dir`) |
| `--save-talks FOLDER` | off | [whole conversations are kept](#keeping-conversations---save-talks) on the nodes' disks and taken back (nodes started with `--state-dir`) |
| `--save-every N` | 2048 | with `--save-talks`: save after an answer when this many tokens held are in no save (256 to 262144) |
| `--save-slots N` | 4 | with `--save-talks`: the names reused on the nodes' disks (2 to 16) |
| `--key-file FILE` | this account's own (`%LOCALAPPDATA%\mesh-moe\local-key`; elsewhere `~/.local/share/mesh-moe/local-key`) | [the PC's key](#the-pcs-key): callers of this interface must send it, and it is offered first to the ring's conversation port. Made there if there is none |
| `--key-env NAME` | `RING_CHAT_KEY` | if that environment variable is set, callers must send *its* value instead of the PC's key (the ring still gets the PC's) |
| `--no-key` | off | no key at all: any program of this PC may use the interface, and none is offered to the ring. For trials |
| `--sample greedy\|model` | `model` | how the tokens are chosen: drawn as the model card advises, a request's own setting replacing it, or always the likeliest ([below](#how-the-tokens-are-chosen---sample)); on the ring of 16 no cost in speed over 1,024 tokens, about 9 % over long thinkings, no loops in 22 |
| `--no-loop-brake` | off (the brake is on) | a thinking that [goes round in circles](#a-thinking-that-goes-round-in-circles) is left to run, and an answer that does is not stopped: both run to the answer's limit. For trials |
| `--name NAME` | `qwen3.6-35b-a3b` | the model's name in the protocol |

## What it does

- **Reads only what is new.** It keeps the ids the ring holds. A request's history is put in the model's format, with
  the ring's earlier answers as the very ids it wrote (thought included, even if the caller does not send it back), and
  the ring goes back to the last saved point before the first difference. A point is saved after the instructions (the
  system message and tools) and after every answer.
- Earlier thought is kept in the history (`preserve_thinking`). A system message that comes later goes in with the next
  user turn. A special token's text inside a message stays plain text.
- Gives the thought as `reasoning_content`, the answer as `content`, and tool calls as `tool_calls` with arguments typed
  by the tool's declared parameters; streams them (a tool call whole, when it is closed). When for 15 s there is nothing
  to show (a long file being written in a call), the stream gets a comment line: a caller gives up on a silent one, pi
  after 300 s. A prompt is read 1,024 tokens at a time, the instructions included (they were one request until
  2026-12-02), with a comment line after each piece: at the ring's 130 to 150 tokens a second a piece takes under 10 s.
- `enable_thinking: false` (in `chat_template_kwargs` or the request) or `reasoning_effort: "none"` writes no thought.
- **No limit on an answer but the context**, unless the request (`max_tokens`) or `--max-tokens` sets one
  ([below](#how-long-an-answer-may-be)).
- **Closes a thinking that goes round in circles** (one block written three times in a row): the model then answers
  after the words its makers use to stop a thinking. An answer that goes round in circles over at least 1,024 tokens is
  stopped ([below](#a-thinking-that-goes-round-in-circles)).
- **Answers up to `--slots` (4) requests at once**, each with a conversation of its own on the ring
  ([below](#several-requests-at-once---slots)); when all are at work the next waits for one. A caller that leaves stops the
  writing at the next piece (not while a long text is being read, with several slots).
- `usage.prompt_tokens_details.cached_tokens` says how many tokens were already held.
- Refuses requests not addressed to this PC and requests from web pages. The log holds token counts and times, no text.

## What it does not do

- **No penalties:** the tokens are drawn as the model card advises, or with a request's own temperature, top-p, top-k
  and seed ([below](#how-the-tokens-are-chosen---sample); `--sample greedy` ignores them all). Never applied: presence, frequency and repetition
  penalties, `min_p`, `logprobs`. Also ignored: `stop` strings, `response_format`, a required `tool_choice` (`none` is
  obeyed). No images. `n` above 1 is refused.
- It runs no tool and asks no approval: it passes text. What a caller does with a tool call is the caller's business.
- With `--slots 1`, two programs used in turns make the ring read again at each change, and a side request (a session's
  title) can throw out the conversation held. With more slots such a request takes an empty slot, or replaces the one idle
  longest when every slot holds something: it can still throw one out.
- The nodes' saved points accumulate: each copies the linear layers' states (a few MB a node, estimate).
- Without `--save-talks`, a restarted interface starts the ring's conversation again.
- If the ring fails a request (or the connection drops), that request fails and the next one starts from the beginning.
  It is not asked again by the interface, under a supervisor neither.

## Several requests at once (`--slots`)

**Implemented, experimental. Tested for correctness on a stand-in ring, with the real node programs and, since 2026-12-06, with the real supervisor on one PC (`check_supervisor_slots.py`); no speed was measured, and none is claimed.**

**On / off:** `--slots N`, N from 1 to 8; the default is **4**. `--slots 1` is the single conversation of before: one
request at a time, the ring asked exactly as before (never with `turn` or `conversation`). More than 1 needs a node
program that serves the turns of several connections together ([PERF-324](../../docs/benchmarks/performance-index.md))
and at least N conversations held (the node's `--conversations`, 8 unless told, the same on every node); a node that
holds fewer refuses the conversation that does not fit, and that request fails with its words. A node program that does
not serve turns was not tried: use `--slots 1` with it.

**Which conversation a request gets.** Each slot has a connection, a conversation number on the ring, and its own held
ids and saved points. A request goes to the idle slot that gives most of what it asks (the longest beginning the slot
holds in common with the request), if any gives something; else to an idle slot that holds nothing; else to the idle slot
unused longest, whose conversation is then replaced (the ring starts it again; with `--save-talks` it is saved first when
that would lose much); else it waits for a slot, with a comment line `: waiting for the ring` every 2 s in a stream, and a
caller that leaves meanwhile is forgotten. A slot answers one request at a time. Two requests of the same conversation
at the same time go to two slots and each reads what it needs (the second does not reuse the first's); a later request that
continues goes to the slot that gives most.

**What waits for what.** What is written and read goes as the ring's turns, on the slot's own connection, together with
the other slots'. The ring's other requests (a saved point, going back, starting again, a save, a load) work on one
conversation at a time and are done only while no turn is served, so they go through **one connection shared by the
slots**, each preceded by the choice of the conversation (and the connection closed after it, so that the programs of
other PCs can ask the first node too, [below](#behind-the-supervisor)), and only when the ring is had alone: such a request waits for
the turns under way, and the turns that come meanwhile wait for it. Nothing is corrupted by a wrong guess; it costs time.

- A saved point after an answer is taken only if the ring is free at once. Otherwise that answer has none, and a later
  request that changes an earlier message reads again from an earlier point.
- Going back, starting a conversation again, saving and loading make the other slots wait for a moment (their time, and
  that of the turns under way). **What is new in a request**, however long, is read by the first turn of its request,
  beside the others' writing, and is **not cancelled while it is read**; while a text of over 1,024 tokens is being read, what
  waits for the ring alone does not hold the other slots' turns back (a read may take minutes).
- A prompt is not read 1,024 tokens at a time with a comment line after each piece as with `--slots 1`: the line of 15 s of
  silence (above) is what keeps a stream alive. No point is taken after the instructions, so a new conversation with the
  same instructions reads them again; with `--save-instructions` they are read in pieces through the shared connection
  (the others wait for each piece).

**Saves (`--save-talks`), per slot.** The folder and the names (`--save-slots`) are shared by all slots; one save, load or
choice of a name is done at a time. A name holds one conversation; a conversation keeps its latest two saves; and a name
that holds the latest save of a conversation another slot holds is not written over while another name can be had. So
`--save-slots` of twice `--slots` (8 for the default) keeps two saves of each conversation; fewer names still work, the
oldest being written over. A save happens, as before, when no request is coming or waiting (each slot that holds enough in
no save, one after the other), before a slot's conversation is replaced, and when stopped (all slots). After a restart a
slot takes back the save its request begins with, whichever slot wrote it. The administration's save, start again and
delete need every slot idle (else `busy` after 1 s) and sum their numbers.

**Status and the screen.** `GET /ring/status` keeps its fields. `interface.slots` is how many; `slots` lists, for each,
`slot`, `held` (null: not known), `busy` and `idle_s`; `now` is the request that began first and `working` lists all
(each with its `slot`); `waiting` counts the requests waiting for a slot; `context_held` is **the most any one slot holds**
(null: none is known), not the sum; `totals` and `last` count the requests of all. `/ring` shows `now` and
`context_held`, so with several requests it shows the one that began first and the longest conversation.

**Supervisor.** Every slot, and the shared connection, is a connection of the ring. A ring that ends fails the requests under
way with the supervisor's words, and the next request, save or administration action finds the other ring: what every idle
slot believed it held is dropped, and a slot at work is looked at before its next request.

**Not done:** a long text cannot be split into turns (a turn writes at least one token), so it is read in one turn; the
requests are not queued by age or priority; a continuation whose previous request is still being answered goes to another
slot and reads again; the slots must not exceed the node's `--conversations`.

## A thinking that goes round in circles

**Implemented, on by default (`--no-loop-brake` turns it off, for trials). Checked on the tokens the real ring wrote and
on a stand-in ring; not yet run with the real model, so whether the answers that follow are good is not measured.**

With its thinking on and the likeliest token always taken (the ring's only choice), Qwen3.6 sometimes writes one block of
its thinking again and again until the answer's limit: 3 of the 25 thinkings of the coding check did so
([PERF-362](../../docs/benchmarks/performance-index.md)), and the original model given the same text holds the same loops
([PERF-363](../../docs/benchmarks/performance-index.md)). Such an answer has nothing in it but the loop.

- **What is watched:** the thought, token by token as it is written ([loop_brake.py](loop_brake.py)). It is a loop when
  its last tokens are one block written three times in a row: a block of 1 to 2,048 tokens, the three copies together at
  least 64 tokens (shorter repeats, such as a line of `=` or a few spaces, are ordinary text). Since 2026-12-07 the answer
  too (after the thought, or without one; tool calls included), because it has no limit but the context: with a higher
  bar, the three copies together at least 1,024 tokens, since an answer may repeat on purpose (rows of a table, lines of a
  file).
- **What is done with a thought:** after the piece being written (`--chunk`, 16 tokens), the interface gives the ring the
  words with which the model's makers stop a thinking ("Considering the limited time by the user, I have to give the
  solution based on the thinking directly now.", the [Qwen3 technical report](https://arxiv.org/abs/2505.09388), section
  4.3) and the end of the thought, and the model writes its answer after them. Once a request. The words are part of the
  thought the caller gets (`reasoning_content`, streamed as the rest) and of the history the ring holds; they count among
  the answer's tokens (`completion_tokens`, `max_tokens`). If the answer's limit leaves no room for them and a token more,
  nothing is done.
- **What is done with an answer:** the writing stops after the piece being written, as at a limit: `finish_reason`
  `"length"`, the answer as written kept in the history (a next turn reads only what is new). Nothing is added to it.
- **What it costs:** 3 to 4 microseconds of Python a token watched (one laptop, three readings over 227,834 and 229,482
  recorded tokens); the words and the end of the thought (25 tokens) are read by the ring like any addition. No speed of
  the ring changes.
- **Seen:** `GET /ring/status` counts the thinkings closed (`totals.loops_closed`) and the answers stopped
  (`totals.loops_cut`), and says whether the brake is on (`interface.loop_brake`); the log line of the request says the
  block's length (numbers, no text); `/ring` in pi shows both counts when one is not zero.
- **Checked:** over the recorded answers of the coding check ([check_loop_brake.py](../../docs/benchmarks/qwen36-coding/check_loop_brake.py),
  [record](../../docs/benchmarks/qwen36-coding/loop-brake-check.json)) it fires on the three exact loops of the thought, at
  the third copy of each block (t35: 73 tokens, after 4,595 tokens of thought; t06: 116, after 7,982; t26: 374, after
  6,177), and on none of the other 22 thinkings nor any of the 44 answers with code (40 without thinking, 4 after a
  finished thought), not even with the thought's lower bar. The thinkings that did not loop never had more than 2.05
  copies of a block over 32 tokens or more. t22, which rewrites the same functions with small changes, is no exact loop:
  the brake does not see it. 10 tests on the stand-in ring (its `[[loop]]` and `[[answer loop]]`): the rule alone (three
  copies, short repeats, a block longer than looked for, once found); a looping thought closed and answered, plain and
  streamed, the next turn reading only what is new, the count; `--no-loop-brake`, thought and answer; a short repeat in an
  answer left alone; no room under `max_tokens`; with 4 slots beside another request, and off; an answer that loops
  stopped, with and without a thought, and continued.
- **Not known:** whether the model answers well after such a stop. The makers measured it on their models (Qwen3, section
  4.3), not on Qwen3.6 and not after a loop; a ring with the real model was not run with the brake. No real answer was
  seen to loop, so the answer's bar was tried on the stand-in only.

## How long an answer may be

An answer has **no limit but the context**: it ends where the model ends it (its end of turn, or a tool call), at the
latest when the conversation fills `--context` (262,144 tokens by default), where it is cut with `finish_reason`
`"length"`. A request may ask for less (`max_tokens` or `max_completion_tokens`), and `--max-tokens N` sets a limit for
the requests that ask none; a request that asks more than the room left gets the room left. Until 2026-12-07 the
interface's default was 8,192, a limit of its own (the model and the ring have none but the context): a thinking of the
coding check that had not finished by then was cut there ([PERF-362](../../docs/benchmarks/performance-index.md)). What
keeps a looping answer from filling the context is [the loop brake](#a-thinking-that-goes-round-in-circles). Tested on the
stand-in: an answer of over 11,000 tokens with no limit asked, and one cut at the end of a 4,000-token context.

## How the tokens are chosen (`--sample`)

**On by default since 2026-12-07, once its cost was measured on the ring of 16: none in speed over the first 1,024
tokens ([PERF-365](../../docs/benchmarks/performance-index.md)), about 9 % over long thinkings, and none of 22 long
thinkings ended in a loop, against 3 greedy ([PERF-366](../../docs/benchmarks/performance-index.md)); whether its answers
pass more coding tasks is not measured.**

- **`--sample model`** (the default): the tokens are drawn as the model card of Qwen3.6-35B-A3B advises ("Best Practices"): with
  thinking, its setting for precise coding tasks, **temperature 0.6, top-p 0.95, top-k 20**; without thinking,
  **temperature 0.7, top-p 0.8, top-k 20**. A request's own `temperature` (0 to 2), `top_p` (above 0, at most 1), `top_k`
  and `seed` (a whole number, taken modulo 2^64) replace them; `temperature: 0` or `top_k: 1` takes the likeliest token;
  `top_k` of 0 or less (no top-k), or above 64, is 64, the most the node draws from. Anything else is refused with 400
  before the ring is asked. A request that names no seed gets a new random one, so the same request may be answered
  differently.
- **`--sample greedy`**: the ring takes the likeliest token, whatever a request asks (the way before 2026-12-07; for
  trials and comparisons).
- **Not applied:** the card's presence penalty (1.5 for thinking on general tasks and for no thinking; 0 for precise
  coding, the setting used with thinking). The card's thinking setting for general tasks (temperature 1.0, as the
  checkpoint's `generation_config.json`) goes with that penalty, so it is not the one taken.
- **How:** the request carries `"sample": {"temperature", "top_k", "top_p", "seed"}` to the node program (its `append` and
  `turn`). Each node finds the best of its share of the vocabulary, the ring gathers the overall best (as many as
  `top_k`), and every node draws the same token from them: temperature, then top-k, then top-p, then a number made from
  the seed and the token's position. A token is therefore a function of the model's probabilities at its position, the
  seed and the position: the drafts the ring verifies give **the very text it writes without them**, in any pieces
  (`--chunk`), beside other requests (`--slots`), after going back, on every node.
- **What it costs:** nothing measurable in speed over the first 1,024 tokens; about 9 % over long thinkings. On the ring
  of 16 (emulated 1 Gbit/s, drafts on), 20 coding tasks with thinking, each written greedy and drawn one after the other,
  1,024 tokens each: **56.6 tokens a second greedy, 56.5 drawn**; drawn against greedy within each task a median of
  1.002 (0.91 to 1.16), slower in 10 of 20; the drafts taken 76.1 and 76.0 in 100
  ([PERF-365](../../docs/benchmarks/performance-index.md)). A draft is taken only when the draw falls on it, so drawing
  loses some right drafts (about 7 in 100 estimated, PERF-364), but it also takes some that are not the likeliest token,
  which greedy never does (a hypothesis for why the two balance, not measured). Over thinkings of up to 8,192 tokens (22
  coding tasks, the cloud network, drawn in one launch against PERF-362's greedy answers in another): **51.5 tokens a
  second drawn, 56.4 greedy**, each task's drawn/greedy a median of 0.911; a round took the same time but wrote fewer
  tokens, with fewer drafts read and fewer tokens from copies ([PERF-366](../../docs/benchmarks/performance-index.md));
  that drawn text repeats itself less is a hypothesis. The log line of a request says the setting (no seed, no text).
- **Needs:** a node program from 2026-12-07 on; an older one refuses a request with `"sample"`.
- **Tested** on the stand-in ring (7 tests: `--sample greedy` ignores a request's setting; the card's settings with and
  without thinking; a request's own; one seed for all the pieces of an answer and a new one for each request; the values
  refused; the stand-in refusing what the node refuses; the setting carried by each turn with 2 slots; `ring_chat.py` run
  as a program, drawing by default and not with `--sample greedy`) and on the real node program ([`check_real_ring.py`](check_real_ring.py), random weights with
  the whole vocabulary: 46 of 46 checks on 2 nodes and on 4 with `--radix 2`; its 8 on drawing: drawn tokens differ from
  the likeliest, the same seed draws the same and another seed other tokens, 8 + 8 + 16 at a time draw the 32 of once,
  the same draw after going back, a request that does not draw takes the likeliest again, `top_k` 65 refused, an answer
  drawn 5 tokens at a time through the interface is the draw of reading everything); on the real model, the ring of 16:
  the 16 nodes agree on every drawn token, and the drawn answers leave the greedy ones at their 1st to 73rd token
  (PERF-365); over long thinkings none of 22 drawn ended in a loop, against 3 of the same 22 greedy, and the thinking
  ended within 8,192 tokens in 2, against 3 (PERF-366; the loop brake still watches). **Not known:** whether drawn
  answers pass more coding tasks (the 2 drawn answers that ended pass; greedy's code not run), answers without thinking on the ring.

## Long conversations

By default a conversation may reach 262,144 tokens, the model's own length and the node program's. The longest prompt
taken leaves room for one token of answer, one under the node program's limit; a longer one is refused as
`context_length_exceeded`.

- **Memory on the nodes** grows with the conversation held, not with the limit. With the node program's defaults the
  attention's cache at 262,144 tokens is about 213 MB a node on 16 nodes, where the ring splits it, and about 1.4 GB
  where it cannot (fewer than 4 nodes); `--cache f32` takes four times as much
  ([PERF-273](../../docs/benchmarks/performance-index.md)).
- **Time:** reading 262,144 tokens from nothing is about 68 minutes (derived from one laptop's attention, PERF-273). At
  the 130 to 150 tokens a second the ring of 16 read 4,000 to 16,000 tokens
  ([PERF-298](../../docs/benchmarks/performance-index.md)) it would be 29 to 33 minutes if that speed held, and it does
  not hold (the attention over the held positions grows: next point). **The ring at that length is not measured.**
- **This program's own work** on a request of 259,000 tokens (250 messages, 1 million characters): about 1.3 s before
  the ring is asked, against 0.5 s at 65,000 (one i7-1355U laptop, median of five).
- **Tried on the node program** (`check_long_context.py`; node program of commit `f45b121`, started with its own
  defaults; 4 processes on one Windows laptop with a small random checkpoint, so its speeds are **not the real model's**;
  [raw numbers](../../docs/benchmarks/ring-chat-long-context-4-nodes.json)). All 9 checks pass:
  - A first request of **259,000 tokens** was read and answered (32 tokens) in 1,532 s (1,480 s in an earlier run). The
    reading slowed as the conversation grew: 408 tokens a second over the first quarter, 102 over the last (the attention
    over every held position; the stand-in has one full-attention layer). Each node's memory went from 145 MB to 173-177 MB.
  - The next request read only its 17 new tokens: 0.7 s, first token after 0.2 s, then 58 tokens a second at that length.
  - A request 400 tokens short of the context was read and answered in full. **A request of 262,142 tokens (the longest the
    interface takes) was read and got one token, and the node allowed it.** One token longer is refused by the interface
    (`context_length_exceeded`), and the node itself refuses an addition or a read past 262,144 positions.
  - Going back to the saved point 2,663 tokens behind (at 261,744 tokens) read those tokens in 26 s and wrote the same 32
    tokens as before (the same cuts are read again, so rounding does not come into it).
  - **Not tried at that length:** the real model, a network, `--save-talks`, 8 nodes or more.
- **pi itself on the node program** (`check_pi_long.py`, the same program, PC and stand-in;
  [raw numbers](../../docs/benchmarks/ring-chat-pi-summary-4-nodes.json)): 15 messages of about 15,700 tokens each, every
  request finding all the earlier ones held, from 12 s at 17,000 tokens to 212 s at 253,000; then pi asked for its
  summary, **a request of 204,212 tokens read from nothing in 1,138 s (19 minutes)**, and pi stayed connected. The random
  model writes until the answer's limit, so pi counts the summary as failed: **a summary that succeeds at that length has
  not been tried on the node program** (it has on the stand-in ring). One complete run, other work on the PC not
  controlled; an earlier run, made beside a second ring on the same PC, lost both rings during the summary, cause not
  found.

## Keeping conversations (`--save-talks`)

Off unless asked. Without it a restart of the interface or of the ring, or another conversation in between, means
reading everything again: at 262,144 tokens about 68 minutes (derived,
[PERF-273](../../docs/benchmarks/performance-index.md)).

**On:** start every node with `--state-dir DIR`, then `ring_chat.py ... --save-talks FOLDER`. `FOLDER` is on the first
node's PC (it can be that node's `DIR`) and serves one `ring_chat.py` at a time. **Off:** leave the option out.
**Stop with Ctrl+C (or Ctrl+Break), before the ring**, so that the last of the conversation is saved.

**The node program must be from commit `acfb55d` or later**
([PERF-274](../../docs/benchmarks/performance-index.md)). It puts a new file in place of a name only when every node has
written its own, loads only files of one saving, and waits for a slow disk. Earlier ones could load a mix of two
savings and then write wrong tokens with no error, or lose the ring over a slow disk. Files saved by them are refused
(instructions kept with `--save-instructions` are then read and saved again).

**What is kept where.** Every node writes what it holds of the conversation to its own disk (the ring's
`{"save": name}`). `FOLDER` keeps what the nodes' files do not give back: the ids held, and the ids of the ring's
answers, thought included (about 2 MB a save at 262,144 tokens).

**When it saves:**

- after an answer, if no request is waiting and `--save-every` tokens held are in no save (with `--slots`, in each slot that
  does, one after the other; [below](#several-requests-at-once---slots)). 2048 tokens are about 16 s
  of reading at the speed measured (125 tokens a second at an emulated 1 Gbit/s, short context), so that is about what
  an unclean stop can cost; a save is shorter on most disks (below). A request that comes while it saves waits for it;
- when it is stopped, if 256 tokens or more are in no save. An answer being written ends at its next piece; of a long
  prompt being read, what was read is saved;
- before a request would make the ring drop 256 tokens or more that no save has: another conversation, or a change
  far back.

**When it takes one back:** before a request, the longest save the request begins with, if it gives 256 tokens or
more than the ring holds: after a restart, after a request that failed, or when a conversation returns.

**Names and disk.** `--save-slots` names (4) are used again and again; nothing is deleted. A conversation keeps its
latest two saves, so that one cut short leaves the one before; then empty names are used, then the one least recently
used. So about two other conversations stay beside the one in use. Each name holds at most one conversation, on every
node about as large as its caches in memory: at 262,144 tokens, with the node program's defaults, 213 MB on 16 nodes
and 1.4 GB where the ring cannot split the attention, **so four names take about 0.9 or 5.5 GB on every node** (with
`--cache f32`: 839 MB to about 5.4 GB a name, up to about 22 GB for four); a shorter conversation takes proportionally
less. While a name is written, a node holds its earlier file too: leave room for one more.

**Time of a save** at 262,144 tokens, one node's attention caches on one laptop's two disks
([PERF-273](../../docs/benchmarks/performance-index.md)): 1 to 8 s with the attention split, 15 to 23 s with it whole
and the 8-bit cache; one flush took 35 s. A load took 0.4 to 9 s. The ring's disks are **not measured**.

**A node that stops during a save or a load** is noticed only up to 600 s later, since the nodes wait that long for a
slow disk; requests wait too. The interface itself waits 18 minutes for the answer to a save or a load.

**What stays uncovered:**

- Only the END of a save can be used (saved points are not written). An earlier message edited, or an answer asked
  again, before that end reads everything again, unless an older save ends before the change.
- Nothing is saved while a prompt is read or an answer written. If the interface or a node ends then, what came after
  the last save is read again: all of a long first prompt.
- A stop that is not clean (window closed, process killed, PC off) or the ring stopped first: only up to the last save.
  Answers written after it are then read from what the caller sends back, without the ring's thought unless it sends
  it.
- Saves made with other node settings (integer parts, `--radix`, cache kind, node files, number of nodes) or with
  another model or chat template are not used. The wire the ring chooses does not matter; saves of node programs from
  before `edb854f` are refused.
- A caller whose history begins differently reads everything: for pi, another working folder or changed instruction
  files (`AGENTS.md`, `CLAUDE.md`). A pi session resumed in the same folder (`--continue`) begins the same.
- After a take-back there is no saved point after the instructions: a new conversation with the same instructions reads
  them again (unless `--save-instructions`).
- A save that fails costs the name it was meant for: the interface marks it unusable before asking, because after an
  answer that is lost it could not tell what the name holds. The nodes' files may still be whole.

## Behind the supervisor

`qwen-ring-supervisor` ([its entry](../../docs/optional-features.md), experimental) forms the ring by itself and forms it
again when a PC goes or comes. **Nothing is set here:** the interface finds out what answers at `--ring` with one line
asked on a second connection (`{"supervisor": "status", "turn": -1}`): a supervisor answers it with what it knows, a
first node alone refuses it.

- **A ring that ends or is replaced has read nothing.** Before every request, save and administration action the
  interface looks whether its connection is still open and the ring's number the same; if not, it forgets what it held,
  and the request is read from the beginning (or [takes a save back](#keeping-conversations---save-talks)). A ring
  replaced while nothing was asked fails no request; it is counted among the failures, with its reason.
- **A ring lost with a request unanswered:** that request fails with the supervisor's words, and nothing of the
  conversation is believed held, also when what was lost was a save. The next request waits for the next ring.
- **While no ring stands** a request waits in the supervisor: while one is coming (being formed, or the files for one
  being copied; an hour at most), else 120 s, and is then told there is none, with the reason
  ([PERF-353](../../docs/benchmarks/performance-index.md)). A streamed answer gets a comment line each time 15 s pass
  with nothing from the ring, here and with a first node alone; the interface itself gives a silent ring 62 minutes, a
  first node alone too (18 until 2026-12-06): a first node that froze without closing the connection would be given up
  only then.
- **Saves** need `--state-dir` on the nodes: give the supervisor `-- --state-dir FOLDER`. A ring of another size does
  not take them back (the request is then read).
- **From any PC of the ring, or one that only asks** (roadmap R4; stand-in tests and the real supervisor's own tests,
  not yet a real ring on several PCs). The first node need not be on this PC: a supervisor that says `"forwards": true`
  in its status passes the interface's requests, **encrypted and authenticated with the ring's secret**, to the
  supervisor of the first node's PC, which gives them to the node (the PC's own key is offered there, never sent over the
  network; [what it costs and what it does not hide](../../docs/optional-features.md#a-pc-that-only-asks-and-asking-from-any-pc-2026-12-09-roadmap-r4)).
  The cost of the extra hop is **not measured**. `/ring` then shows the ring as ready, not "the first node is on another PC".
- **Conversation numbers of this PC.** The first node holds the conversations of every PC's programs. A supervisor gives
  each PC a block of 8 numbers (`"conversations": {"first": n, "count": 8}` in its status; kept across restarts); slot k
  asks with `n + k`, so two PCs never share one. A supervisor-started node holds 64 conversations (`--conversations 64`):
  **at most 8 PCs' blocks fit; a ninth PC's request is refused by the node** with "no more conversations: close one
  first", until the ring is formed again (nothing closes a conversation of a PC that stopped asking). If two PCs are
  found to have the same block, the one with the larger id takes another: **what that PC's slots held is lost** (read
  again; counted among the failures as "other numbers on the ring"). A first node alone, or a supervisor of before, gives
  no numbers: 0 on, as before.
- **The connection of the other requests is closed after each.** The ring's requests that work on one conversation (a
  saved point, going back, starting again, a save, a load) are one connection's at a time, from the first until it
  closes; the interface's shared connection (`slots.py`, `Control`) therefore closes after each, so the programs of
  other PCs can ask too. It does not count among "connections made again". **`--slots 1` holds the node alone for as long as the interface
  runs** (its single connection is never closed): with other PCs asking, use `--slots` 2 or more. With one slot the
  interface puts its own conversation to work first on every connection (the node's conversation at work is global).
- **While the files a ring needs are copied**, `/ring` says the ring is being formed, with the supervisor's reason
  (which PC is receiving which file, and how far). It does not yet show the copies PC by PC. **When files that a ring
  needs are on no PC that is on**, a request is refused, naming the files and the PCs that hold them.

## pi, a coding agent on it

[pi](https://github.com/earendil-works/pi) (1.7.0, MIT) is a terminal coding agent. It is not part of this repository:
`pi/package.json` and `pi/package-lock.json` pin it. It needs Node.js 22.19 or newer and about 120 MB.

Install once: copy those two files into an empty folder `PI_FOLDER`, and there run `npm ci --ignore-scripts`.

Run, with `ring_chat.py` running, **from the folder the agent should work in**:

```
python PATH/TO/ring-chat/pi/run_pi.py --pi PI_FOLDER
```

`run_pi.py` starts pi offline (without that it downloads two other programs and asks for newer versions), with four tools
(`read`, `bash`, `edit`, `write`), no MCP, skills or other extensions, nothing taken from the working folder but its
instruction files (`AGENTS.md`, `CLAUDE.md`), no other model's key in its environment, and its settings and sessions
under `PI_FOLDER/agent`.

**The approval gate (`pi/approve.ts`).** pi by itself asks nothing before it runs a command. With the gate, every
command, new file and change is shown whole and waits for a yes, with **No** preselected; so does reading a file outside
the working folder. Control and text-direction characters are shown by their numbers. Where there is nobody to ask
(`-p`), it refuses. Reading inside the working folder asks nothing.

**What the gate is not:** no isolation. An approved command runs with all of your permissions. What you type yourself
after `!` is not asked. Any file inside the folder, secrets included, can be read by the model unasked. pi's sessions,
with code and command output, are kept on disk under `PI_FOLDER/agent/sessions`.

**Speed to expect** (derived from the ring's measured speeds, never measured through pi):

- The first request was 1,515 tokens in the trial, without project instruction files: about 12 s of reading at 1 Gbit/s.
- Later steps read only what is new: in the trial 18 to 25 tokens a step, the (very short) tool result included.
- A tool's result can be up to 50 KB (about 12,000 tokens): over a minute and a half of reading.
- pi starts with thought on (`medium`); `Shift+Tab` changes it, and `off` writes no thought, which is faster.
- When the context nears its end (pi: above 245,760 tokens of 262,144, `--context`) pi asks for a summary of the older
  messages, **a new request read from nothing**. pi cuts tool results there to 2,000 characters but keeps messages whole:
  in a test made of file reads the request was 8,724 tokens, in one made of long messages **204,212 tokens**, which is
  23 minutes or more at the ring's 130 to 150 tokens a second (derived; the ring at that length is not measured).
- pi does not send back an answer that is only thought (one cut before its end): the next request then reads again from
  the last point it can use.

## Installing the coding agent on a PC in one step (`agent/`)

For a Windows 11 PC that should only **ask** the ring (a *guest*: it holds no node files and takes no place until it is told
to join, from the agent's `/ring`, key `e`). **Experimental: the installer was run in a trial folder of one PC, with the
task and the firewall left out; never on a second PC, and never with a real ring.** What was run and what was not: [optional features](../../docs/optional-features.md#the-coding-agent-installed-in-one-step-2026-12-09-roadmap-r4r8).

**Build the bundle** (on any Windows PC with the repository, once per version; nothing is fetched when it is installed):

```
cargo build --release -p mesh-peer --features real-model --example qwen-ring-supervisor --example qwen-ring-node --example qwen-ring-setup
python agent/build_bundle.py --out OUT --programs target/release/examples --pi-home PI_FOLDER --model MODEL_FOLDER --node "C:\Program Files\nodejs\node.exe"
```

It makes `OUT/mesh-moe-agent` (about 265 MB, 16,000 files, most of them pi's; `--zip` also makes a `.zip`): the three
programs, a Python that embeds (3.13.17) with `tokenizers`, `jinja2` and `markupsafe`, a `node.exe` (22.23.5), pi and its
packages, this folder's sources and the model's `tokenizer.json` and `chat_template.jinja`. What comes from outside the
repository is pinned in [`agent/inputs.json`](agent/inputs.json) (the wheels by SHA-256, Python by the SHA-256 of its
first download **and** its Authenticode signature, Node by its signature and version, pi by its lock file) and the
builder refuses anything else. `MANIFEST.sha256` lists every file's SHA-256; `THIRD-PARTY.txt` lists the components and
their licenses.

**Install** (on the PC, from the bundle's folder, as the user: no administrator for everything but the firewall):

```
install.cmd [PATH\join-ring.json]
```

The join file is `qwen-ring-setup new-ring`'s (it holds the ring's secret: carry it by a USB stick, **not inside the bundle**,
and delete it after; `-DeleteJoinFile` does). A PC that already has a ring's configuration keeps it and needs none. In this
order: checks the PC (64-bit, 1.5 GB free) and every file of the bundle against the manifest (finds a damaged copy, **not** a
person who changes the folder and its list together); copies it to `%LOCALAPPDATA%\mesh-moe\agent` (**a re-install replaces
the programs and keeps pi's settings and sessions**); takes the secret (`qwen-ring-setup join FILE --guest`); registers the
Task Scheduler task that starts the supervisor at this user's logon (`qwen-ring-setup install --apply --user-steps`); asks
for **Windows' confirmation (UAC)** to open the firewall for the local network (`--admin-steps --home`: the rules name the
installed programs; if it is refused the PC cannot hear the ring and the installer says so, with the command to run from
an administrator's PowerShell); makes "Qwen Agent" in the Start menu. Options: `-NoTask`, `-NoFirewall`, `-NoShortcut`,
`-SkipCheck`, `-Replace`, `-DeleteJoinFile`.

**Use:** "Qwen Agent" in the Start menu, or `agent.ps1 [-Folder DIR]`: it starts the supervisor's task if it is not
running, the interface (`ring_chat.py`, hidden, 127.0.0.1:8080, a log in `%LOCALAPPDATA%\mesh-moe\logs`) if it is not
listening, and `pi/run_pi.py` in the folder given (default: where it was started). The interface is **left running** when the
agent ends (`agent.ps1 -Stop` stops it). **Remove:** `uninstall.ps1` (the task, the firewall rules after a UAC
confirmation, the link, the folder with **pi's sessions in it**; `-Everything` also the secret, the configuration, the PC's
key and the logs; the node files a PC received are never touched).

**Limits.** The firewall rules and the elevated step name programs **in the user's own folder**: whoever can write there can
replace a program the rules let through, and the UAC confirmation shows `powershell.exe`, not the program it runs. A bundle
with the programs in `Program Files` would not have this; it is not built. The bundle holds no signature of its own (the
manifest is not signed). Windows 11 only was considered; no installer for Linux or macOS. The first install on a PC with a
different ring's configuration (`-Replace`) is the user's call.

## The administration screen (`/ring`)

In pi started by `pi/run_pi.py`, type `/ring`. A second screen shows how the ring is doing and refreshes every second;
`Esc` or `q` closes it. Its words are English. It needs nothing set, and nothing runs for it while it is closed. It
talks only to `ring_chat.py` on this PC.

**What it shows**, all of it counted by the interface since it started (the nodes are not asked for measures):

- whether the ring answers, asked beside the conversation at most every 2 s (the line of
  [above](#behind-the-supervisor)). A first node alone is asked only while the interface asks nothing else of the ring;
  else "at work", with how long ago the ring last said something. **"Answers" means the first node answers.** With a node
  program older than the one that takes turns (PERF-324) the line is not answered beside the interface's own connection,
  and the screen says the ring is silent;
- **under a supervisor**, asked also during a request: whether a ring stands, is being formed, is not there, or has its
  first node on another PC, with its number and size; each PC it knows with name, address, place in the ring, its node's
  state, the files it holds and lacks, and how long it has not been heard; the PC that decides; the file being copied to
  this PC. With more than 6 PCs, those that are as they should be share a line. "Stands" is the supervisor's word;
- the request at work (reading: new tokens read of how many, speed; writing: tokens written of at most how many, speed,
  time to the first token; with `--slots`, the one that began first), the requests waiting, and a save, load or deletion
  under way;
- the tokens the ring holds of the longest conversation (with `--slots`, the most any one slot holds);
- the last request, and the last 20 together (tokens a second weighted over them, the middle time to the first token;
  a speed only from 256 tokens read or 8 written); the totals of requests and of tokens read, reused and written. The
  speeds are the interface's: a reading speed includes the network and the making of the first token;
- the saved conversations (`--save-talks`): how many can be used, their tokens, age and size on the first node;
- the failures counted, the last ones in the ring's own words, and how many times the connection to the ring was made
  again.

**It shows no text of any conversation.** Under a supervisor it shows, of every node of the ring, what the node says of
itself every 5 seconds (roadmap R4.2): the memory its program holds in RAM, the messages its links sent and those sent
again, and the drafts the model read and took ([what it says and what it does not](../../docs/optional-features.md#what-a-node-says-of-itself-memory-messages-sent-again-drafts-2026-12-06-roadmap-r42)):
on each PC's line (memory, messages sent again of those sent) and, in the lines under the PCs, the ring's: the least and
most memory (and on which PC), the messages sent again in all and the PC with most of them, the drafts. A node that has
not spoken yet is said to have not. Without a supervisor it shows nothing of the single PCs (a node program started by
hand does not tell these; the screen says so).

**What can be done**, only while pi's agent is idle and the ring answers (stands) with nothing under way; each is asked first,
with **No** preselected:

| Key | Action | What it does |
|---|---|---|
| `r` | start the conversation again | the ring forgets what it holds (in every slot): the next request reads from the beginning, or takes a save back. Saves stay |
| `s` | save now (`--save-talks`) | as an automatic save; requests wait for it. The text stays on the disks, not encrypted |
| `c` | delete the saves (`--save-talks`) | on every node of this ring the file of each saved name is written over with an empty conversation, then this PC's list of the names is removed; the ring forgets what it holds. **Left behind:** the empty files; files written by a ring of another shape (another number of nodes); under a supervisor, the files on PCs that are not in the ring and those a PC wrote at another place; instructions saved with `--save-instructions`; pi's own sessions; whatever the disk keeps of a file replaced |
| `e` | join the ring / leave it | **under a supervisor that says what this PC is** (not a first node alone), at any time the agent is idle. Join: this PC is dealt its files (about 11 GB, refused with the supervisor's words if the disk has less free) and takes a place in the next ring; it asks as before meanwhile. Leave: this PC only asks from now on: **its node stops at once**, the other PCs form another ring without it, and the requests under way, other PCs' too, fail and read again. Kept in the supervisor's configuration for its next start; the files stay on the disk |

Starting or stopping the ring and choosing its PCs and files are not there beyond that: no program takes such orders today (a
supervisor decides these by itself; [roadmap](../../docs/roadmap-qwen-product.md#r4-coding-agent-and-api) 4.3).

If the agent asks for an approval while the screen is open, the screen closes so that the question is in front. Where pi
has no terminal (`--mode rpc`) the same sheet comes as a message and the actions as a list.

**Under it**, two requests of the interface, with the protections of the chat requests (loopback, no web page, the
PC's key), for other programs on this PC too:

- `GET /ring/status`: `interface` (model, context, whether it saves), `ring` (`state`: `ready`, `busy`, `silent` or
  `gone`, under a supervisor also `forming`, `none` or `elsewhere`; the milliseconds of the answer; why not ready;
  reconnections), `supervisor` (its status as it said it, null without one; each PC of its `pcs` has `stats`:
  `memory_mb`, `links_sent`, `links_resent`, `drafts`, `drafts_taken`, null while its node has not said them), `context_held` (null: not known; with
  `--slots`, the most any one slot holds), `now` (the oldest request at work), `working` (every request at work, each with its `slot`), `slots` (what
  each conversation holds), `disk`, `waiting`, `last`, `recent`, `totals`, `faults`, `last_save`, `saves`;
- `POST /ring/admin` with `{"action": "restart" | "save" | "delete_saves" | "join" | "leave"}`: `{"ok": true, ...}`, or `ok` false with
  `why` (`unknown`, `no_saves`, `busy`, `nothing`, `not_saved`, `ring`; for `join` and `leave` also `no_supervisor` and
  `refused`, with the supervisor's `words`). `join` and `leave` answer `guest` (this PC only asks now), `changed` and `kept`
  (written in the supervisor's configuration). It does not ask again: the question is the
  screen's. **Any program of this account that may send chat requests may send these**, deletion and leaving the ring included.

## Privacy

The nodes keep the conversation in memory until it is replaced. With `--save-instructions` the instructions, readable as
their text, are written in every node's `--state-dir`. With `--save-talks` **whole conversations, code and command
output included, are written on every node's disk and (as token ids, readable with the tokenizer) in `FOLDER`**, and
stay until overwritten or [deleted](#the-administration-screen-ring): by hand, delete `FOLDER` and the `talk-*` files
of every `--state-dir`. Neither is encrypted.

Between PCs, start every node with the same `--secret-file`: since 2026-12-05
([roadmap R1](../../docs/roadmap-qwen-product.md#r1-security)) every link has keys of its own at every start, and a
node without a secret starts only on this PC's own addresses.

### The PC's key

Since 2026-12-06 ([roadmap R1](../../docs/roadmap-qwen-product.md#r1-security)) the ports of this PC that take requests
want a key, so that another account's program, or one that only knows a port number, gets nothing. It is one key a
user's account: 64 hexadecimal digits in a file only that account reads (Windows: its own folder
`%LOCALAPPDATA%\mesh-moe\local-key`; elsewhere `~/.local/share/mesh-moe/local-key`, mode 0600), made by whichever of our
programs starts first and read by the others. It is not the ring's secret and never leaves the PC.

- **This interface** asks callers for it (`Authorization: Bearer KEY`; a call without it gets 401 and the ring is not
  asked), and offers it as the first line of every connection to the ring's conversation port, `{"key": "..."}`, which
  nothing answers. The coding agent's launcher (`pi/run_pi.py`) reads the file and passes it to pi, so nobody types it.
  `RING_CHAT_KEY` still names another key for the callers of the interface, and `--no-key` turns the whole thing off.
- **A supervisor** (`qwen-ring-supervisor`) makes the key if there is none, takes no line from a program that does not
  offer it first (its own `{"supervisor":"status"}` included), and offers it to node 0 of its ring. `--no-local-key`:
  none, as before. `--local-key-file FILE`: another file.
- **A node started alone** (`--converse ADDRESS`) takes no key unless given `--converse-key-file FILE`; it leaves out a
  login it did not ask for, so that an interface with a key still works with it.
- A port that has the key says, as the first and last line to a connection that did not offer it, `{"error": "this port
  takes the PC's key first: ..."}` and closes; it does the same for a wrong key, and a web page's request is refused
  as before.

**What it does not do:** keep out a program of the same account (it can read the file, as it can read the files of the
account's other programs), or protect a connection from another PC: the key is for loopback. Using this interface from
another PC, with several people and each with a key of their own, needs encryption on the wire and a key a user, and
**is still open**. The key is read from the file when a program starts: a key replaced while they run is not noticed
(delete the file and start them again).

Under a supervisor, `GET /ring/status` and `/ring` give the PCs' names and addresses to whoever may ask the interface,
and a failure's words in the interface's log may name a PC.

## Tested (2026-11-29 to 12-07, one Windows PC)

- `python -m unittest test_ring_chat` with `RING_CHAT_MODEL` set to the folder: 131 tests (125 before the conversation numbers
  of a PC and `join`/`leave` of 2026-12-09, [below](#behind-the-supervisor); 75 before `--slots`, 106 before
  [the loop brake](#a-thinking-that-goes-round-in-circles), whose 10 are listed there, 115 before an answer had
  [no default limit](#how-long-an-answer-may-be), whose 2 are said there, 118 before [`--sample`](#how-the-tokens-are-chosen---sample),
  whose 7 are said there), over real
  connections against the stand-in ring; the prompt's ids equal `transformers`' on four conversations. 16 of them are of
  `--save-talks`, one running `ring_chat.py` itself, stopping it and starting it again. The stand-in refuses past a
  number of positions as the node program does, and one test fills it to the last one. 14 are of what the
  administration says and does, and 8 of a stand-in supervisor: its state and PCs, a ring replaced while nothing was
  asked (told by the closed connection, or by the ring's number alone), lost while it writes, saves or takes a save
  back, being formed (the stream kept alive), and not there.
  10 are of [the PC's key](#the-pcs-key): its file made once (also by 8 programs at once), a stand-in ring that takes only a
  link that offers it (and refuses the rest with words that arrive), one that has none and leaves a login out, a
  supervisor's status and the interface's own look at the ring with the key (without it the ring showed as gone), and
  `ring_chat.py` run with the key of the PC, with a key of the caller's own, with none and with a file that is no key.
- **`--slots`** (2026-12-06; 31 of those tests, on the stand-in ring, which serves the turns of several connections together
  and keeps the node program's rule for its other requests): 2 and 4 requests with conversations of their own served
  together, each reusing its own on the next request (only what is new read); two requests of the same conversation at
  once not spoiling each other; the conversation idle longest replaced, and a request waiting for a slot when all are at work
  (with the waiting line) and forgotten if its caller leaves; a caller that leaves not disturbing another; a ring that ends
  failing what was under way with the next requests answered, and a ring replaced unseen forgotten by every slot; going back,
  starting again and the administration's actions; saves of several slots in names of their own (one not written over the
  latest of another conversation, two at once taking two names, one beside another conversation's writing holding the right
  conversation, and each taken back after a restart); `ring_chat.py` run with `--slots 3` (three answered together) and `--slots 1`
  (it never asks for a turn), and `--slots 0`, `9` and `-1` refused; `--slots 1` asking the ring exactly what a plain
  conversation asks. `test_pi` 16 of 16 pass; `check_real_ring.py` (it does not use `--slots`) 38 of 38 on 2 nodes.
- **`--slots` on the real node program** (a scratch script, not kept in the repository; 2 nodes, the random checkpoint, 4
  slots): 2 and then 4 requests asked together through the HTTP interface said what each says alone, and so did two requests
  of one conversation at once; the next request of each reused its own conversation and said what a plain conversation that
  goes on says. Against reading everything from the start those next requests differed in 5 of 6 cases, and the plain
  conversation that goes on differs from it in the same 5: probably the ring's rounding of texts read in other cuts, the
  caveat of the bullet below (there on 4 and 8 nodes, here on 2; the cause was not isolated; random weights only). **Not tried:** more than 4 slots on the real node, the real
  model, a network, `--save-talks` on a real node, a node program that does not serve turns, nodes
  started with `--conversations` below `--slots`, and any speed (none is claimed).
- **`--slots 4` against the real supervisor** ([`check_supervisor_slots.py`](check_supervisor_slots.py), [output](../../docs/benchmarks/qwen36-slots-supervisor-check.txt),
  10 of 10 checks; four supervisors over loopback, four real nodes started by them with their own arguments, a random checkpoint with
  the whole vocabulary, one laptop): the status shows the 4 conversations; 4 requests asked together were all answered whole and
  4 were seen at work at the same time; 4 continuations asked together each reused its own conversation (39 or 40 of 54 or 55 tokens
  held, only the new ones read); a PC lost while two requests were written was told to both callers and to nothing else (2 failed
  of 10); 4 requests asked together after the ring of 2 was formed again were all answered (2 failed of 14). A first run with a
  stand-in whose vocabulary was 4,096 failed every request (the node refuses stop ids that are not in its vocabulary, `stop is at
  most 8 token ids below 4096`): the check's mistake, not the interface's, and the check now says it needs the whole vocabulary.
- **A PC that only asks, under real supervisors** ([`check_guest.py`](check_guest.py), [output](../../docs/benchmarks/qwen36-guest-supervisor-check.txt),
  14 of 14 checks, 2026-12-09, [PERF-390](../../docs/benchmarks/performance-index.md); five supervisors over loopback, four real nodes, a random
  checkpoint with the whole vocabulary, one laptop): the interface on the guest's address asked the ring through the guest's supervisor and the
  first node's PC's, sealed; its requests and continuations (only what is new read) were answered whole, also at once with a second interface on the
  first node's PC (their conversation numbers in blocks of their own PCs, none on both); a PC that left the ring at its door ended the ring of four,
  and a request through the guest was answered at the first try on the ring of two that formed; the guest's `join` was refused with the supervisor's
  words (8 GB free of 11). A short request took a median 349 ms through the guest, 313 ms from the first node's PC (12 each, loopback). **Not tried:**
  two PCs, a network, the real model, a capture of the wire.
- pi gives up on a silent stream: in a trial with its limit lowered from 300 s to 3 s, a long file being written in a
  call ended the request (`Body Timeout Error`); with the waiting lines the file was written.
- `check_real_ring.py` runs the **real ring program** with `small_standin.py`'s random checkpoint (whole vocabulary):
  asking 16 tokens at a time, going back to saved points, saving and loading, cancelling, reusing earlier turns, and
  `--save-talks` over another conversation, a save one node cannot write (the earlier saving stays whole), files of two
  savings (not loaded), and **every node started again**. With the node program of commit `f45b121` (nothing asked of it:
  8-bit cache, the wire the ring chooses, the split attention): 38 of 38 checks on 2 nodes with the defaults and on 4
  with `--radix 2`; with `edb854f` also on 4 with `--wire f32` and on 8 with `--radix 2` and with `--exact`: the tokens
  equal to those of reading everything from the start. With the node program after security step R1 (2026-12-05): 38 of
  38 on 2 nodes with the defaults and on 4 with `--radix 2`. With the node program that draws tokens (2026-12-07): 46 of
  46 (the 38 and 8 on drawing, [above](#how-the-tokens-are-chosen---sample)) on 2 nodes with the defaults and on 4 with
  `--radix 2`. A slow disk was not tried here (PERF-274 did).
- **On 4 and 8 nodes with the defaults, some comparisons give other tokens** than reading everything at once: 34 of 38
  on 4 (also after R1) and 32 of 38 on 8 in one run each, the same with `--wire q8`. The ring's integer wire rounds short and long
  messages differently (they go different ways), so a text read in other cuts is rounded differently. Seen with random
  weights only; whether it matters on the real model is not measured.
- **Not tried:** `--save-talks` from the split's length on (8,192 tokens), over a network, at a long context, or with a
  full disk. A conversation to 262,142 tokens on the node program was tried without it
  ([long conversations](#long-conversations)).
- **pi** (`python -m unittest test_pi`, with `RING_PI_HOME` set to `PI_FOLDER`): 18 tests (16 before `join` and `leave` in `/ring`, 2026-12-09) running pi 1.7.0 against the
  stand-in ring. Over its RPC lines: refused writes, changes and commands do nothing, approved ones do; reading outside
  asks; hidden characters are shown; only the four tools are offered; every later request found all of the earlier
  conversation held; **and two near the context's end:** with the longest context, pi read a 49 KB file ten times
  (about 24,000 tokens each), crossed its limit of 245,760 and summarized (a request of 246,727 tokens was the longest),
  then went on from the summary; with the interface's context at 70,000 tokens and pi told 262,144, the interface refused a
  request that did not fit (`context_length_exceeded`), pi summarized and asked again, and the turn was answered.
  A session resumed after the interface was restarted with `--save-talks` read 13 new tokens of 1,653.
- **`/ring`** (2026-12-05 and 12-06; 8 of those tests, one under the stand-in supervisor). Over RPC: the sheet has the ring's numbers and no text, asking neither
  the model nor the ring's conversation; each action is asked with No first and only a yes does it; it says when the
  interface is gone. **In pi's terminal on Windows** (ConPTY, `win_terminal.py`, keys typed): it refreshes during a
  request and offers nothing meanwhile; a hurried Enter answers No; start again, save and delete chosen with the arrows;
  `Esc` closes it; the agent's approval question closes it, and Enter there refuses (a yes on that question in the
  terminal was not tried).
- **`/ring` on the real node program** (`check_screen.py`; the node program with security step R1, 2 processes, the
  random checkpoint): all checks pass: the state answered beside the conversation; the numbers moving during a read of
  27,188 tokens, a second request counted as waiting, an action refused meanwhile; saved now, started again and the save
  taken back by the next request; saves deleted, each node's files of the two names left empty (42 KB each, from 158 KB
  and 2.1 MB) and nothing taken back afterwards; the terminal screen once. **A node ended while the ring was idle:** the
  screen's state first had no answer within 3 s ("silent"); the next request failed, was counted as a fault, and the
  state then said the first node could not be reached. Run again on 2026-12-06, with the interface that also knows a
  supervisor and the node program of PERF-352 alone: 21 of 21, and `check_real_ring.py` on 2 processes 38 of 38.
  **Not tried:** the real model, two PCs, a ring of 16, pi's terminal on Linux.

- **Under the real supervisor** (`check_supervisor.py`, 2026-12-06; supervisor and node program of
  [PERF-352](../../docs/benchmarks/performance-index.md); 4 supervisors on one laptop over loopback as 4 PCs, only the
  first holding files, a small random checkpoint, the supervisor's waits shortened): 14 of 14 checks pass
  ([output of both runs](../../docs/benchmarks/ring-chat-supervisor-check.txt); the first passed 13, the check itself
  being wrong in one). The interface finds the supervisor and shows its ring and PCs, in pi's terminal too; after a PC
  was lost with nothing asked the next request was answered at the first try, read from the beginning; a PC lost while
  the ring wrote was said to the caller and nothing was believed held; the request after it waited for the next ring
  (8 node files were copied first) and was answered; after the ring grew back with nothing asked, answered at the first
  try (a save was taken back in the second run and refused in the first, where it was read instead); with no ring
  possible `/ring` said so with the supervisor's reason and a request was refused after waiting, its stream kept; with
  the PCs back, answered. **Not tried:** the real model, separate PCs, a network, the supervisor's own waits, more than
  4 PCs.
  **After the merge into the work branch** (2026-12-06), with the supervisor of
  [PERF-353](../../docs/benchmarks/performance-index.md): 14 of 14 again (run 3 of that output).
  **With the PC's key** (2026-12-06, run 4 of that output): 14 of 14 again, the supervisors started with
  `--local-key-file` and taking nothing before the key, the interface offering it to them and asking its own callers for
  the account's key, which pi's launcher read and sent.
  **With the nodes' status** (2026-12-06, [output](../../docs/benchmarks/ring-chat-supervisor-check-status.txt)): 15 of 15,
  the new one being that every node of the ring says its memory and its links within 40 s and the screen shows them
  (`Nodes` lines, also in pi's own terminal).

```
python small_standin.py STANDIN                       (needs torch and safetensors)
cargo build --release -p mesh-peer --features real-model --example qwen-ring-node
python check_real_ring.py NODE_PROGRAM STANDIN FOLDER [--nodes 4] [-- --radix 2]
python check_long_context.py NODE_PROGRAM STANDIN FOLDER            (about half an hour on that laptop)
python check_pi_long.py NODE_PROGRAM STANDIN FOLDER --pi PI_FOLDER  (about 50 minutes)
python check_screen.py NODE_PROGRAM STANDIN FOLDER --pi PI_FOLDER   (a few minutes)
python small_standin.py STANDIN16 --sixteen
cargo build --release -p mesh-peer --features real-model --example qwen-ring-supervisor
cargo build --release -p mesh-model --example qwen36-ring-bundle
python check_supervisor.py NODE_PROGRAM SUPERVISOR BUNDLE STANDIN16 FOLDER --pi PI_FOLDER  (some minutes, several GB)
```

**Not measured:** anything about speed through this program, including what asking in pieces or saving costs on a
real ring.
