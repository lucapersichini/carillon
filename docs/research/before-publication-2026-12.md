# Before publication: the state of the Qwen ring as a product (2026-12-05)

The owner: "How is the coding agent? Does this model expose an API to be called? Security? If a computer drops out, can we restore the node quickly? Perhaps by loading its part, dividing it among the existing peers? To speed it up, is it worth keeping something on disk? We must take care of these aspects and see whether there are others before publishing."

**Since (the same day):** the security step of the [roadmap](../roadmap-qwen-product.md#r1-security) fixed findings 1, 2, 4, 5 and, in part, 3 and 6 of the table in section 2; what follows is the state BEFORE it. The roadmap also drops this report's premise that
the ring's shape is given: the ring must work with the PCs that are there.

Labels: **run** = executed on 2026-12-05 on one Windows PC; **read** = read in the code or records, not executed; **derived** = computed from measurements; **not measured**.

## In short

| Question | Answer today |
|---|---|
| Coding agent | Built (`apps/ring-chat` and the agent `pi` with an approval gate), on the unmerged, unpushed branch `claude/qwen-coding-agent-ef5dfb`. Works against today's node program with random weights. **Never run with the real model.** |
| API | OpenAI chat protocol, only through that branch, only on the first node's own PC, one request at a time, no sampling. The node program alone speaks a line protocol of token ids. |
| Security | **Not fit for a real network yet**: the links' encryption does not protect, the default secret is public, the conversation port takes anything from the same PC. |
| A PC drops out | The whole ring ends in about 10 s; nothing restarts it. A share cannot be spread over the other 15. |
| Disk | Saved conversations pay already; copies of node files and saves on other PCs make recovery possible. |

## 1. Coding agent and API

- **Run:** the branch merges into `feat/qwen3-moe-adapter` (7deb260) without conflicts. Its 40 interface tests and 6 tests of `pi` 1.7.0 with the approval gate pass. `check_real_ring.py` with today's node program: 38 of 38 on 2
  nodes (defaults), on 4 and on 8 with `--radix 2`; 34 of 38 on 4 with the defaults, as before (the integer wire rounds a text read in other cuts differently; seen with random weights only).
- **Read:** it speaks `/v1/chat/completions` and `/v1/models` on a loopback address; another PC needs a tunnel. A key is asked only if `RING_CHAT_KEY` is set. It keeps what was read and reads only what is new; with `--save-talks`
  whole conversations are saved on the nodes' disks and taken back.
- **Gaps:** one request at a time, although the ring serves turns of several conversations together ([optional features](../optional-features.md)), so several users wait for each other. No temperature, top-p, seeds or `stop`
  strings. No images. No error handling for a lost ring beyond failing the request: nothing restarts the nodes.
- **Not measured:** anything with the real model: whether it works well as a coding agent, speed through the interface, long sessions.

## 2. Security

Ranked for an office LAN. 1, 2 and 3 should be fixed before any trial outside a private test network.

| | Finding | Evidence | Fix, size |
|---|---|---|---|
| 1 | **Every link gets the same two AES-GCM keys, and every link and every run counts from zero.** Key and nonce repeat. When the first node hands a request to the ring, another link carries zeros under the same key and nonce, so someone who captures both can recover the token ids of the prompt without the secret; nonce reuse also opens the way to forged and replayed datagrams. | Read: `udp_link.rs` (constant salt, labels name the direction only; nonce = kind and counter), `conversation.rs` `share_command`. Noted under PERF-188 on 2026-11-28 as unfixed; what can be recovered was not stated there. No attack was executed. | Link identity and ring size in the key derivation (**small**, ends reuse across links); fresh random values from both ends at every start, authenticated with the secret (**medium**, ends reuse across runs). No cost a datagram. |
| 2 | Without `--secret` the key is a constant in the source, and the node listens on all addresses. | Read: `qwen-ring-node.rs`, `args`. | Refuse to start without a secret (**small**). |
| 3 | The conversation port asks for nothing: any program or user of the first node's PC can read on in a conversation, replace it or end the ring, and goes past the chat interface's key. A bad line does not close the connection, so **the body of a web page's plain POST is executed**. | Run ([PERF-347](../benchmarks/performance-index.md)): six header lines refused, then the body ran. A current browser was not tried. | A token from a file, close at the first bad line, a limit on a line's length (**small**). |
| 4 | The secret is given on the command line, visible in process lists. | Read. | `--secret-file` (**small**). |
| 5 | Datagrams that fail authentication still count as activity: a flood with a partner's address can keep a node from timing out. On Windows an oversized datagram may end the ring (suspected). | Read. | Only authenticated datagrams count; drop what is too long (**small**). |
| 6 | Saved conversations are plain files; other nodes do not check again the names they get from the ring. | Read. | Check names on every node, owner-only folders (**small**); encryption (**medium**). |
| 7 | Node files carry no checksum: a damaged or swapped file is loaded if its shape is right. | Read. | A SHA-256 list checked at load and compared across nodes (**medium**). |
| 8 | The chat interface takes requests without a key by default and reads up to 32 MiB before checking it. The agent reads files in its folder without asking (documented). | Read (branch). | A key by default, time limits (**small**). |

Done well (read): every message between nodes is sealed and its header authenticated; fixed addresses, no discovery; the conversation port and the chat interface refuse non-loopback addresses; the interface refuses requests from web
pages and other names; save names are checked on the first node; the agent's gate shows every command and change and defaults to No.

**Not checked:** no attack executed; dependencies' advisories; the git history for private data; the older peer programs in depth.

## 3. A PC drops out

- **Run (PERF-347):** the other nodes exit 10 to 11 s after a node is killed; the program asking gets a reset connection and no message; the log does not name the lost partner.
- **Read:** there is no rejoin. All conversations in memory are lost. The node never saves by itself.
- **Spreading the lost share over the 15 others is not possible without changing the engine:** a ring has a power of two of nodes (this model: 1, 2, 4, 8, 16), and a node's files, caches and states belong to its position in a
  ring of that size.

What can be done, cheapest first. Times are derived from separate measurements (detection 10 s, loading 27 s a node, a few seconds to join and to time the rounds); **none was measured end to end**.

| Stage | What | Back after (derived) | Cost |
|---|---|---|---|
| 1 | A supervisor: notices, stops what is left, starts every node again with a new secret, loads the last save | 1 to 2 min if the same PC answers | A new program; automatic saves (the interface's `--save-talks` has them) |
| 2 | Every PC also keeps the node file and the saves of one or two others, with checksums | makes 3 and 4 possible | 5.7 GB of disk a copy, plus the saves |
| 3 | A seventeenth PC takes the lost position | 1 to 2 min | One PC |
| 4 | A surviving PC runs a second position (two processes) until the lost one is back | 1.5 to 2.5 min | About 6 GB more memory on that PC; the whole ring slower, by an amount **not measured** |
| 5 | The survivors stay up and only re-link to a replacement that is loaded in advance | seconds (a target) | Large change to the links and the node program |
| 6 | Fall back to a ring of 8 | not known | Node files for 8; saves of 16 do not apply |

A save on the lost PC's own disk is of no use if that disk is gone: the other nodes cannot rebuild its part. So saves must be copied (stage 2).

## 4. What disk can and cannot buy

- **Already pays:** a saved conversation or saved instructions come back in about a second instead of minutes of reading (20 s for 4,000 tokens, 111 s for 16,000: PERF-335, PERF-346). Built in the node (`--state-dir`) and used by the
  interface; the node does not save on its own.
- **Worth trying:** keeping the weights already converted to integers: a smaller file (about 2.8 GB instead of 5.7, derived) and perhaps part of the 27 s of loading (**not measured**: first measure reading against converting).
- **Would not help:** swapping weights or caches to disk while writing (memory is not the limit on 16 GiB nodes, and every token reads the whole cache); caching single files of a project (only an exact beginning of the conversation can
  be reused).

## 5. Other things to settle before publishing

1. **The engine has never been compared with the original code on the real weights** (read: ADR 0103 asks for two layers against `transformers`, about 1 GB to download; PERF-255 says the same). The likelihoods (3.03 nats a token on
   this project's texts) show the weights are read roughly right, not that there is no small fault.
2. **The model was never measured as a coding agent** on this ring (it runs code the model writes: the owner's yes each time).
3. **The README does not mention Qwen** (read: no occurrence in 512 lines), and the default branch `main` is 587 commits behind `feat/qwen3-moe-adapter`.
4. **No way to set up sixteen PCs but by hand:** every node is started with its number, the list of addresses and the secret; node files (91 GB for sixteen) have been made on a cloud machine; no installer, no service, no firewall (**update 2026-12-06:** `qwen-ring-setup` makes the secret, a join file and the supervisor's configuration, checks a PC, and lists the steps that start the supervisor at logon and open the firewall to the local network, tried on one PC, where the logon task ran for real (the firewall step not); no service at boot, no installer)
   rules.
5. **Never run on office PCs** (the two-PC kit waits to be run); Windows' cost of sending is the main unknown.
6. Unexplained stalls of 19 to 29 s seen in the cloud (PERF-259) and the stop of a mirrored WSL (PERF-338): a supervisor must not take them for a lost PC too soon.
7. At publication: a check of files and history for private data ([metadata rules](../benchmarks/metadata-privacy.md)).

## Proposed order

1. Security 1, 2, 3, 4 and the small parts of 5 and 6 (local).
2. Merge the coding agent branch, give the interface several requests at a time, an error line and the partner's name when a node is lost.
3. Recovery stages 1 and 2, with a test that kills a node.
4. The two-layer comparison with the original code (download: ask), then one cloud run with the real model: the coding agent end to end and a node killed on a ring of 16 (ask, with the figure).
5. README, setup of sixteen PCs, `main`, the check for private data.
