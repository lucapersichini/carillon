# Changelog

Changes below describe the current development baseline, not a published release. Every change since the start, newest first, is in the
[development log](docs/development-log.md); every measurement is in the [performance index](docs/benchmarks/performance-index.md).

## Unreleased

### Qwen3.6-35B-A3B on a ring of PCs

- The model runs on a ring of 2 to 16 CPU-only nodes (`qwen-ring-node`), each holding a share of every layer, with a draft head that
  guesses several tokens ahead. All 40 layers match `transformers` (worst gap 2.2e-6). On the ring of 16 at an emulated 1 Gbit/s one user
  writes about 55 to 80 tokens a second; 8 users write 18 each. See [results](docs/results.md).
- Drafts copied from the text already read (rewrites and edits), drafts for two and three writers, reading lanes and several users'
  rows computed by lanes, all on by default and token-exact.
- Tokens are drawn as the model card advises by default; a thinking that loops is closed by the interface.

### Running it on ordinary PCs

- `qwen-ring-supervisor`: a supervisor on every PC finds the others, copies and checks the node files (SHA-256 seals, a list signed by the
  ring's builder), forms the ring and forms it again when a PC leaves or joins. A PC needs about 11 GB.
- `qwen-ring-setup`: the ring's secret, a join file, a configuration, a check, and the steps that start the supervisor at logon and open
  the firewall to the local network (shown before they run).
- Security: a key per account on every port the programs use, per-link keys inside the ring, saved conversations sealed on disk, sealed
  forwarding of conversations from a PC that only asks.

### Chat interface and coding agent

- `apps/ring-chat`: an OpenAI-compatible chat interface, several requests at once, saved conversations, the [`pi`](apps/ring-chat/README.md)
  coding agent with an administration screen (`/ring`) that shows the ring and lets a PC join or leave it.
- A guest role (a PC that only asks) and a one-step installer for the coding agent
  (`apps/ring-chat/agent`).

### Earlier lines of work (kept as evidence)

- OLMoE, Qwen3-30B-A3B and Nemotron 3 Nano on the same engine; expert caches, transports (TLS, QUIC), laboratories on Windows guests,
  and cloud experiments on rented machines. See the [research log](docs/research-log.md).
