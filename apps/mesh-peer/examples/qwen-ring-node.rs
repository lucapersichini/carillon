//! ONE NODE of a ring that runs the Qwen3.6 text model (ADR 0103, step 4), as a process of its own that talks to the other nodes over the reliable authenticated UDP links (PERF-188): the program a PC runs. Every node of the
//! ring runs it with the same model, ring size, addresses, secret and scenarios, and its own index; it reads its share, links to its butterfly partners (the nodes at index distance 1, 2, 4, ...), waits for all the
//! nodes, then runs the SCENARIOS one after the other (a prompt, read in passes of at most 1,024 tokens, then a greedy continuation a token a pass, timed), or keeps a CONVERSATION open (`--converse`).
//!
//! `cargo run --release -p mesh-peer --features real-model --example qwen-ring-node -- --bundle node-03-of-16.bundle --nodes 16 --me 3 --hosts 192.0.2.1,192.0.2.2,... --secret-file FILE --scenarios s.json --out result-3.json`
//!
//! `--end-with-stdin` (a supervisor passes it): the node ends when its standard input does, so that no node outlives the program that started it.
//!
//! THE RING'S SECRET (64 hexadecimal digits, the same on every node): `--secret-file FILE`, or `--secret HEX`, which other programs of the PC can read in the list of processes. Without one a node starts only if it
//! talks and listens on this PC's own addresses (`--bind`, not given, then is the node's own). Every link greets its partner at the start and gets keys of its own for this run (`mesh_peer::udp_link::greet`):
//! nodes of builds before 2026-12-05 do not join a ring with these.
//!
//! The share: `--bundle FILE` (`qwen36-ring-bundle`), `--bundle FOLDER` (of node files: the node takes its own, or, where the folder holds the files of a finer ring, such as of 16 nodes for a ring of 8, 4 or 2, those
//! that make up its share) or `--model DIR` (the checkpoint, of which the node keeps its share).
//!
//! EVERY SPEED-UP IS ON, or CHOSEN BY THE RING, unless told otherwise (PERF-277; nobody has to turn anything on): the 8-bit cache of the full attention, the split attention (node files and a share read from the
//! checkpoint, wherever the ring can), the wire, the integer kernel (experts' gate_up at 4 bits, mixers at 6; this node's rows of the head, the router and the experts' down rows at 7), the next weights read ahead
//! during the exchanges, busy polling of the sockets (Linux), the thread pinned to a fast core, the exchange in groups of four (a ring of 4 or more, messages of up to 16 KB on the wire: half the steps and three messages a
//! step, `UdpExchange::set_radix`). On the real weights the approximations are inside the quality rule on 8 texts of 384 tokens (PERF-255, PERF-256; the sums in groups of four, PERF-261); longer contexts and coding tasks
//! are not measured. `--exact` turns the approximations off (BF16 weights, float32 wire and cache; on that wire the groups give the butterfly's bits; a split attention still splits from its length, which changes the
//! order of its additions). Singly: `--int base|none|MASK`, `--more LIST` (head, router, down, all, none),
//! `--wire auto|q8|int4|f16|f32` (`auto`, the default: the ring times a token's sums on both integer wires once it is complete, and takes 4-bit integers with a scale every 16 values, `int4`, where they shorten them
//! by 1 ms and 15 percent or more, else the 8-bit wire; every node takes node 0's choice; PERF-264, PERF-277), `--radix 2` (the plain butterfly), `--no-read-ahead`, `--no-placement`, `--busy-poll MICROS` (0: off), `--threads N` (2 unless told). `--split-embedding` keeps only this node's rows of the
//! embedding table (less memory, one more exchange a pass; a bundle written so is already split). A message in `--pieces` does not go by groups: unless `--radix` is given, such a run (or scenario) takes the butterfly, and
//! `--radix 4` with it is refused. On the 8-bit wire the groups' bits differ from the butterfly's, so a long message (by the butterfly) and a short one (by groups) are rounded differently: the same on every node.
//! The full attention over a long context: `--attention-threads N` shares a head's work among N threads (0, the default: the node's `--threads`; 1: none; the same bits). Its keys and values are kept in 8-bit
//! integers (a scale every head's key or value, PERF-270: a quarter of the bytes held and read; `--cache f32|bf16` for the others; other bits). Its quality, whole and split, is inside the project's rule on contexts of up to 4,096 tokens (PERF-282); longer
//! contexts are not measured. Scenarios: `"attention_threads"`, `"cache"`.
//! Node files (`qwen36-ring-bundle`) split the full attention's positions among the nodes of a key/value head wherever the ring can, from a context length on (PERF-268): below it the same bits as without; from it on
//! each node reads an eighth of the cache and the output differs by the order of the float additions. `--split-from N` (scenarios `"split_from"`; default 8192; 0: from the start) sets the length; it is refused on
//! files that do not split. The same on every node.
//! `--leave-out SHARE` (scenarios `"leave_out"`; OFF unless asked; split files only) lets a split attention leave out, of each head over a node's own positions, its smallest weights that together are at most SHARE
//! of the head's weight there, without reading the values no head keeps (PERF-270; other bits, quality not measured). The same on every node.
//! A LONG PROMPT (both ON, both give the bits of a pass read whole by the butterfly): a pass is read in `--read-parts N` parts (4 unless told, 2 until PERF-331; 1: whole), each part's exchange running, in a thread of its own, while the
//! next part computes (a pass of at least N times 32 rows; of such a pass the `exchange` time is only the waiting), and a message longer than 16 KB on a ring of 8 or more is summed halved (`--no-halving`: the plain
//! butterfly): about a third fewer bytes at 16 nodes, in 7 steps instead of 4. Scenarios: `"read_parts"`, `"halving"`.
//! TWO OR THREE USERS WRITING TOGETHER draft (PERF-342 on the ring of 16: two, drafting two each, wrote 37 percent more tokens a second; three, one each, 14 percent more): scenarios `"drafts_together": [two, three]`
//! set the most drafts each of two and of three users makes in a round ([2, 1] unless said); the same tokens. Their rounds send the sums in flight whatever the ring chose for one user's (`--no-overlap`, scenarios `"overlap": false`: one after
//! another, for measurements; PERF-342). Their draft heads draft a step at a time together, one pass of the head over every user's draft and one exchange of the
//! likeliest tokens (PERF-342); `"heads_together": false`, for measurements: one user's head after the other's, as before; the same drafts.
//!
//! DRAFTS COPIED FROM THE SEQUENCE, while one conversation writes (ON with the draft head, PERF-345; measured on the ring in PERF-344): where the last 6 tokens or more were seen before, at most 7 of the tokens
//! that followed there are drafted instead of asking the draft head (`Qwen36Node::set_copy_drafts`); the same tokens. After a copied round of which fewer than half the drafts were taken no round copies for a
//! while (a scenario's `"copy_brake": false`, for measurements, goes on copying). `--no-copy-drafts` turns it off; a scenario's `"copy_drafts": false` too, or `[matching, most]` (most 15 or less) for other figures. A result's `copied` holds those rounds, their drafts and the drafts
//! taken.
//!
//! THE DRAFT HEAD (the model's own `mtp.*`; PERF-282, PERF-283): ON when the node files or the checkpoint have it (`--no-draft` turns it off). While writing, the head proposes the tokens that follow and the model
//! reads them together with the last one in one round, taking back what was wrong: the same tokens, more of them a round where the drafts are right. How many it drafts (none to 3) follows how often its recent
//! drafts were right and what a draft costs a round, the same on every node. A conversation too.
//! AT ITS START such a ring times rounds on its network (about 5 to 10 seconds; PERF-290) and chooses, the same on every node, whether the rows of a round travel a part a row or in one message, and what a draft
//! costs; `--no-time-rounds`: a part a row and the built-in cost. For measurements, a scenario's `"time_rounds": true` times again under its network, `"round_parts": N` overrides the choice, `"time_sums": true` times the sums alone (PERF-291), `"certainty": true` keeps the head's certainty about
//! each draft with whether the model took it and `"time_parts": true` the time of every call of the mixers and experts by part (PERF-292; results in `"sums"`, `"head_certainty"`, `"part_times"`). `"one_pass_rounding": false` rounds the 4-bit wire's messages a block at a time, as before PERF-304 (the same bits; on every node), so that one run measures the two ways. `"pin": true` keeps the node's thread, its first worker, the threads of the exchanges and the other workers each on a processor of its own (Linux, four processors or more; `mesh_engine::cores`; off unless asked; the same tokens). `"others": [[ids], ...]` (1 to 15 more prompts) makes it a scenario of several users at once: each reads its prompt (the first is the scenario's) and writes a token in turn, then all write together until each has the scenario's tokens (no stop; `"together_parts": P` reads their rows in P parts at most); `"lanes": false` (a scenario of several users) computes the pass with the threads sharing each part's matrices instead of by lanes, a computing thread each with whole users' parts of its own (`Qwen36Node::set_lanes`, PERF-320, PERF-321; lanes unless said; the same tokens); `"packed": true` reads the mixers' 6-bit matrices from codes packed in 6 bits (about 70 MB more a node, made at the start when any scenario asks; the same bits), `"read_lanes": false` (as `--no-read-lanes` for a whole run) computes long passes in parts only, not by lanes, the computing threads on parts of their own (PERF-329; the same bits; lanes unless said since PERF-335); `"signed": false` has the integer kernel read the codes at every pass instead of unpacking blocks signed where many rows meet them (PERF-328; the same bits); `"pool_spin_us"` and `"overlap_spin_us"` set how long the pool's threads and the thread of the sums in flight turn before they sleep or give the processor away, `"silent": true` (a scenario of several users) answers every sum with zeros, so that each node computes alone and writes no tokens, to time the computing without the network (PERF-318); `"scatter": true` (a scenario of several users) has the sums of parts with two rows or more scattered (`Qwen36Node::set_scatter_together`; it rounds once more); `"hot_handoff": true` has the two threads of a pass in parts wait for each other turning for a while instead of asleep; `"wait_at_full": true` has every part wait for every part at a full attention and `"defer_drafting": false` has the draft head read the rows of users writing together as they come, both as before PERF-315 (the same tokens either way); `"join": [ids]` makes it a scenario of a long text joining while users write (the users are `"others"` or the one, served as turns): after `"join_after": N` steps (4) the text is taken up, read in pieces beside the writing (`"read_piece": rows`, else the engine's) and written on for `"join_tokens": N` (8); the result says how fast it was read, the users' tokens a second before, during and after, and their longest wait; `"idle_s": N` (0 to 300) has every node wait N seconds before the scenario; a result's `"machine"` holds what the machine did while it wrote (page faults, processor time of the process and of the whole machine, stolen time, huge-page counters, the network's interrupts by processor; PERF-307, PERF-309), and `"cores"` where each role's pieces of work ran while it wrote. Scenarios: `"draft": false` turns it off; for measurements `"drafts": K` has the head draft K every round (0 to 3) instead of the ring's
//! choice, and `"drafts_from": [ids]` with it reads K (to 15, as long a round as is ever copied) of the known continuation instead of the head's. A result's `by_drafts` holds the rounds, tokens and median time of the rounds by the drafts they read,
//! `prompt_cpu_cores` and `decode_cpu_cores` (Linux) the processor time of the process over the wall time.
//! GUESSES (OFF unless asked: `--guess`, scenarios `"guess": true`, the same on every node; the same tokens): while writing, the token that follows is guessed from what was read (what came after the last earlier
//! place of the last 3, 2 or 1 tokens) and read together with the one before it, the two overlapped as a long prompt's parts are; a right guess writes two tokens in one round, a wrong one is undone. A conversation too.
//! The rows of such a round, with drafts or a guess, are a part each, their sums one after the other; `--overlap` (scenarios `"overlap": true`) has them in flight together (the same bits; slower on the real ring,
//! PERF-266). For measurements, a scenario's `"round_parts": N` reads them in at most N parts (1: one message of every sum carries all the rows; slower on the ring of 16, PERF-285). The same tokens either way.
//! For measurements, a scenario's `"guess_from": [ids]` (the continuation known beforehand) gives the guesses instead.
//! A wait of 100 ms or more for a partner's message is printed and kept in the result (`prompt_slow_waits`, `decode_slow_waits`; PERF-259). On Linux a scenario's result also holds what the system counted of datagrams
//! dropped or held back during it (`system_counted`, `mesh_peer::net_counters`); what a system does not count is absent.
//!
//! The network, as in `nemotron-ring-node` (unless every run and scenario takes the butterfly, a node also links to the third member of each group, on the ports after the butterfly's: they must be open): `--base-port`, `--port-scheme node|bit`, `--bind`, `--startup-secs`, `--datagram-bytes`, `--min-datagrams`, `--pieces`, `--window`, `--ack-every`, and an emulated network card
//! (`--link-mbps`, `--link-mtu`, `--link-switch`, `--link-delay-us`: a latency added to that card, for measurements). The same flags on every node.
//!
//! `scenarios.json` is a list (a scenario with no `wire` takes the run's: the ring's choice when that is `auto`) of `{"name": "...", "prompt": [token ids], "tokens": 64, "stop": [ids], "wire": "q8", "int": "base", "more": "all", "read_ahead": true, "pieces": 1, "window": 64, "ack_every": 16,
//! "datagram": 1436, "min_datagrams": 1, "busy_poll": 50, "threads": 4, "link": {"mbps": 1000, "mtu": 1500, "switch": true}}` (only name, prompt and tokens are required; what is not given is the run's); or one scenario from
//! `--prompt 1,2,3 --tokens 32`. The integer kernel is put on the share the first time a scenario asks for it and STAYS (a share cannot come back to BF16, nor change its bits): BF16 scenarios (`"int": "none",
//! "more": "none"`) come first. `--int` takes `@B` for the mixers' bits (`base@7`; 6 unless told).
//!
//! A CONVERSATION (`--converse ADDR`, the same on every node): the nodes keep what they read, and node 0 takes requests on ADDR, which must be a loopback address (from any program of this PC, unless `--converse-key-file FILE` is given: the PC's key, 64 hexadecimal digits, made in FILE if there is none, which a connection then offers first as a line `{"key": "..."}`; R1), one JSON object a
//! line: a line that is not one (what a web page can have a browser send begins with such a line) is answered with an error and its connection closed. TURNS of several connections are served together, as they come:
//!   {"turn": k, "append": [ids], "max_new": 400, "stop": [ids]}
//!                                                      a turn of conversation k (held, or a new one), beside the turns under way: the ids (if any; else it writes on from its last turn) are read in
//!                                                      pieces while the others write, then it writes with them (the same tokens as alone); {"conversation": k, "token": id} a line, then {"done": true,
//!                                                      "conversation": k, "tokens": n, "stopped": bool, "first_ms": f, "ms": f, "positions": p}. One turn a connection at a time: a program that wants
//!                                                      several at once opens several. A turn of a conversation whose turn is under way waits for it. About half the time goes to writing and half to
//!                                                      reading while both are wanted; `--read-piece N` (for measurements, the same on every node) sets the rows of a piece (32)
//! The other requests work on one conversation at work; they are one connection's at a time (from its first of them until it closes) and wait while turns are served (turns that come after one wait behind it):
//!   {"append": [ids], "max_new": 400, "stop": [ids]}  read the ids and write; one {"token": id} a line as written, then {"done": true, "tokens": n, "stopped": bool, "first_ms": f, "ms": f, "positions": p}
//!   {"read": [ids]}                                    read and write nothing        {"mark": true}   save the point reached ({"mark": k})
//!   {"save": "name"}  {"load": "name"}              (nodes started with `--state-dir DIR`) write what was read to each node's own disk, and take it back in a later run without reading it again; every node's file holds the
//!                                                      saving's number: a new file takes the name only when every node wrote its own, and files of different savings are not loaded
//!   {"back": k}                                        go back to a saved point (later ones are forgotten)      {"reset": true}   start again      {"quit": true}   end the ring
//!   {"conversation": k}                                work on conversation k from now on (a new, empty one if there is none; the first is 0): each keeps what it read, and changing reads nothing again; at most
//!                                                      `--conversations N` are held (8 unless told, the same on every node), each with its own caches in memory        {"close": k}   forget one held aside
//!   {"together": [{"conversation": k, "append": [ids]}, ...], "max_new": 400, "stop": [ids]}
//!                                                      write several conversations at once: each reads its "append" (if any) in turn and writes one token, then they write together, one row each in one
//!                                                      pass (the same tokens as alone); one {"conversation": k, "token": id} a line, then {"done": true, "conversations": [...], "ms": f}. A conversation
//!                                                      without "append" writes on from its last turn. The last one left writes on alone, with the draft head. For measurements, `--together-parts N` (the same on
//!                                                      every node) reads their rows in N parts at most instead of a row a part: rows in a part share the reading of the weights (the same tokens)
//! The ids are added to what the ring holds: send only what is new. A prompt's tokens and the text of the answer are the caller's tokenizer's business.
#![recursion_limit = "256"]

use mesh_engine::allreduce::{DEFAULT_WIRE, Exchange, Wire, butterfly_sum, butterfly_sum_wire};
use mesh_engine::choice::{Choice, MOST_TOP_K};
use mesh_engine::hybrid_owner::IntParts;
use mesh_engine::nemotron_ring::{Command, Conversation, lookup_guess, share_command};
use mesh_engine::overlapped::{Waiting, sum_overlapped};
use mesh_engine::qwen36::ring::{
    COPY_DRAFTS, DRAFTS_TOGETHER, Qwen36Conversations, Qwen36Node, Qwen36Stored, Qwen36Times,
};
use mesh_engine::qwen36::{AttentionTally, CacheKind, SPLIT_ATTENTION_AFTER};
use mesh_engine::wire_choice::{self, INT4, WireTimes};
use mesh_model::qwen36::{
    load_qwen36_bundle, load_qwen36_bundles, load_qwen36_mtp, load_qwen36_nodes_with,
    qwen36_node_files, qwen36_splits_attention,
};
use mesh_peer::fast_core;
use mesh_peer::lines::Lines;
use mesh_peer::net_counters;
use mesh_peer::node_status::{self, NodeStats};
use mesh_peer::ring_access;
use mesh_peer::save_cipher::{self, Opener, Sealer};
use mesh_peer::udp_exchange::{
    DEFAULT_MIN_DATAGRAMS, ETHERNET_PAYLOAD, SlowWait, UdpExchange, default_window, link_distances,
};
use mesh_peer::udp_link::{default_busy_poll_micros, greet_sockets};
use serde_json::{Value, json};
use std::net::ToSocketAddrs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// The rows a pass reads at most: a long addition is read in passes of these (it bounds the memory and the size of a message).
const PASS_ROWS: usize = 1024;
/// The positions a conversation may reach: the model's own longest context. The full attention's caches grow with them (about 20 KB a position a node at the real widths).
const MOST_POSITIONS: usize = 262_144;
/// How often the first node says nothing to the ring while it waits for a request (far below the links' 10 s of patience).
const IDLE_EVERY: Duration = Duration::from_secs(1);
/// What the node says goes out through a thread of its own: the thread of the ring never waits for a log (PERF-350).
static LINES: std::sync::LazyLock<Lines> = std::sync::LazyLock::new(|| {
    Lines::new(std::io::stdout(), std::io::stderr()).expect("a thread for the node's lines")
});

/// `println!`, without waiting for the log.
macro_rules! note {
    ($($said:tt)*) => {
        LINES.out(format!($($said)*))
    };
}

/// `eprintln!`, without waiting for the log.
macro_rules! complaint {
    ($($said:tt)*) => {
        LINES.err(format!($($said)*))
    };
}

/// How long a node that ends waits for its last lines to be written.
const LAST_LINES: Duration = Duration::from_secs(120);
/// How long a node waits for a partner's message once the ring is complete.
const PATIENCE: Duration = Duration::from_secs(10);
/// And while a conversation is written to or read from the disks: one disk may take tens of seconds more than another (PERF-273 saw 35 s for one file).
const DISK_PATIENCE: Duration = Duration::from_secs(600);

/// What a run exchanges its messages with: the run's, or a scenario's own.
#[derive(Clone, Copy)]
struct Network {
    /// The shortest wait before what is unacknowledged is sent again, in microseconds (`--rto-min-us`, scenarios `"rto_min_us"`).
    rto_min_us: u64,
    /// The datagrams of a message to a partner handed to the system up to eight a call, on unless `--no-send-together` (scenarios `"send_together": false`: one each, for measurements; PERF-288).
    send_together: bool,
    wire: Wire,
    /// The wire is the ring's to choose: `wire` is replaced by what it chose once it is complete (`choose_wire`).
    wire_auto: bool,
    read_ahead: bool,
    datagram: usize,
    min_datagrams: usize,
    pieces: usize,
    /// 2, the plain butterfly, or 4, groups of four; `None`: not told (`Network::radix`).
    radix: Option<usize>,
    /// Long sums halved: the same bits, fewer bytes (`UdpExchange::set_halving`).
    halving: bool,
    /// The sums of a round's rows in flight together: the same bits, their waits overlap. `None`: as the ring chose at its start (`Qwen36Node::time_rounds`); `Some(true)` always, `Some(false)` never (`Qwen36Node::set_round_flight`).
    overlap: Option<bool>,
    /// The parts a long pass is read in, each part's exchange overlapping the next part's computing (`Qwen36Node::set_read_parts`); 1: not.
    read_parts: usize,
    /// `None`: what the datagrams' size takes (`default_window`).
    window: Option<usize>,
    ack_every: Option<usize>,
    busy_poll: u32,
    /// An emulated network card: megabits a second (0: none), the Ethernet MTU, a store-and-forward switch.
    link: (u32, usize, bool),
    /// Microseconds the emulated card adds from end to end (for measurements).
    link_delay_us: u64,
}

impl Network {
    /// The wire as asked: `None`, `auto`.
    fn ask_wire(&mut self, wire: Option<Wire>) {
        (self.wire, self.wire_auto) = (wire.unwrap_or(DEFAULT_WIRE), wire.is_none());
    }

    /// The step of the exchange: what was asked, else groups of four, else (a message in pieces, which does not go with them) the butterfly.
    fn radix(&self) -> usize {
        self.radix.unwrap_or(if self.pieces == 1 { 4 } else { 2 })
    }
}

/// How the full attention goes over its context.
#[derive(Clone, Copy)]
struct Attention {
    /// 0: the node's threads.
    threads: usize,
    cache: CacheKind,
    /// The share of a head's weight a split attention may leave out (0: nothing).
    leave_out: f32,
    /// The context from which a split attention reads each node's own positions (`None`: the engine's default).
    split_from: Option<usize>,
}

struct Scenario {
    name: String,
    /// `None`: the run's.
    threads: Option<usize>,
    attention: Attention,
    parts: Option<IntParts>,
    more: More,
    prompt: Vec<u32>,
    tokens: usize,
    /// Token ids that end the continuation (the first of them is kept).
    stop: Vec<u32>,
    network: Network,
    /// While writing, the next token is guessed from what was read and read together with the one before it (`Qwen36Node::next_after_guess`).
    guess: bool,
    /// For measurements: the continuation known beforehand, from which the guesses are taken instead of from what was read (`known[k]` guesses the k-th token written).
    known: Vec<u32>,
    /// Whether the ring writes with its draft head, when it has one.
    draft: bool,
    /// For measurements: the continuation known beforehand, from which `forced` drafts a round are taken instead of the head's.
    drafts_from: Vec<u32>,
    /// For measurements: the drafts of every round instead of the ring's own choice (`Qwen36Node::set_forced_drafts`).
    forced: Option<usize>,
    /// For measurements: the parts the rows of a round are read in (`Qwen36Node::set_round_parts`); `None`: as the ring chose.
    round_parts: Option<usize>,
    /// For measurements: the ring times its rounds again under this scenario's network before it runs it (`Qwen36Node::time_rounds`).
    time_rounds: bool,
    /// For measurements: the sums alone, with nothing computed, are timed under this scenario's network before it runs (`time_sums_here`), the result in the scenario's `"sums"`.
    time_sums: bool,
    /// For measurements: the head's certainty about every draft is kept with whether the model took it (`Qwen36Node::set_certainty`), the result in `"head_certainty"`: [place in the round, certainty, taken].
    certainty: bool,
    /// Whether the drafts a round verifies are decided by the head's certainty about each (`Qwen36Node::set_gating`; `"gate": false` or `--no-gate`: by how often drafts were right lately).
    gate: bool,
    /// The most rows of a long read the draft head reads (`Qwen36Node::set_draft_window`; `"draft_window"` or `--draft-window`, 0: all of them); `None`: the node's own.
    draft_window: Option<usize>,
    /// Whether the draft head's input matrix is computed in sixteenths among the nodes for the rows it reads many at a time (`Qwen36Node::set_split_join`; `"split_join": false`: every node computes it whole).
    split_join: bool,
    /// Whether rows the draft head only keeps are read each by a node that keeps them (`Qwen36Node::set_catch_up_by_owners`; `"head_by_owners": false`: by every node, through the input matrix's parts summed).
    head_by_owners: bool,
    /// Whether the 4-bit wire rounds a vector in place the vector way (`mesh_engine::fine::set_vector_rounding`; `"vector_rounding": false`: a value at a time; the same bits).
    vector_rounding: bool,
    /// Whether a pass of many rows goes through the linear layers by value head (`mesh_engine::qwen36::set_state_by_head`; `"state_by_head": false`: row by row; the same bits).
    state_by_head: bool,
    /// For measurements: the time of every call of the mixers and of the experts by part of the pass (`Qwen36Node::set_part_times`), the result in `"part_times"`.
    time_parts: bool,
    /// Whether the 4-bit wire rounds a whole message in one loop (`mesh_engine::fine::set_one_pass_rounding`; `"one_pass_rounding": false`: a block at a time, as before PERF-304; the same bits).
    one_pass_rounding: bool,
    /// For measurements: the seconds every node waits before the scenario (`"idle_s"`, 0 to 300).
    idle_s: u64,
    /// For measurements: each role of the node's threads on a processor of its own (`mesh_engine::cores`; `"pin": true`; Linux).
    pin: bool,
    /// The prompts of the other users of a scenario of several at once (`"others"`); empty: one user.
    others: Vec<Vec<u32>>,
    /// The most parts the rows of several users are read in (`"together_parts"`, `Qwen36Node::set_together_parts`).
    together_parts: Option<usize>,
    /// What PERF-315 added to a pass in parts, for measurements (the same tokens): `"hot_handoff"` (`mesh_engine::overlapped::set_hot_handoff`, off), and what a measurement can take back: `"wait_at_full"`
    /// (`Qwen36Node::set_wait_at_full`), `"defer_drafting"` (`Qwen36Node::set_defer_drafting`).
    hot_handoff: bool,
    wait_at_full: bool,
    defer_drafting: bool,
    /// The sums of parts holding two rows or more of several users scattered (`"scatter"`, `Qwen36Node::set_scatter_together`).
    scatter: bool,
    /// For measurements (PERF-318): the mixers' 6-bit codes read packed (`"packed"`), the pool's and the overlapped sums' turning before sleeping (`"pool_spin_us"`, `"overlap_spin_us"`) and sums answered with
    /// zeros (`"silent"`).
    packed: bool,
    pool_spin_us: Option<u64>,
    overlap_spin_us: Option<u64>,
    silent: bool,
    /// A pass of several users computed by lanes (`"lanes"`, `Qwen36Node::set_lanes`; PERF-320; on unless said).
    lanes: bool,
    /// The most drafts each of two, and of three, users writing together makes in a round (`"drafts_together": [two, three]`, `Qwen36Node::set_drafts_together`); the engine's unless said ([2, 1], PERF-342).
    drafts_together: (usize, usize),
    /// Whether the draft heads of users writing together draft a step at a time together (`"heads_together"`, `Qwen36Node::set_heads_together`; PERF-342; on unless said; the same drafts).
    heads_together: bool,
    /// Drafts copied from the sequence while one conversation writes (`"copy_drafts": [matching, most]` or `false`, `Qwen36Node::set_copy_drafts`; unless said the run's: `COPY_DRAFTS`, none with `--no-copy-drafts`).
    copy_drafts: Option<(usize, usize)>,
    /// Whether copies that keep missing rest (`"copy_brake": false`, for measurements, `Qwen36Node::set_copy_brake`; on unless said; the same tokens).
    copy_brake: bool,
    /// A long text that joins while the users write (`"join"`, token ids): taken up after `"join_after"` steps of writing, read in pieces beside it and then written on for `"join_tokens"` tokens. With it the users
    /// (`"others"`, or the one) are served as turns (`Qwen36Conversations::serve_step`) and the result says how long the writing paused and how fast the text was read.
    join: Vec<u32>,
    join_after: usize,
    join_tokens: usize,
    /// For measurements: the rows of a piece of a text read beside conversations that write (`"read_piece"`, `Qwen36Conversations::set_read_piece`); `None`: the engine's.
    read_piece: Option<usize>,
    /// Whether the integer kernel unpacks blocks signed where many rows meet them (`"signed"`, `mesh_engine::intmat::set_signed`; PERF-328; on unless said; the same bits).
    signed: bool,
    /// Whether a long pass is computed by lanes (`"read_lanes"`, `Qwen36Node::set_read_lanes`; PERF-329; as the run, `--read-lanes`; the same bits).
    read_lanes: bool,
    /// How every user of the scenario draws its tokens (`"sample"`, as a request's, `sample_of`); the likeliest token unless said.
    sample: Choice,
}

/// The further parts at 7 bits.
#[derive(Clone, Copy, PartialEq)]
struct More {
    head: bool,
    router: bool,
    down: bool,
}

struct Args {
    model: Option<PathBuf>,
    bundle: Option<PathBuf>,
    nodes: usize,
    me: usize,
    hosts: Vec<String>,
    bind: String,
    base_port: u16,
    port_by_bit: bool,
    secret: [u8; 32],
    startup: Duration,
    threads: usize,
    placement: bool,
    parts: Option<IntParts>,
    more: More,
    split_embedding: bool,
    network: Network,
    guess: bool,
    /// What a conversation writing alone copies from what it read (`--no-copy-drafts`: nothing; else `COPY_DRAFTS`); a scenario's `"copy_drafts"` overrides it.
    copy_drafts: Option<(usize, usize)>,
    /// Whether to write with the draft head (`--no-draft`: not).
    draft: bool,
    /// Whether the ring times its rounds at its start and chooses (`--no-time-rounds`: a part a row and the built-in cost).
    time_rounds: bool,
    /// The most rows of a long read the draft head reads (`--draft-window`, 0: all of them); `None`: the node's own (8,192).
    draft_window: Option<usize>,
    attention: Attention,
    scenarios: Vec<Scenario>,
    converse: Option<String>,
    /// The PC's key a connection to the conversation port must offer first (`--converse-key-file`); none: the port takes requests from any program of this PC.
    converse_key: Option<String>,
    /// The most conversations a conversing node holds at once (`--conversations`).
    conversations: usize,
    /// For measurements: the most parts the rows of conversations written together are read in (`--together-parts`).
    together_parts: Option<usize>,
    /// For measurements: the rows of a piece of a text read beside turns that write (`--read-piece`).
    read_piece: Option<usize>,
    /// Whether long passes are computed by lanes (on unless `--no-read-lanes`, since the ring of PERF-335 measured it: a 4,000-token read 14 percent faster; `--read-lanes` says the default).
    read_lanes: bool,
    /// For measurements (`--time-sums`): before the scenarios, the sums alone, with no computing, under each scenario's network, by rows a message.
    time_sums: bool,
    /// Where this node writes and reads saved conversations (`--state-dir`); `None`: it saves none.
    state_dir: Option<PathBuf>,
    /// End when the standard input does (`--end-with-stdin`).
    end_with_stdin: bool,
    out: Option<PathBuf>,
}

/// A wire asked for; `None`: `auto`, the ring's to choose.
fn parse_wire(value: &str) -> Result<Option<Wire>> {
    match value {
        "auto" => Ok(None),
        "f16" => Ok(Some(Wire::F16)),
        "f32" => Ok(Some(Wire::F32)),
        "q8" => Ok(Some(Wire::Q8)),
        "int4" => Ok(Some(INT4)),
        other => Err(format!("the wire is auto, q8, int4, f16 or f32, not {other}").into()),
    }
}

fn wire_name(wire: Wire) -> &'static str {
    match wire {
        Wire::F16 => "f16",
        Wire::F32 => "f32",
        Wire::Q8 => "q8",
        Wire::Q6 => "q6",
        Wire::Q4 => "q4",
        wire if wire == INT4 => "int4",
        Wire::Fine(_) => "fine",
    }
}

/// `base`, `none` or the mask of `IntParts::from_mask` (1 experts, 2 linear attention, 4 shared expert, 8 full attention), with `@B` for the mixers' bits (4 to 7; 6 unless told).
fn parse_parts(value: &str) -> Result<Option<IntParts>> {
    let (mask, bits) = match value.split_once('@') {
        Some((mask, bits)) => (mask, bits.parse::<u8>()?),
        None => (value, 6),
    };
    if !(4..=7).contains(&bits) {
        return Err("the mixers' bits are 4 to 7".into());
    }
    let parts = match mask {
        "none" => return Ok(None),
        "base" => IntParts::BASE,
        mask => IntParts::from_mask(mask.parse()?),
    };
    Ok(Some(parts.with_mamba_bits(bits).with_attention_bits(bits)))
}

fn parse_more(value: &str) -> Result<More> {
    let mut more = More {
        head: false,
        router: false,
        down: false,
    };
    for part in value.split(',') {
        match part {
            "head" => more.head = true,
            "router" => more.router = true,
            "down" => more.down = true,
            "all" => {
                more = More {
                    head: true,
                    router: true,
                    down: true,
                }
            }
            "none" => {}
            other => {
                return Err(
                    format!("--more takes head, router, down, all or none, not {other}").into(),
                );
            }
        }
    }
    Ok(more)
}

fn parse_cache(value: &str) -> Result<CacheKind> {
    CacheKind::parse(value)
        .ok_or_else(|| format!("the cache is f32, bf16 or int8, not {value}").into())
}

fn parse_leave_out(share: f64) -> Result<f32> {
    if !(0. ..1.).contains(&share) {
        return Err("the share left out is from 0 to under 1".into());
    }
    Ok(share as f32)
}

fn token_ids(value: &Value, what: &str) -> Result<Vec<u32>> {
    value
        .as_array()
        .ok_or(format!("{what} is a list of token ids"))?
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| format!("{what} is a list of token ids").into())
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn scenario(
    item: &Value,
    run: Network,
    run_guess: bool,
    run_draft: bool,
    run_gate: bool,
    run_window: Option<usize>,
    run_attention: Attention,
    run_parts: Option<IntParts>,
    run_more: More,
    run_read_lanes: bool,
    run_copy: Option<(usize, usize)>,
) -> Result<Scenario> {
    let known = [
        "sample",
        "copy_brake",
        "copy_drafts",
        "read_lanes",
        "signed",
        "join",
        "join_after",
        "join_tokens",
        "read_piece",
        "lanes",
        "drafts_together",
        "heads_together",
        "packed",
        "pool_spin_us",
        "overlap_spin_us",
        "silent",
        "scatter",
        "hot_handoff",
        "wait_at_full",
        "defer_drafting",
        "others",
        "together_parts",
        "pin",
        "idle_s",
        "one_pass_rounding",
        "state_by_head",
        "split_join",
        "head_by_owners",
        "vector_rounding",
        "draft_window",
        "gate",
        "certainty",
        "time_parts",
        "time_sums",
        "time_rounds",
        "rto_min_us",
        "send_together",
        "round_parts",
        "draft",
        "drafts",
        "drafts_from",
        "overlap",
        "guess_from",
        "guess",
        "halving",
        "read_parts",
        "name",
        "prompt",
        "tokens",
        "stop",
        "wire",
        "int",
        "more",
        "read_ahead",
        "pieces",
        "window",
        "ack_every",
        "datagram",
        "min_datagrams",
        "busy_poll",
        "link",
        "threads",
        "radix",
        "attention_threads",
        "cache",
        "split_from",
        "leave_out",
    ];
    if let Some(other) = item
        .as_object()
        .ok_or("a scenario is a JSON object")?
        .keys()
        .find(|k| !known.contains(&k.as_str()))
    {
        return Err(format!("a scenario has no {other}").into());
    }
    let number = |key: &str| -> Result<Option<usize>> {
        match item.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => Ok(Some(
                v.as_u64().ok_or(format!("{key} is a number"))? as usize
            )),
        }
    };
    let mut network = run;
    if let Some(wire) = item.get("wire").and_then(Value::as_str) {
        network.ask_wire(parse_wire(wire)?);
    }
    if let Some(micros) = number("rto_min_us")? {
        network.rto_min_us = micros as u64;
    }
    if let Some(on) = item.get("send_together") {
        network.send_together = on.as_bool().ok_or("send_together is true or false")?;
    }
    if let Some(on) = item.get("read_ahead") {
        network.read_ahead = on.as_bool().ok_or("read_ahead is true or false")?;
    }
    network.pieces = number("pieces")?.unwrap_or(run.pieces);
    network.radix = number("radix")?.or(run.radix);
    if let Some(on) = item.get("halving") {
        network.halving = on.as_bool().ok_or("halving is true or false")?;
    }
    if let Some(on) = item.get("overlap") {
        network.overlap = Some(on.as_bool().ok_or("overlap is true or false")?);
    }
    network.read_parts = number("read_parts")?.unwrap_or(run.read_parts);
    network.window = number("window")?.or(run.window);
    network.ack_every = number("ack_every")?.or(run.ack_every);
    network.datagram = number("datagram")?.unwrap_or(run.datagram);
    network.min_datagrams = number("min_datagrams")?.unwrap_or(run.min_datagrams);
    network.busy_poll = number("busy_poll")?.map_or(run.busy_poll, |v| v as u32);
    if let Some(l) = item.get("link").filter(|l| !l.is_null()) {
        network.link = (
            l["mbps"].as_u64().ok_or("link needs mbps (0: no limit)")? as u32,
            l.get("mtu").and_then(Value::as_u64).unwrap_or(1500) as usize,
            l.get("switch").and_then(Value::as_bool).unwrap_or(false),
        );
        network.link_delay_us = l.get("delay_us").and_then(Value::as_u64).unwrap_or(0);
    }
    Ok(Scenario {
        name: item["name"]
            .as_str()
            .ok_or("a scenario needs a name")?
            .to_string(),
        prompt: token_ids(&item["prompt"], "the prompt")?,
        tokens: number("tokens")?.ok_or("a scenario needs tokens")?,
        stop: match item.get("stop") {
            None | Some(Value::Null) => Vec::new(),
            Some(stop) => token_ids(stop, "stop")?,
        },
        network,
        threads: number("threads")?,
        known: match item.get("guess_from") {
            None | Some(Value::Null) => Vec::new(),
            Some(ids) => token_ids(ids, "guess_from")?,
        },
        guess: match item.get("guess") {
            None | Some(Value::Null) => run_guess,
            Some(value) => value.as_bool().ok_or("guess is true or false")?,
        },
        draft: match item.get("draft") {
            None | Some(Value::Null) => run_draft,
            Some(value) => value.as_bool().ok_or("draft is true or false")?,
        },
        drafts_from: match item.get("drafts_from") {
            None | Some(Value::Null) => Vec::new(),
            Some(ids) => token_ids(ids, "drafts_from")?,
        },
        forced: number("drafts")?,
        round_parts: number("round_parts")?,
        time_rounds: match item.get("time_rounds") {
            None | Some(Value::Null) => false,
            Some(value) => value.as_bool().ok_or("time_rounds is true or false")?,
        },
        time_sums: match item.get("time_sums") {
            None | Some(Value::Null) => false,
            Some(value) => value.as_bool().ok_or("time_sums is true or false")?,
        },
        gate: match item.get("gate") {
            None | Some(Value::Null) => run_gate,
            Some(value) => value.as_bool().ok_or("gate is true or false")?,
        },
        draft_window: number("draft_window")?.or(run_window),
        split_join: match item.get("split_join") {
            None | Some(Value::Null) => true,
            Some(value) => value.as_bool().ok_or("split_join is true or false")?,
        },
        head_by_owners: match item.get("head_by_owners") {
            None | Some(Value::Null) => true,
            Some(value) => value.as_bool().ok_or("head_by_owners is true or false")?,
        },
        vector_rounding: match item.get("vector_rounding") {
            None | Some(Value::Null) => true,
            Some(value) => value.as_bool().ok_or("vector_rounding is true or false")?,
        },
        state_by_head: match item.get("state_by_head") {
            None | Some(Value::Null) => true,
            Some(value) => value.as_bool().ok_or("state_by_head is true or false")?,
        },
        idle_s: number("idle_s")?.map_or(Ok(0), |v| {
            if v <= 300 {
                Ok(v as u64)
            } else {
                Err("idle_s is 0 to 300")
            }
        })?,
        others: match item.get("others") {
            None | Some(Value::Null) => Vec::new(),
            Some(list) => list
                .as_array()
                .filter(|l| (1..=15).contains(&l.len()))
                .ok_or("others is 1 to 15 prompts")?
                .iter()
                .map(|p| token_ids(p, "another prompt"))
                .collect::<Result<_>>()?,
        },
        together_parts: number("together_parts")?,
        join: match item.get("join") {
            None | Some(Value::Null) => Vec::new(),
            Some(list) => token_ids(list, "the joining text")?,
        },
        join_after: number("join_after")?.unwrap_or(4),
        join_tokens: number("join_tokens")?.unwrap_or(8).max(1),
        read_piece: number("read_piece")?,
        sample: match item.get("sample") {
            None | Some(Value::Null) => Choice::GREEDY,
            Some(sample) => sample_of(sample)?,
        },
        read_lanes: match item.get("read_lanes") {
            None | Some(Value::Null) => run_read_lanes,
            Some(value) => value.as_bool().ok_or("read_lanes is true or false")?,
        },
        signed: match item.get("signed") {
            None | Some(Value::Null) => true,
            Some(value) => value.as_bool().ok_or("signed is true or false")?,
        },
        hot_handoff: match item.get("hot_handoff") {
            None | Some(Value::Null) => false,
            Some(value) => value.as_bool().ok_or("hot_handoff is true or false")?,
        },
        drafts_together: match item.get("drafts_together") {
            None | Some(Value::Null) => DRAFTS_TOGETHER,
            Some(value) => {
                let two: Vec<usize> = value
                    .as_array()
                    .filter(|a| a.len() == 2)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_u64().filter(|&n| n <= 3).map(|n| n as usize))
                            .collect()
                    })
                    .unwrap_or_default();
                match two[..] {
                    [two, three] => (two, three),
                    _ => {
                        return Err(
                            "drafts_together is [drafts of each of two, of each of three], 0 to 3"
                                .into(),
                        );
                    }
                }
            }
        },
        heads_together: match item.get("heads_together") {
            None | Some(Value::Null) => true,
            Some(value) => value.as_bool().ok_or("heads_together is true or false")?,
        },
        copy_brake: match item.get("copy_brake") {
            None | Some(Value::Null) => true,
            Some(value) => value.as_bool().ok_or("copy_brake is true or false")?,
        },
        copy_drafts: match item.get("copy_drafts") {
            None | Some(Value::Null) => run_copy,
            Some(Value::Bool(false)) => None,
            Some(value) => {
                let two: Vec<usize> = value
                    .as_array()
                    .filter(|a| a.len() == 2)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| {
                                v.as_u64()
                                    .filter(|&n| (1..=64).contains(&n))
                                    .map(|n| n as usize)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                match two[..] {
                    [matching, most] if most <= 15 => Some((matching, most)),
                    _ => return Err("copy_drafts is false, or [tokens that must agree, 1 to 64, the most drafts, 1 to 15]".into()),
                }
            }
        },
        lanes: match item.get("lanes") {
            None | Some(Value::Null) => true,
            Some(value) => value.as_bool().ok_or("lanes is true or false")?,
        },
        packed: match item.get("packed") {
            None | Some(Value::Null) => false,
            Some(value) => value.as_bool().ok_or("packed is true or false")?,
        },
        silent: match item.get("silent") {
            None | Some(Value::Null) => false,
            Some(value) => value.as_bool().ok_or("silent is true or false")?,
        },
        pool_spin_us: number("pool_spin_us")?
            .map(|v| v as u64)
            .filter(|&v| v <= 100_000),
        overlap_spin_us: number("overlap_spin_us")?
            .map(|v| v as u64)
            .filter(|&v| v <= 100_000),
        scatter: match item.get("scatter") {
            None | Some(Value::Null) => false,
            Some(value) => value.as_bool().ok_or("scatter is true or false")?,
        },
        wait_at_full: match item.get("wait_at_full") {
            None | Some(Value::Null) => false,
            Some(value) => value.as_bool().ok_or("wait_at_full is true or false")?,
        },
        defer_drafting: match item.get("defer_drafting") {
            None | Some(Value::Null) => true,
            Some(value) => value.as_bool().ok_or("defer_drafting is true or false")?,
        },
        pin: match item.get("pin") {
            None | Some(Value::Null) => false,
            Some(value) => value.as_bool().ok_or("pin is true or false")?,
        },
        one_pass_rounding: match item.get("one_pass_rounding") {
            None | Some(Value::Null) => true,
            Some(value) => value
                .as_bool()
                .ok_or("one_pass_rounding is true or false")?,
        },
        certainty: match item.get("certainty") {
            None | Some(Value::Null) => false,
            Some(value) => value.as_bool().ok_or("certainty is true or false")?,
        },
        time_parts: match item.get("time_parts") {
            None | Some(Value::Null) => false,
            Some(value) => value.as_bool().ok_or("time_parts is true or false")?,
        },
        attention: Attention {
            threads: number("attention_threads")?.unwrap_or(run_attention.threads),
            split_from: number("split_from")?.or(run_attention.split_from),
            cache: match item.get("cache") {
                None | Some(Value::Null) => run_attention.cache,
                Some(value) => parse_cache(value.as_str().ok_or("cache is f32, bf16 or int8")?)?,
            },
            leave_out: match item.get("leave_out") {
                None | Some(Value::Null) => run_attention.leave_out,
                Some(value) => parse_leave_out(value.as_f64().ok_or("leave_out is a number")?)?,
            },
        },
        parts: match item.get("int").and_then(Value::as_str) {
            Some(value) => parse_parts(value)?,
            None => run_parts,
        },
        more: match item.get("more").and_then(Value::as_str) {
            Some(value) => parse_more(value)?,
            None => run_more,
        },
    })
}

fn args() -> Result<Args> {
    let (mut model, mut bundle, mut nodes, mut me, mut hosts) =
        (None, None, None, None, Vec::new());
    let (mut bind, mut base_port, mut port_by_bit, mut startup) =
        (None::<String>, 47000_u16, false, 900_u64);
    let (mut secret_given, mut secret_file) = (None::<String>, None::<PathBuf>);
    let (mut threads, mut placement, mut parts, mut more, mut split_embedding) = (
        2_usize,
        true,
        Some(IntParts::BASE),
        More {
            head: true,
            router: true,
            down: true,
        },
        false,
    );
    let mut network = Network {
        rto_min_us: mesh_peer::udp_link::RTO_MIN.as_micros() as u64,
        send_together: true,
        wire: DEFAULT_WIRE,
        wire_auto: true,
        read_ahead: true,
        datagram: ETHERNET_PAYLOAD,
        min_datagrams: DEFAULT_MIN_DATAGRAMS,
        pieces: 1,
        radix: None,
        halving: true,
        overlap: None,
        read_parts: 4,
        window: None,
        ack_every: None,
        busy_poll: default_busy_poll_micros(),
        link: (0, 1500, false),
        link_delay_us: 0,
    };
    let (mut prompt, mut tokens, mut scenarios_path, mut converse, mut out) =
        (Vec::new(), 32_usize, None, None, None);
    let mut converse_key_file = None::<PathBuf>;
    let mut attention = Attention {
        threads: 0,
        cache: CacheKind::Int8,
        leave_out: 0.,
        split_from: None,
    };
    let mut guess = false;
    let mut draft = true;
    let mut gate = true;
    let mut copy = Some(COPY_DRAFTS);
    let mut draft_window: Option<usize> = None;
    let mut time_sums = false;
    let mut timed_rounds = true;
    let mut state_dir = None;
    let mut end_with_stdin = false;
    let mut conversations = 8_usize;
    let mut together_parts = None;
    let mut read_piece = None;
    let mut read_lanes = true;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--no-placement" => placement = false,
            "--no-read-ahead" => network.read_ahead = false,
            "--no-send-together" => network.send_together = false,
            "--no-halving" => network.halving = false,
            "--overlap" => network.overlap = Some(true),
            "--no-overlap" => network.overlap = Some(false),
            "--no-gate" => gate = false,
            "--no-copy-drafts" => copy = None,
            "--read-lanes" => read_lanes = true,
            "--no-read-lanes" => read_lanes = false,
            "--guess" => guess = true,
            "--no-draft" => draft = false,
            // the program that started this node (`qwen-ring-supervisor`) holds its standard input: when that program ends, however it ends, the node ends
            "--end-with-stdin" => end_with_stdin = true,
            "--time-sums" => time_sums = true,
            "--no-time-rounds" => timed_rounds = false,
            "--split-embedding" => split_embedding = true,
            "--exact" => {
                (parts, more, attention.cache) = (
                    None,
                    More {
                        head: false,
                        router: false,
                        down: false,
                    },
                    CacheKind::F32,
                );
                network.ask_wire(Some(Wire::F32));
            }
            _ => {
                let value = it.next().ok_or(format!("{flag} needs a value"))?;
                match flag.as_str() {
                    "--model" => model = Some(PathBuf::from(value)),
                    "--bundle" => bundle = Some(PathBuf::from(value)),
                    "--nodes" => nodes = Some(value.parse()?),
                    "--me" => me = Some(value.parse()?),
                    "--hosts" => hosts = value.split(',').map(str::to_string).collect(),
                    "--bind" => bind = Some(value),
                    "--base-port" => base_port = value.parse()?,
                    "--port-scheme" => {
                        port_by_bit = match value.as_str() {
                            "bit" => true,
                            "node" => false,
                            other => {
                                return Err(
                                    format!("--port-scheme is node or bit, not {other}").into()
                                );
                            }
                        };
                    }
                    "--secret" => secret_given = Some(value),
                    "--secret-file" => secret_file = Some(PathBuf::from(value)),
                    "--startup-secs" => startup = value.parse()?,
                    "--threads" => threads = value.parse()?,
                    "--draft-window" => draft_window = Some(value.parse()?),
                    "--attention-threads" => attention.threads = value.parse()?,
                    "--cache" => attention.cache = parse_cache(&value)?,
                    "--leave-out" => attention.leave_out = parse_leave_out(value.parse()?)?,
                    "--split-from" => attention.split_from = Some(value.parse()?),
                    "--int" => parts = parse_parts(&value)?,
                    "--more" => more = parse_more(&value)?,
                    "--wire" => network.ask_wire(parse_wire(&value)?),
                    "--datagram-bytes" => network.datagram = value.parse()?,
                    "--min-datagrams" => network.min_datagrams = value.parse()?,
                    "--pieces" => network.pieces = value.parse()?,
                    "--radix" => network.radix = Some(value.parse()?),
                    "--read-parts" => network.read_parts = value.parse()?,
                    "--window" => network.window = Some(value.parse()?),
                    "--ack-every" => network.ack_every = Some(value.parse()?),
                    "--busy-poll" => network.busy_poll = value.parse()?,
                    "--rto-min-us" => network.rto_min_us = value.parse()?,
                    "--link-mbps" => network.link.0 = value.parse()?,
                    "--link-mtu" => network.link.1 = value.parse()?,
                    "--link-switch" => network.link.2 = value.parse()?,
                    "--link-delay-us" => network.link_delay_us = value.parse()?,
                    "--scenarios" => scenarios_path = Some(value),
                    "--prompt" => {
                        prompt = value
                            .split(',')
                            .map(|t| t.trim().parse())
                            .collect::<std::result::Result<_, _>>()?
                    }
                    "--tokens" => tokens = value.parse()?,
                    "--converse" => converse = Some(value),
                    "--converse-key-file" => converse_key_file = Some(PathBuf::from(value)),
                    "--state-dir" => state_dir = Some(PathBuf::from(value)),
                    "--conversations" => {
                        conversations = value
                            .parse::<usize>()
                            .ok()
                            .filter(|n| (1..=256).contains(n))
                            .ok_or("--conversations is 1 to 256")?
                    }
                    "--together-parts" => {
                        together_parts = Some(
                            value
                                .parse::<usize>()
                                .ok()
                                .filter(|n| (1..=64).contains(n))
                                .ok_or("--together-parts is 1 to 64")?,
                        )
                    }
                    "--read-piece" => {
                        read_piece = Some(
                            value
                                .parse::<usize>()
                                .ok()
                                .filter(|n| (1..=1 << 20).contains(n))
                                .ok_or("--read-piece is 1 to 1048576")?,
                        )
                    }
                    "--out" => out = Some(PathBuf::from(value)),
                    other => return Err(format!("unknown flag {other}").into()),
                }
            }
        }
    }
    let nodes: usize = nodes.ok_or("--nodes")?;
    let me: usize = me.ok_or("--me")?;
    if !nodes.is_power_of_two() || me >= nodes {
        return Err("--nodes is a power of two and --me is below it".into());
    }
    if nodes > 1 && hosts.len() != nodes {
        return Err("--hosts lists the address of every node of the ring".into());
    }
    // without a secret the ring stays on this PC
    let with_secret = secret_given.is_some() || secret_file.is_some();
    let bind = ring_access::listens_on(bind, with_secret, hosts.get(me).map(String::as_str));
    let reached: Vec<String> = hosts
        .iter()
        .cloned()
        .chain((nodes > 1).then(|| bind.clone()))
        .collect();
    let secret = ring_access::secret(secret_given.as_deref(), secret_file.as_deref(), &reached)?;
    if secret_given.is_some() {
        complaint!(
            "node {me}: a --secret on the command line can be read in the list of processes; --secret-file keeps it out"
        );
    }
    // the requests of a conversation are not authenticated: they come from this PC only
    if let Some(address) = &converse {
        let mut resolved = address.to_socket_addrs()?.peekable();
        if resolved.peek().is_none() || !resolved.all(|a| a.ip().is_loopback()) {
            return Err(
                "--converse takes a loopback address: its requests come from this PC only".into(),
            );
        }
    }
    // with the PC's key a connection must offer it first (`ring_access::greeting`): another user's program of this PC, or one that only knows the port, is refused
    let converse_key = match converse_key_file {
        Some(file) if converse.is_some() => Some(
            ring_access::local_key(&file)
                .map_err(|e| format!("--converse-key-file {}: {e}", file.display()))?,
        ),
        Some(_) => return Err("--converse-key-file goes with --converse".into()),
        None => None,
    };
    // the scenarios after every flag: what they do not name is the run's
    let scenarios = if converse.is_some() {
        Vec::new()
    } else if let Some(path) = scenarios_path {
        let list: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        list.as_array()
            .ok_or("the scenarios are a JSON list")?
            .iter()
            .map(|item| {
                scenario(
                    item,
                    network,
                    guess,
                    draft,
                    gate,
                    draft_window,
                    attention,
                    parts,
                    more,
                    read_lanes,
                    copy,
                )
            })
            .collect::<Result<_>>()?
    } else {
        vec![Scenario {
            name: "run".to_string(),
            prompt,
            tokens,
            stop: Vec::new(),
            network,
            threads: None,
            guess,
            known: Vec::new(),
            draft,
            drafts_from: Vec::new(),
            forced: None,
            round_parts: None,
            time_rounds: false,
            time_sums: false,
            certainty: false,
            gate,
            draft_window,
            split_join: true,
            head_by_owners: true,
            vector_rounding: true,
            state_by_head: true,
            time_parts: false,
            one_pass_rounding: true,
            idle_s: 0,
            pin: false,
            others: Vec::new(),
            together_parts: None,
            hot_handoff: false,
            wait_at_full: false,
            defer_drafting: true,
            scatter: false,
            packed: false,
            pool_spin_us: None,
            overlap_spin_us: None,
            silent: false,
            lanes: true,
            drafts_together: DRAFTS_TOGETHER,
            heads_together: true,
            copy_drafts: copy,
            copy_brake: true,
            join: Vec::new(),
            join_after: 4,
            join_tokens: 8,
            read_piece: None,
            signed: true,
            read_lanes,
            attention,
            parts,
            more,
            sample: Choice::GREEDY,
        }]
    };
    if converse.is_none()
        && (scenarios.is_empty()
            || scenarios
                .iter()
                .any(|s| s.prompt.is_empty() || s.tokens == 0))
    {
        return Err("every scenario has a prompt of at least one token id and at least one token (or --converse ADDR)".into());
    }
    // the integer kernel stays once on a share: no scenario may ask for less than an earlier one, or for other bits
    let mut held: (Option<IntParts>, More) = (
        None,
        More {
            head: false,
            router: false,
            down: false,
        },
    );
    for s in &scenarios {
        let more = s.more;
        let fits = (held.0.is_none() || held.0 == s.parts)
            && (!held.1.head || more.head)
            && (!held.1.router || more.router)
            && (!held.1.down || more.down);
        if !fits {
            return Err(format!("scenario {}: the integer kernel stays on a share once there (BF16 scenarios first)", s.name).into());
        }
        held = (s.parts, more);
    }
    if std::iter::once(&network)
        .chain(scenarios.iter().map(|s| &s.network))
        .any(|n| !(n.radix() == 2 || (n.radix() == 4 && n.pieces == 1)))
    {
        return Err("--radix is 2 or 4, and 4 does not go with a message in pieces".into());
    }
    Ok(Args {
        model,
        bundle,
        nodes,
        me,
        hosts,
        bind,
        base_port,
        port_by_bit,
        secret,
        startup: Duration::from_secs(startup),
        threads,
        placement,
        parts,
        more,
        split_embedding,
        network,
        guess,
        draft,
        copy_drafts: copy,
        time_rounds: timed_rounds,
        draft_window,
        attention,
        scenarios,
        converse,
        converse_key,
        conversations,
        together_parts,
        read_piece,
        read_lanes,
        time_sums,
        state_dir,
        end_with_stdin,
        out,
    })
}

/// What every node of a ring must have alike: what changes the messages or the bits. (A node whose files do not split the attention, among nodes whose files do, would stop the ring at the split's length.)
fn settings_of(a: &Args, node: &Qwen36Node) -> String {
    let run = |parts: Option<IntParts>,
               more: More,
               attention: Attention,
               n: &Network,
               guess: bool| {
        let wire = if n.wire_auto {
            "auto"
        } else {
            wire_name(n.wire)
        };
        format!(
            "int={parts:?} more={},{},{} cache={} split_from={:?} leave_out={} wire={wire} radix={} halving={} overlap={:?} read_parts={} pieces={} together={} guess={guess}",
            more.head,
            more.router,
            more.down,
            attention.cache.name(),
            attention.split_from,
            attention.leave_out,
            n.radix(),
            n.halving,
            n.overlap,
            n.read_parts,
            n.pieces,
            n.send_together
        )
    };
    let scenarios: Vec<String> = a
        .scenarios
        .iter()
        .map(|s| {
            format!(
                "{} {:?} {} {:?} {} {:?} {:?} {:?} {}",
                s.name,
                s.prompt,
                s.tokens,
                s.stop,
                s.draft,
                s.drafts_from,
                s.forced,
                (
                    s.round_parts,
                    s.time_rounds,
                    s.time_sums,
                    s.certainty,
                    s.time_parts,
                    s.gate,
                    s.draft_window,
                    s.split_join,
                    s.state_by_head,
                    s.one_pass_rounding,
                    s.idle_s,
                    (
                        s.pin,
                        &s.others,
                        s.together_parts,
                        s.hot_handoff,
                        s.wait_at_full,
                        s.defer_drafting,
                        s.scatter,
                        (
                            s.packed,
                            s.pool_spin_us,
                            s.overlap_spin_us,
                            s.silent,
                            s.lanes,
                            (
                                &s.join,
                                s.join_after,
                                s.join_tokens,
                                s.read_piece,
                                s.signed,
                                s.read_lanes,
                                s.head_by_owners,
                                s.vector_rounding,
                                (
                                    s.drafts_together,
                                    (s.heads_together, s.copy_drafts, s.copy_brake, s.sample)
                                )
                            )
                        )
                    )
                ),
                run(s.parts, s.more, s.attention, &s.network, s.guess)
            )
        })
        .collect();
    format!(
        "{:?} attention split={} whole embedding table={} converse={} (conversations={} together parts={:?} read piece={:?} read lanes={}) draft head={} drafting={} copy drafts={:?} timed rounds={} draft window={:?} {} {scenarios:?}",
        node.config().blocks,
        node.attention_split(),
        node.embedding_bytes() == node.config().vocab * node.config().hidden * 2,
        a.converse.is_some(),
        a.conversations,
        a.together_parts,
        a.read_piece,
        a.read_lanes,
        node.has_draft_head(),
        a.draft,
        a.copy_drafts,
        a.time_rounds,
        a.draft_window,
        run(a.parts, a.more, a.attention, &a.network, a.guess)
    )
}

/// Stops the ring at its start unless every node was started as node 0 was.
fn agree(a: &Args, node: &Qwen36Node, exchange: &mut UdpExchange) -> Result<()> {
    let mine = settings_of(a, node)
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, b| {
            (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
    let first =
        first_nodes(mine, node, exchange).map_err(|e| exchange.describe_failure(a.me, e))?;
    if !all_nodes(first == mine, node, exchange).map_err(|e| exchange.describe_failure(a.me, e))? {
        let which = if first == mine {
            "another node was not started as node 0 was"
        } else {
            "this node was not started as node 0 was"
        };
        return Err(format!("the nodes must have the same node files, flags and scenarios: {which} (here the attention is {}, its cache {})", if node.attention_split() { "split" } else { "whole" }, a.attention.cache.name()).into());
    }
    Ok(())
}

/// Where the wire is the ring's to choose: times a token's sums on both integer wires with the run's network, and puts the choice, the same on every node, on the run and on every scenario that left it open.
fn choose_wire(
    a: &mut Args,
    node: &Qwen36Node,
    exchange: &mut UdpExchange,
) -> Result<Option<WireTimes>> {
    if !(a.network.wire_auto || a.scenarios.iter().any(|s| s.network.wire_auto)) {
        return Ok(None);
    }
    // a token being written: two sums a layer, of one row of the stream each
    let (values, sums) = (node.config().hidden, 2 * node.config().blocks.len());
    let times = wire_choice::time_wires(a.me, a.nodes, exchange, values, sums, (40, 5))
        .map_err(|e| exchange.describe_failure(a.me, e))?;
    let chosen = times.wire();
    for network in
        std::iter::once(&mut a.network).chain(a.scenarios.iter_mut().map(|s| &mut s.network))
    {
        if network.wire_auto {
            network.wire = chosen;
        }
    }
    if a.me == 0 {
        note!(
            "node 0: the ring writes on the {} wire: a token's {sums} sums take {:.2} ms on the 8-bit wire and {:.2} ms on the 4-bit one",
            wire_name(chosen),
            times.q8_ms,
            times.int4_ms
        );
    }
    Ok(Some(times))
}

/// `--time-sums`: what a sum of 1, 2, 4, 32, 256 and 1,024 rows of the stream takes on both integer wires with nothing computed in between, under each scenario's network; every node calls it at once.
fn time_sums(a: &Args, node: &mut Qwen36Node, exchange: &mut UdpExchange) -> Result<Vec<Value>> {
    let mut out = Vec::new();
    for s in &a.scenarios {
        set_network(&s.network, node, exchange)?;
        out.extend(time_sums_here(a, &s.name, node, exchange)?);
    }
    Ok(out)
}

/// The sums alone under the network as it is set (`time_sums`, and a scenario with `"time_sums": true`): by rows, where a sum's time goes, and the sums of a round with one draft in turn against in flight.
fn time_sums_here(
    a: &Args,
    name: &str,
    node: &Qwen36Node,
    exchange: &mut UdpExchange,
) -> Result<Vec<Value>> {
    let (values, mut out) = (node.config().hidden, Vec::new());
    {
        // 1 to 32 rows: a token's and a round's sums; 256 and 1,024: a part of a prompt's pass and a whole pass (PERF-303: what a prompt's sums take with nothing computed in between)
        for rows in [1, 2, 4, 32, 256, 1024] {
            let times =
                wire_choice::time_wires(a.me, a.nodes, exchange, rows * values, 1, (100, 5))
                    .map_err(|e| exchange.describe_failure(a.me, e))?;
            if a.me == 0 {
                note!(
                    "node 0: {name}: a sum of {rows} row(s) alone takes {:.0} us on the 8-bit wire and {:.0} us on the 4-bit one",
                    times.q8_ms * 1e3,
                    times.int4_ms * 1e3
                );
            }
            out.push(json!({"network": name, "rows": rows, "q8_us": times.q8_ms * 1e3, "int4_us": times.int4_ms * 1e3}));
        }
        // where the time of a sum goes, one row (a token's) and four rows (four packets of 1,436 bytes) on the 4-bit wire (`mesh_peer::udp_link::profile`)
        for rows in [1, 4] {
            let (steps, sums) = (mesh_peer::udp_link::profile::STEPS, 2_000_u32);
            let template: Vec<f32> = (0..rows * values)
                .map(|i| (i.wrapping_mul(7_919) % 2_001) as f32 / 1_000. - 1.)
                .collect();
            let mut work = template.clone();
            mesh_peer::udp_link::profile::take();
            mesh_peer::udp_link::profile::ON.store(true, std::sync::atomic::Ordering::Relaxed);
            let started = Instant::now();
            for _ in 0..sums {
                work.copy_from_slice(&template);
                butterfly_sum_wire(a.me, a.nodes, &mut work, exchange, wire_choice::INT4)
                    .map_err(|e| exchange.describe_failure(a.me, e))?;
            }
            let total = started.elapsed().as_secs_f64() * 1e6 / f64::from(sums);
            mesh_peer::udp_link::profile::ON.store(false, std::sync::atomic::Ordering::Relaxed);
            let parts = mesh_peer::udp_link::profile::take();
            if a.me == 0 {
                let said: Vec<String> = steps
                    .iter()
                    .zip(parts)
                    .map(|(step, (ns, times))| {
                        format!(
                            "{step} {:.1} us in {:.1} calls",
                            ns as f64 / 1e3 / f64::from(sums),
                            times as f64 / f64::from(sums)
                        )
                    })
                    .collect();
                note!(
                    "node 0: {name}: a sum of {rows} row(s) on the 4-bit wire takes {total:.1} us; of it {}",
                    said.join(", ")
                );
            }
            out.push(json!({"network": name, "profile_rows": rows, "profile_total_us": total, "steps_us": steps.iter().zip(parts).map(|(step, (ns, times))| json!({"step": step, "us": ns as f64 / 1e3 / f64::from(sums), "calls": times as f64 / f64::from(sums)})).collect::<Vec<_>>()}));
        }
        // the sums of a round as the pass makes them, 80 a row: one row and two (a round with one draft), with and without computing between them, in turn and in flight with each way of waiting; where the time of a sum goes in each
        let ways: [(&str, Option<Waiting>); 5] = [
            ("in turn", None),
            (
                "in flight, the first way (every link at every turn, the processor given away at once)",
                Some(Waiting::FIRST),
            ),
            (
                "in flight, every link at every turn, the processor kept 300 us",
                Some(Waiting {
                    serve_every: Duration::ZERO,
                    ..Waiting::default()
                }),
            ),
            (
                "in flight, every link every 100 us, the processor given away at once",
                Some(Waiting {
                    spin: Duration::ZERO,
                    ..Waiting::default()
                }),
            ),
            ("in flight, as a blocking wait", Some(Waiting::default())),
        ];
        for rows in [1_usize, 2] {
            for work_us in [0_u64, 80] {
                for (way, together) in &ways {
                    let repeats = 21_usize;
                    let sums = (repeats * rows * 80) as f64;
                    mesh_peer::udp_link::profile::take();
                    mesh_engine::overlapped::take_counts();
                    mesh_peer::udp_link::profile::ON
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                    let mut took = Vec::new();
                    for _ in 0..repeats {
                        took.push(rows_of_sums(
                            a.me,
                            a.nodes,
                            exchange,
                            values,
                            (rows, 80),
                            Duration::from_micros(work_us),
                            *together,
                        )?);
                    }
                    mesh_peer::udp_link::profile::ON
                        .store(false, std::sync::atomic::Ordering::Relaxed);
                    let steps = mesh_peer::udp_link::profile::take();
                    let (turns, looks, yields) = mesh_engine::overlapped::take_counts();
                    took.remove(0);
                    took.sort_by(f64::total_cmp);
                    let ms = took[took.len() / 2];
                    if a.me == 0 {
                        let said: Vec<String> = mesh_peer::udp_link::profile::STEPS
                            .iter()
                            .zip(steps)
                            .map(|(step, (ns, calls))| {
                                format!(
                                    "{step} {:.1} us in {:.0} calls",
                                    ns as f64 / 1e3 / sums,
                                    calls as f64 / sums
                                )
                            })
                            .collect();
                        note!(
                            "node 0: {name}: {rows} row(s) of 80 sums, {work_us} us of computing before each, {way}: {ms:.1} ms; a sum, of the whole run: {}; its thread's loop (in flight only): {:.0} turns, {:.1} looks at every link, {:.1} yields",
                            said.join(", "),
                            turns as f64 / sums,
                            looks as f64 / sums,
                            yields as f64 / sums
                        );
                    }
                    out.push(json!({"network": name, "rows_of_80_sums": {"rows": rows, "work_us": work_us, "way": way, "ms": ms, "turns_a_sum": turns as f64 / sums, "looks_a_sum": looks as f64 / sums, "yields_a_sum": yields as f64 / sums,
                        "a_sum_us": steps.iter().zip(mesh_peer::udp_link::profile::STEPS).map(|(&(ns, calls), step)| json!({"step": step, "us": ns as f64 / 1e3 / sums, "calls": calls as f64 / sums})).collect::<Vec<_>>()}}));
                }
            }
        }
    }
    Ok(out)
}

/// The sums of a round as the pass makes them: `rows` rows, `stages` sums each, a row's sum asked once its own sum of the stage before is back and it has computed for `work` (a busy wait here), the sums one after the
/// other (`None`) or in flight together (`sum_overlapped`, waiting as `Some` says). The milliseconds the whole takes.
fn rows_of_sums(
    me: usize,
    nodes: usize,
    exchange: &mut UdpExchange,
    values: usize,
    (rows, stages): (usize, usize),
    work: Duration,
    together: Option<Waiting>,
) -> Result<f64> {
    let template: Vec<f32> = (0..values)
        .map(|i| (i.wrapping_mul(7_919) % 2_001) as f32 / 1_000. - 1.)
        .collect();
    let radix = exchange.radix_for(2 * values);
    let started = Instant::now();
    std::thread::scope(|scope| -> Result<()> {
        let (ask, asked) = std::sync::mpsc::channel::<Vec<f32>>();
        let (answer, answered) = std::sync::mpsc::channel::<mesh_engine::Result<Vec<f32>>>();
        let link = &mut *exchange;
        scope.spawn(move || {
            if let Some(waiting) = together {
                sum_overlapped(
                    me,
                    nodes,
                    wire_choice::INT4,
                    radix,
                    waiting,
                    link,
                    asked,
                    answer,
                );
                return;
            }
            for mut v in asked {
                let done =
                    butterfly_sum_wire(me, nodes, &mut v, link, wire_choice::INT4).map(|()| v);
                let failed = done.is_err();
                if answer.send(done).is_err() || failed {
                    break;
                }
            }
        });
        let compute = || {
            let from = Instant::now();
            while from.elapsed() < work {
                std::hint::spin_loop();
            }
        };
        for _ in 0..rows {
            compute();
            ask.send(template.clone())?;
        }
        for _ in 1..stages {
            for _ in 0..rows {
                answered.recv()??;
                compute();
                ask.send(template.clone())?;
            }
        }
        for _ in 0..rows {
            answered.recv()??;
        }
        drop(ask);
        Ok(())
    })?;
    Ok(started.elapsed().as_secs_f64() * 1e3)
}

/// Rounds of the draft head timed on the network as it is set, on the wire `wire`, and the choice kept (`Qwen36Node::time_rounds`); the node 0 says it.
fn time_rounds(
    a: &Args,
    node: &mut Qwen36Node,
    exchange: &mut UdpExchange,
    wire: Wire,
) -> Result<Value> {
    let started = Instant::now();
    let Some(times) = node
        .time_rounds(exchange, wire, 11)
        .map_err(|e| exchange.describe_failure(a.me, e))?
    else {
        return Ok(Value::Null);
    };
    let ways: Vec<String> = times
        .parts
        .iter()
        .enumerate()
        .map(|(k, &p)| {
            format!(
                "{} draft(s): {}{} ({:.1} ms)",
                k + 1,
                if p == 1 {
                    "one message".to_string()
                } else if p == k + 2 {
                    "a part a row".to_string()
                } else {
                    format!("{p} parts")
                },
                if times.flight[k] {
                    ", the sums in flight together"
                } else {
                    ""
                },
                times.round_ms[k]
            )
        })
        .collect();
    if a.me == 0 {
        note!(
            "node 0: rounds timed in {:.1} s: a token alone {:.1} ms; {}; a draft costs {:.2} of a token",
            started.elapsed().as_secs_f64(),
            times.plain_ms,
            ways.join(", "),
            times.draft_cost
        );
    }
    Ok(
        json!({"plain_ms": times.plain_ms, "parts": times.parts, "flight": times.flight, "round_ms": times.round_ms, "draft_cost": times.draft_cost, "seconds": started.elapsed().as_secs_f64()}),
    )
}

/// The resident set of this process in MiB (Linux; 0 where it is not known).
fn rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        })
        .map_or(0., |kib| kib / 1024.)
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

/// Every node waits here for all the others (a butterfly of one value that must sum to the number of nodes), for up to `patience`, then the links go back to their short patience.
fn barrier(me: usize, nodes: usize, exchange: &mut UdpExchange, patience: Duration) -> Result<f64> {
    let started = Instant::now();
    exchange.set_give_up(patience);
    let mut one = [1_f32];
    butterfly_sum_wire(me, nodes, &mut one, exchange, Wire::F32)
        .map_err(|e| exchange.describe_failure(me, e))?;
    if one[0] != nodes as f32 {
        return Err("the nodes did not all join the ring".into());
    }
    exchange.set_give_up(PATIENCE);
    Ok(started.elapsed().as_secs_f64())
}

/// Puts the network of a scenario (or the run's) on the links and the node.
fn set_network(n: &Network, node: &mut Qwen36Node, exchange: &mut UdpExchange) -> Result<()> {
    node.set_read_ahead(n.read_ahead);
    exchange.set_datagram_payload(n.datagram)?;
    exchange.set_min_datagrams(n.min_datagrams)?;
    exchange.set_pieces(n.pieces)?;
    exchange.set_radix(n.radix())?;
    exchange.set_halving(n.halving);
    // the link allows it; whether a round's rows use it is the node's choice, or this scenario's
    exchange.set_overlapping(true);
    node.set_round_flight(n.overlap);
    exchange.set_send_together(n.send_together);
    exchange.set_rto_min(Duration::from_micros(n.rto_min_us));
    node.set_read_parts(n.read_parts);
    let (window, ack_every) = default_window(n.datagram);
    exchange.set_window(n.window.unwrap_or(window))?;
    exchange.set_ack_every(n.ack_every.unwrap_or(ack_every));
    // best effort: refused where the system has no such option or this user may not set it
    let _ = exchange.set_busy_poll(n.busy_poll);
    exchange.set_link_delay(Duration::from_micros(n.link_delay_us));
    if !exchange.set_link_limit(n.link.0, n.link.1, n.link.2)? {
        return Err("a link refused the network card".into());
    }
    Ok(())
}

fn network_json(n: &Network) -> Value {
    let (window, ack_every) = default_window(n.datagram);
    json!({
        "wire": wire_name(n.wire), "read_ahead": n.read_ahead, "datagram": n.datagram, "min_datagrams": n.min_datagrams, "pieces": n.pieces, "radix": n.radix(), "halving": n.halving, "overlap": n.overlap, "read_parts": n.read_parts, "window": n.window.unwrap_or(window), "ack_every": n.ack_every.unwrap_or(ack_every), "send_together": n.send_together, "rto_min_us": n.rto_min_us,
        "busy_poll_micros": n.busy_poll, "link": {"mbps": n.link.0, "mtu": n.link.1, "switch": n.link.2, "delay_us": n.link_delay_us},
    })
}

/// The mean milliseconds a pass of each part.
fn times_json(t: &Qwen36Times) -> Value {
    let ms = |d: Duration| d.as_secs_f64() * 1e3 / t.passes.max(1) as f64;
    json!({"passes": t.passes, "in_parts": t.in_parts, "rows": t.rows, "total": ms(t.total), "embed": ms(t.embed), "mixer": ms(t.mixer), "experts": ms(t.experts), "exchange": ms(t.exchange), "summing": ms(t.summing), "sums": t.sums / t.passes.max(1), "head": ms(t.head), "argmax": ms(t.argmax), "draft": ms(t.draft), "kept": ms(t.kept)})
}

fn waits_json(waits: &(u32, Vec<SlowWait>)) -> Value {
    let first: Vec<Value> = waits.1.iter().map(|w| json!({"swap": w.swap, "partner": w.partner, "ms": w.millis, "retransmitted": w.retransmitted, "duplicates": w.duplicates, "ahead": w.ahead})).collect();
    json!({"count": waits.0, "first": first})
}

/// What a split attention left out: the share of the weights kept and of the groups of positions whose values were read (`null` where nothing was left out).
fn tally_json(tally: &AttentionTally) -> Value {
    if tally.weights == 0 {
        return Value::Null;
    }
    json!({"weights_kept": tally.kept as f64 / tally.weights as f64, "values_read": tally.read as f64 / tally.groups.max(1) as f64})
}

/// How the full attention runs, on an empty sequence.
fn set_attention(node: &mut Qwen36Node, attention: Attention) -> Result<()> {
    node.set_attention_threads(attention.threads);
    node.set_cache_kind(attention.cache)?;
    if node.attention_split() {
        node.set_attention_split_from(attention.split_from.unwrap_or(SPLIT_ATTENTION_AFTER))?;
        node.set_attention_skip(attention.leave_out)?;
    } else if attention.split_from.is_some() || attention.leave_out > 0. {
        return Err("--split-from and --leave-out need node files that split the attention (qwen36-ring-bundle --split-attention)".into());
    }
    Ok(())
}

/// The processor time this process has used, in seconds (Linux; `None` where `/proc` does not say).
fn cpu_seconds() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // after the name, in parentheses and possibly with spaces: the state and ten more, then the user's and the system's time in hundredths of a second
    let mut fields = stat.rsplit_once(')')?.1.split_whitespace().skip(11);
    let (user, system): (u64, u64) = (fields.next()?.parse().ok()?, fields.next()?.parse().ok()?);
    Some((user + system) as f64 / 100.)
}

/// The processor cores this process kept busy, on average, from `before` (`cpu_seconds`) over `wall`.
fn cores_since(before: Option<f64>, wall: Duration) -> Option<f64> {
    Some((cpu_seconds()? - before?) / wall.as_secs_f64().max(1e-9))
}

/// What the machine did, for finding out why the same scenario runs slower at one point of a run than at another (Linux; zero where a file is absent): this process's page faults and processor time, the whole
/// machine's busy and stolen processor time, and the kernel's huge-page counters.
#[derive(Clone, Default)]
struct MachineNow {
    /// The network's interrupts and received-packet work so far, by processor.
    net_irqs: Vec<u64>,
    net_rx: Vec<u64>,
    minor: u64,
    major: u64,
    process_s: f64,
    busy_s: f64,
    steal_s: f64,
    thp_fault: u64,
    thp_collapse: u64,
    compact_stall: u64,
}

/// When the program started.
static STARTED: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

fn file_text(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

/// The first number after `name` on the line of `text` that starts with it.
fn line_number(text: &str, name: &str) -> u64 {
    text.lines()
        .find_map(|l| {
            l.strip_prefix(name)?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
        .unwrap_or(0)
}

fn machine_now() -> MachineNow {
    let mut m = MachineNow::default();
    if let Some((_, rest)) = file_text("/proc/self/stat").rsplit_once(')') {
        let f: Vec<u64> = rest
            .split_whitespace()
            .map(|v| v.parse().unwrap_or(0))
            .collect();
        if f.len() > 12 {
            (m.minor, m.major, m.process_s) = (f[7], f[9], (f[11] + f[12]) as f64 / 100.);
        }
    }
    if let Some(line) = file_text("/proc/stat").lines().next() {
        let f: Vec<u64> = line
            .split_whitespace()
            .skip(1)
            .filter_map(|v| v.parse().ok())
            .collect();
        if f.len() > 7 {
            (m.busy_s, m.steal_s) = (
                (f[0] + f[1] + f[2] + f[5] + f[6] + f[7]) as f64 / 100.,
                f[7] as f64 / 100.,
            );
        }
    }
    (m.net_irqs, m.net_rx) = (
        by_processor(&file_text("/proc/interrupts"), |l| l.contains("-Tx-Rx-")),
        by_processor(&file_text("/proc/softirqs"), |l| {
            l.trim_start().starts_with("NET_RX:")
        }),
    );
    let vm = file_text("/proc/vmstat");
    (m.thp_fault, m.thp_collapse, m.compact_stall) = (
        line_number(&vm, "thp_fault_alloc "),
        line_number(&vm, "thp_collapse_alloc "),
        line_number(&vm, "compact_stall "),
    );
    m
}

/// The counts by processor of the lines `which` takes of `/proc/interrupts` or `/proc/softirqs` (after the line's name, one count a processor), added up.
fn by_processor(text: &str, which: impl Fn(&str) -> bool) -> Vec<u64> {
    let processors = text.lines().next().map_or(0, |l| {
        l.split_whitespace()
            .filter(|w| w.starts_with("CPU"))
            .count()
    });
    let mut sum = vec![0_u64; processors];
    for line in text.lines().skip(1).filter(|l| which(l)) {
        for (total, count) in sum.iter_mut().zip(
            line.split_whitespace()
                .skip(1)
                .map_while(|w| w.parse::<u64>().ok()),
        ) {
            *total += count;
        }
    }
    sum
}

/// Where the pieces of work of each role ran while a scenario wrote (`mesh_engine::cores`).
fn cores_json(pinned: bool) -> Value {
    let roles = mesh_engine::cores::take();
    let names = ["caller", "worker1", "worker2", "worker3", "exchange"];
    json!({"pinned": pinned, "allowed": mesh_engine::cores::allowed(), "roles": roles.iter().zip(names).map(|(r, name)| json!({"role": name, "pieces": r.pieces, "busy_ms": r.busy_ns as f64 / 1e6, "on_cpu": r.on_cpu, "beside_exchange": r.beside_exchange})).collect::<Vec<_>>()})
}

/// What changed since `before` over `wall`, and how the machine stands now.
fn machine_json(before: MachineNow, wall: Duration) -> Value {
    let now = machine_now();
    let first = |path: &str| {
        file_text(path)
            .split_whitespace()
            .next()
            .and_then(|v| v.parse::<f64>().ok())
    };
    let grew = |now: &[u64], before: &[u64]| {
        now.iter()
            .zip(before)
            .map(|(n, b)| n.saturating_sub(*b))
            .collect::<Vec<_>>()
    };
    json!({
        "net_irqs": grew(&now.net_irqs, &before.net_irqs), "net_rx_softirqs": grew(&now.net_rx, &before.net_rx),
        "since_start_s": STARTED.get().map(|s| s.elapsed().as_secs_f64()), "uptime_s": first("/proc/uptime"), "load_1m": first("/proc/loadavg"),
        "thp": file_text("/sys/kernel/mm/transparent_hugepage/enabled").trim(), "anon_huge_kib": line_number(&file_text("/proc/self/smaps_rollup"), "AnonHugePages:"),
        "writing": {"wall_s": wall.as_secs_f64(), "minor_faults": now.minor - before.minor, "major_faults": now.major - before.major, "process_cpu_s": now.process_s - before.process_s,
            "machine_busy_s": now.busy_s - before.busy_s, "steal_s": now.steal_s - before.steal_s, "thp_fault_alloc": now.thp_fault - before.thp_fault, "thp_collapse_alloc": now.thp_collapse - before.thp_collapse,
            "compact_stall": now.compact_stall - before.compact_stall},
    })
}

/// The rounds that copied their drafts (`Qwen36Node::take_copy_tally`).
fn copied_json((rounds, drafts, taken): (u64, u64, u64)) -> Value {
    json!({"rounds": rounds, "drafts": drafts, "taken": taken})
}

/// The rounds of writing by the drafts they read (each: drafts, ms, tokens written): how many, their tokens and median time.
fn by_drafts_json(rounds: &[(usize, f64, usize)]) -> Value {
    let mut out = serde_json::Map::new();
    for drafts in rounds
        .iter()
        .map(|r| r.0)
        .collect::<std::collections::BTreeSet<_>>()
    {
        let of: Vec<&(usize, f64, usize)> = rounds.iter().filter(|r| r.0 == drafts).collect();
        let mut times: Vec<f64> = of.iter().map(|r| r.1).collect();
        times.sort_by(f64::total_cmp);
        out.insert(drafts.to_string(), json!({"rounds": of.len(), "tokens": of.iter().map(|r| r.2).sum::<usize>(), "ms_p50": quantile(&times, 0.5)}));
    }
    Value::Object(out)
}

/// A ring whose sums are answered with zeros at once (`"silent"`): a node computes as in a ring with no network; the cuts of a message (`radix_for`, `overlaps`) are the run's.
struct Silent {
    radix: usize,
}

impl mesh_engine::allreduce::Exchange for Silent {
    fn swap(&mut self, _: usize, _: &[f32], recv: &mut [f32]) -> mesh_engine::Result<()> {
        recv.fill(0.);
        Ok(())
    }
    fn radix_for(&self, bytes: usize) -> usize {
        if bytes <= mesh_peer::udp_exchange::RADIX_MAX_BYTES {
            self.radix
        } else {
            2
        }
    }
    fn swap_group(
        &mut self,
        _: &[usize],
        _: Wire,
        _: &[u8],
        _: &[f32],
        received: &mut [f32],
    ) -> mesh_engine::Result<()> {
        received.fill(0.);
        Ok(())
    }
    fn overlaps(&self, bytes: usize) -> bool {
        bytes <= mesh_peer::udp_exchange::RADIX_MAX_BYTES
    }
    fn poll_piece(
        &mut self,
        _: usize,
        bytes: &mut [u8],
        filled: &mut usize,
    ) -> mesh_engine::Result<bool> {
        bytes[*filled..].fill(0);
        *filled = bytes.len();
        Ok(true)
    }
    fn send_piece(&mut self, _: usize, _: &[u8]) -> mesh_engine::Result<()> {
        Ok(())
    }
    fn recv_piece(&mut self, _: usize, bytes: &mut [u8]) -> mesh_engine::Result<()> {
        bytes.fill(0);
        Ok(())
    }
    fn swap_packed(&mut self, _: usize, _: &[u8], recv: &mut [u8]) -> mesh_engine::Result<()> {
        recv.fill(0);
        Ok(())
    }
}

/// A scenario of several users at once (`"others"`): each reads its prompt and writes one token in turn, then all write together (`Qwen36Conversations::write_together`) until each has the scenario's tokens, with no
/// stop. The result holds every user's stream (`"streams"`; `"tokens"` all of them one after the other), the tokens a second of all the users together while writing and of each, and where a pass went.
fn run_together(
    a: &Args,
    s: &Scenario,
    node: &mut Qwen36Node,
    exchange: &mut UdpExchange,
    timed: Value,
) -> Result<Value> {
    let prompts: Vec<&[u32]> = std::iter::once(&s.prompt[..])
        .chain(s.others.iter().map(Vec::as_slice))
        .collect();
    let users = prompts.len();
    node.set_together_parts(s.together_parts);
    node.set_scatter_together(s.scatter);
    node.set_lanes(s.lanes);
    node.set_drafts_together(s.drafts_together.0, s.drafts_together.1);
    node.set_heads_together(s.heads_together);
    let mut held = Qwen36Conversations::new(PASS_ROWS, false, users);
    let wire = s.network.wire;
    let _ = node.take_times();
    let _ = exchange.take_slow_waits();
    let before = exchange.link_totals();
    let mut streams: Vec<Vec<u32>> = vec![Vec::new(); users];
    let reading = Instant::now();
    // silent: every sum answered with zeros, so that the node computes alone; the tokens mean nothing and are not kept
    let mut silent = s.silent.then(|| Silent {
        radix: s.network.radix(),
    });
    for (k, prompt) in prompts.iter().enumerate() {
        held.switch(node, k)?;
        node.set_choice(s.sample);
        match silent.as_mut() {
            Some(link) => held
                .talk()
                .reply(node, prompt, 1, &[], link, wire, &mut |t| {
                    streams[k].push(t)
                })?,
            None => held
                .talk()
                .reply(node, prompt, 1, &[], exchange, wire, &mut |t| {
                    streams[k].push(t)
                })
                .map_err(|e| exchange.describe_failure(a.me, e))?,
        };
    }
    held.switch(node, 0)?;
    let prefill_ms = reading.elapsed().as_secs_f64() * 1e3;
    let prefill = node.take_times();
    let which: Vec<(usize, usize)> = (0..users).map(|k| (k, s.tokens - 1)).collect();
    // how often the drafts of users writing together were taken
    node.set_certainty(s.drafts_together != (0, 0));
    let (writing, cpu) = (Instant::now(), cpu_seconds());
    match silent.as_mut() {
        Some(link) => held.write_together(node, &which, &[], link, wire, &mut |k, t| {
            streams[k].push(t)
        })?,
        None => held
            .write_together(node, &which, &[], exchange, wire, &mut |k, t| {
                streams[k].push(t)
            })
            .map_err(|e| exchange.describe_failure(a.me, e))?,
    };
    if s.silent {
        streams.iter_mut().for_each(Vec::clear);
    }
    let write_ms = writing.elapsed().as_secs_f64() * 1e3;
    let decode_cpu_cores = cores_since(cpu, writing.elapsed());
    let decode = node.take_times();
    let waits = exchange.take_slow_waits();
    let after = exchange.link_totals();
    node.set_together_parts(None);
    node.set_scatter_together(false);
    node.set_lanes(true);
    let judged = node.take_certainties();
    node.set_certainty(false);
    node.set_drafts_together(DRAFTS_TOGETHER.0, DRAFTS_TOGETHER.1);
    node.set_heads_together(true);
    node.reset();
    let written = users * (s.tokens - 1);
    let prompt_tokens: usize = prompts.iter().map(|p| p.len()).sum();
    Ok(json!({
        "name": s.name, "users": users, "sample": sample_json(s.sample), "together_parts": s.together_parts, "scatter": s.scatter, "silent": s.silent, "packed": s.packed, "lanes": s.lanes, "drafts_together": [s.drafts_together.0, s.drafts_together.1], "heads_together": s.heads_together, "drafts_verified": judged.len(), "drafts_taken": judged.iter().filter(|j| j.2).count(), "network": network_json(&s.network), "streams": &streams, "tokens": streams.concat(),
        // a writer left alone copies too
        "copy_drafts": s.copy_drafts.map(|(matching, most)| [matching, most]), "copy_brake": s.copy_brake, "copied": copied_json(node.take_copy_tally()),
        "prompt_tokens": prompt_tokens, "prefill_ms": prefill_ms, "prefill_tokens_per_second": prompt_tokens as f64 * 1e3 / prefill_ms, "prefill_per_pass_ms": times_json(&prefill),
        "write_ms": write_ms, "written": written, "tokens_per_second": written as f64 * 1e3 / write_ms.max(1e-9), "tokens_per_second_each": (s.tokens - 1) as f64 * 1e3 / write_ms.max(1e-9),
        "decode_passes": decode.passes, "decode_ms": {"p50": write_ms / decode.passes.max(1) as f64}, "tokens_a_pass": written as f64 / decode.passes.max(1) as f64, "per_pass_ms": times_json(&decode), "decode_cpu_cores": decode_cpu_cores,
        "round_choice": {"parts_for_1_2_3_drafts": node.round_choice().0, "flight_for_1_2_3_drafts": node.round_flights(), "draft_cost": node.round_choice().1, "timed": timed},
        "draft_head": node.drafts(), "decode_slow_waits": waits_json(&waits),
        "links_delta": {"sent": after.sent - before.sent, "delivered": after.delivered - before.delivered, "retransmitted": after.retransmitted - before.retransmitted, "duplicates": after.duplicates - before.duplicates},
    }))
}

/// A scenario of a long text that joins while users write (`"join"`): each user reads its prompt and writes one token, then all are served as turns writing `tokens - 1` more each; before the step `join_after` the
/// text is taken up, read in pieces beside them (node 0 says which steps read, as in a conversation) and written on for `join_tokens`. Every stream (`"streams"`, the joining one last), how fast the text was read
/// (from its taking up to its first token), the users' tokens a second together before, during and after that, and their longest wait between two tokens while it was read.
fn run_join(
    a: &Args,
    s: &Scenario,
    node: &mut Qwen36Node,
    exchange: &mut UdpExchange,
    timed: Value,
) -> Result<Value> {
    let prompts: Vec<&[u32]> = std::iter::once(&s.prompt[..])
        .chain(s.others.iter().map(Vec::as_slice))
        .collect();
    let users = prompts.len();
    node.set_together_parts(s.together_parts);
    node.set_lanes(s.lanes);
    node.set_drafts_together(s.drafts_together.0, s.drafts_together.1);
    node.set_heads_together(s.heads_together);
    let mut held = Qwen36Conversations::new(PASS_ROWS, false, users + 1);
    if let Some(rows) = s.read_piece {
        held.set_read_piece(rows);
    }
    let wire = s.network.wire;
    let _ = node.take_times();
    let _ = exchange.take_slow_waits();
    let before = exchange.link_totals();
    let mut streams: Vec<Vec<u32>> = vec![Vec::new(); users + 1];
    for (k, prompt) in prompts.iter().enumerate() {
        held.switch(node, k)?;
        node.set_choice(s.sample);
        held.talk()
            .reply(node, prompt, 1, &[], exchange, wire, &mut |t| {
                streams[k].push(t)
            })
            .map_err(|e| exchange.describe_failure(a.me, e))?;
    }
    held.switch(node, 0)?;
    for k in 0..users {
        held.take_up(
            node,
            k,
            &[],
            s.tokens.saturating_sub(1).max(1),
            &[],
            s.sample,
        )?;
    }
    let _ = node.take_times();
    let began = Instant::now();
    let since = || began.elapsed().as_secs_f64() * 1e3;
    // (milliseconds at a step's end, the tokens the users wrote in it)
    let mut steps: Vec<(f64, usize)> = Vec::new();
    let (mut joined, mut first) = (None, None);
    while held.serving() > 0 {
        if steps.len() == s.join_after && joined.is_none() {
            held.take_up(node, users, &s.join, s.join_tokens, &[], s.sample)?;
            joined = Some(since());
        }
        let mine = (a.me == 0).then(|| Command::Step {
            read: held.read_due(),
        });
        let said = share_command(a.me, a.nodes, mine.as_ref(), exchange)
            .map_err(|e| exchange.describe_failure(a.me, e))?;
        let Command::Step { read } = said else {
            return Err("the first node said something else than a step".into());
        };
        let (mut by_users, mut by_text) = (0, 0);
        held.serve_step(node, read, exchange, wire, &mut |k, t| {
            streams[k].push(t);
            if k < users {
                by_users += 1
            } else {
                by_text += 1
            }
        })
        .map_err(|e| exchange.describe_failure(a.me, e))?;
        if by_text > 0 && first.is_none() {
            first = Some(since());
        }
        steps.push((since(), by_users));
    }
    let (Some(joined), Some(first)) = (joined, first) else {
        return Err(format!(
            "scenario {}: the users ended before the text joined",
            s.name
        )
        .into());
    };
    let decode = node.take_times();
    let waits = exchange.take_slow_waits();
    let after = exchange.link_totals();
    node.set_together_parts(None);
    node.set_drafts_together(DRAFTS_TOGETHER.0, DRAFTS_TOGETHER.1);
    node.set_heads_together(true);
    node.reset();
    let rate = |from: f64, to: f64| {
        let tokens: usize = steps
            .iter()
            .filter(|(at, _)| *at > from && *at <= to)
            .map(|(_, n)| n)
            .sum();
        tokens as f64 * 1e3 / (to - from).max(1e-9)
    };
    // the end of the last step in which a user wrote
    let last = steps
        .iter()
        .rev()
        .find(|(_, n)| *n > 0)
        .map_or(first, |(at, _)| *at)
        .max(first);
    // the longest wait of the users for their next token while the text was read, counted from its taking up for the first; nothing is waited for once they have ended
    let (mut pause, mut since_token) = (0_f64, joined);
    for &(at, _) in steps.iter().filter(|(at, n)| *at > joined && *n > 0) {
        if since_token <= first {
            pause = pause.max(at - since_token);
        }
        since_token = at;
    }
    Ok(json!({
        "name": s.name, "users": users, "sample": sample_json(s.sample), "lanes": s.lanes, "drafts_together": [s.drafts_together.0, s.drafts_together.1], "heads_together": s.heads_together, "network": network_json(&s.network), "streams": &streams, "tokens": streams.concat(),
        "join_rows": s.join.len(), "join_after": s.join_after, "read_piece": s.read_piece, "steps": steps.len(), "copy_drafts": s.copy_drafts.map(|(matching, most)| [matching, most]), "copy_brake": s.copy_brake, "copied": copied_json(node.take_copy_tally()),
        "join_ms": first - joined, "read_tokens_per_second": s.join.len() as f64 * 1e3 / (first - joined).max(1e-9),
        "users_tokens_per_second_before": rate(0., joined), "users_tokens_per_second_during": rate(joined, first), "users_tokens_per_second_after": rate(first, last),
        "users_longest_wait_ms": pause, "per_step_ms": steps.iter().map(|(at, n)| json!([at, n])).collect::<Vec<_>>(),
        "per_pass_ms": times_json(&decode), "decode_slow_waits": waits_json(&waits),
        "round_choice": {"parts_for_1_2_3_drafts": node.round_choice().0, "flight_for_1_2_3_drafts": node.round_flights(), "draft_cost": node.round_choice().1, "timed": timed},
        "draft_head": node.drafts(),
        "links_delta": {"sent": after.sent - before.sent, "delivered": after.delivered - before.delivered, "retransmitted": after.retransmitted - before.retransmitted, "duplicates": after.duplicates - before.duplicates},
    }))
}

/// One scenario: the prompt, then the continuation a token a pass; what was measured.
fn run_scenario(
    a: &Args,
    s: &Scenario,
    node: &mut Qwen36Node,
    exchange: &mut UdpExchange,
) -> Result<Value> {
    set_network(&s.network, node, exchange)?;
    node.reset();
    // kept by the node through its going back, and by every conversation a scenario of users takes up
    node.set_choice(s.sample);
    set_attention(node, s.attention)?;
    node.set_drafting(s.draft)?;
    node.set_gating(s.gate);
    node.set_draft_window(s.draft_window);
    node.set_split_join(s.split_join);
    node.set_catch_up_by_owners(s.head_by_owners);
    mesh_engine::fine::set_vector_rounding(s.vector_rounding);
    mesh_engine::qwen36::set_state_by_head(s.state_by_head);
    mesh_engine::fine::set_one_pass_rounding(s.one_pass_rounding);
    mesh_engine::overlapped::set_hot_handoff(s.hot_handoff);
    mesh_engine::intmat::set_packed(s.packed);
    mesh_engine::intmat::set_signed(s.signed);
    node.set_read_lanes(s.read_lanes);
    mesh_engine::set_pool_spin(s.pool_spin_us);
    node.set_overlap_spin(s.overlap_spin_us);
    node.set_wait_at_full(s.wait_at_full);
    node.set_defer_drafting(s.defer_drafting);
    mesh_engine::cores::set_pinned(s.pin);
    mesh_engine::cores::apply(0);
    node.set_forced_drafts(s.forced);
    node.set_round_parts(s.round_parts);
    node.set_copy_drafts(s.copy_drafts);
    node.set_copy_brake(s.copy_brake);
    let _ = node.take_copy_tally();
    let timed = if s.time_rounds {
        time_rounds(a, node, exchange, s.network.wire)?
    } else {
        Value::Null
    };
    let sums = if s.time_sums {
        Value::Array(time_sums_here(a, &s.name, node, exchange)?)
    } else {
        Value::Null
    };
    if !s.join.is_empty() {
        return run_join(a, s, node, exchange, timed);
    }
    if !s.others.is_empty() {
        return run_together(a, s, node, exchange, timed);
    }
    node.set_certainty(s.certainty);
    node.set_part_times(s.time_parts);
    let _ = node.take_times();
    let _ = exchange.take_slow_waits();
    let wire = s.network.wire;
    let before = exchange.link_totals();
    let last_pass = (s.prompt.len() - 1) / PASS_ROWS * PASS_ROWS;
    let (started, cpu) = (Instant::now(), cpu_seconds());
    for pass in s.prompt[..last_pass].chunks(PASS_ROWS) {
        node.forward_read(pass, exchange, wire)
            .map_err(|e| exchange.describe_failure(a.me, e))?;
    }
    let mut tokens = vec![
        node.next_token_after(&s.prompt[last_pass..], exchange, wire)
            .map_err(|e| exchange.describe_failure(a.me, e))?,
    ];
    let prefill_ms = started.elapsed().as_secs_f64() * 1e3;
    let prompt_cpu_cores = cores_since(cpu, started.elapsed());
    let prefill = node.take_times();
    let prompt_waits = exchange.take_slow_waits();
    let mut walls = Vec::new();
    let mut stopped = s.stop.contains(&tokens[0]);
    // what has been read, for the guesses
    let mut read = s.prompt.clone();
    let (mut guesses, mut right) = (0_u64, 0_u64);
    // rounds of drafts and the tokens they wrote
    let (mut rounds, mut drafted) = (0_u64, 0_u64);
    // every round: the drafts it read, its time (ms) and the tokens it wrote
    let mut each = Vec::new();
    let (writing, cpu, machine) = (Instant::now(), cpu_seconds(), machine_now());
    let _ = mesh_engine::cores::take();
    while tokens.len() < s.tokens && !stopped {
        let t = Instant::now();
        let last = tokens[tokens.len() - 1];
        let most = s.tokens - tokens.len();
        let round = if !s.drafts_from.is_empty() {
            // for measurements: drafts of the known continuation instead of the head's
            let at = tokens.len();
            let drafts: Vec<u32> = s
                .drafts_from
                .iter()
                .skip(at)
                .take(s.forced.unwrap_or(0).min(most - 1))
                .copied()
                .collect();
            Some((
                drafts.len(),
                node.next_after_drafts(last, &drafts, exchange, wire)
                    .map_err(|e| exchange.describe_failure(a.me, e))?
                    .0,
            ))
        } else {
            node.draft_round(last, most, &s.stop, exchange, wire)
                .map_err(|e| exchange.describe_failure(a.me, e))?
                .map(|written| (node.last_drafts(), written))
        };
        if let Some((read_drafts, written)) = round {
            walls.push(t.elapsed().as_secs_f64() * 1e3);
            each.push((read_drafts, walls[walls.len() - 1], written.len()));
            rounds += 1;
            drafted += written.len() as u64;
            read.push(last);
            read.extend_from_slice(&written[..written.len() - 1]);
            stopped = written.iter().any(|t| s.stop.contains(t));
            tokens.extend(written);
            continue;
        }
        // a guess only where two more tokens may be written, and never a stop
        let guess = if s.guess && tokens.len() + 1 < s.tokens {
            let guessed = if s.known.is_empty() {
                lookup_guess(&read, last)
            } else {
                s.known.get(tokens.len()).copied()
            };
            guessed.filter(|g| !s.stop.contains(g))
        } else {
            None
        };
        let (next, after) = match guess {
            Some(guess) => {
                let got = node
                    .next_after_guess(last, guess, exchange, wire)
                    .map_err(|e| exchange.describe_failure(a.me, e))?;
                guesses += 1;
                right += u64::from(got.1.is_some());
                got
            }
            None => (
                node.next_token_after(&[last], exchange, wire)
                    .map_err(|e| exchange.describe_failure(a.me, e))?,
                None,
            ),
        };
        walls.push(t.elapsed().as_secs_f64() * 1e3);
        each.push((0, walls[walls.len() - 1], 1 + usize::from(after.is_some())));
        read.push(last);
        tokens.push(next);
        stopped = s.stop.contains(&next);
        if let Some(after) = after {
            read.push(next);
            tokens.push(after);
            stopped = s.stop.contains(&after);
        }
    }
    let decode_cpu_cores = cores_since(cpu, writing.elapsed());
    let machine = machine_json(machine, writing.elapsed());
    let cores = cores_json(s.pin);
    let decode = node.take_times();
    let decode_waits = exchange.take_slow_waits();
    for (what, waits) in [("the prompt", &prompt_waits), ("writing", &decode_waits)] {
        if let Some(first) = waits.1.first() {
            note!(
                "node {}: {}: {} waits of 100 ms or more in {what}; the first: swap {} with node {}, {:.0} ms, {} sent again, {} received twice and {} ahead of a missing one meanwhile",
                a.me,
                s.name,
                waits.0,
                first.swap,
                first.partner,
                first.millis,
                first.retransmitted,
                first.duplicates,
                first.ahead
            );
        }
    }
    let after = exchange.link_totals();
    let certainties = node.take_certainties();
    let part_times = node.take_part_times();
    node.set_certainty(false);
    node.set_part_times(false);
    let total: f64 = walls.iter().sum();
    let mut sorted = walls.clone();
    sorted.sort_by(f64::total_cmp);
    Ok(json!({
        "name": s.name, "network": network_json(&s.network), "one_pass_rounding": s.one_pass_rounding, "idle_s": s.idle_s, "machine": machine, "cores": cores,
        "integer_parts": s.parts.map(|p| format!("{p:?}")), "further_7_bit": {"head": s.more.head, "router": s.more.router, "down": s.more.down}, "threads": s.threads.unwrap_or(a.threads),
        "cache": s.attention.cache.name(), "attention_threads": s.attention.threads, "split_from": node.attention_split().then(|| node.attention_split_from()),
        "leave_out": s.attention.leave_out, "left_out": tally_json(&node.attention_tally()),
        "prompt_slow_waits": waits_json(&prompt_waits), "decode_slow_waits": waits_json(&decode_waits),
        "prompt_tokens": s.prompt.len(), "prefill_ms": prefill_ms, "prefill_tokens_per_second": s.prompt.len() as f64 * 1e3 / prefill_ms, "prefill_per_pass_ms": times_json(&prefill),
        "tokens": tokens, "stopped": stopped, "sample": sample_json(s.sample),
        "decode_passes": walls.len(),
        "tokens_per_second": if total > 0. { (tokens.len() - 1) as f64 * 1e3 / total } else { 0. },
        "written": tokens.len() - 1, "guess": s.guess, "guesses": {"made": guesses, "right": right},
        "round_choice": {"parts_for_1_2_3_drafts": node.round_choice().0, "flight_for_1_2_3_drafts": node.round_flights(), "draft_cost": node.round_choice().1, "timed": timed}, "sums": sums,
        "head_certainty": if s.certainty { Value::Array(certainties.iter().map(|&(place, certain, taken)| json!([place, certain, taken])).collect()) } else { Value::Null },
        "part_times": if s.time_parts { Value::Array(part_times.iter().map(|p| json!({"part": p.part, "experts": p.experts, "calls": p.calls, "mean_us": p.mean, "p10_us": p.p10, "p50_us": p.p50, "p90_us": p.p90})).collect()) } else { Value::Null },
        "draft_head": node.drafts(), "draft_rounds": {"rounds": rounds, "tokens": drafted}, "by_drafts": by_drafts_json(&each), "copy_drafts": s.copy_drafts.map(|(matching, most)| [matching, most]), "copy_brake": s.copy_brake, "copied": copied_json(node.take_copy_tally()),
        "prompt_cpu_cores": prompt_cpu_cores, "decode_cpu_cores": decode_cpu_cores,
        "decode_ms": {"p50": quantile(&sorted, 0.5), "mean": total / walls.len().max(1) as f64, "min": sorted.first(), "p90": quantile(&sorted, 0.9), "max": sorted.last()},
        "per_pass_ms": times_json(&decode),
        "links_delta": {
            "sent": after.sent - before.sent, "delivered": after.delivered - before.delivered, "retransmitted": after.retransmitted - before.retransmitted,
            "duplicates": after.duplicates - before.duplicates, "ahead": after.ahead - before.ahead, "acks_alone": after.acks_alone - before.acks_alone, "rejected": after.rejected - before.rejected,
        },
    }))
}

/// How the tokens are drawn (`"sample": {"temperature", "top_k", "top_p", "seed"}`, all four; `mesh_engine::choice`), of a request or a scenario.
fn sample_of(sample: &Value) -> std::result::Result<Choice, String> {
    let wrong = || {
        format!(
            "sample is {{\"temperature\": 0 to 2, \"top_k\": 1 to {MOST_TOP_K}, \"top_p\": above 0 to 1, \"seed\": a whole number below 2^64}}"
        )
    };
    let sample = sample
        .as_object()
        .filter(|s| {
            s.keys()
                .all(|k| ["temperature", "top_k", "top_p", "seed"].contains(&k.as_str()))
        })
        .ok_or_else(wrong)?;
    let temperature = sample
        .get("temperature")
        .and_then(Value::as_f64)
        .ok_or_else(wrong)?;
    let top_k = sample
        .get("top_k")
        .and_then(Value::as_u64)
        .and_then(|k| u32::try_from(k).ok())
        .ok_or_else(wrong)?;
    let top_p = sample
        .get("top_p")
        .and_then(Value::as_f64)
        .ok_or_else(wrong)?;
    let seed = sample
        .get("seed")
        .and_then(Value::as_u64)
        .ok_or_else(wrong)?;
    Choice::draw(temperature, top_k, top_p, seed).ok_or_else(wrong)
}

/// A choice as a result says it: null for the likeliest token.
fn sample_json(choice: Choice) -> Value {
    if choice.is_greedy() {
        return Value::Null;
    }
    json!({"temperature": choice.temperature as f64 / 1e4, "top_k": choice.top_k, "top_p": choice.top_p as f64 / 1e4, "seed": choice.seed})
}

/// A request of a program to node 0 as a command of the ring, or why it is refused (before anything is handed to the ring).
fn parse_request(
    line: &str,
    held: &Qwen36Conversations,
    node: &Qwen36Node,
    vocab: usize,
) -> std::result::Result<Command, String> {
    let (talk, positions) = (held.current(), node.positions());
    let item: Value = serde_json::from_str(line).map_err(|e| format!("not a JSON object: {e}"))?;
    let object = item.as_object().ok_or("a request is a JSON object")?;
    let ids = |key: &str, most: usize| -> std::result::Result<Vec<u32>, String> {
        let list = item[key]
            .as_array()
            .ok_or(format!("{key} is a list of token ids"))?;
        let ids: Option<Vec<u32>> = list
            .iter()
            .map(|v| {
                v.as_u64()
                    .filter(|&v| (v as usize) < vocab)
                    .map(|v| v as u32)
            })
            .collect();
        ids.filter(|ids| ids.len() <= most)
            .ok_or(format!("{key} is at most {most} token ids below {vocab}"))
    };
    let only = |keys: &[&str]| -> std::result::Result<(), String> {
        object
            .keys()
            .all(|k| keys.contains(&k.as_str()))
            .then_some(())
            .ok_or(format!("the request takes only {keys:?}"))
    };
    // how the tokens are chosen: the likeliest unless "sample" says otherwise
    let choice = || -> std::result::Result<Choice, String> {
        item.get("sample").map_or(Ok(Choice::GREEDY), sample_of)
    };
    // a token written and not yet read takes a position too
    let room = MOST_POSITIONS.saturating_sub(positions + 1);
    // a turn first: it has an "append" of its own, and may come while others are served (when the node holds no conversation at work)
    if object.contains_key("turn") {
        only(&["turn", "append", "max_new", "stop", "sample"])?;
        let which = item["turn"]
            .as_u64()
            .filter(|&k| k < 1 << 20)
            .ok_or("turn takes a conversation's number below 1048576")?
            as usize;
        let max_new = item["max_new"]
            .as_u64()
            .filter(|&n| (1..=8192).contains(&n))
            .ok_or("max_new is 1 to 8192")? as usize;
        let stop = if object.contains_key("stop") {
            ids("stop", 8)?
        } else {
            Vec::new()
        };
        let read = held
            .state_of(node, which)
            .map_or(0, |(positions, _)| positions);
        let room = MOST_POSITIONS.saturating_sub(read + 1);
        let append = if object.contains_key("append") {
            ids("append", room)?
        } else {
            Vec::new()
        };
        if append.len() + max_new > room {
            return Err(format!(
                "the conversation would pass {MOST_POSITIONS} positions"
            ));
        }
        if let Some(why) = held.refuses_turn(node, which, append.len(), max_new) {
            return Err(why);
        }
        return Ok(Command::Turn {
            conversation: which,
            ids: append,
            max_new,
            stop,
            choice: choice()?,
        });
    }
    if object.contains_key("append") {
        only(&["append", "max_new", "stop", "sample"])?;
        let new = ids("append", room)?;
        let max_new = item["max_new"]
            .as_u64()
            .filter(|&n| (1..=8192).contains(&n))
            .ok_or("max_new is 1 to 8192")? as usize;
        let stop = if object.contains_key("stop") {
            ids("stop", 8)?
        } else {
            Vec::new()
        };
        if new.is_empty() && talk.pending().is_none() {
            return Err("nothing to write on from: the conversation is empty".into());
        }
        if new.len() + max_new > room {
            return Err(format!(
                "the conversation would pass {MOST_POSITIONS} positions"
            ));
        }
        return Ok(Command::Reply {
            ids: new,
            max_new,
            stop,
            choice: choice()?,
        });
    }
    if object.contains_key("read") {
        only(&["read"])?;
        return Ok(Command::Read {
            ids: ids("read", room)?,
        });
    }
    if object.contains_key("back") {
        only(&["back"])?;
        let mark = item["back"]
            .as_u64()
            .filter(|&k| (k as usize) < talk.marks())
            .ok_or(format!("back takes a saved point below {}", talk.marks()))?;
        return Ok(Command::Back {
            mark: mark as usize,
        });
    }
    for key in ["save", "load"] {
        if object.contains_key(key) {
            only(&[key])?;
            let name = item[key]
                .as_str()
                .filter(|n| ring_access::save_name(n.as_bytes()))
                .ok_or(format!(
                    "{key} takes a name of 1 to 64 letters, digits, - or _"
                ))?;
            let name = name.as_bytes().to_vec();
            return Ok(if key == "save" {
                Command::Save { name }
            } else {
                Command::Load { name }
            });
        }
    }
    if object.contains_key("together") {
        only(&["together", "max_new", "stop"])?;
        let max_new = item["max_new"]
            .as_u64()
            .filter(|&n| (1..=8192).contains(&n))
            .ok_or("max_new is 1 to 8192")? as usize;
        let stop = if object.contains_key("stop") {
            ids("stop", 8)?
        } else {
            Vec::new()
        };
        let list = item["together"]
            .as_array()
            .filter(|l| (1..=64).contains(&l.len()))
            .ok_or("together is a list of 1 to 64 conversations")?;
        let (mut appends, mut new) = (Vec::with_capacity(list.len()), 0);
        for one in list {
            let entry = one
                .as_object()
                .filter(|o| o.keys().all(|k| k == "conversation" || k == "append"))
                .ok_or("each is {\"conversation\": k} with an optional \"append\"")?;
            let which = one["conversation"]
                .as_u64()
                .filter(|&k| k < 1 << 20)
                .ok_or("conversation takes a number below 1048576")?
                as usize;
            if appends.iter().any(|(k, _): &(usize, Vec<u32>)| *k == which) {
                return Err(format!("conversation {which} twice"));
            }
            let state = held.state_of(node, which);
            let positions = state.map_or(0, |(positions, _)| positions);
            let append = if entry.contains_key("append") {
                let list = one["append"]
                    .as_array()
                    .ok_or("append is a list of token ids")?;
                let list: Option<Vec<u32>> = list
                    .iter()
                    .map(|v| {
                        v.as_u64()
                            .filter(|&v| (v as usize) < vocab)
                            .map(|v| v as u32)
                    })
                    .collect();
                list.filter(|l| l.len() + max_new < MOST_POSITIONS.saturating_sub(positions + 1))
                    .ok_or(format!(
                        "append is token ids below {vocab} that leave the conversation room"
                    ))?
            } else {
                Vec::new()
            };
            if append.is_empty() && !state.is_some_and(|(_, pending)| pending) {
                return Err(format!("conversation {which} has nothing to write on from"));
            }
            if positions + max_new + 1 >= MOST_POSITIONS {
                return Err(format!(
                    "conversation {which} would pass {MOST_POSITIONS} positions"
                ));
            }
            new += usize::from(state.is_none());
            appends.push((which, append));
        }
        if new > held.room() {
            return Err("the node holds no more conversations: close one first".into());
        }
        return Ok(Command::Together {
            appends,
            max_new,
            stop,
        });
    }
    for key in ["conversation", "close"] {
        if object.contains_key(key) {
            only(&[key])?;
            let which = item[key]
                .as_u64()
                .filter(|&k| k < 1 << 20)
                .ok_or(format!("{key} takes a number below 1048576"))?
                as usize;
            let refused = if key == "conversation" {
                held.refuses_switch(which)
            } else {
                held.refuses_close(which)
            };
            if let Some(why) = refused {
                return Err(why);
            }
            return Ok(if key == "conversation" {
                Command::Switch {
                    conversation: which,
                }
            } else {
                Command::Close {
                    conversation: which,
                }
            });
        }
    }
    for (key, command) in [
        ("mark", Command::Mark),
        ("reset", Command::Reset),
        ("quit", Command::Quit),
    ] {
        if object.contains_key(key) {
            only(&[key])?;
            return Ok(command);
        }
    }
    Err("a request has one of turn, append, read, mark, back, save, load, conversation, close, together, reset, quit".into())
}

/// Where this node keeps the conversations it saves, and what the saved bits depend on besides the node and the model. A save is sealed on disk (`mesh_peer::save_cipher`): the key comes from the ring's secret.
struct Store<'a> {
    dir: Option<&'a std::path::Path>,
    settings: String,
    key: [u8; 32],
}

impl Store<'_> {
    /// What a file's key depends on besides the secret: its name and this node's place, so a file moved under another name or to another place is refused.
    fn context(node: &Qwen36Node, name: &[u8]) -> Vec<u8> {
        let (me, nodes) = node.place();
        format!("{}|{me}/{nodes}", String::from_utf8_lossy(name)).into_bytes()
    }

    fn file(&self, node: &Qwen36Node, name: &[u8]) -> std::result::Result<PathBuf, String> {
        let dir = self
            .dir
            .ok_or("this node saves no conversations: start every node with --state-dir")?;
        // the name came over the ring from the first node: every node checks it before it names a file with it
        if !ring_access::save_name(name) {
            return Err("a save's name is 1 to 64 letters, digits, - or _".into());
        }
        let (me, nodes) = node.place();
        Ok(dir.join(format!(
            "{}.node-{me:02}-of-{nodes:02}.talk",
            String::from_utf8_lossy(name)
        )))
    }

    /// This node's new file written whole beside the old one, which stays until `place`: the number of the saving (the same on every node), then what `save_talk` writes. Its bytes.
    fn write(
        &self,
        talk: &Conversation<Qwen36Node>,
        node: &Qwen36Node,
        name: &[u8],
        saving: u64,
    ) -> std::result::Result<u64, String> {
        let path = self.file(node, name)?;
        ring_access::private_folder(path.parent().expect("in a directory"))
            .map_err(|e| e.to_string())?;
        let write = || -> std::io::Result<u64> {
            use std::io::Write;
            let mut out = Sealer::new(
                ring_access::private_file(&path.with_extension("partial"))?,
                &self.key,
                &Self::context(node, name),
            )?;
            out.write_all(&saving.to_le_bytes())?;
            node.save_talk(talk, &self.settings, &mut out)?;
            let file = out.finish()?;
            file.sync_all()?;
            Ok(file.metadata()?.len())
        };
        write().map_err(|e| e.to_string())
    }

    /// The file `write` made takes the name's place.
    fn place(&self, node: &Qwen36Node, name: &[u8]) -> std::result::Result<(), String> {
        let path = self.file(node, name)?;
        std::fs::rename(path.with_extension("partial"), &path).map_err(|e| e.to_string())
    }

    /// The file `write` made is not wanted.
    fn discard(&self, node: &Qwen36Node, name: &[u8]) {
        if let Ok(path) = self.file(node, name) {
            let _ = std::fs::remove_file(path.with_extension("partial"));
        }
    }

    /// The number of the saving this node's file is of, and what it holds.
    fn read(
        &self,
        node: &Qwen36Node,
        name: &[u8],
    ) -> std::result::Result<(u64, Qwen36Stored), String> {
        use std::io::Read;
        let path = self.file(node, name)?;
        let file = std::fs::File::open(&path)
            .map_err(|e| format!("no saved conversation of that name here: {e}"))?;
        let mut input =
            Opener::new(file, &self.key, &Self::context(node, name)).map_err(|e| e.to_string())?;
        let mut saving = [0; 8];
        input.read_exact(&mut saving).map_err(|e| e.to_string())?;
        let stored = node
            .read_talk(&self.settings, &mut input)
            .map_err(|e| e.to_string())?;
        Ok((u64::from_le_bytes(saving), stored))
    }
}

/// Whether every node of the ring says yes (a sum of ones).
fn all_nodes(
    yes: bool,
    node: &Qwen36Node,
    exchange: &mut UdpExchange,
) -> mesh_engine::Result<bool> {
    let (me, nodes) = node.place();
    let mut count = [f32::from(u8::from(yes))];
    butterfly_sum(me, nodes, &mut count, exchange)?;
    Ok(count[0] == nodes as f32)
}

/// Node 0's `mine` on every node, exactly (what the others pass does not count): four 16-bit parts, each summed with zeros.
fn first_nodes(
    mine: u64,
    node: &Qwen36Node,
    exchange: &mut UdpExchange,
) -> mesh_engine::Result<u64> {
    let (me, nodes) = node.place();
    let mut parts = [0_f32; 4];
    if me == 0 {
        for (k, part) in parts.iter_mut().enumerate() {
            *part = f32::from((mine >> (16 * k)) as u16);
        }
    }
    butterfly_sum(me, nodes, &mut parts, exchange)?;
    Ok(parts
        .iter()
        .enumerate()
        .fold(0, |number, (k, &part)| number | (part as u64) << (16 * k)))
}

/// One command on this node, the same on every node. `say` gets node 0's lines; it is a no-op elsewhere.
fn obey(
    command: &Command,
    held: &mut Qwen36Conversations,
    node: &mut Qwen36Node,
    exchange: &mut UdpExchange,
    wire: Wire,
    store: &Store,
    say: &mut dyn FnMut(Value),
) -> mesh_engine::Result<()> {
    let started = Instant::now();
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    match command {
        Command::Switch { conversation } => {
            held.switch(node, *conversation)?;
            say(
                json!({"ok": true, "conversation": held.at_work(), "positions": node.positions(), "held": held.held(), "ms": ms(started)}),
            );
            return Ok(());
        }
        Command::Close { conversation } => {
            held.close(*conversation)?;
            say(json!({"ok": true, "conversation": held.at_work(), "held": held.held()}));
            return Ok(());
        }
        // each conversation reads what is added to it in turn, writing one token; then all that go on write together
        Command::Together {
            appends,
            max_new,
            stop,
        } => {
            let mine = held.at_work();
            let (mut going, mut summary) = (Vec::new(), Vec::new());
            for (k, append) in appends {
                if append.is_empty() {
                    going.push((*k, *max_new));
                    continue;
                }
                held.switch(node, *k)?;
                let done =
                    held.talk()
                        .reply(node, append, 1, stop, exchange, wire, &mut |token| {
                            say(json!({"conversation": k, "token": token}))
                        })?;
                if done.stopped || *max_new == 1 {
                    summary.push(
                        json!({"conversation": k, "tokens": done.tokens, "stopped": done.stopped}),
                    );
                } else {
                    going.push((*k, *max_new - 1));
                }
            }
            held.switch(node, mine)?;
            if !going.is_empty() {
                let replies =
                    held.write_together(node, &going, stop, exchange, wire, &mut |k, token| {
                        say(json!({"conversation": k, "token": token}))
                    })?;
                for ((k, most), reply) in going.iter().zip(replies) {
                    // the token read with the append counts
                    let tokens = reply.tokens + usize::from(*most < *max_new);
                    summary.push(
                        json!({"conversation": k, "tokens": tokens, "stopped": reply.stopped}),
                    );
                }
            }
            say(json!({"done": true, "conversations": summary, "ms": ms(started)}));
            return Ok(());
        }
        _ => {}
    }
    let talk = held.talk();
    match command {
        // a turn served beside others and a step of those served go their own way (`serve`)
        Command::Idle
        | Command::Switch { .. }
        | Command::Close { .. }
        | Command::Together { .. }
        | Command::Turn { .. }
        | Command::Step { .. } => {}
        Command::Read { ids } => {
            talk.read(node, ids, exchange, wire)?;
            say(json!({"ok": true, "ms": ms(started), "positions": node.positions()}));
        }
        Command::Reply {
            ids,
            max_new,
            stop,
            choice,
        } => {
            let mut first_ms = 0.;
            node.set_choice(*choice);
            let done = talk.reply(node, ids, *max_new, stop, exchange, wire, &mut |token| {
                if first_ms == 0. {
                    first_ms = ms(started);
                }
                say(json!({"token": token}));
            })?;
            say(
                json!({"done": true, "tokens": done.tokens, "stopped": done.stopped, "first_ms": first_ms, "ms": ms(started), "positions": node.positions()}),
            );
        }
        Command::Mark => {
            let mark = talk.mark(node);
            say(json!({"ok": true, "mark": mark, "positions": node.positions()}));
        }
        Command::Back { mark } => {
            talk.back(node, *mark)?;
            say(json!({"ok": true, "positions": node.positions()}));
        }
        Command::Reset => {
            talk.reset(node);
            say(json!({"ok": true, "positions": node.positions()}));
        }
        // A new file takes a name's place only when every node has written its own; loaded only when every node could read its own and all are of one saving, else nothing changes anywhere. A disk may take far longer than an
        // exchange does: the nodes that are done wait for the others with a longer patience.
        Command::Save { name } => {
            exchange.set_give_up(DISK_PATIENCE);
            let since_1970 = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos() as u64);
            let saving = first_nodes(since_1970.max(1), node, exchange)?;
            let wrote = store.write(talk, node, name, saving);
            let written_everywhere = all_nodes(wrote.is_ok(), node, exchange)?;
            let placed = if written_everywhere {
                store.place(node, name)
            } else {
                store.discard(node, name);
                Ok(())
            };
            let placed_everywhere = all_nodes(placed.is_ok(), node, exchange)?;
            exchange.set_give_up(PATIENCE);
            match (wrote, placed) {
                (Err(why), _) | (_, Err(why)) => say(json!({"error": why})),
                _ if !written_everywhere => say(
                    json!({"error": "another node could not write its file: what the name held is as it was"}),
                ),
                _ if !placed_everywhere => say(
                    json!({"error": "another node could not put its new file in place: the name will not load"}),
                ),
                (Ok(bytes), Ok(())) => say(
                    json!({"ok": true, "saved": String::from_utf8_lossy(name), "bytes_here": bytes, "positions": node.positions(), "ms": ms(started)}),
                ),
            }
        }
        Command::Load { name } => {
            exchange.set_give_up(DISK_PATIENCE);
            let read = store.read(node, name);
            let first = first_nodes(
                read.as_ref().map_or(0, |(saving, _)| *saving),
                node,
                exchange,
            )?;
            let everywhere = all_nodes(
                read.as_ref().is_ok_and(|(saving, _)| *saving == first),
                node,
                exchange,
            )?;
            exchange.set_give_up(PATIENCE);
            match read {
                Ok((_, stored)) if everywhere => {
                    node.load_talk(talk, stored);
                    say(
                        json!({"ok": true, "loaded": String::from_utf8_lossy(name), "positions": node.positions(), "ms": ms(started)}),
                    );
                }
                Ok(_) => say(
                    json!({"error": "the nodes' files are not of one saving, or another node could not read its own: nothing was loaded"}),
                ),
                Err(why) => say(json!({"error": why})),
            }
        }
        Command::Quit => say(json!({"ok": true})),
    }
    Ok(())
}

/// A request of a program, with the channel its answers go to.
type Request = (String, std::sync::mpsc::Sender<String>);

/// Whether a request is a turn served beside others (`{"turn": ...}`).
fn is_turn(line: &str) -> bool {
    serde_json::from_str::<Value>(line).is_ok_and(|item| item.get("turn").is_some())
}

/// The conversation a request is a turn of, if it says one.
fn turn_of(line: &str) -> Option<usize> {
    serde_json::from_str::<Value>(line)
        .ok()?
        .get("turn")?
        .as_u64()
        .filter(|&k| k < 1 << 20)
        .map(|k| k as usize)
}

/// The requests of programs: each connection is read a line at a time, and each line goes to the ring with a channel for its answers, which are written back as they come, before the next line is read. Connections
/// are read side by side, so that their turns are served beside each other; the other requests, which work on the conversation at work, are one connection's at a time, from its first of them until it closes.
fn take_requests(
    listener: std::net::TcpListener,
    to_ring: std::sync::mpsc::Sender<Request>,
    key: Option<String>,
) {
    use std::io::Write;
    let others = std::sync::Arc::new(std::sync::Mutex::new(()));
    for stream in listener.incoming().flatten() {
        let (to_ring, others, key) = (to_ring.clone(), others.clone(), key.clone());
        std::thread::spawn(move || {
            let _ = stream.set_nodelay(true);
            let Ok(mut writer) = stream.try_clone() else {
                return;
            };
            let mut mine = None;
            let mut ready = false;
            let mut reader = std::io::BufReader::new(stream);
            loop {
                let line =
                    match ring_access::next_request(&mut reader, ring_access::LONGEST_REQUEST) {
                        ring_access::Request::Line(line) => line,
                        ring_access::Request::End => break,
                        ring_access::Request::Refused(why) => {
                            let _ = writeln!(writer, "{}", json!({"error": why}))
                                .and_then(|()| writer.flush());
                            ring_access::end_refused(&writer);
                            break;
                        }
                    };
                match ring_access::greeting(&line, key.as_deref(), &mut ready) {
                    Ok(true) => continue,
                    Ok(false) => {}
                    Err(why) => {
                        note!("node 0: a connection to the conversation port was refused: {why}");
                        let _ = writeln!(writer, "{}", json!({"error": why}))
                            .and_then(|()| writer.flush());
                        ring_access::end_refused(&writer);
                        break;
                    }
                }
                if mine.is_none() && !is_turn(&line) {
                    mine = Some(
                        others
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner),
                    );
                }
                let (answer, answers) = std::sync::mpsc::channel();
                if to_ring.send((line, answer)).is_err() {
                    return;
                }
                // the ring drops its end when the request is done; a program that has gone does not stop the ring
                for text in answers {
                    let _ = writeln!(writer, "{text}").and_then(|()| writer.flush());
                }
            }
        });
    }
}

/// The node's status, written to its log when `pace` says it is due (`node_status`, roadmap R4.2): what the supervisor of this PC reads for the administration screen.
fn say_status(pace: &mut node_status::Pace, me: usize, node: &Qwen36Node, exchange: &UdpExchange) {
    if pace.due() {
        note!(
            "{}",
            NodeStats::of(
                exchange.link_totals(),
                node.drafts_totals(),
                node_status::resident_bytes()
            )
            .line(me)
        );
    }
}

/// The conversation of the ring: node 0 takes the requests and hands each to every node (`share_command`), every node obeys it on its share.
fn converse(
    a: &Args,
    address: &str,
    node: &mut Qwen36Node,
    exchange: &mut UdpExchange,
) -> Result<()> {
    node.reset();
    node.set_together_parts(a.together_parts);
    let mut held = Qwen36Conversations::new(PASS_ROWS, a.guess, a.conversations);
    if let Some(rows) = a.read_piece {
        held.set_read_piece(rows);
    }
    node.set_read_lanes(a.read_lanes);
    let (wire, vocab) = (a.network.wire, node.config().vocab);
    // what changes the bits of what is read: a file saved under other settings is refused
    // (the wire is not among them: it only rounds the sums of what is read next, and the ring may choose another one when it starts again)
    let store = Store {
        dir: a.state_dir.as_deref(),
        settings: format!(
            "int={:?} more={},{},{} radix={}",
            a.parts,
            a.more.head,
            a.more.router,
            a.more.down,
            a.network.radix()
        ),
        key: save_cipher::master(&a.secret),
    };
    let mut pace = node_status::Pace::new(node_status::EVERY);
    if a.me != 0 {
        loop {
            say_status(&mut pace, a.me, node, exchange);
            let command = share_command(a.me, a.nodes, None, exchange)
                .map_err(|e| exchange.describe_failure(a.me, e))?;
            match &command {
                Command::Quit => return Ok(()),
                Command::Turn {
                    conversation,
                    ids,
                    max_new,
                    stop,
                    choice,
                } => held
                    .take_up(node, *conversation, ids, *max_new, stop, *choice)
                    .map_err(|e| exchange.describe_failure(a.me, e))?,
                Command::Step { read } => {
                    held.serve_step(node, *read, exchange, wire, &mut |_, _| ())
                        .map_err(|e| exchange.describe_failure(a.me, e))?;
                }
                _ => obey(
                    &command,
                    &mut held,
                    node,
                    exchange,
                    wire,
                    &store,
                    &mut |_| {},
                )
                .map_err(|e| exchange.describe_failure(a.me, e))?,
            }
        }
    }
    let listener = std::net::TcpListener::bind(address)?;
    note!(
        "node 0: the conversation takes requests on {address} ({})",
        if a.converse_key.is_some() {
            "from programs that offer the PC's key"
        } else {
            "from any program of this PC: no key"
        }
    );
    let (to_ring, requests) = std::sync::mpsc::channel();
    let key = a.converse_key.clone();
    std::thread::spawn(move || take_requests(listener, to_ring, key));
    // the requests that came and wait: a turn of a conversation whose turn is being served, or another request while turns are served
    let mut waiting: std::collections::VecDeque<Request> = std::collections::VecDeque::new();
    // the turns being served, by conversation: where each one's answers go, when it was taken up, and how long until its first token (ms)
    let mut turns: std::collections::BTreeMap<
        usize,
        (std::sync::mpsc::Sender<String>, Instant, f64),
    > = std::collections::BTreeMap::new();
    let ms = |since: &Instant| since.elapsed().as_secs_f64() * 1e3;
    loop {
        say_status(&mut pace, 0, node, exchange);
        if held.serving() == 0 && waiting.is_empty() {
            match requests.recv_timeout(IDLE_EVERY) {
                Ok(request) => waiting.push_back(request),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    share_command(0, a.nodes, Some(&Command::Idle), exchange)
                        .map_err(|e| exchange.describe_failure(0, e))?;
                    continue;
                }
                Err(e) => return Err(e.into()),
            }
        }
        waiting.extend(requests.try_iter());
        // what may start now, in the order it came: a request that is not a turn waits until no turn is served, and what came after it waits behind it
        let mut at = 0;
        while at < waiting.len() {
            let line = &waiting[at].0;
            if held.serving() > 0 && !is_turn(line) {
                break;
            }
            if turn_of(line).is_some_and(|which| held.is_served(which)) {
                at += 1;
                continue;
            }
            let (line, answer) = waiting.remove(at).expect("one that waits");
            let mut say = |value: Value| {
                let _ = answer.send(value.to_string());
            };
            let command = match parse_request(&line, &held, node, vocab) {
                Ok(command) => command,
                Err(why) => {
                    say(json!({"error": why}));
                    continue;
                }
            };
            share_command(0, a.nodes, Some(&command), exchange)
                .map_err(|e| exchange.describe_failure(0, e))?;
            if let Command::Turn {
                conversation,
                ids,
                max_new,
                stop,
                choice,
            } = &command
            {
                held.take_up(node, *conversation, ids, *max_new, stop, *choice)
                    .map_err(|e| exchange.describe_failure(0, e))?;
                turns.insert(*conversation, (answer, Instant::now(), 0.));
                continue;
            }
            obey(&command, &mut held, node, exchange, wire, &store, &mut say)
                .map_err(|e| exchange.describe_failure(0, e))?;
            if command == Command::Quit {
                return Ok(());
            }
        }
        if held.serving() > 0 {
            // whether this step reads a piece is node 0's to say: every node sees its own times
            let read = held.read_due();
            share_command(0, a.nodes, Some(&Command::Step { read }), exchange)
                .map_err(|e| exchange.describe_failure(0, e))?;
            let ended = held
                .serve_step(node, read, exchange, wire, &mut |which, token| {
                    if let Some((answer, since, first)) = turns.get_mut(&which) {
                        if *first == 0. {
                            *first = ms(since);
                        }
                        let _ =
                            answer.send(json!({"conversation": which, "token": token}).to_string());
                    }
                })
                .map_err(|e| exchange.describe_failure(0, e))?;
            for (which, reply) in ended {
                if let Some((answer, since, first)) = turns.remove(&which) {
                    let positions = held
                        .state_of(node, which)
                        .map_or(0, |(positions, _)| positions);
                    let _ = answer.send(json!({"done": true, "conversation": which, "tokens": reply.tokens, "stopped": reply.stopped, "first_ms": first, "ms": ms(&since), "positions": positions}).to_string());
                }
            }
        }
    }
}

/// What is on a node's share.
#[derive(Clone, Copy)]
struct Held {
    parts: Option<IntParts>,
    more: More,
}

/// The node with `parts` and `more` put on its share (what is already there stays).
fn put(
    mut node: Qwen36Node,
    held: &mut Held,
    parts: Option<IntParts>,
    more: More,
) -> Result<Qwen36Node> {
    if held.parts.is_none()
        && let Some(parts) = parts
    {
        node = node.with_integer_stack(parts)?;
        held.parts = Some(parts);
    }
    let new = More {
        head: more.head && !held.more.head,
        router: more.router && !held.more.router,
        down: more.down && !held.more.down,
    };
    if new.head || new.router || new.down {
        node = node.with_more_integers(new.head, new.router, new.down)?;
        held.more = More {
            head: held.more.head || new.head,
            router: held.more.router || new.router,
            down: held.more.down || new.down,
        };
    }
    Ok(node)
}

/// `--end-with-stdin`: a thread that reads the node's standard input to its end, then ends the node: what holds the other end of it is gone.
fn end_with_stdin(me: usize) -> Result<()> {
    std::thread::Builder::new()
        .name("held".into())
        .spawn(move || {
            let mut input = std::io::stdin().lock();
            let mut bytes = [0_u8; 64];
            while std::io::Read::read(&mut input, &mut bytes).is_ok_and(|n| n > 0) {}
            complaint!("qwen-ring-node: node {me}: the program that started this node has ended");
            LINES.flush(Duration::from_secs(5));
            std::process::exit(3);
        })?;
    Ok(())
}

/// This node's share, with the memory choice of the run.
fn load(a: &Args) -> Result<Qwen36Node> {
    let mut node = match (&a.model, &a.bundle) {
        (Some(dir), None) => {
            note!("node {}: reading the checkpoint {}", a.me, dir.display());
            let mut node = load_qwen36_nodes_with(
                dir,
                a.nodes,
                &[a.me],
                qwen36_splits_attention(dir, a.nodes)?,
            )?
            .pop()
            .ok_or("no node")?;
            if let Some(head) = load_qwen36_mtp(dir)? {
                node.add_draft_head(&head)?;
            }
            node
        }
        // a folder of node files: this node's own, or those of a finer ring that make up its share
        (None, Some(path)) if path.is_dir() => {
            let files = qwen36_node_files(path, a.me, a.nodes)?;
            note!(
                "node {}: reading its share from {} of the files in {}",
                a.me,
                files.len(),
                path.display()
            );
            load_qwen36_bundles(&files, a.me, a.nodes)?
        }
        (None, Some(path)) => {
            note!("node {}: reading {}", a.me, path.display());
            load_qwen36_bundle(path)?
        }
        _ => {
            return Err(
                "exactly one of --model (the checkpoint) and --bundle (this node's file)".into(),
            );
        }
    };
    if node.place() != (a.me, a.nodes) {
        return Err(format!(
            "the file is node {} of {}, not node {} of {}",
            node.place().0,
            node.place().1,
            a.me,
            a.nodes
        )
        .into());
    }
    if a.split_embedding {
        node = node.split_embedding();
    }
    node.set_threads(a.threads);
    // the check of the cache's kernel says a line the first time it is needed: now, not in the middle of a pass
    mesh_engine::qwen36::check_the_cache_kernel();
    Ok(node)
}

fn run() -> Result<()> {
    let mut a = args()?;
    if a.end_with_stdin {
        end_with_stdin(a.me)?;
    }
    let started = Instant::now();
    if a.placement {
        match fast_core::pin_to_fastest_core(a.me)? {
            Some(cpu) => note!(
                "node {}: its thread is pinned to the fast core's CPU {cpu}",
                a.me
            ),
            None => note!("node {}: one class of core, nothing pinned", a.me),
        }
    }
    // the sockets first: a partner that is ready before this node must not meet a closed port
    let (mut sockets, mut ports) = (Vec::new(), Vec::new());
    // the third members of the groups unless the run and every scenario take the butterfly: their ports come after the butterfly's
    let radix = std::iter::once(&a.network)
        .chain(a.scenarios.iter().map(|s| &s.network))
        .map(|n| n.radix())
        .max()
        .unwrap_or(2);
    for (bit, step) in link_distances(a.nodes, radix).into_iter().enumerate() {
        let (partner, bit) = (a.me ^ step, bit as u16);
        let (mine, theirs) = if a.port_by_bit {
            (a.base_port + bit, a.base_port + bit)
        } else {
            (
                a.base_port + a.me as u16 * 8 + bit,
                a.base_port + partner as u16 * 8 + bit,
            )
        };
        let socket = std::net::UdpSocket::bind((a.bind.as_str(), mine))?;
        socket.connect((a.hosts[partner].as_str(), theirs))?;
        sockets.push((partner, socket));
        ports.push(mine);
    }
    let mut node = load(&a)?;
    let mut held = Held {
        parts: None,
        more: More {
            head: false,
            router: false,
            down: false,
        },
    };
    // a conversation, and a run whose first scenario asks, put the integer kernel on now (before the ring forms: the others wait)
    let (first_parts, first_more) = a
        .scenarios
        .first()
        .map_or((a.parts, a.more), |s| (s.parts, s.more));
    node = put(node, &mut held, first_parts, first_more)?;
    // the packed codes a scenario asks for are made now, before the ring forms
    if a.scenarios.iter().any(|s| s.packed) {
        note!(
            "node {}: {} matrices hold their 6-bit codes packed too",
            a.me,
            node.pack_mixers()
        );
    }
    node.set_threads(a.threads);
    let load_s = started.elapsed().as_secs_f64();
    let weights: usize = node.layer_bytes().iter().sum();
    note!(
        "node {}: share ready in {load_s:.0} s: {} MB of layers, {} MB of embedding table, {:.0} MiB resident; the integer kernel {}",
        a.me,
        weights / 1_000_000,
        node.embedding_bytes() / 1_000_000,
        rss_mib(),
        if held.parts.is_some() || held.more.head || held.more.router || held.more.down {
            "on"
        } else {
            "off"
        }
    );
    let mut exchange = UdpExchange::new(a.nodes);
    exchange.set_datagram_payload(a.network.datagram)?;
    // every link greets its partner and gets keys of its own; a partner not started yet is waited for
    let greeting = Instant::now();
    for (partner, link) in greet_sockets(a.me, a.nodes, sockets, &a.secret, a.startup)? {
        exchange.set_link(partner, link.with_give_up(a.startup));
    }
    note!(
        "node {}: its links greeted their partners in {:.1} s",
        a.me,
        greeting.elapsed().as_secs_f64()
    );
    set_network(&a.network, &mut node, &mut exchange)?;
    let busy = exchange.set_busy_poll(a.network.busy_poll);
    let exchanged = if a.network.radix() == 4 && a.nodes >= 4 {
        "groups of four"
    } else {
        "the butterfly"
    };
    note!(
        "node {}: wire {} by {exchanged}, reading ahead {}, busy polling {}, attention {}, its cache {}",
        a.me,
        if a.network.wire_auto {
            "auto"
        } else {
            wire_name(a.network.wire)
        },
        if a.network.read_ahead { "on" } else { "off" },
        if busy && a.network.busy_poll > 0 {
            "on"
        } else {
            "off"
        },
        if node.attention_split() {
            "split"
        } else {
            "whole"
        },
        a.attention.cache.name()
    );
    note!(
        "node {}: draft head {}",
        a.me,
        if !node.has_draft_head() {
            "not in the files"
        } else if a.draft {
            "on"
        } else {
            "off"
        }
    );
    let waited_s = barrier(a.me, a.nodes, &mut exchange, a.startup)?;
    note!(
        "node {}: the ring of {} is complete (waited {waited_s:.0} s)",
        a.me,
        a.nodes
    );
    agree(&a, &node, &mut exchange)?;
    let wire_times = choose_wire(&mut a, &node, &mut exchange)?;
    // a ring that writes with its draft head chooses how its rounds are read and what a draft costs, on its own network (PERF-290)
    if a.draft && node.has_draft_head() && a.time_rounds {
        set_attention(&mut node, a.attention)?;
        node.set_drafting(true)?;
        time_rounds(&a, &mut node, &mut exchange, a.network.wire)?;
    }

    if let Some(address) = &a.converse {
        set_attention(&mut node, a.attention)?;
        node.set_drafting(a.draft)?;
        node.set_draft_window(a.draft_window);
        node.set_copy_drafts(a.copy_drafts);
        converse(&a, address, &mut node, &mut exchange)?;
        exchange.finish()?;
        note!("node {}: the conversation has ended", a.me);
        return Ok(());
    }

    if a.time_sums {
        let timed = time_sums(&a, &mut node, &mut exchange)?;
        if let Some(path) = &a.out {
            std::fs::write(
                path.with_extension("sums.json"),
                serde_json::to_string(&timed)?,
            )?;
        }
    }

    let mut results = Vec::new();
    let load_weights = weights;
    let document = |results: &[Value], partial: bool| {
        json!({
            "model": "qwen3.6", "node": a.me, "nodes": a.nodes, "threads": a.threads, "split_embedding": a.split_embedding,
            "int_kernel": mesh_engine::intmat::IntKernel::best().describe(), "layer_bytes_at_load": load_weights, "load_s": load_s, "waited_for_ring_s": waited_s, "rss_mib": rss_mib(),
            "partial": partial, "scenarios": results, "wall_s": started.elapsed().as_secs_f64(),
            "wire_choice": wire_times.map(|t| json!({"chosen": wire_name(t.wire()), "q8_ms_a_token": t.q8_ms, "int4_ms_a_token": t.int4_ms})),
        })
    };
    for s in &a.scenarios {
        // the nodes convert at their own pace: the barrier waits for the last
        node = put(node, &mut held, s.parts, s.more)?;
        node.set_threads(s.threads.unwrap_or(a.threads));
        // what the system dropped during the scenario: read before the nodes meet and after the last token, outside everything timed
        let counted_before = net_counters::read(&ports);
        if s.idle_s > 0 {
            note!("node {}: waiting {} s before {}", a.me, s.idle_s, s.name);
            std::thread::sleep(Duration::from_secs(s.idle_s));
        }
        barrier(a.me, a.nodes, &mut exchange, Duration::from_secs(300))?;
        note!("node {}: scenario {}", a.me, s.name);
        let mut result = run_scenario(&a, s, &mut node, &mut exchange)?;
        let counted = net_counters::between(&counted_before, &net_counters::read(&ports));
        let lost = net_counters::losses(&counted);
        if !lost.is_empty() {
            note!(
                "node {}: {}: the system counted {}",
                a.me,
                s.name,
                lost.iter()
                    .map(|(n, v)| format!("{n} {v}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        result["system_counted"] = json!(counted);
        note!(
            "node {}: {} {:.1} tokens a second (p50 pass {:.1} ms), prompt at {:.0} tokens a second",
            a.me,
            s.name,
            result["tokens_per_second"].as_f64().unwrap_or(0.),
            result["decode_ms"]["p50"].as_f64().unwrap_or(0.),
            result["prefill_tokens_per_second"].as_f64().unwrap_or(0.)
        );
        results.push(result);
        if let Some(path) = &a.out {
            // a file beside the result, renamed over it: a reader never sees half a document
            let partial = path.with_extension("partial");
            std::fs::write(
                &partial,
                serde_json::to_string_pretty(&document(&results, true))?,
            )?;
            std::fs::rename(&partial, path)?;
        }
    }
    exchange.finish()?;
    let done = document(&results, false);
    note!("RESULT {}", serde_json::to_string(&done)?);
    if let Some(path) = &a.out {
        std::fs::write(path, serde_json::to_string_pretty(&done)?)?;
    }
    Ok(())
}

fn main() {
    let _ = STARTED.set(Instant::now());
    let done = run();
    if let Err(e) = &done {
        complaint!("qwen-ring-node: {e}");
    }
    // what was said is written before the program ends, however long the log keeps it waiting, up to a limit
    LINES.flush(LAST_LINES);
    if done.is_err() {
        std::process::exit(1);
    }
}
