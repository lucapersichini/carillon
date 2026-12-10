//! A SMALL LOCAL CHECK of Qwen3.6-35B-A3B at its REAL widths with RANDOM weights (ADR 0103, a part of step 4): one layer of each kind (delta-net, full attention) instead of the forty.
//!  1. a ring of sixteen nodes (threads of this process) against the model in one process: the split at the real widths;
//!  2. the bytes of one node's share, and from them an estimate for the forty layers;
//!  3. the time one node of sixteen computes for a token, all forty layers and its part of the head (the same weights in every layer of a kind, a copy each), the partners of the exchange faked.
//!     `--nodes N` (16): node 0 of a ring of N (2, 4, 8 or 16) instead; `--layers L` (40; a multiple of 4): only L layers, three delta-net to one full-attention. `--count` (with `--read`): the sums go on the ring's
//!     4-bit wire, grouped and halved as `qwen-ring-node` cuts them, and what node 0 would send in a pass is counted (steps, messages, datagrams of 1,436 bytes, bytes); nothing is sent. `--rows` takes a list
//!     (`1,4,64`): the node is built once and each length of pass is timed in turn.
//!
//! `cargo run --release -p mesh-model --example qwen36-share-check -- [--threads N] [--nodes N] [--layers L] [--count] [--speed-only] [--int] [--more] [--down] [--context N] [--rows K] [--read] [--attention-threads N] [--compact-cache]` (`--int`: the Nano's product split on the integer kernel, speed only: its quality is not measured). Needs about 8 GB of free memory; nothing is downloaded or written). On a PC with slow and fast cores, keep
//! the process on the fast ones (PERF-247: PowerShell `$p.ProcessorAffinity = 5`). `--speed-only` skips the comparison of sixteen nodes with one process. `--read` times the reading of a prompt (no logits) in passes of K rows and says what the mixers and the experts took. `--attention-threads` (0, the default: the node's threads; 1: none) and `--compact-cache` (BF16) set how the full attention goes over a long context.
use mesh_engine::Result;
use mesh_engine::allreduce::{Exchange, Wire};
use mesh_engine::nemotron_ring::RingSequence;
use mesh_engine::qwen36::ring::{Qwen36Node, Qwen36NodeBuilder, forward_in_threads};
use mesh_engine::qwen36::{
    Block, ExpertsWeights, FullWeights, LinearWeights, MixerWeights, Qwen36Config, Qwen36Layer,
};
use std::sync::Arc;
use std::time::Instant;

/// The published config of Qwen3.6-35B-A3B (revision 345d467b117d1fd5eda9b879a5988de9ae5f47a7), with the layers given.
fn config(blocks: Vec<Block>) -> Qwen36Config {
    Qwen36Config {
        vocab: 248_320,
        hidden: 2048,
        blocks,
        heads: 16,
        kv_heads: 2,
        head_dim: 256,
        rotary_dim: 64,
        rope_theta: 1e7,
        key_heads: 16,
        value_heads: 32,
        key_dim: 128,
        value_dim: 128,
        conv_kernel: 4,
        experts: 256,
        top_k: 8,
        width: 512,
        shared_width: 512,
        eps: 1e-6,
    }
}

/// A small repeatable generator (xorshift); the weights mean nothing, only their sizes do.
struct Noise(u64);
impl Noise {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1_u64 << 23) as f32 - 1.
    }
    /// BF16 words uniform in `+- scale`.
    fn words(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n)
            .map(|_| ((self.next() * scale).to_bits() >> 16) as u16)
            .collect()
    }
    /// A matrix of `cols` inputs whose products keep the order of one.
    fn matrix(&mut self, rows: usize, cols: usize) -> Vec<u16> {
        self.words(rows * cols, (3. / cols as f32).sqrt())
    }
    fn floats(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

fn layer(cfg: &Qwen36Config, block: Block, seed: u64) -> Qwen36Layer {
    let mut r = Noise(seed);
    let h = cfg.hidden;
    let mixer = match block {
        Block::Linear => MixerWeights::Linear(LinearWeights {
            in_qkv: r.matrix(cfg.conv_channels(), h),
            in_z: r.matrix(cfg.value_width(), h),
            in_a: r.matrix(cfg.value_heads, h),
            in_b: r.matrix(cfg.value_heads, h),
            conv: r.floats(cfg.conv_channels() * cfg.conv_kernel, 0.4),
            a_log: r.floats(cfg.value_heads, 1.),
            dt_bias: vec![0.; cfg.value_heads],
            out_norm: vec![1.; cfg.value_dim],
            out: r.matrix(h, cfg.value_width()),
        }),
        Block::Full => MixerWeights::Full(FullWeights {
            q: r.matrix(2 * cfg.heads * cfg.head_dim, h),
            k: r.matrix(cfg.kv_heads * cfg.head_dim, h),
            v: r.matrix(cfg.kv_heads * cfg.head_dim, h),
            o: r.matrix(h, cfg.heads * cfg.head_dim),
            q_norm: vec![0.; cfg.head_dim],
            k_norm: vec![0.; cfg.head_dim],
        }),
    };
    Qwen36Layer {
        norm: vec![0.; h],
        mixer,
        experts_norm: vec![0.; h],
        experts: ExpertsWeights {
            router: r.words(cfg.experts * h, 0.05),
            gate_up: r.words(cfg.experts * 2 * cfg.width * h, (3. / h as f32).sqrt()),
            down: r.words(cfg.experts * h * cfg.width, (3. / cfg.width as f32).sqrt()),
            shared_gate: r.matrix(cfg.shared_width, h),
            shared_up: r.matrix(cfg.shared_width, h),
            shared_down: r.matrix(h, cfg.shared_width),
            shared_scalar: r.floats(h, 0.02),
        },
    }
}

/// Builds the nodes `which` of a ring of `nodes`, a layer at a time.
fn build(
    cfg: &Qwen36Config,
    embed: &Arc<[u16]>,
    head: &[u16],
    nodes: usize,
    which: &[usize],
) -> Result<Vec<Qwen36Node>> {
    let mut builders = which
        .iter()
        .map(|&me| {
            Qwen36NodeBuilder::new(
                cfg.clone(),
                embed.clone(),
                vec![0.; cfg.hidden],
                head,
                me,
                nodes,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    // one set of weights a kind of layer, pushed again for every layer of the kind (each node still holds its own copy of its share, so the memory read is the model's)
    let made: Vec<(Block, Qwen36Layer)> = [Block::Linear, Block::Full]
        .into_iter()
        .filter(|b| cfg.blocks.contains(b))
        .map(|b| (b, layer(cfg, b, 1000 + b as u64)))
        .collect();
    for block in &cfg.blocks {
        let weights = &made.iter().find(|(b, _)| b == block).expect("made").1;
        for b in &mut builders {
            b.push_layer(weights)?;
        }
    }
    builders
        .into_iter()
        .map(Qwen36NodeBuilder::finish)
        .collect()
}

/// A node alone, so that what is timed is its own computing: the partners of the exchange answer with zeros, except the first one, which answers with what was sent (the Nano's norm over a group of heads that two nodes
/// share needs a partner's scale that is not zero).
struct Alone;
impl Exchange for Alone {
    fn swap(&mut self, partner: usize, send: &[f32], recv: &mut [f32]) -> Result<()> {
        if partner == 1 {
            recv.copy_from_slice(send)
        } else {
            recv.fill(0.)
        }
        Ok(())
    }
}

/// What a pass would send, counted: the sums are cut as the ring's node cuts them (groups of four up to 16 KB a message, longer ones halved on 8 nodes or more) and answered with zeros.
#[derive(Default, Clone, Copy)]
struct Sent {
    steps: u64,
    messages: u64,
    datagrams: u64,
    bytes: u64,
    /// the bytes of one datagram of every step's message, summed over the steps
    one: f64,
}
impl Sent {
    fn step(&mut self, to: usize, bytes: usize) {
        let datagrams = bytes.div_ceil(1436).max(1);
        self.steps += 1;
        self.messages += to as u64;
        self.datagrams += (to * datagrams) as u64;
        self.bytes += (to * bytes) as u64;
        self.one += bytes as f64 / datagrams as f64;
    }
}
impl Exchange for Sent {
    fn swap(&mut self, _: usize, send: &[f32], recv: &mut [f32]) -> Result<()> {
        recv.fill(0.);
        self.step(1, 4 * send.len());
        Ok(())
    }
    fn radix_for(&self, bytes: usize) -> usize {
        if bytes <= 16 * 1024 { 4 } else { 2 }
    }
    fn halves(&self, bytes: usize) -> bool {
        bytes > 16 * 1024
    }
    fn swap_group(
        &mut self,
        partners: &[usize],
        _: Wire,
        packed: &[u8],
        send: &[f32],
        received: &mut [f32],
    ) -> Result<()> {
        received.fill(0.);
        self.step(
            partners.len(),
            if packed.is_empty() {
                4 * send.len()
            } else {
                packed.len()
            },
        );
        Ok(())
    }
    fn swap_packed(&mut self, _: usize, send: &[u8], recv: &mut [u8]) -> Result<()> {
        recv.fill(0);
        self.step(1, send.len());
        Ok(())
    }
}

/// The median time of a pass of one row, in milliseconds, over `tokens` passes after two to warm up.
fn median_ms(tokens: usize, mut pass: impl FnMut(u32) -> Result<()>) -> Result<f64> {
    let mut times = Vec::with_capacity(tokens);
    for i in 0..tokens + 2 {
        let t = Instant::now();
        pass(17 + 13 * i as u32)?;
        if i >= 2 {
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    times.sort_by(f64::total_cmp);
    Ok(times[times.len() / 2])
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let threads: usize = args
        .iter()
        .position(|a| a == "--threads")
        .and_then(|i| args.get(i + 1))
        .map_or(Ok(1), |v| v.parse())?;
    let speed_only = args.iter().any(|a| a == "--speed-only");
    let integers = args.iter().any(|a| a == "--int");
    // `--more`: with `--int`, also the head and the router at 7 bits; `--down`: the experts' down projections too
    let more = args.iter().any(|a| a == "--more");
    let down = args.iter().any(|a| a == "--down");
    // `--rows K`: K tokens a pass (what a pass of guesses would cost a node); a list times each in turn
    let lengths: Vec<usize> = args
        .iter()
        .position(|a| a == "--rows")
        .and_then(|i| args.get(i + 1))
        .map_or(Ok(vec![1]), |v| v.split(',').map(str::parse).collect())?;
    let context: usize = args
        .iter()
        .position(|a| a == "--context")
        .and_then(|i| args.get(i + 1))
        .map_or(Ok(0), |v| v.parse())?;
    let cfg = config(vec![Block::Linear, Block::Full]);
    let t = Instant::now();
    let embed: Arc<[u16]> = Noise(7).words(cfg.vocab * cfg.hidden, 0.7).into();
    let head = Noise(8).matrix(cfg.vocab, cfg.hidden);

    if !speed_only {
        // 1. one process against sixteen nodes
        let ids: Vec<u32> = vec![11, 4_021, 190_000, 3, 77_777, 12, 150_001, 9];
        let shortcut = |node: Qwen36Node| -> Result<Qwen36Node> {
            let node = if integers {
                node.with_integer_stack(mesh_engine::hybrid_owner::IntParts::BASE)?
            } else {
                node
            };
            if more || down {
                node.with_more_integers(more, more, down)
            } else {
                Ok(node)
            }
        };
        let mut one = build(&cfg, &embed, &head, 1, &[0])?
            .into_iter()
            .map(shortcut)
            .collect::<Result<Vec<_>>>()?;
        let want = forward_in_threads(&mut one, &ids, Wire::F32)?;
        drop(one);
        let mut sixteen = build(&cfg, &embed, &head, 16, &(0..16).collect::<Vec<_>>())?
            .into_iter()
            .map(shortcut)
            .collect::<Result<Vec<_>>>()?;
        let got = forward_in_threads(&mut sixteen, &ids, Wire::F32)?;
        let largest = want.iter().fold(0_f32, |m, x| m.max(x.abs()));
        let gap = got
            .iter()
            .zip(&want)
            .fold(0_f32, |m, (a, b)| m.max((a - b).abs()))
            / largest;
        let top = |v: &[f32]| (0..v.len()).fold(0, |best, i| if v[i] > v[best] { i } else { best });
        let same = got
            .chunks(cfg.vocab)
            .zip(want.chunks(cfg.vocab))
            .filter(|(a, b)| top(a) == top(b))
            .count();
        println!(
            "16 nodes against one process, {} rows: logits differ by {gap:.1e} of the largest, same top token in {same} of {} (built and run in {:.0} s)",
            ids.len(),
            ids.len(),
            t.elapsed().as_secs_f64()
        );

        // 2. one node's bytes
        let bytes = sixteen[0].layer_bytes();
        let (linear, full) = (bytes[0] as f64 / 1e6, bytes[1] as f64 / 1e6);
        let tables = ((cfg.vocab * cfg.hidden + cfg.vocab / 16 * cfg.hidden) * 2) as f64 / 1e6;
        println!(
            "one node of 16 holds {linear:.0} MB for a delta-net layer and {full:.0} MB for a full-attention layer; the embedding table and its rows of the head {tables:.0} MB; the 40 layers: about {:.1} GB in BF16",
            (30. * linear + 10. * full + tables) / 1e3
        );
    }

    // 3. one node's computing time, the forty layers
    let number = |name: &str, or: usize| -> std::result::Result<usize, std::num::ParseIntError> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .map_or(Ok(or), |v| v.parse())
    };
    let (nodes, layers) = (number("--nodes", 16)?, number("--layers", 40)?);
    if layers == 0 || layers % 4 != 0 {
        return Err("--layers is a multiple of 4".into());
    }
    let count = args.iter().any(|a| a == "--count");
    let cfg = config([Block::Linear, Block::Linear, Block::Linear, Block::Full].repeat(layers / 4));
    let mut node = build(&cfg, &embed, &head, nodes, &[0])?.remove(0);
    if integers {
        node = node.with_integer_stack(mesh_engine::hybrid_owner::IntParts::BASE)?;
    }
    if more || down {
        node = node.with_more_integers(more, more, down)?;
    }
    node.set_threads(threads);
    let attention_threads: usize = args
        .iter()
        .position(|a| a == "--attention-threads")
        .and_then(|i| args.get(i + 1))
        .map_or(Ok(0), |v| v.parse())?;
    let compact = args.iter().any(|a| a == "--compact-cache");
    node.set_attention_threads(attention_threads);
    node.set_cache_kind(if compact {
        mesh_engine::qwen36::CacheKind::Bf16
    } else {
        mesh_engine::qwen36::CacheKind::F32
    })?;
    // a conversation already `context` tokens long, read before the timing
    if context > 0 {
        let ids: Vec<u32> = (0..context as u32).map(|i| 1000 + i % 5000).collect();
        for piece in ids.chunks(64) {
            node.read_tokens(piece, &mut Alone, Wire::F32)?;
        }
    }
    // `--read`: the pass of a prompt, no logits; fewer passes when they are long
    let read = args.iter().any(|a| a == "--read");
    let kind = match (integers, more) {
        (true, true) => "integer stack with head and router at 7 bits",
        (true, false) => "integer stack",
        (false, true) => "head and router at 7 bits",
        (false, false) => "BF16",
    };
    for &rows in &lengths {
        let passes = (400 / rows).clamp(3, 20);
        // two passes before the times are counted: the first ones find the weights cold
        for token in [3_u32, 4] {
            node.forward_read(
                &(0..rows as u32).map(|i| token + 31 * i).collect::<Vec<_>>(),
                &mut Alone,
                Wire::F32,
            )?;
        }
        let _ = node.take_times();
        let runs: Vec<f64> = (0..3)
            .map(|_| {
                median_ms(passes, |token| {
                    let ids: Vec<u32> = (0..rows as u32).map(|i| token + 31 * i).collect();
                    if read {
                        node.forward_read(&ids, &mut Alone, Wire::F32)
                    } else {
                        node.forward(&ids, &mut Alone, Wire::F32).map(drop)
                    }
                })
            })
            .collect::<std::result::Result<_, _>>()?;
        let times = node.take_times();
        let per_row = |d: std::time::Duration| d.as_secs_f64() * 1e3 / times.rows.max(1) as f64;
        println!(
            "one node of {nodes}, a pass of {rows} token(s) after {context} of context, {kind}, {threads} thread(s), {layers} layers{}: {:.1} ms (three medians of {passes} passes: {:.1}, {:.1}, {:.1})",
            if read { "" } else { " and the head" },
            runs.iter().copied().fold(f64::INFINITY, f64::min),
            runs[0],
            runs[1],
            runs[2]
        );
        println!(
            "    attention over the context: threads {}, cache {}",
            if attention_threads == 0 {
                threads
            } else {
                attention_threads
            },
            if compact { "BF16" } else { "float32" }
        );
        println!(
            "    per token: mixers {:.3} ms, experts {:.3} ms (the mean of every pass)",
            per_row(times.mixer),
            per_row(times.experts)
        );
        let per_pass = |d: std::time::Duration| d.as_secs_f64() * 1e3 / times.passes.max(1) as f64;
        println!(
            "    per pass, means: the whole {:.2} ms, of it the table {:.2} and the sums (answered at once) {:.2}",
            per_pass(times.total),
            per_pass(times.embed),
            per_pass(times.exchange)
        );
        if count {
            let mut sent = Sent::default();
            let ids: Vec<u32> = (0..rows as u32).map(|i| 5 + 31 * i).collect();
            node.forward_read(&ids, &mut sent, mesh_engine::wire_choice::INT4)?;
            println!(
                "    sent by node 0 in a pass of {rows} row(s), {layers} layers, 4-bit wire: steps {} messages {} datagrams {} bytes {} first-datagram-bytes {:.0}",
                sent.steps, sent.messages, sent.datagrams, sent.bytes, sent.one
            );
        }
    }
    Ok(())
}
