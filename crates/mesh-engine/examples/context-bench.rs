//! Development-only (ADR 0098): what the length of the context costs the attention of Qwen3-30B-A3B on this machine.
//!
//! One layer with the real geometry (hidden size 2048, 32 query heads and 4 key/value heads of 128, RoPE theta 1e6, query and key norms over each head) and synthetic
//! weights. The cache is filled with chunks of 64 tokens (the prompt step: the cost of a chunk at each depth is printed), then 32 single tokens are appended (the decode
//! steps) and the time of the `attend` phase of the profile (the scores against the cache, the softmax and the sum over the values) is read, apart from the
//! projections, which do not depend on the context. The engine's cache is F32 and refuses a capacity above 4,096 positions, so the contexts stop at 4,000.
//!
//!     cargo run --release -p mesh-engine --example context-bench -- [CONTEXT ...]
use mesh_engine::{AttentionConfig, CausalAttention, RmsNorm, Tensor, profile};
use std::time::Instant;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
}
fn tensor(rng: &mut Lcg, rows: usize, cols: usize, scale: f32) -> Tensor {
    Tensor::new(
        rows,
        cols,
        (0..rows * cols).map(|_| rng.next() * scale).collect(),
    )
    .unwrap()
}
fn decode_attend_ns(decode: bool) -> u64 {
    profile::snapshot()
        .into_iter()
        .filter(|(d, name, _, _)| *d == decode && *name == "attend")
        .map(|(_, _, ns, _)| ns)
        .sum()
}
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let mut contexts: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("a context length"))
        .collect();
    if contexts.is_empty() {
        contexts = vec![32, 128, 512, 1024, 2048, 3072, 4000];
    }
    // MESH_HEADS and MESH_KV_HEADS (default 32 and 4) change the query heads and key/value heads of the layer: 2 and 1 is what one owner serves when the heads are
    // shared among 16 owners (ADR 0100), and the cache of a layer is then that many times smaller.
    let env = |name: &str, default: usize| {
        std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
    };
    let (hidden, heads, kv_heads, head, layers) = (
        2048usize,
        env("MESH_HEADS", 32),
        env("MESH_KV_HEADS", 4),
        128usize,
        48usize,
    );
    let mut rng = Lcg(7);
    let weights = [
        tensor(&mut rng, heads * head, hidden, 0.05),
        tensor(&mut rng, kv_heads * head, hidden, 0.05),
        tensor(&mut rng, kv_heads * head, hidden, 0.05),
        tensor(&mut rng, hidden, heads * head, 0.05),
    ];
    let norm = || RmsNorm::new(vec![1.0; head], 1e-6).unwrap();
    let attention = CausalAttention::new(
        AttentionConfig {
            query_heads: heads,
            kv_heads,
            rope_theta: 1e6,
            max_positions: 40960,
        },
        weights,
        Some(norm()),
        Some(norm()),
    )
    .unwrap();
    profile::set(true);
    let reps = 32usize;
    println!(
        "{:>8} {:>14} {:>14} | decode step of one layer: {:>10} {:>10} | for {layers} layers: {:>10} | prompt chunk of 64 at this depth: attend a layer",
        "context", "KV a layer MB", "KV 48 layers MB", "wall ms", "attend ms", "attend ms"
    );
    for &n in &contexts {
        assert!(
            n + reps <= 4096,
            "the engine's cache stops at 4,096 positions"
        );
        let capacity = n + reps;
        let bytes = attention.cache_payload_bytes(capacity).unwrap();
        let mut session = attention.session(capacity, usize::MAX).unwrap();
        // The prompt: chunks of 64 tokens; the last chunk's attend time shows the cost of a chunk at the depth it reaches.
        profile::set_mode(false);
        let mut filled = 0;
        let mut last_chunk_ms = 0.0;
        while filled < n {
            let chunk = 64.min(n - filled);
            let input = tensor(&mut rng, chunk, hidden, 1.0);
            let before = decode_attend_ns(false);
            session.append(&input, usize::MAX).unwrap();
            last_chunk_ms = (decode_attend_ns(false) - before) as f64 / 1e6;
            filled += chunk;
        }
        profile::set_mode(true);
        let before = decode_attend_ns(true);
        let mut walls = Vec::with_capacity(reps);
        for _ in 0..reps {
            let x = tensor(&mut rng, 1, hidden, 1.0);
            let started = Instant::now();
            session.append(&x, usize::MAX).unwrap();
            walls.push(started.elapsed().as_secs_f64() * 1e3);
        }
        let attend = (decode_attend_ns(true) - before) as f64 / 1e6 / reps as f64;
        println!(
            "{n:>8} {:>14.1} {:>14.1} | {:>35.3} {:>10.4} | {:>10.2} | {:>10.3}",
            bytes as f64 / 1e6,
            bytes as f64 * layers as f64 / 1e6,
            median(walls),
            attend,
            attend * layers as f64,
            last_chunk_ms
        );
    }
}
