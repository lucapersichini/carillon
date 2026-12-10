//! Development-only (ADR 0100, after the independent study): the attention of one decode step of Qwen3-30B-A3B against a cache of `n` positions, the engine's loop
//! (`attend_exact`, copied here for one token over flat caches) against a loop that takes the eight query heads of a key/value head together.
//!
//! The reading asked: can the context cost of `docs/benchmarks/context-cost.md` (40 to 82 ms a decode step at 512 tokens, 222 to 367 at 2,048) be cut with the result unchanged
//! bit for bit? The cache stays F32 and row-major. What changes is the order of the loops, never the order of the operations inside a result:
//!
//! - the scores: for one position the eight heads of the group advance together, `acc[h] = acc[h] + q[h][i] * k[i]` in the order of `i`, as `dot_reference` does for each of
//!   them (a multiplication and then an addition, nothing fused); four positions at once so the chains overlap. The key row is read once for the eight heads, not eight times;
//! - the exponentials and their sum are the engine's own (an f64 `exp` each, summed in the order of the positions);
//! - the weighted values: for each position, in order, the value row is added to the eight outputs (`out[h][d] = out[h][d] + p[h] * v[d]`); one pass over the values, not eight.
//!
//! The same bodies are also compiled with AVX2 (no FMA: a fused multiply-add rounds once and would change the bits) and used when the CPU has it.
//!
//!     cargo run --release -p mesh-engine --example attend-group-bench -- [CONTEXT ...]
// The loops index the arrays the way the kernels they stand for do (a lane, a head, a position); an iterator chain would hide that.
#![allow(clippy::needless_range_loop, clippy::type_complexity)]
use mesh_engine::exact::dot_eight;
use std::time::Instant;

const HEADS: usize = 32;
const KV_HEADS: usize = 4;
const DIM: usize = 128;
const GROUP: usize = HEADS / KV_HEADS;
const KV: usize = KV_HEADS * DIM;
const POSITIONS_AT_ONCE: usize = 4;
const AVX2_POSITIONS: usize = 8;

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
fn dot_reference(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0., |s, (a, b)| s + a * b)
}

#[derive(Default, Clone, Copy)]
struct Split {
    scores: f64,
    exps: f64,
    values: f64,
}

/// `attend_exact` of the engine for one token at the end of `n` positions, over flat caches; the time of each of its three stages is added to `split`.
fn engine_loop(q: &[f32], keys: &[f32], values: &[f32], n: usize, split: &mut Split) -> Vec<f32> {
    let end = n - 1;
    let mut context = vec![0_f32; HEADS * DIM];
    let mut scores = vec![0_f32; n];
    let mut exps = vec![0_f64; n];
    let scale = (DIM as f32).sqrt().recip();
    let rows = |past: usize| {
        (
            &keys[past * KV..(past + 1) * KV],
            &values[past * KV..(past + 1) * KV],
        )
    };
    for head in 0..HEADS {
        let kv_head = head / GROUP;
        let kv_range = kv_head * DIM..(kv_head + 1) * DIM;
        let query = &q[head * DIM..(head + 1) * DIM];
        let started = Instant::now();
        let mut past = 0;
        while past + 8 <= end + 1 {
            let keys8: [&[f32]; 8] = std::array::from_fn(|j| &rows(past + j).0[kv_range.clone()]);
            let dots = dot_eight(query, keys8);
            for (score, dot) in scores[past..past + 8].iter_mut().zip(dots) {
                *score = dot * scale;
            }
            past += 8;
        }
        for (at, score) in scores[past..=end].iter_mut().enumerate() {
            *score = dot_reference(query, &rows(past + at).0[kv_range.clone()]) * scale;
        }
        assert!(scores[..=end].iter().all(|s| s.is_finite()));
        split.scores += started.elapsed().as_secs_f64();
        let started = Instant::now();
        let max = scores[..=end]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        for (exp, score) in exps[..=end].iter_mut().zip(&scores[..=end]) {
            *exp = (f64::from(*score) - f64::from(max)).exp();
        }
        let sum: f64 = exps[..=end].iter().sum();
        split.exps += started.elapsed().as_secs_f64();
        let started = Instant::now();
        let out = &mut context[head * DIM..(head + 1) * DIM];
        for (past, exp) in exps[..=end].iter().enumerate() {
            let probability = (exp / sum) as f32;
            let value = &rows(past).1[kv_range.clone()];
            for (total, x) in out.iter_mut().zip(value) {
                *total += probability * x;
            }
        }
        split.values += started.elapsed().as_secs_f64();
    }
    context
}

/// The scores of the eight heads of key/value head `g` against positions `0..n`: `scores[h * n + position]`. `qt[i * GROUP + h]` is the query transposed.
#[inline(always)]
fn group_scores_body<const P: usize>(
    qt: &[f32],
    keys: &[f32],
    g: usize,
    n: usize,
    scale: f32,
    scores: &mut [f32],
) {
    let mut position = 0;
    while position + P <= n {
        let rows: [&[f32]; P] =
            std::array::from_fn(|p| &keys[(position + p) * KV + g * DIM..][..DIM]);
        let mut acc = [[0_f32; GROUP]; P];
        for i in 0..DIM {
            let q8: [f32; GROUP] = qt[i * GROUP..][..GROUP].try_into().unwrap();
            for p in 0..P {
                let k = rows[p][i];
                for h in 0..GROUP {
                    acc[p][h] += q8[h] * k;
                }
            }
        }
        for p in 0..P {
            for h in 0..GROUP {
                scores[h * n + position + p] = acc[p][h] * scale;
            }
        }
        position += P;
    }
    while position < n {
        let row = &keys[position * KV + g * DIM..][..DIM];
        let mut acc = [0_f32; GROUP];
        for i in 0..DIM {
            let q8: [f32; GROUP] = qt[i * GROUP..][..GROUP].try_into().unwrap();
            for h in 0..GROUP {
                acc[h] += q8[h] * row[i];
            }
        }
        for h in 0..GROUP {
            scores[h * n + position] = acc[h] * scale;
        }
        position += 1;
    }
}
/// The weighted values of the eight heads: one pass over the value rows, each output adding in the order of the positions.
#[inline(always)]
fn group_values_body(probabilities: &[f32], values: &[f32], g: usize, n: usize, out: &mut [f32]) {
    out.fill(0.);
    for position in 0..n {
        let value = &values[position * KV + g * DIM..][..DIM];
        for h in 0..GROUP {
            let p = probabilities[h * n + position];
            for (total, x) in out[h * DIM..(h + 1) * DIM].iter_mut().zip(value) {
                *total += p * x;
            }
        }
    }
}
/// The same sums with the accumulators of `HB` heads times `DB` columns kept in registers while the positions go by (the order of the additions of each output is still the
/// order of the positions): no load and store of the output at every position.
#[inline(always)]
fn group_values_blocked_body<const HB: usize, const DB: usize>(
    probabilities: &[f32],
    values: &[f32],
    g: usize,
    n: usize,
    out: &mut [f32],
) {
    for h0 in (0..GROUP).step_by(HB) {
        for d0 in (0..DIM).step_by(DB) {
            let mut acc = [[0_f32; DB]; HB];
            for position in 0..n {
                let value: &[f32; DB] = values[position * KV + g * DIM + d0..][..DB]
                    .try_into()
                    .unwrap();
                for hh in 0..HB {
                    let p = probabilities[(h0 + hh) * n + position];
                    for d in 0..DB {
                        acc[hh][d] += p * value[d];
                    }
                }
            }
            for hh in 0..HB {
                out[(h0 + hh) * DIM + d0..][..DB].copy_from_slice(&acc[hh]);
            }
        }
    }
}
macro_rules! blocked_pair {
    ($plain:ident, $avx:ident, $hb:expr, $db:expr) => {
        fn $plain(p: &[f32], v: &[f32], g: usize, n: usize, out: &mut [f32]) {
            group_values_blocked_body::<$hb, $db>(p, v, g, n, out)
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        unsafe fn $avx(p: &[f32], v: &[f32], g: usize, n: usize, out: &mut [f32]) {
            group_values_blocked_body::<$hb, $db>(p, v, g, n, out)
        }
    };
}
blocked_pair!(blocked_4_16, blocked_4_16_avx2, 4, 16);
blocked_pair!(blocked_2_32, blocked_2_32_avx2, 2, 32);
blocked_pair!(blocked_8_8, blocked_8_8_avx2, 8, 8);
blocked_pair!(blocked_4_32, blocked_4_32_avx2, 4, 32);
blocked_pair!(blocked_8_16, blocked_8_16_avx2, 8, 16);

fn group_scores_plain(
    qt: &[f32],
    keys: &[f32],
    g: usize,
    n: usize,
    scale: f32,
    scores: &mut [f32],
) {
    group_scores_body::<POSITIONS_AT_ONCE>(qt, keys, g, n, scale, scores)
}
fn group_values_plain(probabilities: &[f32], values: &[f32], g: usize, n: usize, out: &mut [f32]) {
    group_values_body(probabilities, values, g, n, out)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn group_scores_avx2(
    qt: &[f32],
    keys: &[f32],
    g: usize,
    n: usize,
    scale: f32,
    scores: &mut [f32],
) {
    group_scores_body::<AVX2_POSITIONS>(qt, keys, g, n, scale, scores)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn group_values_avx2(
    probabilities: &[f32],
    values: &[f32],
    g: usize,
    n: usize,
    out: &mut [f32],
) {
    group_values_body(probabilities, values, g, n, out)
}

fn group_loop(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    n: usize,
    avx2: bool,
    split: &mut Split,
) -> Vec<f32> {
    let mut context = vec![0_f32; HEADS * DIM];
    let scale = (DIM as f32).sqrt().recip();
    let mut scores = vec![0_f32; GROUP * n];
    let mut probabilities = vec![0_f32; GROUP * n];
    let mut exps = vec![0_f64; n];
    let mut qt = vec![0_f32; DIM * GROUP];
    for g in 0..KV_HEADS {
        for h in 0..GROUP {
            for i in 0..DIM {
                qt[i * GROUP + h] = q[(g * GROUP + h) * DIM + i];
            }
        }
        let started = Instant::now();
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: the caller checked that the CPU has AVX2.
            unsafe { group_scores_avx2(&qt, keys, g, n, scale, &mut scores) };
        } else {
            group_scores_plain(&qt, keys, g, n, scale, &mut scores);
        }
        #[cfg(not(target_arch = "x86_64"))]
        group_scores_plain(&qt, keys, g, n, scale, &mut scores);
        assert!(scores.iter().all(|s| s.is_finite()));
        split.scores += started.elapsed().as_secs_f64();
        let started = Instant::now();
        for h in 0..GROUP {
            let row = &scores[h * n..(h + 1) * n];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for (exp, score) in exps.iter_mut().zip(row) {
                *exp = (f64::from(*score) - f64::from(max)).exp();
            }
            let sum: f64 = exps.iter().sum();
            for (probability, exp) in probabilities[h * n..(h + 1) * n].iter_mut().zip(&exps) {
                *probability = (exp / sum) as f32;
            }
        }
        split.exps += started.elapsed().as_secs_f64();
        let started = Instant::now();
        let out = &mut context[g * GROUP * DIM..(g + 1) * GROUP * DIM];
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: the caller checked that the CPU has AVX2.
            unsafe { group_values_avx2(&probabilities, values, g, n, out) };
        } else {
            group_values_plain(&probabilities, values, g, n, out);
        }
        #[cfg(not(target_arch = "x86_64"))]
        group_values_plain(&probabilities, values, g, n, out);
        split.values += started.elapsed().as_secs_f64();
    }
    context
}

/// The same four groups, one thread each (they are independent: nothing changes inside a result). Needs AVX2.
#[cfg(target_arch = "x86_64")]
fn group_loop_threads(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    n: usize,
    threads: usize,
) -> Vec<f32> {
    let mut context = vec![0_f32; HEADS * DIM];
    let scale = (DIM as f32).sqrt().recip();
    let per_thread = KV_HEADS.div_ceil(threads);
    std::thread::scope(|scope| {
        for (t, chunk) in context.chunks_mut(per_thread * GROUP * DIM).enumerate() {
            scope.spawn(move || {
                let mut scores = vec![0_f32; GROUP * n];
                let mut probabilities = vec![0_f32; GROUP * n];
                let mut exps = vec![0_f64; n];
                let mut qt = vec![0_f32; DIM * GROUP];
                for (j, out) in chunk.chunks_mut(GROUP * DIM).enumerate() {
                    let g = t * per_thread + j;
                    for h in 0..GROUP {
                        for i in 0..DIM {
                            qt[i * GROUP + h] = q[(g * GROUP + h) * DIM + i];
                        }
                    }
                    // SAFETY: the caller checked that the CPU has AVX2.
                    unsafe { group_scores_avx2(&qt, keys, g, n, scale, &mut scores) };
                    assert!(scores.iter().all(|s| s.is_finite()));
                    for h in 0..GROUP {
                        let row = &scores[h * n..(h + 1) * n];
                        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        for (exp, score) in exps.iter_mut().zip(row) {
                            *exp = (f64::from(*score) - f64::from(max)).exp();
                        }
                        let sum: f64 = exps.iter().sum();
                        for (probability, exp) in
                            probabilities[h * n..(h + 1) * n].iter_mut().zip(&exps)
                        {
                            *probability = (exp / sum) as f32;
                        }
                    }
                    // SAFETY: as above.
                    unsafe { group_values_avx2(&probabilities, values, g, n, out) };
                }
            });
        }
    });
    context
}

// ---- The scores of a shard of `GH` query heads of one key/value head (the owners' case: 2 heads) against `n` positions: three ways, each result in the order of `dot_reference`.
/// The engine's way: eight positions at once, one head after another (`dot_eight`).
fn shard_scores_engine<const GH: usize>(
    q: &[f32],
    keys: &[f32],
    n: usize,
    scale: f32,
    scores: &mut [f32],
) {
    for h in 0..GH {
        let query = &q[h * DIM..(h + 1) * DIM];
        let mut past = 0;
        while past + 8 <= n {
            let keys8: [&[f32]; 8] =
                std::array::from_fn(|j| &keys[(past + j) * DIM..(past + j + 1) * DIM]);
            let dots = dot_eight(query, keys8);
            for j in 0..8 {
                scores[h * n + past + j] = dots[j] * scale;
            }
            past += 8;
        }
        for at in past..n {
            scores[h * n + at] = dot_reference(query, &keys[at * DIM..(at + 1) * DIM]) * scale;
        }
    }
}
/// The heads of the shard together over row-major keys (the kernel of the session peer, with `GH` lanes).
#[inline(always)]
fn shard_scores_rows_body<const GH: usize, const P: usize>(
    qt: &[f32],
    keys: &[f32],
    n: usize,
    scale: f32,
    scores: &mut [f32],
) {
    let mut position = 0;
    while position + P <= n {
        let rows: [&[f32]; P] = std::array::from_fn(|p| &keys[(position + p) * DIM..][..DIM]);
        let mut acc = [[0_f32; GH]; P];
        for i in 0..DIM {
            let q8: [f32; GH] = qt[i * GH..][..GH].try_into().unwrap();
            for p in 0..P {
                let k = rows[p][i];
                for h in 0..GH {
                    acc[p][h] += q8[h] * k;
                }
            }
        }
        for p in 0..P {
            for h in 0..GH {
                scores[h * n + position + p] = acc[p][h] * scale;
            }
        }
        position += P;
    }
    while position < n {
        let row = &keys[position * DIM..][..DIM];
        let mut acc = [0_f32; GH];
        for i in 0..DIM {
            for h in 0..GH {
                acc[h] += qt[i * GH + h] * row[i];
            }
        }
        for h in 0..GH {
            scores[h * n + position] = acc[h] * scale;
        }
        position += 1;
    }
}
/// The keys of one key/value head laid out by blocks of eight positions: `blocked[(block * DIM + i) * 8 + lane]` is element `i` of position `block * 8 + lane`.
fn block_keys(keys: &[f32], n: usize) -> Vec<f32> {
    let blocks = n.div_ceil(8);
    let mut blocked = vec![0_f32; blocks * DIM * 8];
    for position in 0..n {
        for i in 0..DIM {
            blocked[((position / 8) * DIM + i) * 8 + position % 8] = keys[position * DIM + i];
        }
    }
    blocked
}
/// The heads of the shard over the blocked keys: for each element `i` one load of eight positions and one broadcast of each head's query element; `Q` blocks at once.
#[inline(always)]
fn shard_scores_blocked_body<const GH: usize, const Q: usize>(
    q: &[f32],
    blocked: &[f32],
    n: usize,
    scale: f32,
    scores: &mut [f32],
) {
    let blocks = n.div_ceil(8);
    let mut run = |first: usize, count: usize| {
        let mut acc = [[[0_f32; 8]; GH]; Q];
        for i in 0..DIM {
            for b in 0..Q {
                if b < count {
                    let k: &[f32; 8] = blocked[((first + b) * DIM + i) * 8..][..8]
                        .try_into()
                        .unwrap();
                    for h in 0..GH {
                        let qh = q[h * DIM + i];
                        for lane in 0..8 {
                            acc[b][h][lane] += qh * k[lane];
                        }
                    }
                }
            }
        }
        for b in 0..count {
            for h in 0..GH {
                for lane in 0..8 {
                    let position = (first + b) * 8 + lane;
                    if position < n {
                        scores[h * n + position] = acc[b][h][lane] * scale;
                    }
                }
            }
        }
    };
    let mut block = 0;
    while block + Q <= blocks {
        run(block, Q);
        block += Q;
    }
    if block < blocks {
        run(block, blocks - block);
    }
}
macro_rules! shard_variants {
    ($rows:ident, $rows_avx:ident, $blk:ident, $blk_avx:ident, $gh:expr, $p:expr, $q_sse:expr, $q_avx:expr) => {
        fn $rows(qt: &[f32], keys: &[f32], n: usize, scale: f32, scores: &mut [f32]) {
            shard_scores_rows_body::<$gh, 4>(qt, keys, n, scale, scores)
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        unsafe fn $rows_avx(qt: &[f32], keys: &[f32], n: usize, scale: f32, scores: &mut [f32]) {
            shard_scores_rows_body::<$gh, $p>(qt, keys, n, scale, scores)
        }
        fn $blk(q: &[f32], blocked: &[f32], n: usize, scale: f32, scores: &mut [f32]) {
            shard_scores_blocked_body::<$gh, $q_sse>(q, blocked, n, scale, scores)
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        unsafe fn $blk_avx(q: &[f32], blocked: &[f32], n: usize, scale: f32, scores: &mut [f32]) {
            shard_scores_blocked_body::<$gh, $q_avx>(q, blocked, n, scale, scores)
        }
    };
}
shard_variants!(rows_gh2, rows_gh2_avx2, blk_gh2, blk_gh2_avx2, 2, 8, 2, 4);
shard_variants!(rows_gh8, rows_gh8_avx2, blk_gh8, blk_gh8_avx2, 8, 8, 1, 1);

fn shard_experiment(avx2: bool, rng: &mut Lcg, contexts: &[usize]) {
    println!(
        "\nthe scores of a shard of GH query heads of one key/value head, one layer, one decode step, ms (the owners' case is GH = 2)"
    );
    println!(
        "{:>4} {:>6} | {:>9} | {:>9} {:>9} | {:>9} {:>9} | equal",
        "GH", "n", "engine", "rows", "rows avx2", "blocked", "blk avx2"
    );
    for &n in contexts {
        let keys: Vec<f32> = (0..n * DIM).map(|_| rng.next() * 3.).collect();
        let blocked = block_keys(&keys, n);
        let scale = (DIM as f32).sqrt().recip();
        let reps = (600_000_usize / n).clamp(9, 800);
        let time = |run: &dyn Fn(&mut [f32])| {
            let mut scores = vec![0_f32; 8 * n];
            run(&mut scores);
            let mut times = Vec::new();
            for _ in 0..reps {
                let started = Instant::now();
                run(&mut scores);
                times.push(started.elapsed().as_secs_f64() * 1e3);
            }
            (median(times), scores)
        };
        for gh in [2_usize, 8] {
            let q: Vec<f32> = (0..gh * DIM).map(|_| rng.next() * 3.).collect();
            let mut qt = vec![0_f32; gh * DIM];
            for h in 0..gh {
                for i in 0..DIM {
                    qt[i * gh + h] = q[h * DIM + i];
                }
            }
            let (engine, want) = if gh == 2 {
                time(&|s| shard_scores_engine::<2>(&q, &keys, n, scale, s))
            } else {
                time(&|s| shard_scores_engine::<8>(&q, &keys, n, scale, s))
            };
            let want = &want[..gh * n];
            let (rows, got_rows) = if gh == 2 {
                time(&|s| rows_gh2(&qt, &keys, n, scale, s))
            } else {
                time(&|s| rows_gh8(&qt, &keys, n, scale, s))
            };
            let (blk, got_blk) = if gh == 2 {
                time(&|s| blk_gh2(&q, &blocked, n, scale, s))
            } else {
                time(&|s| blk_gh8(&q, &blocked, n, scale, s))
            };
            let mut equal =
                bits(&got_rows[..gh * n]) == bits(want) && bits(&got_blk[..gh * n]) == bits(want);
            let (mut rows_avx, mut blk_avx) = (f64::NAN, f64::NAN);
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                let (t, got) = if gh == 2 {
                    time(&|s| unsafe { rows_gh2_avx2(&qt, &keys, n, scale, s) })
                } else {
                    time(&|s| unsafe { rows_gh8_avx2(&qt, &keys, n, scale, s) })
                };
                rows_avx = t;
                equal &= bits(&got[..gh * n]) == bits(want);
                let (t, got) = if gh == 2 {
                    time(&|s| unsafe { blk_gh2_avx2(&q, &blocked, n, scale, s) })
                } else {
                    time(&|s| unsafe { blk_gh8_avx2(&q, &blocked, n, scale, s) })
                };
                blk_avx = t;
                equal &= bits(&got[..gh * n]) == bits(want);
            }
            println!(
                "{gh:>4} {n:>6} | {engine:>9.4} | {rows:>9.4} {rows_avx:>9.4} | {blk:>9.4} {blk_avx:>9.4} | {equal}"
            );
        }
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn main() {
    let mut contexts: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("a context length"))
        .collect();
    if contexts.is_empty() {
        contexts = vec![32, 128, 512, 1024, 2048, 4000, 8192];
    }
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    println!(
        "avx2 on this CPU: {avx2}; one layer, one decode step, 32 query heads over 4 key/value heads of 128; ms are per layer, x48 for the model"
    );
    // Bit-for-bit check at awkward lengths first, with values of mixed signs and sizes.
    let mut rng = Lcg(11);
    for n in [1_usize, 2, 3, 4, 5, 7, 8, 9, 13, 31, 64, 100, 257] {
        let q: Vec<f32> = (0..HEADS * DIM).map(|_| rng.next() * 6.).collect();
        let keys: Vec<f32> = (0..n * KV).map(|_| rng.next() * 6.).collect();
        let values: Vec<f32> = (0..n * KV).map(|_| rng.next() * 4.).collect();
        let want = engine_loop(&q, &keys, &values, n, &mut Split::default());
        for use_avx2 in [false, true] {
            if use_avx2 && !avx2 {
                continue;
            }
            let got = group_loop(&q, &keys, &values, n, use_avx2, &mut Split::default());
            assert_eq!(bits(&got), bits(&want), "n = {n}, avx2 = {use_avx2}");
        }
    }
    println!("bit for bit equal to the engine's loop at 13 lengths (1 to 257), plain and AVX2");
    println!(
        "{:>6} {:>8} | {:>9} {:>9} {:>9} {:>9} | {:>9} {:>9} {:>9} {:>9} | {:>9} {:>9} {:>9} {:>9} | {:>8} {:>8} | equal",
        "n",
        "KV MB",
        "engine",
        "scores",
        "exps",
        "values",
        "group",
        "scores",
        "exps",
        "values",
        "group+avx",
        "scores",
        "exps",
        "values",
        "x plain",
        "x avx2"
    );
    // The weighted values alone: the plain loop against the register-blocked ones (the output of every one must equal the plain loop's).
    println!(
        "\nthe weighted values of one key/value head (8 query heads), ms; HBxDB = heads x columns kept in registers"
    );
    println!(
        "{:>6} | {:>9} {:>9} | {:>9} {:>9} {:>9} {:>9} {:>9} (plain)  | {:>9} {:>9} {:>9} {:>9} {:>9} (avx2)",
        "n",
        "plain",
        "plain avx",
        "4x16",
        "2x32",
        "8x8",
        "4x32",
        "8x16",
        "4x16",
        "2x32",
        "8x8",
        "4x32",
        "8x16"
    );
    type Values = fn(&[f32], &[f32], usize, usize, &mut [f32]);
    let plain_variants: [Values; 5] = [
        blocked_4_16,
        blocked_2_32,
        blocked_8_8,
        blocked_4_32,
        blocked_8_16,
    ];
    #[cfg(target_arch = "x86_64")]
    let avx_variants: [unsafe fn(&[f32], &[f32], usize, usize, &mut [f32]); 5] = [
        blocked_4_16_avx2,
        blocked_2_32_avx2,
        blocked_8_8_avx2,
        blocked_4_32_avx2,
        blocked_8_16_avx2,
    ];
    for &n in &contexts {
        let probabilities: Vec<f32> = (0..GROUP * n).map(|_| rng.next().abs()).collect();
        let values: Vec<f32> = (0..n * KV).map(|_| rng.next() * 3.).collect();
        let reps = (400_000_usize / n).clamp(9, 600);
        let time = |run: &dyn Fn(&mut [f32])| {
            let mut out = vec![0_f32; GROUP * DIM];
            run(&mut out);
            let mut times = Vec::new();
            for _ in 0..reps {
                let started = Instant::now();
                run(&mut out);
                times.push(started.elapsed().as_secs_f64() * 1e3);
            }
            (median(times), out)
        };
        let (base, want) = time(&|out| group_values_plain(&probabilities, &values, 1, n, out));
        let mut row = format!("{n:>6} | {base:>9.4} ");
        let avx_base = if avx2 {
            time(&|out| unsafe { group_values_avx2(&probabilities, &values, 1, n, out) }).0
        } else {
            f64::NAN
        };
        row += &format!("{avx_base:>9.4} |");
        for variant in &plain_variants {
            let (t, got) = time(&|out| variant(&probabilities, &values, 1, n, out));
            assert_eq!(bits(&got), bits(&want), "blocked values differ at n = {n}");
            row += &format!(" {t:>9.4}");
        }
        row += "           |";
        #[cfg(target_arch = "x86_64")]
        for variant in &avx_variants {
            if avx2 {
                let (t, got) = time(&|out| unsafe { variant(&probabilities, &values, 1, n, out) });
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "blocked avx2 values differ at n = {n}"
                );
                row += &format!(" {t:>9.4}");
            }
        }
        println!("{row}");
    }
    shard_experiment(avx2, &mut rng, &contexts);
    println!();
    for &n in &contexts {
        let q: Vec<f32> = (0..HEADS * DIM).map(|_| rng.next() * 3.).collect();
        let keys: Vec<f32> = (0..n * KV).map(|_| rng.next() * 3.).collect();
        let values: Vec<f32> = (0..n * KV).map(|_| rng.next() * 3.).collect();
        let reps = (200_000_usize / n).clamp(7, 400);
        let measure = |run: &dyn Fn(&mut Split) -> Vec<f32>| {
            run(&mut Split::default());
            let mut totals = Vec::new();
            let mut splits = Vec::new();
            let mut last = Vec::new();
            for _ in 0..reps {
                let mut split = Split::default();
                let started = Instant::now();
                last = run(&mut split);
                totals.push(started.elapsed().as_secs_f64() * 1e3);
                splits.push(split);
            }
            let pick = |f: fn(&Split) -> f64| median(splits.iter().map(|s| f(s) * 1e3).collect());
            (
                median(totals),
                pick(|s| s.scores),
                pick(|s| s.exps),
                pick(|s| s.values),
                last,
            )
        };
        let (e_total, e_s, e_e, e_v, e_out) =
            measure(&|split| engine_loop(&q, &keys, &values, n, split));
        let (g_total, g_s, g_e, g_v, g_out) =
            measure(&|split| group_loop(&q, &keys, &values, n, false, split));
        let (a_total, a_s, a_e, a_v, a_out) = if avx2 {
            measure(&|split| group_loop(&q, &keys, &values, n, true, split))
        } else {
            (f64::NAN, f64::NAN, f64::NAN, f64::NAN, g_out.clone())
        };
        let equal = bits(&e_out) == bits(&g_out) && bits(&e_out) == bits(&a_out);
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            let mut line = String::from("       threads (avx2 kernel, one group each):");
            for threads in [2_usize, 4] {
                let mut times = Vec::new();
                let mut last = Vec::new();
                for _ in 0..reps {
                    let started = Instant::now();
                    last = group_loop_threads(&q, &keys, &values, n, threads);
                    times.push(started.elapsed().as_secs_f64() * 1e3);
                }
                assert_eq!(bits(&last), bits(&e_out), "threads = {threads}");
                let t = median(times);
                line += &format!(
                    "  {threads} threads {t:.3} ms (x{:.2} of the engine's loop)",
                    e_total / t
                );
            }
            println!("{line}");
        }
        println!(
            "{n:>6} {:>8.1} | {e_total:>9.3} {e_s:>9.3} {e_e:>9.3} {e_v:>9.3} | {g_total:>9.3} {g_s:>9.3} {g_e:>9.3} {g_v:>9.3} | {a_total:>9.3} {a_s:>9.3} {a_e:>9.3} {a_v:>9.3} | {:>8.2} {:>8.2} | {equal}",
            (2 * n * KV * 4) as f64 / 1e6,
            e_total / g_total,
            e_total / a_total
        );
    }
}
