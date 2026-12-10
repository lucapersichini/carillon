//! PERF-269 probe: one node's full-attention work of a token at a long context (ring of 16, split: the node holds 1 position in 8 of one key/value head and computes its 8 query heads), ten layers.
//! Two questions: (1) what several rows cost when each goes through the cache alone (as the engine does now) and when they go through it together, tile by tile; (2) what a smaller cache (BF16, 8-bit integers) changes.
//! `rustc -C opt-level=3 -C target-cpu=native -C codegen-units=1 qwen36-attention-shortcut-probe.rs`, then `./qwen36-attention-shortcut-probe [positions of the context] [threads]`; `SCORES_ONLY=1` leaves the values unread. x86-64 with AVX2, FMA and AVX-VNNI.
//! Random numbers, no projections, no exchange, no causal mask inside the rows; the softmax is kept per thread and put together at the end.
use std::arch::x86_64::*;
use std::time::Instant;

const HD: usize = 256;
const H: usize = 8;
const LAYERS: usize = 10;
/// Positions taken together.
const TILE: usize = 128;
/// Queries taken together against a tile.
const GROUP: usize = 64;
const SCALE: f32 = 0.0625;

#[inline(always)]
unsafe fn sum4(a: __m256, b: __m256, c: __m256, d: __m256) -> __m128 {
    let all = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d));
    _mm_add_ps(_mm256_castps256_ps128(all), _mm256_extractf128_ps::<1>(all))
}

/// e^x for x <= 0.
#[inline(always)]
unsafe fn exp8(x: __m256) -> __m256 {
    let y = _mm256_mul_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0)), _mm256_set1_ps(std::f32::consts::LOG2_E));
    let n = _mm256_floor_ps(y);
    let f = _mm256_sub_ps(y, n);
    let mut p = _mm256_set1_ps(0.001_877_576_7);
    for c in [0.008_989_34, 0.055_826_318, 0.240_153_61, 0.693_153_08, 1.0] {
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(c));
    }
    let e = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)));
    _mm256_mul_ps(p, _mm256_castsi256_ps(e))
}

/// A cache of one layer, of some kind.
trait Cache: Sync {
    type Query: Sync;
    fn query(q: &[f32]) -> Self::Query;
    fn positions(&self) -> usize;
    /// Scores of the queries `from..from + n` (n a multiple of 4) against the positions `at..at + TILE`, into `s` (`n * TILE`).
    unsafe fn scores(&self, q: &Self::Query, from: usize, n: usize, at: usize, s: &mut [f32]);
    /// `out[i] += sum over j of w[i][j] * value[at + j]` for `n` queries.
    unsafe fn values(&self, w: &mut [f32], n: usize, at: usize, out: &mut [f32]);
}

trait Word: Copy + Sync + Send {
    unsafe fn load(p: *const Self) -> __m256;
    fn of(x: f32) -> Self;
}
impl Word for f32 {
    #[inline(always)]
    unsafe fn load(p: *const f32) -> __m256 {
        _mm256_loadu_ps(p)
    }
    fn of(x: f32) -> f32 {
        x
    }
}
impl Word for u16 {
    #[inline(always)]
    unsafe fn load(p: *const u16) -> __m256 {
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i))))
    }
    fn of(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }
}

struct Plain<T: Word> {
    k: Vec<T>,
    v: Vec<T>,
}

#[target_feature(enable = "avx2,fma")]
unsafe fn plain_scores<T: Word>(q: &[f32], keys: *const T, n: usize, s: &mut [f32]) {
    for i in (0..n).step_by(2) {
        for j in (0..TILE).step_by(4) {
            let mut a = [_mm256_setzero_ps(); 4];
            let mut b = [_mm256_setzero_ps(); 4];
            for d in (0..HD).step_by(8) {
                let x = _mm256_loadu_ps(q.as_ptr().add(i * HD + d));
                let y = _mm256_loadu_ps(q.as_ptr().add((i + 1) * HD + d));
                for k in 0..4 {
                    let key = T::load(keys.add((j + k) * HD + d));
                    a[k] = _mm256_fmadd_ps(x, key, a[k]);
                    b[k] = _mm256_fmadd_ps(y, key, b[k]);
                }
            }
            let scale = _mm_set1_ps(SCALE);
            _mm_storeu_ps(s.as_mut_ptr().add(i * TILE + j), _mm_mul_ps(sum4(a[0], a[1], a[2], a[3]), scale));
            _mm_storeu_ps(s.as_mut_ptr().add((i + 1) * TILE + j), _mm_mul_ps(sum4(b[0], b[1], b[2], b[3]), scale));
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn plain_values<T: Word>(w: &[f32], values: *const T, n: usize, out: &mut [f32]) {
    for i in (0..n).step_by(4) {
        for d in (0..HD).step_by(16) {
            let mut acc: [[__m256; 2]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| _mm256_loadu_ps(out.as_ptr().add((i + r) * HD + d + c * 8))));
            for j in 0..TILE {
                let v0 = T::load(values.add(j * HD + d));
                let v1 = T::load(values.add(j * HD + d + 8));
                for (r, acc) in acc.iter_mut().enumerate() {
                    let x = _mm256_set1_ps(*w.get_unchecked((i + r) * TILE + j));
                    acc[0] = _mm256_fmadd_ps(x, v0, acc[0]);
                    acc[1] = _mm256_fmadd_ps(x, v1, acc[1]);
                }
            }
            for (r, acc) in acc.iter().enumerate() {
                _mm256_storeu_ps(out.as_mut_ptr().add((i + r) * HD + d), acc[0]);
                _mm256_storeu_ps(out.as_mut_ptr().add((i + r) * HD + d + 8), acc[1]);
            }
        }
    }
}

impl<T: Word> Cache for Plain<T> {
    type Query = Vec<f32>;
    fn query(q: &[f32]) -> Vec<f32> {
        q.to_vec()
    }
    fn positions(&self) -> usize {
        self.k.len() / HD
    }
    unsafe fn scores(&self, q: &Vec<f32>, from: usize, n: usize, at: usize, s: &mut [f32]) {
        plain_scores(&q[from * HD..], self.k.as_ptr().add(at * HD), n, s)
    }
    unsafe fn values(&self, w: &mut [f32], n: usize, at: usize, out: &mut [f32]) {
        plain_values(w, self.v.as_ptr().add(at * HD), n, out)
    }
}

/// 8-bit integers, a scale a position.
struct Bytes {
    k: Vec<i8>,
    v: Vec<i8>,
    key_scale: Vec<f32>,
    key_sum: Vec<i32>,
    value_scale: Vec<f32>,
}

struct ByteQuery {
    q: Vec<u8>,
    scale: Vec<f32>,
}

fn quantise(x: &[f32], out: &mut Vec<i8>) -> f32 {
    let top = x.iter().fold(1e-30_f32, |m, v| m.max(v.abs()));
    out.extend(x.iter().map(|v| (v / top * 127.0).round() as i8));
    top / 127.0
}

#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn byte_scores(c: &Bytes, q: &ByteQuery, from: usize, n: usize, at: usize, s: &mut [f32]) {
    #[inline(always)]
    unsafe fn add(a: __m256i) -> i32 {
        let x = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256::<1>(a));
        let x = _mm_add_epi32(x, _mm_shuffle_epi32::<0b01_00_11_10>(x));
        _mm_cvtsi128_si32(_mm_add_epi32(x, _mm_shuffle_epi32::<0b10_11_00_01>(x)))
    }
    for i in (0..n).step_by(4) {
        for j in (0..TILE).step_by(2) {
            let mut acc = [[_mm256_setzero_si256(); 2]; 4];
            for d in (0..HD).step_by(32) {
                let k0 = _mm256_loadu_si256(c.k.as_ptr().add((at + j) * HD + d) as *const __m256i);
                let k1 = _mm256_loadu_si256(c.k.as_ptr().add((at + j + 1) * HD + d) as *const __m256i);
                for (r, acc) in acc.iter_mut().enumerate() {
                    let x = _mm256_loadu_si256(q.q.as_ptr().add((from + i + r) * HD + d) as *const __m256i);
                    acc[0] = _mm256_dpbusd_avx_epi32(acc[0], x, k0);
                    acc[1] = _mm256_dpbusd_avx_epi32(acc[1], x, k1);
                }
            }
            for (r, acc) in acc.iter().enumerate() {
                for (c2, &a) in acc.iter().enumerate() {
                    let p = at + j + c2;
                    s[(i + r) * TILE + j + c2] = (add(a) - 128 * c.key_sum[p]) as f32 * c.key_scale[p] * q.scale[from + i + r] * SCALE;
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn byte_values(c: &Bytes, w: &mut [f32], n: usize, at: usize, out: &mut [f32]) {
    for row in w[..n * TILE].chunks_exact_mut(TILE) {
        for (x, s) in row.iter_mut().zip(&c.value_scale[at..at + TILE]) {
            *x *= s;
        }
    }
    let load = |p: *const i8| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p as *const __m128i)));
    for i in (0..n).step_by(4) {
        for d in (0..HD).step_by(16) {
            let mut acc: [[__m256; 2]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| _mm256_loadu_ps(out.as_ptr().add((i + r) * HD + d + c * 8))));
            for j in 0..TILE {
                let v0 = load(c.v.as_ptr().add((at + j) * HD + d));
                let v1 = load(c.v.as_ptr().add((at + j) * HD + d + 8));
                for (r, acc) in acc.iter_mut().enumerate() {
                    let x = _mm256_set1_ps(*w.get_unchecked((i + r) * TILE + j));
                    acc[0] = _mm256_fmadd_ps(x, v0, acc[0]);
                    acc[1] = _mm256_fmadd_ps(x, v1, acc[1]);
                }
            }
            for (r, acc) in acc.iter().enumerate() {
                _mm256_storeu_ps(out.as_mut_ptr().add((i + r) * HD + d), acc[0]);
                _mm256_storeu_ps(out.as_mut_ptr().add((i + r) * HD + d + 8), acc[1]);
            }
        }
    }
}

impl Cache for Bytes {
    type Query = ByteQuery;
    fn query(q: &[f32]) -> ByteQuery {
        let (mut out, mut scale) = (Vec::new(), Vec::new());
        let mut signed = Vec::new();
        for row in q.chunks_exact(HD) {
            signed.clear();
            scale.push(quantise(row, &mut signed));
            out.extend(signed.iter().map(|&v| (v as i16 + 128) as u8));
        }
        ByteQuery { q: out, scale }
    }
    fn positions(&self) -> usize {
        self.key_scale.len()
    }
    unsafe fn scores(&self, q: &ByteQuery, from: usize, n: usize, at: usize, s: &mut [f32]) {
        byte_scores(self, q, from, n, at, s)
    }
    unsafe fn values(&self, w: &mut [f32], n: usize, at: usize, out: &mut [f32]) {
        byte_values(self, w, n, at, out)
    }
}

/// The scores of a group of queries become weights against each query's running largest score; what was summed before is scaled down when a larger one appears.
#[target_feature(enable = "avx2,fma")]
unsafe fn soften(s: &mut [f32], top: &mut [f32], sum: &mut [f32], out: &mut [f32]) {
    for (i, row) in s.chunks_exact_mut(TILE).enumerate() {
        let mut m = _mm256_set1_ps(top[i]);
        for j in (0..TILE).step_by(8) {
            m = _mm256_max_ps(m, _mm256_loadu_ps(row.as_ptr().add(j)));
        }
        let mut all = [0_f32; 8];
        _mm256_storeu_ps(all.as_mut_ptr(), m);
        let m = all.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        if m > top[i] {
            let f = (top[i] - m).exp();
            out[i * HD..(i + 1) * HD].iter_mut().for_each(|v| *v *= f);
            sum[i] *= f;
            top[i] = m;
        }
        let mut total = _mm256_setzero_ps();
        let m = _mm256_set1_ps(m);
        for j in (0..TILE).step_by(8) {
            let w = exp8(_mm256_sub_ps(_mm256_loadu_ps(row.as_ptr().add(j)), m));
            total = _mm256_add_ps(total, w);
            _mm256_storeu_ps(row.as_mut_ptr().add(j), w);
        }
        _mm256_storeu_ps(all.as_mut_ptr(), total);
        sum[i] += all.iter().sum::<f32>();
    }
}

/// `SCORES_ONLY=1`: the values are not read, as if no position's weight asked for them (the floor of any way that skips values).
fn scores_only() -> bool {
    static ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONLY.get_or_init(|| std::env::var_os("SCORES_ONLY").is_some())
}

/// Ten layers for `rows` rows (8 query heads each) over the stretch `part` of `parts` of every layer's positions.
fn stretch<C: Cache>(caches: &[C], q: &C::Query, rows: usize, part: usize, parts: usize) -> f32 {
    let n = rows * H;
    let mut s = vec![0_f32; GROUP * TILE];
    let mut sink = 0.;
    for c in caches {
        let tiles = c.positions() / TILE;
        let (a, b) = (tiles * part / parts, tiles * (part + 1) / parts);
        let (mut top, mut sum, mut out) = (vec![-1e30_f32; n], vec![0_f32; n], vec![0_f32; n * HD]);
        for tile in a..b {
            for from in (0..n).step_by(GROUP) {
                let g = GROUP.min(n - from);
                // SAFETY: the CPU the program is built for has the instructions, and the stretches are inside the caches.
                unsafe {
                    c.scores(q, from, g, tile * TILE, &mut s);
                    soften(&mut s[..g * TILE], &mut top[from..from + g], &mut sum[from..from + g], &mut out[from * HD..(from + g) * HD]);
                    if !scores_only() {
                        c.values(&mut s, g, tile * TILE, &mut out[from * HD..(from + g) * HD]);
                    }
                }
            }
        }
        sink += out[3] / sum[0].max(1e-30);
    }
    sink
}

fn once<C: Cache>(caches: &[C], q: &C::Query, rows: usize, threads: usize) -> f32 {
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|i| s.spawn(move || stretch(caches, q, rows, i, threads))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).sum()
    })
}

fn noise(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
}

fn run<C: Cache>(name: &str, caches: Vec<C>, threads: usize) {
    let mut seed = 7_u64;
    let bytes_a_value = match name {
        "f32 " => 4,
        "bf16" => 2,
        _ => 1,
    };
    let megabytes = (LAYERS * caches[0].positions() * HD * 2 * bytes_a_value) as f64 / 1e6;
    let mut line = format!("{name}  {megabytes:6.0} MB a pass |");
    let mut sink = 0.;
    for rows in [1_usize, 2, 4, 8, 32, 128] {
        let q: Vec<f32> = (0..rows * H * HD).map(|_| noise(&mut seed) * 0.6).collect();
        let q = C::query(&q);
        let tries = if rows >= 32 { 3 } else { 7 };
        let mut times: Vec<f64> = (0..tries)
            .map(|_| {
                let t = Instant::now();
                sink += once(&caches, &q, rows, threads);
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        line += &format!(" {rows:>3} rows: {:7.2} ms a row (median {:7.2}) |", times[0] / rows as f64, times[times.len() / 2] / rows as f64);
    }
    println!("{line} check {}", sink.is_finite());
}

fn main() {
    let mut args = std::env::args().skip(1);
    let context: usize = args.next().map_or(262_144, |v| v.parse().unwrap());
    let threads: usize = args.next().map_or(2, |v| v.parse().unwrap());
    let own = context / H;
    println!("{}context {context} positions, {own} of them this node's, {LAYERS} layers, {H} query heads, {threads} threads; times are of one row (the fastest of the readings, then the median)", if scores_only() { "SCORES ONLY, no values read: " } else { "" });
    let mut seed = 1_u64;
    let layer = |seed: &mut u64| -> (Vec<f32>, Vec<f32>) { ((0..own * HD).map(|_| noise(seed)).collect(), (0..own * HD).map(|_| noise(seed)).collect()) };
    run("f32 ", (0..LAYERS).map(|_| { let (k, v) = layer(&mut seed); Plain { k, v } }).collect(), threads);
    run("bf16", (0..LAYERS).map(|_| { let (k, v) = layer(&mut seed); Plain { k: k.iter().map(|&x| u16::of(x)).collect(), v: v.iter().map(|&x| u16::of(x)).collect() } }).collect(), threads);
    run(
        "int8",
        (0..LAYERS)
            .map(|_| {
                let (k, v) = layer(&mut seed);
                let mut c = Bytes { k: Vec::new(), v: Vec::new(), key_scale: Vec::new(), key_sum: Vec::new(), value_scale: Vec::new() };
                for row in k.chunks_exact(HD) {
                    c.key_scale.push(quantise(row, &mut c.k));
                    c.key_sum.push(c.k[c.k.len() - HD..].iter().map(|&v| v as i32).sum());
                }
                for row in v.chunks_exact(HD) {
                    c.value_scale.push(quantise(row, &mut c.v));
                }
                c
            })
            .collect(),
        threads,
    );
}
