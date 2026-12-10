//! PERF-272 probe: one node's full-attention work at a long context (ring of 16, split: the node holds 1 position in 8 of one key/value head and computes its 8 query heads), ten layers, 8-bit cache.
//! The ways, in the order printed: "today" the engine's loops before PERF-272 (a key after the other, 4 heads reduced at once, values in float32 with fused multiply-add, one row through the whole cache at a time);
//! "packed keys" keys stored in blocks of 16 positions, 4 values of each side by side, so a multiply-add accumulates 8 positions in its lanes and nothing is reduced; values as today; the rows of a pass share a block;
//! "+ 16-bit weights" the same and the values summed in integers, weights in 16 bits (a scale a head every 128 positions), values stored by pairs of positions;
//! "+ 8-bit weights" the same with weights in 8 bits and values stored by fours of positions (other output by about 0.2 percent of the largest value);
//! "SAME LAYOUT" the engine's cache and scores, rows sharing a block, values summed with 16-bit weights, two positions' bytes interleaved as they are read: what was built.
//! `rustc -C opt-level=3 -C target-cpu=native -C codegen-units=1 qwen36-attention-words-probe.rs`, then `./qwen36-attention-words-probe [positions of the context] [threads]`; `SCORES_ONLY=1` leaves the values
//! unread; `AHEAD=n` asks memory n blocks of 16 positions ahead (it gave nothing). x86-64 with AVX2, FMA and AVX-VNNI. Random numbers, no projections, no exchange, no causal mask.
use std::arch::x86_64::*;
use std::time::Instant;

const HD: usize = 256;
const H: usize = 8;
const LAYERS: usize = 10;
const BLOCK: usize = 1024;
const TILE: usize = 128;
const SCALE: f32 = 0.0625;

struct Layer {
    keys: Vec<i8>,
    values: Vec<i8>,
    keys16: Vec<i8>,
    values2: Vec<i8>,
    values4: Vec<i8>,
    key_scale: Vec<f32>,
    key_sum: Vec<i32>,
    value_scale: Vec<f32>,
}

struct Queries {
    bytes: Vec<u8>,
    factor: Vec<f32>,
}

/// Blocks of 16 positions asked ahead of the one read (`AHEAD=n`; 0, the default: none).
fn ahead() -> usize {
    static A: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *A.get_or_init(|| std::env::var("AHEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

fn quantise(x: &[f32], out: &mut Vec<i8>) -> f32 {
    let top = x.iter().fold(1e-30_f32, |m, v| m.max(v.abs()));
    out.extend(x.iter().map(|v| (v / top * 127.0).round_ties_even() as i8));
    top / 127.0
}

fn noise(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
}

fn layer(positions: usize, seed: &mut u64) -> Layer {
    let mut l = Layer { keys: Vec::new(), values: Vec::new(), keys16: vec![0; positions * HD], values2: vec![0; positions * HD], values4: vec![0; positions * HD], key_scale: Vec::new(), key_sum: Vec::new(), value_scale: Vec::new() };
    let mut row = vec![0_f32; HD];
    for _ in 0..positions {
        row.iter_mut().for_each(|v| *v = noise(seed));
        l.key_scale.push(quantise(&row, &mut l.keys));
        l.key_sum.push(l.keys[l.keys.len() - HD..].iter().map(|&v| v as i32).sum());
        row.iter_mut().for_each(|v| *v = noise(seed));
        l.value_scale.push(quantise(&row, &mut l.values));
    }
    for t in 0..positions {
        for d in 0..HD {
            l.keys16[(t / 16) * 16 * HD + (d / 4) * 64 + (t % 16) * 4 + d % 4] = l.keys[t * HD + d];
            l.values2[(t / 2) * 2 * HD + d * 2 + t % 2] = l.values[t * HD + d];
            l.values4[(t / 4) * 4 * HD + d * 4 + t % 4] = l.values[t * HD + d];
        }
    }
    l
}

fn queries(rows: usize, seed: &mut u64) -> Queries {
    let (mut bytes, mut factor, mut ints) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..rows * H {
        let q: Vec<f32> = (0..HD).map(|_| noise(seed) * 0.6).collect();
        ints.clear();
        factor.push(quantise(&q, &mut ints) * SCALE);
        bytes.extend(ints.iter().map(|&v| (v as i16 + 128) as u8));
    }
    Queries { bytes, factor }
}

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

#[inline(always)]
unsafe fn largest(x: __m256) -> f32 {
    let mut all = [0_f32; 8];
    _mm256_storeu_ps(all.as_mut_ptr(), x);
    all.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b))
}

// ---------------------------------------------------------------- A: the engine's loops of today

#[inline(always)]
unsafe fn sums4(a: [__m256i; 4]) -> __m128i {
    let all = _mm256_hadd_epi32(_mm256_hadd_epi32(a[0], a[1]), _mm256_hadd_epi32(a[2], a[3]));
    _mm_add_epi32(_mm256_castsi256_si128(all), _mm256_extracti128_si256::<1>(all))
}

/// `s[t * H + h]`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn scores_today(l: &Layer, q: &Queries, row: usize, from: usize, s: &mut [f32]) {
    for head in [0, 4] {
        let qp = q.bytes.as_ptr().add((row * H + head) * HD);
        let factor = _mm_loadu_ps(q.factor.as_ptr().add(row * H + head));
        for t in (0..BLOCK).step_by(2) {
            let keys = [l.keys.as_ptr().add((from + t) * HD), l.keys.as_ptr().add((from + t + 1) * HD)];
            let mut acc = [[_mm256_setzero_si256(); 4]; 2];
            for d in (0..HD).step_by(32) {
                let key = [_mm256_loadu_si256(keys[0].add(d).cast()), _mm256_loadu_si256(keys[1].add(d).cast())];
                for r in 0..4 {
                    let x = _mm256_loadu_si256(qp.add(r * HD + d).cast());
                    acc[0][r] = _mm256_dpbusd_avx_epi32(acc[0][r], x, key[0]);
                    acc[1][r] = _mm256_dpbusd_avx_epi32(acc[1][r], x, key[1]);
                }
            }
            for c in 0..2 {
                let p = from + t + c;
                let x = _mm_cvtepi32_ps(_mm_sub_epi32(sums4(acc[c]), _mm_set1_epi32(128 * l.key_sum[p])));
                _mm_storeu_ps(s.as_mut_ptr().add((t + c) * H + head), _mm_mul_ps(_mm_mul_ps(x, _mm_set1_ps(l.key_scale[p])), factor));
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn soften_today(s: &mut [f32], top: &mut [f32; H], sum: &mut [f32; H]) {
    let mut m = _mm256_set1_ps(f32::NEG_INFINITY);
    for t in 0..BLOCK {
        m = _mm256_max_ps(m, _mm256_loadu_ps(s.as_ptr().add(t * H)));
    }
    let mut total = _mm256_setzero_ps();
    for t in 0..BLOCK {
        let w = exp8(_mm256_sub_ps(_mm256_loadu_ps(s.as_ptr().add(t * H)), m));
        total = _mm256_add_ps(total, w);
        _mm256_storeu_ps(s.as_mut_ptr().add(t * H), w);
    }
    _mm256_storeu_ps(top.as_mut_ptr(), m);
    _mm256_storeu_ps(sum.as_mut_ptr(), total);
}

#[target_feature(enable = "avx2,fma")]
unsafe fn values_today(l: &Layer, w: &mut [f32], from: usize, out: &mut [f32]) {
    for t in 0..BLOCK {
        let at = w.as_mut_ptr().add(t * H);
        _mm256_storeu_ps(at, _mm256_mul_ps(_mm256_loadu_ps(at), _mm256_set1_ps(l.value_scale[from + t])));
    }
    for head in [0, 4] {
        for (first, d) in (0..BLOCK).step_by(TILE).flat_map(|first| (0..HD).step_by(16).map(move |d| (first, d))) {
            let mut acc: [[__m256; 2]; 4] = std::array::from_fn(|r| {
                let at = out.as_ptr().add((head + r) * HD + d);
                [_mm256_loadu_ps(at), _mm256_loadu_ps(at.add(8))]
            });
            for t in first..first + TILE {
                let bytes = _mm_loadu_si128(l.values.as_ptr().add((from + t) * HD + d).cast());
                let low = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
                let high = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_unpackhi_epi64(bytes, bytes)));
                for (r, acc) in acc.iter_mut().enumerate() {
                    let x = _mm256_broadcast_ss(&*w.as_ptr().add(t * H + head + r));
                    acc[0] = _mm256_fmadd_ps(x, low, acc[0]);
                    acc[1] = _mm256_fmadd_ps(x, high, acc[1]);
                }
            }
            for (r, acc) in acc.iter().enumerate() {
                let at = out.as_mut_ptr().add((head + r) * HD + d);
                _mm256_storeu_ps(at, acc[0]);
                _mm256_storeu_ps(at.add(8), acc[1]);
            }
        }
    }
}

/// E: the engine's cache and scores, the values summed with 16-bit weights: `w[t * H + h]` already times the value's scale.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn values_words_same(l: &Layer, w: &[f32], from: usize, out: &mut [f32]) {
    // per pair of positions, per head, the two weights as one 32-bit word
    let mut pairs = [0_i32; TILE / 2 * H];
    let mut back = [0_f32; H];
    for tile in (0..BLOCK).step_by(TILE) {
        let weights = w.as_ptr().add(tile * H);
        let mut m = _mm256_setzero_ps();
        for t in 0..TILE {
            m = _mm256_max_ps(m, _mm256_loadu_ps(weights.add(t * H)));
        }
        m = _mm256_max_ps(m, _mm256_set1_ps(1e-30));
        _mm256_storeu_ps(back.as_mut_ptr(), _mm256_div_ps(m, _mm256_set1_ps(32767.0)));
        let into = _mm256_div_ps(_mm256_set1_ps(32767.0), m);
        for pair in 0..TILE / 2 {
            let a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(weights.add(pair * 2 * H)), into));
            let b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(weights.add((pair * 2 + 1) * H)), into));
            let a = _mm_packs_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256::<1>(a));
            let b = _mm_packs_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256::<1>(b));
            _mm_storeu_si128(pairs.as_mut_ptr().add(pair * H).cast(), _mm_unpacklo_epi16(a, b));
            _mm_storeu_si128(pairs.as_mut_ptr().add(pair * H + 4).cast(), _mm_unpackhi_epi16(a, b));
        }
        for head in [0, 4] {
            for d in (0..HD).step_by(16) {
                let mut acc = [[_mm256_setzero_si256(); 2]; 4];
                for pair in 0..TILE / 2 {
                    let t = from + tile + pair * 2;
                    let a = _mm_loadu_si128(l.values.as_ptr().add(t * HD + d).cast());
                    let b = _mm_loadu_si128(l.values.as_ptr().add((t + 1) * HD + d).cast());
                    let low = _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(a, b));
                    let high = _mm256_cvtepi8_epi16(_mm_unpackhi_epi8(a, b));
                    for (r, acc) in acc.iter_mut().enumerate() {
                        let x = _mm256_set1_epi32(*pairs.as_ptr().add(pair * H + head + r));
                        acc[0] = _mm256_dpwssd_avx_epi32(acc[0], low, x);
                        acc[1] = _mm256_dpwssd_avx_epi32(acc[1], high, x);
                    }
                }
                for (r, acc) in acc.iter().enumerate() {
                    let at = out.as_mut_ptr().add((head + r) * HD + d);
                    let scale = _mm256_set1_ps(back[head + r]);
                    _mm256_storeu_ps(at, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[0]), scale, _mm256_loadu_ps(at)));
                    _mm256_storeu_ps(at.add(8), _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[1]), scale, _mm256_loadu_ps(at.add(8))));
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn fold_same(l: &Layer, w: &mut [f32], from: usize) {
    for t in 0..BLOCK {
        let at = w.as_mut_ptr().add(t * H);
        _mm256_storeu_ps(at, _mm256_mul_ps(_mm256_loadu_ps(at), _mm256_set1_ps(l.value_scale[from + t])));
    }
}

// ---------------------------------------------------------------- B and C: keys in blocks of 16 positions

/// `s[h * BLOCK + t]` for the 8 heads of a row.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn scores_packed(l: &Layer, q: &Queries, row: usize, from: usize, s: &mut [f32]) {
    let qp = q.bytes.as_ptr().add(row * H * HD);
    let ahead = ahead();
    for b in 0..BLOCK / 16 {
        let block = l.keys16.as_ptr().add((from / 16 + b) * 16 * HD);
        if ahead > 0 {
            for line in 0..HD / 4 {
                _mm_prefetch::<_MM_HINT_T0>(block.wrapping_add(ahead * 16 * HD + line * 64));
            }
        }
        for half in 0..2 {
            let mut acc = [_mm256_setzero_si256(); H];
            for c in 0..HD / 4 {
                let k = _mm256_loadu_si256(block.add(c * 64 + half * 32).cast());
                for (h, a) in acc.iter_mut().enumerate() {
                    let x = _mm256_set1_epi32(qp.add(h * HD + c * 4).cast::<i32>().read_unaligned());
                    *a = _mm256_dpbusd_avx_epi32(*a, x, k);
                }
            }
            let p = from + b * 16 + half * 8;
            let off = _mm256_slli_epi32::<7>(_mm256_loadu_si256(l.key_sum.as_ptr().add(p).cast()));
            let scale = _mm256_loadu_ps(l.key_scale.as_ptr().add(p));
            for (h, a) in acc.iter().enumerate() {
                let x = _mm256_cvtepi32_ps(_mm256_sub_epi32(*a, off));
                let x = _mm256_mul_ps(_mm256_mul_ps(x, scale), _mm256_set1_ps(q.factor[row * H + h]));
                _mm256_storeu_ps(s.as_mut_ptr().add(h * BLOCK + b * 16 + half * 8), x);
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn soften_packed(s: &mut [f32], top: &mut [f32; H], sum: &mut [f32; H]) {
    for (h, row) in s.chunks_exact_mut(BLOCK).enumerate() {
        let mut m = _mm256_set1_ps(f32::NEG_INFINITY);
        for t in (0..BLOCK).step_by(8) {
            m = _mm256_max_ps(m, _mm256_loadu_ps(row.as_ptr().add(t)));
        }
        let m = largest(m);
        let all = _mm256_set1_ps(m);
        let mut total = _mm256_setzero_ps();
        for t in (0..BLOCK).step_by(8) {
            let w = exp8(_mm256_sub_ps(_mm256_loadu_ps(row.as_ptr().add(t)), all));
            total = _mm256_add_ps(total, w);
            _mm256_storeu_ps(row.as_mut_ptr().add(t), w);
        }
        let mut parts = [0_f32; 8];
        _mm256_storeu_ps(parts.as_mut_ptr(), total);
        top[h] = m;
        sum[h] = parts.iter().sum();
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn fold_packed(l: &Layer, w: &mut [f32], from: usize) {
    for row in w.chunks_exact_mut(BLOCK) {
        for t in (0..BLOCK).step_by(8) {
            let at = row.as_mut_ptr().add(t);
            _mm256_storeu_ps(at, _mm256_mul_ps(_mm256_loadu_ps(at), _mm256_loadu_ps(l.value_scale.as_ptr().add(from + t))));
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn values_float(l: &Layer, w: &[f32], from: usize, out: &mut [f32]) {
    for head in [0, 4] {
        for (first, d) in (0..BLOCK).step_by(TILE).flat_map(|first| (0..HD).step_by(16).map(move |d| (first, d))) {
            let mut acc: [[__m256; 2]; 4] = std::array::from_fn(|r| {
                let at = out.as_ptr().add((head + r) * HD + d);
                [_mm256_loadu_ps(at), _mm256_loadu_ps(at.add(8))]
            });
            for t in first..first + TILE {
                let bytes = _mm_loadu_si128(l.values.as_ptr().add((from + t) * HD + d).cast());
                let low = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
                let high = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_unpackhi_epi64(bytes, bytes)));
                for (r, acc) in acc.iter_mut().enumerate() {
                    let x = _mm256_broadcast_ss(&*w.as_ptr().add((head + r) * BLOCK + t));
                    acc[0] = _mm256_fmadd_ps(x, low, acc[0]);
                    acc[1] = _mm256_fmadd_ps(x, high, acc[1]);
                }
            }
            for (r, acc) in acc.iter().enumerate() {
                let at = out.as_mut_ptr().add((head + r) * HD + d);
                _mm256_storeu_ps(at, acc[0]);
                _mm256_storeu_ps(at.add(8), acc[1]);
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn values_words(l: &Layer, w: &[f32], from: usize, out: &mut [f32]) {
    let mut words = [0_i16; H * TILE];
    let mut back = [0_f32; H];
    let ahead = ahead();
    for tile in (0..BLOCK).step_by(TILE) {
        if ahead > 0 {
            for line in 0..TILE * HD / 64 {
                _mm_prefetch::<_MM_HINT_T0>(l.values2.as_ptr().wrapping_add((from + tile) * HD + ahead * 16 * HD + line * 64));
            }
        }
        for h in 0..H {
            let weights = w.as_ptr().add(h * BLOCK + tile);
            let mut m = _mm256_setzero_ps();
            for t in (0..TILE).step_by(8) {
                m = _mm256_max_ps(m, _mm256_loadu_ps(weights.add(t)));
            }
            let m = largest(m).max(1e-30);
            back[h] = m / 32767.0;
            let into = _mm256_set1_ps(32767.0 / m);
            for t in (0..TILE).step_by(16) {
                let a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(weights.add(t)), into));
                let b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(weights.add(t + 8)), into));
                let packed = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(a, b));
                _mm256_storeu_si256(words.as_mut_ptr().add(h * TILE + t).cast(), packed);
            }
        }
        for d in (0..HD).step_by(8) {
            let mut acc = [_mm256_setzero_si256(); H];
            for pair in 0..TILE / 2 {
                let t = from + tile + pair * 2;
                let v = _mm256_cvtepi8_epi16(_mm_loadu_si128(l.values2.as_ptr().add((t / 2) * 2 * HD + d * 2).cast()));
                for (h, a) in acc.iter_mut().enumerate() {
                    let x = _mm256_set1_epi32(words.as_ptr().add(h * TILE + pair * 2).cast::<i32>().read_unaligned());
                    *a = _mm256_dpwssd_avx_epi32(*a, v, x);
                }
            }
            for (h, a) in acc.iter().enumerate() {
                let at = out.as_mut_ptr().add(h * HD + d);
                _mm256_storeu_ps(at, _mm256_fmadd_ps(_mm256_cvtepi32_ps(*a), _mm256_set1_ps(back[h]), _mm256_loadu_ps(at)));
            }
        }
    }
}

/// D: the weights in 8 bits (a scale a head every 128 positions) times the values stored by fours of positions.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn values_bytes(l: &Layer, w: &[f32], from: usize, out: &mut [f32]) {
    let mut small = [0_u8; H * TILE];
    let mut back = [0_f32; H];
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let ahead = ahead();
    for tile in (0..BLOCK).step_by(TILE) {
        for h in 0..H {
            let weights = w.as_ptr().add(h * BLOCK + tile);
            let mut m = _mm256_setzero_ps();
            for t in (0..TILE).step_by(8) {
                m = _mm256_max_ps(m, _mm256_loadu_ps(weights.add(t)));
            }
            let m = largest(m).max(1e-30);
            back[h] = m / 255.0;
            let into = _mm256_set1_ps(255.0 / m);
            for t in (0..TILE).step_by(32) {
                let x: [__m256i; 4] = std::array::from_fn(|i| _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(weights.add(t + i * 8)), into)));
                let packed = _mm256_packus_epi16(_mm256_packs_epi32(x[0], x[1]), _mm256_packs_epi32(x[2], x[3]));
                _mm256_storeu_si256(small.as_mut_ptr().add(h * TILE + t).cast(), _mm256_permutevar8x32_epi32(packed, order));
            }
        }
        if ahead > 0 {
            for line in 0..TILE * HD / 64 {
                _mm_prefetch::<_MM_HINT_T0>(l.values4.as_ptr().wrapping_add((from + tile) * HD + ahead * 16 * HD + line * 64));
            }
        }
        for d in (0..HD).step_by(8) {
            let mut acc = [_mm256_setzero_si256(); H];
            for four in 0..TILE / 4 {
                let t = from + tile + four * 4;
                let v = _mm256_loadu_si256(l.values4.as_ptr().add((t / 4) * 4 * HD + d * 4).cast());
                for (h, a) in acc.iter_mut().enumerate() {
                    let x = _mm256_set1_epi32(small.as_ptr().add(h * TILE + four * 4).cast::<i32>().read_unaligned());
                    *a = _mm256_dpbusd_avx_epi32(*a, x, v);
                }
            }
            for (h, a) in acc.iter().enumerate() {
                let at = out.as_mut_ptr().add(h * HD + d);
                _mm256_storeu_ps(at, _mm256_fmadd_ps(_mm256_cvtepi32_ps(*a), _mm256_set1_ps(back[h]), _mm256_loadu_ps(at)));
            }
        }
    }
}

// ---------------------------------------------------------------- putting the blocks together, the passes

#[derive(Clone)]
struct Head {
    top: [f32; H],
    sum: [f32; H],
    out: Vec<f32>,
}

fn combine(state: &mut Head, top: &[f32; H], sum: &[f32; H], partial: &[f32]) {
    for h in 0..H {
        if top[h] > state.top[h] {
            let f = (state.top[h] - top[h]).exp();
            state.out[h * HD..(h + 1) * HD].iter_mut().for_each(|v| *v *= f);
            state.sum[h] *= f;
            state.top[h] = top[h];
        }
        let g = (top[h] - state.top[h]).exp();
        for (o, p) in state.out[h * HD..(h + 1) * HD].iter_mut().zip(&partial[h * HD..(h + 1) * HD]) {
            *o += p * g;
        }
        state.sum[h] += sum[h] * g;
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Way {
    Today,
    PackedFloat,
    PackedWords,
    PackedBytes,
    Same,
}

fn scores_only() -> bool {
    static ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONLY.get_or_init(|| std::env::var_os("SCORES_ONLY").is_some())
}

/// The outputs of every row and layer over this thread's stretch of blocks.
fn stretch(layers: &[Layer], q: &Queries, rows: usize, part: usize, parts: usize, way: Way) -> Vec<Head> {
    let mut s = vec![0_f32; H * BLOCK];
    let mut partial = vec![0_f32; H * HD];
    let mut all = Vec::with_capacity(rows * layers.len());
    for l in layers {
        let blocks = l.key_scale.len() / BLOCK;
        let (a, b) = (blocks * part / parts, blocks * (part + 1) / parts);
        let mut state = vec![Head { top: [-1e30; H], sum: [0.0; H], out: vec![0.0; H * HD] }; rows];
        let mut one = |block: usize, row: usize, state: &mut Head| {
            let (mut top, mut sum) = ([0_f32; H], [0_f32; H]);
            let from = block * BLOCK;
            // SAFETY: the CPU the program is built for has the instructions, and the stretches are inside the caches.
            unsafe {
                if way == Way::Today || way == Way::Same {
                    scores_today(l, q, row, from, &mut s);
                    soften_today(&mut s, &mut top, &mut sum);
                } else {
                    scores_packed(l, q, row, from, &mut s);
                    soften_packed(&mut s, &mut top, &mut sum);
                }
                partial.fill(0.0);
                if !scores_only() {
                    match way {
                        Way::Today => values_today(l, &mut s, from, &mut partial),
                        Way::Same => {
                            fold_same(l, &mut s, from);
                            values_words_same(l, &s, from, &mut partial);
                        }
                        Way::PackedFloat => {
                            fold_packed(l, &mut s, from);
                            values_float(l, &s, from, &mut partial);
                        }
                        Way::PackedWords => {
                            fold_packed(l, &mut s, from);
                            values_words(l, &s, from, &mut partial);
                        }
                        Way::PackedBytes => {
                            fold_packed(l, &mut s, from);
                            values_bytes(l, &s, from, &mut partial);
                        }
                    }
                }
            }
            combine(state, &top, &sum, &partial);
        };
        if way == Way::Today {
            // a row after the other, each through the whole cache, as the engine does
            for (row, state) in state.iter_mut().enumerate() {
                for block in a..b {
                    one(block, row, state);
                }
            }
        } else {
            for block in a..b {
                for (row, state) in state.iter_mut().enumerate() {
                    one(block, row, state);
                }
            }
        }
        all.extend(state);
    }
    all
}

fn once(layers: &[Layer], q: &Queries, rows: usize, threads: usize, way: Way) -> Vec<Head> {
    let mut parts: Vec<Vec<Head>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|i| s.spawn(move || stretch(layers, q, rows, i, threads, way))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut first = parts.remove(0);
    for other in parts {
        for (a, b) in first.iter_mut().zip(other) {
            let (top, sum, out) = (b.top, b.sum, b.out);
            combine(a, &top, &sum, &out);
        }
    }
    first
}

#[target_feature(enable = "avx2")]
unsafe fn read(data: &[i8]) -> i32 {
    let mut acc = [_mm256_setzero_si256(); 4];
    for c in data.chunks_exact(128) {
        for (i, a) in acc.iter_mut().enumerate() {
            *a = _mm256_add_epi32(*a, _mm256_loadu_si256(c.as_ptr().add(i * 32).cast()));
        }
    }
    let x = _mm256_add_epi32(_mm256_add_epi32(acc[0], acc[1]), _mm256_add_epi32(acc[2], acc[3]));
    _mm_cvtsi128_si32(_mm256_castsi256_si128(x))
}

/// The whole cache read once and nothing else: the floor of a single row.
fn memory(layers: &[Layer], threads: usize) -> f64 {
    let mut times: Vec<f64> = (0..9)
        .map(|_| {
            let t = Instant::now();
            let sink: i32 = std::thread::scope(|s| {
                let hs: Vec<_> = (0..threads)
                    .map(|i| {
                        s.spawn(move || {
                            let mut sink = 0_i32;
                            for l in layers {
                                for data in [&l.keys16, &l.values4] {
                                    let n = data.len();
                                    // SAFETY: AVX2 is there; a checked slice.
                                    sink = sink.wrapping_add(unsafe { read(&data[n * i / threads..n * (i + 1) / threads]) });
                                }
                            }
                            sink
                        })
                    })
                    .collect();
                hs.into_iter().fold(0_i32, |a, h| a.wrapping_add(h.join().unwrap()))
            });
            std::hint::black_box(sink);
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn main() {
    let mut args = std::env::args().skip(1);
    let context: usize = args.next().map_or(262_144, |v| v.parse().unwrap());
    let threads: usize = args.next().map_or(2, |v| v.parse().unwrap());
    let own = context / H;
    assert!(own.is_multiple_of(BLOCK), "own positions in whole blocks");
    let mut seed = 1_u64;
    let layers: Vec<Layer> = (0..LAYERS).map(|_| layer(own, &mut seed)).collect();
    println!(
        "{}context {context}, {own} positions of this node's, {LAYERS} layers, {H} query heads, {threads} threads; ms a row: median (fastest .. slowest)",
        if scores_only() { "SCORES ONLY: " } else { "" }
    );
    println!("the cache of one row read and nothing else ({:.0} MB): {:.1} ms", (2 * LAYERS * own * HD) as f64 / 1e6, memory(&layers, threads));
    for rows in [1_usize, 16, 128] {
        let q = queries(rows, &mut seed);
        // the ways one after the other, again and again, so that a slow moment falls on all of them
        let ways = [Way::Today, Way::PackedFloat, Way::PackedWords, Way::PackedBytes, Way::Same];
        let tries = if rows >= 128 { 3 } else if rows >= 16 { 5 } else { 15 };
        let mut times = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut results = Vec::new();
        for round in 0..tries {
            for k in 0..5 {
                let w = if round % 2 == 0 { k } else { 4 - k };
                let t = Instant::now();
                let r = once(&layers, &q, rows, threads, ways[w]);
                times[w].push(t.elapsed().as_secs_f64() * 1e3 / rows as f64);
                if round == 0 {
                    results.push(r);
                } else {
                    std::hint::black_box(r);
                }
            }
        }
        // how far the three outputs are from each other, against the largest value of the first
        let normal = |r: &[Head]| -> Vec<f32> { r.iter().flat_map(|h| (0..H * HD).map(move |i| h.out[i] / h.sum[i / HD])).collect() };
        let a = normal(&results[0]);
        let largest = a.iter().fold(0_f32, |m, v| m.max(v.abs()));
        let gap = |b: &[f32]| a.iter().zip(b).fold(0_f32, |m, (x, y)| m.max((x - y).abs())) / largest;
        // the results are in the order of the first round: today, packed keys, 16-bit weights, 8-bit weights
        let (g1, g2, g3, g4) = (gap(&normal(&results[1])), gap(&normal(&results[2])), gap(&normal(&results[3])), gap(&normal(&results[4])));
        let mut line = format!("{rows:>4} rows |");
        for (name, t) in ["today", "packed keys", "+ 16-bit weights", "+ 8-bit weights", "SAME LAYOUT, rows together, 16-bit weights"].iter().zip(times.iter_mut()) {
            t.sort_by(f64::total_cmp);
            line += &format!(" {name}: {:6.2} ({:.2} .. {:.2}) |", t[t.len() / 2], t[0], t[t.len() - 1]);
        }
        println!("{line} outputs from today's, at most: {g1:.1e}, {g2:.1e}, {g3:.1e}, {g4:.1e} of the largest value");
    }
}
