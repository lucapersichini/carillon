//! A 4-bit (or, for the matrices that are sensitive to it, 5 to 7-bit) integer matrix against an 8-bit vector, built for the small matrices of the hybrid layers (PERF-206): a routed expert's slice (116 neurons of 2,688 inputs), the Mamba-2 projections.
//! The 4-bit codes are packed two to a byte; the 5 to 7-bit codes take a byte each (twice the bytes, the same multiply-adds, no unpacking). The levels are `2^bits` and the integer of a group is `d = 2 * sum(code * q) - (2^bits - 1) * sum(q)`.
//!
//! The weights are the plain 4-bit quantizer of the engine's low-bit copies (ADR 0097: groups of 32 weights, one BF16 scale = max / 16, 16 levels read at the middle of each level), so the
//! quality measured for those copies (PERF-204) is this kernel's, plus the rounding of the input. The input is rounded to 8 bits a group of 32 (one f32 scale = max / 127), which costs a fraction of
//! the weights' own error (about 0.4 percent of the group's largest value against 6 percent).
//!
//! What the kernel is built for is the arithmetic, which the BF16 slices were bound by (PERF-205): the codes of 8 rows sit side by side, four columns at a time, so that ONE multiply-add of the
//! integer unit (`vpdpbusd` of AVX-VNNI: 32 products of an unsigned code and a signed input, summed in fours) adds four columns into each of 8 row sums, with no horizontal sum anywhere: the
//! lanes are rows. Per group of 32 columns an integer `d = 2 * sum(code * q) - 15 * sum(q)` is exact, and the float side is one conversion, one multiplication by `scale_w * scale_x` and
//! one addition, nothing fused, in the order of the groups.
//!
//! THE BITS ARE THE SAME ON EVERY CPU: the integer sums are exact in any order, and the float operations are the same in every implementation (the plain loop is the definition; the AVX2 kernel
//! that gets the sums from a multiply of bytes, and the AVX-VNNI kernel that gets them from one instruction, give the same bits, checked by the tests). The input is rounded to even.
//!
//! With VNNI, when 8 inputs or more meet a block (a prompt read, many users writing), the block's weights are first unpacked SIGNED (PERF-328): `2 * code - (2^bits - 1)` a byte, taken from memory as the
//! signed operand, the input shifted to unsigned (`q + 128`), each group's sum starting from `-128 * sum` of the group's weights: the same integer `d`, with nothing doubled or subtracted after the
//! multiply-adds and no register spent on the codes, so that four inputs fit. Fewer inputs (a token written) read the codes as before: keeping a signed copy made a row alone slower (a quarter more bytes).
// The loops index the arrays the way the kernels they stand for do (a lane, a group, a chunk); an iterator chain would hide that.
#![allow(clippy::needless_range_loop)]
use crate::{EngineError, Result, finite};
use std::ops::Range;
use std::sync::Arc;

/// Weights (and input values) a scale covers.
pub const GROUP: usize = 32;
/// Rows side by side in a block: the lanes of a 256-bit vector of 32-bit sums.
pub const LANES: usize = 8;
/// Columns a multiply-add adds into each row sum.
const CHUNK: usize = 4;
/// Bytes of the scales of one group of one block: 8 BF16 values.
const SCALE_BYTES: usize = LANES * 2;
/// Bytes of the codes of one group of one block: 8 rows * 32 columns at 4 bits, or one byte each at 5 to 7 bits.
const NIBBLE_CODE_BYTES: usize = LANES * GROUP / 2;
const BYTE_CODE_BYTES: usize = LANES * GROUP;
/// Bytes of the codes of one group of one block of a 6-bit matrix packed (`IntMatrix::packed`): the low four bits as a 4-bit matrix keeps its codes, then the two high bits of four chunks of columns to a byte.
const SIX_CODE_BYTES: usize = NIBBLE_CODE_BYTES + LANES * GROUP / 4;
/// How a block keeps its codes: a byte each (`BYTES`), two to a byte (`NIBBLES`, 4 bits) or 6 bits (`SIX`, PERF-318).
const BYTES: u8 = 0;
const NIBBLES: u8 = 1;
const SIX: u8 = 2;
/// The widths of codes the matrix holds.
pub const BITS: std::ops::RangeInclusive<u8> = 4..=7;
/// Bytes of one group of one block unpacked signed: the 8 rows' scales as float32, their `-128 * sum` of the group's weights as int32, then the 8 rows * 32 weights as signed bytes.
const SIGNED_BYTES: usize = LANES * 4 + LANES * 4 + LANES * GROUP;
/// The inputs from which a block is unpacked signed to meet them (the unpacking is paid once for all of them).
const SIGNED_FROM: usize = 8;

/// Bytes of one group of one block: the 8 BF16 scales, then the codes.
fn group_bytes(bits: u8) -> usize {
    SCALE_BYTES
        + if bits == 4 {
            NIBBLE_CODE_BYTES
        } else {
            BYTE_CODE_BYTES
        }
}

/// `value` rounded to BF16 (to nearest, ties to even), as the engine's low-bit copies round their scales.
pub(crate) fn bf16_round(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn widen(word: u16) -> f32 {
    f32::from_bits(u32::from(word) << 16)
}

/// Which instructions run the product. All give the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntKernel {
    /// Plain Rust, the definition.
    Plain,
    /// AVX2: the integer sums from a multiply of bytes in pairs and of words in pairs.
    Avx2,
    /// VNNI: the integer sums from one multiply-add of bytes in fours, with AVX-VNNI (Intel from the 12th generation, AMD from Zen 5) or, where that is missing, AVX-512 VNNI on 256-bit vectors (AMD Zen 4, the Intel server
    /// cores): `vnni_mode` says which.
    Vnni,
}

/// Which VNNI this CPU runs the kernel with: 1 AVX-VNNI, 2 AVX-512 VNNI on 256-bit vectors, 0 none. The second is used only after it gave the plain loop's bits on a small product made here (a CPU or a
/// virtual machine that advertises the instruction and does not run it right gets the AVX2 kernel instead).
#[cfg(target_arch = "x86_64")]
pub fn vnni_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        if !std::arch::is_x86_feature_detected!("avx2") {
            0
        } else if std::arch::is_x86_feature_detected!("avxvnni") {
            1
        } else if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && vnni512_agrees_with_plain()
        {
            2
        } else {
            0
        }
    })
}
#[cfg(not(target_arch = "x86_64"))]
pub fn vnni_mode() -> u8 {
    0
}

/// The AVX-512 VNNI kernel against the plain loop on small products of every code width, one to five inputs (a chunk of four and a chunk of one): the bits must be the same.
#[cfg(target_arch = "x86_64")]
fn vnni512_agrees_with_plain() -> bool {
    let word = |i: usize, salt: u64| -> u16 {
        let s = (i as u64 ^ salt).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
        // a BF16 of a magnitude below 0.2, both signs
        let v = ((s & 0xFFFF) as f32 / 65_536. - 0.5) * 0.4;
        (v.to_bits() >> 16) as u16
    };
    for bits in BITS {
        let (rows, cols) = (20_usize, 96_usize);
        let words: Vec<u16> = (0..rows * cols).map(|i| word(i, u64::from(bits))).collect();
        let Ok(m) = IntMatrix::from_words_bits(rows, cols, bits, &words) else {
            return false;
        };
        let inputs: Option<Vec<IntInput>> = (0..9)
            .map(|t| {
                let x: Vec<f32> = (0..cols)
                    .map(|i| f32::from(word(i + 1000 * t, 77)) * 1e-5 - 0.2)
                    .collect();
                IntInput::of(&x).ok()
            })
            .collect();
        let Some(inputs) = inputs else {
            return false;
        };
        for count in [1_usize, 4, 5, 9] {
            let refs: Vec<&IntInput> = inputs.iter().take(count).collect();
            let (mut want, mut got) = (vec![0_f32; count * rows], vec![f32::NAN; count * rows]);
            m.run_plain(&refs, 0..m.blocks(), &mut want, rows);
            // SAFETY: the caller of this function checked AVX2, AVX-512F, AVX-512VL and AVX-512 VNNI; the blocks and the inputs were made here to fit.
            unsafe { m.run_vnni512(&refs, 0..m.blocks(), &mut got, rows) };
            if want
                .iter()
                .zip(&got)
                .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                return false;
            }
        }
    }
    true
}

/// The number of inputs the vector kernel takes at a time (1 to 4; 0: the default of the CPU, see `run`); read on every product.
static CHUNK_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Asks every later product for `chunk` inputs at a time (1 to 4; `None`: the CPU's default), to put two settings side by side in one run on the same machines. The bits are the same whichever is asked for.
pub fn set_chunk_override(chunk: Option<usize>) {
    CHUNK_OVERRIDE.store(
        chunk.filter(|c| (1..=4).contains(c)).map_or(0, |c| c as u8),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// The kernel `IntKernel::best` must give from now on (0: none asked for, 1 plain, 2 AVX2, 3 VNNI); read on every product.
static KERNEL_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Asks every later `IntKernel::best` for `kernel` (`None`: the CPU's best again), to put two kernels side by side in one run on the same machines; a kernel the CPU cannot run is not given. The bits are the same whichever runs.
pub fn set_kernel_override(kernel: Option<IntKernel>) {
    let code = match kernel {
        None => 0,
        Some(IntKernel::Plain) => 1,
        Some(IntKernel::Avx2) => 2,
        Some(IntKernel::Vnni) => 3,
    };
    KERNEL_OVERRIDE.store(code, std::sync::atomic::Ordering::Relaxed);
}

impl IntKernel {
    pub const ALL: [Self; 3] = [Self::Plain, Self::Avx2, Self::Vnni];
    /// Whether this CPU can run the kernel.
    pub fn available(self) -> bool {
        match self {
            Self::Plain => true,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => std::arch::is_x86_feature_detected!("avx2"),
            #[cfg(target_arch = "x86_64")]
            Self::Vnni => vnni_mode() != 0,
            #[cfg(not(target_arch = "x86_64"))]
            _ => false,
        }
    }
    /// The fastest kernel of this CPU, or the one `MESH_INT_KERNEL` (`plain`, `avx2` or `vnni`) names when this CPU can run it (to put two kernels side by side on the same machines). Tests that force the plain loops
    /// (`rowkernels::FORCE_PLAIN`) get the plain one.
    pub fn best() -> Self {
        if !crate::rowkernels::has_avx2() {
            return Self::Plain;
        }
        static CHOSEN: std::sync::OnceLock<Option<IntKernel>> = std::sync::OnceLock::new();
        let from_env = *CHOSEN.get_or_init(|| {
            let name = std::env::var("MESH_INT_KERNEL").ok()?;
            Self::ALL.into_iter().find(|k| k.name() == name.as_str())
        });
        // a kernel asked for while the program runs (`set_kernel_override`) comes before the environment's
        let named = match KERNEL_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
            1 => Some(Self::Plain),
            2 => Some(Self::Avx2),
            3 => Some(Self::Vnni),
            _ => from_env,
        };
        if let Some(kernel) = named.filter(|k| k.available()) {
            kernel
        } else if Self::Vnni.available() {
            Self::Vnni
        } else if Self::Avx2.available() {
            Self::Avx2
        } else {
            Self::Plain
        }
    }
    /// The kernel's name; for VNNI also which VNNI (`vnni` is AVX-VNNI, `vnni512` AVX-512 VNNI on 256-bit vectors).
    pub fn name(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Avx2 => "avx2",
            Self::Vnni => "vnni",
        }
    }
    /// What actually runs, for the results of a run: the name, with the VNNI flavour.
    pub fn describe(self) -> &'static str {
        match (self, vnni_mode()) {
            (Self::Vnni, 2) => "vnni512",
            (Self::Vnni, 1) => "vnni",
            (Self::Vnni, _) => "avx2",
            (other, _) => other.name(),
        }
    }
}

/// An input vector rounded to 8 bits a group of 32: the values `q`, the scale of each group (`max / 127`) and, for the integer sum of each group, `sum(q)`.
#[derive(Clone, Debug)]
pub struct IntInput {
    q: Vec<i8>,
    scales: Vec<f32>,
    sums: Vec<i32>,
    /// `q + 128`, the unsigned operand of the products with signed weights.
    shifted: Vec<u8>,
}
impl IntInput {
    /// An input of `cols` values (a multiple of 32), all zero.
    pub fn zeros(cols: usize) -> Result<Self> {
        if cols == 0 || !cols.is_multiple_of(GROUP) {
            return Err(EngineError::InvalidConfig(
                "an integer input is a multiple of 32 values",
            ));
        }
        Ok(Self {
            q: vec![0; cols],
            scales: vec![0.0; cols / GROUP],
            sums: vec![0; cols / GROUP],
            shifted: vec![128; cols],
        })
    }
    /// The input `x` (a multiple of 32 values, all finite) rounded.
    pub fn of(x: &[f32]) -> Result<Self> {
        let mut input = Self::zeros(x.len())?;
        input.set(x)?;
        Ok(input)
    }
    pub fn cols(&self) -> usize {
        self.q.len()
    }
    /// Rounds `x` (as many values as the input holds) into this input, reusing its storage: per group of 32, `scale = max / 127` and `q = round_to_even(x * (127 / max))`.
    pub fn set(&mut self, x: &[f32]) -> Result<()> {
        if x.len() != self.q.len() {
            return Err(EngineError::DimensionMismatch {
                expected: self.q.len(),
                actual: x.len(),
            });
        }
        finite(x, "integer input")?;
        #[cfg(target_arch = "x86_64")]
        if crate::rowkernels::has_avx2() {
            // SAFETY: AVX2 was checked; `x`, `q`, `scales` and `sums` hold the same number of groups.
            unsafe { quantize_avx2(x, &mut self.q, &mut self.scales, &mut self.sums) };
            self.shift();
            return Ok(());
        }
        quantize_plain(x, &mut self.q, &mut self.scales, &mut self.sums);
        self.shift();
        Ok(())
    }
    /// `shifted` from `q`: adding 128 to a signed byte turns its highest bit over.
    fn shift(&mut self) {
        for (u, &q) in self.shifted.iter_mut().zip(&self.q) {
            *u = q as u8 ^ 0x80;
        }
    }
    /// The values the input stands for (`scale * q`).
    pub fn dequantized(&self) -> Vec<f32> {
        self.q
            .iter()
            .enumerate()
            .map(|(i, &q)| self.scales[i / GROUP] * f32::from(q))
            .collect()
    }
}

fn quantize_plain(x: &[f32], q: &mut [i8], scales: &mut [f32], sums: &mut [i32]) {
    for (g, group) in x.as_chunks::<GROUP>().0.iter().enumerate() {
        let max = group.iter().fold(0_f32, |m, v| m.max(v.abs()));
        let inverse = 127.0 / max;
        // a group of zeros, or of values so small that `127 / max` overflows (below about 3.7e-37): zero codes and scale, in both implementations (the AVX2 conversion of an infinity is not the plain clamp)
        if max == 0.0 || !inverse.is_finite() {
            q[g * GROUP..(g + 1) * GROUP].fill(0);
            scales[g] = 0.0;
            sums[g] = 0;
            continue;
        }
        scales[g] = max / 127.0;
        let mut sum = 0_i32;
        for (i, &v) in group.iter().enumerate() {
            let code = (v * inverse).round_ties_even().clamp(-127.0, 127.0) as i32;
            q[g * GROUP + i] = code as i8;
            sum += code;
        }
        sums[g] = sum;
    }
}

/// The same rounding with 256-bit vectors: the maximum is exact, the product and the conversion (to nearest even) are the plain loop's, the saturating packs are its clamp.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_avx2(x: &[f32], q: &mut [i8], scales: &mut [f32], sums: &mut [i32]) {
    use std::arch::x86_64::*;
    debug_assert!(
        x.len() == q.len() && x.len() / GROUP == scales.len() && scales.len() == sums.len()
    );
    // SAFETY: every load and store stays inside the group `g` of the three slices (checked by the asserts above and the caller).
    unsafe {
        let sign = _mm256_set1_ps(-0.0);
        let ones8 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for g in 0..scales.len() {
            let p = x.as_ptr().add(g * GROUP);
            let v = [
                _mm256_loadu_ps(p),
                _mm256_loadu_ps(p.add(8)),
                _mm256_loadu_ps(p.add(16)),
                _mm256_loadu_ps(p.add(24)),
            ];
            let a = _mm256_max_ps(
                _mm256_max_ps(_mm256_andnot_ps(sign, v[0]), _mm256_andnot_ps(sign, v[1])),
                _mm256_max_ps(_mm256_andnot_ps(sign, v[2]), _mm256_andnot_ps(sign, v[3])),
            );
            let m4 = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
            let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            let m1 = _mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2));
            let max = _mm_cvtss_f32(m1);
            let out = q.as_mut_ptr().add(g * GROUP);
            let scalar_inverse = 127.0 / max;
            if max == 0.0 || !scalar_inverse.is_finite() {
                _mm256_storeu_si256(out.cast(), _mm256_setzero_si256());
                scales[g] = 0.0;
                sums[g] = 0;
                continue;
            }
            let inverse = _mm256_set1_ps(scalar_inverse);
            let r = [
                _mm256_cvtps_epi32(_mm256_mul_ps(v[0], inverse)),
                _mm256_cvtps_epi32(_mm256_mul_ps(v[1], inverse)),
                _mm256_cvtps_epi32(_mm256_mul_ps(v[2], inverse)),
                _mm256_cvtps_epi32(_mm256_mul_ps(v[3], inverse)),
            ];
            let words = [
                _mm256_packs_epi32(r[0], r[1]),
                _mm256_packs_epi32(r[2], r[3]),
            ];
            let bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(words[0], words[1]), order);
            _mm256_storeu_si256(out.cast(), bytes);
            scales[g] = max / 127.0;
            // sum(q): pairs of bytes to words (1 * q, the first operand is the unsigned one), pairs of words to 32-bit lanes, the lanes added
            let lanes = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, bytes), ones16);
            let half = _mm_add_epi32(
                _mm256_castsi256_si128(lanes),
                _mm256_extracti128_si256::<1>(lanes),
            );
            let quad = _mm_add_epi32(half, _mm_shuffle_epi32::<0b01_00_11_10>(half));
            let pair = _mm_add_epi32(quad, _mm_shuffle_epi32::<0b10_11_00_01>(quad));
            sums[g] = _mm_cvtsi128_si32(pair);
        }
    }
}

static SIGNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// For measurements: whether the VNNI kernels unpack blocks signed where 8 inputs or more meet them (on), or read the codes as before PERF-328; for the whole process. The same bits either way.
pub fn set_signed(on: bool) {
    SIGNED.store(on, std::sync::atomic::Ordering::Relaxed);
}

static PACKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// For measurements: whether the products of a 6-bit matrix that holds its codes packed too (`IntMatrix::pack`) read the packed ones; for the whole process. The same bits either way.
pub fn set_packed(on: bool) {
    PACKED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// A matrix of 4-bit codes in blocks of 8 rows, ready for the integer kernels. For each block and each group of 32 columns: the 8 rows' BF16 scales (16 bytes), then 4 vectors of 32 bytes. Vector `j` holds, at
/// byte `4 * row + k`, the code of column `4 * j + k` of the group in its low nibble and that of column `4 * (j + 4) + k` in its high nibble, so that after the unpacking a vector is 8 rows of 4 columns, the
/// operand of one multiply-add. The rows after the last are zeros (scale 0).
#[derive(Clone)]
pub struct IntMatrix {
    rows: usize,
    cols: usize,
    /// Bits of a code: 4 (two to a byte) or 5 to 7 (a byte each).
    bits: u8,
    /// The bytes of the blocks as 16-bit words (little-endian pairs of bytes), shared so that the read-ahead (`read_ahead`) and the pool's workers hold the same matrix without a copy.
    data: Arc<[u16]>,
    /// The same blocks of a 6-bit matrix with each code in 6 bits (`pack`): a quarter fewer bytes.
    six: Option<Arc<[u8]>>,
}
impl IntMatrix {
    /// The matrix of `rows x cols` BF16 words (`cols` a multiple of 32), quantized to 4 bits the way the engine's plain low-bit fit does.
    pub fn from_words(rows: usize, cols: usize, words: &[u16]) -> Result<Self> {
        Self::from_words_bits(rows, cols, 4, words)
    }

    /// The same at `bits` (4 to 7) a weight: `2^bits` levels, the plain fit of the engine's low-bit copies; 4-bit codes are packed two to a byte, the others take a byte each.
    pub fn from_words_bits(rows: usize, cols: usize, bits: u8, words: &[u16]) -> Result<Self> {
        if !BITS.contains(&bits) {
            return Err(EngineError::InvalidConfig(
                "the bits of an integer matrix are 4 to 7",
            ));
        }
        if rows == 0 || cols == 0 || !cols.is_multiple_of(GROUP) {
            return Err(EngineError::InvalidConfig(
                "an integer matrix needs rows and a width that is a multiple of 32",
            ));
        }
        if words.len() != rows * cols {
            return Err(EngineError::DimensionMismatch {
                expected: rows * cols,
                actual: words.len(),
            });
        }
        // BF16 infinity and NaN have all the exponent bits set; `f32::max` would drop a NaN from a group's maximum and the weight would turn into a normal-looking one
        if words.iter().any(|w| w & 0x7f80 == 0x7f80) {
            return Err(EngineError::NonFinite("integer matrix weights"));
        }
        let (blocks, groups) = (rows.div_ceil(LANES), cols / GROUP);
        let levels = (1_u32 << bits) as f32;
        let group_bytes = group_bytes(bits);
        let mut data = vec![0_u8; blocks * groups * group_bytes];
        for b in 0..blocks {
            for g in 0..groups {
                let at = (b * groups + g) * group_bytes;
                for lane in 0..LANES {
                    let row = b * LANES + lane;
                    if row >= rows {
                        continue;
                    }
                    let group = &words[row * cols + g * GROUP..row * cols + (g + 1) * GROUP];
                    let max = group.iter().fold(0_f32, |m, &w| m.max(widen(w).abs()));
                    if max == 0.0 {
                        continue;
                    }
                    let scale = bf16_round(max / levels);
                    data[at + lane * 2..at + lane * 2 + 2].copy_from_slice(&scale.to_le_bytes());
                    let step = 2.0 * max / levels;
                    let level = |i: usize| -> u8 {
                        ((widen(group[i]) + max) / step)
                            .floor()
                            .clamp(0.0, levels - 1.0) as u8
                    };
                    if bits == 4 {
                        for j in 0..CHUNK {
                            for k in 0..CHUNK {
                                let low = level(CHUNK * j + k);
                                let high = level(CHUNK * (j + CHUNK) + k);
                                data[at + SCALE_BYTES + j * 32 + lane * CHUNK + k] =
                                    low | (high << 4);
                            }
                        }
                    } else {
                        for chunk in 0..2 * CHUNK {
                            for k in 0..CHUNK {
                                data[at + SCALE_BYTES + chunk * 32 + lane * CHUNK + k] =
                                    level(CHUNK * chunk + k);
                            }
                        }
                    }
                }
            }
        }
        let words: Vec<u16> = data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect();
        Ok(Self {
            rows,
            cols,
            bits,
            data: words.into(),
            six: None,
        })
    }

    /// Keeps the codes of a 6-bit matrix packed as well (a quarter fewer bytes than the byte each): the products read them while `set_packed` is on, with the same bits. Other widths are left as they are. Whether
    /// the matrix now holds them.
    pub fn pack(&mut self) -> bool {
        if self.bits != 6 || self.six.is_some() {
            return self.six.is_some();
        }
        let (blocks, groups) = (self.blocks(), self.groups());
        let (from, to) = (group_bytes(6), SCALE_BYTES + SIX_CODE_BYTES);
        let mut out = vec![0_u8; blocks * groups * to];
        for n in 0..blocks * groups {
            let (source, target) = (n * from, n * to);
            for i in 0..SCALE_BYTES {
                out[target + i] = self.byte(source + i);
            }
            for lane in 0..LANES {
                for k in 0..CHUNK {
                    let at = lane * CHUNK + k;
                    for chunk in 0..2 * CHUNK {
                        let code = self.byte(source + SCALE_BYTES + chunk * 32 + at);
                        let (j, high) = (chunk % CHUNK, chunk >= CHUNK);
                        out[target + SCALE_BYTES + j * 32 + at] |=
                            (code & 15) << if high { 4 } else { 0 };
                        out[target
                            + SCALE_BYTES
                            + NIBBLE_CODE_BYTES
                            + (chunk / CHUNK) * 32
                            + at] |= (code >> 4) << (2 * j);
                    }
                }
            }
        }
        self.six = Some(out.into());
        true
    }
    /// Bits of a weight.
    pub fn bits(&self) -> u8 {
        self.bits
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    /// Blocks of 8 rows (the last may be partly padding).
    pub fn blocks(&self) -> usize {
        self.rows.div_ceil(LANES)
    }
    /// The bytes the matrix holds (codes and scales, with the padding rows).
    pub fn bytes(&self) -> usize {
        self.data.len() * 2
    }
    /// The matrix as shared 16-bit words, for a thread that reads it into the cache ahead of the compute (`read_ahead`); a block of 8 rows is `block_words()` words.
    pub fn words(&self) -> Arc<[u16]> {
        self.data.clone()
    }
    /// The same words, borrowed.
    pub fn as_words(&self) -> &[u16] {
        &self.data
    }
    /// 16-bit words in one block of 8 rows.
    pub fn block_words(&self) -> usize {
        self.groups() * group_bytes(self.bits) / 2
    }
    fn groups(&self) -> usize {
        self.cols / GROUP
    }
    fn group_bytes(&self) -> usize {
        group_bytes(self.bits)
    }
    /// The levels of a code and the offset of the integer sum of a group: `2^bits - 1`.
    fn levels_minus_one(&self) -> i32 {
        (1_i32 << self.bits) - 1
    }
    fn group_at(&self, block: usize, group: usize) -> usize {
        (block * self.groups() + group) * self.group_bytes()
    }
    /// Byte `at` of the data.
    fn byte(&self, at: usize) -> u8 {
        (self.data[at / 2] >> (8 * (at % 2))) as u8
    }
    fn scale(&self, row: usize, group: usize) -> f32 {
        let at = self.group_at(row / LANES, group) + (row % LANES) * 2;
        widen(u16::from_le_bytes([self.byte(at), self.byte(at + 1)]))
    }
    /// The code (0 to `2^bits - 1`) of column `col` of row `row`.
    fn code(&self, row: usize, col: usize) -> i32 {
        let (g, c) = (col / GROUP, col % GROUP);
        let (chunk, k) = (c / CHUNK, c % CHUNK);
        let at = self.group_at(row / LANES, g) + SCALE_BYTES;
        if self.bits == 4 {
            let (j, high) = (chunk % CHUNK, chunk >= CHUNK);
            let byte = self.byte(at + j * 32 + (row % LANES) * CHUNK + k);
            i32::from(if high { byte >> 4 } else { byte & 15 })
        } else {
            i32::from(self.byte(at + chunk * 32 + (row % LANES) * CHUNK + k))
        }
    }
    /// The weights the matrix stands for, row by row: `scale * (2 * code - (2^bits - 1))`, the values of `LowBitMatrix::dequantized` at the same bits.
    pub fn dequantized(&self) -> Vec<f32> {
        let top = self.levels_minus_one();
        let mut out = Vec::with_capacity(self.rows * self.cols);
        for row in 0..self.rows {
            for col in 0..self.cols {
                out.push(self.scale(row, col / GROUP) * (2 * self.code(row, col) - top) as f32);
            }
        }
        out
    }

    /// The product of the rows of `blocks` (blocks of 8 rows) with each input of `xs`: `out[t * n + i]` is the `i`-th row of the range times input `t`, where `n` is the number of real rows
    /// in the range (the padding rows are not written). The same bits for any kernel, any split of the blocks among threads and any number of inputs.
    pub fn project_blocks(
        &self,
        kernel: IntKernel,
        xs: &[&IntInput],
        blocks: Range<usize>,
        out: &mut [f32],
    ) -> Result<()> {
        if blocks.end > self.blocks() || blocks.start > blocks.end {
            return Err(EngineError::InvalidConfig(
                "the blocks are outside the matrix",
            ));
        }
        let n = (blocks.end * LANES).min(self.rows) - blocks.start * LANES;
        if xs.is_empty() || out.len() != xs.len() * n || xs.iter().any(|x| x.cols() != self.cols) {
            return Err(EngineError::InvalidConfig(
                "the inputs or the output do not fit the matrix",
            ));
        }
        let kernel = if kernel.available() {
            kernel
        } else {
            IntKernel::Plain
        };
        match kernel {
            IntKernel::Plain => self.run_plain(xs, blocks, out, n),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `available` said the CPU has AVX2; the blocks and the inputs were checked above.
            IntKernel::Avx2 => unsafe { self.run_avx2(xs, blocks, out, n) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `available` said the CPU has AVX2 and a VNNI of the mode `vnni_mode` names (AVX-VNNI, or AVX-512 VNNI with its vector-length extension that passed the self-check); the blocks and the inputs were checked above.
            IntKernel::Vnni => unsafe {
                if vnni_mode() == 2 {
                    self.run_vnni512(xs, blocks, out, n)
                } else {
                    self.run_vnni(xs, blocks, out, n)
                }
            },
            #[cfg(not(target_arch = "x86_64"))]
            _ => self.run_plain(xs, blocks, out, n),
        }
        Ok(())
    }

    /// All the rows times each input: `out[t * rows + i]`.
    pub fn project(&self, kernel: IntKernel, xs: &[&IntInput], out: &mut [f32]) -> Result<()> {
        self.project_blocks(kernel, xs, 0..self.blocks(), out)
    }

    /// All the rows times each input with the blocks split among the caller and the parked workers (`pool::run_stealing`: each thread's own part, cut into chunks a faster thread may take over, as `rowkernels::project_pooled`
    /// does for BF16): `out[t * rows + i]`. The same bits for any number of threads and any thief, as every value is one independent sum.
    pub fn project_pooled(
        self: &Arc<Self>,
        kernel: IntKernel,
        xs: &Arc<Vec<IntInput>>,
        threads: usize,
    ) -> Result<Vec<f32>> {
        let (tokens, rows, blocks) = (xs.len(), self.rows, self.blocks());
        if xs.iter().any(|x| x.cols() != self.cols) {
            return Err(EngineError::InvalidConfig(
                "the inputs do not fit the matrix",
            ));
        }
        let threads = threads.clamp(1, crate::pool::max_parts());
        if threads <= 1 || blocks < 2 * threads {
            let refs: Vec<&IntInput> = xs.iter().collect();
            let mut out = vec![0_f32; tokens * rows];
            self.project(kernel, &refs, &mut out)?;
            return Ok(out);
        }
        let chunks = crate::rowkernels::STEAL_CHUNKS;
        let per = blocks.div_ceil(threads);
        let size = per.div_ceil(chunks).max(1);
        let (me, inputs) = (Arc::clone(self), Arc::clone(xs));
        let parts = crate::pool::run_stealing(
            threads,
            chunks,
            Arc::new(move |c: usize| {
                let (t, k) = (c / chunks, c % chunks);
                let b0 = (t * per + k * size).min(blocks);
                let b1 = (t * per + (k + 1) * size)
                    .min((t + 1) * per)
                    .min(blocks)
                    .max(b0);
                let n = (b1 * LANES).min(me.rows) - (b0 * LANES).min(me.rows);
                let mut local = vec![0_f32; inputs.len() * n];
                if b1 > b0 {
                    let refs: Vec<&IntInput> = inputs.iter().collect();
                    me.project_blocks(kernel, &refs, b0..b1, &mut local)
                        .expect("the blocks are inside the matrix and the inputs were checked");
                }
                (b0, n, local)
            }),
        );
        let mut y = vec![0_f32; tokens * rows];
        for (b0, n, local) in parts {
            if n == 0 {
                continue;
            }
            let first = b0 * LANES;
            for t in 0..tokens {
                y[t * rows + first..t * rows + first + n]
                    .copy_from_slice(&local[t * n..(t + 1) * n]);
            }
        }
        Ok(y)
    }

    /// The definition: per row and group the exact integer `d = 2 * sum(code * q) - 15 * sum(q)`, then `acc = acc + (d as f32) * (scale_w * scale_x)`, two roundings, in the order of the groups.
    fn run_plain(&self, xs: &[&IntInput], blocks: Range<usize>, out: &mut [f32], n: usize) {
        let first_row = blocks.start * LANES;
        for block in blocks {
            for lane in 0..LANES {
                let row = block * LANES + lane;
                if row >= self.rows {
                    break;
                }
                for (t, x) in xs.iter().enumerate() {
                    let mut acc = 0_f32;
                    for g in 0..self.groups() {
                        let mut p = 0_i32;
                        for c in 0..GROUP {
                            p += self.code(row, g * GROUP + c) * i32::from(x.q[g * GROUP + c]);
                        }
                        let d = 2 * p - self.levels_minus_one() * x.sums[g];
                        acc += d as f32 * (self.scale(row, g) * x.scales[g]);
                    }
                    out[t * n + row - first_row] = acc;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// The sums of four products of an unsigned byte and a signed byte into each 32-bit lane of `acc`: `codes` (bytes 0 to 15) times `x`. `MODE` 1: AVX-VNNI; 2: AVX-512 VNNI on 256-bit vectors (the AMD Zen 4 and
    /// the Intel server cores that have no AVX-VNNI); 0: the multiply of bytes in pairs. The integer sums are exact, so every mode gives the same lanes.
    #[inline(always)]
    unsafe fn dot4<const MODE: u8>(acc: __m256i, codes: __m256i, x: __m256i) -> __m256i {
        // SAFETY: register operations only; the entry point checked the features of the mode.
        unsafe {
            if MODE == 1 {
                _mm256_dpbusd_avx_epi32(acc, codes, x)
            } else if MODE == 2 {
                _mm256_dpbusd_epi32(acc, codes, x)
            } else {
                // the pair sums of a code (at most 15) and a byte (at most 127 in magnitude) are at most 3,810: no saturation, the sums are exact
                _mm256_add_epi32(
                    acc,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(codes, x), _mm256_set1_epi16(1)),
                )
            }
        }
    }

    /// The two high bits of a 6-bit code, at bits 4 and 5 of each byte, for the four chunks of columns whose crumbs `c` holds (chunk `j` at bits `2j` and `2j + 1`). The shifts move words, the mask keeps
    /// only what came from a byte's own bits.
    #[inline(always)]
    unsafe fn crumbs(c: __m256i) -> [__m256i; 4] {
        // SAFETY: register operations only; the entry point checked AVX2.
        unsafe {
            let two = _mm256_set1_epi8(0x30);
            [
                _mm256_and_si256(_mm256_slli_epi16::<4>(c), two),
                _mm256_and_si256(_mm256_slli_epi16::<2>(c), two),
                _mm256_and_si256(c, two),
                _mm256_and_si256(_mm256_srli_epi16::<2>(c), two),
            ]
        }
    }

    /// One block of 8 rows times `T` inputs: for each group the codes are unpacked once (`FMT`: `NIBBLES` two to a byte, `SIX` six bits each, `BYTES` a byte each, nothing to unpack) and met with every input.
    #[inline(always)]
    unsafe fn block<const T: usize, const MODE: u8, const FMT: u8>(
        m: &IntMatrix,
        b: usize,
        xs: &[&IntInput],
        acc: &mut [__m256; T],
    ) {
        // SAFETY: the caller checked the block and that every input has `m.cols` values; every load stays inside the block's groups and the inputs' `q`, `scales` and `sums`.
        unsafe {
            let mask = _mm256_set1_epi8(0x0f);
            let zero = _mm256_setzero_si256();
            let (base, stride) = match &m.six {
                Some(six) if FMT == SIX => {
                    let stride = SCALE_BYTES + SIX_CODE_BYTES;
                    (six.as_ptr().add(b * m.groups() * stride), stride)
                }
                _ => (
                    m.data.as_ptr().cast::<u8>().add(m.group_at(b, 0)),
                    m.group_bytes(),
                ),
            };
            let top = m.levels_minus_one();
            for g in 0..m.groups() {
                let at = base.add(g * stride);
                let scales_w = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                    _mm_loadu_si128(at.cast()),
                )));
                // the codes of columns 0 to 15 of the group (`low`, one vector a chunk of four) and 16 to 31 (`high`)
                let (low, high): ([__m256i; 4], [__m256i; 4]) = if FMT == SIX {
                    let packed: [__m256i; 4] =
                        std::array::from_fn(|j| _mm256_loadu_si256(at.add(16 + 32 * j).cast()));
                    let (first, last) = (
                        crumbs(_mm256_loadu_si256(at.add(144).cast())),
                        crumbs(_mm256_loadu_si256(at.add(176).cast())),
                    );
                    (
                        std::array::from_fn(|j| {
                            _mm256_or_si256(_mm256_and_si256(packed[j], mask), first[j])
                        }),
                        std::array::from_fn(|j| {
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(packed[j]), mask),
                                last[j],
                            )
                        }),
                    )
                } else if FMT == NIBBLES {
                    let packed: [__m256i; 4] =
                        std::array::from_fn(|j| _mm256_loadu_si256(at.add(16 + 32 * j).cast()));
                    (
                        std::array::from_fn(|j| _mm256_and_si256(packed[j], mask)),
                        std::array::from_fn(|j| {
                            _mm256_and_si256(_mm256_srli_epi16::<4>(packed[j]), mask)
                        }),
                    )
                } else {
                    (
                        std::array::from_fn(|j| _mm256_loadu_si256(at.add(16 + 32 * j).cast())),
                        std::array::from_fn(|j| _mm256_loadu_si256(at.add(144 + 32 * j).cast())),
                    )
                };
                for t in 0..T {
                    let x = xs[t].q.as_ptr().add(g * GROUP).cast::<i32>();
                    // two chains of four, columns 0 to 15 and 16 to 31 of the group
                    let mut a = zero;
                    let mut c = zero;
                    for j in 0..4 {
                        a = dot4::<MODE>(a, low[j], _mm256_set1_epi32(x.add(j).read_unaligned()));
                        c = dot4::<MODE>(
                            c,
                            high[j],
                            _mm256_set1_epi32(x.add(4 + j).read_unaligned()),
                        );
                    }
                    let p = _mm256_add_epi32(a, c);
                    let d = _mm256_sub_epi32(
                        _mm256_add_epi32(p, p),
                        _mm256_set1_epi32(top * xs[t].sums[g]),
                    );
                    let scale = _mm256_mul_ps(scales_w, _mm256_set1_ps(xs[t].scales[g]));
                    acc[t] = _mm256_add_ps(acc[t], _mm256_mul_ps(_mm256_cvtepi32_ps(d), scale));
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn block_tokens<const T: usize, const MODE: u8, const FMT: u8>(
        m: &IntMatrix,
        xs: &[&IntInput],
        first_token: usize,
        (b, first_row): (usize, usize),
        out: &mut [f32],
        n: usize,
    ) {
        // SAFETY: see `block`; `out` holds `xs.len() * n` values and `first_token + T <= xs.len()`.
        unsafe {
            let mut acc = [_mm256_setzero_ps(); T];
            block::<T, MODE, FMT>(m, b, &xs[first_token..first_token + T], &mut acc);
            let real = (m.rows - b * LANES).min(LANES);
            for t in 0..T {
                let mut lanes = [0_f32; LANES];
                _mm256_storeu_ps(lanes.as_mut_ptr(), acc[t]);
                let to = (first_token + t) * n + b * LANES - first_row;
                out[to..to + real].copy_from_slice(&lanes[..real]);
            }
        }
    }

    #[inline(always)]
    unsafe fn run<const MODE: u8, const FMT: u8>(
        m: &IntMatrix,
        xs: &[&IntInput],
        blocks: Range<usize>,
        out: &mut [f32],
        n: usize,
    ) {
        // SAFETY: see `block_tokens`.
        unsafe {
            // inputs at a time: with four, the accumulators, the codes and the chains of a block do not fit the 16 vector registers of a CPU with AVX-VNNI or AVX2 and the kernel spills (two inputs: 15 to 25 percent more
            // multiply-adds a second on the Mamba-2 projections of an i7-1355U, PERF-222); a CPU with AVX-512 has 32 and keeps four, unless a program asked for another number (`set_chunk_override`)
            let chunk = match CHUNK_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
                c @ 1..=4 => usize::from(c),
                _ if MODE == 2 => 4,
                _ => 2,
            };
            // a block of rows meets every input before the next block (PERF-316): with more inputs than a chunk, the block's weights are then read from memory once and stay in the nearest cache for the other
            // chunks, instead of the whole matrix being read again for each chunk. Every value is one sum of its own, so the order changes no bit
            let first_row = blocks.start * LANES;
            for b in blocks {
                let mut first = 0;
                while first < xs.len() {
                    let take = (xs.len() - first).min(chunk);
                    match take {
                        1 => block_tokens::<1, MODE, FMT>(m, xs, first, (b, first_row), out, n),
                        2 => block_tokens::<2, MODE, FMT>(m, xs, first, (b, first_row), out, n),
                        3 => block_tokens::<3, MODE, FMT>(m, xs, first, (b, first_row), out, n),
                        _ => block_tokens::<4, MODE, FMT>(m, xs, first, (b, first_row), out, n),
                    }
                    first += take;
                }
            }
        }
    }

    /// One block of 8 rows in the signed layout (`at`, `SIGNED_BYTES` a group of 32 columns) times `T` inputs shifted to unsigned: each group's integer `d` is one constant of the weights and eight multiply-adds with
    /// the weights read from memory as the signed operand, nothing doubled or subtracted after (PERF-328); the float side is the other kernels'.
    #[inline(always)]
    unsafe fn signed_block<const T: usize, const MODE: u8>(
        at: *const u8,
        groups: usize,
        xs: &[&IntInput],
        acc: &mut [__m256; T],
    ) {
        // SAFETY: the caller checked that `at` holds `groups` groups in the signed layout and that every input has `32 * groups` values; every load stays inside them.
        unsafe {
            for g in 0..groups {
                let at = at.add(g * SIGNED_BYTES);
                let scales_w = _mm256_loadu_ps(at.cast());
                let start = _mm256_loadu_si256(at.add(LANES * 4).cast());
                let weights = at.add(2 * LANES * 4);
                // two chains of four for each input, columns 0 to 15 and 16 to 31 of the group
                let mut a = [start; T];
                let mut c = [_mm256_setzero_si256(); T];
                for j in 0..4 {
                    let low = _mm256_loadu_si256(weights.add(32 * j).cast());
                    let high = _mm256_loadu_si256(weights.add(128 + 32 * j).cast());
                    for t in 0..T {
                        let u = xs[t].shifted.as_ptr().add(g * GROUP).cast::<i32>();
                        a[t] =
                            dot4::<MODE>(a[t], _mm256_set1_epi32(u.add(j).read_unaligned()), low);
                        c[t] = dot4::<MODE>(
                            c[t],
                            _mm256_set1_epi32(u.add(4 + j).read_unaligned()),
                            high,
                        );
                    }
                }
                for t in 0..T {
                    let d = _mm256_add_epi32(a[t], c[t]);
                    let scale = _mm256_mul_ps(scales_w, _mm256_set1_ps(xs[t].scales[g]));
                    acc[t] = _mm256_add_ps(acc[t], _mm256_mul_ps(_mm256_cvtepi32_ps(d), scale));
                }
            }
        }
    }

    /// Block `b` unpacked signed into `out` (`SIGNED_BYTES` a group): the scales made float, each weight `2 * code - top`, and each row's start `-128 * sum` of its weights of the group.
    #[inline(always)]
    unsafe fn unpack_signed<const FMT: u8>(m: &IntMatrix, b: usize, out: &mut [u8]) {
        // SAFETY: the caller checked the block; `out` holds `SIGNED_BYTES` for every group; every load and store stays inside the group's bytes of the matrix and of `out`.
        unsafe {
            let mask = _mm256_set1_epi8(0x0f);
            // the sums of the bytes wrap as they are made and every weight, from -127 to 127, fits one
            let top = _mm256_set1_epi8(m.levels_minus_one() as i8);
            let ones8 = _mm256_set1_epi8(1);
            let ones16 = _mm256_set1_epi16(1);
            for g in 0..m.groups() {
                let from = m.data.as_ptr().cast::<u8>().add(m.group_at(b, g));
                let to = out.as_mut_ptr().add(g * SIGNED_BYTES);
                let scales = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(
                    _mm_loadu_si128(from.cast()),
                )));
                _mm256_storeu_ps(to.cast(), scales);
                let mut sums = _mm256_setzero_si256();
                // eight vectors of weights: columns 0 to 15 of the group in the first four, 16 to 31 in the others
                for j in 0..8 {
                    let code = if FMT == NIBBLES {
                        let packed =
                            _mm256_loadu_si256(from.add(SCALE_BYTES + 32 * (j % 4)).cast());
                        _mm256_and_si256(
                            if j < 4 {
                                packed
                            } else {
                                _mm256_srli_epi16::<4>(packed)
                            },
                            mask,
                        )
                    } else {
                        _mm256_loadu_si256(from.add(SCALE_BYTES + 32 * j).cast())
                    };
                    let weight = _mm256_sub_epi8(_mm256_add_epi8(code, code), top);
                    _mm256_storeu_si256(to.add(2 * LANES * 4 + 32 * j).cast(), weight);
                    sums = _mm256_add_epi32(
                        sums,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, weight), ones16),
                    );
                }
                _mm256_storeu_si256(
                    to.add(LANES * 4).cast(),
                    _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32::<7>(sums)),
                );
            }
        }
    }

    #[inline(always)]
    unsafe fn signed_tokens<const T: usize, const MODE: u8>(
        at: *const u8,
        m: &IntMatrix,
        xs: &[&IntInput],
        first_token: usize,
        (b, first_row): (usize, usize),
        out: &mut [f32],
        n: usize,
    ) {
        // SAFETY: see `signed_block`; `out` holds `xs.len() * n` values and `first_token + T <= xs.len()`.
        unsafe {
            let mut acc = [_mm256_setzero_ps(); T];
            signed_block::<T, MODE>(at, m.groups(), &xs[first_token..first_token + T], &mut acc);
            let real = (m.rows - b * LANES).min(LANES);
            for t in 0..T {
                let mut lanes = [0_f32; LANES];
                _mm256_storeu_ps(lanes.as_mut_ptr(), acc[t]);
                let to = (first_token + t) * n + b * LANES - first_row;
                out[to..to + real].copy_from_slice(&lanes[..real]);
            }
        }
    }

    /// `run` on blocks unpacked signed, each before it meets the inputs; four inputs at a time: the weights stay in memory, so the sums of four fit the 16 vector registers too.
    #[inline(always)]
    unsafe fn run_signed<const MODE: u8, const FMT: u8>(
        m: &IntMatrix,
        xs: &[&IntInput],
        blocks: Range<usize>,
        out: &mut [f32],
        n: usize,
    ) {
        // SAFETY: see `signed_tokens` and `unpack_signed`; the buffer holds one block.
        unsafe {
            let chunk = match CHUNK_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
                c @ 1..=4 => usize::from(c),
                _ => 4,
            };
            let mut unpacked = vec![0_u8; m.groups() * SIGNED_BYTES];
            let first_row = blocks.start * LANES;
            for b in blocks {
                unpack_signed::<FMT>(m, b, &mut unpacked);
                let mut first = 0;
                while first < xs.len() {
                    let take = (xs.len() - first).min(chunk);
                    let at = unpacked.as_ptr();
                    match take {
                        1 => signed_tokens::<1, MODE>(at, m, xs, first, (b, first_row), out, n),
                        2 => signed_tokens::<2, MODE>(at, m, xs, first, (b, first_row), out, n),
                        3 => signed_tokens::<3, MODE>(at, m, xs, first, (b, first_row), out, n),
                        _ => signed_tokens::<4, MODE>(at, m, xs, first, (b, first_row), out, n),
                    }
                    first += take;
                }
            }
        }
    }

    /// `run` on the layout the matrix is read in: with VNNI and enough inputs, blocks unpacked signed; else its 4-bit codes, its 6-bit codes packed (`set_packed`), else a byte a code.
    #[inline(always)]
    unsafe fn run_as<const MODE: u8>(
        m: &IntMatrix,
        xs: &[&IntInput],
        blocks: Range<usize>,
        out: &mut [f32],
        n: usize,
    ) {
        // SAFETY: see `block_tokens` and `run_signed`.
        unsafe {
            let packed = m.six.is_some() && PACKED.load(std::sync::atomic::Ordering::Relaxed);
            let signed = MODE != 0
                && !packed
                && xs.len() >= SIGNED_FROM
                && SIGNED.load(std::sync::atomic::Ordering::Relaxed);
            if m.bits == 4 {
                if signed {
                    run_signed::<MODE, NIBBLES>(m, xs, blocks, out, n)
                } else {
                    run::<MODE, NIBBLES>(m, xs, blocks, out, n)
                }
            } else if packed {
                run::<MODE, SIX>(m, xs, blocks, out, n)
            } else if signed {
                run_signed::<MODE, BYTES>(m, xs, blocks, out, n)
            } else {
                run::<MODE, BYTES>(m, xs, blocks, out, n)
            }
        }
    }

    impl IntMatrix {
        #[target_feature(enable = "avx2")]
        pub(super) unsafe fn run_avx2(
            &self,
            xs: &[&IntInput],
            blocks: Range<usize>,
            out: &mut [f32],
            n: usize,
        ) {
            // SAFETY: see the caller.
            unsafe { run_as::<0>(self, xs, blocks, out, n) }
        }

        #[target_feature(enable = "avx2,avxvnni")]
        pub(super) unsafe fn run_vnni(
            &self,
            xs: &[&IntInput],
            blocks: Range<usize>,
            out: &mut [f32],
            n: usize,
        ) {
            // SAFETY: see the caller.
            unsafe { run_as::<1>(self, xs, blocks, out, n) }
        }

        /// The same product with the AVX-512 VNNI instruction on 256-bit vectors, for the CPUs that have it and not AVX-VNNI (AMD Zen 4: the cloud's r7a nodes).
        #[target_feature(enable = "avx2,avx512f,avx512vl,avx512vnni")]
        pub(super) unsafe fn run_vnni512(
            &self,
            xs: &[&IntInput],
            blocks: Range<usize>,
            out: &mut [f32],
            n: usize,
        ) {
            // SAFETY: see the caller.
            unsafe { run_as::<2>(self, xs, blocks, out, n) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 2.0
            })
            .collect()
    }
    fn bf16_words(values: &[f32]) -> Vec<u16> {
        values.iter().map(|v| bf16_round(*v)).collect()
    }

    /// The input of several magnitudes, with whole groups of zero and a few outliers.
    fn input(cols: usize, seed: u64) -> Vec<f32> {
        let mut x = noise(cols, seed);
        for (i, v) in x.iter_mut().enumerate() {
            *v *= [0.01_f32, 1.0, 30.0][(i / GROUP + seed as usize) % 3];
        }
        x[..GROUP].fill(0.0);
        x[cols - 3] = 400.0;
        x
    }

    #[test]
    fn the_avx2_rounding_of_the_input_gives_the_bits_of_the_plain_one() {
        for seed in 0..40_u64 {
            let x = input(96 + 32 * (seed as usize % 4), seed);
            let (mut a, mut b) = (
                IntInput::zeros(x.len()).unwrap(),
                IntInput::zeros(x.len()).unwrap(),
            );
            quantize_plain(&x, &mut a.q, &mut a.scales, &mut a.sums);
            b.set(&x).unwrap();
            assert_eq!(a.q, b.q, "seed {seed}");
            assert_eq!(
                a.scales.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.scales.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(a.sums, b.sums, "seed {seed}");
        }
    }

    /// Groups whose largest value is so small that `127 / max` overflows (below about 3.7e-37) are zero codes with scale 0 in the plain and in the AVX2 rounding, not a -128 in one and a 127 in the other.
    #[test]
    fn a_group_of_tiny_values_rounds_to_zero_in_both_implementations() {
        let mut x = input(128, 5);
        x[32..64].fill(1e-38);
        x[64] = 2e-37;
        x[65..96].fill(0.0);
        x[96..128].fill(-3e-39);
        let (mut a, mut b) = (IntInput::zeros(128).unwrap(), IntInput::zeros(128).unwrap());
        quantize_plain(&x, &mut a.q, &mut a.scales, &mut a.sums);
        b.set(&x).unwrap();
        assert_eq!(a.q, b.q);
        assert_eq!(a.sums, b.sums);
        assert_eq!(
            a.scales.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.scales.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        for g in 1..4 {
            assert!(
                a.q[g * GROUP..(g + 1) * GROUP].iter().all(|&q| q == 0),
                "group {g}"
            );
            assert_eq!(a.scales[g], 0.0, "group {g}");
            assert_eq!(a.sums[g], 0, "group {g}");
        }
        assert!(a.q.iter().all(|&q| q != -128));
    }

    #[test]
    fn weights_that_are_not_finite_are_refused() {
        let mut words = bf16_words(&noise(8 * 64, 9));
        assert!(IntMatrix::from_words(8, 64, &words).is_ok());
        for bad in [0x7fc0_u16, 0x7f80, 0xff80] {
            words[100] = bad;
            assert!(
                matches!(
                    IntMatrix::from_words_bits(8, 64, 6, &words),
                    Err(EngineError::NonFinite(_))
                ),
                "{bad:#06x}"
            );
        }
    }

    #[test]
    fn the_input_is_rounded_within_a_half_step_of_its_group() {
        let x = input(256, 3);
        let q = IntInput::of(&x).unwrap();
        for (i, (a, b)) in x.iter().zip(q.dequantized()).enumerate() {
            let step = q.scales[i / GROUP];
            assert!(
                (a - b).abs() <= 0.5 * step * 1.0001,
                "value {i}: {a} against {b}"
            );
        }
    }

    /// The AVX-512 VNNI kernel (the AMD Zen 4 and Intel server path) gives the bits of the plain loop on every shape the other kernels are tested on, whatever `vnni_mode` chose (a CPU with both VNNIs runs the other one); where the
    /// CPU has no AVX-512 VNNI the test has nothing to run (this laptop has none: the cloud's r7a nodes do).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_avx512_vnni_kernel_gives_the_bits_of_the_plain_loop() {
        let has = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni");
        if !has {
            return;
        }
        assert!(
            vnni512_agrees_with_plain(),
            "the start-up self-check failed"
        );
        for (rows, cols, bits) in [
            (13_usize, 96_usize, 4_u8),
            (116, 2688, 4),
            (116, 2688, 6),
            (64, 256, 7),
            (1, 64, 5),
        ] {
            let weights = bf16_words(&noise(rows * cols, 7 + rows as u64));
            let m = IntMatrix::from_words_bits(rows, cols, bits, &weights).unwrap();
            let inputs: Vec<IntInput> = (0..13)
                .map(|t| IntInput::of(&input(cols, 20 + t)).unwrap())
                .collect();
            for tokens in 1..=13 {
                let xs: Vec<&IntInput> = inputs[..tokens].iter().collect();
                let (mut want, mut got) = (vec![0_f32; tokens * rows], vec![0_f32; tokens * rows]);
                m.project(IntKernel::Plain, &xs, &mut want).unwrap();
                // SAFETY: the features were checked above; the shapes were made to fit.
                unsafe { m.run_vnni512(&xs, 0..m.blocks(), &mut got, rows) };
                assert!(
                    want.iter()
                        .zip(&got)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "rows {rows} cols {cols} bits {bits} tokens {tokens}"
                );
            }
        }
    }

    /// Every number of inputs the vector kernel may take at a time (`set_chunk_override`) gives the bits of the plain loop, for one to seven inputs and the shapes of the other tests; the setting is put back.
    #[test]
    fn every_chunk_gives_the_bits_of_the_plain_loop() {
        for (rows, cols, bits) in [
            (13_usize, 96_usize, 4_u8),
            (116, 2688, 4),
            (116, 2688, 6),
            (64, 256, 7),
        ] {
            let weights = bf16_words(&noise(rows * cols, 11 + rows as u64));
            let m = IntMatrix::from_words_bits(rows, cols, bits, &weights).unwrap();
            let inputs: Vec<IntInput> = (0..13)
                .map(|t| IntInput::of(&input(cols, 40 + t)).unwrap())
                .collect();
            for tokens in [1, 2, 3, 4, 5, 6, 7, 8, 9, 13] {
                let xs: Vec<&IntInput> = inputs[..tokens].iter().collect();
                let mut want = vec![0_f32; tokens * rows];
                m.project(IntKernel::Plain, &xs, &mut want).unwrap();
                for chunk in [None, Some(1), Some(2), Some(3), Some(4)] {
                    set_chunk_override(chunk);
                    for kernel in IntKernel::ALL {
                        if !kernel.available() {
                            continue;
                        }
                        let mut got = vec![0_f32; tokens * rows];
                        m.project(kernel, &xs, &mut got).unwrap();
                        assert!(
                            want.iter()
                                .zip(&got)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{} chunk {chunk:?} rows {rows} cols {cols} bits {bits} tokens {tokens}",
                            kernel.name()
                        );
                    }
                }
            }
        }
        set_chunk_override(None);
    }

    /// A 6-bit matrix read with its codes packed (`pack`, `set_packed`) gives the bits of the byte codes, with every kernel and any number of inputs; other widths are not packed.
    #[test]
    fn the_packed_six_bit_codes_give_the_bits_of_the_byte_codes() {
        for (rows, cols) in [(1_usize, 32_usize), (13, 96), (116, 2688), (64, 256)] {
            let weights = bf16_words(&noise(rows * cols, 91 + rows as u64));
            let mut m = IntMatrix::from_words_bits(rows, cols, 6, &weights).unwrap();
            let bytes = m.bytes();
            assert!(m.pack() && m.pack() && m.bytes() == bytes);
            let inputs: Vec<IntInput> = (0..7)
                .map(|t| IntInput::of(&input(cols, 40 + t)).unwrap())
                .collect();
            for tokens in 1..=7 {
                let xs: Vec<&IntInput> = inputs[..tokens].iter().collect();
                let mut want = vec![0_f32; tokens * rows];
                m.project(IntKernel::Plain, &xs, &mut want).unwrap();
                for kernel in IntKernel::ALL {
                    if !kernel.available() {
                        continue;
                    }
                    set_packed(true);
                    let mut got = vec![0_f32; tokens * rows];
                    m.project(kernel, &xs, &mut got).unwrap();
                    set_packed(false);
                    assert!(
                        want.iter()
                            .zip(&got)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{} rows {rows} cols {cols} tokens {tokens}",
                        kernel.name()
                    );
                }
            }
        }
        for bits in [4, 5, 7] {
            assert!(
                !IntMatrix::from_words_bits(8, 32, bits, &bf16_words(&noise(256, 3)))
                    .unwrap()
                    .pack()
            );
        }
    }

    #[test]
    fn every_kernel_gives_the_bits_of_the_plain_loop() {
        for (rows, cols, bits) in [
            (8_usize, 32_usize, 4_u8),
            (13, 96, 4),
            (116, 2688, 4),
            (64, 256, 4),
            (1, 64, 4),
            (13, 96, 5),
            (116, 2688, 6),
            (64, 256, 7),
            (1, 64, 7),
        ] {
            let weights = bf16_words(&noise(rows * cols, 7 + rows as u64));
            let m = IntMatrix::from_words_bits(rows, cols, bits, &weights).unwrap();
            assert_eq!(m.bits(), bits);
            let inputs: Vec<IntInput> = (0..13)
                .map(|t| IntInput::of(&input(cols, 20 + t)).unwrap())
                .collect();
            for tokens in 1..=13 {
                let xs: Vec<&IntInput> = inputs[..tokens].iter().collect();
                let mut want = vec![0_f32; tokens * rows];
                m.project(IntKernel::Plain, &xs, &mut want).unwrap();
                for (kernel, signed) in IntKernel::ALL
                    .into_iter()
                    .flat_map(|k| [(k, true), (k, false)])
                {
                    if !kernel.available() {
                        continue;
                    }
                    set_signed(signed);
                    let mut got = vec![0_f32; tokens * rows];
                    m.project(kernel, &xs, &mut got).unwrap();
                    set_signed(true);
                    assert!(
                        want.iter()
                            .zip(&got)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{} signed {signed} rows {rows} cols {cols} bits {bits} tokens {tokens}",
                        kernel.name()
                    );
                }
            }
        }
    }

    #[test]
    fn a_row_alone_and_a_range_of_blocks_give_the_bits_of_the_whole_product() {
        let (rows, cols) = (116, 2688);
        let m = IntMatrix::from_words(rows, cols, &bf16_words(&noise(rows * cols, 5))).unwrap();
        let inputs: Vec<IntInput> = (0..5)
            .map(|t| IntInput::of(&input(cols, 40 + t)).unwrap())
            .collect();
        let xs: Vec<&IntInput> = inputs.iter().collect();
        let kernel = IntKernel::best();
        let mut whole = vec![0_f32; 5 * rows];
        m.project(kernel, &xs, &mut whole).unwrap();
        for t in 0..5 {
            let mut alone = vec![0_f32; rows];
            m.project(kernel, &xs[t..t + 1], &mut alone).unwrap();
            assert!(
                alone
                    .iter()
                    .zip(&whole[t * rows..])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        // blocks 3..9 (rows 24..72) and the last block (rows 112..116)
        for blocks in [3..9_usize, 14..15] {
            let n = (blocks.end * LANES).min(rows) - blocks.start * LANES;
            let mut part = vec![0_f32; 5 * n];
            m.project_blocks(kernel, &xs, blocks.clone(), &mut part)
                .unwrap();
            for t in 0..5 {
                let from = t * rows + blocks.start * LANES;
                assert!(
                    part[t * n..(t + 1) * n]
                        .iter()
                        .zip(&whole[from..from + n])
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
    }

    #[test]
    fn the_pooled_product_gives_the_bits_of_the_single_thread_one() {
        for (rows, cols) in [(116_usize, 2688_usize), (1000, 160), (41, 64)] {
            let m = Arc::new(
                IntMatrix::from_words(rows, cols, &bf16_words(&noise(rows * cols, 31))).unwrap(),
            );
            for tokens in [1_usize, 3, 6] {
                let inputs: Vec<IntInput> = (0..tokens)
                    .map(|t| IntInput::of(&input(cols, 60 + t as u64)).unwrap())
                    .collect();
                let refs: Vec<&IntInput> = inputs.iter().collect();
                let mut want = vec![0_f32; tokens * rows];
                m.project(IntKernel::Plain, &refs, &mut want).unwrap();
                let shared = Arc::new(inputs.clone());
                for threads in [1_usize, 2, 3, 4, 8] {
                    let got = m
                        .project_pooled(IntKernel::best(), &shared, threads)
                        .unwrap();
                    assert!(
                        want.iter()
                            .zip(&got)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "rows {rows} tokens {tokens} threads {threads}"
                    );
                }
            }
        }
        let m = Arc::new(IntMatrix::from_words(8, 64, &bf16_words(&noise(8 * 64, 3))).unwrap());
        assert!(
            m.project_pooled(
                IntKernel::best(),
                &Arc::new(vec![IntInput::zeros(96).unwrap()]),
                2
            )
            .is_err()
        );
    }

    #[test]
    fn the_product_is_the_float_product_of_the_quantized_weights_and_input() {
        let (rows, cols) = (40, 512);
        let m = IntMatrix::from_words(rows, cols, &bf16_words(&noise(rows * cols, 11))).unwrap();
        let x = input(cols, 9);
        let q = IntInput::of(&x).unwrap();
        let mut got = vec![0_f32; rows];
        m.project(IntKernel::best(), &[&q], &mut got).unwrap();
        let (w, xq) = (m.dequantized(), q.dequantized());
        for r in 0..rows {
            let exact: f64 = (0..cols)
                .map(|c| f64::from(w[r * cols + c]) * f64::from(xq[c]))
                .sum();
            let scale: f64 = (0..cols)
                .map(|c| f64::from(w[r * cols + c] * xq[c]).abs())
                .sum();
            assert!(
                (exact - f64::from(got[r])).abs() <= 1e-5 * scale + 1e-6,
                "row {r}: {exact} against {}",
                got[r]
            );
        }
    }

    #[test]
    fn the_codes_are_those_of_the_plain_four_bit_fit_and_the_matrix_is_a_fraction_of_the_bf16_one()
    {
        let (rows, cols) = (116, 2688);
        let values: Vec<f32> = noise(rows * cols, 13).iter().map(|v| v * 0.1).collect();
        let words = bf16_words(&values);
        let m = IntMatrix::from_words(rows, cols, &words).unwrap();
        // a weight is read back within half a level of its group (the level is 2 * scale)
        let back = m.dequantized();
        for g in (0..rows * cols / GROUP).step_by(97) {
            let group = &words[g * GROUP..(g + 1) * GROUP];
            let max = group.iter().fold(0_f32, |a, &w| a.max(widen(w).abs()));
            for i in 0..GROUP {
                assert!((widen(group[i]) - back[g * GROUP + i]).abs() <= max / 16.0 * 1.1 + 1e-7);
            }
        }
        assert!(
            m.bytes() * 3 < rows * cols * 2,
            "{} bytes against {}",
            m.bytes(),
            rows * cols * 2
        );
        assert!(IntMatrix::from_words(0, 32, &[]).is_err());
        assert!(IntMatrix::from_words(2, 40, &[0; 80]).is_err());
        assert!(IntInput::of(&[0.0; 40]).is_err());
        assert!(IntInput::of(&[f32::NAN; 32]).is_err());
    }

    /// The weights are those the engine's own 4 and 5-bit copies stand for: the same quantizer, so the quality measured for those copies is this matrix's.
    #[cfg(feature = "bf16-cpu")]
    #[test]
    fn the_matrix_stands_for_the_weights_of_the_engines_low_bit_copies() {
        use crate::bf16::select::{LowBitFit, LowBitMatrix};
        let (rows, cols) = (37, 224);
        let words = bf16_words(
            &noise(rows * cols, 17)
                .iter()
                .map(|v| v * 0.2)
                .collect::<Vec<_>>(),
        );
        for bits in [4_u8, 5] {
            let ours = IntMatrix::from_words_bits(rows, cols, bits, &words)
                .unwrap()
                .dequantized();
            let theirs = LowBitMatrix::from_words(bits, LowBitFit::Largest, rows, cols, &words)
                .unwrap()
                .dequantized();
            assert!(
                ours.iter()
                    .zip(&theirs)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{bits} bits"
            );
        }
    }

    /// More bits, less error: the relative error of the weights falls by about half a bit's worth at each step, and a byte-coded matrix holds twice the 4-bit bytes.
    #[test]
    fn more_bits_give_a_closer_matrix_and_take_more_bytes() {
        let (rows, cols) = (40, 256);
        let words = bf16_words(&noise(rows * cols, 19));
        let reference: Vec<f32> = words.iter().map(|&w| widen(w)).collect();
        let mut last = f64::MAX;
        let mut last_bytes = 0;
        for bits in 4..=7_u8 {
            let m = IntMatrix::from_words_bits(rows, cols, bits, &words).unwrap();
            let back = m.dequantized();
            let err: f64 = reference
                .iter()
                .zip(&back)
                .map(|(a, b)| f64::from(a - b).powi(2))
                .sum();
            assert!(err < last, "{bits} bits: {err} against {last}");
            assert!(m.bytes() >= last_bytes);
            last = err;
            last_bytes = m.bytes();
        }
        assert!(IntMatrix::from_words_bits(rows, cols, 3, &words).is_err());
        assert!(IntMatrix::from_words_bits(rows, cols, 8, &words).is_err());
    }
}
