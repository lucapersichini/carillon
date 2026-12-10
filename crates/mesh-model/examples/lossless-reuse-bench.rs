//! Authored-only bounded experiments: lossless storage versus arithmetic reuse.
//! No checkpoint/network input, runtime dispatch changes or new quantization.
use mesh_engine::{
    Tensor,
    gated::{GatedExpert, GatedKernel},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, hint::black_box, time::Instant};
#[path = "stack_support/lossless_simd.rs"]
mod simd;

const METHODS: [&str; 6] = [
    "faer",
    "dense-f32-control",
    "bf16-inline",
    "exponent-packed",
    "column-products",
    "shared-pairs",
];
const ROUNDS: usize = 5;
const ITERS: usize = 4;
const PAYLOAD_LIMIT: usize = 512 * 1024 * 1024;
/// `--dram` keeps 16 large experts co-resident (all representations) so that the weights streamed by one
/// method exceed any cache; the fixed sweep stays under `PAYLOAD_LIMIT`.
const DRAM_PAYLOAD_LIMIT: usize = 6 * 1024 * 1024 * 1024;
fn widen(w: u16) -> f32 {
    f32::from_bits(u32::from(w) << 16)
}

#[derive(Clone)]
struct Matrix {
    rows: usize,
    cols: usize,
    bits: Vec<u16>,
}
impl Matrix {
    fn new(rows: usize, cols: usize, bits: Vec<u16>) -> Self {
        assert!((1..=2048).contains(&rows) && (1..=2048).contains(&cols));
        assert_eq!(rows * cols, bits.len());
        assert!(bits.iter().all(|&w| widen(w).is_finite()));
        Self { rows, cols, bits }
    }
    fn tensor(&self) -> Tensor {
        Tensor::new(
            self.rows,
            self.cols,
            self.bits.iter().map(|&w| widen(w)).collect(),
        )
        .unwrap()
    }
    fn project(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        self.bits
            .chunks_exact(self.cols)
            .map(|w| simd::bf16(w, x).unwrap_or_else(|| dot(x, |j| widen(w[j]))))
            .collect()
    }
    fn concat(a: &Self, b: &Self) -> Self {
        assert_eq!(a.cols, b.cols);
        Self::new(
            a.rows + b.rows,
            a.cols,
            a.bits.iter().chain(&b.bits).copied().collect(),
        )
    }
}

/// Same eight-accumulator reduction for the dense and storage controls.
#[inline]
fn dot(x: &[f32], weight: impl Fn(usize) -> f32) -> f32 {
    let mut a = [0f32; 8];
    for base in (0..x.len()).step_by(8) {
        for lane in 0..8.min(x.len() - base) {
            a[lane] = weight(base + lane).mul_add(x[base + lane], a[lane]);
        }
    }
    a.into_iter().sum()
}

/// 15 exponent symbols + escape; exact sign/fraction bytes are never rounded.
struct Packed {
    rows: usize,
    cols: usize,
    sm: Vec<u8>,
    codes: Vec<u8>,
    dict: [u8; 15],
    offsets: Vec<u32>,
    positions: Vec<u16>,
    escapes: Vec<u8>,
}
impl Packed {
    fn compile(m: &Matrix) -> Self {
        let mut counts = [0usize; 256];
        for &w in &m.bits {
            counts[usize::from((w >> 7) & 255)] += 1;
        }
        let mut exponents: Vec<_> = (0..256).collect();
        exponents.sort_by_key(|&e| (std::cmp::Reverse(counts[e]), e));
        let dict = std::array::from_fn(|i| exponents[i] as u8);
        let mut lookup = [15u8; 256];
        for (i, &e) in dict.iter().enumerate() {
            lookup[usize::from(e)] = i as u8;
        }
        let mut p = Self {
            rows: m.rows,
            cols: m.cols,
            sm: Vec::with_capacity(m.bits.len()),
            codes: vec![0; m.bits.len().div_ceil(2)],
            dict,
            offsets: vec![0],
            positions: Vec::new(),
            escapes: Vec::new(),
        };
        for (i, &w) in m.bits.iter().enumerate() {
            let e = ((w >> 7) & 255) as u8;
            p.sm.push(((w >> 8) & 128) as u8 | (w & 127) as u8);
            let c = lookup[usize::from(e)];
            p.codes[i / 2] |= c << ((i % 2) * 4);
            if c == 15 {
                p.positions.push((i % m.cols) as u16);
                p.escapes.push(e);
            }
            if (i + 1) % m.cols == 0 {
                p.offsets.push(p.escapes.len() as u32);
            }
        }
        p
    }
    fn decode_row(&self, row: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        let start = row * self.cols;
        let mut dict = [0u8; 16];
        dict[..15].copy_from_slice(&self.dict);
        let decoded = if start.is_multiple_of(2) {
            simd::decode(
                &self.sm[start..start + self.cols],
                &self.codes[start / 2..],
                &dict,
                out,
            )
        } else {
            0
        };
        for (j, value) in out.iter_mut().enumerate().skip(decoded) {
            let i = row * self.cols + j;
            let code = (self.codes[i / 2] >> ((i % 2) * 4)) & 15;
            let exp = if code == 15 {
                0
            } else {
                self.dict[usize::from(code)]
            };
            let w = (u16::from(self.sm[i] & 128) << 8)
                | (u16::from(exp) << 7)
                | u16::from(self.sm[i] & 127);
            *value = widen(w);
        }
        for e in self.offsets[row] as usize..self.offsets[row + 1] as usize {
            let j = usize::from(self.positions[e]);
            let sm = self.sm[row * self.cols + j];
            out[j] = widen(
                (u16::from(sm & 128) << 8)
                    | (u16::from(self.escapes[e]) << 7)
                    | u16::from(sm & 127),
            );
        }
    }
    fn project(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        let mut scratch = vec![0.; self.cols];
        (0..self.rows)
            .map(|r| {
                self.decode_row(r, &mut scratch);
                simd::dense(&scratch, x).unwrap_or_else(|| dot(x, |j| scratch[j]))
            })
            .collect()
    }
    fn bytes(&self) -> usize {
        self.sm.len()
            + self.codes.len()
            + 15
            + 4 * self.offsets.len()
            + 2 * self.positions.len()
            + self.escapes.len()
    }
}

enum Codes {
    Byte(Vec<u8>),
    Word(Vec<u16>),
}
trait Code: Copy + Into<usize> {
    /// Safety: every code must index the provided products slice.
    unsafe fn add(codes: &[Self], products: &[f32], out: &mut [f32]) -> usize;
}
impl Code for u8 {
    unsafe fn add(codes: &[Self], p: &[f32], o: &mut [f32]) -> usize {
        // SAFETY: forwarded caller obligation, with unchanged slices.
        unsafe { simd::add_bytes(codes, p, o) }
    }
}
impl Code for u16 {
    unsafe fn add(codes: &[Self], p: &[f32], o: &mut [f32]) -> usize {
        // SAFETY: forwarded caller obligation, with unchanged slices.
        unsafe { simd::add_words(codes, p, o) }
    }
}
impl Codes {
    fn bytes(&self) -> usize {
        match self {
            Self::Byte(v) => v.len(),
            Self::Word(v) => 2 * v.len(),
        }
    }
}

/// Position-scoped dictionaries: W=1 shares products, W=2 shares pair sums.
/// Gate/up can share a plan; down always has a separate input/plan.
struct Plan<const W: usize> {
    rows: usize,
    cols: usize,
    values: Vec<[u16; W]>,
    offsets: Vec<u32>,
    codes: Codes,
    max_unique: usize,
    multiplies: usize,
}
impl<const W: usize> Plan<W> {
    fn compile(m: &Matrix) -> Self {
        assert!(W == 1 || W == 2);
        assert_eq!(m.cols % W, 0);
        let mut values = Vec::new();
        let mut offsets = vec![0];
        let mut codes = Vec::with_capacity(m.bits.len() / W);
        let mut max_unique = 0;
        for j in (0..m.cols).step_by(W) {
            let mut map = HashMap::new();
            for r in 0..m.rows {
                let key: [u16; W] = std::array::from_fn(|k| m.bits[r * m.cols + j + k]);
                let next = map.len() as u16;
                let id = *map.entry(key).or_insert_with(|| {
                    values.push(key);
                    next
                });
                codes.push(id);
            }
            max_unique = max_unique.max(map.len());
            offsets.push(values.len() as u32);
        }
        let multiplies = values
            .iter()
            .map(|v| if W == 2 && v[0] == v[1] { 1 } else { W })
            .sum();
        let codes = if max_unique <= 256 {
            Codes::Byte(codes.into_iter().map(|c| c as u8).collect())
        } else {
            Codes::Word(codes)
        };
        Self {
            rows: m.rows,
            cols: m.cols,
            values,
            offsets,
            codes,
            max_unique,
            multiplies,
        }
    }
    fn project(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        match &self.codes {
            Codes::Byte(c) => self.project_codes(x, c),
            Codes::Word(c) => self.project_codes(x, c),
        }
    }
    fn project_codes<C: Code>(&self, x: &[f32], codes: &[C]) -> Vec<f32> {
        let mut out = vec![0.; self.rows];
        let mut products = vec![0.; self.max_unique];
        for block in 0..self.cols / W {
            let start = self.offsets[block] as usize;
            let end = self.offsets[block + 1] as usize;
            for (i, w) in self.values[start..end].iter().enumerate() {
                products[i] = if W == 1 {
                    widen(w[0]) * x[block]
                } else if w[0] == w[1] {
                    widen(w[0]) * (x[block * 2] + x[block * 2 + 1])
                } else {
                    widen(w[1]).mul_add(x[block * 2 + 1], widen(w[0]) * x[block * 2])
                };
            }
            let block_codes = &codes[block * self.rows..(block + 1) * self.rows];
            // SAFETY: compile constructs each immutable code from this block's
            // dictionary map, whose IDs range from0 to end-start-1. Narrowing
            // to u8 happens only when all dictionaries contain at most256 IDs.
            let done = unsafe { C::add(block_codes, &products[..end - start], &mut out) };
            for (y, &code) in out.iter_mut().zip(block_codes).skip(done) {
                *y += products[code.into()];
            }
        }
        out
    }
    fn bytes(&self) -> usize {
        2 * W * self.values.len() + 4 * self.offsets.len() + self.codes.bytes()
    }
}

fn swiglu(mut gate: Vec<f32>, up: &[f32], down: impl FnOnce(&[f32]) -> Vec<f32>) -> Vec<f32> {
    for (g, &u) in gate.iter_mut().zip(up) {
        let sigmoid = if *g >= 0. {
            1. / (1. + (-*g).exp())
        } else {
            let e = g.exp();
            e / (1. + e)
        };
        *g = (*g * sigmoid) * u;
    }
    down(&gate)
}
struct Model {
    matrices: [Matrix; 3],
    dense: GatedExpert,
    packed: [Packed; 3],
    products: [Plan<1>; 2],
    pairs: [Plan<2>; 2],
    setup: Value,
}
impl Model {
    fn oracle(&self, x: &[f32]) -> Vec<f64> {
        let project = |m: &Matrix, x: &[f64]| {
            m.bits
                .chunks_exact(m.cols)
                .map(|w| {
                    w.iter()
                        .zip(x)
                        .map(|(&w, &x)| f64::from(widen(w)) * x)
                        .sum::<f64>()
                })
                .collect::<Vec<_>>()
        };
        let x: Vec<_> = x.iter().map(|&x| f64::from(x)).collect();
        let mut g = project(&self.matrices[0], &x);
        let up = project(&self.matrices[1], &x);
        for (g, u) in g.iter_mut().zip(up) {
            let sigmoid = if *g >= 0. {
                1. / (1. + (-*g).exp())
            } else {
                let e = g.exp();
                e / (1. + e)
            };
            *g = (*g * sigmoid) * u;
        }
        project(&self.matrices[2], &g)
    }
    fn compile(matrices: [Matrix; 3]) -> Self {
        let clock = Instant::now();
        let dense = GatedExpert::new(
            matrices[0].tensor(),
            matrices[1].tensor(),
            matrices[2].tensor(),
        )
        .unwrap();
        let dense_ms = clock.elapsed().as_secs_f64() * 1000.;
        let clock = Instant::now();
        let packed = matrices.each_ref().map(Packed::compile);
        let packed_ms = clock.elapsed().as_secs_f64() * 1000.;
        let clock = Instant::now();
        let joined = Matrix::concat(&matrices[0], &matrices[1]);
        let join_ms = clock.elapsed().as_secs_f64() * 1000.;
        let clock = Instant::now();
        let products = [Plan::compile(&joined), Plan::compile(&matrices[2])];
        let products_ms = clock.elapsed().as_secs_f64() * 1000.;
        let clock = Instant::now();
        let pairs = [Plan::compile(&joined), Plan::compile(&matrices[2])];
        let pairs_ms = clock.elapsed().as_secs_f64() * 1000.;
        Self {
            matrices,
            dense,
            packed,
            products,
            pairs,
            setup: json!({"dense_f32_init_ms":dense_ms,"exponent_encode_ms":packed_ms,"shared_gate_up_copy_ms":join_ms,
                "column_plan_build_ms":products_ms,"pair_plan_build_ms":pairs_ms}),
        }
    }
    fn execute(&self, method: usize, x: &[f32]) -> Vec<f32> {
        match method {
            0 => self
                .dense
                .execute_with_kernel(x, 1024 * 1024, GatedKernel::Faer)
                .unwrap(),
            1 => {
                let (gate, up, down) = self.dense.matrices();
                let project = |w: &Tensor, x: &[f32]| {
                    w.data()
                        .chunks_exact(w.cols())
                        .map(|r| simd::dense(r, x).unwrap_or_else(|| dot(x, |j| r[j])))
                        .collect()
                };
                swiglu(project(gate, x), &project(up, x), |h| project(down, h))
            }
            2 => swiglu(
                self.matrices[0].project(x),
                &self.matrices[1].project(x),
                |h| self.matrices[2].project(h),
            ),
            3 => swiglu(self.packed[0].project(x), &self.packed[1].project(x), |h| {
                self.packed[2].project(h)
            }),
            4 => self.execute_plan(&self.products, x),
            5 => self.execute_plan(&self.pairs, x),
            _ => unreachable!(),
        }
    }
    fn execute_plan<const W: usize>(&self, plans: &[Plan<W>; 2], x: &[f32]) -> Vec<f32> {
        let mut gu = plans[0].project(x);
        let up = gu.split_off(gu.len() / 2);
        swiglu(gu, &up, |h| plans[1].project(h))
    }
    fn bytes(&self) -> [usize; 6] {
        let bf16 = self
            .matrices
            .iter()
            .map(|m| 2 * m.bits.len())
            .sum::<usize>();
        [
            bf16 * 2,
            bf16 * 2,
            bf16,
            self.packed.iter().map(Packed::bytes).sum(),
            self.products.iter().map(Plan::bytes).sum(),
            self.pairs.iter().map(Plan::bytes).sum(),
        ]
    }
    fn resident_bytes(&self) -> usize {
        let b = self.bytes();
        b[0] + b[2] + b[3] + b[4] + b[5]
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}
fn fixture(rows: usize, cols: usize, kind: &str, seed: u64) -> Matrix {
    let mut rng = Rng(seed);
    let mut bits = Vec::with_capacity(rows * cols);
    if kind == "unique-column" {
        for r in 0..rows {
            for j in 0..cols {
                let k = (r + (seed as usize % 2) * rows + j * 37) % 2048;
                bits.push(
                    ((k & 1) as u16) << 15 | ((115 + k / 256) as u16) << 7 | ((k / 2) % 128) as u16,
                );
            }
        }
        return Matrix::new(rows, cols, bits);
    }
    for _ in 0..rows * cols / 2 {
        let a = rng.next();
        if kind == "shared-pairs" {
            let k = (a % 8) as u16;
            let w = ((k & 1) << 15) | (120 << 7) | (k * 13);
            bits.extend([w, if k.is_multiple_of(2) { w } else { w ^ 0x8000 }]);
        } else {
            for n in [a, rng.next()] {
                let w = if kind == "alphabet-4" {
                    [0x3c80, 0x3d00, 0xbc80, 0xbd00][n as usize % 4]
                } else {
                    let e = if n % 100 == 0 {
                        100 + (n / 100) % 30
                    } else {
                        119 + (n / 100) % 4
                    };
                    (((n >> 32) & 1) as u16) << 15 | (e as u16) << 7 | ((n >> 40) & 127) as u16
                };
                bits.push(w);
            }
        }
    }
    Matrix::new(rows, cols, bits)
}
fn inputs(n: usize) -> Vec<Vec<f32>> {
    (0..4)
        .map(|v| {
            (0..n)
                .map(|j| {
                    [0.25, 0.5, 1., 2.][v] * (((j * 17 + v * 13 + 3) % 101) as f32 / 101. - 0.5)
                })
                .collect()
        })
        .collect()
}
fn compare(a: &[f32], b: &[f32]) -> (f64, f64) {
    compare64(&a.iter().map(|&a| f64::from(a)).collect::<Vec<_>>(), b)
}
fn compare64(a: &[f64], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let (mut abs, mut ratio) = (0f64, 0f64);
    for (&a, &b) in a.iter().zip(b) {
        assert!(a.is_finite() && b.is_finite());
        let error = (a - f64::from(b)).abs();
        abs = abs.max(error);
        ratio = ratio.max(error / (1e-5 + 2e-4 * a.abs()));
    }
    (abs, ratio)
}
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.
}
fn case(n: usize, h: usize, kind: &str, bank: usize, limit: usize) -> Value {
    let setup = Instant::now();
    let mut models = Vec::new();
    for i in 0..bank {
        let seed = 42 + 17 * i as u64;
        models.push(Model::compile([
            fixture(h, n, kind, seed),
            fixture(h, n, kind, seed + 1),
            fixture(n, h, kind, seed + 2),
        ]));
        assert!(models.iter().map(Model::resident_bytes).sum::<usize>() <= limit);
    }
    let setup_ms = setup.elapsed().as_secs_f64() * 1000.;
    let x = inputs(n);
    let mut accuracy = Vec::new();
    for (i, m) in models.iter().enumerate() {
        for (v, x) in x.iter().enumerate() {
            let reference = m
                .dense
                .execute_with_kernel(x, 1024 * 1024, GatedKernel::Reference)
                .unwrap();
            let faer = m.execute(0, x);
            let oracle = m.oracle(x);
            for (method, name) in METHODS.iter().enumerate() {
                let y = m.execute(method, x);
                let (abs, ratio) = compare(&reference, &y);
                let (fa, fr) = compare(&faer, &y);
                let (oa, orr) = compare64(&oracle, &y);
                let exact_control = (method == 2 || method == 3)
                    && y.iter()
                        .zip(m.execute(1, x))
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                accuracy.push(json!({"model":i,"input":v,"method":name,"max_abs":abs,"max_tolerance_ratio":ratio,
                    "faer_max_abs":fa,"faer_max_tolerance_ratio":fr,"f64_max_abs":oa,"f64_max_tolerance_ratio":orr,
                    "storage_matches_dense_control_bits":if method==2 || method==3 {Some(exact_control)} else {None},
                    "pass":ratio<=1. && fr<=1. && orr<=1. && (!(method==2 || method==3) || exact_control)}));
            }
        }
    }
    for m in &models {
        for method in 0..METHODS.len() {
            black_box(m.execute(method, &x[0]));
        }
    }
    let mut windows = Vec::new();
    for round in 0..ROUNDS {
        let order: Vec<_> = (0..METHODS.len())
            .map(|i| (i + round) % METHODS.len())
            .collect();
        for (slot, &method) in order.iter().chain(order.iter().rev()).enumerate() {
            let start = Instant::now();
            for i in 0..ITERS {
                black_box(models[(i + round) % bank].execute(method, &x[(i + round) % 4]));
            }
            windows.push(json!({"round":round,"slot":slot,"method":METHODS[method],"iterations":ITERS,"per_call_ms":start.elapsed().as_secs_f64()*1000./ITERS as f64}));
        }
    }
    let summaries: Vec<_> = METHODS.iter().enumerate().map(|(method,name)| {
        let mut v:Vec<_> = windows.iter().filter(|v|v["method"]==*name).map(|v|v["per_call_ms"].as_f64().unwrap()).collect();
        let time = median(&mut v);
        json!({"method":name,"median_ms":time,"payload_bytes_per_expert":models[0].bytes()[method]})
    }).collect();
    let m = &models[0];
    json!({"input":n,"hidden":h,"kind":kind,"bank":bank,"setup_ms":setup_ms,
        "co_resident_logical_bytes":models.iter().map(Model::resident_bytes).sum::<usize>(),
        "setup_components":models.iter().map(|m|m.setup.clone()).collect::<Vec<_>>(),
        "escape_weights":m.packed.iter().map(|p|p.escapes.len()).sum::<usize>(),
        "coefficients":3*n*h,"products_multiplies":m.products.iter().map(|p|p.multiplies).sum::<usize>(),
        "pairs_multiplies":m.pairs.iter().map(|p|p.multiplies).sum::<usize>(),
        "products_unique_values":m.products.iter().map(|p|p.values.len()).sum::<usize>(),
        "pairs_unique_tuples":m.pairs.iter().map(|p|p.values.len()).sum::<usize>(),
        "accuracy_passed":accuracy.iter().all(|v|v["pass"]==true),"accuracy":accuracy,"summary":summaries,"windows":windows})
}
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(args.is_empty() || args == ["--smoke"] || args == ["--dram"]) {
        eprintln!("usage: lossless-reuse-bench [--smoke | --dram]");
        std::process::exit(2);
    }
    let dram = args == ["--dram"];
    let smoke = args == ["--smoke"];
    let start = Instant::now();
    let mut cases = Vec::new();
    let shapes = if smoke {
        vec![(64, 32)]
    } else {
        vec![(128, 64), (512, 256), (2048, 1024)]
    };
    if dram {
        // Memory-bound regime: sixteen large experts, 200MB of BF16 weights per pass over the bank.
        cases.push(case(2048, 1024, "broad-bf16", 16, DRAM_PAYLOAD_LIMIT));
    } else {
        for (n, h) in shapes {
            for kind in ["alphabet-4", "broad-bf16", "shared-pairs", "unique-column"] {
                cases.push(case(n, h, kind, 1, PAYLOAD_LIMIT));
            }
        }
        if !smoke {
            for kind in ["broad-bf16", "shared-pairs"] {
                cases.push(case(2048, 1024, kind, 4, PAYLOAD_LIMIT));
            }
        }
    }
    let pass = cases.iter().all(|v| v["accuracy_passed"] == true);
    let result = json!({"schema":"mesh-authored-lossless-reuse-v1","seed":42,"smoke":smoke,"dram":dram,"os":std::env::consts::OS,
        "arch":std::env::consts::ARCH,"target_avx2":cfg!(target_feature="avx2"),"target_fma":cfg!(target_feature="fma"),
        "explicit_avx2_fma":simd::available(),
        "source_sha256":format!("{:x}",Sha256::digest(format!("{}\n{}",include_str!("lossless-reuse-bench.rs"),include_str!("stack_support/lossless_simd.rs")).replace("\r\n","\n").as_bytes())),
        "rounds":ROUNDS,"iterations":ITERS,"logical_payload_limit":if dram {DRAM_PAYLOAD_LIMIT} else {PAYLOAD_LIMIT},"wall_seconds":start.elapsed().as_secs_f64(),
        "accuracy_passed":pass,"cases":cases});
    println!("{}", serde_json::to_string_pretty(&result).unwrap());
    if !pass {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn simd_dots_cover_unaligned_slices_and_scalar_tails() {
        for n in [0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 255] {
            let bits: Vec<_> = (0..=n).map(|i| [0x3c80, 0xbd00, 0x3d00][i % 3]).collect();
            let weights: Vec<_> = bits.iter().map(|&w| widen(w)).collect();
            let input: Vec<_> = (0..=n)
                .map(|i| ((i * 13 % 31) as f32 - 15.) / 31.)
                .collect();
            let w = &weights[1..];
            let b = &bits[1..];
            let x = &input[1..];
            let gold = w
                .iter()
                .zip(x)
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum::<f64>();
            if let Some(y) = simd::dense(w, x) {
                assert!(compare64(&[gold], &[y]).1 <= 1.);
            }
            if let Some(y) = simd::bf16(b, x) {
                assert!(compare64(&[gold], &[y]).1 <= 1.);
            }
        }
    }
    #[test]
    fn simd_gathers_cover_both_index_widths_and_tails() {
        for n in [0, 1, 7, 8, 9, 17, 33] {
            let products: Vec<_> = (0..512).map(|i| i as f32 / 8.).collect();
            let bytes: Vec<_> = (0..n).map(|i| ((i * 37 + 255) % 256) as u8).collect();
            let words: Vec<_> = (0..n).map(|i| ((i * 37 + 511) % 512) as u16).collect();
            let mut b = vec![3.; n];
            let mut w = b.clone();
            // SAFETY: test codes are explicitly reduced modulo product length.
            let done = unsafe { simd::add_bytes(&bytes, &products, &mut b) };
            for i in 0..done {
                assert_eq!(b[i], 3. + products[usize::from(bytes[i])]);
            }
            // SAFETY: same construction guarantee for word codes.
            let done = unsafe { simd::add_words(&words, &products, &mut w) };
            for i in 0..done {
                assert_eq!(w[i], 3. + products[usize::from(words[i])]);
            }
        }
    }
    #[test]
    fn codec_roundtrips_every_finite_bf16_pattern_including_signed_zero() {
        let bits: Vec<_> = (0..=u16::MAX).filter(|&b| widen(b).is_finite()).collect();
        assert_eq!(bits.len(), 256 * 255);
        let m = Matrix::new(256, 255, bits);
        let p = Packed::compile(&m);
        let mut row = vec![0.; m.cols];
        for r in 0..m.rows {
            p.decode_row(r, &mut row);
            for (j, &v) in row.iter().enumerate() {
                assert_eq!(v.to_bits(), u32::from(m.bits[r * m.cols + j]) << 16);
            }
        }
        assert!(p.escapes.len() > 0);
    }
    #[test]
    fn dictionaries_preserve_bits_and_position_scope() {
        let m = Matrix::new(
            2,
            4,
            vec![
                0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0xbf80, 0xbf80,
            ],
        );
        assert_eq!(
            Plan::<1>::compile(&m).project(&[1., 2., 100., 200.]),
            [303., -297.]
        );
        assert_eq!(
            Plan::<2>::compile(&m).project(&[1., 2., 100., 200.]),
            [303., -297.]
        );
        fn reconstruct<const W: usize>(m: &Matrix) {
            let p = Plan::<W>::compile(m);
            for b in 0..m.cols / W {
                for r in 0..m.rows {
                    let id = match &p.codes {
                        Codes::Byte(c) => usize::from(c[b * m.rows + r]),
                        Codes::Word(c) => usize::from(c[b * m.rows + r]),
                    };
                    assert_eq!(
                        &p.values[p.offsets[b] as usize + id],
                        &std::array::from_fn(|k| m.bits[r * m.cols + b * W + k])
                    );
                }
            }
        }
        reconstruct::<1>(&m);
        reconstruct::<2>(&m);
        for rows in [256, 512] {
            let m = fixture(rows, 4, "unique-column", 42);
            reconstruct::<1>(&m);
            reconstruct::<2>(&m);
        }
    }
    #[test]
    fn product_cache_is_not_fused_accumulation() {
        let w = black_box(1f32 + 2f32.powi(-7));
        let x = black_box(1f32 - 2f32.powi(-23));
        let product = black_box(w * x);
        let acc = -product;
        assert_eq!(product + acc, 0.);
        assert_eq!(w.mul_add(x, acc), -2f32.powi(-30));
    }
    #[test]
    fn reassociation_does_not_claim_bit_identical_outputs() {
        let m = Matrix::new(1, 2, vec![0x3f80, 0x3f80]);
        let p = Plan::<2>::compile(&m);
        assert_eq!(p.multiplies, 1);
        assert_eq!(p.project(&[3., 7.]), [10.]);
        let m = Matrix::new(1, 4, vec![0x3f80; 4]);
        let x = [1e20, 1., -1e20, 1.];
        assert_eq!(m.project(&x), [1.]);
        assert_eq!(Plan::<2>::compile(&m).project(&x), [0.]);
    }
    #[test]
    fn controls_match_reference_without_threshold_changes() {
        for kind in ["alphabet-4", "broad-bf16", "shared-pairs"] {
            let m = Model::compile([
                fixture(16, 32, kind, 42),
                fixture(16, 32, kind, 43),
                fixture(32, 16, kind, 44),
            ]);
            for x in inputs(32) {
                let gold = m
                    .dense
                    .execute_with_kernel(&x, 1024 * 1024, GatedKernel::Reference)
                    .unwrap();
                for method in 0..METHODS.len() {
                    assert!(compare(&gold, &m.execute(method, &x)).1 <= 1.);
                }
                assert_eq!(
                    m.execute(1, &x)
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    m.execute(3, &x)
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    m.execute(1, &x)
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    m.execute(2, &x)
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
            }
        }
    }
    #[test]
    fn signed_zero_values_are_not_interned_together() {
        let m = Matrix::new(2, 2, vec![0, 0, 0x8000, 0x8000]);
        assert_eq!(Plan::<1>::compile(&m).values.len(), 4);
        assert_eq!(Plan::<2>::compile(&m).values.len(), 2);
    }
    #[test]
    fn unique_column_control_has_no_product_or_pair_reuse() {
        let m = Model::compile([
            fixture(16, 32, "unique-column", 42),
            fixture(16, 32, "unique-column", 43),
            fixture(32, 16, "unique-column", 44),
        ]);
        assert_eq!(
            m.products.iter().map(|p| p.multiplies).sum::<usize>(),
            3 * 16 * 32
        );
        assert_eq!(
            m.pairs.iter().map(|p| p.multiplies).sum::<usize>(),
            3 * 16 * 32
        );
        assert!(matches!(
            Plan::<1>::compile(&fixture(512, 32, "unique-column", 42)).codes,
            Codes::Word(_)
        ));
    }
    #[test]
    #[should_panic]
    fn rejects_nonfinite_weights() {
        Matrix::new(1, 2, vec![0x7f80, 0]);
    }
    #[test]
    #[should_panic]
    fn rejects_oversized_shape() {
        Matrix::new(2049, 1, vec![0; 2049]);
    }
}
