//! Laboratory bench of the engine's resident 12-bit split layout (ADR 0069) against the plain BF16 words:
//! the same `Bf16Tensor::project_range` call on both, from cache and from memory, with one, two and four
//! threads. Authored fixtures by default; `--checkpoint DIR` reads real experts instead. No network, no
//! runtime dispatch, no change to the product.
//!
//! `split12-bench [--smoke] [--checkpoint DIR] [--layer N] [--threads 1,2,4] [--rounds N] [--banks 1,16]`
//! `[--kinds gaussian,gaussian-tail-0.02pct] [--hidden H]` (`--hidden 64` makes an expert of 0.8 MB that
//! stays in the L2 cache). The matrices that do not qualify for the layout (a heavy tail of exponents) are
//! refused by the engine, so the heavy-tail control of PERF-102 is not repeated here.
use mesh_engine::bf16::{Bf16Kernel, Bf16Tensor, ResidentLayout};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    hint::black_box,
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::Barrier,
    time::Instant,
};

const METHODS: [&str; 2] = ["bf16-plain", "split12"];
const ROUNDS: usize = 6;
/// Weights streamed per timing window, so that a window lasts long enough to time and, for the large
/// bank, is far larger than any cache.
const WINDOW_BYTES: usize = 600 * 1024 * 1024;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        (-2. * self.unit().ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }
}

fn to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// Normal weights of standard deviation 0.02 (the scale of the trained experts), in which
/// `tail_per_million` weights per million get a random finite exponent: the rare values that do not
/// fit a 15-entry table.
fn gaussian(rows: usize, cols: usize, seed: u64, tail_per_million: u64) -> Vec<u16> {
    let mut rng = Rng(seed);
    (0..rows * cols)
        .map(|_| {
            let w = to_bf16((0.02 * rng.normal()) as f32);
            if rng.next() % 1_000_000 < tail_per_million {
                let a = rng.next();
                (w & 0x8000) | (((a >> 8) % 255) as u16) << 7 | (a >> 40) as u16 & 0x7f
            } else {
                w
            }
        })
        .collect()
}

/// One matrix in both layouts, built from the same words.
struct Mat {
    rows: usize,
    cols: usize,
    plain: Bf16Tensor,
    split: Bf16Tensor,
}
impl Mat {
    fn new(rows: usize, cols: usize, bits: Vec<u16>) -> Self {
        let budget = usize::MAX;
        let split =
            Bf16Tensor::new_with_layout(rows, cols, bits.clone(), budget, ResidentLayout::Split12)
                .expect("split tensor");
        assert_eq!(
            split.layout(),
            ResidentLayout::Split12,
            "the matrix does not qualify for the split layout"
        );
        assert!(split.bits() == bits, "the split layout lost a word");
        let plain = Bf16Tensor::new_with_layout(rows, cols, bits, budget, ResidentLayout::Plain)
            .expect("plain tensor");
        Self {
            rows,
            cols,
            plain,
            split,
        }
    }
    fn project(&self, method: usize, range: std::ops::Range<usize>, x: &[f32]) -> Vec<f32> {
        let tensor = if method == 0 {
            &self.plain
        } else {
            &self.split
        };
        tensor
            .project_range(x, usize::MAX, Bf16Kernel::Auto, range, 1)
            .expect("projection")
    }
}
/// gate (h x n), up (h x n), down (n x h).
struct Expert([Mat; 3]);

fn inputs(n: usize, h: usize) -> [Vec<f32>; 2] {
    let make = |len: usize, salt: usize| -> Vec<f32> {
        (0..len)
            .map(|j| ((j * 17 + salt * 13 + 3) % 101) as f32 / 101. - 0.5)
            .collect()
    };
    [make(n, 1), make(h, 2)]
}

/// One thread's share of every matrix of the bank, `iters` passes.
fn worker(
    bank: &[Expert],
    method: usize,
    t: usize,
    threads: usize,
    x: &[Vec<f32>; 2],
    iters: usize,
) {
    for _ in 0..iters {
        for expert in bank {
            for (i, m) in expert.0.iter().enumerate() {
                let chunk = m.rows.div_ceil(threads).next_multiple_of(16);
                let (start, end) = ((t * chunk).min(m.rows), ((t + 1) * chunk).min(m.rows));
                if start < end {
                    black_box(m.project(method, start..end, &x[usize::from(i == 2)]));
                }
            }
        }
    }
}

/// Milliseconds per pass over the bank, all threads released together.
fn window(bank: &[Expert], method: usize, threads: usize, x: &[Vec<f32>; 2], iters: usize) -> f64 {
    let barrier = Barrier::new(threads + 1);
    let mut start = Instant::now();
    std::thread::scope(|scope| {
        for t in 0..threads {
            let barrier = &barrier;
            scope.spawn(move || {
                barrier.wait();
                worker(bank, method, t, threads, x, iters);
            });
        }
        barrier.wait();
        start = Instant::now();
    });
    start.elapsed().as_secs_f64() * 1000. / iters as f64
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.
}

/// The two layouts give the same bits on every row of every matrix, whatever the row range.
fn verify(bank: &[Expert], x: &[Vec<f32>; 2]) -> bool {
    let mut ok = true;
    for expert in bank {
        for (i, m) in expert.0.iter().enumerate() {
            let xi = &x[usize::from(i == 2)];
            let want = m.project(0, 0..m.rows, xi);
            let got = m.project(1, 0..m.rows, xi);
            ok &= want
                .iter()
                .zip(&got)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            let (lo, hi) = (m.rows / 3, m.rows - m.rows / 5);
            ok &= m
                .project(1, lo..hi, xi)
                .iter()
                .zip(&want[lo..hi])
                .all(|(a, b)| a.to_bits() == b.to_bits());
        }
    }
    ok
}

fn case(
    kind: &str,
    n: usize,
    h: usize,
    threads: &[usize],
    rounds: usize,
    bank: Vec<Expert>,
) -> Value {
    let bank_len = bank.len();
    let x = inputs(n, h);
    let identical = verify(&bank, &x);
    let weights: usize = bank
        .iter()
        .flat_map(|e| e.0.iter())
        .map(|m| m.rows * m.cols)
        .sum();
    let resident = |split: bool| -> usize {
        bank.iter()
            .flat_map(|e| e.0.iter())
            .map(|m| {
                if split {
                    m.split.resident_bytes()
                } else {
                    m.plain.resident_bytes()
                }
            })
            .sum()
    };
    let per_pass = 2 * weights;
    let iters = (WINDOW_BYTES / per_pass).max(1);
    for method in 0..METHODS.len() {
        black_box(window(&bank, method, 1, &x, 1));
    }
    let mut results = Vec::new();
    for &t in threads {
        let mut windows: Vec<Vec<f64>> = vec![Vec::new(); METHODS.len()];
        for round in 0..rounds {
            let order: Vec<_> = (0..METHODS.len())
                .map(|i| (i + round) % METHODS.len())
                .collect();
            for &method in order.iter().chain(order.iter().rev()) {
                windows[method].push(window(&bank, method, t, &x, iters));
            }
        }
        let medians: Vec<f64> = windows.iter_mut().map(|w| median(w)).collect();
        let methods: Vec<_> = (0..METHODS.len())
            .map(|m| {
                let ms = medians[m];
                json!({"method":METHODS[m],"median_ms_per_pass":ms,
                    "min_ms":windows[m].iter().copied().fold(f64::INFINITY, f64::min),
                    "max_ms":windows[m].iter().copied().fold(0., f64::max),
                    "bf16_equivalent_gb_per_s":per_pass as f64 / ms / 1e6,
                    "time_against_plain":ms / medians[0]})
            })
            .collect();
        eprintln!(
            "{kind:>22} bank {bank_len:>2} threads {t}: plain {:.3} ms  split12 {:.3} ({:+.1}%)",
            medians[0],
            medians[1],
            100. * (medians[1] / medians[0] - 1.)
        );
        results.push(json!({"threads":t,"methods":methods}));
    }
    json!({"kind":kind,"bank":bank_len,"input":n,"hidden":h,"weights":weights,"iterations_per_window":iters,
        "resident_bytes":{"plain":resident(false),"split12":resident(true)},
        "saved_percent":100.*(1.-resident(true) as f64/resident(false) as f64),
        "bit_identical_to_plain":identical,"results":results})
}

fn authored(kind: &str, bank_len: usize, n: usize, h: usize) -> Vec<Expert> {
    let tail = match kind {
        "gaussian" => 0,
        "gaussian-tail-0.02pct" => 220,
        _ => panic!("unknown kind {kind}"),
    };
    (0..bank_len)
        .map(|i| {
            let seed = 42 + 17 * i as u64;
            Expert([
                Mat::new(h, n, gaussian(h, n, seed, tail)),
                Mat::new(h, n, gaussian(h, n, seed + 1, tail)),
                Mat::new(n, h, gaussian(n, h, seed + 2, tail)),
            ])
        })
        .collect()
}

/// Experts `0..bank_len` of `layer` from the safetensors files in `dir`, read in place.
fn checkpoint(dir: &Path, layer: usize, bank_len: usize) -> Vec<Expert> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .expect("checkpoint directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    files.sort();
    let mut found = std::collections::BTreeMap::new();
    for path in &files {
        let mut f = File::open(path).expect("open");
        let mut length = [0u8; 8];
        f.read_exact(&mut length).expect("header length");
        let length = u64::from_le_bytes(length);
        assert!(length <= 64 * 1024 * 1024, "header bound");
        let mut header = vec![0; length as usize];
        f.read_exact(&mut header).expect("header");
        let header: Value = serde_json::from_slice(&header).expect("header json");
        for (name, entry) in header.as_object().expect("header object") {
            if name.starts_with(&format!("model.layers.{layer}.mlp.experts."))
                && entry["dtype"] == "BF16"
            {
                let o = entry["data_offsets"].as_array().unwrap();
                let shape: Vec<usize> = entry["shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|d| d.as_u64().unwrap() as usize)
                    .collect();
                found.insert(
                    name.clone(),
                    (
                        path.clone(),
                        8 + length + o[0].as_u64().unwrap(),
                        8 + length + o[1].as_u64().unwrap(),
                        shape,
                    ),
                );
            }
        }
    }
    let load = |e: usize, part: &str| -> Mat {
        let name = format!("model.layers.{layer}.mlp.experts.{e}.{part}.weight");
        let (path, start, end, shape) = found
            .get(&name)
            .unwrap_or_else(|| panic!("missing {name}"))
            .clone();
        let mut f = File::open(path).expect("open");
        f.seek(SeekFrom::Start(start)).expect("seek");
        let mut bytes = vec![0u8; (end - start) as usize];
        f.read_exact(&mut bytes).expect("tensor bytes");
        let bits = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect();
        Mat::new(shape[0], shape[1], bits)
    };
    (0..bank_len)
        .map(|e| {
            Expert([
                load(e, "gate_proj"),
                load(e, "up_proj"),
                load(e, "down_proj"),
            ])
        })
        .collect()
}

/// What building a tensor costs in each layout: the time to hand over the words (`Plain`) and to derive the split
/// form (`Split12`) for the three matrices of one expert, median of `rounds`.
fn derive(rounds: usize) -> Value {
    let (n, h) = (2048, 1024);
    let words = [
        gaussian(h, n, 1, 220),
        gaussian(h, n, 2, 220),
        gaussian(n, h, 3, 220),
    ];
    let shapes = [(h, n), (h, n), (n, h)];
    let time = |layout: ResidentLayout| -> (f64, f64) {
        let mut ms = Vec::new();
        for round in 0..rounds + 1 {
            let copies: Vec<Vec<u16>> = words.to_vec();
            let start = Instant::now();
            let built: Vec<Bf16Tensor> = copies
                .into_iter()
                .zip(shapes)
                .map(|(bits, (r, c))| {
                    Bf16Tensor::new_with_layout(r, c, bits, usize::MAX, layout).expect("tensor")
                })
                .collect();
            let elapsed = start.elapsed().as_secs_f64() * 1000.;
            assert!(built.iter().all(|t| t.layout() == layout));
            black_box(&built);
            if round > 0 {
                ms.push(elapsed);
            }
        }
        let best = ms.iter().copied().fold(f64::INFINITY, f64::min);
        (median(&mut ms), best)
    };
    let ((plain, plain_best), (split, split_best)) =
        (time(ResidentLayout::Plain), time(ResidentLayout::Split12));
    eprintln!(
        "derive one expert (3 matrices, 6.3M weights): plain {plain:.2} ms, split12 {split:.2} ms, derivation {:.2} ms (best of {rounds}: {:.2} ms)",
        split - plain,
        split_best - plain_best
    );
    json!({"schema":"mesh-split12-derive-v1","rounds":rounds,"weights":words.iter().map(Vec::len).sum::<usize>(),
        "available_parallelism":std::thread::available_parallelism().map_or(0, |n| n.get()),
        "plain_ms":plain,"split12_ms":split,"derivation_ms":split-plain,"derivation_best_ms":split_best-plain_best})
}

/// Experts called with 1, 2, 4 and 8 tokens at once (the sessions of a batch that chose the same expert): the
/// time of one call and of one token, from a bank of experts that does not fit any cache, in each layout.
fn expert_tokens(rounds: usize, threads: usize, bank_len: usize) -> Value {
    use mesh_engine::bf16::Bf16GatedExpert;
    // A bank of 16 experts (150 MB) does not fit any cache; a bank of 1 (`--banks 1`) is read from the cache after the first pass.
    let (n, h) = (2048, 1024);
    let make = |layout: ResidentLayout| -> Vec<Bf16GatedExpert> {
        (0..bank_len)
            .map(|i| {
                let seed = 42 + 17 * i as u64;
                let t = |rows, cols, seed| {
                    Bf16Tensor::new_with_layout(
                        rows,
                        cols,
                        gaussian(rows, cols, seed, 0),
                        usize::MAX,
                        layout,
                    )
                    .expect("tensor")
                };
                Bf16GatedExpert::new(
                    t(h, n, seed),
                    t(h, n, seed + 1),
                    t(n, h, seed + 2),
                    usize::MAX,
                )
                .expect("expert")
            })
            .collect()
    };
    let banks = [
        (ResidentLayout::Plain, make(ResidentLayout::Plain)),
        (ResidentLayout::Split12, make(ResidentLayout::Split12)),
    ];
    let x: Vec<f32> = (0..16 * n)
        .map(|j| ((j * 17 + 3) % 101) as f32 / 101. - 0.5)
        .collect();
    // The split bank under each size of the group of tokens a tile is decoded for (2 is the kernel as it is), the rounds interleaved so that a drift of the
    // machine reaches all of them alike; the plain bank once. Every result is bit-identical for any group (a test of the engine checks it).
    let groups = [2usize, 3, 4];
    let pass = |bank: &Vec<Bf16GatedExpert>, tokens: usize| -> f64 {
        let start = Instant::now();
        for expert in bank {
            black_box(
                expert
                    .execute_tokens_threads(
                        &x[..tokens * n],
                        tokens,
                        usize::MAX,
                        Bf16Kernel::Auto,
                        threads,
                    )
                    .expect("tokens"),
            );
        }
        start.elapsed().as_secs_f64() * 1000. / bank_len as f64
    };
    let mut rows = Vec::new();
    for tokens in [1usize, 2, 4, 8, 12] {
        let mut plain = Vec::new();
        let mut split: Vec<Vec<f64>> = vec![Vec::new(); groups.len()];
        for round in 0..rounds + 1 {
            let p = pass(&banks[0].1, tokens);
            let s: Vec<f64> = groups
                .iter()
                .map(|&g| {
                    mesh_engine::bf16::set_token_group(g);
                    pass(&banks[1].1, tokens)
                })
                .collect();
            if round > 0 {
                plain.push(p);
                for (all, v) in split.iter_mut().zip(s) {
                    all.push(v);
                }
            }
        }
        mesh_engine::bf16::set_token_group(2);
        let plain = median(&mut plain);
        let split: Vec<f64> = split.iter_mut().map(|v| median(v)).collect();
        eprintln!(
            "tokens {tokens:>2} threads {threads}: plain {plain:.3} ms/call | split12 group 2: {:.3} ms/call ({:.3} per token), group 3: {:.3} ({:.3}), group 4: {:.3} ({:.3})",
            split[0],
            split[0] / tokens as f64,
            split[1],
            split[1] / tokens as f64,
            split[2],
            split[2] / tokens as f64
        );
        rows.push(json!({"tokens":tokens,"threads":threads,"plain_ms_per_call":plain,"split12_ms_per_call_by_group":{"2":split[0],"3":split[1],"4":split[2]}}));
    }
    json!({"schema":"mesh-split12-expert-tokens-v2","rounds":rounds,"experts_in_bank":bank_len,"rows":rows})
}

fn usage() -> ! {
    eprintln!(
        "usage: split12-bench [--smoke] [--checkpoint DIR] [--layer N] [--threads 1,2,4] [--rounds N] [--banks 1,16] [--kinds a,b] [--hidden H] | --derive [--rounds N]"
    );
    std::process::exit(2)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut smoke, mut dir, mut layer, mut threads) = (false, None, 8usize, vec![1usize, 2, 4]);
    let (mut rounds_flag, mut banks_flag, mut kinds_flag): (
        Option<usize>,
        Option<Vec<usize>>,
        Option<Vec<String>>,
    ) = (None, None, None);
    let mut hidden_flag: Option<usize> = None;
    let mut derive_only = false;
    let mut tokens_only = false;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--smoke" => smoke = true,
            "--derive" => derive_only = true,
            "--expert-tokens" => tokens_only = true,
            "--checkpoint" => dir = Some(args.next().unwrap_or_else(|| usage())),
            "--layer" => {
                layer = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage())
            }
            "--threads" => {
                threads = args
                    .next()
                    .map(|v| {
                        v.split(',')
                            .map(|n| n.parse().unwrap_or_else(|_| usage()))
                            .collect()
                    })
                    .unwrap_or_else(|| usage());
                if threads.is_empty() || threads.iter().any(|t| !(1..=16).contains(t)) {
                    usage();
                }
            }
            "--rounds" => {
                rounds_flag = Some(
                    args.next()
                        .and_then(|v| v.parse().ok())
                        .filter(|&n| n > 0)
                        .unwrap_or_else(|| usage()),
                )
            }
            "--banks" => {
                banks_flag = Some(
                    args.next()
                        .map(|v| {
                            v.split(',')
                                .map(|n| {
                                    n.parse()
                                        .ok()
                                        .filter(|&n| (1..=32).contains(&n))
                                        .unwrap_or_else(|| usage())
                                })
                                .collect()
                        })
                        .unwrap_or_else(|| usage()),
                );
            }
            "--kinds" => {
                kinds_flag = Some(
                    args.next()
                        .map(|v| v.split(',').map(str::to_string).collect())
                        .unwrap_or_else(|| usage()),
                )
            }
            "--hidden" => {
                hidden_flag = Some(
                    args.next()
                        .and_then(|v| v.parse().ok())
                        .filter(|&h| h > 0 && h % 32 == 0)
                        .unwrap_or_else(|| usage()),
                )
            }
            _ => usage(),
        }
    }
    if tokens_only {
        let threads = threads.first().copied().unwrap_or(1);
        println!(
            "{}",
            serde_json::to_string_pretty(&expert_tokens(
                rounds_flag.unwrap_or(6),
                threads,
                banks_flag
                    .as_deref()
                    .and_then(|b| b.first().copied())
                    .unwrap_or(16)
            ))
            .unwrap()
        );
        return;
    }
    if derive_only {
        println!(
            "{}",
            serde_json::to_string_pretty(&derive(rounds_flag.unwrap_or(15))).unwrap()
        );
        return;
    }
    let started = Instant::now();
    let (n, h) = if smoke {
        (128, 64)
    } else {
        (2048, hidden_flag.unwrap_or(1024))
    };
    let rounds = rounds_flag.unwrap_or(if smoke { 1 } else { ROUNDS });
    let mut cases = Vec::new();
    match &dir {
        Some(dir) => {
            for &bank_len in banks_flag.as_deref().unwrap_or(&[1, 16]) {
                cases.push(case(
                    "checkpoint",
                    2048,
                    1024,
                    &threads,
                    rounds,
                    checkpoint(Path::new(&dir), layer, bank_len),
                ));
            }
        }
        None => {
            let kinds: Vec<String> = kinds_flag.unwrap_or_else(|| {
                ["gaussian", "gaussian-tail-0.02pct"]
                    .iter()
                    .map(|k| k.to_string())
                    .collect()
            });
            for kind in &kinds {
                for &bank_len in
                    banks_flag
                        .as_deref()
                        .unwrap_or(if smoke { &[1] } else { &[1, 16] })
                {
                    cases.push(case(
                        kind,
                        n,
                        h,
                        &threads,
                        rounds,
                        authored(kind, bank_len, n, h),
                    ));
                }
            }
        }
    }
    let identical = cases.iter().all(|c| c["bit_identical_to_plain"] == true);
    let result = json!({"schema":"mesh-split12-bench-v2","smoke":smoke,"checkpoint":dir.is_some(),"layer":layer,
        "os":std::env::consts::OS,"arch":std::env::consts::ARCH,
        "available_parallelism":std::thread::available_parallelism().map_or(0, |n| n.get()),
        "source_sha256":format!("{:x}",Sha256::digest(include_str!("split12-bench.rs").replace("\r\n","\n").as_bytes())),
        "rounds":rounds,"window_bytes":WINDOW_BYTES,"wall_seconds":started.elapsed().as_secs_f64(),
        "bit_identical":identical,"cases":cases});
    println!("{}", serde_json::to_string_pretty(&result).unwrap());
    if !identical {
        std::process::exit(1);
    }
}
