//! Laboratory bench of a whole expert at 2 to 4 bits a weight against the plain and the split12 BF16 layouts (ADR 0097): the time of one call with one token, from a
//! bank of experts that fits no cache and from a bank of one, with 1, 2 and 4 threads, the rounds interleaved so that a drift of the machine reaches every method alike.
//! Authored Gaussian weights of the real shape (2,048 wide, 1,024 inner). It also checks that a low-bit expert gives the same bits for every thread count, that the SIMD
//! kernel is close to the scalar reference, and how far each low-bit output is from the dense one. No network, no change to the product.
//!
//! `lowbit-bench [--smoke] [--threads 1,2,4] [--rounds N] [--banks 1,16] [--bits 2,3,4]`
use mesh_engine::bf16::{
    Bf16GatedExpert, Bf16Kernel, Bf16Tensor, ResidentLayout, select::LowBitExpert,
};
use serde_json::{Value, json};
use std::{hint::black_box, sync::Arc, time::Instant};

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

/// Normal weights of standard deviation 0.02, the scale of the trained experts.
fn gaussian(rows: usize, cols: usize, seed: u64) -> Vec<u16> {
    let mut rng = Rng(seed);
    (0..rows * cols)
        .map(|_| to_bf16((0.02 * rng.normal()) as f32))
        .collect()
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.
}

fn relative_rms(got: &[f32], want: &[f32]) -> f64 {
    let num: f64 = got
        .iter()
        .zip(want)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum();
    let den: f64 = want.iter().map(|b| f64::from(*b).powi(2)).sum();
    (num / den).sqrt()
}

/// One expert in every form, from the same words: gate and up are `inner x hidden`, down is `hidden x inner`.
struct Forms {
    plain: Bf16GatedExpert,
    split: Bf16GatedExpert,
    low: Vec<(u8, Arc<LowBitExpert>)>,
    bytes: Vec<(String, usize)>,
}

fn forms(seed: u64, hidden: usize, inner: usize, bits: &[u8]) -> Forms {
    let (g, u, d) = (
        gaussian(inner, hidden, seed),
        gaussian(inner, hidden, seed + 1),
        gaussian(hidden, inner, seed + 2),
    );
    let mut bytes = Vec::new();
    let mut build = |layout: ResidentLayout, name: &str| -> Bf16GatedExpert {
        let t = |rows, cols, words: &Vec<u16>| {
            Bf16Tensor::new_with_layout(rows, cols, words.clone(), usize::MAX, layout)
                .expect("tensor")
        };
        let (gate, up, down) = (
            t(inner, hidden, &g),
            t(inner, hidden, &u),
            t(hidden, inner, &d),
        );
        bytes.push((
            name.to_string(),
            gate.resident_bytes() + up.resident_bytes() + down.resident_bytes(),
        ));
        Bf16GatedExpert::new(gate, up, down, usize::MAX).expect("expert")
    };
    let plain = build(ResidentLayout::Plain, "plain");
    let split = build(ResidentLayout::Split12, "split12");
    let low: Vec<(u8, Arc<LowBitExpert>)> = bits
        .iter()
        .map(|&b| {
            (
                b,
                Arc::new(LowBitExpert::from_words(b, hidden, inner, &g, &u, &d).expect("low-bit")),
            )
        })
        .collect();
    for (b, e) in &low {
        bytes.push((format!("lowbit{b}"), e.bytes()));
    }
    Forms {
        plain,
        split,
        low,
        bytes,
    }
}

fn bench(rounds: usize, threads: &[usize], bank_len: usize, bits: &[u8]) -> Value {
    let (hidden, inner) = (2048usize, 1024usize);
    let bank: Vec<Forms> = (0..bank_len)
        .map(|i| forms(42 + 17 * i as u64, hidden, inner, bits))
        .collect();
    let x: Vec<f32> = (0..hidden)
        .map(|j| ((j * 17 + 3) % 101) as f32 / 101. - 0.5)
        .collect();
    let mut names = vec!["plain".to_string(), "split12".to_string()];
    names.extend(bits.iter().map(|b| format!("lowbit{b}")));
    // One pass over the bank, every expert called once: milliseconds a call.
    let pass = |method: usize, t: usize| -> f64 {
        let start = Instant::now();
        for f in &bank {
            match method {
                0 => black_box(
                    f.plain
                        .execute_tokens_threads(&x, 1, usize::MAX, Bf16Kernel::Auto, t)
                        .expect("plain"),
                ),
                1 => black_box(
                    f.split
                        .execute_tokens_threads(&x, 1, usize::MAX, Bf16Kernel::Auto, t)
                        .expect("split"),
                ),
                m => black_box(
                    f.low[m - 2]
                        .1
                        .execute_threads(&x, Bf16Kernel::Auto, t)
                        .expect("low-bit"),
                ),
            };
        }
        start.elapsed().as_secs_f64() * 1000. / bank_len as f64
    };
    // Exactness and error, on the first three experts of the bank.
    let mut checks = Vec::new();
    for f in bank.iter().take(3) {
        let dense = f
            .plain
            .execute_tokens_threads(&x, 1, usize::MAX, Bf16Kernel::Auto, 1)
            .expect("dense");
        for (b, e) in &f.low {
            let one = e.execute_threads(&x, Bf16Kernel::Auto, 1).expect("one");
            let same_for_threads = [2usize, 4].iter().all(|&t| {
                let many = e.execute_threads(&x, Bf16Kernel::Auto, t).expect("many");
                one.iter()
                    .zip(&many)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            });
            let reference = e.execute_reference(&x).expect("reference");
            checks.push(
                json!({"bits":b,"same_bits_for_1_2_4_threads":same_for_threads,
                "kernel_against_reference_relative_rms":relative_rms(&one, &reference),
                "error_against_dense_relative_rms":relative_rms(&one, &dense)}),
            );
        }
    }
    let mut results = Vec::new();
    for &t in threads {
        for m in 0..names.len() {
            black_box(pass(m, t));
        }
        let mut times: Vec<Vec<f64>> = vec![Vec::new(); names.len()];
        for round in 0..rounds {
            let order: Vec<usize> = (0..names.len())
                .map(|i| (i + round) % names.len())
                .collect();
            for &m in order.iter().chain(order.iter().rev()) {
                times[m].push(pass(m, t));
            }
        }
        let medians: Vec<f64> = times.iter_mut().map(|v| median(v)).collect();
        let line: Vec<String> = names
            .iter()
            .zip(&medians)
            .map(|(n, ms)| format!("{n} {ms:.3}"))
            .collect();
        eprintln!(
            "bank {bank_len:>2} threads {t}: {} ms/call",
            line.join("  ")
        );
        results.push(json!({"threads":t,"methods":names.iter().zip(&medians).zip(&times).map(|((n, ms), v)| json!({
            "method":n,"median_ms_per_call":ms,
            "min_ms":v.iter().copied().fold(f64::INFINITY, f64::min),
            "max_ms":v.iter().copied().fold(0., f64::max),
            "time_against_split12":ms / medians[1]})).collect::<Vec<_>>()}));
    }
    let bytes: Vec<Value> = bank[0]
        .bytes
        .iter()
        .map(|(n, b)| json!({"method":n,"bytes_per_expert":b,"bits_per_weight":8. * *b as f64 / (3 * hidden * inner) as f64}))
        .collect();
    json!({"experts_in_bank":bank_len,"hidden":hidden,"inner":inner,"bytes":bytes,"checks":checks,"results":results})
}

fn usage() -> ! {
    eprintln!(
        "usage: lowbit-bench [--smoke] [--threads 1,2,4] [--rounds N] [--banks 1,16] [--bits 2,3,4]"
    );
    std::process::exit(2)
}

fn list<T: std::str::FromStr>(text: Option<String>) -> Vec<T> {
    text.unwrap_or_else(|| usage())
        .split(',')
        .map(|v| v.parse().unwrap_or_else(|_| usage()))
        .collect()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut threads, mut banks, mut bits, mut rounds, mut smoke) = (
        vec![1usize, 2, 4],
        vec![16usize, 1],
        vec![2u8, 3, 4],
        6usize,
        false,
    );
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--smoke" => smoke = true,
            "--threads" => threads = list(args.next()),
            "--banks" => banks = list(args.next()),
            "--bits" => bits = list(args.next()),
            "--rounds" => {
                rounds = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage())
            }
            _ => usage(),
        }
    }
    if smoke {
        rounds = 1;
        banks = vec![2];
        threads = vec![1, 4];
    }
    let host = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|t| {
            t.lines()
                .find(|l| l.starts_with("model name"))
                .map(str::to_string)
        })
        .unwrap_or_default();
    let cases: Vec<Value> = banks
        .iter()
        .map(|&bank| bench(rounds, &threads, bank, &bits))
        .collect();
    let out = json!({"schema":"mesh-lowbit-expert-v1","rounds":rounds,"cpu":host,"cpus":std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),"cases":cases});
    println!("{}", serde_json::to_string_pretty(&out).expect("json"));
}
