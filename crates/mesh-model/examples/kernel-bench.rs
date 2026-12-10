//! Laboratory bench of the kernels and wakes of a low-bit expert (ADR 0097, fourth test): the time of one call with one token of a whole expert of the real shape (2,048 wide,
//! 1,024 inner, authored weights) from a bank of experts that fits no cache and from a bank of one, with 1, 2 and 4 threads, at the setting given (`4/5` by default: gate and up at
//! 4 bits, down at 5), for every plan: the kernel (`one-row`, the kernel of PERF-140 to 142; `rows2`; `vnni2`; `avx512`, where the CPU has them) and the helpers woken once or twice.
//! The split12 layout is timed with them as the reference. The rounds are interleaved so that a drift of the machine reaches every method alike. It also checks that every plan gives the
//! same bits as the first, for every thread count, and that the SIMD output is close to the scalar reference. No network, no change to the product.
//!
//! `kernel-bench [--smoke] [--setting 4/5] [--threads 1,2,4] [--rounds N] [--banks 16,1]`
use mesh_engine::bf16::{
    Bf16GatedExpert, Bf16Kernel, Bf16Tensor, ResidentLayout,
    select::{LowBitExpert, LowBitKernel, LowBitPlan, LowBitSetting},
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

struct Forms {
    split: Bf16GatedExpert,
    low: Arc<LowBitExpert>,
}

fn forms(seed: u64, hidden: usize, inner: usize, setting: LowBitSetting) -> Forms {
    let (g, u, d) = (
        gaussian(inner, hidden, seed),
        gaussian(inner, hidden, seed + 1),
        gaussian(hidden, inner, seed + 2),
    );
    let t = |rows, cols, words: &Vec<u16>| {
        Bf16Tensor::new_with_layout(
            rows,
            cols,
            words.clone(),
            usize::MAX,
            ResidentLayout::Split12,
        )
        .expect("tensor")
    };
    let split = Bf16GatedExpert::new(
        t(inner, hidden, &g),
        t(inner, hidden, &u),
        t(hidden, inner, &d),
        usize::MAX,
    )
    .expect("expert");
    let low = Arc::new(
        LowBitExpert::from_words_with(setting, hidden, inner, &g, &u, &d).expect("low-bit"),
    );
    Forms { split, low }
}

fn plans() -> Vec<(String, LowBitPlan)> {
    let mut out = Vec::new();
    for kernel in LowBitKernel::ALL {
        if !kernel.available() {
            continue;
        }
        for (one_wake, yielding) in [(false, false), (true, false), (true, true)] {
            let plan = LowBitPlan {
                kernel,
                one_wake,
                yielding,
            };
            out.push((plan.text(), plan));
        }
    }
    out
}

fn bench(rounds: usize, threads: &[usize], bank_len: usize, setting: LowBitSetting) -> Value {
    let (hidden, inner) = (2048usize, 1024usize);
    let bank: Vec<Forms> = (0..bank_len)
        .map(|i| forms(42 + 17 * i as u64, hidden, inner, setting))
        .collect();
    let x: Vec<f32> = (0..hidden)
        .map(|j| ((j * 17 + 3) % 101) as f32 / 101. - 0.5)
        .collect();
    let plans = plans();
    let mut names = vec!["split12".to_string()];
    names.extend(plans.iter().map(|(n, _)| n.clone()));
    let pass = |method: usize, t: usize| -> f64 {
        let start = Instant::now();
        for f in &bank {
            if method == 0 {
                black_box(
                    f.split
                        .execute_tokens_threads(&x, 1, usize::MAX, Bf16Kernel::Auto, t)
                        .expect("split"),
                );
            } else {
                black_box(
                    f.low
                        .execute_with_plan(&x, Bf16Kernel::Auto, t, plans[method - 1].1)
                        .expect("low-bit"),
                );
            }
        }
        start.elapsed().as_secs_f64() * 1000. / bank_len as f64
    };
    // Exactness: every plan, every thread count, the bits of the first plan on one thread; the SIMD output against the scalar reference.
    let mut checks = Vec::new();
    for f in bank.iter().take(3) {
        let first = f
            .low
            .execute_with_plan(&x, Bf16Kernel::Auto, 1, plans[0].1)
            .expect("first");
        let reference = f.low.execute_reference(&x).expect("reference");
        let mut same = true;
        for (_, plan) in &plans {
            for t in [1usize, 2, 3, 4] {
                for _ in 0..20 {
                    let got = f
                        .low
                        .execute_with_plan(&x, Bf16Kernel::Auto, t, *plan)
                        .expect("plan");
                    same &= got
                        .iter()
                        .zip(&first)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                }
            }
        }
        checks.push(json!({"all_plans_and_threads_same_bits_as_first":same,
            "kernel_against_reference_relative_rms":relative_rms(&first, &reference)}));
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
            "time_against_first_plan":ms / medians[1]})).collect::<Vec<_>>()}));
    }
    json!({"experts_in_bank":bank_len,"hidden":hidden,"inner":inner,"setting":setting.text(),
        "bytes_per_expert":bank[0].low.bytes(),"bits_per_weight":bank[0].low.bits_per_weight(),"checks":checks,"results":results})
}

fn usage() -> ! {
    eprintln!(
        "usage: kernel-bench [--smoke] [--setting 4/5] [--threads 1,2,4] [--rounds N] [--banks 16,1]"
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
    let (mut threads, mut banks, mut setting, mut rounds, mut smoke) = (
        vec![1usize, 2, 4],
        vec![16usize, 1],
        "4/5".to_string(),
        6usize,
        false,
    );
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--smoke" => smoke = true,
            "--threads" => threads = list(args.next()),
            "--banks" => banks = list(args.next()),
            "--setting" => setting = args.next().unwrap_or_else(|| usage()),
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
    let setting = LowBitSetting::parse(&setting).unwrap_or_else(|e| panic!("{setting}: {e}"));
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
        .map(|&bank| bench(rounds, &threads, bank, setting))
        .collect();
    let out = json!({"schema":"mesh-lowbit-kernel-v1","rounds":rounds,"cpu":host,
        "kernels_available":LowBitKernel::ALL.iter().filter(|k| k.available()).map(|k| k.name()).collect::<Vec<_>>(),
        "cpus":std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),"cases":cases});
    println!("{}", serde_json::to_string_pretty(&out).expect("json"));
}
