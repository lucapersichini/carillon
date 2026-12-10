//! Laboratory bench of the neuron selection of an expert (ADR 0081, second part): the same experts executed dense and with the
//! selection (a copy of gate and up at a few bits ranks the neurons, only the best are computed), one token per call, an expert
//! picked at random from a bank much larger than the caches so that its weights come from memory. Authored fixtures; the time is
//! what is measured, the numbers a fixture produces say nothing about what the selection costs in the next word. No network, no
//! change to the product.
//!
//! `select-bench [--smoke] [--experts N] [--threads 1,2,4] [--rounds N] [--settings exact,3:55,4:55,3:40]`
use mesh_engine::bf16::{Bf16GatedExpert, Bf16Kernel, Bf16Tensor, ResidentLayout, select};
use serde_json::json;
use std::{hint::black_box, time::Instant};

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
/// Normal weights of standard deviation 0.02, the scale of the trained experts, with a spread that differs from neuron to neuron.
fn weights(rows: usize, cols: usize, seed: u64, per_row: bool) -> Vec<u16> {
    let mut rng = Rng(seed);
    (0..rows * cols)
        .map(|i| {
            let spread = if per_row {
                0.02 * (0.5 + ((i / cols) % 7) as f32 * 0.25)
            } else {
                0.02
            };
            to_bf16(spread * rng.normal() as f32)
        })
        .collect()
}
fn expert(hidden: usize, input: usize, seed: u64) -> Bf16GatedExpert {
    let tensor = |rows, cols, salt, per_row| {
        Bf16Tensor::new_with_layout(
            rows,
            cols,
            weights(rows, cols, seed * 3 + salt, per_row),
            usize::MAX,
            ResidentLayout::Split12,
        )
        .expect("tensor")
    };
    Bf16GatedExpert::new(
        tensor(hidden, input, 1, true),
        tensor(hidden, input, 2, true),
        tensor(input, hidden, 3, false),
        usize::MAX,
    )
    .expect("expert")
}

fn parse_setting(text: &str) -> Option<select::Setting> {
    if text == "exact" {
        return None;
    }
    let (bits, keep) = text.split_once(':').expect("bits:keep");
    Some(
        select::Setting::new(bits.parse().expect("bits"), keep.parse().expect("keep"))
            .expect("setting"),
    )
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name);
    let value = |name: &str| flag(name).and_then(|i| args.get(i + 1)).cloned();
    let smoke = flag("--smoke").is_some();
    let (hidden, input) = if smoke { (256, 512) } else { (1024, 2048) };
    let experts: usize = value("--experts")
        .map(|v| v.parse().expect("experts"))
        .unwrap_or(if smoke { 4 } else { 40 });
    let rounds: usize = value("--rounds")
        .map(|v| v.parse().expect("rounds"))
        .unwrap_or(if smoke { 2 } else { 5 });
    let threads: Vec<usize> = value("--threads")
        .unwrap_or_else(|| "1,2,4".into())
        .split(',')
        .map(|v| v.parse().expect("threads"))
        .collect();
    let settings: Vec<String> = value("--settings")
        .unwrap_or_else(|| "exact,3:55,4:55,3:40".into())
        .split(',')
        .map(str::to_string)
        .collect();
    let calls = if smoke { 50 } else { experts * 20 };
    let mut rng = Rng(0x5eed);
    let xs: Vec<Vec<f32>> = (0..32)
        .map(|_| (0..input).map(|_| rng.normal() as f32).collect())
        .collect();
    let order: Vec<(usize, usize)> = (0..calls)
        .map(|_| {
            (
                (rng.next() % experts as u64) as usize,
                (rng.next() % 32) as usize,
            )
        })
        .collect();
    println!(
        "kernel {} experts {experts} of {hidden}x{input} calls/round {calls} rounds {rounds}",
        Bf16Kernel::Auto.name()
    );
    // Every setting has its own bank of the same experts, all alive together; each round times every setting in turn (the order
    // rotates), so a slow moment of the machine hits all of them and the paired ratio to the dense run of the same round holds.
    let banks: Vec<Vec<Bf16GatedExpert>> = settings
        .iter()
        .map(|name| {
            select::set(parse_setting(name));
            let bank: Vec<Bf16GatedExpert> = (0..experts)
                .map(|i| expert(hidden, input, i as u64))
                .collect();
            select::set(None);
            let extra: usize = bank.iter().map(Bf16GatedExpert::selection_bytes).sum();
            println!(
                "{name}: selection adds {:.1} MB per expert",
                extra as f64 / experts as f64 / 1e6
            );
            bank
        })
        .collect();
    let budget = banks[0][0].workspace_bytes().expect("workspace");
    // (setting index, threads, per round: microseconds per call)
    let mut table: Vec<(usize, usize, Vec<f64>)> = Vec::new();
    for &t in &threads {
        let mut per_setting: Vec<Vec<f64>> = vec![Vec::new(); settings.len()];
        for round in 0..=rounds {
            for k in 0..settings.len() {
                let i = (k + round) % settings.len();
                let start = Instant::now();
                for &(e, x) in &order {
                    black_box(
                        banks[i][e]
                            .execute_threads(&xs[x], budget, Bf16Kernel::Auto, t)
                            .expect("expert"),
                    );
                }
                // The first round only warms the caches and the helper threads.
                if round > 0 {
                    per_setting[i].push(start.elapsed().as_secs_f64() * 1e6 / calls as f64);
                }
            }
        }
        for (i, micros) in per_setting.into_iter().enumerate() {
            table.push((i, t, micros));
        }
    }
    // One more look, with the phases timed, so the timed rounds above are not disturbed by the clock reads.
    for (i, name) in settings
        .iter()
        .enumerate()
        .filter(|(_, n)| n.as_str() != "exact")
    {
        for &t in &threads {
            select::set_profiling(true);
            let before = select::profile();
            for &(e, x) in &order {
                black_box(
                    banks[i][e]
                        .execute_threads(&xs[x], budget, Bf16Kernel::Auto, t)
                        .expect("expert"),
                );
            }
            select::set_profiling(false);
            let after = select::profile();
            let calls = (after.0 - before.0).max(1) as f64;
            let parts: Vec<String> = select::PHASES
                .iter()
                .enumerate()
                .map(|(p, label)| {
                    format!(
                        "{label} {:.1}",
                        (after.1[p] - before.1[p]) as f64 / calls / 1000.
                    )
                })
                .collect();
            println!(
                "phases {name} {t} threads (us, caller's view): {}",
                parts.join(", ")
            );
        }
    }
    println!(
        "\n{:<8} {:>7} {:>10} {:>12} {:>14}",
        "setting", "threads", "us/call", "min..max", "paired vs exact"
    );
    let median = |v: &[f64]| {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        s[s.len() / 2]
    };
    let exact_at = settings.iter().position(|n| n == "exact");
    let mut rows = Vec::new();
    for (i, name) in settings.iter().enumerate() {
        for &t in &threads {
            let micros = &table
                .iter()
                .find(|(k, th, _)| *k == i && *th == t)
                .expect("row")
                .2;
            let ratios: Vec<f64> = match exact_at {
                Some(x) => {
                    let base = &table
                        .iter()
                        .find(|(k, th, _)| *k == x && *th == t)
                        .expect("exact")
                        .2;
                    micros.iter().zip(base).map(|(m, b)| m / b).collect()
                }
                None => Vec::new(),
            };
            let (mid, low, high) = (
                median(micros),
                micros.iter().copied().fold(f64::MAX, f64::min),
                micros.iter().copied().fold(0., f64::max),
            );
            let ratio = if ratios.is_empty() {
                f64::NAN
            } else {
                median(&ratios)
            };
            println!(
                "{name:<8} {t:>7} {mid:>10.1} {:>12} {ratio:>14.3}",
                format!("{low:.0}..{high:.0}")
            );
            rows.push(json!({"setting": name, "threads": t, "us_per_call": mid, "paired_vs_exact": ratio}));
        }
    }
    println!(
        "{}",
        json!({"schema": "mesh-select-bench-v2", "rows": rows})
    );
}
