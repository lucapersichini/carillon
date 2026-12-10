//! Laboratory bench of the quantizers of a low-bit expert (ADR 0097, third test): for each setting (`4`, `4:sq`, `3/4:sq`, ...) the time to build the copy
//! of one expert of the real shape (2,048 wide, 1,024 inner), its bytes, and how far its output is from the dense expert's, on authored weights: Gaussian ones
//! and heavy-tailed ones (a Laplace spread and one weight in 64 four times larger). The error is the relative RMS over several random inputs. Authored weights say
//! how the quantizers compare in the weights' own error, not what the real model loses: that is the campaign. No network, no change to the product.
//!
//! `quantizer-bench [--settings 4,4:sq,3,3:sq,5:sq,3/4:sq,4/3:sq] [--inputs 6] [--smoke]`
use mesh_engine::bf16::{
    Bf16GatedExpert, Bf16Kernel, Bf16Tensor,
    select::{LowBitExpert, LowBitSetting},
};
use serde_json::{Value, json};
use std::{sync::Arc, time::Instant};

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

fn weights(kind: &str, rows: usize, cols: usize, seed: u64) -> Vec<u16> {
    let mut rng = Rng(seed);
    (0..rows * cols)
        .map(|_| {
            to_bf16(match kind {
                "gaussian" => 0.02 * rng.normal() as f32,
                _ => {
                    let magnitude = -rng.unit().ln() * 0.014;
                    let sign = if rng.next() & 1 == 0 { 1. } else { -1. };
                    let outlier = if rng.next().is_multiple_of(64) {
                        4.
                    } else {
                        1.
                    };
                    (sign * magnitude * outlier) as f32
                }
            })
        })
        .collect()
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

fn usage() -> ! {
    eprintln!("usage: quantizer-bench [--settings 4,4:sq,3/4:sq] [--inputs N] [--smoke]");
    std::process::exit(2)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut settings, mut inputs, mut smoke) = (
        "4,4:sq,3,3:sq,5,5:sq,3/4:sq,4/3:sq".to_string(),
        6usize,
        false,
    );
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--smoke" => smoke = true,
            "--settings" => settings = args.next().unwrap_or_else(|| usage()),
            "--inputs" => {
                inputs = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| usage())
            }
            _ => usage(),
        }
    }
    let settings: Vec<LowBitSetting> = settings
        .split(',')
        .map(|t| LowBitSetting::parse(t).unwrap_or_else(|e| panic!("{t}: {e}")))
        .collect();
    let (hidden, inner) = if smoke { (256, 128) } else { (2048, 1024) };
    let mut rng = Rng(7);
    let xs: Vec<Vec<f32>> = (0..inputs)
        .map(|_| (0..hidden).map(|_| rng.normal() as f32).collect())
        .collect();
    let mut kinds = Vec::new();
    for kind in ["gaussian", "tailed"] {
        let (g, u, d) = (
            weights(kind, inner, hidden, 11),
            weights(kind, inner, hidden, 12),
            weights(kind, hidden, inner, 13),
        );
        let tensor = |rows, cols, w: &Vec<u16>| {
            Bf16Tensor::new(rows, cols, w.clone(), usize::MAX).expect("tensor")
        };
        let dense = Bf16GatedExpert::new(
            tensor(inner, hidden, &g),
            tensor(inner, hidden, &u),
            tensor(hidden, inner, &d),
            usize::MAX,
        )
        .expect("expert");
        let want: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| {
                dense
                    .execute_tokens_threads(x, 1, usize::MAX, Bf16Kernel::Auto, 1)
                    .expect("dense")
            })
            .collect();
        let mut rows = Vec::new();
        for &setting in &settings {
            let start = Instant::now();
            let expert = Arc::new(
                LowBitExpert::from_words_with(setting, hidden, inner, &g, &u, &d).expect("copy"),
            );
            let build_ms = start.elapsed().as_secs_f64() * 1000.;
            let error: f64 = xs
                .iter()
                .zip(&want)
                .map(|(x, w)| {
                    relative_rms(
                        &expert.execute_threads(x, Bf16Kernel::Auto, 1).expect("run"),
                        w,
                    )
                })
                .sum::<f64>()
                / inputs as f64;
            eprintln!(
                "{kind:>8} {:>7}: error {error:.4}  {:.2} bits a weight  build {build_ms:.0} ms",
                setting.text(),
                expert.bits_per_weight()
            );
            rows.push(json!({"setting":setting.text(),"relative_rms_error":error,
                "bits_per_weight":expert.bits_per_weight(),"bytes":expert.bytes(),"build_ms":build_ms}));
        }
        kinds.push(json!({"weights":kind,"settings":rows}));
    }
    let out: Value = json!({"schema":"mesh-quantizer-bench-v1","hidden":hidden,"inner":inner,"inputs":inputs,
        "cpus":std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),"kinds":kinds});
    println!("{}", serde_json::to_string_pretty(&out).expect("json"));
}
