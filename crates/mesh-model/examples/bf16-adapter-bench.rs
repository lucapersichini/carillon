//! Authored-only adapter validation; retains old serial/f64 disagreements.
use mesh_engine::{
    Tensor,
    bf16::{Bf16GatedExpert, Bf16Kernel, Bf16Tensor},
    gated::{GatedExpert, GatedKernel},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{hint::black_box, time::Instant};
fn widen(w: u16) -> f32 {
    f32::from_bits(u32::from(w) << 16)
}
fn words(rows: usize, cols: usize, mut seed: u64, outliers: bool) -> Vec<u16> {
    (0..rows * cols)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let n = seed;
            let e = if outliers && n.is_multiple_of(100) {
                100 + (n / 100) % 30
            } else {
                119 + (n / 100) % 4
            };
            (((n >> 32) & 1) as u16) << 15 | (e as u16) << 7 | ((n >> 40) & 127) as u16
        })
        .collect()
}
fn input(n: usize, v: usize) -> Vec<f32> {
    (0..n)
        .map(|j| [0.25, 0.5, 1., 2.][v] * (((j * 17 + v * 13 + 3) % 101) as f32 / 101. - 0.5))
        .collect()
}
fn stats(gold: &[f64], y: &[f32]) -> Value {
    assert_eq!(gold.len(), y.len());
    let (mut abs, mut ratio) = (0f64, 0f64);
    for (&g, &v) in gold.iter().zip(y) {
        assert!(g.is_finite() && v.is_finite());
        let e = (g - f64::from(v)).abs();
        abs = abs.max(e);
        ratio = ratio.max(e / (1e-5 + 2e-4 * g.abs()));
    }
    json!({"max_abs":abs,"max_tolerance_ratio":ratio,"pass":ratio<=1.})
}
fn project64(m: &Bf16Tensor, x: &[f64]) -> Vec<f64> {
    m.bits()
        .chunks_exact(m.cols())
        .map(|r| {
            r.iter()
                .zip(x)
                .map(|(&w, &x)| f64::from(widen(w)) * x)
                .sum()
        })
        .collect()
}
fn serial(m: &Bf16Tensor, x: &[f32]) -> Vec<f32> {
    m.bits()
        .chunks_exact(m.cols())
        .map(|r| r.iter().zip(x).fold(0f32, |a, (&w, &x)| a + widen(w) * x))
        .collect()
}
fn activate64(g: &mut [f64], u: &[f64]) {
    for (g, &u) in g.iter_mut().zip(u) {
        let s = if *g >= 0. {
            1. / (1. + (-*g).exp())
        } else {
            let e = g.exp();
            e / (1. + e)
        };
        *g = (*g * s) * u;
    }
}
fn activate32(g: &mut [f32], u: &[f32]) {
    for (g, &u) in g.iter_mut().zip(u) {
        let s = if *g >= 0. {
            1. / (1. + (-*g).exp())
        } else {
            let e = g.exp();
            e / (1. + e)
        };
        *g = (*g * s) * u;
    }
}
fn case(n: usize, h: usize, seed: u64, outliers: bool) -> Value {
    let clock = Instant::now();
    let make = |r, c, s| Bf16Tensor::new(r, c, words(r, c, s, outliers), 64 * 1024 * 1024).unwrap();
    let expert = Bf16GatedExpert::new(
        make(h, n, seed),
        make(h, n, seed + 1),
        make(n, h, seed + 2),
        64 * 1024 * 1024,
    )
    .unwrap();
    let bf16_init = clock.elapsed().as_secs_f64() * 1000.;
    let (g, u, d) = expert.matrices();
    let clock = Instant::now();
    let dense = |m: &Bf16Tensor| {
        Tensor::new(
            m.rows(),
            m.cols(),
            m.bits().iter().map(|&w| widen(w)).collect(),
        )
        .unwrap()
    };
    let reference = GatedExpert::new(dense(g), dense(u), dense(d)).unwrap();
    let f32_init = clock.elapsed().as_secs_f64() * 1000.;
    let budget = expert.workspace_bytes().unwrap();
    let mut accuracy = Vec::new();
    for v in 0..4 {
        let x = input(n, v);
        let x64: Vec<_> = x.iter().map(|&v| f64::from(v)).collect();
        let mut hidden64 = project64(g, &x64);
        activate64(&mut hidden64, &project64(u, &x64));
        let gold = project64(d, &hidden64);
        let auto = expert.execute(&x, budget, Bf16Kernel::Auto).unwrap();
        let portable = expert.execute(&x, budget, Bf16Kernel::Portable).unwrap();
        let faer = reference
            .execute_with_kernel(&x, budget, GatedKernel::Faer)
            .unwrap();
        let legacy = reference.execute(&x, budget).unwrap();
        let bit_equal = auto
            .iter()
            .zip(&portable)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let legacy64: Vec<_> = legacy.iter().map(|&v| f64::from(v)).collect();
        let mut hidden32 = serial(g, &x);
        activate32(&mut hidden32, &serial(u, &x));
        let mut stages = Vec::new();
        for (name, m, same_input) in [
            ("gate", g, x.as_slice()),
            ("up", u, x.as_slice()),
            ("down_shared_serial_hidden", d, hidden32.as_slice()),
        ] {
            let x64: Vec<_> = same_input.iter().map(|&v| f64::from(v)).collect();
            let gold = project64(m, &x64);
            stages.push(json!({"stage":name,"serial_vs_f64":stats(&gold,&serial(m,same_input)),
                "adapter_vs_f64":stats(&gold,&m.project(same_input,budget,Bf16Kernel::Auto).unwrap())}));
        }
        accuracy.push(json!({"input":v,"auto_vs_f64":stats(&gold,&auto),"portable_vs_f64":stats(&gold,&portable),
            "faer_vs_f64":stats(&gold,&faer),"serial_vs_f64":stats(&gold,&legacy),"auto_vs_serial":stats(&legacy64,&auto),
            "auto_portable_bits_equal":bit_equal,"stages":stages}));
    }
    let execute = |method: usize, x: &[f32]| {
        if method == 0 {
            expert.execute(x, budget, Bf16Kernel::Auto).unwrap()
        } else {
            reference
                .execute_with_kernel(x, budget, GatedKernel::Faer)
                .unwrap()
        }
    };
    let xs: Vec<_> = (0..4).map(|v| input(n, v)).collect();
    for m in 0..2 {
        black_box(execute(m, &xs[0]));
    }
    let mut windows = Vec::new();
    for round in 0..5 {
        let order = if round % 2 == 0 {
            [0, 1, 1, 0]
        } else {
            [1, 0, 0, 1]
        };
        for (slot, method) in order.into_iter().enumerate() {
            let start = Instant::now();
            for i in 0..4 {
                black_box(execute(method, &xs[(i + round) % 4]));
            }
            windows.push(json!({"round":round,"slot":slot,"method":if method==0 {"adapter"}else{"faer"},"iterations":4,"per_call_ms":start.elapsed().as_secs_f64()*250.}));
        }
    }
    let contract = accuracy.iter().all(|a| {
        a["auto_vs_f64"]["pass"] == true
            && a["portable_vs_f64"]["pass"] == true
            && a["auto_portable_bits_equal"] == true
    });
    let parity = accuracy.iter().all(|a| a["auto_vs_serial"]["pass"] == true);
    json!({"input":n,"hidden":h,"seed":seed,"outliers":outliers,"bf16_payload_bytes":expert.payload_bytes().unwrap(),
        "f32_payload_bytes":reference.payload_bytes().unwrap(),"workspace_bytes":budget,
        "bf16_init_ms":bf16_init,"extra_f32_decode_init_ms":f32_init,"adapter_contract_passed":contract,"legacy_parity_passed":parity,
        "accuracy":accuracy,"windows":windows})
}
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(args.is_empty() || args == ["--smoke"]) {
        eprintln!("usage: bf16-adapter-bench [--smoke]");
        std::process::exit(2);
    }
    let smoke = !args.is_empty();
    let clock = Instant::now();
    let mut cases = Vec::new();
    let shapes = if smoke {
        vec![(33, 17)]
    } else {
        vec![(128, 64), (512, 256), (2048, 1024)]
    };
    for (n, h) in shapes {
        for outliers in [false, true] {
            for seed in [42, 59, 76, 93] {
                cases.push(case(n, h, seed, outliers));
            }
        }
    }
    let contract = cases.iter().all(|c| c["adapter_contract_passed"] == true);
    let parity = cases.iter().all(|c| c["legacy_parity_passed"] == true);
    let code = format!(
        "{}\n{}",
        include_str!("bf16-adapter-bench.rs"),
        include_str!("../../mesh-engine/src/bf16.rs")
    );
    println!("{}",serde_json::to_string_pretty(&json!({"schema":"mesh-bf16-adapter-diagnostic-v1","smoke":smoke,
        "kernel":Bf16Kernel::Auto.name(),"os":std::env::consts::OS,"rounds":5,"iterations":4,"wall_seconds":clock.elapsed().as_secs_f64(),
        "source_sha256":format!("{:x}",Sha256::digest(code.replace("\r\n","\n").as_bytes())),
        "adapter_contract_passed":contract,"legacy_parity_passed":parity,"cases":cases})).unwrap());
    if !contract || !parity {
        std::process::exit(1);
    }
}
