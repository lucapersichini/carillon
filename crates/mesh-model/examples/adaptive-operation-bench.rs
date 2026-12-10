//! Calibration once per immutable authored expert; compare cached dispatch cost.
#[path = "stack_support/adaptive_operation.rs"]
mod adaptive;
#[allow(dead_code)]
#[path = "stack_support/block_operations.rs"]
mod blocks;
#[allow(dead_code)]
#[path = "stack_support/exact_reuse.rs"]
mod reuse;
use adaptive::{Choice, Prepared, input};
use mesh_model::Result;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{hint::black_box, time::Instant};

fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(&a, &b)| {
            a.is_finite()
                && b.is_finite()
                && (f64::from(a) - f64::from(b)).abs() <= 1e-5 + 2e-4 * f64::from(a).abs()
        })
}
fn case(n: usize, h: usize, kind: &str, calibration_ms: f64) -> Result<Value> {
    let mut w = if kind == "repeated-blocks" {
        blocks::repeated_fixture(n, h)
    } else {
        reuse::fixture(n, h, "unique", 42)
    };
    if kind == "shared-gate-up" {
        blocks::share_alternate_gate_up_blocks(&mut w);
    }
    let p = Prepared::build(&w, calibration_ms)?;
    // Forced comparator only; excluded from selector setup/calibration reports.
    // A production caller would not build this on a sampling rejection.
    let forced = blocks::Expert::compile(&w, 32, true);
    let selected = p.choice();
    let direct = match selected {
        Choice::Faer => Prepared::faer,
        Choice::BlockCse => Prepared::cse,
    };
    let execute = |method: usize, x: &[f32]| match method {
        0 => p.faer(x),
        1 => {
            if x.len() != n || x.iter().any(|v| !v.is_finite()) {
                return Err("invalid comparator input".into());
            }
            Ok(forced.execute(x, true).0)
        }
        2 => p.execute(x),
        _ => direct(&p, x),
    };
    // Calibration uses shifts0..3; these are disjoint held-out inputs.
    for shift in 4..8 {
        let x = input(n, shift);
        let gold = p.reference(&x)?;
        for method in 0..4 {
            if !close(&gold, &execute(method, &x)?) {
                return Err("held-out numerical check failed".into());
            }
        }
        let a = p.execute(&x)?;
        let b = direct(&p, &x)?;
        if a.iter().zip(&b).any(|(a, b)| a.to_bits() != b.to_bits()) {
            return Err("dispatch changed chosen backend bits".into());
        }
    }
    let x = input(n, 6);
    black_box(p.faer(&x)?);
    let t = Instant::now();
    for _ in 0..3 {
        black_box(p.faer(&x)?);
    }
    let iterations = (5. / (t.elapsed().as_secs_f64() * 1000. / 3.))
        .ceil()
        .clamp(2., 2048.) as usize;
    let names = [
        "faer",
        "block-cse",
        "auto-dispatch",
        "chosen-function-pointer",
    ];
    let mut samples = Vec::new();
    for round in 0..5 {
        for slot in 0..4 {
            let method = (round + slot) % 4;
            let t = Instant::now();
            for _ in 0..iterations {
                black_box(execute(black_box(method), black_box(&x))?);
            }
            let ms = t.elapsed().as_secs_f64() * 1000.;
            if !close(&p.reference(&x)?, &execute(method, &x)?) {
                return Err("timed backend failed numerical check".into());
            }
            samples.push(json!({"round":round,"slot":slot,"method":names[method],"iterations":iterations,"wall_ms":ms,"per_call_ms":ms/iterations as f64}));
        }
    }
    assert_eq!(selected, p.choice());
    let medians: Vec<_> = names
        .iter()
        .map(|name| {
            let mut values: Vec<_> = samples
                .iter()
                .filter(|s| s["method"] == *name)
                .map(|s| s["per_call_ms"].as_f64().unwrap())
                .collect();
            values.sort_by(f64::total_cmp);
            json!({"method":name,"per_call_ms":values[2],"min_ms":values[0],"max_ms":values[4]})
        })
        .collect();
    Ok(
        json!({"input":n,"hidden":h,"kind":kind,"selection":p.report,"held_out_inputs":4,"selected_output_bitwise_matches_backend":true,"samples":samples,"medians":medians}),
    )
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut limit = 100f64;
    if args == ["--help"] {
        println!(
            "adaptive-operation-bench [--calibration-ms 0..1000]; 0 forces faer without calibration; forced comparator still runs; selector skips sampling and plan"
        );
        return Ok(());
    }
    if !args.is_empty() {
        if args.len() != 2 || args[0] != "--calibration-ms" {
            return Err("expected --calibration-ms value".into());
        }
        limit = args[1].parse()?;
    }
    if !limit.is_finite() || !(0. ..=1000.).contains(&limit) {
        return Err("calibration bound must be finite0..1000ms".into());
    }
    let t = Instant::now();
    let mut cases = Vec::new();
    for (n, h) in [(64, 128), (256, 512), (512, 1024)] {
        for kind in ["unique", "shared-gate-up", "repeated-blocks"] {
            cases.push(case(n, h, kind, limit)?);
        }
    }
    let hash = |s: &str| format!("{:x}", Sha256::digest(s.replace("\r\n", "\n").as_bytes()));
    println!(
        "{}",
        json!({"schema":"mesh-adaptive-block-operation-v1","quantization":false,"pretrained_weights":false,"kernel_threads":1,"policy":"sample>=25%reuse before plan; at least50%structural reuse; extra logical payload<=64MiB; probes pass; CSE>10%faster in each of3paired rounds; else faer","hot_path":"cached function-pointer dispatch; no duplicate scan/hash/timing/calibration; numeric validation remains backend work","calibration_clock":"admission bound, not preemption; excludes prior native/sample/plan construction","memory":"both backends retained for comparison; payload ceiling is not RSS or total memory","sources":{"example":hash(include_str!("adaptive-operation-bench.rs")),"selector":hash(include_str!("stack_support/adaptive_operation.rs")),"operations":hash(include_str!("stack_support/block_operations.rs")),"reuse":hash(include_str!("stack_support/exact_reuse.rs"))},"cases":cases,"total_seconds":t.elapsed().as_secs_f64()})
    );
    Ok(())
}
