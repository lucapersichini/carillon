//! Authored resident SwiGLU: storage dedup versus common block-dot operations.
#[path = "stack_support/block_operations.rs"]
mod blocks;
#[allow(dead_code)]
#[path = "stack_support/exact_reuse.rs"]
mod reuse;
use blocks::{Counts, Expert};
use mesh_engine::gated::GatedKernel;
use mesh_model::Result;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::HashSet, hint::black_box, time::Instant};

fn compare(a: &[f32], b: &[f32]) -> Result<f64> {
    if a.len() != b.len() {
        return Err("shape mismatch".into());
    }
    let mut max = 0f64;
    for (&a, &b) in a.iter().zip(b) {
        let error = (f64::from(a) - f64::from(b)).abs();
        if !a.is_finite() || !b.is_finite() || error > 1e-5 + 2e-4 * f64::from(a).abs() {
            return Err(format!("fixed tolerance failed: {error}").into());
        }
        max = max.max(error);
    }
    Ok(max)
}
fn equal_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}
fn input(n: usize, shift: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 17 + shift * 13 + 3) % 101) as f32 / 101. - 0.5)
        .collect()
}
fn counts(c: Counts) -> Value {
    json!({"requested_block_dots":c.requested,"executed_block_dots":c.executed,"reused_block_dots":c.requested-c.executed,"projection_scalar_multiplications":c.multiplications})
}
fn timed<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let t = Instant::now();
    let v = f();
    (v, t.elapsed().as_secs_f64() * 1000.)
}
fn case(n: usize, h: usize, kind: &str, width: usize, rounds: usize, target: f64) -> Result<Value> {
    let mut w = if kind == "repeated-blocks" {
        blocks::repeated_fixture(n, h)
    } else {
        reuse::fixture(n, h, "unique", 42)
    };
    if kind == "shared-gate-up" {
        blocks::share_alternate_gate_up_blocks(&mut w);
    }
    let (native, native_ms) = timed(|| w.native());
    let budget = native.workspace_bytes()?;
    let (shared, shared_ms) = timed(|| Expert::compile(&w, width, true));
    let (separate, separate_ms) = timed(|| Expert::compile(&w, width, false));
    let names = [
        "dense-reference",
        "dense-faer",
        "block-storage-only",
        "block-cse-per-projection",
        "block-cse-shared-gate-up",
    ];
    let execute = |method: usize, x: &[f32]| -> Result<(Vec<f32>, Counts)> {
        Ok(match method {
            0 => (
                native.execute_with_kernel(x, budget, GatedKernel::Reference)?,
                Counts::default(),
            ),
            1 => (
                native.execute_with_kernel(x, budget, GatedKernel::Faer)?,
                Counts::default(),
            ),
            2 => shared.execute(x, false),
            3 => separate.execute(x, true),
            _ => shared.execute(x, true),
        })
    };
    let mut max_error = vec![0f64; names.len()];
    for shift in 0..4 {
        let x = input(n, shift);
        let gold = execute(0, &x)?.0;
        let blocked = execute(2, &x)?.0;
        for (method, error) in max_error.iter_mut().enumerate() {
            let (actual, _) = execute(method, &x)?;
            *error = error.max(compare(&gold, &actual)?);
            if method >= 3 && !equal_bits(&blocked, &actual) {
                return Err("CSE changed blocked output bits".into());
            }
        }
    }
    let x = input(n, 0);
    assert_eq!(shared.operation_counts(), execute(4, &x)?.1);
    black_box(execute(0, &x)?);
    let t = Instant::now();
    for _ in 0..3 {
        black_box(execute(0, &x)?);
    }
    let iterations = (target / (t.elapsed().as_secs_f64() * 1000. / 3.))
        .ceil()
        .clamp(2., 4096.) as usize;
    let mut samples = Vec::new();
    for round in 0..rounds {
        for slot in 0..names.len() {
            let method = (round + slot) % names.len();
            let t = Instant::now();
            for _ in 0..iterations {
                black_box(execute(black_box(method), black_box(&x))?);
            }
            let ms = t.elapsed().as_secs_f64() * 1000.;
            let (actual, _) = execute(method, &x)?;
            compare(&execute(0, &x)?.0, &actual)?;
            samples.push(json!({"round":round,"slot":slot,"method":names[method],"iterations":iterations,"wall_ms":ms,"per_expert_ms":ms/iterations as f64}));
        }
    }
    let medians: Vec<_> = names
        .iter()
        .map(|name| {
            let mut v: Vec<_> = samples
                .iter()
                .filter(|s| s["method"] == *name)
                .map(|s| s["per_expert_ms"].as_f64().unwrap())
                .collect();
            v.sort_by(f64::total_cmp);
            json!({"method":name,"per_expert_ms":v[v.len()/2],"min_ms":v[0],"max_ms":v[v.len()-1]})
        })
        .collect();
    let row_counts: Vec<_> = [&w.gate, &w.up, &w.down]
        .iter()
        .map(|m| {
            m.data
                .chunks_exact(m.cols)
                .map(|r| r.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
                .collect::<HashSet<_>>()
                .len()
        })
        .collect();
    let weight_bits: Vec<_> = w.bits().iter().flat_map(|b| b.to_le_bytes()).collect();
    Ok(
        json!({"input":n,"hidden":h,"kind":kind,"block_width":width,"weights_sha256":format!("{:x}",Sha256::digest(weight_bits)),"unique_rows_gate_up_down":row_counts,"logical_rows_gate_up_down":[h,h,n],"method_order":names,"checked_inputs":4,"cse_bitwise_equal_to_blocked":true,"max_abs_error_by_method":max_error,
        "counts":{"storage_only":counts(execute(2,&x)?.1),"per_projection":counts(execute(3,&x)?.1),"shared_gate_up":counts(execute(4,&x)?.1)},
        "payload_bytes":{"dense_weights":w.bytes(),"deduplicated_blocks":shared.weight_bytes(),"shared_plan_indices_operations":shared.plan_bytes(),"separate_plan_indices_operations":separate.plan_bytes(),"shared_memo_scalar_upper":shared.memo_bytes(),"separate_memo_scalar_upper":separate.memo_bytes()},
        "setup_ms":{"native_copy":native_ms,"shared_operation_plan":shared_ms,"separate_operation_plan":separate_ms},"samples":samples,"medians":medians}),
    )
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (mut rounds, mut target) = (5usize, 30f64);
    if args == ["--help"] {
        println!("block-operation-bench [--rounds 1..19 odd] [--target-ms 10..1000]");
        return Ok(());
    }
    if !args.len().is_multiple_of(2) {
        return Err("expected option/value pairs".into());
    }
    for pair in args.as_chunks::<2>().0 {
        match pair[0].as_str() {
            "--rounds" => rounds = pair[1].parse()?,
            "--target-ms" => target = pair[1].parse()?,
            _ => return Err("unknown option".into()),
        }
    }
    if !(1..=19).contains(&rounds)
        || rounds.is_multiple_of(2)
        || !target.is_finite()
        || !(10. ..=1000.).contains(&target)
    {
        return Err("invalid benchmark bounds".into());
    }
    let t = Instant::now();
    let mut cases = Vec::new();
    for (n, h) in [(64, 128), (256, 512), (512, 1024)] {
        for kind in ["unique", "repeated-blocks", "shared-gate-up"] {
            for width in [32, 64] {
                cases.push(case(n, h, kind, width, rounds, target)?);
            }
        }
    }
    let hash = |s: &str| format!("{:x}", Sha256::digest(s.replace("\r\n", "\n").as_bytes()));
    println!(
        "{}",
        json!({"schema":"mesh-block-operation-v1","quantization":false,"pretrained_weights":false,"kernel_threads":1,"rounds":rounds,"reference_window_target_ms":target,"absolute_tolerance":1e-5,"relative_tolerance":2e-4,"operator":"f32 contiguous block dot; identity includes full weight bits/length and input scope/offset","scope":"fresh per invocation; gate/up share immutable activation, down receives independent nonlinear hidden scope","timing":"resident full SwiGLU including memo allocation/counters/finite checks; construction outside samples","memory":"logical block/operation/index/memo payload only, excluding source/other variants, Vec/HashMap metadata, construction scratch, activations and process RSS","sources":{"example":hash(include_str!("block-operation-bench.rs")),"operations":hash(include_str!("stack_support/block_operations.rs")),"reuse":hash(include_str!("stack_support/exact_reuse.rs"))},"cases":cases,"total_seconds":t.elapsed().as_secs_f64()})
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_reference_tolerance_cannot_be_bypassed_by_blocking() {
        assert!(compare(&[1.], &[0.]).is_err());
    }
}
