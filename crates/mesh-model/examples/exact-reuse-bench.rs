//! Resident CPU ablation: exact row/expert deduplication and distributive sums.
//! Fixed authored weights, never a checkpoint loader or quantizer.
#[path = "stack_support/exact_reuse.rs"]
mod reuse;
use mesh_engine::gated::{GatedExpert, GatedKernel};
use mesh_model::Result;
use reuse::{GroupExpert, RowExpert, Weights, fixture, intern};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{hint::black_box, time::Instant};

fn input(n: usize, shift: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 17 + shift * 13 + 3) % 101) as f32 / 101. - 0.5)
        .collect()
}
fn compare(a: &[f32], b: &[f32]) -> Result<(f64, f64)> {
    if a.len() != b.len() {
        return Err("output shape mismatch".into());
    }
    let (mut abs, mut ratio) = (0f64, 0f64);
    for (&a, &b) in a.iter().zip(b) {
        let error = (f64::from(a) - f64::from(b)).abs();
        let tolerance = 1e-5 + 2e-4 * f64::from(a).abs();
        if !a.is_finite() || !b.is_finite() || error > tolerance {
            return Err(format!(
                "fixed numerical tolerance failed: error={error}, tolerance={tolerance}"
            )
            .into());
        }
        abs = abs.max(error);
        ratio = ratio.max(error / tolerance);
    }
    Ok((abs, ratio))
}
fn bitwise(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}
fn timed<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let t = Instant::now();
    let value = f();
    (value, t.elapsed().as_secs_f64() * 1000.)
}
fn median(values: impl Iterator<Item = f64>) -> f64 {
    let mut values: Vec<_> = values.collect();
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}
fn samples(
    names: &[&str],
    rounds: usize,
    iterations: usize,
    mut execute: impl FnMut(usize) -> Result<Vec<f32>>,
) -> Result<Vec<Value>> {
    let reference = execute(0)?;
    let mut samples = Vec::new();
    for round in 0..rounds {
        for slot in 0..names.len() {
            let method = (round + slot) % names.len();
            let clock = Instant::now();
            for _ in 0..iterations {
                black_box(execute(black_box(method))?);
            }
            let wall_ms = clock.elapsed().as_secs_f64() * 1000.;
            let (error, ratio) = compare(&reference, &execute(method)?)?;
            samples.push(json!({"round":round,"slot":slot,"method":names[method],"iterations":iterations,"wall_ms":wall_ms,"per_call_ms":wall_ms/iterations as f64,"max_abs_error":error,"max_tolerance_ratio":ratio}));
        }
    }
    Ok(samples)
}
fn iterations(target_ms: f64, mut f: impl FnMut() -> Result<Vec<f32>>) -> Result<usize> {
    black_box(f()?);
    let clock = Instant::now();
    for _ in 0..3 {
        black_box(f()?);
    }
    let per = clock.elapsed().as_secs_f64() * 1000. / 3.;
    Ok((target_ms / per).ceil().clamp(2., 4096.) as usize)
}
fn projection_case(
    input_size: usize,
    hidden: usize,
    kind: &str,
    rounds: usize,
    target: f64,
) -> Result<Value> {
    let (weights, fixture_ms) = timed(|| fixture(input_size, hidden, kind, 42));
    let (native, native_setup) = timed(|| weights.native());
    let (rows, row_setup) = timed(|| RowExpert::compile(&weights));
    let (groups, group_setup) = timed(|| GroupExpert::compile(&weights));
    let budget = native.workspace_bytes()?;
    let names = [
        "dense-reference",
        "dense-faer",
        "exact-row-reuse",
        "distributive-exact-values",
    ];
    let execute = |method: usize, x: &[f32]| -> Result<Vec<f32>> {
        Ok(match method {
            0 => native.execute_with_kernel(x, budget, GatedKernel::Reference)?,
            1 => native.execute_with_kernel(x, budget, GatedKernel::Faer)?,
            2 => rows.execute(x),
            _ => groups.execute(x),
        })
    };
    let mut errors = vec![0f64; 4];
    let mut exact = vec![true; 4];
    for shift in 0..4 {
        let x = input(input_size, shift);
        let gold = execute(0, &x)?;
        for method in 0..4 {
            let y = execute(method, &x)?;
            errors[method] = errors[method].max(compare(&gold, &y)?.0);
            exact[method] &= bitwise(&gold, &y);
        }
    }
    if !exact[2] {
        return Err("row reuse changed ordered reference bits".into());
    }
    let x = input(input_size, 0);
    let count = iterations(target, || execute(0, &x))?;
    let samples = samples(&names, rounds, count, |i| execute(i, black_box(&x)))?;
    let medians:Vec<_>=names.iter().map(|name|json!({"method":name,"per_call_ms":median(samples.iter().filter(|s|s["method"]==*name).map(|s|s["per_call_ms"].as_f64().unwrap()))})).collect();
    Ok(
        json!({"kind":kind,"input":input_size,"hidden":hidden,"logical_experts":1,"fixture_ms":fixture_ms,
        "setup_ms":{"dense_copy":native_setup,"row_intern":row_setup,"distributive_groups":group_setup},
        "encoded_payload_bytes":{"dense":weights.bytes(),"row_reuse_including_u32_aliases":rows.bytes(),"distributive_including_u16_columns_u32_offsets":groups.bytes()},
        "row_counts":{"logical":2*hidden+input_size,"unique":rows.gate.unique_rows()+rows.up.unique_rows()+rows.down.unique_rows()},
        "multiplication_counts":{"dense":3*input_size*hidden,"distributive":groups.gate.groups()+groups.up.groups()+groups.down.groups()},
        "checked_inputs":4,"max_abs_error_by_method":errors,"bitwise_equal_by_method":exact,"method_order":names,"samples":samples,"medians":medians}),
    )
}

fn aggregate(
    experts: &[GatedExpert],
    aliases: &[usize],
    x: &[f32],
    reuse: bool,
    kernel: GatedKernel,
) -> Result<Vec<f32>> {
    let mut result = vec![0.; x.len()];
    let mut cache: Vec<Option<Vec<f32>>> = vec![None; experts.len()];
    for &id in aliases {
        if !reuse || cache[id].is_none() {
            cache[id] =
                Some(experts[id].execute_with_kernel(x, experts[id].workspace_bytes()?, kernel)?);
        }
        // Preserve original logical route order and coefficients even for duplicate
        // experts. Reuse only occurs within this invocation and identical input.
        for (out, y) in result.iter_mut().zip(cache[id].as_ref().unwrap()) {
            *out += 0.125 * y;
        }
    }
    Ok(result)
}
fn bank_case(unique_count: usize, rounds: usize, target: f64) -> Result<Value> {
    let (input_size, hidden) = (256, 512);
    let templates: Vec<_> = (0..unique_count)
        .map(|i| fixture(input_size, hidden, "unique", 42 + i as u64))
        .collect();
    let weights: Vec<Weights> = (0..8)
        .map(|i| templates[i % unique_count].clone())
        .collect();
    let (dense, dense_setup) = timed(|| weights.iter().map(Weights::native).collect::<Vec<_>>());
    let ((aliases, unique, encoded_bytes), setup) = timed(|| intern(&weights));
    let logical: Vec<_> = (0..8).collect();
    let x = input(input_size, 0);
    let names = [
        "dense-reference",
        "dense-faer",
        "exact-expert-reuse-reference",
        "exact-expert-reuse-faer",
    ];
    let execute = |i: usize, x: &[f32]| {
        aggregate(
            if i < 2 { &dense } else { &unique },
            if i < 2 { &logical } else { &aliases },
            x,
            i >= 2,
            if i.is_multiple_of(2) {
                GatedKernel::Reference
            } else {
                GatedKernel::Faer
            },
        )
    };
    let mut errors = vec![0f64; 4];
    let mut exact_same_kernel = true;
    for shift in 0..4 {
        let x = input(input_size, shift);
        let gold = execute(0, &x)?;
        for (i, error) in errors.iter_mut().enumerate() {
            *error = error.max(compare(&gold, &execute(i, &x)?)?.0);
        }
        exact_same_kernel &=
            bitwise(&gold, &execute(2, &x)?) && bitwise(&execute(1, &x)?, &execute(3, &x)?);
    }
    if !exact_same_kernel {
        return Err("whole expert reuse changed same-kernel output bits".into());
    }
    let count = iterations(target, || execute(0, &x))?;
    let samples = samples(&names, rounds, count, |i| execute(i, black_box(&x)))?;
    let medians:Vec<_>=names.iter().map(|name|json!({"method":name,"per_call_ms":median(samples.iter().filter(|s|s["method"]==*name).map(|s|s["per_call_ms"].as_f64().unwrap()))})).collect();
    Ok(
        json!({"logical_experts":8,"unique_experts":unique.len(),"input":input_size,"hidden":hidden,"selected_experts":8,"aggregation_weights":"eight 0.125 weights in original logical order","encoded_payload_bytes":{"dense":weights.iter().map(Weights::bytes).sum::<usize>(),"deduplicated_including_aliases":encoded_bytes},"setup_ms":{"dense_copies":dense_setup,"exact_expert_intern":setup},"same_kernel_bitwise_equal":exact_same_kernel,"checked_inputs":4,"max_abs_error_by_method":errors,"method_order":names,"samples":samples,"medians":medians}),
    )
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (mut rounds, mut target) = (5, 30f64);
    if args == ["--help"] {
        println!("exact-reuse-bench [--rounds 1..19 odd] [--target-ms 10..1000]");
        return Ok(());
    }
    if args.len() % 2 != 0 {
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
        || rounds % 2 == 0
        || !target.is_finite()
        || !(10. ..=1000.).contains(&target)
    {
        return Err("rounds must be odd 1..19; target-ms must be 10..1000".into());
    }
    let clock = Instant::now();
    let mut cases = Vec::new();
    for (input, hidden) in [(64, 128), (256, 512), (512, 1024)] {
        for kind in ["unique", "repeated-rows", "repeated-values"] {
            cases.push(projection_case(input, hidden, kind, rounds, target)?);
        }
    }
    let mut banks = Vec::new();
    for unique in [8, 4, 2] {
        banks.push(bank_case(unique, rounds, target)?);
    }
    let hash = |s: &str| format!("{:x}", Sha256::digest(s.replace("\r\n", "\n").as_bytes()));
    println!(
        "{}",
        json!({"schema":"mesh-exact-reuse-v1","quantization":false,"pretrained_weights":false,"rounds":rounds,"reference_window_target_ms":target,"kernel_threads":1,"absolute_tolerance":1e-5,"relative_tolerance":2e-4,"timing_boundary":"resident full SwiGLU or eight-expert weighted aggregation; plan construction outside sample clocks","memory_boundary":"encoded weights/indices only; excludes retained source/other variants, HashMap construction scratch, activations, allocator metadata and process RSS","sources":{"example":hash(include_str!("exact-reuse-bench.rs")),"support":hash(include_str!("stack_support/exact_reuse.rs"))},"cases":cases,"banks":banks,"total_seconds":clock.elapsed().as_secs_f64()})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tolerance_rejects_material_reassociation_error() {
        assert!(compare(&[0.], &[2.]).is_err());
    }
    #[test]
    fn reuse_is_scoped_to_one_input_not_cached_across_requests() {
        let w = fixture(8, 16, "unique", 42);
        let (aliases, experts, _) = intern(&[w.clone(), w]);
        let a = aggregate(
            &experts,
            &aliases,
            &input(8, 0),
            true,
            GatedKernel::Reference,
        )
        .unwrap();
        let b = aggregate(
            &experts,
            &aliases,
            &input(8, 1),
            true,
            GatedKernel::Reference,
        )
        .unwrap();
        assert_ne!(a, b);
    }
}
