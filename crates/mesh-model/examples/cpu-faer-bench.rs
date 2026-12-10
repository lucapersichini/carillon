//! Same local decoder, same one-thread allowance: isolate expert vs dense kernels.
#[path = "support/cpu_decoder.rs"]
mod fixture;
use fixture::*;
use mesh_engine::{ProjectionKernel as P, gated::GatedKernel as G};
use mesh_model::Result;
use serde_json::json;
use std::time::Instant;
const MODES: [(&str, P, G); 5] = [
    ("reference", P::Reference, G::Reference),
    ("matrix", P::MatrixMultiply, G::MatrixMultiply),
    ("faer-experts", P::Reference, G::Faer),
    ("faer-dense", P::Faer, G::Reference),
    ("faer-all", P::Faer, G::Faer),
];
fn execute(
    f: &mut Fixture,
    index: usize,
    capture: bool,
    expected: Option<&[(usize, Vec<usize>)]>,
) -> Result<Run> {
    let (_, dense, expert) = MODES[index];
    run_with(f, dense, capture, expected, |bank, layer, ids, x, _| {
        ids.iter()
            .map(|id| {
                let e = &bank[layer][*id];
                Ok(e.execute_with_kernel(x, e.workspace_bytes()?, expert)?)
            })
            .collect()
    })
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: cpu-faer-bench ROUNDS ITERATIONS (1..20 each)".into());
    }
    let rounds: usize = args[0].parse()?;
    let iterations: usize = args[1].parse()?;
    if !(1..=20).contains(&rounds) || !(1..=20).contains(&iterations) {
        return Err("repetition bound".into());
    }
    println!(
        "{}",
        json!({"kind":"environment","schema":"synthetic-cpu-faer-v1","optimized_build":!cfg!(debug_assertions),"rounds":rounds,"iterations":iterations,"precision":"f32","kernel_threads":1,"faer":"0.24.4","faer_policy":"Par::Seq, default features disabled, std only","matrixmultiply":"0.3.10","modes":MODES.map(|m|m.0),"os":std::env::consts::OS,"arch":std::env::consts::ARCH})
    );
    for (label, h, vocab) in [
        ("small", 128, 512),
        ("medium", 256, 2048),
        ("large", 512, 8192),
    ] {
        let start = Instant::now();
        let mut f = build(h, vocab)?;
        let setup = start.elapsed().as_secs_f64() * 1000.;
        let gold = run(&mut f, P::Reference, true, None)?;
        let mut errors = Vec::new();
        for index in 0..MODES.len() {
            errors.push(check(
                &gold,
                &execute(&mut f, index, true, Some(&gold.routes))?,
            )?);
        }
        println!(
            "{}",
            json!({"kind":"case","label":label,"hidden":h,"intermediate":2*h,"vocabulary":vocab,"layers":2,"experts_per_layer":8,"top_k":2,"prompt_tokens":4,"new_tokens":4,"weight_payload_bytes":f.payload,"setup_ms":setup,"max_abs_error_by_mode":errors,"absolute_tolerance":1e-5,"relative_tolerance":2e-4})
        );
        for round in 0..rounds {
            let mut order = [0, 1, 2, 3, 4];
            order.rotate_left(round % 5);
            if (round / 5) % 2 == 1 {
                order.reverse();
            }
            for (slot, index) in order.into_iter().enumerate() {
                let mut wall = 0.;
                let mut steps = vec![0.; 4];
                for _ in 0..iterations {
                    let r = execute(&mut f, index, false, Some(&gold.routes))?;
                    if r.tokens != gold.tokens {
                        return Err("timed greedy IDs changed".into());
                    }
                    wall += r.wall_ms;
                    for (s, v) in steps.iter_mut().zip(r.step_ms) {
                        *s += v;
                    }
                }
                println!(
                    "{}",
                    json!({"kind":"sample","label":label,"round":round,"slot":slot,"mode":MODES[index].0,"iterations":iterations,"per_request_ms":wall/iterations as f64,"per_step_ms":steps.into_iter().map(|v|v/iterations as f64).collect::<Vec<_>>()})
                );
            }
            for index in 0..MODES.len() {
                check(&gold, &execute(&mut f, index, true, Some(&gold.routes))?)?;
            }
        }
    }
    println!(
        "{}",
        json!({"kind":"complete","cases":3,"windows":15*rounds,"numeric_checks_passed":true})
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_kernel_components_match_complete_greedy_decode() {
        let mut f = build(8, 16).unwrap();
        let gold = run(&mut f, P::Reference, true, None).unwrap();
        for index in 0..MODES.len() {
            check(
                &gold,
                &execute(&mut f, index, true, Some(&gold.routes)).unwrap(),
            )
            .unwrap();
        }
    }
}
