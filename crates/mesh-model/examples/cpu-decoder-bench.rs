//! Resident synthetic Transformer/MoE comparison; no checkpoint or network I/O.
#[path = "support/cpu_decoder.rs"]
mod fixture;
use fixture::*;
use mesh_engine::ProjectionKernel;
use mesh_model::Result;
use serde_json::json;
use std::time::Instant;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: cpu-decoder-bench ROUNDS ITERATIONS (1..20 each)".into());
    }
    let rounds: usize = args[0].parse()?;
    let iterations: usize = args[1].parse()?;
    if !(1..=20).contains(&rounds) || !(1..=20).contains(&iterations) {
        return Err("repetition bound".into());
    }
    println!(
        "{}",
        json!({"schema":"synthetic-cpu-decoder-v1","kind":"environment","os":std::env::consts::OS,
        "arch":std::env::consts::ARCH,"precision":"f32","optimized_build":!cfg!(debug_assertions),"kernel_threads":1,"matrixmultiply":"0.3.10, no threading feature",
        "resident_weights_shared_between_modes":true,"weight_initialization_in_timed_windows":false,"request_kv_allocation_in_windows":true,
        "router_and_attention_scores":"reference","rounds":rounds,"iterations":iterations})
    );
    for (label, h, vocab) in [
        ("small", 128, 512),
        ("medium", 256, 2048),
        ("large", 512, 8192),
    ] {
        let setup = Instant::now();
        let mut fixture = build(h, vocab)?;
        let setup_ms = setup.elapsed().as_secs_f64() * 1000.;
        let a = run(&mut fixture, ProjectionKernel::Reference, true, None)?;
        let b = run(
            &mut fixture,
            ProjectionKernel::MatrixMultiply,
            true,
            Some(&a.routes),
        )?;
        println!(
            "{}",
            json!({"kind":"case","label":label,"hidden":h,"vocabulary":vocab,"layers":2,"experts_per_layer":8,
            "top_k":2,"prompt_tokens":4,"new_tokens":4,"weight_payload_bytes":fixture.payload,"setup_ms":setup_ms,
            "first_reference_ms":a.wall_ms,"first_matrix_ms":b.wall_ms,"max_abs_error":check(&a,&b)?,
            "absolute_tolerance":1e-5,"relative_tolerance":2e-4})
        );
        for round in 0..rounds {
            let order = if round % 2 == 0 {
                [
                    ProjectionKernel::Reference,
                    ProjectionKernel::MatrixMultiply,
                    ProjectionKernel::MatrixMultiply,
                    ProjectionKernel::Reference,
                ]
            } else {
                [
                    ProjectionKernel::MatrixMultiply,
                    ProjectionKernel::Reference,
                    ProjectionKernel::Reference,
                    ProjectionKernel::MatrixMultiply,
                ]
            };
            for (slot, kernel) in order.into_iter().enumerate() {
                let mut wall = 0.;
                let mut step_ms = vec![0.; 4];
                for _ in 0..iterations {
                    let value = run(&mut fixture, kernel, false, Some(&a.routes))?;
                    if value.tokens != a.tokens {
                        return Err("timed greedy IDs changed".into());
                    }
                    wall += value.wall_ms;
                    for (sum, v) in step_ms.iter_mut().zip(value.step_ms) {
                        *sum += v;
                    }
                }
                println!(
                    "{}",
                    json!({"kind":"sample","label":label,"round":round,"slot":slot,"kernel":kernel.name(),
                    "iterations":iterations,"per_request_ms":wall/iterations as f64,"per_step_ms":step_ms.into_iter().map(|v|v/iterations as f64).collect::<Vec<_>>()})
                );
            }
            let a = run(&mut fixture, ProjectionKernel::Reference, true, None)?;
            let b = run(
                &mut fixture,
                ProjectionKernel::MatrixMultiply,
                true,
                Some(&a.routes),
            )?;
            check(&a, &b)?;
        }
    }
    println!(
        "{}",
        json!({"kind":"complete","cases":3,"windows":3*rounds*4,"numeric_checks_passed":true})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn synthetic_complete_decode_matches_with_identical_routes_and_weights() {
        let mut fixture = build(8, 16).unwrap();
        let a = run(&mut fixture, ProjectionKernel::Reference, true, None).unwrap();
        let b = run(
            &mut fixture,
            ProjectionKernel::MatrixMultiply,
            true,
            Some(&a.routes),
        )
        .unwrap();
        check(&a, &b).unwrap();
        let c = run(
            &mut fixture,
            ProjectionKernel::Reference,
            true,
            Some(&a.routes),
        )
        .unwrap();
        assert_eq!(a.logits, c.logits);
        assert_eq!(a.tokens, c.tokens);
    }
    #[test]
    fn unmatched_expert_work_is_rejected_before_benchmarking() {
        let mut fixture = build(8, 16).unwrap();
        let error = run(
            &mut fixture,
            ProjectionKernel::MatrixMultiply,
            false,
            Some(&[]),
        )
        .err()
        .unwrap();
        assert_eq!(error.to_string(), "selected expert work changed");
    }
}
