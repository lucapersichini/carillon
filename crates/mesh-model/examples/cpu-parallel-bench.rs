//! Compare direct serial and bounded resident expert pools on the same decoder.
#[path = "support/cpu_decoder.rs"]
mod fixture;
use fixture::*;
use mesh_engine::{LocalExpertPool, ProjectionKernel};
use mesh_model::Result;
use serde_json::json;
use std::time::Instant;

fn mode(
    f: &mut Fixture,
    workers: usize,
    capture: bool,
    expected: Option<&[(usize, Vec<usize>)]>,
    pool: &mut Option<LocalExpertPool>,
) -> Result<Run> {
    if workers == 0 {
        return run(f, ProjectionKernel::Reference, capture, expected);
    }
    let pool = pool.as_mut().ok_or("missing local pool")?;
    run_with(
        f,
        ProjectionKernel::Reference,
        capture,
        expected,
        |bank, layer, ids, x, kernel| {
            let selected: Vec<_> = ids.iter().map(|id| &bank[layer][*id]).collect();
            let budget = LocalExpertPool::workspace_bytes(&selected)?;
            Ok(pool.execute(&selected, x, budget, kernel)?)
        },
    )
}
fn exact(a: &Run, b: &Run) -> Result<()> {
    if check(a, b)? != 0. {
        return Err("parallel arithmetic changed".into());
    }
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: cpu-parallel-bench ROUNDS ITERATIONS (1..20 each)".into());
    }
    let rounds: usize = args[0].parse()?;
    let iterations: usize = args[1].parse()?;
    if !(1..=20).contains(&rounds) || !(1..=20).contains(&iterations) {
        return Err("repetition bound".into());
    }
    println!(
        "{}",
        json!({"kind":"environment","schema":"synthetic-cpu-parallel-v1","optimized_build":!cfg!(debug_assertions),"rounds":rounds,"iterations":iterations,"precision":"f32","kernel":"reference","rayon":"1.12.0","workers":[0,1,2,4],"dense_attention_head":"serial_reference","pool_scope":"expert groups only","os":std::env::consts::OS,"arch":std::env::consts::ARCH})
    );
    for (label, h, vocab) in [
        ("small", 128, 512),
        ("medium", 256, 2048),
        ("large", 512, 8192),
    ] {
        for top_k in [2, 4] {
            let start = Instant::now();
            let mut f = if top_k == 2 {
                build(h, vocab)?
            } else {
                build_top_k(h, vocab, top_k)?
            };
            let setup_ms = start.elapsed().as_secs_f64() * 1000.;
            let golden = run(&mut f, ProjectionKernel::Reference, true, None)?;
            let mut pools = vec![None];
            let mut init = vec![0.];
            for workers in [1, 2, 4] {
                let start = Instant::now();
                pools.push(Some(LocalExpertPool::new(workers)?));
                init.push(start.elapsed().as_secs_f64() * 1000.);
            }
            for (index, workers) in [0, 1, 2, 4].into_iter().enumerate() {
                exact(
                    &golden,
                    &mode(
                        &mut f,
                        workers,
                        true,
                        Some(&golden.routes),
                        &mut pools[index],
                    )?,
                )?;
            }
            println!(
                "{}",
                json!({"kind":"case","label":label,"top_k":top_k,"hidden":h,"vocabulary":vocab,"layers":2,"experts_per_layer":8,"prompt_tokens":4,"new_tokens":4,"weight_payload_bytes":f.payload,"setup_ms":setup_ms,"pool_setup_ms":init,"max_abs_error":0.})
            );
            for round in 0..rounds {
                // Rotated Latin square; reverse every four rounds. Each mode
                // occupies each slot once per four rounds (eight balances pairs).
                let mut order = [0usize, 1, 2, 3];
                order.rotate_left(round % 4);
                if (round / 4) % 2 == 1 {
                    order.reverse();
                }
                for (slot, index) in order.into_iter().enumerate() {
                    let workers = [0, 1, 2, 4][index];
                    let mut wall = 0.;
                    let mut steps = vec![0.; 4];
                    for _ in 0..iterations {
                        let value = mode(
                            &mut f,
                            workers,
                            false,
                            Some(&golden.routes),
                            &mut pools[index],
                        )?;
                        if value.tokens != golden.tokens {
                            return Err("timed greedy IDs changed".into());
                        }
                        wall += value.wall_ms;
                        for (s, v) in steps.iter_mut().zip(value.step_ms) {
                            *s += v;
                        }
                    }
                    println!(
                        "{}",
                        json!({"kind":"sample","label":label,"top_k":top_k,"round":round,"slot":slot,"workers":workers,"iterations":iterations,"per_request_ms":wall/iterations as f64,"per_step_ms":steps.into_iter().map(|v|v/iterations as f64).collect::<Vec<_>>()})
                    );
                }
                for (index, workers) in [0, 1, 2, 4].into_iter().enumerate() {
                    exact(
                        &golden,
                        &mode(
                            &mut f,
                            workers,
                            true,
                            Some(&golden.routes),
                            &mut pools[index],
                        )?,
                    )?;
                }
            }
        }
    }
    println!(
        "{}",
        json!({"kind":"complete","cases":6,"windows":24*rounds,"exact_checks_passed":true})
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tiny_complete_decode_is_bitwise_identical_for_all_pools_and_top_k() {
        for top_k in [2, 4] {
            let mut f = build_top_k(8, 16, top_k).unwrap();
            let gold = run(&mut f, ProjectionKernel::Reference, true, None).unwrap();
            for workers in [1, 2, 4] {
                let mut pool = Some(LocalExpertPool::new(workers).unwrap());
                exact(
                    &gold,
                    &mode(&mut f, workers, true, Some(&gold.routes), &mut pool).unwrap(),
                )
                .unwrap();
            }
        }
    }
}
