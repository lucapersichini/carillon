//! Dedicated benchmark: timing build has NO counting allocator at all.
use mesh_engine::{
    BlockedBackend, Config, InferenceWorkspace, MatrixBackend, Model, ReferenceBackend,
    WorkspaceBackend, WorkspaceMode, trace_input,
};
use std::{hint::black_box, time::Instant};
#[cfg(feature = "bench-allocation-metrics")]
#[path = "support/counting.rs"]
mod counting;
#[cfg(feature = "bench-allocation-metrics")]
#[global_allocator]
static ALLOCATOR: counting::Counter = counting::Counter;
fn execute(
    model: &Model,
    input: &[f32],
    backend: &dyn WorkspaceBackend,
    workspace: &mut InferenceWorkspace,
    mode: usize,
) -> mesh_engine::Result<()> {
    if mode == 0 {
        black_box(model.infer(black_box(input), backend)?);
    } else {
        black_box(model.infer_into(
            black_box(input),
            backend,
            workspace,
            if mode == 1 {
                WorkspaceMode::Buffered
            } else {
                WorkspaceMode::Fused
            },
        )?);
    }
    Ok(())
}
fn validate(a: &[f32], b: &[f32]) -> Result<f32, String> {
    if a.len() != b.len() {
        return Err("output shape".into());
    }
    let mut error = 0.0_f32;
    for (a, b) in a.iter().zip(b) {
        if !a.is_finite() || !b.is_finite() || (a - b).abs() > 1e-6 + 1e-4 * a.abs().max(b.abs()) {
            return Err("numerical mismatch".into());
        }
        error = error.max((a - b).abs());
    }
    Ok(error)
}
fn run() -> Result<(), String> {
    let mut d = 256usize;
    let mut h = 1024usize;
    let mut iterations = 20usize;
    let mut trials = 5usize;
    let mut args = std::env::args().skip(1);
    let mut seen = std::collections::HashSet::new();
    while let Some(flag) = args.next() {
        if flag == "--help" {
            println!(
                "workspace-bench --input-size N --hidden-size N --iterations 1..100 --trials 1..9;16experts/top2/seed42;8 varying inputs; no network. Separate bench-allocation-metrics build counts allocations only."
            );
            return Ok(());
        }
        if !seen.insert(flag.clone()) {
            return Err("duplicate flag".into());
        }
        let value: usize = args
            .next()
            .ok_or("missing value")?
            .parse()
            .map_err(|_| "invalid number")?;
        match flag.as_str() {
            "--input-size" => d = value,
            "--hidden-size" => h = value,
            "--iterations" => iterations = value,
            "--trials" => trials = value,
            _ => return Err("unknown flag".into()),
        }
    }
    if d == 0
        || h == 0
        || d > 4096
        || h > 8192
        || !(1..=100).contains(&iterations)
        || !(1..=9).contains(&trials)
    {
        return Err("bounded dimensions/iterations/trials required".into());
    }
    let start = Instant::now();
    let model = Model::new(Config {
        experts: 16,
        top_k: 2,
        input_size: d,
        hidden_size: h,
        seed: 42,
        memory_budget_bytes: 768 * 1024 * 1024,
    })
    .map_err(|e| e.to_string())?;
    let model_init_us = start.elapsed().as_secs_f64() * 1e6;
    let start = Instant::now();
    let mut workspace =
        InferenceWorkspace::new(model.config(), 1024 * 1024).map_err(|e| e.to_string())?;
    let workspace_init_us = start.elapsed().as_secs_f64() * 1e6;
    let inputs: Vec<_> = (0..8)
        .map(|i| trace_input(model.config(), i))
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;
    let backends: [&dyn WorkspaceBackend; 3] = [&ReferenceBackend, &BlockedBackend, &MatrixBackend];
    let mut max_error = [0.0_f32; 3];
    for input in &inputs {
        let reference = model
            .infer(input, &ReferenceBackend)
            .map_err(|e| e.to_string())?;
        for (index, backend) in backends.iter().enumerate() {
            let owned = model.infer(input, *backend).map_err(|e| e.to_string())?;
            max_error[index] = max_error[index].max(validate(&reference, &owned)?);
            for mode in [WorkspaceMode::Buffered, WorkspaceMode::Fused] {
                let output = model
                    .infer_into(input, *backend, &mut workspace, mode)
                    .map_err(|e| e.to_string())?;
                validate(&owned, output)?;
                if output != owned {
                    return Err("workspace changed same-backend arithmetic".into());
                }
                max_error[index] = max_error[index].max(validate(&reference, output)?);
            }
        }
    }
    println!(
        "{{\"command\":\"workspace-metadata\",\"samples_buffered\":true,\"allocator_instrumented\":{},\"experts\":16,\"top_k\":2,\"seed\":42,\"input_size\":{d},\"hidden_size\":{h},\"trace_inputs\":8,\"weight_bytes\":{},\"workspace_payload_bytes\":{},\"model_init_us\":{model_init_us},\"workspace_init_us\":{workspace_init_us}}}",
        cfg!(feature = "bench-allocation-metrics"),
        model.resident_bytes(),
        workspace.payload_bytes()
    );
    #[cfg(not(feature = "bench-allocation-metrics"))]
    let mut timings = Vec::with_capacity(trials * iterations * 9);
    #[cfg(feature = "bench-allocation-metrics")]
    let mut allocations = Vec::with_capacity(trials * iterations * 9);
    for trial in 0..trials {
        // All formatting/I/O happens after ALL trials; prewarm is outside samples.
        for input in &inputs {
            for backend in backends {
                for mode in 0..3 {
                    execute(&model, input, backend, &mut workspace, mode)
                        .map_err(|e| e.to_string())?;
                }
            }
        }
        for iteration in 0..iterations {
            let input = &inputs[iteration % inputs.len()];
            for offset in 0..9 {
                let candidate = (offset + iteration + trial) % 9;
                let backend = backends[candidate / 3];
                let mode = candidate % 3;
                #[cfg(not(feature = "bench-allocation-metrics"))]
                {
                    let start = Instant::now();
                    execute(&model, input, backend, &mut workspace, mode)
                        .map_err(|e| e.to_string())?;
                    let elapsed_us = start.elapsed().as_secs_f64() * 1e6;
                    timings.push((trial, iteration, candidate, elapsed_us));
                }
                #[cfg(feature = "bench-allocation-metrics")]
                {
                    let (result, counts) =
                        counting::measure(|| execute(&model, input, backend, &mut workspace, mode));
                    result.map_err(|e| e.to_string())?;
                    allocations.push((trial, iteration, candidate, counts));
                }
            }
        }
    }
    #[cfg(not(feature = "bench-allocation-metrics"))]
    for (trial, iteration, candidate, elapsed_us) in timings {
        let mode_name = ["owned", "workspace", "fused"][candidate % 3];
        let backend = backends[candidate / 3];
        println!(
            "{{\"command\":\"workspace-timing\",\"trial\":{trial},\"iteration\":{iteration},\"input_index\":{},\"backend\":\"{}\",\"mode\":\"{mode_name}\",\"elapsed_us\":{elapsed_us},\"max_abs_error\":{}}}",
            iteration % inputs.len(),
            backend.name(),
            max_error[candidate / 3]
        );
    }
    #[cfg(feature = "bench-allocation-metrics")]
    for (trial, iteration, candidate, counts) in allocations {
        let mode_name = ["owned", "workspace", "fused"][candidate % 3];
        let backend = backends[candidate / 3];
        println!(
            "{{\"command\":\"workspace-allocations\",\"trial\":{trial},\"iteration\":{iteration},\"input_index\":{},\"backend\":\"{}\",\"mode\":\"{mode_name}\",\"alloc\":{},\"alloc_zeroed\":{},\"realloc\":{},\"dealloc\":{},\"requested_bytes\":{}}}",
            iteration % inputs.len(),
            backend.name(),
            counts.alloc,
            counts.zero,
            counts.realloc,
            counts.free,
            counts.requested_bytes
        );
    }
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("workspace-bench: {error}");
        std::process::exit(2);
    }
}
