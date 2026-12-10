//! Hot resident SwiGLU comparison; source loading is outside timed windows.
use mesh_engine::{
    Tensor,
    gated::{GatedExpert, GatedKernel},
};
use mesh_model::Result;
use serde_json::{Value, json};
use std::{
    hint::black_box,
    io::{Read, Write},
    path::Path,
    time::Instant,
};
#[allow(dead_code)]
#[path = "stack_support/bundles.rs"]
mod bundles;

fn capabilities() -> Value {
    #[cfg(target_arch = "x86_64")]
    {
        // CPUID is available on x86-64. This only queries CPU bits;
        // AMX bits below do not assert OS permission or execute AMX instructions.
        let leaf = std::arch::x86_64::__cpuid_count(7, 0);
        json!({"avx":std::is_x86_feature_detected!("avx"),"avx2":std::is_x86_feature_detected!("avx2"),"fma":std::is_x86_feature_detected!("fma"),"avx512f":std::is_x86_feature_detected!("avx512f"),"amx_tile_cpu_bit":leaf.edx&(1<<24)!=0,"amx_bf16_cpu_bit":leaf.edx&(1<<22)!=0,"amx_int8_cpu_bit":leaf.edx&(1<<25)!=0,"amx_executed":false,"avx512_executed":false})
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        json!({"architecture":std::env::consts::ARCH,"x86_probe":false,"amx_executed":false,"avx512_executed":false})
    }
}
fn generated(input: usize, hidden: usize) -> Result<GatedExpert> {
    let mut seed = 42u64;
    let mut matrix = |rows, cols| {
        let data = (0..rows * cols)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 32) as u32 as f32 / u32::MAX as f32 - 0.5) / (cols as f32).sqrt()
            })
            .collect();
        Tensor::new(rows, cols, data)
    };
    Ok(GatedExpert::new(
        matrix(hidden, input)?,
        matrix(hidden, input)?,
        matrix(input, hidden)?,
    )?)
}
fn compare(a: &[f32], b: &[f32]) -> Result<Value> {
    if a.len() != b.len() {
        return Err("output shape mismatch".into());
    }
    let (mut max_abs, mut max_ratio) = (0f64, 0f64);
    for (&a, &b) in a.iter().zip(b) {
        let error = (f64::from(a) - f64::from(b)).abs();
        let tolerance = 1e-5 + 2e-4 * f64::from(a).abs();
        if !a.is_finite() || !b.is_finite() || error > tolerance {
            return Err(
                format!("kernel output mismatch: error={error}, tolerance={tolerance}").into(),
            );
        }
        max_abs = max_abs.max(error);
        max_ratio = max_ratio.max(error / tolerance);
    }
    Ok(
        json!({"values":a.len(),"max_abs_error":max_abs,"max_tolerance_ratio":max_ratio,"absolute_tolerance":1e-5,"relative_tolerance":2e-4}),
    )
}
fn bench(
    label: &str,
    expert: GatedExpert,
    input: usize,
    hidden: usize,
    rounds: usize,
    iterations: usize,
    setup_ms: f64,
) -> Result<()> {
    let x: Vec<_> = (0..input)
        .map(|i| ((i * 17 + 3) % 101) as f32 / 101. - 0.5)
        .collect();
    let budget = expert.workspace_bytes()?;
    let clock = Instant::now();
    let reference = expert.execute(&x, budget)?;
    let first_reference_ms = clock.elapsed().as_secs_f64() * 1000.;
    let clock = Instant::now();
    let candidate = expert.execute_with_kernel(&x, budget, GatedKernel::MatrixMultiply)?;
    let first_matrix_ms = clock.elapsed().as_secs_f64() * 1000.;
    let correctness = compare(&reference, &candidate)?;
    println!(
        "{}",
        json!({"kind":"case","label":label,"input":input,"hidden":hidden,"weight_payload_bytes":expert.payload_bytes()?,"vector_workspace_bytes":budget,"setup_ms":setup_ms,"first_reference_ms":first_reference_ms,"first_matrix_ms":first_matrix_ms,"correctness":correctness})
    );
    for round in 0..rounds {
        let order = if round % 2 == 0 {
            [
                GatedKernel::Reference,
                GatedKernel::MatrixMultiply,
                GatedKernel::MatrixMultiply,
                GatedKernel::Reference,
            ]
        } else {
            [
                GatedKernel::MatrixMultiply,
                GatedKernel::Reference,
                GatedKernel::Reference,
                GatedKernel::MatrixMultiply,
            ]
        };
        for (slot, kernel) in order.into_iter().enumerate() {
            let clock = Instant::now();
            for _ in 0..iterations {
                black_box(expert.execute_with_kernel(black_box(&x), budget, kernel)?);
            }
            let wall_ms = clock.elapsed().as_secs_f64() * 1000.;
            // Recheck outside timing, retaining the same tolerance throughout.
            compare(&reference, &expert.execute_with_kernel(&x, budget, kernel)?)?;
            println!(
                "{}",
                json!({"kind":"sample","label":label,"round":round,"slot":slot,"kernel":kernel.name(),"iterations":iterations,"wall_ms":wall_ms,"per_expert_ms":wall_ms/iterations as f64})
            );
        }
    }
    std::io::stdout().flush()?;
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: cpu-kernel-bench GENERATION_DIRECTORY ROUNDS ITERATIONS (rounds 1..20, iterations 1..100)".into());
    }
    let rounds: usize = args[1].parse()?;
    let iterations: usize = args[2].parse()?;
    if !(1..=20).contains(&rounds) || !(1..=100).contains(&iterations) {
        return Err("benchmark repetition bound".into());
    }
    println!(
        "{}",
        json!({"kind":"environment","schema":"gated-cpu-kernel-v1","architecture":std::env::consts::ARCH,"os":std::env::consts::OS,"features":capabilities(),"matrixmultiply":"0.3.10/std runtime dispatch; no threading feature","precision":"f32","rounds":rounds,"iterations":iterations,"loading_in_timed_windows":false,"amx_backend":false,"avx512_backend":false})
    );
    for (label, input, hidden) in [
        ("synthetic-small", 128, 256),
        ("synthetic-medium", 512, 1024),
        ("synthetic-real-shape", 2048, 1024),
        ("synthetic-large", 4096, 4096),
    ] {
        let clock = Instant::now();
        let expert = generated(input, hidden)?;
        bench(
            label,
            expert,
            input,
            hidden,
            rounds,
            iterations,
            clock.elapsed().as_secs_f64() * 1000.,
        )?;
    }
    let root = Path::new(&args[0]);
    let mut raw = Vec::new();
    std::fs::File::open(root.join("generation.json"))?
        .take(32 * 1024 * 1024 + 1)
        .read_to_end(&mut raw)?;
    if raw.len() > 32 * 1024 * 1024 {
        return Err("oracle metadata exceeds bound".into());
    }
    let oracle: Value = serde_json::from_slice(&raw)?;
    for layer in [0, 8, 15] {
        let clock = Instant::now();
        let descriptor = &oracle["layers"][layer];
        let id = descriptor["experts"]
            .as_object()
            .ok_or("missing experts")?
            .keys()
            .map(|id| id.parse::<usize>())
            .collect::<std::result::Result<Vec<_>, _>>()?
            .into_iter()
            .min()
            .ok_or("empty experts")?;
        let expert = bundles::load_expert(root, descriptor, layer, id)?;
        if expert.payload_bytes()? != 24 * 1024 * 1024 {
            return Err("unexpected pretrained expert payload".into());
        }
        bench(
            &format!("pretrained-layer-{layer}-expert-{id}"),
            expert,
            2048,
            1024,
            rounds,
            iterations,
            clock.elapsed().as_secs_f64() * 1000.,
        )?;
    }
    println!(
        "{}",
        json!({"kind":"complete","cases":7,"windows":7*rounds*4,"all_numeric_checks_passed":true})
    );
    Ok(())
}
