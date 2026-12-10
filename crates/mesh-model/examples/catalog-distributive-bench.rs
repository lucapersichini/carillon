//! Resident exact scalar regrouping versus sequential faer, not full generation.
#[allow(dead_code)]
#[path = "stack_support/exact_reuse.rs"]
mod reuse;
use mesh_engine::gated::{GatedExpert, GatedKernel};
use mesh_model::{Checkpoint, RealCatalog, Result};
use reuse::{GroupExpert, Matrix, Weights};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs::File, hint::black_box, io::Read, path::Path, time::Instant};
const ROUNDS: usize = 5;
const ITERATIONS: usize = 16;
const VECTORS: usize = 8;
const SOURCE: usize = 64 * 1024 * 1024;
const DECODED: usize = 32 * 1024 * 1024;
const GROUPED: usize = 96 * 1024 * 1024;

fn hash(text: &str) -> String {
    format!(
        "{:x}",
        Sha256::digest(text.replace("\r\n", "\n").as_bytes())
    )
}
fn read_manifest(root: &Path) -> Result<(Vec<u8>, Value)> {
    let mut bytes = Vec::new();
    File::open(root.join("catalog.json"))?
        .take(65537)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 65536 {
        return Err("catalog byte bound".into());
    }
    let value = serde_json::from_slice(&bytes)?;
    Ok((bytes, value))
}
fn guard(manifest: &Value, cloud: bool) -> Result<()> {
    let model = manifest["model"].as_str().ok_or("model identity missing")?;
    if model.starts_with("authored-") {
        return Ok(());
    }
    if !cloud
        || std::env::consts::OS != "linux"
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("pretrained weights require dedicated cloud lab and --cloud-lab".into());
    }
    Ok(())
}
fn load(
    root: &Path,
    id: u32,
    manifest: &Value,
    input: usize,
    hidden: usize,
) -> Result<GatedExpert> {
    let entry = &manifest["experts"][id.to_string()];
    let text = entry["sha256"].as_str().ok_or("missing expert digest")?;
    if text.len() != 64 || !text.is_ascii() {
        return Err("invalid expert digest".into());
    }
    let mut digest = [0u8; 32];
    for (i, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[i * 2..i * 2 + 2], 16)?;
    }
    let names = entry["names"]
        .as_array()
        .ok_or("missing expert selection")?;
    let names = names
        .iter()
        .map(|n| n.as_str().ok_or("invalid name"))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if names.len() != 3 {
        return Err("three matrices required".into());
    }
    let checkpoint = Checkpoint::open(
        &root.join(format!("expert-{id}.safetensors")),
        digest,
        SOURCE,
    )?;
    let mut tensors = checkpoint.matrices(&names, DECODED)?;
    let down = tensors.pop().ok_or("down missing")?;
    let up = tensors.pop().ok_or("up missing")?;
    let gate = tensors.pop().ok_or("gate missing")?;
    if gate.rows() != hidden
        || gate.cols() != input
        || up.rows() != hidden
        || up.cols() != input
        || down.rows() != input
        || down.cols() != hidden
    {
        return Err("catalog/expert shape mismatch".into());
    }
    Ok(GatedExpert::new(gate, up, down)?)
}
fn input(n: usize, variant: usize) -> Vec<f32> {
    let scale = [0.25, 0.5, 1., 2.][variant % 4];
    (0..n)
        .map(|i| scale * (((i * 17 + variant * 13 + 3) % 101) as f32 / 101. - 0.5))
        .collect()
}
fn compare(reference: &[f32], actual: &[f32]) -> Result<(f64, f64)> {
    if reference.len() != actual.len() {
        return Err("output dimension mismatch".into());
    }
    let (mut abs, mut ratio) = (0f64, 0f64);
    for (&a, &b) in reference.iter().zip(actual) {
        if !a.is_finite() || !b.is_finite() {
            return Err("nonfinite expert result".into());
        }
        let error = (f64::from(a) - f64::from(b)).abs();
        abs = abs.max(error);
        ratio = ratio.max(error / (1e-5 + 2e-4 * f64::from(a).abs()));
    }
    Ok((abs, ratio))
}
fn expert(root: &Path, id: u32, m: &Value, n: usize, h: usize) -> Result<Value> {
    let start = Instant::now();
    let native = load(root, id, m, n, h)?;
    let load_ms = start.elapsed().as_secs_f64() * 1000.;
    let start = Instant::now();
    let (gate, up, down) = native.matrices();
    let copy = |t: &mesh_engine::Tensor| Matrix::new(t.rows(), t.cols(), t.data().to_vec());
    let weights = Weights {
        gate: copy(gate),
        up: copy(up),
        down: copy(down),
    };
    let copy_ms = start.elapsed().as_secs_f64() * 1000.;
    let dense_bytes = weights.bytes();
    let worst = dense_bytes / 4 * 10 + (2 * h + n + 3) * 4 + 12;
    if worst > GROUPED {
        return Err("group representation preflight".into());
    }
    let start = Instant::now();
    let groups = GroupExpert::compile(&weights);
    let build_ms = start.elapsed().as_secs_f64() * 1000.;
    if groups.bytes() > GROUPED {
        return Err("group payload limit".into());
    }
    let count = groups.gate.groups() + groups.up.groups() + groups.down.groups();
    drop(weights);
    let inputs = (0..VECTORS).map(|i| input(n, i)).collect::<Vec<_>>();
    let gold = inputs
        .iter()
        .map(|x| {
            native
                .execute_with_kernel(x, 1024 * 1024, GatedKernel::Reference)
                .map_err(Into::into)
        })
        .collect::<Result<Vec<_>>>()?;
    let execute = |method: usize, x: &[f32]| -> Result<Vec<f32>> {
        if method == 0 {
            Ok(native.execute_with_kernel(x, 1024 * 1024, GatedKernel::Faer)?)
        } else {
            Ok(groups.execute(x))
        }
    };
    let mut accuracy = Vec::new();
    let mut pass = true;
    for (i, x) in inputs.iter().enumerate() {
        let faer = execute(0, x)?;
        let grouped = execute(1, x)?;
        let (fa, fr) = compare(&gold[i], &faer)?;
        let (ga, gr) = compare(&gold[i], &grouped)?;
        let (ba, br) = compare(&faer, &grouped)?;
        let good = fr <= 1. && gr <= 1. && br <= 1.;
        pass &= good;
        accuracy.push(json!({"input":i,"pass":good,"faer_vs_reference":{"max_abs":fa,"max_tolerance_ratio":fr},"grouped_vs_reference":{"max_abs":ga,"max_tolerance_ratio":gr},"grouped_vs_faer":{"max_abs":ba,"max_tolerance_ratio":br}}));
    }
    for method in [0, 1] {
        for x in &inputs[..2] {
            black_box(execute(method, x)?);
        }
    }
    let mut windows = Vec::new();
    for round in 0..ROUNDS {
        let order = if round % 2 == 0 {
            [0, 1, 1, 0]
        } else {
            [1, 0, 0, 1]
        };
        for (slot, method) in order.into_iter().enumerate() {
            let clock = Instant::now();
            for i in 0..ITERATIONS {
                black_box(execute(method, &inputs[(i + round) % VECTORS])?);
            }
            let ms = clock.elapsed().as_secs_f64() * 1000.;
            windows.push(json!({"round":round,"slot":slot,"method":if method==0 {"faer"} else {"distributive"},"iterations":ITERATIONS,"wall_ms":ms,"per_call_ms":ms/ITERATIONS as f64}));
        }
    }
    Ok(
        json!({"expert_id":id,"input":n,"hidden":h,"coefficients":dense_bytes/4,"groups":count,
        "dense_payload_bytes":dense_bytes,"grouped_payload_bytes":groups.bytes(),
        "co_resident_weight_payload_bytes":dense_bytes+groups.bytes(),
        "setup_ms":{"verified_source_read_decode":load_ms,"builder_weight_copy":copy_ms,"group_build":build_ms},
        "accuracy_passed":pass,"accuracy":accuracy,"windows":windows}),
    )
}
fn run(root: &Path, maximum: usize, cloud: bool) -> Result<Value> {
    if !(1..=16).contains(&maximum) {
        return Err("expert limit must be 1..16".into());
    }
    let (bytes, manifest) = read_manifest(root)?;
    guard(&manifest, cloud)?;
    let catalog = RealCatalog::open(root, SOURCE, 0)?;
    let shape = catalog.shape();
    let mut digest = Sha256::new();
    digest.update(b"mesh-real-swiglu-f32-catalog-v1");
    digest.update(&bytes);
    if <[u8; 32]>::from(digest.finalize()) != catalog.model_id() {
        return Err("catalog changed during admission".into());
    }
    if shape.input > 2048 || shape.hidden > 2048 || shape.input * shape.hidden * 12 > DECODED {
        return Err("benchmark shape/payload bound".into());
    }
    let present = catalog.expert_ids();
    let start = Instant::now();
    let mut records = Vec::new();
    for id in present.iter().take(maximum) {
        records.push(expert(root, *id, &manifest, shape.input, shape.hidden)?);
    }
    let pass = records.iter().all(|r| r["accuracy_passed"] == true);
    Ok(
        json!({"schema":"mesh-catalog-distributive-bench-v1","model":manifest["model"],"revision":manifest["revision"],
        "declared_experts":shape.experts,"materialized_experts":present.len(),"measured_experts":records.len(),
        "complete_model_coverage":records.len()==shape.experts,"precision":"decoded f32; exact coefficient grouping; no new quantization",
        "input_vectors":VECTORS,"input_kind":"deterministic synthetic vectors, not Transformer activations",
        "rounds":ROUNDS,"iterations":ITERATIONS,"kernel_threads":1,"order":"ABBA/BAAB alternating per round",
        "tolerance":{"absolute":1e-5,"relative":2e-4},"accuracy_reference":"same decoded expert, Rust scalar reference; not independent PyTorch or generation",
        "all_accuracy_checks_passed":pass,"timing_boundary":"resident full SwiGLU calls including output/workspace allocations; excludes source/builder/probes; both representations co-resident; caches/load uncontrolled",
        "payload_limits":{"source":SOURCE,"decoded":DECODED,"grouped":GROUPED,"scope":"logical payload, not RSS or allocator cap"},
        "source_sha256":{"example":hash(include_str!("catalog-distributive-bench.rs")),"groups":hash(include_str!("stack_support/exact_reuse.rs"))},
        "expert_loop_seconds":start.elapsed().as_secs_f64(),"experts":records}),
    )
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--help"] {
        println!(
            "catalog-distributive-bench CATALOG MAX_EXPERTS [--cloud-lab]\nMAX_EXPERTS 1..16; authored files local, pretrained only dedicated cloud. Read-only, JSON stdout. Five paired rounds, sixteen calls/window, eight synthetic inputs. No runtime defaults changed."
        );
        return Ok(());
    }
    if !(2..=3).contains(&args.len()) || args.len() == 3 && args[2] != "--cloud-lab" {
        return Err("usage: catalog-distributive-bench CATALOG MAX_EXPERTS [--cloud-lab]".into());
    }
    println!(
        "{}",
        run(Path::new(&args[0]), args[1].parse()?, args.len() == 3)?
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn accuracy_reports_failure_without_relaxing_tolerance() {
        assert!(compare(&[0.], &[1.]).unwrap().1 > 1.);
        assert!(compare(&[0.], &[f32::NAN]).is_err());
        assert!(compare(&[0.], &[]).is_err());
    }
    #[test]
    fn inputs_change_and_work_is_bounded_before_source_access() {
        assert_ne!(input(64, 0), input(64, 1));
        for limit in [0, 17] {
            assert!(run(Path::new("not-opened"), limit, false).is_err());
        }
        assert!(guard(&json!({"model":"pretrained"}), false).is_err());
        assert!(guard(&json!({"model":"authored-unit"}), false).is_ok());
    }
}
