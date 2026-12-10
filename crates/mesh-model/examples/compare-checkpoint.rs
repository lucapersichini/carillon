//! Development comparator. Runtime has no Python or JSON oracle dependency.
use mesh_engine::gated::{GatedExpert, RoutingNormalization, route};
use mesh_model::{Checkpoint, Result};
use serde_json::{Value, json};
use std::{fs::File, io::Read, path::Path, time::Instant};

fn array(value: &Value) -> Result<Vec<f32>> {
    value
        .as_array()
        .ok_or("expected array")?
        .iter()
        .map(|v| {
            let n = v.as_f64().ok_or("expected number")? as f32;
            if !n.is_finite() {
                return Err("nonfinite oracle number".into());
            }
            Ok(n)
        })
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: compare-checkpoint BUNDLE SHA256 ORACLE_JSON".into());
    }
    let mut expected = [0_u8; 32];
    if args[1].len() != 64 || !args[1].is_ascii() {
        return Err("invalid SHA256 hex".into());
    }
    for (i, byte) in expected.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&args[1][i * 2..i * 2 + 2], 16)?;
    }
    let mut oracle_bytes = Vec::new();
    File::open(&args[2])?
        .take(1024 * 1024 + 1)
        .read_to_end(&mut oracle_bytes)?;
    if oracle_bytes.len() > 1024 * 1024 {
        return Err("oracle JSON limit exceeded".into());
    }
    let oracle: Value = serde_json::from_slice(&oracle_bytes)?;
    let names: Vec<&str> = oracle["names"]
        .as_array()
        .ok_or("missing names")?
        .iter()
        .map(|n| n.as_str().ok_or("invalid name"))
        .collect::<std::result::Result<_, _>>()?;
    if names.len() != 4 || oracle["normalization"] != "full-softmax" {
        return Err("unsupported oracle schema".into());
    }
    let start = Instant::now();
    let checkpoint = Checkpoint::open(Path::new(&args[0]), expected, 32 * 1024 * 1024)?;
    let mut matrices = checkpoint.matrices(&names, 32 * 1024 * 1024)?;
    let router = matrices.pop().ok_or("missing router")?;
    let down = matrices.pop().ok_or("missing down")?;
    let up = matrices.pop().ok_or("missing up")?;
    let gate = matrices.pop().ok_or("missing gate")?;
    let decoded_bytes =
        (gate.data().len() + up.data().len() + down.data().len() + router.data().len()) * 4;
    let expert = GatedExpert::new(gate, up, down)?;
    let loading_ms = start.elapsed().as_secs_f64() * 1000.;
    let samples = oracle["samples"].as_array().ok_or("missing samples")?;
    if samples.is_empty() || samples.len() > 16 {
        return Err("invalid sample count".into());
    }
    let mut reports = Vec::new();
    for sample in samples {
        let input = array(&sample["input"])?;
        let expected_output = array(&sample["output"])?;
        let expected_routes = sample["routes"]
            .as_array()
            .ok_or("missing expected routes")?;
        let start = Instant::now();
        let actual = expert.execute(&input, 1024 * 1024)?;
        let routes = route(
            &router,
            &input,
            expected_routes.len(),
            RoutingNormalization::FullSoftmax,
            1024 * 1024,
        )?;
        let execution_ms = start.elapsed().as_secs_f64() * 1000.;
        if actual.len() != expected_output.len() {
            return Err("oracle output length mismatch".into());
        }
        let mut max_error = 0_f64;
        for (&actual, &expected) in actual.iter().zip(&expected_output) {
            let error = (actual as f64 - expected as f64).abs();
            max_error = max_error.max(error);
            if error > 1e-5 + 1e-4 * (expected as f64).abs() {
                return Err(format!("expert oracle mismatch: {error}").into());
            }
        }
        let mut max_route_error = 0_f64;
        for (actual, expected) in routes.iter().zip(expected_routes) {
            if expected["expert"].as_u64() != Some(actual.expert as u64) {
                return Err("router expert selection mismatch".into());
            }
            let expected_weight = expected["weight"].as_f64().ok_or("missing route weight")?;
            let error = (actual.weight as f64 - expected_weight).abs();
            max_route_error = max_route_error.max(error);
            if error > 1e-6 + 1e-4 * expected_weight.abs() {
                return Err("router weight mismatch".into());
            }
        }
        reports.push(json!({"sample":sample["name"],"execution_ms":execution_ms,
            "output_elements":actual.len(),"max_abs_error":max_error,
            "max_route_abs_error":max_route_error,"route_ids":routes.iter().map(|r|r.expert).collect::<Vec<_>>()}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"status":"passed","source_bytes":checkpoint.source_bytes(),
        "decoded_payload_bytes":decoded_bytes,"loading_ms":loading_ms,"samples":reports})
        )?
    );
    Ok(())
}
