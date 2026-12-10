use mesh_engine::{BlockedBackend, ComputeBackend, Config, MatrixBackend, Model, ReferenceBackend};
use std::{collections::HashSet, hint::black_box, time::Instant};
const HELP: &str = "Usage: mesh-cli <run-local|bench> [OPTIONS]\n--experts N (32) --top-k N (2) --input-size N (64) --hidden-size N (256)\n--seed N (42) --memory-budget-mib N (256) --backend reference|blocked|matrix\n--iterations N (100; maximum 100000) --help\nJSON output; weight_bytes is payload, not RSS. Budget estimates one reference/blocked inference; matrix packing is extra.";
fn run() -> Result<(), String> {
    if matches!(
        std::env::args().nth(1).as_deref(),
        Some("prepare-cache" | "run-cached" | "bench-cached" | "trace-cached")
    ) {
        return cached::run();
    }
    let mut args = std::env::args().skip(1);
    let command = args.next().ok_or("missing command; use --help")?;
    if command == "--help" || command == "-h" {
        println!(
            "{HELP}\nSSD commands: prepare-cache, run-cached, bench-cached, trace-cached; use COMMAND --help."
        );
        return Ok(());
    }
    if command != "run-local" && command != "bench" {
        return Err(format!("unknown command: {command}"));
    }
    let mut config = Config {
        memory_budget_bytes: 256 * 1024 * 1024,
        ..Config::default()
    };
    let mut backend_name = String::from("reference");
    let mut iterations = 100_usize;
    let mut seen = HashSet::new();
    while let Some(flag) = args.next() {
        if flag == "--help" || flag == "-h" {
            println!("{HELP}");
            return Ok(());
        }
        if !seen.insert(flag.clone()) {
            return Err(format!("duplicate option: {flag}"));
        }
        if !matches!(
            flag.as_str(),
            "--experts"
                | "--top-k"
                | "--input-size"
                | "--hidden-size"
                | "--seed"
                | "--memory-budget-mib"
                | "--backend"
                | "--iterations"
        ) {
            return Err(format!("unknown option: {flag}"));
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        if flag == "--backend" {
            if !matches!(value.as_str(), "reference" | "blocked" | "matrix") {
                return Err("backend must be reference, blocked or matrix".into());
            }
            backend_name = value;
            continue;
        }
        if flag == "--seed" {
            config.seed = value
                .parse()
                .map_err(|_| "seed must be an unsigned integer")?;
            continue;
        }
        let value: usize = value
            .parse()
            .map_err(|_| format!("{flag} requires an unsigned integer"))?;
        if value == 0 {
            return Err(format!("{flag} must be positive"));
        }
        match flag.as_str() {
            "--experts" => config.experts = value,
            "--top-k" => config.top_k = value,
            "--input-size" => config.input_size = value,
            "--hidden-size" => config.hidden_size = value,
            "--memory-budget-mib" => {
                config.memory_budget_bytes = value
                    .checked_mul(1024 * 1024)
                    .ok_or("memory budget overflow")?
            }
            "--iterations" => {
                if value > 100_000 {
                    return Err("iterations must be at most 100000".into());
                }
                iterations = value;
            }
            _ => unreachable!(),
        }
    }
    let backend: Box<dyn ComputeBackend> = match backend_name.as_str() {
        "blocked" => Box::new(BlockedBackend),
        "matrix" => Box::new(MatrixBackend),
        _ => Box::new(ReferenceBackend),
    };
    let start = Instant::now();
    let model = Model::new(config).map_err(|e| e.to_string())?;
    let init = start.elapsed().as_secs_f64() * 1e6;
    let input = model.input();
    let c = model.config();
    let metadata = format!(
        "\"backend\":\"{}\",\"experts\":{},\"top_k\":{},\"input_size\":{},\"hidden_size\":{},\"seed\":{},\"weight_bytes\":{},\"estimated_reference_peak_bytes\":{},\"memory_budget_bytes\":{},\"initialization_us\":{}",
        backend.name(),
        c.experts,
        c.top_k,
        c.input_size,
        c.hidden_size,
        c.seed,
        model.resident_bytes(),
        model.estimated_peak_bytes(),
        c.memory_budget_bytes,
        init
    );
    if command == "run-local" {
        let start = Instant::now();
        let output = model
            .infer(&input, backend.as_ref())
            .map_err(|e| e.to_string())?;
        let elapsed = start.elapsed().as_secs_f64() * 1e6;
        let routes = model.routes(&input).map_err(|e| e.to_string())?;
        let routes = routes
            .iter()
            .map(|r| format!("{{\"expert\":{},\"weight\":{}}}", r.expert, r.weight))
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "{{\"command\":\"run-local\",{metadata},\"inference_us\":{elapsed},\"input\":[{}],\"routes\":[{routes}],\"output\":[{}]}}",
            array(&input),
            array(&output)
        );
    } else {
        for _ in 0..3 {
            black_box(
                model
                    .infer(black_box(&input), backend.as_ref())
                    .map_err(|e| e.to_string())?,
            );
        }
        let (mut total, mut min, mut max) = (0.0_f64, f64::MAX, 0.0_f64);
        for _ in 0..iterations {
            let start = Instant::now();
            black_box(
                model
                    .infer(black_box(&input), backend.as_ref())
                    .map_err(|e| e.to_string())?,
            );
            let time = start.elapsed().as_secs_f64();
            total += time;
            min = min.min(time);
            max = max.max(time);
        }
        let mean = total / iterations as f64;
        let throughput = if mean > 0. { 1. / mean } else { 0. };
        println!(
            "{{\"command\":\"bench\",{metadata},\"iterations\":{iterations},\"warmup_iterations\":3,\"mean_us\":{},\"min_us\":{},\"max_us\":{},\"inferences_per_second\":{throughput},\"precision\":\"f32\",\"quantization\":\"none\"}}",
            mean * 1e6,
            min * 1e6,
            max * 1e6
        );
    }
    Ok(())
}
fn array(v: &[f32]) -> String {
    v.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}
fn main() {
    if let Err(e) = run() {
        eprintln!("mesh-cli: {e}");
        std::process::exit(2);
    }
}
mod cached;
