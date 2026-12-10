use super::*;
use mesh_storage::{CacheStats, CachedModel, DiskStore};
use std::path::PathBuf;
pub fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap();
    let mut config = Config {
        memory_budget_bytes: 256 * 1024 * 1024,
        ..Config::default()
    };
    let mut path = None;
    let mut cache_budget = 16 * 1024 * 1024;
    let mut disk_budget = 1024_u64 * 1024 * 1024;
    let mut iterations = 100;
    let mut trace_start = 0usize;
    let mut ownership = "all".to_owned();
    let mut backend_name = "reference".to_owned();
    let mut seen = HashSet::new();
    while let Some(flag) = args.next() {
        if flag == "--help" {
            println!(
                "Usage: mesh-cli prepare-cache|run-cached|bench-cached|trace-cached --cache-dir NEW_OR_EXISTING_DIR [--cache-budget-mib 16] [--memory-budget-mib 256] [--backend reference|blocked|matrix] [--iterations 100]\ntrace-cached: --iterations 1..256 --trace-start 0..4095; end index <=4096. prepare-cache: --owned-parity all|even|odd|none; also accepts --experts --top-k --input-size --hidden-size --seed --disk-budget-mib; existing stores use manifest dimensions. Cache budget covers expert payload only."
            );
            return Ok(());
        }
        if !seen.insert(flag.clone()) {
            return Err(format!("duplicate option: {flag}"));
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        if flag == "--owned-parity" && command == "prepare-cache" {
            if !matches!(value.as_str(), "all" | "even" | "odd" | "none") {
                return Err("invalid owned parity".into());
            }
            ownership = value;
            continue;
        }
        if flag == "--trace-start" && command == "trace-cached" {
            trace_start = value.parse().map_err(|_| "invalid trace start")?;
            continue;
        }
        if flag == "--cache-dir" {
            path = Some(PathBuf::from(value));
            continue;
        }
        if flag == "--backend" && command != "prepare-cache" {
            if !matches!(value.as_str(), "reference" | "blocked" | "matrix") {
                return Err("invalid backend".into());
            }
            backend_name = value;
            continue;
        }
        let prepare = command == "prepare-cache";
        if !matches!(
            flag.as_str(),
            "--memory-budget-mib" | "--cache-budget-mib" | "--iterations"
        ) && !(prepare
            && matches!(
                flag.as_str(),
                "--experts"
                    | "--top-k"
                    | "--input-size"
                    | "--hidden-size"
                    | "--seed"
                    | "--disk-budget-mib"
            ))
        {
            return Err(format!("unsupported option for {command}: {flag}"));
        }
        if flag == "--seed" {
            config.seed = value.parse().map_err(|_| "invalid seed")?;
            continue;
        }
        let n: usize = value
            .parse()
            .map_err(|_| format!("invalid integer: {flag}"))?;
        if n == 0 {
            return Err(format!("{flag} must be positive"));
        }
        let mib = || n.checked_mul(1024 * 1024).ok_or("budget overflow");
        match flag.as_str() {
            "--experts" => config.experts = n,
            "--top-k" => config.top_k = n,
            "--input-size" => config.input_size = n,
            "--hidden-size" => config.hidden_size = n,
            "--memory-budget-mib" => config.memory_budget_bytes = mib()?,
            "--cache-budget-mib" if !prepare => cache_budget = mib()?,
            "--disk-budget-mib" => disk_budget = mib()? as u64,
            "--iterations"
                if matches!(command.as_str(), "bench-cached" | "trace-cached") && n <= 100_000 =>
            {
                iterations = n
            }
            _ => return Err(format!("unsupported option/value for {command}: {flag}")),
        }
    }
    let path = path.ok_or("--cache-dir is required")?;
    if command == "trace-cached"
        && (iterations > 256
            || trace_start
                .checked_add(iterations)
                .is_none_or(|end| end > 4096))
    {
        return Err("trace requires <=256 samples within indices 0..4096".into());
    }
    let start = Instant::now();
    if command == "prepare-cache" {
        if config.experts > 4096 {
            return Err("too many experts".into());
        }
        let owned: Vec<_> = (0..config.experts)
            .filter(|id| match ownership.as_str() {
                "even" => id % 2 == 0,
                "odd" => id % 2 == 1,
                "none" => false,
                _ => true,
            })
            .collect();
        let store = if ownership == "all" {
            DiskStore::create(&path, config, disk_budget)
        } else {
            DiskStore::create_subset(&path, config, disk_budget, &owned)
        }
        .map_err(|e| e.to_string())?;
        println!(
            "{{\"command\":\"prepare-cache\",\"experts\":{},\"owned_experts\":{:?},\"expert_payload_bytes\":{},\"preparation_us\":{}}}",
            store.config().experts,
            owned,
            store.expert_payload_bytes(),
            start.elapsed().as_secs_f64() * 1e6
        );
        return Ok(());
    }
    let model = CachedModel::open(&path, cache_budget, config.memory_budget_bytes)
        .map_err(|e| e.to_string())?;
    let backend: Box<dyn ComputeBackend> = match backend_name.as_str() {
        "matrix" => Box::new(MatrixBackend),
        "blocked" => Box::new(BlockedBackend),
        _ => Box::new(ReferenceBackend),
    };
    if command == "trace-cached" {
        let initialization_us = start.elapsed().as_secs_f64() * 1e6;
        let model_id = model
            .model_id()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        for index in trace_start..trace_start + iterations {
            let started = Instant::now();
            let input =
                mesh_engine::trace_input(model.config(), index).map_err(|e| e.to_string())?;
            let routes = model.routes(&input).map_err(|e| e.to_string())?;
            let output = model
                .infer(&input, backend.as_ref())
                .map_err(|e| format!("trace input {index}: {e}"))?;
            let elapsed_us = started.elapsed().as_secs_f64() * 1e6;
            println!(
                "{{\"command\":\"trace-cached\",\"trace_version\":1,\"input_index\":{index},\"model_id\":\"{model_id}\",\"initialization_us\":{initialization_us},\"elapsed_us\":{elapsed_us},\"routes\":{:?},\"cache\":{},\"output\":[{}]}}",
                routes.iter().map(|route| route.expert).collect::<Vec<_>>(),
                stats_json(model.cache().stats().map_err(|e| e.to_string())?),
                array(&output)
            );
        }
        return Ok(());
    }
    let input = model.input();
    let initialization_us = start.elapsed().as_secs_f64() * 1e6;
    let start = Instant::now();
    let output = model
        .infer(&input, backend.as_ref())
        .map_err(|e| e.to_string())?;
    let cold_us = start.elapsed().as_secs_f64() * 1e6;
    let cold_stats = model.cache().stats().map_err(|e| e.to_string())?;
    let mut warm_us = 0.;
    let mut warm_samples_us = Vec::new();
    if command == "bench-cached" {
        warm_samples_us.reserve(iterations);
        for _ in 0..iterations {
            let start = Instant::now();
            black_box(
                model
                    .infer(black_box(&input), backend.as_ref())
                    .map_err(|e| e.to_string())?,
            );
            warm_samples_us.push(start.elapsed().as_secs_f64() * 1e6);
        }
        warm_us = warm_samples_us.iter().sum::<f64>() / iterations as f64;
    }
    let stats = model.cache().stats().map_err(|e| e.to_string())?;
    let c = model.config();
    println!(
        "{{\"command\":\"{command}\",\"backend\":\"{}\",\"experts\":{},\"input_size\":{},\"hidden_size\":{},\"cache_budget_bytes\":{cache_budget},\"initialization_us\":{initialization_us},\"ram_cache_cold_us\":{cold_us},\"warm_mean_us\":{warm_us},\"warm_samples_us\":{warm_samples_us:?},\"iterations\":{},\"cold_loads\":{},\"cache\":{},\"output\":[{}]}}",
        backend.name(),
        c.experts,
        c.input_size,
        c.hidden_size,
        if command == "bench-cached" {
            iterations
        } else {
            0
        },
        cold_stats.loads,
        stats_json(stats),
        array(&output)
    );
    Ok(())
}
fn stats_json(s: CacheStats) -> String {
    format!(
        "{{\"hits\":{},\"misses\":{},\"loads\":{},\"load_errors\":{},\"evictions\":{},\"busy\":{},\"bytes_read\":{},\"resident_bytes\":{},\"peak_payload_bytes\":{}}}",
        s.hits,
        s.misses,
        s.loads,
        s.load_errors,
        s.evictions,
        s.busy,
        s.bytes_read,
        s.resident_bytes,
        s.peak_payload_bytes
    )
}
