//! Explicit cloud-only full-checkpoint experiment, not a production chat CLI.
use mesh_model::{CatalogProvider, GenerationLimits, GreedyModel, RealCatalog, Result};
use mesh_peer::tls::TlsTransport;
use serde_json::json;
use std::{path::Path, time::Instant};
// Shared fixture helpers contain unused comparison routines in this loader.
#[allow(dead_code)]
#[path = "../../../crates/mesh-model/examples/stack_support/bundles.rs"]
mod bundles;
#[path = "multi_support/config.rs"]
mod configuration;
#[path = "multi_support/dispatch.rs"]
mod dispatch;
// Cloud arguments are stricter; only the endpoint helpers are reused.
#[path = "cloud_support/cpu.rs"]
mod cpu;
#[path = "cloud_support/diagnostic.rs"]
mod diagnostic;
#[allow(dead_code)]
#[path = "session_support/lab_network.rs"]
mod lab_network;
#[path = "cloud_support/model.rs"]
mod model;
#[path = "multi_support/remote.rs"]
mod remote;
fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{}", diagnostic::record(error.as_ref()));
            std::process::ExitCode::FAILURE
        }
    }
}
fn run() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.len() == 1 && a[0] == "--cpu-capabilities" {
        println!("{}", cpu::capabilities());
        return Ok(());
    }
    if !(7..=14).contains(&a.len())
        || a[6] != "--cloud-lab"
        || !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("cloud-only: ROOT PROMPT NEW_TOKENS local|serial|parallel IDENTITY CONFIG --cloud-lab [--cpu-backend reference|matrix|faer|auto] [--expert-cache-mib 64..4096] [--profile-experts] [--source-buffer-reuse on|off]; requires owned Linux pilot and MESH_MOE_CLOUD_LAB=1".into());
    }
    let steps: usize = a[2].parse()?;
    if !(1..=4).contains(&steps) || !matches!(a[3].as_str(), "local" | "serial" | "parallel") {
        return Err("cloud experiment requires1..4 tokens and explicit dispatch".into());
    }
    let policy = cpu::parse(&a[7..], &a[3])?;
    let root = Path::new(&a[0]);
    let clock = Instant::now();
    let mut loaded = model::Model::open(root)?;
    loaded.stack.set_projection_kernel(policy.projection);
    loaded.head.set_projection_kernel(policy.projection);
    let prompt = loaded.tokenizer.encode(&a[1], false)?;
    let mut catalog = RealCatalog::open(root, 33 * 1024 * 1024, policy.cache_bytes)?;
    catalog.set_profiling(policy.profile_experts);
    catalog.set_source_buffer_reuse(policy.source_buffer_reuse);
    let init_ms = clock.elapsed().as_secs_f64() * 1000.;
    let greedy = GreedyModel::new(&loaded.embeddings, &loaded.stack, &loaded.head)?;
    let limits = GenerationLimits {
        max_new_tokens: steps,
        eos_token: Some(50279),
        cache_bytes: 32 * 1024 * 1024,
        stack_workspace_bytes: 256 * 1024 * 1024,
        embedding_bytes: 1024 * 1024,
        head_workspace_bytes: 4 * 1024 * 1024,
    };
    let mut records = Vec::new();
    let mut stats = dispatch::Stats::default();
    let mut routes = Vec::new();
    let start = Instant::now();
    let mut previous = start;
    let mut observe = |step: usize, logits: &[f32], id: u32| {
        let elapsed_ms = previous.elapsed().as_secs_f64() * 1000.;
        records.push(json!({"step":step,"token":id,"logits":logits,"wall_ms":elapsed_ms}));
        previous = Instant::now();
        Ok(())
    };
    let mut network = json!(null);
    let mut selected_expert_backend = format!("F32({:?})", policy.expert);
    let output = if policy.auto_experts {
        if catalog.shape().experts != loaded.stack.layer_count() * 64
            || catalog.shape().input != loaded.head.hidden_size()
        {
            return Err("generation/catalog topology mismatch".into());
        }
        let mut provider = CatalogProvider::new(catalog, 64, 64 * 1024)?;
        selected_expert_backend = format!("{:?}", provider.selected_backend());
        let result = greedy.generate(
            &prompt,
            limits,
            |layer, ids, input| {
                routes.push(json!({"layer":layer,"ids":ids}));
                provider.execute_group(layer, ids, input)
            },
            &mut observe,
        );
        catalog = provider.into_catalog();
        result?
    } else if a[3] == "local" {
        greedy.generate(
            &prompt,
            limits,
            |layer, ids, input| {
                routes.push(json!({"layer":layer,"ids":ids}));
                ids.iter()
                    .map(|id| catalog.execute_with_kernel(layer * 64 + id, input, policy.expert))
                    .collect()
            },
            &mut observe,
        )?
    } else {
        let (mode, workers) = configuration::config(Path::new(&a[5]), true)?;
        let tls = workers
            .iter()
            .map(|w| {
                TlsTransport::load(
                    &Path::new(&a[4]).join("cert.der"),
                    &Path::new(&a[4]).join("key.der"),
                    &w.trust,
                )
            })
            .collect::<std::io::Result<Vec<_>>>()?;
        if tls[0].trusted_id() == tls[1].trusted_id() {
            return Err("distinct peers required".into());
        }
        let mut first = remote::Lane::open(root, &tls[0], workers[0].address, &mode, 0)?;
        let mut second = match remote::Lane::open(root, &tls[1], workers[1].address, &mode, 2) {
            Ok(v) => v,
            Err(e) => {
                let _ = first.disconnect();
                return Err(e);
            }
        };
        let result = greedy.generate(
            &prompt,
            limits,
            |layer, ids, input| {
                routes.push(json!({"layer":layer,"ids":ids}));
                dispatch::execute(
                    ids,
                    input.len(),
                    a[3] == "parallel",
                    |id| catalog.execute_with_kernel(layer * 64 + id, input, policy.expert),
                    |id| first.execute(layer, id, input),
                    |id| second.execute(layer, id, input),
                    &mut stats,
                )
            },
            &mut observe,
        );
        let c1 = first.disconnect();
        let c2 = second.disconnect();
        network = json!({"transport":mode,"calls":[first.calls,second.calls],"invocation_ms":[first.invocation_ms,second.invocation_ms],"transport_stats":[first.transport_stats()?,second.transport_stats()?]});
        let output = result?;
        c1?;
        c2?;
        output
    };
    let cache = catalog.metrics();
    let peak_rss_kib = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|line| line.starts_with("VmHWM:"))
                .and_then(|line| line.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
        });
    println!(
        "{}",
        serde_json::to_string(
            &json!({"schema":"mesh-cloud-generation-v1","prompt_tokens":prompt,
        "generated_tokens":output.tokens,"text":loaded.tokenizer.decode(&output.tokens,true)?,
        "context_tokens":output.context_tokens,"eos":output.reached_eos,"dispatch":a[3],"steps":records,
        "route_trace":routes,"cpu_backend":policy.name,"kernel_threads":1,"cache_budget_bytes":policy.cache_bytes,
        "selected_expert_backend":selected_expert_backend,"dense_backend":format!("{:?}",policy.projection),
        "catalog_model_id":catalog.model_id().iter().map(|b|format!("{b:02x}")).collect::<String>(),
        "cache_entry_limit":catalog.cache_entry_limit(),"source_buffer_reuse":policy.source_buffer_reuse,"source_buffer_capacity":catalog.source_buffer_capacity(),
        "dense_bytes":loaded.dense_bytes,"initialization_ms":init_ms,"wall_ms":start.elapsed().as_secs_f64()*1000.,
        "expert_profile":cpu::profile_report(catalog.profile()),
        "network":network,"groups":if a[3]=="local" {json!(null)} else {stats.report()},"peak_rss_kib":peak_rss_kib,"coordinator_cache":{"hits":cache.hits,"misses":cache.misses,"evictions":cache.evictions,"resident_bytes":cache.resident_bytes,"peak_resident_bytes":cache.peak_resident_bytes}})
        )?
    );
    Ok(())
}
