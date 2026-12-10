//! Cloud-only capacity experiment. Dense weights stay on the coordinating peer.
use mesh_engine::{ProjectionKernel, ReferenceBackend};
use mesh_model::{ExpertPolicy, GenerationLimits, GreedyModel, RealCatalog, Result};
use mesh_peer::{
    Peer,
    tls::{TlsPeerSet, certificate_id},
};
use serde_json::{Value, json};
use std::{path::Path, sync::Mutex, time::Instant};
#[allow(dead_code)]
#[path = "../../../crates/mesh-model/examples/stack_support/bundles.rs"]
mod bundles;
#[path = "resident_support/config.rs"]
mod configuration;
#[path = "resident_support/dispatch.rs"]
mod dispatch;
#[allow(dead_code)]
#[path = "session_support/lab_network.rs"]
mod lab_network;
#[path = "cloud_support/model.rs"]
mod model;
#[path = "resident_support/remote.rs"]
mod remote;
#[path = "resident_support/report.rs"]
mod report;
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.len() != 8
        || a[7] != "--cloud-lab"
        || !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("cloud-only: ROOT PROMPT NEW_TOKENS offload|resident|distributed IDENTITY CONFIG CACHE_MIB --cloud-lab; owned Linux pilot required".into());
    }
    let steps: usize = a[2].parse()?;
    let mib: usize = a[6].parse()?;
    if !(1..=32).contains(&steps)
        || !(64..=16384).contains(&mib)
        || !matches!(a[3].as_str(), "offload" | "resident" | "distributed")
    {
        return Err("invalid bounded resident generation arguments".into());
    }
    let mode = &a[3];
    let root = Path::new(&a[0]);
    let init = Instant::now();
    // The resident layout (laboratory selection, ADR 0069) applies to every weight loaded from here on.
    report::resident_layout_override()?;
    let profiled = report::dense_profile_override()?;
    // Product behavior: dense weights keep the original BF16 words. The laboratory override
    // MESH_LAB_DENSE_F32 widens them to F32, only to attribute the gain (guarded by --cloud-lab).
    let mut loaded =
        model::Model::open_dense(root, std::env::var_os("MESH_LAB_DENSE_F32").is_none())?;
    // Product behavior: the default kernel picks its dense threads from the CPUs this process may
    // use. The override exists only for attribution in the owned-cloud pilot (guarded by --cloud-lab).
    let dense_kernel = match std::env::var("MESH_LAB_DENSE_THREADS") {
        Ok(v) => ProjectionKernel::faer_threads(v.parse()?)?,
        Err(_) => ProjectionKernel::Faer,
    };
    let dense_threads = dense_kernel.dense_threads();
    // Experts use up to four threads, bounded by the CPUs available (ADR 0095); the
    // override MESH_LAB_EXPERT_THREADS only attributes gains.
    report::expert_thread_override()?;
    report::dense_handoff_override()?;
    let pipelined = report::requests_pipelined()?;
    // Distributed generation computes the vocabulary head by row shards on the owners; the
    // laboratory control MESH_LAB_LOCAL_HEAD keeps it on this peer.
    let sharded_head = mode == "distributed" && !report::local_head()?;
    loaded.stack.set_projection_kernel(dense_kernel);
    loaded.head.set_projection_kernel(dense_kernel);
    let prompt = loaded.tokenizer.encode(&a[1], false)?;
    if prompt.len() > 64 {
        return Err("resident pilot prompt bound is64 tokens".into());
    }
    let mut catalog = RealCatalog::open(
        root,
        33 * 1024 * 1024,
        mib.checked_mul(1024 * 1024).ok_or("budget overflow")?,
    )?;
    catalog.set_profiling(true);
    if catalog.shape().experts != loaded.spec.total_experts()
        || loaded.stack.layer_count() != loaded.spec.layers
        || catalog.shape().input != loaded.head.hidden_size()
    {
        return Err("resident pilot expects the verified topology of the pinned model".into());
    }
    // Flat expert ids run layer after layer: `layer * per_layer + expert`.
    let per_layer = loaded.spec.experts;
    let configuration = if mode == "distributed" {
        Some(configuration::load(Path::new(&a[5]), true)?)
    } else {
        None
    };
    let own_cert = Path::new(&a[4]).join("cert.der");
    let own_key = Path::new(&a[4]).join("key.der");
    let trust = configuration.as_ref().map_or_else(
        || vec![own_cert.clone()],
        |c| c.workers.iter().map(|w| w.trust.clone()).collect(),
    );
    let pool = TlsPeerSet::load(&own_cert, &own_key, &trust)?;
    if mode == "distributed" && pool.len() != 3 {
        return Err("three distinct pinned workers required".into());
    }
    let ids = catalog
        .expert_ids()
        .into_iter()
        .filter(|id| mode != "distributed" || id % 4 == 0)
        .collect();
    let dense_init_ms = init.elapsed().as_secs_f64() * 1000.;
    let preload = Instant::now();
    let peer = if mode == "offload" {
        Peer::with_real_experts_policy(catalog, ids, pool.server_transport(), ExpertPolicy::Auto)?
    } else {
        Peer::with_resident_real_experts(catalog, ids, pool.server_transport(), ExpertPolicy::Auto)?
    };
    let preload_ms = preload.elapsed().as_secs_f64() * 1000.;
    let before = report::peer(&peer)?;
    let greedy = GreedyModel::new(&loaded.embeddings, &loaded.stack, &loaded.head)?;
    let limits = GenerationLimits {
        max_new_tokens: steps,
        eos_token: loaded.spec.eos_token,
        cache_bytes: 32 * 1024 * 1024,
        stack_workspace_bytes: 256 * 1024 * 1024,
        embedding_bytes: 1024 * 1024,
        head_workspace_bytes: 4 * 1024 * 1024,
    };
    let mut records = Vec::new();
    let mut routes = Vec::new();
    let mut stats = dispatch::Stats::default();
    let mut network = Value::Null;
    let (mut head_ms, mut head_calls) = (0_f64, 0_usize);
    let mut record_ms = 0_f64;
    let mut run = |lanes: Option<&mut [remote::Lane<'_>; 3]>| -> Result<_> {
        let start = Instant::now();
        let mut previous = start;
        let mut observe = |step: usize, logits: &[f32], id: u32| {
            let clock = Instant::now();
            records.push(report::step(
                step,
                steps,
                id,
                logits,
                previous.elapsed().as_secs_f64() * 1000.,
            ));
            record_ms += clock.elapsed().as_secs_f64() * 1000.;
            previous = Instant::now();
            Ok(())
        };
        let output = match lanes {
            Some([one, two, three]) => {
                // Experts and the sharded head both use the lanes, one after the other.
                let lanes = [Mutex::new(one), Mutex::new(two), Mutex::new(three)];
                greedy.generate_with_head(
                    &prompt,
                    limits,
                    |layer, ids, input| {
                        routes.push(json!({"layer":layer,"ids":ids}));
                        dispatch::execute(
                            ids,
                            input.len(),
                            true,
                            |group| {
                                group
                                    .iter()
                                    .map(|id| {
                                        Ok(peer.model().execute_expert(
                                            layer * per_layer + id,
                                            input,
                                            &ReferenceBackend,
                                        )?)
                                    })
                                    .collect()
                            },
                            |group| {
                                lanes[0]
                                    .lock()
                                    .map_err(|_| "lane poisoned")?
                                    .execute_many(layer, group, input)
                            },
                            |group| {
                                lanes[1]
                                    .lock()
                                    .map_err(|_| "lane poisoned")?
                                    .execute_many(layer, group, input)
                            },
                            |group| {
                                lanes[2]
                                    .lock()
                                    .map_err(|_| "lane poisoned")?
                                    .execute_many(layer, group, input)
                            },
                            &mut stats,
                        )
                    },
                    |head, last| {
                        if !sharded_head {
                            return Ok(head.forward(last, limits.head_workspace_bytes)?);
                        }
                        let clock = Instant::now();
                        let one = |input: &[f32], rows: usize| -> Result<Vec<f32>> {
                            lanes[0]
                                .lock()
                                .map_err(|_| "head lane poisoned")?
                                .project_head_rows(input, rows)
                        };
                        let two = |input: &[f32], rows: usize| -> Result<Vec<f32>> {
                            lanes[1]
                                .lock()
                                .map_err(|_| "head lane poisoned")?
                                .project_head_rows(input, rows)
                        };
                        let three = |input: &[f32], rows: usize| -> Result<Vec<f32>> {
                            lanes[2]
                                .lock()
                                .map_err(|_| "head lane poisoned")?
                                .project_head_rows(input, rows)
                        };
                        let logits = remote::sharded_logits(
                            head,
                            last,
                            [&one, &two, &three],
                            limits.head_workspace_bytes,
                        )?;
                        head_ms += clock.elapsed().as_secs_f64() * 1000.;
                        head_calls += 1;
                        Ok(logits)
                    },
                    &mut observe,
                )
            }
            None => greedy.generate(
                &prompt,
                limits,
                |layer, ids, input| {
                    routes.push(json!({"layer":layer,"ids":ids}));
                    ids.iter()
                        .map(|id| {
                            Ok(peer.model().execute_expert(
                                layer * per_layer + id,
                                input,
                                &ReferenceBackend,
                            )?)
                        })
                        .collect()
                },
                &mut observe,
            ),
        }?;
        Ok((output, start.elapsed().as_secs_f64() * 1000.))
    };
    let (output, wall_ms) = if let Some(cfg) = &configuration {
        let transports = trust
            .iter()
            .map(|p| {
                Ok(pool
                    .get(&certificate_id(&std::fs::read(p)?))
                    .ok_or("missing pinned transport")?)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut lanes = [
            remote::Lane::open(
                &peer,
                transports[0],
                cfg.workers[0].address,
                &cfg.mode,
                1,
                per_layer,
            )?,
            remote::Lane::open(
                &peer,
                transports[1],
                cfg.workers[1].address,
                &cfg.mode,
                2,
                per_layer,
            )?,
            remote::Lane::open(
                &peer,
                transports[2],
                cfg.workers[2].address,
                &cfg.mode,
                3,
                per_layer,
            )?,
        ];
        for lane in lanes.iter_mut() {
            lane.pipelined = pipelined;
        }
        let result = run(Some(&mut lanes));
        network = json!({"transport":cfg.mode,"lanes":lanes.iter().map(|l|Ok(json!({"shard":l.shard,"calls":l.calls,"invocation_ms":l.invocation_ms,"transport":l.transport_stats()?}))).collect::<Result<Vec<_>>>()?});
        // Always close every transport, even if one drain fails. No cleanup is timed.
        let drained = lanes
            .iter()
            .map(|l| l.finish_sessions(cfg.sessions))
            .collect::<Vec<_>>();
        let result = result?;
        for d in drained {
            d?;
        }
        result
    } else {
        run(None)?
    };
    let after = report::peer(&peer)?;
    if mode != "offload" {
        for key in ["load_attempts", "misses", "evictions", "resident_bytes"] {
            if before["cache"][key] != after["cache"][key] {
                return Err("sealed coordinator cache changed during generation".into());
            }
        }
        for key in ["source_read", "sha256", "decode"] {
            if before["profile"][key] != after["profile"][key] {
                return Err("sealed coordinator performed expert I/O during generation".into());
            }
        }
    }
    println!(
        "{}",
        json!({"schema":"mesh-resident-generation-v1","mode":mode,"cpu_backend":"auto","kernel_threads":1,"dense_threads":dense_threads,"expert_threads":mesh_engine::bf16::expert_threads(),"dense_handoff":mesh_engine::bf16::dense_handoff(),"expert_requests":if pipelined {"pipelined"} else {"sequential"},"head_mode":if sharded_head {"sharded"} else {"local"},"head":{"calls":head_calls,"wall_ms":head_ms},"dense_weights":if loaded.dense_bf16 {"bf16"} else {"f32"},"dense_backend":"Faer","cache_budget_bytes":mib*1024*1024,"prompt_tokens":prompt,"generated_tokens":output.tokens,"text":loaded.tokenizer.decode(&output.tokens,true)?,"context_tokens":output.context_tokens,"eos":output.reached_eos,"steps":records,"route_trace":routes,"dense_bytes":loaded.dense_bytes,"dense_initialization_ms":dense_init_ms,"preload_ms":preload_ms,"wall_ms":wall_ms,"before":before,"after":after,"network":network,"groups":stats.report(),"profile":report::dense_profile_report(profiled,record_ms),"process":report::process_limits()})
    );
    Ok(())
}
