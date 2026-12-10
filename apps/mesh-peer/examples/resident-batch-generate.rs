//! Cloud-only capacity experiment: several sessions generated in lockstep (ADR 0072). One prompt per session; every
//! lockstep step advances all running sessions by one token, so the dense weights and the experts that several
//! sessions chose are read once for all of them. Afterwards each prompt is generated alone on the same peers and
//! its tokens and per-step logit hashes are compared with the batch, outside the timed window.
//! `ROOT SESSIONS NEW_TOKENS resident|distributed IDENTITY CONFIG CACHE_MIB --cloud-lab`
use mesh_engine::{ProjectionKernel, ReferenceBackend, Tensor};
use mesh_model::{
    ExpertPolicy, GenerationLimits, GreedyModel, MAX_BATCH_SESSIONS, RealCatalog, Result,
    TokenGroup,
};
use mesh_peer::{
    Peer,
    tls::{TlsPeerSet, certificate_id},
};
use serde_json::{Value, json};
use std::{cell::RefCell, path::Path, sync::Mutex, time::Instant};
#[allow(dead_code)]
#[path = "../../../crates/mesh-model/examples/stack_support/bundles.rs"]
mod bundles;
#[path = "resident_support/config.rs"]
mod configuration;
#[path = "resident_support/dispatch.rs"]
mod dispatch;
#[path = "resident_support/dispatch_tokens.rs"]
mod dispatch_tokens;
#[allow(dead_code)]
#[path = "session_support/lab_network.rs"]
mod lab_network;
#[path = "cloud_support/model.rs"]
mod model;
#[path = "resident_support/remote.rs"]
mod remote;
#[path = "resident_support/report.rs"]
mod report;

/// The first three are the prompts of the other pilot examples; the rest vary the routes, as users would.
const PROMPTS: [&str; 8] = [
    "The capital of France is",
    "Rust is a programming language",
    "One plus one equals",
    "Water boils at a temperature of",
    "In 1969 the first humans",
    "The largest planet in the solar system is",
    "Photosynthesis is the process by which",
    "A binary search tree is a data structure",
];

/// One generated token: its step, id, full logits and the milliseconds since the previous one of its session.
type Step = (usize, u32, Vec<f32>, f64);

/// Step records without their logits (only the hash), one per generated token.
fn records(steps: &[Step], total: usize) -> Vec<Value> {
    steps
        .iter()
        .map(|(step, id, logits, ms)| {
            let mut record = report::step(*step, total, *id, logits, *ms);
            if let Some(map) = record.as_object_mut() {
                map.remove("logits");
            }
            record
        })
        .collect()
}
fn hashes(records: &[Value]) -> Vec<Value> {
    records.iter().map(|r| r["logits_sha256"].clone()).collect()
}

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.len() != 8
        || a[7] != "--cloud-lab"
        || !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("cloud-only: ROOT SESSIONS NEW_TOKENS resident|distributed IDENTITY CONFIG CACHE_MIB --cloud-lab; owned Linux pilot required".into());
    }
    let sessions: usize = a[1].parse()?;
    let steps: usize = a[2].parse()?;
    let mib: usize = a[6].parse()?;
    if !(1..=PROMPTS.len().min(MAX_BATCH_SESSIONS)).contains(&sessions)
        || !(1..=32).contains(&steps)
        || !(64..=16384).contains(&mib)
        || !matches!(a[3].as_str(), "resident" | "distributed")
    {
        return Err("invalid bounded resident batch arguments".into());
    }
    let mode = &a[3];
    let root = Path::new(&a[0]);
    let init = Instant::now();
    report::resident_layout_override()?;
    let mut loaded =
        model::Model::open_dense(root, std::env::var_os("MESH_LAB_DENSE_F32").is_none())?;
    let dense_kernel = match std::env::var("MESH_LAB_DENSE_THREADS") {
        Ok(v) => ProjectionKernel::faer_threads(v.parse()?)?,
        Err(_) => ProjectionKernel::Faer,
    };
    let dense_threads = dense_kernel.dense_threads();
    report::expert_thread_override()?;
    report::dense_handoff_override()?;
    let pipelined = report::requests_pipelined()?;
    let sharded_head = mode == "distributed" && !report::local_head()?;
    loaded.stack.set_projection_kernel(dense_kernel);
    loaded.head.set_projection_kernel(dense_kernel);
    let prompts: Vec<Vec<u32>> = PROMPTS[..sessions]
        .iter()
        .map(|text| loaded.tokenizer.encode(text, false))
        .collect::<std::result::Result<_, _>>()?;
    if prompts.iter().any(|p| p.is_empty() || p.len() > 64) {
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
    let peer = Peer::with_resident_real_experts(
        catalog,
        ids,
        pool.server_transport(),
        ExpertPolicy::Auto,
    )?;
    let preload_ms = preload.elapsed().as_secs_f64() * 1000.;
    let before = report::peer(&peer)?;
    let greedy = GreedyModel::new(&loaded.embeddings, &loaded.stack, &loaded.head)?;
    let limits = GenerationLimits {
        max_new_tokens: steps,
        eos_token: loaded.spec.eos_token,
        cache_bytes: 32 * 1024 * 1024,
        stack_workspace_bytes: 256 * 1024 * 1024,
        embedding_bytes: 1024 * 1024,
        head_workspace_bytes: 16 * 1024 * 1024,
    };
    let width = loaded.head.hidden_size();
    let stats = RefCell::new(dispatch::Stats::default());
    let mut expert_calls = (0_usize, 0_usize, 0_usize); // lockstep calls, groups, (expert, token) pairs
    let mut head_ms = 0_f64;
    let batch_steps: RefCell<Vec<Vec<Step>>> = RefCell::new(vec![Vec::new(); sessions]);
    let mut alone: Vec<Vec<Value>> = Vec::new();
    let mut alone_tokens: Vec<Vec<u32>> = Vec::new();
    let mut batch_tokens: Vec<Vec<u32>> = Vec::new();
    let (mut batch_ms, mut prefill_ms) = (0_f64, 0_f64);
    let mut run = |lanes: Option<&mut [remote::Lane<'_>; 3]>| -> Result<()> {
        let lanes =
            lanes.map(|[one, two, three]| [Mutex::new(one), Mutex::new(two), Mutex::new(three)]);
        // The same groups for the prefill and the sequential check: one token's experts through the four lanes.
        let single = |layer: usize,
                      ids: &[usize],
                      input: &[f32],
                      stats: &mut dispatch::Stats|
         -> Result<Vec<Vec<f32>>> {
            let local = |group: &[usize]| -> Result<Vec<Vec<f32>>> {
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
            };
            match &lanes {
                Some(lanes) => dispatch::execute(
                    ids,
                    input.len(),
                    true,
                    local,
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
                    stats,
                ),
                None => local(ids),
            }
        };
        // The head by row shards over the lanes, for one row or several.
        let head_rows = |head: &mesh_engine::OutputHead, rows: &Tensor| -> Result<Tensor> {
            let Some(lanes) = &lanes else {
                return Ok(head.forward(rows, limits.head_workspace_bytes)?);
            };
            if !sharded_head {
                return Ok(head.forward(rows, limits.head_workspace_bytes)?);
            }
            let call =
                |lane: &Mutex<&mut remote::Lane<'_>>, input: &[f32], tokens: usize, part: usize| {
                    lane.lock()
                        .map_err(|_| "head lane poisoned")?
                        .project_head_rows_tokens(input, tokens, part)
                };
            let one =
                |input: &[f32], tokens: usize, part: usize| call(&lanes[0], input, tokens, part);
            let two =
                |input: &[f32], tokens: usize, part: usize| call(&lanes[1], input, tokens, part);
            let three =
                |input: &[f32], tokens: usize, part: usize| call(&lanes[2], input, tokens, part);
            remote::sharded_logits_rows(
                head,
                rows,
                [&one, &two, &three],
                limits.head_workspace_bytes,
            )
        };
        // 1. The batch, timed.
        let start = Instant::now();
        let mut previous = vec![start; sessions];
        let prompt_refs: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
        let outputs = greedy.generate_batch(
            &prompt_refs,
            limits,
            |_, layer, ids, input| single(layer, ids, input, &mut stats.borrow_mut()),
            |layer, groups: &[TokenGroup], hidden: &Tensor| {
                expert_calls.0 += 1;
                expert_calls.1 += groups.len();
                expert_calls.2 += groups.iter().map(|g| g.tokens.len()).sum::<usize>();
                // The rows of the tokens that chose an expert, one after the other.
                let rows_of = |g: &TokenGroup| -> Vec<f32> {
                    g.tokens
                        .iter()
                        .flat_map(|&t| hidden.data()[t * width..(t + 1) * width].iter().copied())
                        .collect()
                };
                let local = |group: &[&TokenGroup]| -> Result<Vec<Vec<f32>>> {
                    group
                        .iter()
                        .map(|g| {
                            Ok(peer.model().execute_expert_tokens(
                                layer * per_layer + g.expert,
                                &rows_of(g),
                                g.tokens.len(),
                                &ReferenceBackend,
                            )?)
                        })
                        .collect()
                };
                let Some(lanes) = &lanes else {
                    // One peer holds every expert: no lane, no dispatch.
                    let all: Vec<&TokenGroup> = groups.iter().collect();
                    return local(&all);
                };
                let remote = |index: usize, group: &[&TokenGroup]| -> Result<Vec<Vec<f32>>> {
                    let rows: Vec<Vec<f32>> = group.iter().map(|g| rows_of(g)).collect();
                    let asked: Vec<(usize, &[f32], usize)> = group
                        .iter()
                        .zip(&rows)
                        .map(|(g, r)| (g.expert, r.as_slice(), g.tokens.len()))
                        .collect();
                    lanes[index]
                        .lock()
                        .map_err(|_| "lane poisoned")?
                        .execute_token_groups(layer, &asked)
                };
                dispatch_tokens::execute(
                    groups,
                    width,
                    true,
                    local,
                    |group| remote(0, group),
                    |group| remote(1, group),
                    |group| remote(2, group),
                    &mut stats.borrow_mut(),
                )
            },
            |head, rows| {
                let clock = Instant::now();
                let logits = head_rows(head, rows)?;
                head_ms += clock.elapsed().as_secs_f64() * 1000.;
                Ok(logits)
            },
            |session, step, logits, id| {
                batch_steps.borrow_mut()[session].push((
                    step,
                    id,
                    logits.to_vec(),
                    previous[session].elapsed().as_secs_f64() * 1000.,
                ));
                previous[session] = Instant::now();
                if step == 0 && session + 1 == sessions {
                    prefill_ms = start.elapsed().as_secs_f64() * 1000.;
                }
                Ok(())
            },
        )?;
        batch_ms = start.elapsed().as_secs_f64() * 1000.;
        batch_tokens = outputs.into_iter().map(|o| o.tokens).collect();
        // 2. Each prompt alone on the same peers, untimed: the answer the batch must give.
        for prompt in &prompts {
            let mut steps_alone = Vec::new();
            let mut last = Instant::now();
            let output = greedy.generate_with_head(
                prompt,
                limits,
                |layer, ids, input| single(layer, ids, input, &mut dispatch::Stats::default()),
                |head, row| head_rows(head, row),
                |step, logits, id| {
                    steps_alone.push((
                        step,
                        id,
                        logits.to_vec(),
                        last.elapsed().as_secs_f64() * 1000.,
                    ));
                    last = Instant::now();
                    Ok(())
                },
            )?;
            alone.push(records(&steps_alone, steps));
            alone_tokens.push(output.tokens);
        }
        Ok(())
    };
    let mut network = Value::Null;
    if let Some(cfg) = &configuration {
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
        network = json!({"transport":cfg.mode,"lanes":lanes.iter().map(|l|Ok(json!({"shard":l.shard,"calls":l.calls,"invocation_ms":l.invocation_ms,"head_calls":l.head_calls,"head_ms":l.head_ms,"transport":l.transport_stats()?}))).collect::<Result<Vec<_>>>()?});
        let drained = lanes
            .iter()
            .map(|l| l.finish_sessions(cfg.sessions))
            .collect::<Vec<_>>();
        result?;
        for d in drained {
            d?;
        }
    } else {
        run(None)?;
    }
    let after = report::peer(&peer)?;
    for key in ["load_attempts", "misses", "evictions", "resident_bytes"] {
        if before["cache"][key] != after["cache"][key] {
            return Err("sealed coordinator cache changed during generation".into());
        }
    }
    let batch_steps = batch_steps.into_inner();
    let per_session: Vec<Value> = (0..sessions)
        .map(|i| {
            let recorded = records(&batch_steps[i], steps);
            let matches = hashes(&recorded) == hashes(&alone[i]) && batch_tokens[i] == alone_tokens[i];
            json!({"session":i,"prompt":PROMPTS[i],"prompt_tokens":prompts[i],"generated_tokens":batch_tokens[i],
                "text":loaded.tokenizer.decode(&batch_tokens[i],true).unwrap_or_default(),"steps":recorded,
                "alone_generated_tokens":alone_tokens[i],"alone_logits_sha256":hashes(&alone[i]),"identical_to_alone":matches})
        })
        .collect();
    let decode_tokens: usize = batch_tokens.iter().map(|t| t.len().saturating_sub(1)).sum();
    println!(
        "{}",
        json!({"schema":"mesh-resident-batch-v1","mode":mode,"sessions":sessions,"new_tokens":steps,"dense_threads":dense_threads,
            "expert_threads":mesh_engine::bf16::expert_threads(),"dense_handoff":mesh_engine::bf16::dense_handoff(),
            "expert_requests":if pipelined {"pipelined"} else {"sequential"},"head_mode":if sharded_head {"sharded"} else {"local"},
            "head":{"wall_ms":head_ms},"dense_weights":if loaded.dense_bf16 {"bf16"} else {"f32"},"dense_backend":"Faer","cache_budget_bytes":mib*1024*1024,
            "batch":{"wall_ms":batch_ms,"prefill_ms":prefill_ms,"decode_ms":batch_ms-prefill_ms,"decode_tokens":decode_tokens,
                "lockstep_calls":expert_calls.0,"expert_groups":expert_calls.1,"expert_token_pairs":expert_calls.2},
            "per_session":per_session,"all_identical_to_alone":per_session.iter().all(|s|s["identical_to_alone"]==true),
            "dense_bytes":loaded.dense_bytes,"dense_initialization_ms":dense_init_ms,"preload_ms":preload_ms,
            "before":before,"after":after,"network":network,"groups":stats.borrow().report(),"process":report::process_limits()})
    );
    Ok(())
}
