//! Matched token-round-robin: shared versus duplicated immutable model weights.
use mesh_model::{PoolError, Result, SessionPool};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};
#[path = "stack_support/bundles.rs"]
mod bundles;
#[path = "stack_support/generation_fixture.rs"]
mod fixture;
#[path = "stack_support/provider.rs"]
mod provider;
use bundles::{MIB, compare, names, open};
use fixture::{Fixture, compare_logits};
use provider::Provider;

fn routes(reference: &Value) -> Result<Vec<Vec<u64>>> {
    let layers = reference["layers"].as_array().ok_or("missing layers")?;
    if layers.len() != 16 {
        return Err("reference layer count".into());
    }
    layers
        .iter()
        .map(|l| {
            let mut ids = l["routes"]
                .as_array()
                .ok_or("missing routes")?
                .iter()
                .map(|r| r["expert"].as_u64().ok_or("invalid expert"))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            ids.sort_unstable();
            if ids.len() != 8
                || ids.windows(2).any(|w| w[0] >= w[1])
                || ids.iter().any(|i| *i >= 64)
            {
                return Err("invalid inventory".into());
            }
            Ok(ids)
        })
        .collect()
}
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.len() != 3 || !matches!(a[1].as_str(), "shared" | "isolated") {
        return Err("usage: shared-sessions ORACLE_DIRECTORY shared|isolated USERS(1|2)".into());
    }
    let users: usize = a[2].parse()?;
    if !(1..=2).contains(&users) {
        return Err("experiment admits one or two users".into());
    }
    let root = Path::new(&a[0]);
    let start = Instant::now();
    let count = if a[1] == "shared" { 1 } else { users };
    let models = (0..count)
        .map(|_| Fixture::open(root))
        .collect::<Result<Vec<_>>>()?;
    let inputs = models
        .iter()
        .map(|m| {
            m.oracle["steps"]
                .as_array()
                .ok_or("missing steps")?
                .iter()
                .map(|step| {
                    let token = step["input_token"].as_u64().ok_or("invalid input token")?;
                    let d = &step["embedding"];
                    if names(d, 1)? != ["model.embed_tokens.weight"] {
                        return Err("embedding selection".into());
                    }
                    let input = open(root, d, &format!("input-{token}.safetensors"))?
                        .matrices(&names(d, 1)?, MIB)?
                        .pop()
                        .ok_or("missing embedding")?;
                    if input.rows() != 1 || input.cols() != 2048 {
                        return Err("embedding shape".into());
                    }
                    Ok(input)
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let mut providers = models
        .iter()
        .map(|m| Provider::new(root, m.oracle["layers"].as_array().ok_or("missing layers")?))
        .collect::<Result<Vec<_>>>()?;
    let mut pools = models
        .iter()
        .map(|m| SessionPool::new(&m.stack, if count == 1 { users } else { 1 }, MIB))
        .collect::<Result<Vec<_>>>()?;
    let ids = (0..users)
        .map(|i| pools[if count == 1 { 0 } else { i }].admit(2))
        .collect::<Result<Vec<_>>>()?;
    let peak_kv: usize = pools.iter().map(SessionPool::cache_payload_bytes).sum();
    for p in &mut pools {
        let rejected = p.admit(2).err().ok_or("excess user was admitted")?;
        if rejected.downcast_ref::<PoolError>() != Some(&PoolError::Full) {
            return Err("unexpected admission error".into());
        }
    }
    let mut tokens = models
        .iter()
        .map(|m| m.tokenizer.encode("The", false))
        .collect::<Result<Vec<_>>>()?;
    if tokens.iter().any(|t| t != &[510]) {
        return Err("native prompt mismatch".into());
    }
    if count == 1 {
        tokens = (0..users).map(|_| tokens[0].clone()).collect();
    }
    let initialization_ms = start.elapsed().as_secs_f64() * 1000.;
    let work_start = Instant::now();
    let mut ready = vec![work_start; users];
    let mut turns = Vec::new();
    for (step, _) in inputs[0].iter().enumerate() {
        for user in 0..users {
            let index = if count == 1 { 0 } else { user };
            let m = &models[index];
            let reference = &m.oracle["steps"][step];
            let token = *tokens[user].last().ok_or("empty native sequence")?;
            if reference["input_token"].as_u64() != Some(u64::from(token)) {
                return Err("native feedback diverged".into());
            }
            let p = &mut pools[index];
            let provider = &mut providers[index];
            provider.reset_stats();
            let expected = routes(reference)?;
            let id = ids[user];
            if p.ready_order().next() != Some(id) {
                return Err("round-robin turn mismatch".into());
            }
            let workspace = p.workspace_bytes(id)?;
            let queued_ms = ready[user].elapsed().as_secs_f64() * 1000.;
            let start = Instant::now();
            let mut hidden = Value::Null;
            let mut logits_comparison = Value::Null;
            let mut next = 0;
            p.append_with(
                id,
                &inputs[index][step],
                16 * MIB,
                |l, i, x| provider.execute_with(l, i, x, &mut |_, _, _| Ok(None)),
                |x| {
                    hidden = compare(x.data(), &reference["layers"][15]["output"])?;
                    let logits = m.head.forward(&x, 4 * MIB)?;
                    logits_comparison = compare_logits(logits.data(), &reference["logits"])?;
                    next = u32::try_from((1..50304).fold(0, |best, i| {
                        if logits.data()[i] > logits.data()[best] {
                            i
                        } else {
                            best
                        }
                    }))?;
                    let decoded = m.tokenizer.decode(&[next], false)?;
                    if reference["next_token_id"].as_u64() != Some(u64::from(next))
                        || reference["next_token_text"].as_str() != Some(decoded.as_str())
                    {
                        return Err("greedy prediction mismatch".into());
                    }
                    Ok(())
                },
            )?;
            let wall_ms = start.elapsed().as_secs_f64() * 1000.;
            provider.verify(&expected)?;
            if p.layer_positions(id)?.iter().any(|n| *n != step + 1) {
                return Err("pooled K/V positions".into());
            }
            tokens[user].push(next);
            turns.push(
                json!({"user":user,"position":step,"queue_wait_ms":queued_ms,"wall_ms":wall_ms,
                "provider_prepare_ms":provider.prepare_ms,"expert_execution_ms":provider.compute_ms,
                "stack_workspace_bytes":workspace,"hidden":hidden,"logits":logits_comparison}),
            );
            ready[user] = Instant::now();
            if step == 1 {
                p.remove(id)?;
            }
        }
    }
    let work_ms = work_start.elapsed().as_secs_f64() * 1000.;
    for user in 0..users {
        if models[if count == 1 { 0 } else { user }].oracle["tokens"] != json!(tokens[user]) {
            return Err("complete native trajectory".into());
        }
    }
    if pools
        .iter()
        .any(|p| !p.is_empty() || p.cache_payload_bytes() != 0)
    {
        return Err("session reservation leak".into());
    }
    let caches=providers.iter().map(|p| {let m=p.cache.metrics();json!({"hits":m.hits,"misses":m.misses,"evictions":m.evictions,"resident_bytes":m.resident_bytes,"peak_resident_bytes":m.peak_resident_bytes})}).collect::<Vec<_>>();
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema":"shared-session-check-v1","mode":a[1],"users":users,
        "scope":"same-host CPU, two fixed greedy predictions, serial token-round-robin; no network or preemption",
        "model_instances":count,"initialization_ms":initialization_ms,"fixture_initialization_ms":models.iter().map(|m|m.initialization_ms).collect::<Vec<_>>(),
        "work_ms":work_ms,"dense_weight_payload_bytes":models.iter().map(|m|m.dense_bytes).sum::<usize>(),
        "expert_cache_budget_bytes":count*840*MIB,"peak_kv_payload_bytes":peak_kv,"final_reserved_kv_bytes":0,
        "generated_ids":tokens,"turns":turns,"caches":caches,"rss_measured":false})
        )?
    );
    Ok(())
}
