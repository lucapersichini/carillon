//! Two full-depth greedy predictions with actual feedback and cached attention.
use mesh_engine::{EngineError, Tensor, gated::GatedKernel};
use mesh_model::{DecoderStackSession, Result};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};
#[path = "stack_support/bundles.rs"]
mod bundles;
#[path = "stack_support/provider.rs"]
mod provider;
use bundles::{MIB, compare, names, open};
use provider::Provider;
#[path = "stack_support/generation_fixture.rs"]
mod fixture;
use fixture::{Fixture, compare_logits};

#[allow(dead_code)] // Included by the separate peer laboratory example.
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !matches!(args.len(), 1 | 2) {
        return Err("usage: compare-generation ORACLE_DIRECTORY [reference|matrix]".into());
    }
    let kernel = match args.get(1).map(String::as_str).unwrap_or("reference") {
        "reference" => GatedKernel::Reference,
        "matrix" => GatedKernel::MatrixMultiply,
        _ => return Err("kernel must be reference or matrix".into()),
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&run_with_kernel(Path::new(&args[0]), kernel)?)?
    );
    Ok(())
}

/// Bounded development adapter; remote dispatch is explicit and caller-owned.
#[allow(dead_code)] // Scalar peer adapters use this; grouped-only imports may not.
pub fn run(
    root: &Path,
    mut remote: impl FnMut(usize, usize, &[f32]) -> Result<Option<Vec<f32>>>,
) -> Result<Value> {
    run_inner(root, &mut remote, None, GatedKernel::Reference)
}

/// Opt-in CPU-only kernel comparison; no remote dispatch or global policy change.
pub fn run_with_kernel(root: &Path, kernel: GatedKernel) -> Result<Value> {
    run_inner(root, &mut |_, _, _| Ok(None), None, kernel)
}

type Scalar<'a> = dyn FnMut(usize, usize, &[f32]) -> Result<Option<Vec<f32>>> + 'a;
type Local<'a> = dyn FnMut(usize) -> Result<Vec<f32>> + 'a;
type Group<'a> = dyn FnMut(usize, &[usize], &[f32], &mut Local<'_>) -> Result<Vec<Vec<f32>>> + 'a;

/// Group routing is produced by current activations; local execution stays owned here.
#[allow(dead_code)] // Only the separate multi-provider example opts in.
pub fn run_grouped(root: &Path, group: &mut Group<'_>) -> Result<Value> {
    run_inner(
        root,
        &mut |_, _, _| Ok(None),
        Some(group),
        GatedKernel::Reference,
    )
}

fn append<T>(
    session: &mut DecoderStackSession<'_>,
    provider: &mut Provider<'_>,
    input: &Tensor,
    remote: &mut Scalar<'_>,
    group: &mut Option<&mut Group<'_>>,
    finish: impl FnOnce(Tensor) -> Result<T>,
) -> Result<T> {
    if let Some(group) = group.as_mut() {
        session.append_grouped_with(
            input,
            16 * MIB,
            |layer, ids, x| {
                let before = provider.calls[layer].len();
                let output = group(layer, ids, x, &mut |id| {
                    if !ids.contains(&id) {
                        return Err("local callback requested unselected expert".into());
                    }
                    provider.execute(layer, id, x)
                })?;
                provider.calls[layer].truncate(before);
                provider.calls[layer].extend(ids.iter().map(|id| *id as u64));
                Ok(output)
            },
            finish,
        )
    } else {
        session.append_with(
            input,
            16 * MIB,
            |layer, id, x| provider.execute_with(layer, id, x, &mut |l, i, x| remote(l, i, x)),
            finish,
        )
    }
}

fn run_inner(
    root: &Path,
    remote: &mut Scalar<'_>,
    mut group: Option<&mut Group<'_>>,
    kernel: GatedKernel,
) -> Result<Value> {
    let grouped = group.is_some();
    let Fixture {
        oracle,
        tokenizer,
        stack,
        head,
        initialization_ms,
        dense_bytes,
    } = Fixture::open(root)?;
    let layers = oracle["layers"].as_array().ok_or("missing layers")?;
    let steps = oracle["steps"].as_array().ok_or("missing steps")?;
    let mut provider = Provider::new(root, layers)?;
    provider.kernel = kernel;
    let mut session = stack.session(2, MIB)?;
    let mut generated = tokenizer.encode("The", false)?;
    if generated != [510] {
        return Err("native prompt mismatch".into());
    }
    let mut reports = Vec::new();
    let mut peak_stack_workspace = 0;
    for (step, reference) in steps.iter().enumerate() {
        peak_stack_workspace = peak_stack_workspace.max(if grouped {
            session.grouped_workspace_bytes(1)?
        } else {
            session.workspace_bytes(1)?
        });
        let token = *generated.last().ok_or("empty token sequence")?;
        if reference["input_token"].as_u64() != Some(u64::from(token)) {
            return Err("native feedback diverged from independent greedy reference".into());
        }
        let desc = &reference["embedding"];
        if names(desc, 1)? != ["model.embed_tokens.weight"] {
            return Err("embedding selection mismatch".into());
        }
        let input = open(root, desc, &format!("input-{token}.safetensors"))?
            .matrices(&names(desc, 1)?, MIB)?
            .pop()
            .ok_or("missing input embedding")?;
        if input.rows() != 1 || input.cols() != 2048 {
            return Err("input shape".into());
        }
        let expected = reference["layers"]
            .as_array()
            .ok_or("missing step layers")?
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
                    return Err("invalid route inventory".into());
                }
                Ok(ids)
            })
            .collect::<Result<Vec<_>>>()?;
        if expected.len() != 16 {
            return Err("step layer count".into());
        }
        let mut rejected_ms = None;
        if step == 1 {
            provider.reset_stats();
            let start = Instant::now();
            let required = head.workspace_bytes(1)?;
            let failed = append(
                &mut session,
                &mut provider,
                &input,
                remote,
                &mut group,
                |x| Ok(head.forward(&x, required - 1)?),
            );
            rejected_ms = Some(start.elapsed().as_secs_f64() * 1000.);
            let error = failed.err().ok_or("injected head failure accepted")?;
            if !matches!(error.downcast_ref::<EngineError>(),Some(EngineError::MemoryBudget{required:r,budget:b}) if *r==required && *b==required-1)
                || session.layer_positions().any(|p| p != step)
            {
                return Err("failed decode changed K/V positions".into());
            }
            provider.verify(&expected)?;
        }
        provider.reset_stats();
        let start = Instant::now();
        let mut head_ms = 0.;
        let mut hidden_comparison = Value::Null;
        let logits = append(
            &mut session,
            &mut provider,
            &input,
            remote,
            &mut group,
            |x| {
                hidden_comparison = compare(x.data(), &reference["layers"][15]["output"])?;
                let start = Instant::now();
                let logits = head.forward(&x, 4 * MIB)?;
                head_ms = start.elapsed().as_secs_f64() * 1000.;
                Ok(logits)
            },
        )?;
        let wall_ms = start.elapsed().as_secs_f64() * 1000.;
        provider.verify(&expected)?;
        if session.layer_positions().any(|p| p != step + 1) {
            return Err("decode K/V position mismatch".into());
        }
        let comparison = compare_logits(logits.data(), &reference["logits"])?;
        let next = (1..50304).fold(0, |best, i| {
            if logits.data()[i] > logits.data()[best] {
                i
            } else {
                best
            }
        });
        let next = u32::try_from(next)?;
        let decoded = tokenizer.decode(&[next], false)?;
        if reference["next_token_id"].as_u64() != Some(u64::from(next))
            || reference["next_token_text"].as_str() != Some(decoded.as_str())
        {
            return Err("native greedy token or decoding mismatch".into());
        }
        generated.push(next);
        reports.push(json!({"position":step,"input_token":token,"next_token_id":next,"decoded_bytes":decoded.len(),
            "wall_ms":wall_ms,"head_ms":head_ms,"rejected_wall_ms":rejected_ms,
            "provider_prepare_ms":provider.prepare_ms,"expert_execution_ms":provider.compute_ms,
            "comparison":comparison,"hidden_comparison":hidden_comparison,"layer_positions":session.layer_positions().collect::<Vec<_>>()}));
    }
    if oracle["tokens"] != json!(generated) {
        return Err("complete greedy trajectory mismatch".into());
    }
    let m = provider.cache.metrics();
    Ok(json!({"schema":"full-generation-check-v1",
        "scope":"two full-depth CPU greedy predictions; one feedback token, position-one causal attention; no arbitrary prompt",
        "expert_kernel":kernel.name(),"initialization_ms":initialization_ms,"grouped_provider":grouped,"generated_ids":generated,"dense_weight_payload_bytes":dense_bytes,
        "cache_payload_bytes":session.cache_payload_bytes(),"stack_workspace_bytes":peak_stack_workspace,
        "cache":{"hits":m.hits,"misses":m.misses,"evictions":m.evictions,"resident_bytes":m.resident_bytes,"peak_resident_bytes":m.peak_resident_bytes},
        "runs":reports,"rss_measured":false}))
}
