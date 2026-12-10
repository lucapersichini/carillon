//! Development-only (ADR 0098 step 4): a tiny Qwen3-MoE checkpoint converted by `full_checkpoint.prepare` (manifest of schema
//! `mesh-full-v2`, catalog, bundles) and opened by the same loader the resident binaries use (`cloud_support::model`), run through the stack,
//! the head and the catalog's experts, against the logits of the Hugging Face implementation (`benchmarks/qwen3-tiny-oracle.py`).
//! The model is a test model, so `MESH_MOE_TEST_MODEL=1` is required. Nothing here is a cloud experiment; the data are synthetic.
use mesh_engine::{gated::GatedKernel, gather_embeddings};
use mesh_model::{RealCatalog, Result};
use serde_json::{Value, json};
use std::{fs, path::Path};
// Shared fixture helpers contain unused comparison routines in this loader.
#[allow(dead_code)]
#[path = "../../../crates/mesh-model/examples/stack_support/bundles.rs"]
mod bundles;
#[path = "cloud_support/model.rs"]
mod model;

const BUDGET: usize = 256 * 1024 * 1024;

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.len() != 2 {
        return Err("usage: compare-converted-model CONVERTED_DIRECTORY REFERENCE_JSON".into());
    }
    let root = Path::new(&a[0]);
    // `--no-reference` runs a prompt through a model without a reference to compare with (a rehearsal at the real sizes with synthetic weights).
    let no_reference = a[1] == "--no-reference";
    let reference: Value = if no_reference {
        json!({})
    } else {
        serde_json::from_slice(&fs::read(&a[1])?)?
    };
    let opened = std::time::Instant::now();
    let loaded = model::Model::open_dense(root, true)?;
    let open_seconds = opened.elapsed().as_secs_f64();
    let spec = &loaded.spec;
    let catalog_budget = 64 * 1024 * 1024;
    let mut catalog = RealCatalog::open(root, 33 * 1024 * 1024, catalog_budget)?;
    if catalog.shape().experts != spec.total_experts()
        || loaded.stack.layer_count() != spec.layers
        || catalog.shape().input != loaded.head.hidden_size()
    {
        return Err("generation/catalog topology mismatch".into());
    }
    let tokens: Vec<u32> = if no_reference {
        loaded.tokenizer.encode("The capital of France is", false)?
    } else {
        reference["tokens"]
            .as_array()
            .ok_or("missing tokens")?
            .iter()
            .map(|t| Ok(u32::try_from(t.as_u64().ok_or("token")?)?))
            .collect::<Result<_>>()?
    };
    let ids: Vec<u32> = (0..spec.vocab as u32).collect();
    let input = gather_embeddings(&loaded.embeddings, &ids, &tokens, BUDGET)?;
    let per_layer = spec.experts;
    let hidden = loaded.stack.forward(&input, BUDGET, |layer, id, x| {
        catalog.execute_with_kernel(layer * per_layer + id, x, GatedKernel::Reference)
    })?;
    let logits = loaded.head.forward(&hidden, BUDGET)?;
    if no_reference {
        let last = &logits.data()[(tokens.len() - 1) * spec.vocab..];
        let top = last
            .iter()
            .enumerate()
            .fold(0, |best, (i, v)| if *v > last[best] { i } else { best });
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "model": spec.model, "layers": spec.layers, "experts": spec.experts, "dense_bytes": loaded.dense_bytes, "positions": tokens.len(),
                "catalog_experts": catalog.shape().experts, "open_seconds": open_seconds, "total_seconds": opened.elapsed().as_secs_f64(),
                "logits_finite": logits.data().iter().all(|v| v.is_finite()), "largest_logit": logits.data().iter().fold(0_f32, |m, v| m.max(v.abs())),
                "top_token_of_the_last_position": top, "tokenizer_tokens": loaded.tokenizer.registered_tokens(),
            }))?
        );
        return Ok(());
    }
    // The same tokens one at a time through a cached session, as the resident binaries do.
    let mut session = loaded.stack.session(tokens.len(), BUDGET)?;
    let mut stepped = Vec::new();
    for t in 0..tokens.len() {
        let row = mesh_engine::Tensor::new(
            1,
            spec.hidden,
            input.data()[t * spec.hidden..(t + 1) * spec.hidden].to_vec(),
        )?;
        let out = session.append(&row, BUDGET, |layer, id, x| {
            catalog.execute_with_kernel(layer * per_layer + id, x, GatedKernel::Reference)
        })?;
        stepped.extend_from_slice(loaded.head.forward(&out, BUDGET)?.data());
    }
    let expected = reference["logits"].as_array().ok_or("missing logits")?;
    let (mut max_error, mut top_agree, mut top_total, mut stepped_gap) = (0_f64, 0, 0, 0_f64);
    for (t, row) in expected.iter().enumerate() {
        let row: Vec<f64> = row
            .as_array()
            .ok_or("row")?
            .iter()
            .map(|v| v.as_f64().ok_or("value"))
            .collect::<std::result::Result<_, _>>()?;
        if row.len() != spec.vocab {
            return Err("reference vocabulary".into());
        }
        let ours = &logits.data()[t * spec.vocab..(t + 1) * spec.vocab];
        let (mut best_ours, mut best_ref) = (0, 0);
        for v in 0..spec.vocab {
            max_error = max_error.max((f64::from(ours[v]) - row[v]).abs());
            stepped_gap = stepped_gap
                .max((f64::from(stepped[t * spec.vocab + v]) - f64::from(ours[v])).abs());
            if ours[v] > ours[best_ours] {
                best_ours = v;
            }
            if row[v] > row[best_ref] {
                best_ref = v;
            }
        }
        let mut sorted = row.clone();
        sorted.sort_by(|x, y| y.total_cmp(x));
        if sorted[0] - sorted[1] >= 1e-3 {
            top_total += 1;
            top_agree += usize::from(best_ours == best_ref);
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "model": spec.model, "layers": spec.layers, "experts": spec.experts, "top_k": spec.top_k,
            "query_width": spec.query_width(), "kv_width": spec.kv_width(), "qk_norm_per_head": spec.qk_norm_per_head,
            "selected_softmax": spec.selected_softmax, "positions": tokens.len(), "dense_bytes": loaded.dense_bytes,
            "tokenizer_tokens": loaded.tokenizer.registered_tokens(),
            "max_abs_logit_error": max_error, "cached_steps_against_prefill_max_abs": stepped_gap,
            "top_choice_agrees": top_agree, "top_choice_scored": top_total,
        }))?
    );
    Ok(())
}
