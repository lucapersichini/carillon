//! Offline structural audit of an existing trusted catalog. No downloads/writes.
use mesh_model::{RealCatalog, Result, ReuseAuditLimits};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{path::Path, time::Instant};

fn bound(s: &str) -> Result<usize> {
    let n: usize = s.parse()?;
    if !(1..=4096).contains(&n) {
        return Err("expert limit must be 1..4096".into());
    }
    Ok(n)
}
fn audit(root: &Path, maximum: usize) -> Result<Value> {
    if !(1..=4096).contains(&maximum) {
        return Err("invalid expert limit".into());
    }
    let start = Instant::now();
    let catalog = RealCatalog::open(root, 64 * 1024 * 1024, 0)?;
    let open_ms = start.elapsed().as_secs_f64() * 1000.;
    let present = catalog.expert_ids().len();
    let mut rows = Vec::new();
    let limits = ReuseAuditLimits::default();
    for id in catalog.expert_ids().into_iter().take(maximum) {
        let clock = Instant::now();
        let a = catalog.audit_reuse(id as usize, limits)?;
        rows.push(
            json!({"expert_id":id,"elapsed_ms":clock.elapsed().as_secs_f64()*1000.,
            "decoded_bytes":a.decoded_bytes,"census_envelope_bytes":a.census_envelope_bytes,
            "rows":a.rows,"storage_unique_rows":a.storage_unique_rows,
            "operation_unique_rows":a.operation_unique_rows,"blocks":a.blocks,
            "storage_unique_blocks":a.storage_unique_blocks,
            "operation_unique_blocks":a.operation_unique_blocks,"zero_blocks":a.zero_blocks,
            "coefficients":a.coefficients,"scalar_groups":a.scalar_groups}),
        );
    }
    Ok(json!({"schema":"mesh-catalog-reuse-audit-v1",
        "catalog_fingerprint":catalog.model_id().iter().map(|b|format!("{b:02x}")).collect::<String>(),
        "declared_experts":catalog.shape().experts,"materialized_experts":present,
        "audited_experts":rows.len(),"all_materialized_audited":rows.len()==present,
        "complete_model_coverage":rows.len()==catalog.shape().experts,
        "selection":"ascending materialized IDs, bounded prefix; not random",
        "precision":"exact decoded f32 bits; supports BF16->f32 widening; signed zero distinct",
        "block_width":32,"scope":"gate/up same expert input; down separate hidden input; no cross-expert reuse",
        "limits":{"source_bytes":64*1024*1024,"decoded_bytes":limits.decoded_bytes,
            "block_records":limits.block_records,"census_bytes":limits.census_bytes},
        "timing":"per-expert elapsed includes read, SHA256, decode and census; not inference latency",
        "limitations":"structural opportunities only; no speedup, numerical reassociation or whole-model accuracy claim",
        "catalog_open_ms":open_ms,"experts":rows,
        "source_sha256":{"audit":format!("{:x}",Sha256::digest(include_str!("../src/reuse_audit.rs").replace("\r\n","\n").as_bytes())),
            "example":format!("{:x}",Sha256::digest(include_str!("catalog-reuse-audit.rs").replace("\r\n","\n").as_bytes()))}}))
}
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args == ["--help"] {
        println!(
            "catalog-reuse-audit TRUSTED_CATALOG_DIRECTORY MAX_EXPERTS\nRead-only; MAX_EXPERTS 1..4096. No download, inference or file writes. JSON to stdout. Existing prepared catalog required; partial coverage is explicit."
        );
        return Ok(());
    }
    if args.len() != 2 {
        return Err("usage: catalog-reuse-audit TRUSTED_CATALOG_DIRECTORY MAX_EXPERTS".into());
    }
    println!("{}", audit(Path::new(&args[0]), bound(&args[1])?)?);
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_bounds_reject_empty_or_unbounded_work() {
        for s in ["0", "4097", "-1", "x", ""] {
            assert!(bound(s).is_err());
        }
        assert_eq!(bound("16").unwrap(), 16);
        assert!(audit(Path::new("absent-no-io"), 0).is_err());
    }
}
