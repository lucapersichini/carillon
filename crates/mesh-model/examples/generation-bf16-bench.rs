//! Complete authored Transformer generation through typed catalog providers.
#[allow(dead_code)]
#[path = "support/cpu_decoder.rs"]
mod fixture;
use mesh_engine::{ProjectionKernel as P, bf16::Bf16Kernel, gated::GatedKernel as G};
use mesh_model::{CatalogProvider, ExpertPolicy, RealCatalog, Result};
use safetensors::{
    Dtype,
    tensor::{TensorView, serialize},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, time::Instant};
fn catalog(f: &fixture::Fixture, root: &Path) -> Result<()> {
    fs::create_dir(root)?;
    let n = f.emb.cols();
    let router = vec![0u8; 16 * n * 4];
    let bytes = serialize(
        [("router", TensorView::new(Dtype::F32, vec![16, n], &router)?)],
        None,
    )?;
    fs::write(root.join("router.safetensors"), &bytes)?;
    let router_hash = format!("{:x}", Sha256::digest(&bytes));
    let mut entries = serde_json::Map::new();
    for (layer, bank) in f.experts.iter().enumerate() {
        for (id, expert) in bank.iter().enumerate() {
            let (g, u, d) = expert.matrices();
            let mut arrays = Vec::new();
            for m in [g, u, d] {
                let mut raw = Vec::new();
                for &v in m.data() {
                    if v.to_bits() & 65535 != 0 {
                        return Err("authored coefficient is not original BF16".into());
                    }
                    raw.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
                }
                arrays.push(raw);
            }
            let bytes = serialize(
                [
                    (
                        "gate",
                        TensorView::new(Dtype::BF16, vec![g.rows(), g.cols()], &arrays[0])?,
                    ),
                    (
                        "up",
                        TensorView::new(Dtype::BF16, vec![u.rows(), u.cols()], &arrays[1])?,
                    ),
                    (
                        "down",
                        TensorView::new(Dtype::BF16, vec![d.rows(), d.cols()], &arrays[2])?,
                    ),
                ],
                None,
            )?;
            let global = layer * 8 + id;
            fs::write(root.join(format!("expert-{global}.safetensors")), &bytes)?;
            entries.insert(global.to_string(),json!({"sha256":format!("{:x}",Sha256::digest(&bytes)),"names":["gate","up","down"]}));
        }
    }
    fs::write(
        root.join("catalog.json"),
        serde_json::to_vec_pretty(
            &json!({"format":"mesh-gated-catalog-v1","model":"authored-full-bf16-transformer","revision":"1","expert_dtype":"bf16","normalization":"full-softmax","input_size":n,"hidden_size":n*2,"total_experts":16,"top_k":2,"router":{"sha256":router_hash,"names":["router"]},"experts":entries}),
        )?,
    )?;
    Ok(())
}
fn execute(
    f: &mut fixture::Fixture,
    p: &mut CatalogProvider,
    capture: bool,
    routes: &[(usize, Vec<usize>)],
) -> Result<fixture::Run> {
    fixture::run_with(f, P::Faer, capture, Some(routes), |_, layer, ids, x, _| {
        p.execute_group(layer, ids, x)
    })
}
fn run(root: &Path) -> Result<Value> {
    fs::create_dir(root)?;
    let clock = Instant::now();
    let mut cases = Vec::new();
    for (n, vocab) in [(128, 512), (512, 8192)] {
        let mut f = fixture::build_bf16(n, vocab)?;
        let dir = root.join(format!("shape-{n}"));
        catalog(&f, &dir)?;
        let gold = fixture::run(&mut f, P::Reference, true, None)?;
        let budget = 16 * n * (n * 2) * 12;
        let mut providers = Vec::new();
        for policy in [
            ExpertPolicy::F32(G::Faer),
            ExpertPolicy::OriginalBf16(Bf16Kernel::Auto),
            ExpertPolicy::Auto,
        ] {
            let c = RealCatalog::open(&dir, 64 * 1024 * 1024, budget)?;
            let mut p = CatalogProvider::new(c, 8, 1024 * 1024)?;
            p.set_policy(policy);
            providers.push(p);
        }
        let names = ["f32-faer", "bf16", "auto"];
        let mut accuracy = Vec::new();
        for (i, p) in providers.iter_mut().enumerate() {
            let actual = execute(&mut f, p, true, &gold.routes)?;
            match fixture::check(&gold,&actual) {Ok(max)=>accuracy.push(json!({"method":names[i],"pass":true,"max_abs":max,"tokens":actual.tokens,"logit_values":actual.logits.iter().map(Vec::len).sum::<usize>(),"backend":format!("{:?}",p.selected_backend())})),Err(e)=>accuracy.push(json!({"method":names[i],"pass":false,"error":e.to_string()}))}
        }
        let mut windows = Vec::new();
        if accuracy.iter().all(|a| a["pass"] == true) {
            for round in 0..5 {
                let order: Vec<_> = (0..3).map(|i| (i + round) % 3).collect();
                for (slot, &index) in order.iter().chain(order.iter().rev()).enumerate() {
                    let mut total = 0.;
                    for _ in 0..2 {
                        let actual = execute(&mut f, &mut providers[index], false, &gold.routes)?;
                        if actual.tokens != gold.tokens {
                            return Err("timed greedy IDs changed".into());
                        }
                        total += actual.wall_ms;
                    }
                    windows.push(json!({"round":round,"slot":slot,"method":names[index],"iterations":2,"per_generation_ms":total/2.}));
                }
            }
        }
        cases.push(json!({"input":n,"hidden":n*2,"vocabulary":vocab,"layers":2,"experts_per_layer":8,"top_k":2,"prompt_tokens":4,"new_tokens":4,
            "accuracy":accuracy,"pass":accuracy.iter().all(|a|a["pass"]==true),"windows":windows,"cache":providers.iter().map(|p|{let m=p.metrics();json!({"hits":m.hits,"loads":m.load_attempts,"resident_bytes":m.resident_bytes,"peak_bytes":m.peak_resident_bytes,"evictions":m.evictions})}).collect::<Vec<_>>()}));
    }
    let code = format!(
        "{}\n{}\n{}",
        include_str!("generation-bf16-bench.rs"),
        include_str!("support/cpu_decoder.rs"),
        include_str!("../src/catalog_provider.rs")
    );
    Ok(
        json!({"schema":"mesh-generation-bf16-v1","os":std::env::consts::OS,"source_sha256":format!("{:x}",Sha256::digest(code.replace("\r\n","\n").as_bytes())),"wall_seconds":clock.elapsed().as_secs_f64(),"pass":cases.iter().all(|c|c["pass"]==true),"cases":cases}),
    )
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 1 {
        return Err("usage: generation-bf16-bench NEW_DIRECTORY".into());
    }
    let data = run(Path::new(&args[0]))?;
    println!("{}", serde_json::to_string_pretty(&data)?);
    if data["pass"] != true {
        std::process::exit(1);
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_wrapper_matches_callback_and_honors_provider_failure() {
        let mut f = fixture::build_bf16(8, 16).unwrap();
        let root = std::env::temp_dir().join(format!(
            "mesh-bf16-generation-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        catalog(&f, &root).unwrap();
        let gold = fixture::run(&mut f, P::Reference, true, None).unwrap();
        let mut p = CatalogProvider::new(
            RealCatalog::open(&root, 65536, 16 * 8 * 16 * 12).unwrap(),
            8,
            65536,
        )
        .unwrap();
        p.set_policy(ExpertPolicy::OriginalBf16(Bf16Kernel::Auto));
        let actual = execute(&mut f, &mut p, true, &gold.routes).unwrap();
        fixture::check(&gold, &actual).unwrap();
        let limits = mesh_model::GenerationLimits {
            max_new_tokens: 4,
            eos_token: None,
            cache_bytes: f.stack.cache_payload_bytes(7).unwrap(),
            stack_workspace_bytes: f.stack.workspace_bytes(7).unwrap()
                + 2 * mesh_model::grouped_workspace_extra(8, 2).unwrap(),
            embedding_bytes: 128,
            head_workspace_bytes: f.head.workspace_bytes(1).unwrap() + 32,
        };
        let model = mesh_model::GreedyModel::new(&f.emb, &f.stack, &f.head).unwrap();
        let mut logits = Vec::new();
        let result = model
            .generate_catalog(&[1, 7, 3, 9], limits, &mut p, |_, x, _| {
                logits.push(x.to_vec());
                Ok(())
            })
            .unwrap();
        assert_eq!(result.tokens, actual.tokens);
        assert_eq!(logits, actual.logits);
        let mut wrong = CatalogProvider::new(
            RealCatalog::open(&root, 65536, 16 * 8 * 16 * 12).unwrap(),
            16,
            65536,
        )
        .unwrap();
        assert!(
            model
                .generate_catalog(&[1], limits, &mut wrong, |_, _, _| Ok(()))
                .is_err()
        );
        assert_eq!(wrong.metrics().load_attempts, 0);
    }
}
