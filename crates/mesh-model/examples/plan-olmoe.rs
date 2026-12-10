//! Metadata-only diagnostic, not an allocator, model loader or RSS guarantee.
use mesh_model::Result;
use serde_json::{Value, json};
use std::{fs::File, io::Read, path::Path};
const MIB: u64 = 1024 * 1024;
fn read(path: &Path) -> Result<Value> {
    let mut bytes = Vec::new();
    File::open(path)?.take(MIB + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MIB {
        return Err("metadata byte limit".into());
    }
    Ok(serde_json::from_slice(&bytes)?)
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err(
            "usage: plan-olmoe TRUSTED_SOURCE_DIRECTORY RAM_BUDGET_MIB FREE_DISK_MIB".into(),
        );
    }
    let root = Path::new(&args[0]);
    let c = read(&root.join("config.json"))?;
    let index = read(&root.join("index.json"))?;
    for (name, expected) in [
        ("hidden_size", 2048),
        ("intermediate_size", 1024),
        ("num_experts", 64),
        ("num_hidden_layers", 16),
        ("num_attention_heads", 16),
        ("num_key_value_heads", 16),
        ("vocab_size", 50304),
    ] {
        if c[name] != expected {
            return Err("unsupported OLMoE layout".into());
        }
    }
    if c["model_type"] != "olmoe"
        || c["torch_dtype"] != "bfloat16"
        || c["tie_word_embeddings"] != false
        || c["attention_bias"] != false
    {
        return Err("unsupported layout/dtype policy".into());
    }
    let ram = args[1]
        .parse::<u64>()?
        .checked_mul(MIB)
        .ok_or("RAM budget overflow")?;
    let disk = args[2]
        .parse::<u64>()?
        .checked_mul(MIB)
        .ok_or("disk budget overflow")?;
    // Validated architecture: four HxH projections, four norms, router ExH,
    // untied embeddings/head and 3 SwiGLU matrices per routed expert.
    let (h, i, e, l, v) = (2048_u64, 1024_u64, 64_u64, 16_u64, 50304_u64);
    let expert_parameters = l * e * 3 * h * i;
    let dense_parameters = l * (4 * h * h + 4 * h + e * h) + 2 * v * h + h;
    let source = (expert_parameters + dense_parameters) * 2;
    if index["metadata"]["total_size"].as_u64() != Some(source) {
        return Err("layout count disagrees with checkpoint index".into());
    }
    let kv = l * 4096 * h * 2 * 4;
    let scratch = 256 * MIB;
    let loader = 512 * MIB;
    let reserve = 4096 * MIB;
    let common = kv + scratch + loader + reserve;
    let dense = dense_parameters * 4;
    let full = (expert_parameters + dense_parameters) * 4;
    let cached = 840 * MIB;
    let required_disk = source + 512 * MIB + 64 * MIB;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"schema":"olmoe-layout-plan-v1",
        "scope":"validated layout arithmetic checked against trusted index, not observed allocation or an implemented full loader",
        "source_bf16_weight_bytes":source,"full_f32_weight_bytes":full,"dense_f32_weight_bytes":dense,
        "expert_f32_payload_bytes":3*h*i*4,"kv_4096_positions_all_layers_bytes":kv,
        "scratch_allowance_bytes":scratch,"loader_allowance_bytes":loader,"reserve_bytes":reserve,
        "configured_ram_budget_bytes":ram,"reported_free_disk_bytes":disk,"required_disk_bytes":required_disk,
        "disk_policy":"BF16 weights plus 512MiB staging and 64MiB header/filesystem allowance; retained raw copies extra",
        "resident":{"required_ram_bytes":full+common,"ram_admitted":full+common<=ram},
        "offload_scenario":{"decoded_expert_cache_bytes":cached,"required_ram_bytes":dense+cached+common,
            "ram_admitted":dense+cached+common<=ram,"runtime_implemented":false},
        "disk_admitted":required_disk<=disk,"rss_measured":false,"resources_reserved":false}))?
    );
    Ok(())
}
