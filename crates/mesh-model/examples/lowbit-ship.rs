//! Turns a converted catalog of original BF16 experts into a catalog of their low-bit copies, in place (ADR 0097, ninth test): the files a node is given instead of the BF16 weights.
//! `lowbit-ship <directory of the converted catalog> <setting>`, e.g. `lowbit-ship resident-full 4/5`. Every expert is authenticated against its digest in `catalog.json`, its
//! copy is built from the BF16 words and its file replaced; the catalog is rewritten with the new digests. Prints one line of JSON.
use mesh_engine::bf16::select::LowBitSetting;
use std::{path::Path, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 3 {
        return Err("usage: lowbit-ship <converted catalog directory> <setting, e.g. 4/5>".into());
    }
    let setting = LowBitSetting::parse(&a[2])?;
    let start = Instant::now();
    let done = mesh_model::convert_catalog(Path::new(&a[1]), setting, 64 * 1024 * 1024)?;
    println!(
        "{}",
        serde_json::json!({"schema":"mesh-lowbit-ship-v1","setting":setting.text(),"experts":done.experts,"bytes_before":done.bytes_before,"bytes_after":done.bytes_after,
            "seconds":start.elapsed().as_secs_f64()})
    );
    Ok(())
}
