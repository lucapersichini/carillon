//! One process holding a whole Qwen3.6 model (every head): the time of a token after a short and a long context, at several thread counts (PERF-254).
//! `heads-bench MODEL_DIR [--threads 1,2,4,8] [--tokens 48] [--contexts 32,1024]`
use mesh_engine::allreduce::Wire;
use mesh_engine::hybrid_owner::IntParts;
use mesh_engine::nemotron_ring::channel_links;
use mesh_model::qwen36::load_qwen36_nodes;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().ok_or("MODEL_DIR")?);
    let (mut threads, mut tokens, mut contexts) =
        (vec![1_usize, 2, 4, 8], 48_usize, vec![32_usize, 1024]);
    while let Some(flag) = args.next() {
        let value = args.next().ok_or("a flag needs a value")?;
        let list = || {
            value
                .split(',')
                .map(str::parse)
                .collect::<Result<Vec<usize>, _>>()
        };
        match flag.as_str() {
            "--threads" => threads = list()?,
            "--contexts" => contexts = list()?,
            "--tokens" => tokens = value.parse()?,
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    let mut node = load_qwen36_nodes(&dir, 1, &[0])?
        .pop()
        .ok_or("no node")?
        .with_integer_stack(IntParts::BASE)?
        .with_more_integers(true, true, true)?;
    let mut link = channel_links(1).pop().ok_or("no link")?;
    for &context in &contexts {
        node.reset();
        node.set_threads(threads.iter().copied().max().unwrap_or(1));
        let prompt: Vec<u32> = (0..context as u32).map(|i| (i * 37 + 11) % 4096).collect();
        let began = Instant::now();
        for piece in prompt.chunks(64) {
            node.forward_read(piece, &mut link, Wire::F32)?;
        }
        let read_ms = began.elapsed().as_secs_f64() * 1e3;
        let saved = node.snapshot();
        for &t in &threads {
            node.restore(&saved)?;
            node.set_threads(t);
            let mut token = node.next_token_after(&[5], &mut link, Wire::F32)?;
            let _ = node.take_times();
            let mut walls = Vec::with_capacity(tokens);
            let mut chain = 0_u64;
            for _ in 0..tokens {
                let started = Instant::now();
                token = node.next_token_after(&[token], &mut link, Wire::F32)?;
                walls.push(started.elapsed().as_secs_f64() * 1e3);
                chain = chain.wrapping_mul(31).wrapping_add(u64::from(token));
            }
            let times = node.take_times();
            walls.sort_by(f64::total_cmp);
            let per = |d: std::time::Duration| d.as_secs_f64() * 1e3 / times.passes.max(1) as f64;
            println!(
                "context {context} threads {t}: p50 {:.2} ms, mixer {:.2}, experts {:.2}, tokens {chain:016x}, read {read_ms:.0} ms",
                walls[walls.len() / 2],
                per(times.mixer),
                per(times.experts)
            );
        }
    }
    Ok(())
}
