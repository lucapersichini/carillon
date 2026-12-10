"""TEMPORARY profile of the mixers' reading (PERF-299 investigation): nanoseconds by part, summed in a static, printed by the ring node example when MESH_MIX_PROFILE is set. Not for commit."""
import pathlib

ROOT = pathlib.Path('.')  # run from the repository root


def edit(path, pairs):
    p = ROOT / path
    data = p.read_bytes().decode('utf-8')
    nl = '\r\n' if '\r\n' in data else '\n'
    t = data.replace('\r\n', '\n')
    for item in pairs:
        old, new = item[0], item[1]
        assert t.count(old) == 1, (path, old[:80], t.count(old))
        t = t.replace(old, new)
    p.write_bytes(t.replace('\n', nl).encode('utf-8'))


edit('crates/mesh-engine/src/qwen36.rs', [
    ("use std::sync::{Arc, Mutex};\n", "use std::sync::{Arc, Mutex};\n\n/// TEMPORARY profile: ns by part of the mixers.\npub static MIX_PROF: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];\nfn prof(slot: usize, t: std::time::Instant) {\n    MIX_PROF[slot].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);\n}\n", 1),
    ("                    let projected = inputs.project_rows(h, width, x, rows, threads)?;\n                    let rates = project_words(decays, h, 2 * cfg.value_heads, x, rows, 1);\n",
     "                    let t0 = std::time::Instant::now();\n                    let projected = inputs.project_rows(h, width, x, rows, threads)?;\n                    prof(0, t0);\n                    let t0 = std::time::Instant::now();\n                    let rates = project_words(decays, h, 2 * cfg.value_heads, x, rows, 1);\n                    prof(1, t0);\n                    let t_loop = std::time::Instant::now();\n", 1),
    ("                            each(cfg.key_heads, threads, &|g| {\n                                let mut part = parts[g].lock().expect(\"a head's part\");\n                                let (state, read) = &mut *part;\n                                linear_head(cfg, g, (input, z, rate), (conv, past), (a_log, dt_bias, out_norm), (source.map(|old| &old[g * per..(g + 1) * per]), state), read);\n                            });\n",
     "                            let t_heads = std::time::Instant::now();\n                            each(cfg.key_heads, threads, &|g| {\n                                let mut part = parts[g].lock().expect(\"a head's part\");\n                                let (state, read) = &mut *part;\n                                linear_head(cfg, g, (input, z, rate), (conv, past), (a_log, dt_bias, out_norm), (source.map(|old| &old[g * per..(g + 1) * per]), state), read);\n                            });\n                            prof(8, t_heads);\n", 1),
    ("                    out.project_rows(vw, h, &context, rows, threads)\n                }\n                Mixer::Full {",
     "                    prof(2, t_loop);\n                    let t0 = std::time::Instant::now();\n                    let out_rows = out.project_rows(vw, h, &context, rows, threads);\n                    prof(3, t0);\n                    out_rows\n                }\n                Mixer::Full {", 1),
    ("                    let queries = q.project_rows(h, 2 * q_width, x, rows, threads)?;\n                    let new_keys = k.project_rows(h, kv_width, x, rows, threads)?;\n                    let new_values = v.project_rows(h, kv_width, x, rows, threads)?;\n",
     "                    let t0 = std::time::Instant::now();\n                    let queries = q.project_rows(h, 2 * q_width, x, rows, threads)?;\n                    let new_keys = k.project_rows(h, kv_width, x, rows, threads)?;\n                    let new_values = v.project_rows(h, kv_width, x, rows, threads)?;\n                    prof(4, t0);\n                    let t_attn = std::time::Instant::now();\n", 1),
    ("                    o.project_rows(q_width, h, &context, rows, threads)\n                }\n        }\n    }\n",
     "                    prof(5, t_attn);\n                    let t0 = std::time::Instant::now();\n                    let o_rows = o.project_rows(q_width, h, &context, rows, threads);\n                    prof(6, t0);\n                    o_rows\n                }\n        }\n    }\n", 1),
])
# print after every scenario (stderr), only when asked
edit('apps/mesh-peer/examples/qwen-ring-node.rs', [
    ("    let decode_cpu_cores = cores_since(cpu, writing.elapsed());\n",
     "    let decode_cpu_cores = cores_since(cpu, writing.elapsed());\n    if std::env::var_os(\"MESH_MIX_PROFILE\").is_some() {\n        let p: Vec<f64> = mesh_engine::qwen36::MIX_PROF.iter().map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6).collect();\n        println!(\"node {}: MIXPROF {} ms: linear inputs {:.0} rates {:.0} rows-loop {:.0} (heads {:.0}) out {:.0}; full qkv {:.0} attention-rows {:.0} o {:.0}\", a.me, s.name, p[0], p[1], p[2], p[8], p[3], p[4], p[5], p[6]);\n    }\n", 1),
])
print('patched')
