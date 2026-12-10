"""TEMPORARY (PERF-299): timers inside Qwen36Node::draft_rows (slots 9 to 14 of MIX_PROF) and the head in the profile example. Not for commit."""
import pathlib

ROOT = pathlib.Path('.')  # run from the repository root


def edit(path, pairs):
    p = ROOT / path
    data = p.read_bytes().decode('utf-8')
    nl = '\r\n' if '\r\n' in data else '\n'
    t = data.replace('\r\n', '\n')
    for old, new in pairs:
        assert t.count(old) == 1, (path, old[:80], t.count(old))
        t = t.replace(old, new)
    p.write_bytes(t.replace('\n', nl).encode('utf-8'))


edit('crates/mesh-engine/src/qwen36.rs', [
    ("pub static MIX_PROF: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];\nfn prof(", "pub static MIX_PROF: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];\npub fn prof(", ),
])
edit('crates/mesh-engine/src/qwen36/ring.rs', [
    ("        let embedded = self.embedded(next, link)?;\n        let (me, nodes, threads) = (self.me, self.nodes, self.threads);\n        let attention_threads = if self.attention_threads == 0 { threads } else { self.attention_threads };\n        let local = draft_config(&self.local);\n        let draft = self.draft.as_deref_mut().ok_or(EngineError::InvalidConfig(\"this node has no draft head\"))?;\n        let mut stream = draft.input(&local, &embedded, hidden, threads)?;\n        let first = draft.held();\n        let x = norm_rows(&stream, &draft.layer.norm, local.eps, h);\n",
     "        let t0 = Instant::now();\n        let embedded = self.embedded(next, link)?;\n        crate::qwen36::prof(9, t0);\n        let (me, nodes, threads) = (self.me, self.nodes, self.threads);\n        let attention_threads = if self.attention_threads == 0 { threads } else { self.attention_threads };\n        let local = draft_config(&self.local);\n        let draft = self.draft.as_deref_mut().ok_or(EngineError::InvalidConfig(\"this node has no draft head\"))?;\n        let t0 = Instant::now();\n        let mut stream = draft.input(&local, &embedded, hidden, threads)?;\n        crate::qwen36::prof(10, t0);\n        let first = draft.held();\n        let t0 = Instant::now();\n        let x = norm_rows(&stream, &draft.layer.norm, local.eps, h);\n"),
    ("        butterfly_sum_wire(me, nodes, &mut mixed, link, wire)?;\n        for (s, m) in stream.iter_mut().zip(&mixed) {\n            *s += m;\n        }\n        let x = norm_rows(&stream, &draft.layer.experts_norm, local.eps, h);\n        let (mut partial, _, _) = draft.layer.experts_partial(&local, &x, rows, threads)?;\n        butterfly_sum_wire(me, nodes, &mut partial, link, wire)?;\n",
     "        crate::qwen36::prof(11, t0);\n        let t0 = Instant::now();\n        butterfly_sum_wire(me, nodes, &mut mixed, link, wire)?;\n        crate::qwen36::prof(12, t0);\n        for (s, m) in stream.iter_mut().zip(&mixed) {\n            *s += m;\n        }\n        let t0 = Instant::now();\n        let x = norm_rows(&stream, &draft.layer.experts_norm, local.eps, h);\n        let (mut partial, _, _) = draft.layer.experts_partial(&local, &x, rows, threads)?;\n        crate::qwen36::prof(13, t0);\n        let t0 = Instant::now();\n        butterfly_sum_wire(me, nodes, &mut partial, link, wire)?;\n        crate::qwen36::prof(14, t0);\n"),
])
edit('crates/mesh-model/examples/qwen36-mix-profile.rs', [
    ("use mesh_model::qwen36::load_qwen36_nodes_with;", "use mesh_model::qwen36::{load_qwen36_mtp, load_qwen36_nodes_with};"),
    ("    let nodes = load_qwen36_nodes_with(&checkpoint, NODES, &(0..NODES).collect::<Vec<_>>(), true)?;\n",
     "    let nodes = load_qwen36_nodes_with(&checkpoint, NODES, &(0..NODES).collect::<Vec<_>>(), true)?;\n    let head = if with_head { Some(load_qwen36_mtp(&checkpoint)?.ok_or(\"no draft head in the checkpoint\")?) } else { None };\n    let head = &head;\n"),
    ("    let (mut tokens, mut threads, mut reps) = (2048_usize, 2_usize, 3_usize);\n    while let Some(flag) = it.next() {\n        let value: usize = it.next().ok_or(\"a flag needs a value\")?.parse()?;\n        match flag.as_str() {\n",
     "    let (mut tokens, mut threads, mut reps, mut with_head) = (2048_usize, 2_usize, 3_usize, false);\n    while let Some(flag) = it.next() {\n        if flag == \"--head\" {\n            with_head = true;\n            continue;\n        }\n        let value: usize = it.next().ok_or(\"a flag needs a value\")?.parse()?;\n        match flag.as_str() {\n"),
    ("                    let mut node = node.split_embedding().with_integer_stack(IntParts::BASE)?.with_more_integers(true, true, true)?;\n",
     "                    let mut node = node.split_embedding();\n                    if let Some(head) = head {\n                        node.add_draft_head(head)?;\n                        node.set_draft_window(Some(0));\n                    }\n                    let mut node = node.with_integer_stack(IntParts::BASE)?.with_more_integers(true, true, true)?;\n"),
    ("            \"rep {rep}: {tokens} tokens in {wall:.1} s wall ({:.0} tok/s on this machine); a node's average ms: linear inputs {:.0}, rates {:.0}, rows loop {:.0} (heads {:.0}), out {:.0}; full qkv {:.0}, attention rows {:.0}, o {:.0}; node 0 whole passes: mixer {:.0}, experts {:.0}, exchange {:.0}, total {:.0}\",\n            tokens as f64 / wall, p[0], p[1], p[2], p[8], p[3], p[4], p[5], p[6], ms(t.mixer), ms(t.experts), ms(t.exchange), ms(t.total)\n",
     "            \"rep {rep}: {tokens} tokens in {wall:.1} s wall ({:.0} tok/s on this machine); a node's average ms: linear inputs {:.0}, rates {:.0}, rows loop {:.0} (heads {:.0}), out {:.0}; full qkv {:.0}, attention rows {:.0}, o {:.0}; node 0 whole passes: mixer {:.0}, experts {:.0}, exchange {:.0}, total {:.0}; HEAD embed {:.0} join {:.0} mixer {:.0} sum1 {:.0} experts {:.0} sum2 {:.0}\",\n            tokens as f64 / wall, p[0], p[1], p[2], p[8], p[3], p[4], p[5], p[6], ms(t.mixer), ms(t.experts), ms(t.exchange), ms(t.total), p[9], p[10], p[11], p[12], p[13], p[14]\n"),
])
print('patched')
