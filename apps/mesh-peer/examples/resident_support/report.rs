use mesh_model::{CacheMetrics, Result};
use mesh_peer::Peer;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
/// Short runs keep every logit; longer ones keep the first four and the last
/// step for the independent tolerance check, and a SHA-256 of all of them so
/// executions can still be compared bit for bit at every step.
fn keeps_logits(step: usize, steps: usize) -> bool {
    steps <= 4 || step < 4 || step + 1 == steps
}
#[allow(dead_code)]
pub fn step(step: usize, steps: usize, token: u32, logits: &[f32], wall_ms: f64) -> Value {
    let mut hash = Sha256::new();
    for v in logits {
        hash.update(v.to_le_bytes());
    }
    let digest: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let mut record = json!({"step":step,"token":token,"logits_sha256":digest,"wall_ms":wall_ms});
    if keeps_logits(step, steps) {
        record["logits"] = json!(logits);
    }
    record
}
#[allow(dead_code)]
pub fn cache(c: CacheMetrics) -> Value {
    json!({"hits":c.hits,"misses":c.misses,"load_attempts":c.load_attempts,
        "load_failures":c.load_failures,"evictions":c.evictions,"resident_bytes":c.resident_bytes,
        "peak_resident_bytes":c.peak_resident_bytes})
}
/// Laboratory attribution of the dense hand-off: `MESH_LAB_DENSE_SCOPED=1` starts a scoped thread per
/// dense projection (the behavior before ADR 0065). Honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn dense_handoff_override() -> Result<()> {
    if std::env::var("MESH_LAB_DENSE_SCOPED").as_deref() != Ok("1") {
        return Ok(());
    }
    if !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !std::path::Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("the dense hand-off override needs an owned Linux pilot node".into());
    }
    mesh_engine::bf16::set_dense_scoped_threads();
    Ok(())
}
/// Whether the requests of one layer share a pipelined operation (the default). The laboratory
/// control `MESH_LAB_NO_PIPELINE=1` sends them one at a time; honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn requests_pipelined() -> Result<bool> {
    if std::env::var("MESH_LAB_NO_PIPELINE").as_deref() != Ok("1") {
        return Ok(true);
    }
    if !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !std::path::Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("the request pipelining override needs an owned Linux pilot node".into());
    }
    Ok(false)
}
/// Whether the groups of experts of a layer go to an owner in one request (ADR 0100, the default), which lets the owner see them together and run them side by side;
/// `MESH_LAB_GROUP_PIPELINED=1` sends one request for each group, pipelined, as before, so a campaign can compare. Honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn groups_single() -> Result<bool> {
    if std::env::var("MESH_LAB_GROUP_PIPELINED").as_deref() != Ok("1") {
        return Ok(true);
    }
    lab_node_only("the group requests override")?;
    Ok(false)
}
/// Whether the experts of the rows of a prompt are asked together, each expert once a layer (the default of a plain decoding with the attention on the owners, PERF-165);
/// `MESH_LAB_PROMPT_ONE_BY_ONE=1` asks once a row, as before, so a campaign can compare. Honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn prompt_together() -> Result<bool> {
    if std::env::var("MESH_LAB_PROMPT_ONE_BY_ONE").as_deref() != Ok("1") {
        return Ok(true);
    }
    lab_node_only("the prompt one-by-one control")?;
    Ok(false)
}
/// Whether an owner runs the groups of a layer that it receives in one request one after the other, each on the engine's threads (laboratory control, ADR 0100); the default runs them
/// side by side when that is worth it. `MESH_LAB_GROUPS_ONE_BY_ONE=1`. Honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn groups_one_by_one() -> Result<bool> {
    if std::env::var("MESH_LAB_GROUPS_ONE_BY_ONE").as_deref() != Ok("1") {
        return Ok(false);
    }
    lab_node_only("the groups-one-by-one control")?;
    Ok(true)
}
/// Whether the vocabulary head stays on the session peer (laboratory control). Distributed
/// generation computes it by row shards on the owners (ADR 0066, stage 1); `MESH_LAB_LOCAL_HEAD=1`
/// keeps it on the session peer so a campaign can compare both. Honored only on an owned Linux
/// pilot node.
#[allow(dead_code)]
pub fn local_head() -> Result<bool> {
    if std::env::var("MESH_LAB_LOCAL_HEAD").as_deref() != Ok("1") {
        return Ok(false);
    }
    if !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !std::path::Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("the local head control needs an owned Linux pilot node".into());
    }
    Ok(true)
}
/// Laboratory control (ADR 0075): `MESH_LAB_LOCAL_QKV=1` keeps the query, key and value projections of a decode step on the
/// session peer, as before the rows were asked from the owners, so a campaign can compare both. Honored only on an owned
/// Linux pilot node.
#[allow(dead_code)]
pub fn local_qkv() -> Result<bool> {
    if std::env::var("MESH_LAB_LOCAL_QKV").as_deref() != Ok("1") {
        return Ok(false);
    }
    if !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !std::path::Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err(
            "the local query, key and value control needs an owned Linux pilot node".into(),
        );
    }
    Ok(true)
}
/// Laboratory control (ADR 0075): `MESH_LAB_QKV_SPAWN=1` asks the owners for the query, key and value rows of every layer with
/// threads started for that call, instead of the long-lived threads of the default, so a campaign can tell what starting
/// threads costs. Honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn qkv_spawn() -> Result<bool> {
    if std::env::var("MESH_LAB_QKV_SPAWN").as_deref() != Ok("1") {
        return Ok(false);
    }
    if !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !std::path::Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("the per-call threads control needs an owned Linux pilot node".into());
    }
    Ok(true)
}
/// Laboratory control (the second round of corrections): `MESH_LAB_SPIN_US=<n>` makes the engine's helper threads spin up to `n` microseconds (at most 200) for their next task before they park, so a campaign can
/// tell what the wake of a parked thread costs on the nodes. Honored only on an owned Linux pilot node. Returns the setting (0 when absent).
#[allow(dead_code)]
pub fn spin_micros() -> Result<u64> {
    let Ok(text) = std::env::var("MESH_LAB_SPIN_US") else {
        return Ok(0);
    };
    lab_node_only("the helper spin control")?;
    let micros: u64 = text
        .parse()
        .map_err(|_| "MESH_LAB_SPIN_US must be a number")?;
    if micros > 200 {
        return Err("MESH_LAB_SPIN_US is at most 200".into());
    }
    mesh_engine::bf16::set_helper_spin(micros);
    Ok(micros)
}
fn lab_node_only(what: &str) -> Result<()> {
    if !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !std::path::Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err(format!("{what} needs an owned Linux pilot node").into());
    }
    Ok(())
}
/// Laboratory approximation of the experts of an owner (ADR 0079): `MESH_LAB_SKIP_ACTIVATION` and `MESH_LAB_SKIP_INPUT` (0 to 4, an
/// index into the shares 0.1%, 1%, 5%, 10% and 20% of the energy) leave out the smallest entries of the activation of every expert, and
/// of its input, as the activation census counted them. Off by default; honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn approximation() -> Result<(Option<usize>, Option<usize>)> {
    let read = |name: &str| -> Result<Option<usize>> {
        let Ok(text) = std::env::var(name) else {
            return Ok(None);
        };
        let index: usize = text.parse()?;
        if index >= mesh_engine::bf16::census::EPSILONS.len() {
            return Err(format!("{name} is an index from 0 to 4").into());
        }
        lab_node_only("the laboratory approximation")?;
        Ok(Some(index))
    };
    Ok((
        read("MESH_LAB_SKIP_ACTIVATION")?,
        read("MESH_LAB_SKIP_INPUT")?,
    ))
}
/// Laboratory selection of the neurons of an owner's experts (ADR 0081, second part): `MESH_LAB_NEURON_SELECT=<bits>,<keep percent>`, for example
/// `3,55`. Each expert keeps a copy of its gate and up at that many bits a weight (2 to 4), ranks its neurons with it for every token and computes
/// only the best share (10 to 100 percent) from the original BF16 weights; an approximation, off by default, honored only on an owned Linux pilot
/// node.
#[allow(dead_code)]
pub fn neuron_select() -> Result<Option<mesh_engine::bf16::select::Setting>> {
    let Ok(text) = std::env::var("MESH_LAB_NEURON_SELECT") else {
        return Ok(None);
    };
    lab_node_only("the neuron selection")?;
    let (bits, keep) = text.split_once(',').ok_or(
        "MESH_LAB_NEURON_SELECT is the bits a weight and the percent kept, separated by a comma",
    )?;
    Ok(Some(mesh_engine::bf16::select::Setting::new(
        bits.parse()?,
        keep.parse()?,
    )?))
}
/// Laboratory low-bit experts of an owner (ADR 0097): `MESH_LAB_LOWBIT=<bits>` (2 to 5), or `<gate/up bits>/<down bits>`, either followed by `:sq`
/// for the scale that minimizes the squared error of each group instead of the largest weight. Each expert is computed whole from a copy of
/// its three matrices at that many bits a weight (groups of 32, one 16-bit scale), not from the BF16 weights; an approximation, off by default,
/// honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn lowbit() -> Result<Option<mesh_engine::bf16::select::LowBitSetting>> {
    let Ok(text) = std::env::var("MESH_LAB_LOWBIT") else {
        return Ok(None);
    };
    lab_node_only("the low-bit experts")?;
    Ok(Some(mesh_engine::bf16::select::LowBitSetting::parse(
        &text,
    )?))
}
/// The kernel and the wakes of the laboratory low-bit experts (ADR 0097, fourth test): `MESH_LAB_LOWBIT_PLAN=<one-row|rows2|vnni2|avx512>+<1wake|1wake-yield|2wakes>`. Every plan gives
/// the same bits; they differ in speed. A kernel the CPU lacks is refused, not replaced. Without it the plan is `one-row+2wakes` (PERF-145; `rows2+1wake` was 45% to 50% slower with two to eight users); honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn lowbit_plan() -> Result<Option<mesh_engine::bf16::select::LowBitPlan>> {
    let Ok(text) = std::env::var("MESH_LAB_LOWBIT_PLAN") else {
        return Ok(None);
    };
    lab_node_only("the low-bit plan")?;
    let plan = mesh_engine::bf16::select::LowBitPlan::parse(&text)?;
    if !plan.kernel.available() {
        return Err(format!(
            "the kernel {} is not available on this CPU",
            plan.kernel.name()
        )
        .into());
    }
    Ok(Some(plan))
}
/// The low-bit copy as the only form of every expert (ADR 0097, eighth test, PERF-147): on by default for an owner with `MESH_LAB_LOWBIT`. The BF16 weights are
/// let go as each expert's copy is built, so the owner holds the copies alone (0.46 of the exact owner's memory); the output is the same bit for bit.
/// `MESH_LAB_LOWBIT_ONLY=0` keeps the BF16 weights next to the copy, for comparisons; honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn lowbit_only() -> Result<bool> {
    let Ok(text) = std::env::var("MESH_LAB_LOWBIT_ONLY") else {
        return Ok(true);
    };
    lab_node_only("the low-bit copy next to the BF16 weights")?;
    match text.as_str() {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err("MESH_LAB_LOWBIT_ONLY is 0, 1 or absent".into()),
    }
}
/// A text to score instead of generating (ADR 0079): `MESH_LAB_TEACHER_TEXT` names a text file and `MESH_LAB_TEACHER_TOKENS` (64 to 4096,
/// 2048 by default) bounds how many of its tokens are used. Honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn teacher_text() -> Result<Option<(std::path::PathBuf, usize)>> {
    let Ok(path) = std::env::var("MESH_LAB_TEACHER_TEXT") else {
        return Ok(None);
    };
    lab_node_only("the text to score")?;
    let count: usize = match std::env::var("MESH_LAB_TEACHER_TOKENS") {
        Ok(text) => text.parse()?,
        Err(_) => 2048,
    };
    if !(64..=16384).contains(&count) {
        return Err("the tokens to score are 64 to 16384".into());
    }
    Ok(Some((path.into(), count)))
}
/// Where to write the second moments of the inputs of some projections while a text is scored (ADR 0081): `MESH_LAB_COVARIANCE_FILE`, an
/// absolute path of a file that does not exist yet. Honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn covariance_file() -> Result<Option<std::path::PathBuf>> {
    let Ok(path) = std::env::var("MESH_LAB_COVARIANCE_FILE") else {
        return Ok(None);
    };
    lab_node_only("the second moment file")?;
    let path = std::path::PathBuf::from(path);
    if !path.is_absolute() || path.exists() {
        return Err("the second moment file is a new absolute path".into());
    }
    Ok(Some(path))
}
/// Replicas (ADR 0078): `MESH_LAB_REPLICAS=1` makes an owner hold, besides its own quarter of the experts, the previous quarter, so that
/// every expert is held by two owners. Honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn replicas() -> Result<bool> {
    if std::env::var("MESH_LAB_REPLICAS").as_deref() != Ok("1") {
        return Ok(false);
    }
    if !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !std::path::Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("the replicas switch needs an owned Linux pilot node".into());
    }
    Ok(true)
}
/// Share of the experts (percent, 0 to 100, 100 by default) whose second owner a session peer may use when the owners hold replicas
/// (ADR 0078): 0 asks every expert of its primary owner, as before replicas, so a campaign can compare on the same nodes. Honored
/// only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn replica_use() -> Result<usize> {
    let Ok(text) = std::env::var("MESH_LAB_REPLICA_USE") else {
        return Ok(100);
    };
    let percent: usize = text.parse()?;
    if percent > 100 {
        return Err("the replica share is a percent from 0 to 100".into());
    }
    if !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !std::path::Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("the replica share control needs an owned Linux pilot node".into());
    }
    Ok(percent)
}
/// The owners that hold the rows of the query, key and value matrices when nothing says otherwise (ADR 0085, ADR 0095): the first eight of a
/// ring, or all of a ring of eight or fewer. Asking sixteen owners for them was measured slower than asking eight (PERF-124).
pub fn default_qkv_owners(owners: usize) -> usize {
    owners.min(8)
}
/// Whether the prompt's query, key and value rows come from the owners when nothing says otherwise (ADR 0089, ADR 0095): in a ring of more than
/// eight owners, the one it was measured in (PERF-128, PERF-129: exact and faster). In smaller rings it has not been measured, so the session
/// peer keeps its own matrices there.
pub fn default_prompt_qkv(owners: usize) -> bool {
    owners > 8
}
/// How many owners hold the rows of the query, key and value matrices and are asked for them (ADR 0085): the first `N` of the `owners` of the
/// ring, the first eight of a ring of sixteen and all of a smaller ring by default (`default_qkv_owners`). `MESH_LAB_QKV_OWNERS=N`, with N a divisor
/// of the 2,048 rows and at most the owner count, is read by the owner and by the session peer and honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn qkv_owners(owners: usize) -> Result<usize> {
    let Ok(text) = std::env::var("MESH_LAB_QKV_OWNERS") else {
        return Ok(default_qkv_owners(owners));
    };
    let parts = parse_qkv_owners(&text, owners)?;
    lab_node_only("the number of owners of the query, key and value rows")?;
    Ok(parts)
}
/// How many owners hold the prompt's query, key and value rows and are asked for them (ADR 0090): the first `N` of the `owners` of the ring, the
/// same as the decode steps' (`qkv_owners`) unless `MESH_LAB_PROMPT_QKV_OWNERS=N` says otherwise, with N a divisor of the 2,048 rows and at most the
/// owner count. An owner that is not among the decode steps' holds a share of its own under other identifiers. Read by the owner and by the session
/// peer; honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn prompt_qkv_owners(owners: usize, qkv_owners: usize) -> Result<usize> {
    let Ok(text) = std::env::var("MESH_LAB_PROMPT_QKV_OWNERS") else {
        return Ok(qkv_owners);
    };
    let parts = parse_qkv_owners(&text, owners)?;
    lab_node_only("the number of owners of the prompt's query, key and value rows")?;
    Ok(parts)
}
/// Whether the owners that hold the query, key and value rows are asked for those of the prompt step too (the tokens of the prompt together,
/// each owner reading its rows once), instead of the session peer's own matrices (ADR 0089). By default it is on where it was measured
/// (`default_prompt_qkv`) and `possible` (the rows are on the owners, the threads are long-lived and no text is scored); `MESH_LAB_PROMPT_QKV=1`
/// forces it on, which fails if it is not possible, and `MESH_LAB_PROMPT_QKV=0` forces it off. Both are honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn prompt_qkv(owners: usize, possible: bool) -> Result<bool> {
    match std::env::var("MESH_LAB_PROMPT_QKV").as_deref() {
        Err(_) => Ok(possible && default_prompt_qkv(owners)),
        Ok("1") => {
            lab_node_only("the prompt rows from the owners")?;
            Ok(true)
        }
        Ok("0") => {
            lab_node_only("the prompt rows from the session peer")?;
            Ok(false)
        }
        Ok(_) => Err("MESH_LAB_PROMPT_QKV is 1 or 0".into()),
    }
}
/// Laboratory switch (ADR 0088): `MESH_LAB_SCALAR_REFERENCE=1` puts the reference arithmetic back in the paths of the session peer that have a
/// side-by-side version (the router, the scores, the rotation, the sums), so that a campaign compares both on the same nodes. Honored only on an
/// owned Linux pilot node.
#[allow(dead_code)]
pub fn scalar_reference() -> Result<bool> {
    if std::env::var("MESH_LAB_SCALAR_REFERENCE").as_deref() != Ok("1") {
        return Ok(false);
    }
    lab_node_only("the scalar reference switch")?;
    mesh_engine::exact::set_reference(true);
    Ok(true)
}
/// Laboratory profile of the phases of a token on the session peer (ADR 0087): `MESH_LAB_STEP_PROFILE=1` counts the time of each phase of a
/// step, the prompt step and the decode steps apart. Honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn step_profile() -> Result<bool> {
    if std::env::var("MESH_LAB_STEP_PROFILE").as_deref() != Ok("1") {
        return Ok(false);
    }
    lab_node_only("the step profile")?;
    mesh_engine::profile::set(true);
    Ok(true)
}
/// The profile as the session peer reports it: for the prompt steps and the decode steps the wall time of the steps and, for each phase, its
/// milliseconds and calls; null when the profile is off.
#[allow(dead_code)]
pub fn step_profile_report(
    enabled: bool,
    prompt_ms: f64,
    decode_ms: f64,
    generations: usize,
    decode_steps: usize,
) -> Value {
    if !enabled {
        return Value::Null;
    }
    let mut modes = [serde_json::Map::new(), serde_json::Map::new()];
    for (decode, name, nanoseconds, calls) in mesh_engine::profile::snapshot() {
        modes[usize::from(decode)].insert(
            name.to_owned(),
            json!({"ms": nanoseconds as f64 / 1e6, "calls": calls}),
        );
    }
    let [prompt, decode] = modes;
    json!({
        "prompt": {"wall_ms": prompt_ms, "generations": generations, "phases": prompt},
        "decode": {"wall_ms": decode_ms, "steps": decode_steps, "phases": decode}
    })
}
/// How many owners hold the rows of the attention output projection and are asked for them (ADR 0086): the first `N` of the `owners`
/// of the ring, none by default (the session peer keeps the matrix, as before). `MESH_LAB_OUT_OWNERS=N`, with N a divisor of the 2,048
/// rows and at most the owner count, is read by the owner and by the session peer and honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn out_owners(owners: usize) -> Result<usize> {
    let Ok(text) = std::env::var("MESH_LAB_OUT_OWNERS") else {
        return Ok(0);
    };
    let parts = parse_qkv_owners(&text, owners)?;
    lab_node_only("the number of owners of the output projection rows")?;
    Ok(parts)
}
/// How many owners hold a share of the attention by heads and are asked for it (ADR 0100): the first `N` of the `owners` of the ring, none by default. `MESH_LAB_ATTENTION_OWNERS=N`
/// (1 to 16, at most the owner count; the heads of the model must split into `N` equal shares, which the owner checks when it builds them) is read by the owner and by the session peer
/// and honored only on an owned Linux pilot node. With it the session peer keeps no K/V cache and computes no attention: the owners do.
#[allow(dead_code)]
pub fn attention_owners(owners: usize) -> Result<usize> {
    let Ok(text) = std::env::var("MESH_LAB_ATTENTION_OWNERS") else {
        return Ok(0);
    };
    let parts: usize = text.parse()?;
    if parts == 0 || parts > owners || parts > 16 {
        return Err(
            "MESH_LAB_ATTENTION_OWNERS is from 1 to 16 and at most the number of owners".into(),
        );
    }
    lab_node_only("the attention by heads")?;
    Ok(parts)
}
/// How many tokens a pass guesses ahead and verifies (ADR 0100): `MESH_LAB_SPECULATE=K`, 1 to 15, none by default. Needs the attention by heads. Honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn speculate() -> Result<usize> {
    let Ok(text) = std::env::var("MESH_LAB_SPECULATE") else {
        return Ok(0);
    };
    let k: usize = text.parse()?;
    if !(1..=15).contains(&k) {
        return Err("MESH_LAB_SPECULATE is from 1 to 15".into());
    }
    lab_node_only("the verification of guessed tokens")?;
    Ok(k)
}
/// The most positions a session may hold in the owners' attention by heads (ADR 0100): `MESH_LAB_ATTENTION_CAPACITY=N`, 64 to 4096, 512 by default. The owner reads it (the cache of
/// a session starts at 256 positions and doubles as the session needs, up to this) and so does the session peer, which refuses at the start a run whose prompt, tokens to generate
/// and guesses would not fit. A prompt longer than 64 tokens and more than 32 tokens generated are possible only with the attention by heads. Honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn attention_capacity() -> Result<usize> {
    let Ok(text) = std::env::var("MESH_LAB_ATTENTION_CAPACITY") else {
        return Ok(512);
    };
    let capacity: usize = text.parse()?;
    if !(64..=4096).contains(&capacity) {
        return Err("MESH_LAB_ATTENTION_CAPACITY is from 64 to 4096".into());
    }
    lab_node_only("the capacity of the attention by heads")?;
    Ok(capacity)
}
/// Laboratory (ADR 0100): from the second generation of a run on, the guesses are the tokens the first generation produced, which greedy decoding gives again, so that every
/// guess is right and the cost of a pass of `K + 1` rows is measured apart from how good a guess is. `MESH_LAB_SPECULATE_REPLAY=1`, needs `MESH_LAB_SPECULATE`.
#[allow(dead_code)]
pub fn speculate_replay() -> Result<bool> {
    if std::env::var("MESH_LAB_SPECULATE_REPLAY").as_deref() != Ok("1") {
        return Ok(false);
    }
    lab_node_only("the replay of guesses")?;
    Ok(true)
}
/// `text` as a number of owners for the rows: a divisor of the rows of the matrices and at most the `owners` of the ring. The rows are the
/// 2,048 of OLMoE's matrices; the key and the value of Qwen3-30B-A3B have 512, the query 4,096 and the output 2,048, so any divisor of 512
/// serves both models (1, 2, 4, 8 and 16 for the ring sizes of the pilot).
fn parse_qkv_owners(text: &str, owners: usize) -> Result<usize> {
    let parts: usize = text.parse()?;
    if parts == 0 || parts > owners || !512_usize.is_multiple_of(parts) {
        return Err(
            "MESH_LAB_QKV_OWNERS is a divisor of 512 and at most the number of owners".into(),
        );
    }
    Ok(parts)
}
/// Laboratory control (ADR 0076): `MESH_LAB_EXPERT_SPAWN=1` hands the experts of every layer to the owners with threads started for
/// that layer, as before, instead of the long-lived threads of the default, so a campaign can tell what starting threads costs.
/// Honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn expert_spawn() -> Result<bool> {
    if std::env::var("MESH_LAB_EXPERT_SPAWN").as_deref() != Ok("1") {
        return Ok(false);
    }
    if !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !std::path::Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("the per-layer threads control needs an owned Linux pilot node".into());
    }
    Ok(true)
}
/// Laboratory attribution of the resident layout of the BF16 matrices (ADR 0069): the experts, `o`, `v` and head
/// matrices that qualify are kept in the exact 12-bit split form by default; `MESH_LAB_RESIDENT_LAYOUT=plain` keeps
/// the original words, only to attribute the gain. It must be applied before any weight is loaded. Honored only on
/// an owned Linux pilot node.
/// Laboratory control (ADR 0098): `MESH_LAB_DENSE_LOWBIT=q,k,v,o` (four numbers from 2 to 5) holds the four attention matrices of every layer as low-bit copies of that many bits a
/// weight, built from the BF16 words as each layer is loaded (a third of the bytes; the projections become an approximation). It must be applied before any weight is
/// loaded. Honored only on an owned Linux pilot node. The bits are returned, to be reported.
#[allow(dead_code)]
pub fn dense_lowbit() -> Result<Option<[u8; 4]>> {
    let Ok(text) = std::env::var("MESH_LAB_DENSE_LOWBIT") else {
        return Ok(None);
    };
    lab_node_only("the low-bit attention matrices")?;
    let numbers: Vec<u8> = text
        .split(',')
        .map(|part| part.parse::<u8>())
        .collect::<std::result::Result<_, _>>()
        .map_err(|_| "MESH_LAB_DENSE_LOWBIT is four numbers from 2 to 5 separated by commas")?;
    let bits: [u8; 4] = numbers
        .try_into()
        .map_err(|_| "MESH_LAB_DENSE_LOWBIT is four numbers from 2 to 5 separated by commas")?;
    mesh_engine::set_dense_lowbit(Some(bits))?;
    Ok(Some(bits))
}
#[allow(dead_code)]
pub fn resident_layout_override() -> Result<()> {
    let Ok(value) = std::env::var("MESH_LAB_RESIDENT_LAYOUT") else {
        return Ok(());
    };
    if value != "plain" {
        return Err("MESH_LAB_RESIDENT_LAYOUT accepts only plain".into());
    }
    if !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !std::path::Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("the resident layout override needs an owned Linux pilot node".into());
    }
    mesh_engine::bf16::set_resident_layout(mesh_engine::bf16::ResidentLayout::Plain);
    Ok(())
}
/// Laboratory profile of where the time of a token goes outside the experts (`MESH_LAB_DENSE_PROFILE=1`): the time in
/// the dense projections of the attention and of the router is counted by the engine. Honored only on an owned Linux
/// pilot node.
#[allow(dead_code)]
pub fn dense_profile_override() -> Result<bool> {
    if std::env::var("MESH_LAB_DENSE_PROFILE").as_deref() != Ok("1") {
        return Ok(false);
    }
    if !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !std::path::Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("the dense profile needs an owned Linux pilot node".into());
    }
    mesh_engine::set_dense_profile(true);
    Ok(true)
}
/// The profile counted since the start of the process (milliseconds and calls), with the time the example itself spent
/// recording each step (hashing the logits and keeping a window of them).
#[allow(dead_code)]
pub fn dense_profile_report(enabled: bool, record_ms: f64) -> Value {
    if !enabled {
        return Value::Null;
    }
    let [bf16, f32] = mesh_engine::dense_profile();
    let ms = |ns: u64| ns as f64 / 1e6;
    json!({"bf16_projection_ms":ms(bf16.0),"bf16_projection_calls":bf16.1,"f32_projection_ms":ms(f32.0),"f32_projection_calls":f32.1,"step_record_ms":record_ms})
}
/// How many connections an owner serves at once (laboratory, ADR 0073): one by default, as before; up to eight with
/// `MESH_LAB_OWNER_CONNECTIONS`, so that several session peers use its experts at the same time. Honored only on an
/// owned Linux pilot node.
#[allow(dead_code)]
pub fn owner_connections() -> Result<usize> {
    let Ok(value) = std::env::var("MESH_LAB_OWNER_CONNECTIONS") else {
        return Ok(1);
    };
    let count: usize = value.parse()?;
    if !(1..=8).contains(&count) {
        return Err("MESH_LAB_OWNER_CONNECTIONS accepts 1 to 8".into());
    }
    if count > 1
        && (!cfg!(target_os = "linux")
            || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
            || !std::path::Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file())
    {
        return Err("concurrent owner connections need an owned Linux pilot node".into());
    }
    Ok(count)
}
/// A file whose appearance ends an owner that serves for as long as session peers use it (laboratory, ADR 0073):
/// `MESH_LAB_OWNER_STOP_FILE` must be exactly the stop file of the owned pilot node. Honored only on an owned Linux
/// pilot node.
#[allow(dead_code)]
pub fn owner_stop_file() -> Result<Option<std::path::PathBuf>> {
    let Ok(value) = std::env::var("MESH_LAB_OWNER_STOP_FILE") else {
        return Ok(None);
    };
    if value != "/opt/mesh-moe-pilot/owner-stop"
        || !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !std::path::Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("the owner stop file needs an owned Linux pilot node".into());
    }
    Ok(Some(value.into()))
}
/// What the resident layout did in this process: the layout requested and, for the split form, how many
/// matrices qualified, how many stayed plain and the bytes saved.
#[allow(dead_code)]
pub fn layout_report() -> Value {
    let (split, plain, saved) = mesh_engine::bf16::resident_layout_counts();
    json!({"name":mesh_engine::bf16::resident_layout().name(),"split_matrices":split,"plain_matrices":plain,"bytes_saved":saved})
}
/// Laboratory attribution of the expert worker threads. Product behavior is the default (at most
/// two, bounded by the CPUs available); the override is honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn expert_thread_override() -> Result<()> {
    let Ok(value) = std::env::var("MESH_LAB_EXPERT_THREADS") else {
        return Ok(());
    };
    if !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !std::path::Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("the expert thread override needs an owned Linux pilot node".into());
    }
    mesh_engine::bf16::set_expert_threads_override(value.parse()?)?;
    Ok(())
}
/// Laboratory (ADR 0096): `MESH_LAB_EXPERT_COMBINE` puts the expert calls of an owner through one gate: `count` (count them per expert, nothing else changes),
/// `serial` (one at a time, in arrival order) or `group` (one at a time, the queued calls for the same expert in one pass). Honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn expert_combining() -> Result<Option<mesh_peer::combine::Combining>> {
    use mesh_peer::combine::Combining;
    let Ok(text) = std::env::var("MESH_LAB_EXPERT_COMBINE") else {
        return Ok(None);
    };
    let mode = match text.as_str() {
        "count" => Combining::Count,
        "serial" => Combining::Serial,
        "group" => Combining::Grouped,
        _ => return Err("MESH_LAB_EXPERT_COMBINE is count, serial or group".into()),
    };
    lab_node_only("the expert gate")?;
    Ok(Some(mode))
}
/// What the gate saw (calls and tokens per expert, calls per pass); null without it.
#[allow(dead_code)]
fn combine_json(peer: &Peer) -> Value {
    let Some(r) = peer.combine_report() else {
        return Value::Null;
    };
    json!({"mode":r.mode,"calls":r.calls,"passes":r.passes,"calls_per_pass":r.calls_per_pass,"experts":r.experts})
}
#[allow(dead_code)]
pub fn peer(peer: &Peer) -> Result<Value> {
    let s = peer.model().real_stats()?.ok_or("real model required")?;
    let resident=s.resident.as_ref().map(|r|json!({"expert_ids":r.expert_ids,"payload_bytes":r.payload_bytes,"resident_bytes":r.resident_bytes,"backend":format!("{:?}",r.backend)}));
    let phase = |p: mesh_model::PhaseProfile| json!({"calls":p.calls,"failures":p.failures,"wall_ns":p.wall_ns});
    let mut value = json!({"backend":format!("{:?}",s.backend),"expert_threads":mesh_engine::bf16::expert_threads(),"resident_layout":layout_report(),"dense_rows":peer.dense_rows().iter().map(|r|json!({"matrix":r.matrix(),"row_start":r.row_start(),"rows":r.rows(),"payload_bytes":r.payload_bytes()})).collect::<Vec<_>>(),"dense_service":peer.dense_rows().iter().map(|r|{let s=r.service();json!({"matrix":r.matrix(),"single_calls":s.single_calls,"single_nanos":s.single_nanos,"multi_calls":s.multi_calls,"multi_tokens":s.multi_tokens,"multi_nanos":s.multi_nanos})}).collect::<Vec<_>>(),"cache":cache(s.cache),"expert_combining":combine_json(peer),"resident":resident,
        "source_buffer_capacity":s.source_buffer_capacity,"process":process_limits(),"profile":s.profile.map(|p|json!({"source_read":phase(p.load.source_read),"sha256":phase(p.load.sha256),"decode":phase(p.load.decode),"compute":phase(p.expert_compute)}))});
    if let Some(shards) = peer.attention_shards() {
        let totals = shards.totals();
        value["attention"] = json!({"layers":shards.layers(),"dense_lowbit":mesh_engine::dense_lowbit().map(|b| format!("{},{},{},{}", b[0], b[1], b[2], b[3])),"calls":totals.calls,"tokens":totals.tokens,"nanos":totals.nanos,"rollbacks":totals.rollbacks,"sessions":totals.sessions,"open_sessions":shards.open_sessions()});
    }
    let (requests, groups, side) = mesh_peer::group_pool::totals();
    value["groups"] = json!({"mode":if peer.model().groups_side_by_side() {"side-by-side"} else {"one-by-one"},"requests":requests,"groups":groups,"side_by_side_requests":side});
    if mesh_engine::bf16::census::enabled() {
        value["activation_census"] = census_json();
    }
    if mesh_engine::bf16::approx::active() {
        let (activation, input) = mesh_engine::bf16::approx::current();
        value["approximation"] = json!({"activation":activation,"input":input});
    }
    if let Some(setting) = mesh_engine::bf16::select::current() {
        value["neuron_select"] = select_json(setting);
    }
    if let Some(setting) = mesh_engine::bf16::select::lowbit_setting() {
        let (experts, bytes, calls) = mesh_engine::bf16::select::lowbit_counts();
        value["lowbit"] = json!({"bits":setting.gate_up,"spec":setting.text(),"plan":mesh_engine::bf16::select::lowbit_plan().text(),"only":mesh_engine::bf16::select::lowbit_only(),"experts":experts,"bytes":bytes,"calls":calls});
    }
    Ok(value)
}

/// What the neuron selection of this process is and has done (ADR 0081, second part): the setting, the experts built with it and the memory
/// it added, and the time of the calls so far by phase as the calling threads saw it.
fn select_json(setting: mesh_engine::bf16::select::Setting) -> Value {
    use mesh_engine::bf16::select;
    let (experts, extra_bytes) = select::counts();
    let (calls, nanos) = select::profile();
    json!({"bits":setting.bits(),"keep_percent":setting.keep_percent(),"experts":experts,"extra_bytes":extra_bytes,
        "calls":calls,"phases":select::PHASES,"phase_nanos":nanos})
}

/// What the activation census has counted so far (ADR 0077), by layer.
fn census_json() -> Value {
    use mesh_engine::bf16::census;
    Value::Array(
        census::report()
            .iter()
            .map(|r| {
                json!({"layer":r.layer,"calls":r.calls,"neurons_per_call":r.neurons_per_call,"epsilons":census::EPSILONS,
                    "left_out_share":r.left_out_share,"output_error_mean":r.output_error_mean,"output_error_max":r.output_error_max,
                    "left_out_histogram":r.left_out_histogram,"inputs_per_call":r.inputs_per_call,
                    "input_left_out_share":r.input_left_out_share,"input_output_error_mean":r.input_output_error_mean,
                    "input_output_error_max":r.input_output_error_max})
            })
            .collect(),
    )
}

/// Laboratory census (ADR 0077): `MESH_LAB_ACTIVATION_CENSUS=1` makes an owner count, for every expert call it serves, how much of the
/// activation and of the input could be left out and how far the output would move; it slows the owner and never changes a result.
/// Honored only on an owned Linux pilot node.
#[allow(dead_code)]
pub fn activation_census() -> Result<bool> {
    if std::env::var("MESH_LAB_ACTIVATION_CENSUS").as_deref() != Ok("1") {
        return Ok(false);
    }
    if !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !std::path::Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("the activation census needs an owned Linux pilot node".into());
    }
    Ok(true)
}

/// The directory of the process's own cgroup (v2), when it has one.
fn cgroup_dir() -> Option<std::path::PathBuf> {
    let group = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("0::").map(str::to_owned))
        })?;
    let relative = std::path::Path::new(group.strip_prefix('/')?);
    if relative
        .components()
        .any(|c| !matches!(c, std::path::Component::Normal(_)))
    {
        return None;
    }
    Some(std::path::Path::new("/sys/fs/cgroup").join(relative))
}

/// CPU time of the process's cgroup, from `cpu.stat`: all of it, and what the quota held back.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuUsage {
    pub usage_usec: u64,
    pub user_usec: u64,
    pub system_usec: u64,
    pub throttled_usec: u64,
    pub nr_throttled: u64,
}

#[allow(dead_code)]
impl CpuUsage {
    pub fn parse(text: &str) -> Option<Self> {
        let mut usage = Self::default();
        let mut seen = 0;
        for line in text.lines() {
            let Some((key, value)) = line.split_once(' ') else {
                continue;
            };
            let Ok(value) = value.trim().parse::<u64>() else {
                continue;
            };
            let field = match key {
                "usage_usec" => &mut usage.usage_usec,
                "user_usec" => &mut usage.user_usec,
                "system_usec" => &mut usage.system_usec,
                "throttled_usec" => &mut usage.throttled_usec,
                "nr_throttled" => &mut usage.nr_throttled,
                _ => continue,
            };
            *field = value;
            seen += 1;
        }
        (seen > 0 && usage.usage_usec > 0).then_some(usage)
    }
    pub fn read() -> Option<Self> {
        Self::parse(&std::fs::read_to_string(cgroup_dir()?.join("cpu.stat")).ok()?)
    }
    /// What was used between two readings, as a report: CPU seconds, the average number of CPUs busy over `window_ms`.
    pub fn since(self, earlier: Self, window_ms: f64) -> Value {
        let used = self.usage_usec.saturating_sub(earlier.usage_usec) as f64 / 1000.;
        json!({"window_ms":window_ms,"cpu_ms":used,"average_cpus":if window_ms>0. {used/window_ms} else {0.},
            "user_ms":self.user_usec.saturating_sub(earlier.user_usec) as f64/1000.,
            "system_ms":self.system_usec.saturating_sub(earlier.system_usec) as f64/1000.,
            "throttled_ms":self.throttled_usec.saturating_sub(earlier.throttled_usec) as f64/1000.,
            "periods_throttled":self.nr_throttled.saturating_sub(earlier.nr_throttled)})
    }
}

pub fn process_limits() -> Value {
    let rss = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|x| x.parse::<u64>().ok())
        });
    let cgroup=cgroup_dir().map(|root|{let read=|name:&str|std::fs::read_to_string(root.join(name)).ok().map(|x|x.trim().to_owned());let stat=|key:&str|std::fs::read_to_string(root.join("memory.stat")).ok().and_then(|s|s.lines().find_map(|l|l.strip_prefix(key).and_then(|r|r.strip_prefix(' ')).and_then(|v|v.trim().parse::<u64>().ok())));json!({"memory_max":read("memory.max"),"swap_max":read("memory.swap.max"),"memory_peak":read("memory.peak"),"memory_current":read("memory.current"),"memory_anon":stat("anon"),"memory_file":stat("file"),"cpu_max":read("cpu.max"),"cpu_usage_usec":CpuUsage::read().map(|c|c.usage_usec)})});
    json!({"peak_rss_kib":rss,"cgroup_v2":cgroup,"io":std::fs::read_to_string("/proc/self/io").ok().map(|s|s.lines().filter_map(|l|l.split_once(':')).filter_map(|(k,v)|v.trim().parse::<u64>().ok().map(|v|(k.to_owned(),json!(v)))).collect::<serde_json::Map<_,_>>())})
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_runs_keep_every_logit_and_long_runs_keep_a_bounded_window() {
        let logits = [1.0_f32, -2.5, 0.0];
        for s in 0..4 {
            assert!(step(s, 4, 7, &logits, 1.0).get("logits").is_some());
        }
        let kept: Vec<_> = (0..32)
            .filter(|s| step(*s, 32, 7, &logits, 1.0).get("logits").is_some())
            .collect();
        assert_eq!(kept, [0, 1, 2, 3, 31]);
    }
    #[test]
    fn the_owners_that_hold_the_attention_rows_are_a_divisor_of_the_rows_and_at_most_the_ring() {
        assert_eq!(parse_qkv_owners("8", 16).unwrap(), 8);
        assert_eq!(parse_qkv_owners("16", 16).unwrap(), 16);
        assert_eq!(parse_qkv_owners("1", 4).unwrap(), 1);
        for bad in ["0", "3", "12", "32", "-1", "", "x"] {
            assert!(parse_qkv_owners(bad, 16).is_err(), "{bad:?}");
        }
        assert!(parse_qkv_owners("8", 4).is_err());
    }
    #[test]
    fn the_defaults_follow_what_was_measured_in_each_ring() {
        // ADR 0095: the rows of the attention from the first eight owners of a ring, the prompt's from the owners in the ring of sixteen.
        for (owners, qkv, prompt) in [(4, 4, false), (8, 8, false), (16, 8, true), (12, 8, true)] {
            assert_eq!(default_qkv_owners(owners), qkv, "{owners} owners");
            assert_eq!(default_prompt_qkv(owners), prompt, "{owners} owners");
            // A default is always a value the explicit setting would accept.
            assert_eq!(
                parse_qkv_owners(&default_qkv_owners(owners).to_string(), owners).ok(),
                Some(qkv)
            );
        }
    }
    #[test]
    fn cpu_stat_is_read_and_differenced() {
        let at = |usage: u64, throttled: u64| {
            CpuUsage::parse(&format!(
                "usage_usec {usage}\nuser_usec {}\nsystem_usec {}\nnr_periods 90\nnr_throttled {}\nthrottled_usec {throttled}\n",
                usage * 3 / 4,
                usage / 4,
                throttled / 1000
            ))
            .unwrap()
        };
        let (first, second) = (at(2_000_000, 0), at(5_000_000, 40_000));
        let report = second.since(first, 1000.);
        assert_eq!(report["cpu_ms"], 3000.);
        assert_eq!(report["average_cpus"], 3.);
        assert_eq!(report["user_ms"], 2250.);
        assert_eq!(report["system_ms"], 750.);
        assert_eq!(report["throttled_ms"], 40.);
        assert_eq!(report["periods_throttled"], 40);
        assert!(CpuUsage::parse("nothing here\n").is_none());
        assert!(CpuUsage::parse("usage_usec 0\n").is_none());
        // A counter that went backwards (another cgroup) never produces a negative use.
        assert_eq!(first.since(second, 1000.)["cpu_ms"], 0.);
    }
    #[test]
    fn hash_covers_exact_little_endian_bits_for_every_step() {
        let a = step(9, 32, 7, &[1.0, 2.0], 1.0);
        let b = step(9, 32, 7, &[1.0, 2.0], 5.0);
        let c = step(9, 32, 7, &[1.0, f32::from_bits(2.0_f32.to_bits() + 1)], 1.0);
        assert_eq!(a["logits_sha256"], b["logits_sha256"]);
        assert_ne!(a["logits_sha256"], c["logits_sha256"]);
        let expected: String = Sha256::digest(
            [1.0_f32, 2.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
        assert_eq!(a["logits_sha256"], expected.as_str());
        assert_eq!(a["logits_sha256"].as_str().unwrap().len(), 64);
    }
}
