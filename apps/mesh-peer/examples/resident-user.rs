//! Cloud-only: one user of a mesh of universal peers (ADR 0073). This peer keeps the dense weights and the router and
//! holds no expert: every expert and every block of the vocabulary head is asked from the owners (four, eight or sixteen,
//! ADR 0083), one of which is on the same node (over the loopback). The prompt is generated `GENERATIONS` times in a row, starting at a given instant,
//! so that several users on several nodes run at the same time and the owners serve them at once.
//! `ROOT PROMPT NEW_TOKENS GENERATIONS START_AT_UNIX_MS IDENTITY CONFIG CACHE_MIB --cloud-lab`
// The report of the session peer is one long `json!`, which now carries the text it generated.
#![recursion_limit = "512"]
use mesh_engine::{OutputHead, ProjectionKernel, SITE_ATTENTION, SITE_EXPERT_INPUT, Tensor};
use mesh_model::{
    ExpertPolicy, GenerationLimits, GreedyModel, LayerOut, LayerQkv, LayerQkvTokens, RealCatalog,
    RepetitionDrafter, Result, SpeculationStats, TokenGroup,
};
use mesh_peer::{Peer, tls::TlsPeerSet};
use serde_json::{Value, json};
use std::{
    cell::{Cell, RefCell},
    path::Path,
    sync::Mutex,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
#[path = "resident_support/all_remote.rs"]
mod all_remote;
#[allow(dead_code)]
#[path = "../../../crates/mesh-model/examples/stack_support/bundles.rs"]
mod bundles;
#[path = "resident_support/covariance.rs"]
mod covariance;
#[path = "resident_support/dispatch.rs"]
mod dispatch;
#[allow(dead_code)]
#[path = "session_support/lab_network.rs"]
mod lab_network;
#[path = "cloud_support/model.rs"]
mod model;
#[path = "resident_support/remote.rs"]
mod remote;
#[path = "resident_support/report.rs"]
mod report;

/// Guesses the tokens a first generation of the same prompt produced (laboratory, ADR 0100): greedy decoding gives them again, so every guess is right.
struct ReplayDrafter {
    truth: Vec<u32>,
    prompt: usize,
}
impl mesh_model::Drafter for ReplayDrafter {
    fn propose(&mut self, context: &[u32], max: usize) -> Vec<u32> {
        let generated = context.len().saturating_sub(self.prompt);
        self.truth
            .get(generated..)
            .map_or_else(Vec::new, |rest| rest[..rest.len().min(max)].to_vec())
    }
}

/// What one owner is asked for the experts of a layer when several rows of a pass chose them (ADR 0100): for each group its in-layer expert, the rows of the tokens that chose
/// it laid out one after the other, and their number.
struct GroupJob {
    layer: usize,
    groups: Vec<(usize, Vec<f32>, usize)>,
}

/// Tokens of a chunk of a text to score (ADR 0079): the first `TEACHER_PROMPT` are the prompt, the others are fed back one at a time.
const TEACHER_CHUNK: usize = 64;
const TEACHER_PROMPT: usize = 8;

/// The cost of the next token of a text under the model, summed over the positions scored, and how often the model's top choice is it.
#[derive(Default)]
struct TeacherScore {
    positions: usize,
    agree: usize,
    nll: f64,
    // The cost of each position and the model's top choice there, so that two runs can be compared position by position.
    costs: Vec<f64>,
    tops: Vec<u32>,
}
impl TeacherScore {
    fn add(&mut self, logits: &[f32], target: u32, top: u32) {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let log_sum = f64::from(max)
            + logits
                .iter()
                .map(|v| (f64::from(*v) - f64::from(max)).exp())
                .sum::<f64>()
                .ln();
        let cost = log_sum - f64::from(logits[target as usize]);
        self.nll += cost;
        self.costs.push((cost * 1e5).round() / 1e5);
        self.tops.push(top);
        self.positions += 1;
        self.agree += usize::from(top == target);
    }
    fn report(&self, chunks: usize) -> Value {
        let mean = self.nll / self.positions.max(1) as f64;
        json!({"positions":self.positions,"chunks":chunks,"mean_nll":mean,"perplexity":mean.exp(),
            "top1_agreement":self.agree as f64 / self.positions.max(1) as f64,"costs":self.costs,"tops":self.tops})
    }
}
/// The tokens of a text file for scoring: line by line (the tokenizer takes short pieces), up to `count`, a whole number of chunks.
fn teacher_tokens(
    tokenizer: &mesh_model::TextTokenizer,
    path: &Path,
    count: usize,
) -> Result<Vec<u32>> {
    let text = std::fs::read_to_string(path)?;
    if text.len() > 1 << 20 {
        return Err("text to score over one MiB".into());
    }
    let mut tokens = Vec::new();
    'lines: for line in text.lines() {
        // Pieces of at most about 200 bytes, cut at a space.
        let mut rest = line.trim();
        while !rest.is_empty() {
            let mut end = rest.len().min(200);
            while !rest.is_char_boundary(end) {
                end -= 1;
            }
            if end < rest.len() {
                end = rest[..end].rfind(' ').map_or(end, |at| at + 1);
            }
            let (piece, tail) = rest.split_at(end);
            tokens.extend(tokenizer.encode(piece.trim(), false)?);
            rest = tail.trim_start();
            if tokens.len() >= count {
                break 'lines;
            }
        }
    }
    tokens.truncate(count / TEACHER_CHUNK * TEACHER_CHUNK);
    if tokens.len() < TEACHER_CHUNK {
        return Err("the text to score is shorter than one chunk".into());
    }
    Ok(tokens)
}
/// The identifier of one generation's sessions on the owners: this peer's hash, the generation and the instant it began, mixed so that two peers that begin in the same microsecond differ.
fn session_of(node: u64, generation: u64, micros: u64) -> u64 {
    let mixed = node ^ generation.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ micros.rotate_left(21);
    (mixed ^ (mixed >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9)
}
fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}
fn unix_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_micros() as u64)
}
/// The value at fraction `q` of a sorted list, 0 for an empty one (a session peer that scored a text has no generation steps).
fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.len() != 9
        || a[8] != "--cloud-lab"
        || !cfg!(target_os = "linux")
        || std::env::var("MESH_MOE_CLOUD_LAB").as_deref() != Ok("1")
        || !Path::new("/opt/mesh-moe-pilot/bootstrap-status").is_file()
    {
        return Err("cloud-only: ROOT PROMPT NEW_TOKENS GENERATIONS START_AT_UNIX_MS IDENTITY CONFIG CACHE_MIB --cloud-lab; owned Linux pilot required".into());
    }
    let steps: usize = a[2].parse()?;
    let generations: usize = a[3].parse()?;
    let start_at: u64 = a[4].parse()?;
    let mib: usize = a[7].parse()?;
    if !(1..=mesh_model::MAX_ATTEND_NEW_TOKENS).contains(&steps)
        || !(1..=64).contains(&generations)
        || !(64..=16384).contains(&mib)
    {
        return Err("invalid bounded resident user arguments".into());
    }
    let root = Path::new(&a[0]);
    let init = Instant::now();
    report::resident_layout_override()?;
    // The attention matrices as low-bit copies (ADR 0098, laboratory): before the layers are built.
    let dense_lowbit = report::dense_lowbit()?;
    let mut loaded =
        model::Model::open_dense(root, std::env::var_os("MESH_LAB_DENSE_F32").is_none())?;
    let dense_kernel = match std::env::var("MESH_LAB_DENSE_THREADS") {
        Ok(v) => ProjectionKernel::faer_threads(v.parse()?)?,
        Err(_) => ProjectionKernel::Faer,
    };
    let dense_threads = dense_kernel.dense_threads();
    report::dense_handoff_override()?;
    let pipelined = report::requests_pipelined()?;
    // The groups of experts of a layer in one request to each owner (ADR 0100), unless the laboratory control asks for one request each.
    let grouped = report::groups_single()?;
    let prompt_together = report::prompt_together()?;
    let spin = report::spin_micros()?;
    // The query, key and value rows of a decode step are asked from the four owners (ADR 0075); the laboratory control keeps
    // them on this peer.
    let remote_qkv = !report::local_qkv()?;
    let qkv_spawn = report::qkv_spawn()?;
    if qkv_spawn && !remote_qkv {
        return Err("the per-call threads control needs the rows asked from the owners".into());
    }
    // The experts of a layer are handed to the owners with long-lived threads (ADR 0076); the laboratory control starts threads for
    // every layer.
    let expert_fan = !report::expert_spawn()?;
    // Owners that hold replicas (ADR 0078) can be asked for an expert that is not their primary one; this is the share of the
    // experts whose second owner may be used (all by default).
    let replica_use = report::replica_use()?;
    let qkv_mode = if !remote_qkv {
        "local"
    } else if qkv_spawn {
        "owners-spawn"
    } else {
        "owners"
    };
    loaded.stack.set_projection_kernel(dense_kernel);
    loaded.head.set_projection_kernel(dense_kernel);
    let prompt = loaded.tokenizer.encode(&a[1], false)?;
    if prompt.is_empty() {
        return Err("resident pilot prompt bound is 1..64 tokens".into());
    }
    let catalog = RealCatalog::open(
        root,
        33 * 1024 * 1024,
        mib.checked_mul(1024 * 1024).ok_or("budget overflow")?,
    )?;
    if catalog.shape().experts != loaded.spec.total_experts()
        || loaded.stack.layer_count() != loaded.spec.layers
        || catalog.shape().input != loaded.head.hidden_size()
    {
        return Err("resident pilot expects the verified topology of the pinned model".into());
    }
    // Flat expert ids run layer after layer: `layer * per_layer + expert`.
    let per_layer = loaded.spec.experts;
    let configuration = all_remote::load(Path::new(&a[6]), true)?;
    let own_cert = Path::new(&a[5]).join("cert.der");
    // What tells this session peer from the others to the owners that hold the K/V cache of its sessions (ADR 0100): a hash of its certificate.
    let node_hash = {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::fs::read(&own_cert)?.hash(&mut hasher);
        hasher.finish()
    };
    let own_key = Path::new(&a[5]).join("key.der");
    let trust: Vec<_> = configuration
        .owners
        .iter()
        .map(|o| o.trust.clone())
        .collect();
    let pool = TlsPeerSet::load(&own_cert, &own_key, &trust)?;
    // The owners of the ring: four, eight or sixteen (ADR 0083).
    let owners = configuration.owners.len();
    if pool.len() != owners {
        return Err("distinct pinned owners required".into());
    }
    if owners != 4 && !expert_fan {
        return Err("the per-layer threads control needs four owners".into());
    }
    // The query, key and value rows are asked from the first `qkv_owners` owners (the first eight of a ring by default, ADR 0085, ADR 0095).
    let qkv_owners = report::qkv_owners(owners)?;
    // The output projection of the attention can be asked from the first `out_owners` owners too: none by default (ADR 0086).
    let out_owners = report::out_owners(owners)?;
    // The attention of every layer asked from the first `attention_owners` owners, each computing the part its heads give (ADR 0100): none by default. This peer then keeps no K/V
    // cache and computes no attention. With `speculate` tokens guessed ahead, each pass verifies up to that many guesses besides the last token.
    let attention_owners = report::attention_owners(owners)?;
    let speculate = report::speculate()?;
    // Plain decoding with the attention on the owners asks the experts of the prompt's rows together, once a layer (PERF-165), unless the laboratory flag says otherwise.
    let prompt_groups = attention_owners > 0 && speculate == 0 && prompt_together;
    if speculate > 0 && attention_owners == 0 {
        return Err("verifying guessed tokens needs the attention by heads".into());
    }
    let replay = report::speculate_replay()?;
    if replay && (speculate == 0 || generations < 2) {
        return Err("the replay of guesses needs guessed tokens and two generations".into());
    }
    // Without the attention by heads this peer keeps the K/V cache itself and the pilot bounds hold: a prompt of 1 to 64 tokens and at most 32 generated. With it the owners keep
    // the cache: a prompt beyond 128 tokens goes in chunks, and the run is bounded by what the owners' sessions hold (`MESH_LAB_ATTENTION_CAPACITY`, 512 by default).
    let attention_capacity = if attention_owners > 0 {
        report::attention_capacity()?
    } else {
        0
    };
    if attention_owners == 0 {
        if prompt.len() > 64 || steps > 32 {
            return Err("resident pilot bounds are a prompt of 1..64 tokens and 1..32 generated without the attention by heads".into());
        }
    } else {
        let capacity = attention_capacity;
        let needed = prompt.len() + steps - 1 + speculate;
        if prompt.len() > mesh_model::MAX_CHUNKED_PROMPT_TOKENS || needed > capacity {
            return Err(format!(
                "the prompt ({} tokens), the {steps} tokens to generate and {speculate} guesses need {needed} positions in the owners' sessions, which hold {capacity} (MESH_LAB_ATTENTION_CAPACITY, at most 4096)",
                prompt.len()
            )
            .into());
        }
    }
    if attention_owners > 0 && report::teacher_text()?.is_some() {
        return Err("the text scoring uses this peer's own attention".into());
    }
    if speculate > 0 && !(1..=16).contains(&attention_owners) {
        return Err("invalid attention owners".into());
    }
    // With the attention asked from the owners, the query, key and value rows, the output rows and the prompt's rows are not asked at all.
    let qkv_mode = if attention_owners > 0 {
        "attention"
    } else {
        qkv_mode
    };
    // The time of each phase of a step on this session peer, the prompt and the decode steps apart (ADR 0087); off by default.
    let step_profile = report::step_profile()?;
    // The reference arithmetic instead of the side-by-side paths, to compare both on the same nodes (ADR 0088); off by default.
    let scalar_reference = report::scalar_reference()?;
    // The query, key and value rows of the prompt step from the owners too, the tokens together, instead of this peer's own matrices
    // (ADR 0089); on by default in the ring of sixteen, where it was measured, unless the rows are not on the owners, the threads
    // are started for every call or a text is scored (ADR 0095).
    let prompt_possible =
        remote_qkv && !qkv_spawn && report::teacher_text()?.is_none() && attention_owners == 0;
    let prompt_qkv = report::prompt_qkv(owners, prompt_possible)?;
    if prompt_qkv && (!remote_qkv || qkv_spawn) {
        return Err("the prompt rows need the owners' rows and the long-lived threads".into());
    }
    // The owners asked for the prompt's rows (ADR 0090): the same as the decode steps' unless set, and then each holds a share of its own.
    let prompt_owners = report::prompt_qkv_owners(owners, qkv_owners)?;
    if prompt_owners != qkv_owners && !prompt_qkv {
        return Err(
            "the number of owners of the prompt rows needs the prompt rows from the owners".into(),
        );
    }
    let dense_init_ms = init.elapsed().as_secs_f64() * 1000.;
    // No expert on this peer: its catalog only routes.
    let peer = Peer::with_real_experts_policy(
        catalog,
        Vec::new(),
        pool.server_transport(),
        ExpertPolicy::Auto,
    )?;
    let greedy = GreedyModel::new(&loaded.embeddings, &loaded.stack, &loaded.head)?;
    let limits = GenerationLimits {
        max_new_tokens: steps,
        eos_token: loaded.spec.eos_token,
        cache_bytes: 32 * 1024 * 1024,
        stack_workspace_bytes: 256 * 1024 * 1024,
        embedding_bytes: 1024 * 1024,
        head_workspace_bytes: 16 * 1024 * 1024,
    };
    let transports = trust
        .iter()
        .map(|p| {
            Ok(pool
                .get(&mesh_peer::tls::certificate_id(&std::fs::read(p)?))
                .ok_or("missing pinned transport")?)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut lanes = configuration
        .owners
        .iter()
        .enumerate()
        .map(|(shard, owner)| {
            remote::Lane::open_of(
                &peer,
                transports[shard],
                owner.address,
                &configuration.mode,
                shard as u32,
                owners as u32,
                per_layer,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    for lane in lanes.iter_mut() {
        lane.pipelined = pipelined;
        lane.grouped = grouped;
    }
    let held: Vec<Vec<u32>> = lanes.iter().map(|l| l.experts().to_vec()).collect();
    let teacher_tokens = match report::teacher_text()? {
        Some((path, count)) => Some(teacher_tokens(&loaded.tokenizer, &path, count)?),
        None => None,
    };
    // The second moments of the inputs of some projections, gathered while the text is scored (ADR 0081).
    let covariance_path = report::covariance_file()?;
    if covariance_path.is_some() && teacher_tokens.is_none() {
        return Err("the second moments are gathered while a text is scored".into());
    }
    let moments = covariance_path.as_ref().map(|_| covariance::Moments::new());
    let mut teacher_report: Option<Value> = None;
    let stats = RefCell::new(dispatch::Stats::default());
    let head_total = Cell::new((0_usize, 0_f64));
    let mut records: Vec<Value> = Vec::new();
    // Decode steps whose query, key and value rows were asked from the owners, and the wall time of those asks.
    let mut qkv_report = (0_usize, 0_f64);
    let mut attend_report = (0_usize, 0_f64);
    let mut spec_stats = SpeculationStats::default();
    let mut replay_stats = SpeculationStats::default();
    let mut out_report = (0_usize, 0_f64);
    let mut prompt_report = (0_usize, 0_f64);
    let mut first_token_ms = 0_f64;
    let mut step_ms: Vec<f64> = Vec::new();
    // When each generated token of this user was done (microseconds since the epoch): how the users of several nodes
    // line up in time is read from these.
    let mut step_end_us: Vec<u64> = Vec::new();
    let mut tokens_total = 0_usize;
    let mut first_hashes: Option<Vec<String>> = None;
    // The tokens of the first generation, and their text: what the model said (identical generations are checked by their logits).
    let mut first_tokens: Option<Vec<u32>> = None;
    let mut identical = true;
    let mut identical_logits = true;
    // Every user starts at the same instant: the clocks of the nodes are synchronized by the cloud time service.
    let now = unix_ms();
    if start_at > now {
        if start_at - now > 300_000 {
            return Err("start instant more than five minutes ahead".into());
        }
        std::thread::sleep(Duration::from_millis(start_at - now));
    }
    let started_unix_ms = unix_ms();
    let cpu_before = report::CpuUsage::read();
    let window = Instant::now();
    let result: Result<()> = {
        let lanes_locked: Vec<Mutex<&mut remote::Lane<'_>>> =
            lanes.iter_mut().map(Mutex::new).collect();
        // What the owner of a lane answers for the rows of a layer; the long-lived threads of the fan and the calling thread share it.
        // The rows an owner holds of the query, then of the key and of the value: `query / owners + 2 * (key / owners)` values.
        let (query_rows, key_rows) = (loaded.spec.query_width(), loaded.spec.kv_width());
        let ask = |lane: usize, layer: usize, input: &[f32]| -> Result<Vec<f32>> {
            lanes_locked[lane]
                .lock()
                .map_err(|_| "query, key and value lane poisoned")?
                .project_qkv_rows(
                    layer,
                    input,
                    query_rows / qkv_owners + 2 * (key_rows / qkv_owners),
                )
        };
        // What the owner of a lane answers for the query, key and value rows of a layer over the tokens of the prompt (ADR 0089).
        let ask_tokens = |lane: usize,
                          layer: usize,
                          tokens: usize,
                          input: &[f32]|
         -> Result<Vec<f32>> {
            lanes_locked[lane]
                .lock()
                .map_err(|_| "query, key and value lane poisoned")?
                .project_qkv_rows_tokens(
                    layer,
                    if prompt_owners == qkv_owners {
                        mesh_peer::dense_rows::matrix::attention_qkv_of(loaded.spec.layers, layer)
                    } else {
                        mesh_peer::dense_rows::matrix::attention_qkv_prompt_of(
                            loaded.spec.layers,
                            layer,
                        )
                    },
                    input,
                    tokens,
                    query_rows / prompt_owners + 2 * (key_rows / prompt_owners),
                )
        };
        // What the owner of a lane answers for its range of the attention output rows of a layer (ADR 0086).
        let ask_out = |lane: usize, layer: usize, input: &[f32]| -> Result<Vec<f32>> {
            lanes_locked[lane]
                .lock()
                .map_err(|_| "output rows lane poisoned")?
                .project_out_rows(layer, input, loaded.spec.hidden / out_owners.max(1))
        };
        let expert_work = |lane: usize, job: dispatch::LaneJob| -> dispatch::LaneAnswer {
            let clock = Instant::now();
            let answer = match lanes_locked[lane].lock() {
                Ok(mut lane) => lane.execute_many(job.layer, &job.group, &job.input),
                Err(_) => Err("expert lane poisoned".into()),
            };
            (answer, clock.elapsed().as_secs_f64() * 1000.)
        };
        // What the owner of a lane answers for the attention of a layer (ADR 0100).
        let ask_attend = |lane: usize,
                          session: u64,
                          layer: usize,
                          start: usize,
                          tokens: usize,
                          input: &[f32]|
         -> Result<Vec<f32>> {
            lanes_locked[lane]
                .lock()
                .map_err(|_| "attention lane poisoned")?
                .attend(session, layer, start, tokens, input)
        };
        // What the owner of a lane answers for the groups of experts of a layer (ADR 0100).
        let group_work = |lane: usize, job: GroupJob| -> dispatch::LaneAnswer {
            let clock = Instant::now();
            let answer = match lanes_locked[lane].lock() {
                Ok(mut lane) => {
                    let asked: Vec<(usize, &[f32], usize)> = job
                        .groups
                        .iter()
                        .map(|(expert, rows, tokens)| (*expert, rows.as_slice(), *tokens))
                        .collect();
                    lane.execute_token_groups(job.layer, &asked)
                }
                Err(_) => Err("expert lane poisoned".into()),
            };
            (answer, clock.elapsed().as_secs_f64() * 1000.)
        };
        std::thread::scope(|scope| -> Result<()> {
            let experts = expert_fan.then(|| {
                remote::Fan::start_n(
                    scope,
                    "mesh-expert-lane",
                    owners,
                    std::sync::Arc::new(expert_work),
                )
            });
            let fan = (remote_qkv && !qkv_spawn && attention_owners == 0)
                .then(|| remote::QkvFan::start_n(scope, qkv_owners, &ask));
            let prompt_fan = prompt_qkv
                .then(|| remote::QkvTokensFan::start_n(scope, prompt_owners, &ask_tokens));
            let out_fan =
                (out_owners > 0).then(|| remote::OutFan::start_n(scope, out_owners, &ask_out));
            let attend_fan = (attention_owners > 0)
                .then(|| remote::AttendFan::start_n(scope, attention_owners, &ask_attend));
            let group_fan = (speculate > 0 || prompt_groups).then(|| {
                remote::Fan::start_n(
                    scope,
                    "mesh-group-lane",
                    owners,
                    std::sync::Arc::new(group_work),
                )
            });
            let out_total = std::cell::Cell::new((0_usize, 0_f64));
            let out = |layer: usize, context: &[f32]| -> Result<Vec<f32>> {
                let fan = out_fan.as_ref().ok_or("no output rows fan")?;
                let clock = Instant::now();
                let joined = fan.rows(loaded.spec.hidden, layer, context)?;
                let (calls, wall) = out_total.get();
                out_total.set((calls + 1, wall + clock.elapsed().as_secs_f64() * 1000.));
                Ok(joined)
            };
            let qkv_total = std::cell::Cell::new((0_usize, 0_f64));
            let qkv = |layer: usize, row: &[f32]| -> Result<[Vec<f32>; 3]> {
                let _span = mesh_engine::profile::span(mesh_engine::profile::Phase::Qkv);
                if let Some(moments) = &moments {
                    moments.add(layer, SITE_ATTENTION, row)?;
                }
                let clock = Instant::now();
                let joined = match &fan {
                    Some(fan) => fan.rows_split((query_rows, key_rows), layer, row)?,
                    None => {
                        let ask = &ask;
                        let shard =
                            |lane: usize| move |input: &[f32], _: usize| ask(lane, layer, input);
                        let each: Vec<_> = (0..qkv_owners).map(shard).collect();
                        let refs: Vec<remote::ShardQkv<'_>> =
                            each.iter().map(|f| f as remote::ShardQkv<'_>).collect();
                        remote::qkv_rows_split((query_rows, key_rows), row, &refs)?
                    }
                };
                let (calls, wall) = qkv_total.get();
                qkv_total.set((calls + 1, wall + clock.elapsed().as_secs_f64() * 1000.));
                Ok(joined)
            };
            let prompt_total = std::cell::Cell::new((0_usize, 0_f64));
            let qkv_prompt = |layer: usize, rows: &[f32], tokens: usize| -> Result<[Vec<f32>; 3]> {
                let _span = mesh_engine::profile::span(mesh_engine::profile::Phase::Qkv);
                let fan = prompt_fan.as_ref().ok_or("no prompt rows fan")?;
                let clock = Instant::now();
                let joined = fan.rows_split((query_rows, key_rows), layer, tokens, rows)?;
                let (calls, wall) = prompt_total.get();
                prompt_total.set((calls + 1, wall + clock.elapsed().as_secs_f64() * 1000.));
                Ok(joined)
            };
            let mut run_experts =
                |layer: usize, ids: &[usize], input: &[f32]| -> Result<Vec<Vec<f32>>> {
                    let _span = mesh_engine::profile::span(mesh_engine::profile::Phase::Experts);
                    if let Some(moments) = &moments {
                        moments.add(layer, SITE_EXPERT_INPUT, input)?;
                        moments.sample(layer, ids, input)?;
                    }
                    if let Some(fan) = &experts {
                        let shared = std::sync::Arc::new(input.to_vec());
                        // The owner of each expert: the one `id % owners` names, or the next one when it holds a replica that may be used
                        // and the layer is better balanced for it.
                        let lanes_of = dispatch::assign_n(ids, owners, |lane, id| {
                            let global = layer * per_layer + id;
                            held[lane].binary_search(&(global as u32)).is_ok()
                                && (lane == dispatch::lane_n(id, owners)
                                    || dispatch::replica_used(global, replica_use))
                        })?;
                        return dispatch::execute_assigned_n(
                            ids,
                            &lanes_of,
                            owners,
                            input.len(),
                            |group| dispatch::LaneJob {
                                layer,
                                group,
                                input: std::sync::Arc::clone(&shared),
                            },
                            |lane, job| fan.submit(lane, job),
                            |lane| fan.collect(lane),
                            |lane, job| fan.run(lane, job),
                            &mut stats.borrow_mut(),
                        );
                    }
                    dispatch::execute(
                        ids,
                        input.len(),
                        true,
                        |group| {
                            lanes_locked[0]
                                .lock()
                                .map_err(|_| "lane poisoned")?
                                .execute_many(layer, group, input)
                        },
                        |group| {
                            lanes_locked[1]
                                .lock()
                                .map_err(|_| "lane poisoned")?
                                .execute_many(layer, group, input)
                        },
                        |group| {
                            lanes_locked[2]
                                .lock()
                                .map_err(|_| "lane poisoned")?
                                .execute_many(layer, group, input)
                        },
                        |group| {
                            lanes_locked[3]
                                .lock()
                                .map_err(|_| "lane poisoned")?
                                .execute_many(layer, group, input)
                        },
                        &mut stats.borrow_mut(),
                    )
                };
            let mut run_head = |head: &OutputHead, last: &Tensor| -> Result<Tensor> {
                let _span = mesh_engine::profile::span(mesh_engine::profile::Phase::Head);
                let clock = Instant::now();
                let locked = &lanes_locked;
                let rows_of = |lane: usize| {
                    move |input: &[f32], rows: usize| -> Result<Vec<f32>> {
                        locked[lane]
                            .lock()
                            .map_err(|_| "head lane poisoned")?
                            .project_head_rows(input, rows)
                    }
                };
                let each: Vec<_> = (1..owners).map(rows_of).collect();
                let refs: Vec<remote::ShardRows<'_>> =
                    each.iter().map(|f| f as remote::ShardRows<'_>).collect();
                let logits =
                    remote::sharded_logits_n(head, last, &refs, limits.head_workspace_bytes)?;
                let (calls, wall) = head_total.get();
                head_total.set((calls + 1, wall + clock.elapsed().as_secs_f64() * 1000.));
                Ok(logits)
            };
            // The head for several rows at once, the logits of every row of a pass (ADR 0100).
            let mut run_head_rows = |head: &OutputHead, rows: &Tensor| -> Result<Tensor> {
                let _span = mesh_engine::profile::span(mesh_engine::profile::Phase::Head);
                let clock = Instant::now();
                let locked = &lanes_locked;
                let rows_of = |lane: usize| {
                    move |input: &[f32], tokens: usize, part: usize| -> Result<Vec<f32>> {
                        locked[lane]
                            .lock()
                            .map_err(|_| "head lane poisoned")?
                            .project_head_rows_tokens(input, tokens, part)
                    }
                };
                let each: Vec<_> = (1..owners).map(rows_of).collect();
                let refs: Vec<remote::ShardRowsTokens<'_>> = each
                    .iter()
                    .map(|f| f as remote::ShardRowsTokens<'_>)
                    .collect();
                let logits =
                    remote::sharded_logits_rows_n(head, rows, &refs, limits.head_workspace_bytes)?;
                let (calls, wall) = head_total.get();
                head_total.set((calls + 1, wall + clock.elapsed().as_secs_f64() * 1000.));
                Ok(logits)
            };
            // The experts of a layer for the rows of a pass, each expert once with the rows that chose it, asked of the owners at the same time (ADR 0100).
            let mut run_groups = |layer: usize,
                                  groups: &[TokenGroup],
                                  hidden: &Tensor|
             -> Result<Vec<Vec<f32>>> {
                let _span = mesh_engine::profile::span(mesh_engine::profile::Phase::Experts);
                let fan = group_fan.as_ref().ok_or("no expert groups fan")?;
                let width = hidden.cols();
                let lanes_of = dispatch::assign_groups_n(groups, owners, |lane, id| {
                    let global = layer * per_layer + id;
                    held[lane].binary_search(&(global as u32)).is_ok()
                        && (lane == dispatch::lane_n(id, owners)
                            || dispatch::replica_used(global, replica_use))
                })?;
                dispatch::execute_groups_n(
                    groups,
                    &lanes_of,
                    owners,
                    width,
                    |members| GroupJob {
                        layer,
                        groups: members
                            .iter()
                            .map(|&i| {
                                let rows: Vec<f32> = groups[i]
                                    .tokens
                                    .iter()
                                    .flat_map(|&t| {
                                        hidden.data()[t * width..(t + 1) * width].iter().copied()
                                    })
                                    .collect();
                                (groups[i].expert, rows, groups[i].tokens.len())
                            })
                            .collect(),
                    },
                    |lane, job| fan.submit(lane, job),
                    |lane| fan.collect(lane),
                    |lane, job| fan.run(lane, job),
                    &mut stats.borrow_mut(),
                )
            };
            // The attention of every layer from the owners of the heads; one session on each owner per generation.
            let session_id = Cell::new(0_u64);
            let attend_total = Cell::new((0_usize, 0_f64));
            let attend =
                |layer: usize, start: usize, rows: &[f32], tokens: usize| -> Result<Vec<f32>> {
                    let fan = attend_fan.as_ref().ok_or("no attention fan")?;
                    let clock = Instant::now();
                    let out = fan.rows(
                        loaded.spec.hidden,
                        session_id.get(),
                        layer,
                        start,
                        tokens,
                        rows,
                    )?;
                    let (calls, wall) = attend_total.get();
                    attend_total.set((calls + 1, wall + clock.elapsed().as_secs_f64() * 1000.));
                    Ok(out)
                };
            let qkv_arg: Option<&LayerQkv<'_>> = if remote_qkv { Some(&qkv) } else { None };
            let out_arg: Option<&LayerOut<'_>> = if out_owners > 0 { Some(&out) } else { None };
            let prompt_arg: Option<&LayerQkvTokens<'_>> =
                if prompt_qkv { Some(&qkv_prompt) } else { None };
            if out_owners > 0 && teacher_tokens.is_some() {
                return Err("the text scoring uses the local output projection".into());
            }
            // A text to score instead of generating: chunks of 64 tokens, the first 8 the prompt and the 56 that follow fed back as they
            // are (ADR 0079), and the cost of each next token under the model, and whether its top choice is that token, are summed.
            if let Some(tokens) = &teacher_tokens {
                let mut score = TeacherScore::default();
                let mut chunks = 0_usize;
                for (index, chunk) in tokens.as_chunks::<TEACHER_CHUNK>().0.iter().enumerate() {
                    // Chunks alternate between the fitting half and the held-out half of the inputs.
                    if let Some(moments) = &moments {
                        moments.set_split((index % 2) as u8)?;
                    }
                    let (start, forced) = chunk.split_at(TEACHER_PROMPT);
                    let chunk_limits = GenerationLimits {
                        max_new_tokens: forced.len(),
                        eos_token: None,
                        ..limits
                    };
                    greedy.generate_teacher(
                        start,
                        forced,
                        chunk_limits,
                        &mut run_experts,
                        &mut run_head,
                        qkv_arg,
                        |step, logits, top| {
                            score.add(logits, forced[step], top);
                            Ok(())
                        },
                    )?;
                    chunks += 1;
                }
                teacher_report = Some(score.report(chunks));
            }
            for generation in 0..(if teacher_tokens.is_some() {
                0
            } else {
                generations
            }) {
                let begin = Instant::now();
                let mut previous = begin;
                let mut hashes = Vec::new();
                let mut observe = |step: usize, logits: &[f32], id: u32| {
                    let record = report::step(
                        step,
                        steps,
                        id,
                        logits,
                        previous.elapsed().as_secs_f64() * 1000.,
                    );
                    if step > 0 {
                        // With guessed tokens verified, the tokens of one pass are observed one right after the other: only the first times the pass.
                        let gap = previous.elapsed().as_secs_f64() * 1000.;
                        if speculate == 0 || gap > 0.05 {
                            step_ms.push(gap);
                            step_end_us.push(unix_us());
                        }
                    } else {
                        first_token_ms += previous.elapsed().as_secs_f64() * 1000.;
                    }
                    hashes.push(
                        record["logits_sha256"]
                            .as_str()
                            .unwrap_or_default()
                            .to_string(),
                    );
                    previous = Instant::now();
                    Ok(())
                };
                let output = if attention_owners > 0 {
                    // One session on each owner for this generation, ended when it is done.
                    session_id.set(session_of(node_hash, generation as u64, unix_us()));
                    let output = if speculate > 0 {
                        // From the second generation on, the replay (when asked) guesses what the first generation produced.
                        let replaying = replay && generation > 0;
                        let mut repetition = RepetitionDrafter::default();
                        let mut replayer = ReplayDrafter {
                            truth: first_tokens.clone().unwrap_or_default(),
                            prompt: prompt.len(),
                        };
                        let drafter: &mut dyn mesh_model::Drafter = if replaying {
                            &mut replayer
                        } else {
                            &mut repetition
                        };
                        let (output, passes) = greedy.generate_speculative(
                            &prompt,
                            limits,
                            speculate,
                            drafter,
                            &mut run_groups,
                            &mut run_head_rows,
                            &attend,
                            &mut observe,
                        )?;
                        spec_stats.passes += passes.passes;
                        spec_stats.drafted += passes.drafted;
                        spec_stats.accepted += passes.accepted;
                        if replaying {
                            replay_stats.passes += passes.passes;
                            replay_stats.drafted += passes.drafted;
                            replay_stats.accepted += passes.accepted;
                        }
                        output
                    } else if prompt_groups {
                        greedy.generate_attend_tokens(
                            &prompt,
                            limits,
                            &mut run_experts,
                            &mut run_groups,
                            &mut run_head,
                            &attend,
                            &mut observe,
                        )?
                    } else {
                        greedy.generate_attend(
                            &prompt,
                            limits,
                            &mut run_experts,
                            &mut run_head,
                            &attend,
                            &mut observe,
                        )?
                    };
                    for lane in lanes_locked.iter().take(attention_owners) {
                        lane.lock()
                            .map_err(|_| "attention lane poisoned")?
                            .attend_end(session_id.get())?;
                    }
                    output
                } else {
                    greedy.generate_with_prompt(
                        &prompt,
                        limits,
                        &mut run_experts,
                        &mut run_head,
                        qkv_arg,
                        prompt_arg,
                        out_arg,
                        &mut observe,
                    )?
                };
                tokens_total += output.tokens.len();
                // With guessed tokens verified, a generation's passes can have other shapes than another's (a replay, other guesses), and the rows of a pass need not
                // agree to the last bit with the same rows in another pass: what must be identical is the text, and the logits are compared and reported apart.
                let same_text = first_tokens
                    .as_ref()
                    .is_none_or(|first| *first == output.tokens);
                if first_tokens.is_none() {
                    first_tokens = Some(output.tokens.clone());
                }
                match &first_hashes {
                    None => first_hashes = Some(hashes.clone()),
                    Some(first) => {
                        identical_logits &= *first == hashes;
                        identical &= if speculate > 0 {
                            same_text
                        } else {
                            *first == hashes
                        };
                    }
                }
                records.push(json!({"wall_ms":begin.elapsed().as_secs_f64()*1000.,"tokens":output.tokens.len(),"eos":output.reached_eos}));
            }
            qkv_report = qkv_total.get();
            out_report = out_total.get();
            prompt_report = prompt_total.get();
            attend_report = attend_total.get();
            Ok(())
        })
    };
    let window_ms = window.elapsed().as_secs_f64() * 1000.;
    let finished_unix_ms = unix_ms();
    // The CPU this session peer used over its window: how many of its CPUs it kept busy, and whether the quota held it back.
    let cpu = cpu_before
        .zip(report::CpuUsage::read())
        .map(|(before, after)| after.since(before, window_ms));
    let network = json!({"transport":configuration.mode,"lanes":lanes.iter().map(|l|Ok(json!({"shard":l.shard,"calls":l.calls,"invocation_ms":l.invocation_ms,"qkv_calls":l.qkv_calls,"qkv_ms":l.qkv_ms,"attend_calls":l.attend_calls,"attend_ms":l.attend_ms,"transport":l.transport_stats()?}))).collect::<Result<Vec<_>>>()?});
    // Close every connection; the owners end their sessions on their own.
    for lane in &lanes {
        let _ = lane.disconnect();
    }
    result?;
    // The second moments are written after the window, so that the writing is not part of any timing.
    let covariance_report = match (moments, &covariance_path) {
        (Some(moments), Some(path)) => {
            let (fit, test, samples) = moments.finish(path)?;
            Some(
                json!({"file":path,"dim":covariance::DIM,"layers":covariance::LAYERS,"fit_inputs_fewest":fit,"test_inputs_fewest":test,"samples":samples}),
            )
        }
        _ => None,
    };
    if !identical {
        return Err("the generations of one user differ from each other".into());
    }
    step_ms.sort_by(f64::total_cmp);
    println!(
        "{}",
        json!({"schema":"mesh-resident-user-v1","start_at_unix_ms":start_at,"started_unix_ms":started_unix_ms,"finished_unix_ms":finished_unix_ms,
            "window_ms":window_ms,"new_tokens":steps,"generations":records,"identical_generations":identical,"identical_logits":identical_logits,"logits_sha256":first_hashes,
            "tokens":tokens_total,"tokens_per_second":tokens_total as f64/(window_ms/1000.),
            "first_token_ms":first_token_ms,"step_ms":{"median":quantile(&step_ms,0.5),"p95":quantile(&step_ms,0.95),"max":quantile(&step_ms,1.)},"step_end_unix_us":step_end_us,
            "dense_threads":dense_threads,"dense_handoff":mesh_engine::bf16::dense_handoff(),
            "expert_requests":if pipelined {"pipelined"} else {"sequential"},"group_requests":if grouped {"single"} else {"pipelined"},"prompt_requests":if prompt_groups {"together"} else {"rows"},"helper_spin_us":spin,"head_mode":"sharded","head":{"calls":head_total.get().0,"wall_ms":head_total.get().1},
            "owners":owners,"qkv_owners":qkv_owners,"replica_use":replica_use,"teacher":teacher_report,"covariance":covariance_report,"qkv_mode":qkv_mode,"expert_dispatch":if expert_fan {"fan"} else {"spawn"},"qkv":{"steps":qkv_report.0,"wall_ms":qkv_report.1},"out_owners":out_owners,"out":{"steps":out_report.0,"wall_ms":out_report.1},"attention":{"owners":attention_owners,"capacity":attention_capacity,"calls":attend_report.0,"wall_ms":attend_report.1},"speculation":{"k":speculate,"replay":{"on":replay,"passes":replay_stats.passes,"drafted":replay_stats.drafted,"accepted":replay_stats.accepted},"passes":spec_stats.passes,"drafted":spec_stats.drafted,"accepted":spec_stats.accepted,"tokens_per_pass":if spec_stats.passes > 0 {Some((spec_stats.accepted + spec_stats.passes) as f64 / spec_stats.passes as f64)} else {None}},"scalar_reference":scalar_reference,"prompt_qkv":{"on":prompt_qkv,"owners":prompt_owners,"calls":prompt_report.0,"wall_ms":prompt_report.1},"step_profile":report::step_profile_report(step_profile,first_token_ms,step_ms.iter().sum::<f64>(),generations,step_ms.len()),
            "dense_weights":if loaded.dense_bf16 {"bf16"} else {"f32"},"dense_lowbit":dense_lowbit.map(|b| format!("{},{},{},{}", b[0], b[1], b[2], b[3])),"dense_backend":"Faer","prompt_tokens":prompt,
            "generated_tokens":first_tokens,"generated_text":first_tokens.as_ref().map(|t| loaded.tokenizer.decode(t, true).unwrap_or_default()),
            "dense_bytes":loaded.dense_bytes,"dense_initialization_ms":dense_init_ms,"network":network,"groups":stats.borrow().report(),
            "cpu":cpu,"process":report::process_limits()})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn two_peers_that_begin_in_the_same_microsecond_and_two_generations_of_one_peer_have_different_sessions()
     {
        let mut seen = std::collections::HashSet::new();
        for node in [1u64, 2, 3, 0xDEAD_BEEF] {
            for generation in 0..64u64 {
                assert!(seen.insert(session_of(node, generation, 1_800_000_000_000_000)));
            }
        }
        assert_ne!(session_of(1, 0, 5), session_of(1, 0, 6));
    }
    #[test]
    fn quantiles_of_the_steps_are_zero_when_a_text_was_scored_and_no_step_was_generated() {
        assert_eq!(quantile(&[], 0.5), 0.);
        assert_eq!(quantile(&[], 1.), 0.);
        assert_eq!(quantile(&[3.], 0.5), 3.);
        assert_eq!(quantile(&[1., 2., 3., 4.], 0.), 1.);
        assert_eq!(quantile(&[1., 2., 3., 4.], 1.), 4.);
    }
    #[test]
    fn the_cost_of_a_token_is_its_log_loss_and_agreement_is_how_often_it_is_the_top_choice() {
        let mut score = TeacherScore::default();
        // Four equal logits: each token costs ln 4, and the top choice is whichever the caller says.
        score.add(&[0.; 4], 2, 2);
        score.add(&[0.; 4], 1, 3);
        let report = score.report(1);
        assert!((report["mean_nll"].as_f64().unwrap() - 4_f64.ln()).abs() < 1e-12);
        assert!((report["perplexity"].as_f64().unwrap() - 4.).abs() < 1e-9);
        assert_eq!(report["top1_agreement"], 0.5);
        assert_eq!(report["tops"], json!([2, 3]));
        assert_eq!(report["costs"].as_array().unwrap().len(), 2);
        assert!((report["costs"][0].as_f64().unwrap() - 4_f64.ln()).abs() < 1e-5);
        assert_eq!(
            (report["positions"].as_u64(), report["chunks"].as_u64()),
            (Some(2), Some(1))
        );
        // A token the model is sure of costs nearly nothing; one it rules out costs the gap.
        let mut sure = TeacherScore::default();
        sure.add(&[30., 0., 0.], 0, 0);
        assert!(sure.nll < 1e-9);
        let mut wrong = TeacherScore::default();
        wrong.add(&[30., 0., 0.], 1, 0);
        assert!((wrong.nll - 30.).abs() < 1e-6);
        // Large logits do not overflow.
        let mut large = TeacherScore::default();
        large.add(&[1e4, 1e4 - 1., 0.], 1, 0);
        assert!(
            large.nll.is_finite() && (large.nll - (1. + (-1_f64).exp()).ln() - 1.).abs() < 1e-6
        );
    }
}
