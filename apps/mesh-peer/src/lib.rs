//! Universal peer prototype with loopback plaintext and explicit mutual TLS.
pub mod adaptive;
#[cfg(test)]
mod advertised_tests;
#[cfg(feature = "real-model")]
pub mod attention_shards;
#[cfg(all(test, feature = "real-model"))]
mod batch_tests;
pub mod batching;
#[cfg(test)]
mod cached_tests;
#[cfg(all(test, feature = "real-model"))]
mod catalog_fixture;
#[cfg(feature = "real-model")]
pub mod combine;
#[cfg(all(test, feature = "real-model"))]
mod concurrent_tests;
#[cfg(feature = "real-model")]
pub mod dense_rows;
pub mod fast_core;
pub mod group_pool;
pub mod lines;
mod model;
pub mod net_counters;
pub mod node_identity;
pub mod node_status;
pub mod placement;
#[cfg(all(test, feature = "real-model"))]
mod placement_tests;
pub mod quic;
pub mod replica;
pub mod ring_access;
pub mod save_cipher;
pub mod scheduled;
pub mod service;
pub mod session;
#[cfg(feature = "real-model")]
pub mod session_rpc;
#[cfg(feature = "real-model")]
pub mod supervisor;
pub mod telemetry;
pub mod tls;
pub mod udp_exchange;
pub mod udp_link;
use mesh_engine::{Config, Model, ReferenceBackend};
use mesh_protocol::{Advertisement, MAX_EXPERTS, Message, read_message, write_message};
use mesh_storage::CachedModel;
pub use model::PeerModel;
#[cfg(feature = "real-model")]
pub use model::{RealPeerModel, RealPeerStats};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::{
    io::{self, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    time::{Duration, Instant},
};
fn invalid(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}
fn loopback(address: SocketAddr) -> io::Result<()> {
    if address.ip().is_loopback() {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "prototype is loopback-only",
        ))
    }
}
/// Transport identity validation is independent of model compatibility.
pub trait Transport: Send + Sync {
    /// Process-local estimator namespace; not a wire identity or stable ABI.
    fn cost_domain(&self) -> &'static str {
        std::any::type_name::<Self>()
    }
    fn invoke(
        &self,
        address: SocketAddr,
        message: &Message,
        timeout: Duration,
    ) -> io::Result<Message>;
    /// Several requests to one peer; replies come back in request order. The default sends them
    /// one at a time. `SessionTransport` keeps a bounded window of them in flight on its one
    /// connection, so the next request travels while the peer computes the previous one. Nothing is
    /// retried or replayed: the first failure fails the whole operation.
    fn invoke_many(
        &self,
        address: SocketAddr,
        messages: &[Message],
        timeout: Duration,
    ) -> io::Result<Vec<Message>> {
        messages
            .iter()
            .map(|message| self.invoke(address, message, timeout))
            .collect()
    }
    fn validate_advertisement(&self, _: &Advertisement) -> io::Result<()> {
        Ok(())
    }
}
/// Most experts one pipelined operation may carry (a layer selects at most eight).
pub const MAX_PIPELINED_EXPERTS: usize = 8;
/// Most expert groups one pipelined token-group operation may carry (the experts of a layer that one owner holds,
/// at most sixteen of the sixty-four of a layer).
pub const MAX_PIPELINED_GROUPS: usize = 16;
pub struct LoopbackTransport;
impl Transport for LoopbackTransport {
    fn invoke(
        &self,
        address: SocketAddr,
        message: &Message,
        timeout: Duration,
    ) -> io::Result<Message> {
        invoke(address, message, timeout)
    }
}
struct DeadlineStream {
    stream: TcpStream,
    deadline: Instant,
    cancelled: Option<Arc<AtomicBool>>,
}
impl DeadlineStream {
    fn new(stream: TcpStream, timeout: Duration) -> io::Result<Self> {
        if timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("timeout must be 1ns..60s"));
        }
        // The OS timeout classification below applies only to blocking sockets.
        stream.set_nonblocking(false)?;
        stream.set_nodelay(true)?;
        Ok(Self {
            stream,
            deadline: Instant::now() + timeout,
            cancelled: None,
        })
    }
    fn with_cancellation(mut self, cancelled: Option<Arc<AtomicBool>>) -> Self {
        self.cancelled = cancelled;
        self
    }
    fn remaining(&self) -> io::Result<Duration> {
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "request deadline"))
    }
    fn transfer(
        &mut self,
        reading: bool,
        mut operation: impl FnMut(&mut TcpStream) -> io::Result<usize>,
    ) -> io::Result<usize> {
        loop {
            if self
                .cancelled
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Acquire))
            {
                return Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "server stopped",
                ));
            }
            let remaining = self.remaining()?;
            let timeout = if self.cancelled.is_some() {
                remaining.min(Duration::from_millis(50))
            } else {
                remaining
            };
            if reading {
                self.stream.set_read_timeout(Some(timeout))?;
            } else {
                self.stream.set_write_timeout(Some(timeout))?;
            }
            match operation(&mut self.stream) {
                Err(error)
                    if self.cancelled.is_some()
                        && matches!(
                            error.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) =>
                {
                    continue;
                }
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    // Blocking socket timeouts use WouldBlock on Unix and TimedOut
                    // on Windows. Normalize here, not at busy/admission boundaries.
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!("request deadline: {error}"),
                    ));
                }
                result => return result,
            }
        }
    }
}
impl Read for DeadlineStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.transfer(true, |stream| stream.read(buf))
    }
}
impl Write for DeadlineStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.transfer(false, |stream| stream.write(buf))
    }
    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}
/// Immutable model, explicit served subset and per-instance request counter.
/// Plaintext identity is ephemeral; TLS binds it to a certificate. Serving is sequential.
pub struct Peer {
    batch_enabled: bool,
    model: PeerModel,
    advertisement: Advertisement,
    next_request: AtomicU64,
    /// Dense matrix rows served besides the experts (ADR 0066); empty unless added.
    #[cfg(feature = "real-model")]
    dense_rows: Vec<dense_rows::DenseRows>,
    /// The attention of the query heads this peer serves (ADR 0100); none unless added.
    #[cfg(feature = "real-model")]
    attention: Option<attention_shards::AttentionShards>,
}
pub struct RemoteInference {
    pub output: Vec<f32>,
    pub remote_experts: usize,
    pub discovery_us: f64,
    pub execution_us: f64,
}
impl Peer {
    pub fn new(config: Config) -> io::Result<Self> {
        if config.experts > MAX_EXPERTS {
            return Err(invalid("too many experts"));
        }
        let experts = (0..config.experts as u32).collect();
        Self::with_experts(config, experts)
    }
    /// Empty subset is valid for local experiments; it advertises no remote work.
    /// All model weights still reside locally regardless of the serving subset.
    pub fn with_experts(config: Config, experts: Vec<u32>) -> io::Result<Self> {
        let advertisement = Self::make_advertisement(&config, experts, None)?;
        Self::with_model(
            PeerModel::Memory(Model::new(config).map_err(io::Error::other)?),
            advertisement,
        )
    }
    /// Opening a cached model reads only the manifest/router, not expert files.
    /// The serving subset is enforced before acquiring any weights.
    pub fn with_cached_experts(model: CachedModel, experts: Vec<u32>) -> io::Result<Self> {
        let budget = u64::try_from(model.cache().budget_bytes()).ok();
        let advertisement = Self::make_advertisement(model.config(), experts, budget)?;
        Self::with_model(PeerModel::Cached(model), advertisement)
    }
    #[cfg(feature = "real-model")]
    pub fn with_real_experts(
        catalog: mesh_model::RealCatalog,
        experts: Vec<u32>,
        tls: &tls::TlsTransport,
    ) -> io::Result<Self> {
        Self::with_real_experts_policy(
            catalog,
            experts,
            tls,
            mesh_model::ExpertPolicy::F32(mesh_engine::gated::GatedKernel::Reference),
        )
    }
    /// Explicit real expert policy, independent of the activation transport.
    /// Legacy constructors retain Reference; optimized resident labs opt in here.
    #[cfg(feature = "real-model")]
    pub fn with_real_experts_policy(
        catalog: mesh_model::RealCatalog,
        experts: Vec<u32>,
        tls: &tls::TlsTransport,
        policy: mesh_model::ExpertPolicy,
    ) -> io::Result<Self> {
        if experts.iter().any(|id| !catalog.expert_ids().contains(id)) {
            return Err(invalid("served real expert absent from catalog"));
        }
        if let Some(r) = catalog.resident_report() {
            let ids: Vec<_> = experts.iter().map(|&id| id as usize).collect();
            if r.expert_ids != ids || r.backend != catalog.select_backend(policy) {
                return Err(invalid(
                    "resident inventory or policy differs from served experts",
                ));
            }
        }
        // What this peer admits for experts, which a coordinator can plan a placement with (ADR 0071).
        let budget = u64::try_from(catalog.cache_payload_budget()).ok();
        let model = RealPeerModel::with_policy(catalog, policy);
        let advertisement = Self::make_advertisement(model.config(), experts, budget)?;
        Ok(Self::with_model(PeerModel::Real(Box::new(model)), advertisement)?.authenticated(tls))
    }
    /// Authenticate and retain the entire owned shard before advertising service.
    /// Admission checks complete payload/count/IDs before expert file I/O.
    #[cfg(feature = "real-model")]
    pub fn with_resident_real_experts(
        mut catalog: mesh_model::RealCatalog,
        experts: Vec<u32>,
        tls: &tls::TlsTransport,
        policy: mesh_model::ExpertPolicy,
    ) -> io::Result<Self> {
        // Validate wire inventory before the potentially expensive warmup.
        Self::make_advertisement(
            &RealPeerModel::configuration(&catalog),
            experts.clone(),
            None,
        )?;
        catalog
            .preload_resident(
                &experts.iter().map(|&id| id as usize).collect::<Vec<_>>(),
                policy,
            )
            .map_err(io::Error::other)?;
        Self::with_real_experts_policy(catalog, experts, tls, policy)
    }
    fn make_advertisement(
        config: &Config,
        experts: Vec<u32>,
        memory_budget_bytes: Option<u64>,
    ) -> io::Result<Advertisement> {
        let advertisement = Advertisement {
            peer_id: [0; 32],
            model_id: [0; 32],
            input_size: u32::try_from(config.input_size)
                .map_err(|_| invalid("input size overflow"))?,
            hidden_size: u32::try_from(config.hidden_size)
                .map_err(|_| invalid("hidden size overflow"))?,
            total_experts: u32::try_from(config.experts)
                .map_err(|_| invalid("expert count overflow"))?,
            top_k: u32::try_from(config.top_k).map_err(|_| invalid("top-k overflow"))?,
            experts,
            memory_budget_bytes,
        };
        advertisement.validate()?;
        Ok(advertisement)
    }
    fn with_model(model: PeerModel, mut advertisement: Advertisement) -> io::Result<Self> {
        getrandom::fill(&mut advertisement.peer_id).map_err(|e| io::Error::other(e.to_string()))?;
        advertisement.model_id = model.fingerprint();
        Ok(Self {
            batch_enabled: false,
            model,
            advertisement,
            next_request: AtomicU64::new(1),
            #[cfg(feature = "real-model")]
            dense_rows: Vec::new(),
            #[cfg(feature = "real-model")]
            attention: None,
        })
    }
    /// Also serve these rows of a dense matrix (`ProjectRows`). One entry per matrix; a duplicate
    /// is refused. The rows are not part of the advertisement: callers know the layout. A matrix has its own
    /// width, which is the hidden size of the model for most (OLMoE's all) but not for the attention output
    /// of a model whose heads are wider than its hidden size (Qwen3-30B-A3B: 4096 against 2048, ADR 0098).
    #[cfg(feature = "real-model")]
    pub fn with_dense_rows(mut self, rows: dense_rows::DenseRows) -> io::Result<Self> {
        if rows.rows() == 0
            || rows.cols() == 0
            || rows.cols() > mesh_protocol::MAX_ELEMENTS
            || self.dense_rows.iter().any(|r| r.matrix() == rows.matrix())
        {
            return Err(invalid("invalid or duplicate dense rows"));
        }
        self.dense_rows.push(rows);
        Ok(self)
    }
    #[cfg(feature = "real-model")]
    pub fn dense_rows(&self) -> &[dense_rows::DenseRows] {
        &self.dense_rows
    }
    /// Also serve the attention of some query heads (`AttendTokens`, ADR 0100). Once only.
    #[cfg(feature = "real-model")]
    pub fn with_attention_shards(
        mut self,
        shards: attention_shards::AttentionShards,
    ) -> io::Result<Self> {
        if self.attention.is_some() {
            return Err(invalid("attention shards already added"));
        }
        self.attention = Some(shards);
        Ok(self)
    }
    #[cfg(feature = "real-model")]
    pub fn attention_shards(&self) -> Option<&attention_shards::AttentionShards> {
        self.attention.as_ref()
    }
    /// Laboratory (ADR 0096): the expert calls of this owner go through one gate that counts them, runs them one at a time, or runs them one at a time with
    /// the queued calls for the same expert in one pass. Only the experts of a sealed resident shard have it.
    #[cfg(feature = "real-model")]
    pub fn with_expert_combining(mut self, mode: combine::Combining) -> io::Result<Self> {
        if !self.model.set_combining(mode) {
            return Err(invalid(
                "expert combining needs the experts of a sealed resident shard",
            ));
        }
        Ok(self)
    }
    /// Laboratory (ADR 0100): the groups of a layer that this peer receives in one request run one after the other, each on the engine's threads, as before the pool of groups; the default
    /// runs them side by side when that is worth it. Needs the experts of a sealed resident shard.
    #[cfg(feature = "real-model")]
    pub fn with_groups_one_by_one(mut self) -> io::Result<Self> {
        if !self.model.set_groups_one_by_one() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "running the groups one by one needs the experts of a sealed resident shard",
            ));
        }
        Ok(self)
    }
    /// What the gate of `with_expert_combining` saw so far; `None` without it.
    #[cfg(feature = "real-model")]
    pub fn combine_report(&self) -> Option<combine::CombineReport> {
        self.model.combine_report()
    }
    pub fn model(&self) -> &PeerModel {
        &self.model
    }
    pub fn advertisement(&self) -> &Advertisement {
        &self.advertisement
    }
    /// Bind the advertised identity to this transport's local certificate.
    pub fn authenticated(mut self, transport: &tls::TlsTransport) -> Self {
        self.advertisement.peer_id = transport.local_id();
        self
    }
    fn next_id(&self) -> io::Result<u64> {
        self.next_request
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| io::Error::other("request ID exhausted"))
    }
    pub fn handle(&self, message: Message) -> Message {
        let trace = telemetry::RequestTrace::begin(&message);
        let reply = self.handle_traced(message, trace.as_ref());
        if let Some(trace) = trace {
            trace.finish(&reply);
        }
        reply
    }
    fn handle_traced(&self, message: Message, trace: Option<&telemetry::RequestTrace>) -> Message {
        let request_id = message.request_id();
        match message {
            Message::ExecuteBatch {
                peer_id,
                model_id,
                experts,
                input,
                ..
            } => self.handle_batch(request_id, peer_id, model_id, &experts, &input, trace),
            Message::Ping { .. } => Message::Pong { request_id },
            Message::Describe { .. } => Message::Advertise {
                request_id,
                advertisement: self.advertisement.clone(),
            },
            Message::Execute {
                peer_id,
                model_id,
                expert,
                input,
                ..
            } => {
                let failure = if peer_id != self.advertisement.peer_id {
                    Some(5)
                } else if model_id != self.advertisement.model_id {
                    Some(3)
                } else if self.advertisement.experts.binary_search(&expert).is_err() {
                    Some(4)
                } else {
                    None
                };
                if let Some(code) = failure {
                    return Message::Failure { request_id, code };
                }
                tracing::info!(request_id, expert, "execute advertised expert");
                let phase = trace.and_then(|t| t.expert(0));
                let result = self
                    .model
                    .execute_expert(expert as usize, &input, &ReferenceBackend);
                if let Some(phase) = phase {
                    phase.finish(result.is_ok());
                }
                match result {
                    Ok(output) => Message::Output { request_id, output },
                    Err(error) => Message::Failure {
                        request_id,
                        code: if error.kind() == io::ErrorKind::WouldBlock {
                            6
                        } else {
                            1
                        },
                    },
                }
            }
            Message::ExecuteTokens {
                peer_id,
                model_id,
                expert,
                tokens,
                input,
                ..
            } => {
                let failure = if peer_id != self.advertisement.peer_id {
                    Some(5)
                } else if model_id != self.advertisement.model_id {
                    Some(3)
                } else if self.advertisement.experts.binary_search(&expert).is_err() {
                    Some(4)
                } else if input.len() != tokens as usize * self.model.config().input_size {
                    Some(1)
                } else {
                    None
                };
                if let Some(code) = failure {
                    return Message::Failure { request_id, code };
                }
                tracing::info!(
                    request_id,
                    expert,
                    tokens,
                    "execute advertised expert tokens"
                );
                let phase = trace.and_then(|t| t.expert(0));
                let result = self.model.execute_expert_tokens(
                    expert as usize,
                    &input,
                    tokens as usize,
                    &ReferenceBackend,
                );
                if let Some(phase) = phase {
                    phase.finish(result.is_ok());
                }
                match result {
                    Ok(output) => Message::Output { request_id, output },
                    Err(error) => Message::Failure {
                        request_id,
                        code: if error.kind() == io::ErrorKind::WouldBlock {
                            6
                        } else {
                            1
                        },
                    },
                }
            }
            Message::ExecuteGroups {
                peer_id,
                model_id,
                experts,
                tokens,
                input,
                ..
            } => {
                let rows: usize = tokens.iter().map(|t| *t as usize).sum();
                let failure = if peer_id != self.advertisement.peer_id {
                    Some(5)
                } else if model_id != self.advertisement.model_id {
                    Some(3)
                } else if experts
                    .iter()
                    .any(|e| self.advertisement.experts.binary_search(e).is_err())
                {
                    Some(4)
                } else if input.len() != rows * self.model.config().input_size {
                    Some(1)
                } else {
                    None
                };
                if let Some(code) = failure {
                    return Message::Failure { request_id, code };
                }
                tracing::info!(
                    request_id,
                    groups = experts.len(),
                    rows,
                    "execute advertised expert groups"
                );
                let phase = trace.and_then(|t| t.expert(0));
                let ids: Vec<usize> = experts.iter().map(|e| *e as usize).collect();
                let counts: Vec<usize> = tokens.iter().map(|t| *t as usize).collect();
                let result =
                    self.model
                        .execute_expert_groups(&ids, &counts, input, &ReferenceBackend);
                if let Some(phase) = phase {
                    phase.finish(result.is_ok());
                }
                match result {
                    Ok(output) => Message::Output { request_id, output },
                    Err(error) => Message::Failure {
                        request_id,
                        code: if error.kind() == io::ErrorKind::WouldBlock {
                            6
                        } else {
                            1
                        },
                    },
                }
            }
            #[cfg(feature = "real-model")]
            Message::AttendTokens {
                peer_id,
                model_id,
                session,
                layer,
                start,
                tokens,
                input,
                ..
            } => {
                let failure = if peer_id != self.advertisement.peer_id {
                    Some(5)
                } else if model_id != self.advertisement.model_id {
                    Some(3)
                } else if self.attention.is_none() {
                    Some(4)
                } else {
                    None
                };
                if let Some(code) = failure {
                    return Message::Failure { request_id, code };
                }
                match self.attention.as_ref().map(|a| {
                    a.attend(
                        session,
                        layer as usize,
                        start as usize,
                        tokens as usize,
                        &input,
                    )
                }) {
                    Some(Ok(output)) => Message::Output { request_id, output },
                    Some(Err(error)) => Message::Failure {
                        request_id,
                        code: error.code(),
                    },
                    None => Message::Failure {
                        request_id,
                        code: 4,
                    },
                }
            }
            #[cfg(feature = "real-model")]
            Message::AttendEnd {
                peer_id,
                model_id,
                session,
                ..
            } => {
                let failure = if peer_id != self.advertisement.peer_id {
                    Some(5)
                } else if model_id != self.advertisement.model_id {
                    Some(3)
                } else if self.attention.is_none() {
                    Some(4)
                } else {
                    None
                };
                if let Some(code) = failure {
                    return Message::Failure { request_id, code };
                }
                if let Some(attention) = &self.attention {
                    attention.end(session);
                }
                Message::Pong { request_id }
            }
            #[cfg(feature = "real-model")]
            Message::ProjectRowsTokens {
                peer_id,
                model_id,
                matrix,
                tokens,
                input,
                ..
            } => {
                let held = self.dense_rows.iter().find(|r| r.matrix() == matrix);
                let failure = if peer_id != self.advertisement.peer_id {
                    Some(5)
                } else if model_id != self.advertisement.model_id {
                    Some(3)
                } else if held.is_none() {
                    Some(4)
                } else if held.is_some_and(|rows| input.len() != tokens as usize * rows.cols()) {
                    Some(1)
                } else {
                    None
                };
                if let Some(code) = failure {
                    return Message::Failure { request_id, code };
                }
                match held.map(|rows| rows.project_tokens(&input, tokens as usize)) {
                    Some(Ok(output)) => Message::Output { request_id, output },
                    _ => Message::Failure {
                        request_id,
                        code: 1,
                    },
                }
            }
            #[cfg(feature = "real-model")]
            Message::ProjectRows {
                peer_id,
                model_id,
                matrix,
                input,
                ..
            } => {
                let held = self.dense_rows.iter().find(|r| r.matrix() == matrix);
                let failure = if peer_id != self.advertisement.peer_id {
                    Some(5)
                } else if model_id != self.advertisement.model_id {
                    Some(3)
                } else if held.is_none() {
                    Some(4)
                } else {
                    None
                };
                if let Some(code) = failure {
                    return Message::Failure { request_id, code };
                }
                match held.map(|rows| rows.project(&input)) {
                    Some(Ok(output)) => Message::Output { request_id, output },
                    _ => Message::Failure {
                        request_id,
                        code: 1,
                    },
                }
            }
            _ => Message::Failure {
                request_id,
                code: 2,
            },
        }
    }
    pub fn ping(&self, address: SocketAddr, timeout: Duration) -> io::Result<()> {
        self.ping_with(&LoopbackTransport, address, timeout)
    }
    pub fn ping_with(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        timeout: Duration,
    ) -> io::Result<()> {
        let request_id = self.next_id()?;
        if transport.invoke(address, &Message::Ping { request_id }, timeout)?
            != (Message::Pong { request_id })
        {
            return Err(invalid("health check failed"));
        }
        Ok(())
    }
    pub fn describe(&self, address: SocketAddr, timeout: Duration) -> io::Result<Advertisement> {
        self.describe_with(&LoopbackTransport, address, timeout)
    }
    pub fn describe_with(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        timeout: Duration,
    ) -> io::Result<Advertisement> {
        match transport.invoke(
            address,
            &Message::Describe {
                request_id: self.next_id()?,
            },
            timeout,
        )? {
            Message::Advertise { advertisement, .. } => {
                advertisement.validate()?;
                transport.validate_advertisement(&advertisement)?;
                Ok(advertisement)
            }
            _ => Err(invalid("expected expert advertisement")),
        }
    }
    pub fn infer_remote(
        &self,
        address: SocketAddr,
        input: &[f32],
        timeout: Duration,
    ) -> io::Result<Vec<f32>> {
        Ok(self.infer_remote_report(address, input, timeout)?.output)
    }
    pub fn infer_remote_report(
        &self,
        address: SocketAddr,
        input: &[f32],
        timeout: Duration,
    ) -> io::Result<RemoteInference> {
        self.infer_remote_report_with(&LoopbackTransport, address, input, timeout)
    }
    pub fn infer_remote_report_with(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        input: &[f32],
        timeout: Duration,
    ) -> io::Result<RemoteInference> {
        let routes = self.model.routes(input).map_err(io::Error::other)?;
        let start = Instant::now();
        let advertisement = self.describe_with(transport, address, timeout)?;
        let discovery_us = start.elapsed().as_secs_f64() * 1e6;
        let mut result =
            self.infer_routes_with(transport, address, input, timeout, &advertisement, &routes)?;
        result.discovery_us = discovery_us;
        Ok(result)
    }
    /// Execute against previously probed metadata, without a second Describe.
    /// The advertisement and transport identity are revalidated before Execute.
    /// Failure after dispatch is propagated; this method never selects/replays
    /// work on an alternative provider.
    pub fn infer_advertised_with(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        input: &[f32],
        timeout: Duration,
        advertisement: &Advertisement,
    ) -> io::Result<RemoteInference> {
        let routes = self.model.routes(input).map_err(io::Error::other)?;
        self.infer_routes_with(transport, address, input, timeout, advertisement, &routes)
    }
    fn infer_routes_with(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        input: &[f32],
        timeout: Duration,
        advertisement: &Advertisement,
        routes: &[mesh_engine::Route],
    ) -> io::Result<RemoteInference> {
        if timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("timeout must be 1ns..60s"));
        }
        self.validate_selected(transport, advertisement)?;
        let mut remote_experts = 0;
        let start = Instant::now();
        let mut output = vec![0.; self.model.config().input_size];
        for route in routes {
            let result = if advertisement
                .experts
                .binary_search(&(route.expert as u32))
                .is_ok()
            {
                remote_experts += 1;
                self.execute_advertised_expert_with(
                    transport,
                    address,
                    input,
                    timeout,
                    advertisement,
                    route.expert as u32,
                )?
            } else {
                self.model
                    .execute_expert(route.expert, input, &ReferenceBackend)?
            };
            if result.len() != output.len() || result.iter().any(|x| !x.is_finite()) {
                return Err(invalid("invalid remote tensor"));
            }
            for (o, v) in output.iter_mut().zip(result) {
                *o += route.weight * v;
            }
        }
        if output.iter().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite aggregate"));
        }
        Ok(RemoteInference {
            output,
            remote_experts,
            discovery_us: 0.,
            execution_us: start.elapsed().as_secs_f64() * 1e6,
        })
    }
    fn validate_selected(
        &self,
        transport: &dyn Transport,
        advertisement: &Advertisement,
    ) -> io::Result<()> {
        advertisement.validate()?;
        transport.validate_advertisement(advertisement)?;
        let local = &self.advertisement;
        if advertisement.model_id != local.model_id
            || advertisement.input_size != local.input_size
            || advertisement.hidden_size != local.hidden_size
            || advertisement.total_experts != local.total_experts
            || advertisement.top_k != local.top_k
        {
            return Err(invalid("remote model mismatch"));
        }
        Ok(())
    }
    /// One explicitly selected expert invocation; never retries or replays.
    pub fn execute_advertised_expert_with(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        input: &[f32],
        timeout: Duration,
        advertisement: &Advertisement,
        expert: u32,
    ) -> io::Result<Vec<f32>> {
        if timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("timeout must be 1ns..60s"));
        }
        self.validate_selected(transport, advertisement)?;
        if input.len() != self.model.config().input_size
            || input.iter().any(|x| !x.is_finite())
            || advertisement.experts.binary_search(&expert).is_err()
        {
            return Err(invalid("invalid expert invocation"));
        }
        let reply = transport.invoke(
            address,
            &Message::Execute {
                request_id: self.next_id()?,
                peer_id: advertisement.peer_id,
                model_id: advertisement.model_id,
                expert,
                input: input.to_vec(),
            },
            timeout,
        )?;
        expert_output(reply, input.len())
    }
    /// The rows of dense matrix `matrix` that the selected peer holds, times `input`: one value per
    /// row, `rows` of them. Never retries or replays; the peer's rows are not advertised, so the
    /// caller states how many to expect and a different count is an error.
    #[allow(clippy::too_many_arguments)]
    pub fn project_rows_with(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        input: &[f32],
        timeout: Duration,
        advertisement: &Advertisement,
        matrix: u32,
        rows: usize,
    ) -> io::Result<Vec<f32>> {
        if timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("timeout must be 1ns..60s"));
        }
        self.validate_selected(transport, advertisement)?;
        // The width of the input is that of the matrix asked for, which the peer that holds it checks exactly; here it is only bounded.
        if rows == 0
            || rows > mesh_protocol::MAX_ELEMENTS
            || input.is_empty()
            || input.len() > mesh_protocol::MAX_ELEMENTS
            || input.iter().any(|x| !x.is_finite())
        {
            return Err(invalid("invalid dense rows request"));
        }
        let reply = transport.invoke(
            address,
            &Message::ProjectRows {
                request_id: self.next_id()?,
                peer_id: advertisement.peer_id,
                model_id: advertisement.model_id,
                matrix,
                input: input.to_vec(),
            },
            timeout,
        )?;
        let output = match reply {
            Message::Output { output, .. } => output,
            Message::Failure { code, .. } => {
                return Err(io::Error::other(format!("remote rows error {code}")));
            }
            _ => return Err(invalid("unexpected remote reply")),
        };
        if output.len() != rows || output.iter().any(|x| !x.is_finite()) {
            return Err(invalid("invalid remote rows"));
        }
        Ok(output)
    }
    /// Several explicitly selected experts of one peer for the same input, in one operation: a
    /// transport that supports it keeps the requests pipelined. Results follow the order of
    /// `experts`; never retries or replays.
    pub fn execute_advertised_experts_with(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        input: &[f32],
        timeout: Duration,
        advertisement: &Advertisement,
        experts: &[u32],
    ) -> io::Result<Vec<Vec<f32>>> {
        if timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("timeout must be 1ns..60s"));
        }
        self.validate_selected(transport, advertisement)?;
        if experts.is_empty()
            || experts.len() > MAX_PIPELINED_EXPERTS
            || input.len() != self.model.config().input_size
            || input.iter().any(|x| !x.is_finite())
            || experts
                .iter()
                .any(|expert| advertisement.experts.binary_search(expert).is_err())
        {
            return Err(invalid("invalid expert invocation"));
        }
        let mut messages = Vec::with_capacity(experts.len());
        for &expert in experts {
            messages.push(Message::Execute {
                request_id: self.next_id()?,
                peer_id: advertisement.peer_id,
                model_id: advertisement.model_id,
                expert,
                input: input.to_vec(),
            });
        }
        let replies = transport.invoke_many(address, &messages, timeout)?;
        if replies.len() != experts.len() {
            return Err(invalid("reply count mismatch"));
        }
        replies
            .into_iter()
            .map(|reply| expert_output(reply, input.len()))
            .collect()
    }
    /// Several explicitly selected experts of one peer, each over the rows of tokens that chose it (the
    /// sessions of a batch): `groups` holds `(expert, input rows, tokens)`, the rows laid out one after the other.
    /// A group of one token is the `Execute` of before; a group of several is one `ExecuteTokens`, so the peer
    /// reads that expert's weights once for all of them. Pipelined like `execute_advertised_experts_with`; results
    /// follow the order of `groups`, `tokens` rows each; never retries or replays.
    pub fn execute_advertised_token_groups_with(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        timeout: Duration,
        advertisement: &Advertisement,
        groups: &[(u32, &[f32], usize)],
    ) -> io::Result<Vec<Vec<f32>>> {
        if timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("timeout must be 1ns..60s"));
        }
        self.validate_selected(transport, advertisement)?;
        let width = self.model.config().input_size;
        if groups.is_empty()
            || groups.len() > MAX_PIPELINED_GROUPS
            || groups.iter().any(|(expert, input, tokens)| {
                !(1..=mesh_protocol::MAX_BATCH_TOKENS).contains(tokens)
                    || input.len() != tokens * width
                    || input.iter().any(|x| !x.is_finite())
                    || advertisement.experts.binary_search(expert).is_err()
            })
        {
            return Err(invalid("invalid expert token groups"));
        }
        let mut messages = Vec::with_capacity(groups.len());
        for &(expert, input, tokens) in groups {
            messages.push(if tokens == 1 {
                Message::Execute {
                    request_id: self.next_id()?,
                    peer_id: advertisement.peer_id,
                    model_id: advertisement.model_id,
                    expert,
                    input: input.to_vec(),
                }
            } else {
                Message::ExecuteTokens {
                    request_id: self.next_id()?,
                    peer_id: advertisement.peer_id,
                    model_id: advertisement.model_id,
                    expert,
                    tokens: tokens as u32,
                    input: input.to_vec(),
                }
            });
        }
        let replies = transport.invoke_many(address, &messages, timeout)?;
        if replies.len() != groups.len() {
            return Err(invalid("reply count mismatch"));
        }
        replies
            .into_iter()
            .zip(groups)
            .map(|(reply, &(_, _, tokens))| expert_output(reply, tokens * width))
            .collect()
    }
    /// `execute_advertised_token_groups_with` in as few requests as the frame allows (ADR 0100): the groups go in `ExecuteGroups` messages of at most `MAX_GROUPS` groups and
    /// `MAX_ELEMENTS` values each, so the peer sees all its groups of a layer at once and may run them side by side, and the messages that remain are pipelined as before. Results follow the order of
    /// `groups`, `tokens` rows each; never retries or replays.
    pub fn execute_advertised_groups_with(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        timeout: Duration,
        advertisement: &Advertisement,
        groups: &[(u32, &[f32], usize)],
    ) -> io::Result<Vec<Vec<f32>>> {
        if timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("timeout must be 1ns..60s"));
        }
        self.validate_selected(transport, advertisement)?;
        let width = self.model.config().input_size;
        if groups.is_empty()
            || groups.len() > MAX_PIPELINED_GROUPS * mesh_protocol::MAX_GROUPS
            || groups.iter().any(|(expert, input, tokens)| {
                !(1..=mesh_protocol::MAX_BATCH_TOKENS).contains(tokens)
                    || input.len() != tokens * width
                    || tokens * width + 2 > mesh_protocol::MAX_ELEMENTS
                    || input.iter().any(|x| !x.is_finite())
                    || advertisement.experts.binary_search(expert).is_err()
            })
            || groups
                .iter()
                .enumerate()
                .any(|(i, (expert, _, _))| groups[..i].iter().any(|(other, _, _)| other == expert))
        {
            return Err(invalid("invalid expert groups"));
        }
        let sizes: Vec<usize> = groups.iter().map(|g| g.2 * width).collect();
        let chunks = group_chunks(&sizes);
        let mut messages = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            let part = &groups[chunk.clone()];
            let mut input = Vec::with_capacity(part.iter().map(|g| g.1.len()).sum());
            for (_, rows, _) in part {
                input.extend_from_slice(rows);
            }
            messages.push(Message::ExecuteGroups {
                request_id: self.next_id()?,
                peer_id: advertisement.peer_id,
                model_id: advertisement.model_id,
                experts: part.iter().map(|g| g.0).collect(),
                tokens: part.iter().map(|g| g.2 as u32).collect(),
                input,
            });
        }
        let replies = transport.invoke_many(address, &messages, timeout)?;
        if replies.len() != messages.len() {
            return Err(invalid("reply count mismatch"));
        }
        let mut out = Vec::with_capacity(groups.len());
        for (reply, chunk) in replies.into_iter().zip(&chunks) {
            let rows: usize = groups[chunk.clone()].iter().map(|g| g.2).sum();
            let values = expert_output(reply, rows * width)?;
            let mut at = 0;
            for &(_, _, tokens) in &groups[chunk.clone()] {
                out.push(values[at..at + tokens * width].to_vec());
                at += tokens * width;
            }
        }
        Ok(out)
    }
    /// `project_rows_with` for `tokens` inputs laid out one after the other: for each token in order, `rows`
    /// values. The peer reads its rows once for all the tokens; the reply is bounded by the frame, so `rows *
    /// tokens` may not exceed `MAX_ELEMENTS` (the caller splits a larger batch).
    #[cfg(feature = "real-model")]
    #[allow(clippy::too_many_arguments)]
    pub fn project_rows_tokens_with(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        input: &[f32],
        tokens: usize,
        timeout: Duration,
        advertisement: &Advertisement,
        matrix: u32,
        rows: usize,
    ) -> io::Result<Vec<f32>> {
        if tokens == 1 {
            return self.project_rows_with(
                transport,
                address,
                input,
                timeout,
                advertisement,
                matrix,
                rows,
            );
        }
        if timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("timeout must be 1ns..60s"));
        }
        self.validate_selected(transport, advertisement)?;
        if !(2..=mesh_protocol::MAX_BATCH_TOKENS).contains(&tokens)
            || rows == 0
            || rows.saturating_mul(tokens) > mesh_protocol::MAX_ELEMENTS
            || input.is_empty()
            || !input.len().is_multiple_of(tokens)
            || input.len() / tokens > mesh_protocol::MAX_ELEMENTS
            || input.iter().any(|x| !x.is_finite())
        {
            return Err(invalid("invalid dense rows request"));
        }
        let reply = transport.invoke(
            address,
            &Message::ProjectRowsTokens {
                request_id: self.next_id()?,
                peer_id: advertisement.peer_id,
                model_id: advertisement.model_id,
                matrix,
                tokens: tokens as u32,
                input: input.to_vec(),
            },
            timeout,
        )?;
        let output = match reply {
            Message::Output { output, .. } => output,
            Message::Failure { code, .. } => {
                return Err(io::Error::other(format!("remote rows error {code}")));
            }
            _ => return Err(invalid("unexpected remote reply")),
        };
        if output.len() != rows * tokens || output.iter().any(|x| !x.is_finite()) {
            return Err(invalid("invalid remote rows"));
        }
        Ok(output)
    }
    /// The part of layer `layer`'s output that the query heads of the peer at `address` give for `tokens` rows of `input` (ADR 0100), on session `session` whose cache the peer takes
    /// back to `start` positions first. The answer is `tokens * width` finite values.
    #[cfg(feature = "real-model")]
    #[allow(clippy::too_many_arguments)]
    pub fn attend_with(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        session: u64,
        layer: usize,
        start: usize,
        tokens: usize,
        input: &[f32],
        width: usize,
        timeout: Duration,
        advertisement: &Advertisement,
    ) -> io::Result<Vec<f32>> {
        if timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("timeout must be 1ns..60s"));
        }
        self.validate_selected(transport, advertisement)?;
        let (Ok(layer), Ok(start)) = (u32::try_from(layer), u32::try_from(start)) else {
            return Err(invalid("invalid attention request"));
        };
        if !(1..=mesh_protocol::MAX_BATCH_TOKENS).contains(&tokens)
            || width == 0
            || input.len() != tokens * width
            || width * tokens > mesh_protocol::MAX_ELEMENTS
            || input.iter().any(|x| !x.is_finite())
        {
            return Err(invalid("invalid attention request"));
        }
        let reply = transport.invoke(
            address,
            &Message::AttendTokens {
                request_id: self.next_id()?,
                peer_id: advertisement.peer_id,
                model_id: advertisement.model_id,
                session,
                layer,
                start,
                tokens: tokens as u32,
                input: input.to_vec(),
            },
            timeout,
        )?;
        let output = match reply {
            Message::Output { output, .. } => output,
            Message::Failure { code, .. } => {
                return Err(io::Error::other(format!("remote attention error {code}")));
            }
            _ => return Err(invalid("unexpected remote reply")),
        };
        if output.len() != width * tokens || output.iter().any(|x| !x.is_finite()) {
            return Err(invalid("invalid remote attention"));
        }
        Ok(output)
    }
    /// Tells the peer at `address` to forget the caches of `session` (ADR 0100).
    #[cfg(feature = "real-model")]
    pub fn attend_end_with(
        &self,
        transport: &dyn Transport,
        address: SocketAddr,
        session: u64,
        timeout: Duration,
        advertisement: &Advertisement,
    ) -> io::Result<()> {
        if timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("timeout must be 1ns..60s"));
        }
        self.validate_selected(transport, advertisement)?;
        let reply = transport.invoke(
            address,
            &Message::AttendEnd {
                request_id: self.next_id()?,
                peer_id: advertisement.peer_id,
                model_id: advertisement.model_id,
                session,
            },
            timeout,
        )?;
        match reply {
            Message::Pong { .. } => Ok(()),
            Message::Failure { code, .. } => {
                Err(io::Error::other(format!("remote attention error {code}")))
            }
            _ => Err(invalid("unexpected remote reply")),
        }
    }
    /// max_connections counts TCP connections, including Describe and Ping.
    pub fn serve(
        &self,
        listener: TcpListener,
        max_connections: usize,
        timeout: Duration,
    ) -> io::Result<()> {
        self.serve_plain_mode(listener, max_connections, timeout, false)
    }
    pub fn serve_persistent(
        &self,
        listener: TcpListener,
        max_connections: usize,
        timeout: Duration,
    ) -> io::Result<()> {
        self.serve_plain_mode(listener, max_connections, timeout, true)
    }
    fn serve_plain_mode(
        &self,
        listener: TcpListener,
        max_connections: usize,
        timeout: Duration,
        persistent: bool,
    ) -> io::Result<()> {
        loopback(listener.local_addr()?)?;
        if max_connections == 0 || timeout.is_zero() || timeout > Duration::from_secs(60) {
            return Err(invalid("invalid serving limits"));
        }
        for _ in 0..max_connections {
            let (stream, address) = listener.accept()?;
            loopback(address)?;
            let mut stream = DeadlineStream::new(stream, timeout)?;
            let result = self.handle_session(&mut stream, timeout, persistent, |s, deadline| {
                s.deadline = deadline
            });
            if let Err(error) = result {
                tracing::warn!(%error,"peer request failed");
            }
        }
        Ok(())
    }
    fn handle_session<S: Read + Write>(
        &self,
        stream: &mut S,
        timeout: Duration,
        persistent: bool,
        reset: impl Fn(&mut S, Instant),
    ) -> io::Result<()> {
        let expires = Instant::now() + session::MAX_SESSION_AGE;
        let mut receive = Vec::new();
        let mut transmit = Vec::new();
        for index in 0..if persistent {
            session::MAX_SESSION_REQUESTS
        } else {
            1
        } {
            if index > 0 {
                reset(stream, (Instant::now() + timeout).min(expires));
            }
            let Some(message) = mesh_protocol::read_next_message_buffered(stream, &mut receive)?
            else {
                return Ok(());
            };
            mesh_protocol::write_message_buffered(stream, &self.handle(message), &mut transmit)?;
            stream.flush()?;
        }
        Ok(())
    }
}
/// The groups of a layer (`sizes[i]` values of rows each) into the `ExecuteGroups` requests that carry them, in order, each as full as the frame allows: at most `MAX_GROUPS` groups and,
/// with the two words of a group's table counted, `MAX_ELEMENTS` values. A group that alone is over the second bound is the caller's to refuse.
pub(crate) fn group_chunks(sizes: &[usize]) -> Vec<std::ops::Range<usize>> {
    let mut chunks = Vec::new();
    let (mut first, mut values) = (0, 0);
    for (i, &more) in sizes.iter().enumerate() {
        let count = i - first + 1;
        if i > first
            && (count > mesh_protocol::MAX_GROUPS
                || values + more + 2 * count > mesh_protocol::MAX_ELEMENTS)
        {
            chunks.push(first..i);
            (first, values) = (i, 0);
        }
        values += more;
    }
    if !sizes.is_empty() {
        chunks.push(first..sizes.len());
    }
    chunks
}
/// The expert output of one reply, checked against the input width.
fn expert_output(reply: Message, width: usize) -> io::Result<Vec<f32>> {
    let output = match reply {
        Message::Output { output, .. } => output,
        Message::Failure { code, .. } => {
            return Err(io::Error::other(format!("remote expert error {code}")));
        }
        _ => return Err(invalid("unexpected remote reply")),
    };
    if output.len() != width || output.iter().any(|x| !x.is_finite()) {
        return Err(invalid("invalid remote tensor"));
    }
    Ok(output)
}
/// Low-level request API: callers provide their own correlation IDs.
pub fn invoke(address: SocketAddr, message: &Message, timeout: Duration) -> io::Result<Message> {
    loopback(address)?;
    if timeout.is_zero() || timeout > Duration::from_secs(60) {
        return Err(invalid("invalid timeout"));
    }
    let start = Instant::now();
    let stream = TcpStream::connect_timeout(&address, timeout)?;
    let remaining = timeout
        .checked_sub(start.elapsed())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "connect deadline"))?;
    let mut stream = DeadlineStream::new(stream, remaining)?;
    write_message(&mut stream, message)?;
    let reply = read_message(&mut stream)?;
    if reply.request_id() != message.request_id() {
        return Err(invalid("request ID mismatch"));
    }
    Ok(reply)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn accept_with_deadline(listener: &TcpListener) -> TcpStream {
        listener.set_nonblocking(true).unwrap();
        let start = Instant::now();
        loop {
            match listener.accept() {
                Ok((stream, _)) => return stream,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    assert!(
                        start.elapsed() < Duration::from_secs(2),
                        "test accept deadline"
                    );
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("test accept: {error}"),
            }
        }
    }
    #[test]
    fn blocking_deadlines_normalize_platform_errors_without_replaying_io() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let socket = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (_remote, _) = listener.accept().unwrap();
        let mut stream = DeadlineStream::new(socket, Duration::from_secs(1)).unwrap();
        for reading in [true, false] {
            for kind in [io::ErrorKind::WouldBlock, io::ErrorKind::TimedOut] {
                let mut calls = 0;
                let error = stream
                    .transfer(reading, |_| {
                        calls += 1;
                        Err(io::Error::new(kind, "platform timeout detail"))
                    })
                    .unwrap_err();
                assert_eq!(error.kind(), io::ErrorKind::TimedOut);
                assert!(error.to_string().contains("request deadline"));
                assert!(error.to_string().contains("platform timeout detail"));
                assert_eq!(calls, 1);
            }
        }
        let error = stream
            .transfer(true, |_| {
                Err(io::Error::from(io::ErrorKind::ConnectionReset))
            })
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::ConnectionReset);
    }
    #[test]
    fn deadline_stream_restores_blocking_mode_before_using_socket_timeouts() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let socket = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (_remote, _) = listener.accept().unwrap();
        socket.set_nonblocking(true).unwrap();
        let mut stream = DeadlineStream::new(socket, Duration::from_millis(30)).unwrap();
        let start = Instant::now();
        let error = stream.read(&mut [0; 1]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        assert!(start.elapsed() >= Duration::from_millis(10));
        assert!(start.elapsed() < Duration::from_secs(2));
    }
    #[test]
    fn cancellable_socket_poll_still_observes_stop() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let socket = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (_remote, _) = listener.accept().unwrap();
        let cancelled = Arc::new(AtomicBool::new(false));
        let mut stream = DeadlineStream::new(socket, Duration::from_secs(1))
            .unwrap()
            .with_cancellation(Some(cancelled.clone()));
        let mut calls = 0;
        let error = stream
            .transfer(true, |_| {
                calls += 1;
                cancelled.store(true, Ordering::Release);
                Err(io::Error::from(io::ErrorKind::WouldBlock))
            })
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::ConnectionAborted);
        assert_eq!(calls, 1);
    }
    fn config() -> Config {
        Config {
            experts: 4,
            top_k: 2,
            input_size: 8,
            hidden_size: 16,
            ..Config::default()
        }
    }
    fn execute(peer: &Peer, expert: u32) -> Message {
        Message::Execute {
            request_id: 5,
            peer_id: peer.advertisement.peer_id,
            model_id: peer.advertisement.model_id,
            expert,
            input: peer.model.input(),
        }
    }
    #[test]
    fn subsets_and_model_identity_enforced() {
        let peer = Peer::with_experts(config(), vec![0, 2]).unwrap();
        assert!(matches!(
            peer.handle(execute(&peer, 0)),
            Message::Output { .. }
        ));
        assert_eq!(
            peer.handle(execute(&peer, 1)),
            Message::Failure {
                request_id: 5,
                code: 4
            }
        );
        let mut message = execute(&peer, 0);
        if let Message::Execute { model_id, .. } = &mut message {
            model_id[0] ^= 1;
        }
        assert_eq!(
            peer.handle(message),
            Message::Failure {
                request_id: 5,
                code: 3
            }
        );
        let mut message = execute(&peer, 0);
        if let Message::Execute { peer_id, .. } = &mut message {
            peer_id[0] ^= 1;
        }
        assert_eq!(
            peer.handle(message),
            Message::Failure {
                request_id: 5,
                code: 5
            }
        );
        assert!(Peer::with_experts(config(), vec![2, 0]).is_err());
        assert!(Peer::with_experts(config(), vec![4]).is_err());
        let other = Peer::new(config()).unwrap();
        assert_ne!(peer.advertisement.peer_id, other.advertisement.peer_id);
        assert_eq!(peer.advertisement.model_id, other.advertisement.model_id);
    }
    #[test]
    fn model_mismatch_rejected_before_execute() {
        let local = Peer::new(config()).unwrap();
        let remote = Peer::new(Config {
            seed: 43,
            ..config()
        })
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        // One allowed connection: only Describe should be sent on mismatch.
        let worker =
            std::thread::spawn(move || remote.serve(listener, 1, Duration::from_secs(1)).unwrap());
        let error = local
            .infer_remote(address, &local.model.input(), Duration::from_secs(1))
            .err()
            .unwrap();
        assert!(error.to_string().contains("model mismatch"));
        worker.join().unwrap();
    }
    #[test]
    fn advertised_subset_routes_and_empty_subset_runs_locally() {
        for experts in [vec![], vec![0, 2], vec![1, 3]] {
            let local = Peer::new(config()).unwrap();
            let remote = Peer::with_experts(config(), experts.clone()).unwrap();
            let input = local.model.input();
            let expected = local
                .model
                .routes(&input)
                .unwrap()
                .iter()
                .filter(|r| experts.contains(&(r.expert as u32)))
                .count();
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let worker = std::thread::spawn(move || {
                remote
                    .serve(listener, 1 + expected, Duration::from_secs(1))
                    .unwrap()
            });
            let result = local
                .infer_remote_report(address, &input, Duration::from_secs(1))
                .unwrap();
            assert_eq!(result.remote_experts, expected);
            assert_eq!(
                result.output,
                local.model.infer(&input, &ReferenceBackend).unwrap()
            );
            worker.join().unwrap();
        }
    }
    #[test]
    fn request_ids_are_unique_under_concurrency_and_reject_wrap() {
        let peer = std::sync::Arc::new(Peer::new(config()).unwrap());
        let workers: Vec<_> = (0..8)
            .map(|_| {
                let p = peer.clone();
                std::thread::spawn(move || {
                    (0..100).map(|_| p.next_id().unwrap()).collect::<Vec<_>>()
                })
            })
            .collect();
        let mut ids: Vec<_> = workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 800);
        peer.next_request.store(u64::MAX, Ordering::Relaxed);
        assert!(peer.next_id().is_err());
        assert!(peer.next_id().is_err());
    }
    #[test]
    fn non_loopback_rejected() {
        assert!(
            invoke(
                "192.0.2.1:1".parse().unwrap(),
                &Message::Ping { request_id: 1 },
                Duration::from_millis(10)
            )
            .is_err()
        );
    }
    #[test]
    fn stalled_describe_times_out() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let worker = std::thread::spawn(move || {
            let _stream = accept_with_deadline(&listener);
            std::thread::sleep(Duration::from_millis(200));
        });
        let peer = Peer::new(config()).unwrap();
        let start = Instant::now();
        assert_eq!(
            peer.describe(address, Duration::from_millis(30))
                .unwrap_err()
                .kind(),
            io::ErrorKind::TimedOut
        );
        assert!(start.elapsed() < Duration::from_secs(1));
        worker.join().unwrap();
    }
    #[test]
    fn mismatched_response_id_rejected() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let worker = std::thread::spawn(move || {
            let mut stream = accept_with_deadline(&listener);
            let _ = read_message(&mut stream);
            write_message(&mut stream, &Message::Pong { request_id: 99 }).unwrap();
        });
        assert!(
            invoke(
                address,
                &Message::Ping { request_id: 1 },
                Duration::from_secs(1)
            )
            .is_err()
        );
        worker.join().unwrap();
    }
}
