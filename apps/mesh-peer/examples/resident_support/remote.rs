//! Three remote shards sharing one resident local universal peer.
use mesh_engine::{OutputHead, Tensor};
use mesh_model::Result;
use mesh_peer::{
    Peer, Transport, quic::QuicTransport, session::SessionTransport, tls::TlsTransport,
};
use mesh_protocol::Advertisement;
use std::{
    net::SocketAddr,
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};
/// Whether an owner's advertised experts are what a lane of the ring of `owners` may hold: every expert of its own residue
/// (`id % owners == shard`) and no expert of any other residue than the previous one (`(id + 1) % owners == shard`, ADR 0078). Without
/// replicas that is exactly its residue.
fn inventory_ok(shard: u32, owners: u32, own: &[u32], advertised: &[u32]) -> bool {
    own.iter().all(|id| advertised.binary_search(id).is_ok())
        && advertised
            .iter()
            .all(|id| id % owners == shard || (id + 1) % owners == shard)
}
pub struct Lane<'a> {
    peer: &'a Peer,
    tls: &'a TlsTransport,
    persistent: SessionTransport<'a>,
    quic: Option<QuicTransport>,
    mode: &'a str,
    address: SocketAddr,
    ad: Advertisement,
    pub shard: u32,
    /// Experts in each layer of the model: a flat id is `layer * per_layer + expert`.
    per_layer: usize,
    /// Layers of the model (the experts of the catalog over `per_layer`): the identifiers of its per-layer matrices depend on it.
    layers: usize,
    pub calls: usize,
    pub invocation_ms: f64,
    /// Requests of one layer share an operation (default); the laboratory control sends them one at
    /// a time.
    pub pipelined: bool,
    /// The groups of experts of a layer (a pass of several tokens) go to the owner in one request, which may run them side by side (ADR 0100, the default); the laboratory control
    /// sends one request for each group, pipelined, as before.
    pub grouped: bool,
    /// Requests for rows of the vocabulary head (ADR 0066) and the time they took.
    #[allow(dead_code)] // read by resident-generate; this module is shared with the probe
    pub head_calls: usize,
    #[allow(dead_code)]
    pub head_ms: f64,
    /// Requests for the query, key and value rows of a layer (ADR 0075) and the time they took.
    #[allow(dead_code)]
    pub qkv_calls: usize,
    #[allow(dead_code)]
    pub qkv_ms: f64,
    /// Requests for the attention of a layer (ADR 0100) and the time they took.
    #[allow(dead_code)]
    pub attend_calls: usize,
    #[allow(dead_code)]
    pub attend_ms: f64,
}
impl<'a> Lane<'a> {
    #[allow(dead_code)] // the four-owner callers; the mesh session peer opens its lanes with `open_of`
    pub fn open(
        peer: &'a Peer,
        tls: &'a TlsTransport,
        address: SocketAddr,
        mode: &'a str,
        shard: u32,
        per_layer: usize,
    ) -> Result<Self> {
        Self::open_of(peer, tls, address, mode, shard, 4, per_layer)
    }
    /// `open` for owner `shard` of a ring of `owners` (ADR 0083): it must hold the experts `id % owners == shard` and, with replicas,
    /// the previous residue too.
    pub fn open_of(
        peer: &'a Peer,
        tls: &'a TlsTransport,
        address: SocketAddr,
        mode: &'a str,
        shard: u32,
        owners: u32,
        per_layer: usize,
    ) -> Result<Self> {
        let total = peer.advertisement().total_experts as usize;
        if per_layer == 0 || !total.is_multiple_of(per_layer) {
            return Err("the experts of the catalog are not a whole number of layers".into());
        }
        let expected: Vec<_> = (0..peer.advertisement().total_experts)
            .filter(|id| id % owners == shard)
            .collect();
        if expected.is_empty() || shard >= owners || !matches!(mode, "persistent" | "quic") {
            return Err("invalid remote inventory/mode".into());
        }
        let persistent = SessionTransport::new(Some(tls));
        let quic = if mode == "quic" {
            Some(QuicTransport::bind(
                super::lab_network::quic_bind(address),
                tls,
            )?)
        } else {
            None
        };
        let transport: &dyn Transport = match mode {
            "tls" => tls,
            "persistent" => &persistent,
            _ => quic.as_ref().ok_or("missing QUIC endpoint")?,
        };
        let found = peer.describe_with(transport, address, Duration::from_secs(10));
        let ad = match found {
            Ok(ad) => ad,
            Err(e) => {
                let _ = persistent.disconnect();
                if let Some(q) = &quic {
                    let _ = q.disconnect();
                }
                return Err(e.into());
            }
        };
        let own = peer.advertisement();
        if !inventory_ok(shard, owners, &expected, &ad.experts)
            || ad.peer_id != tls.trusted_id()
            || ad.model_id != own.model_id
            || ad.input_size != own.input_size
            || ad.hidden_size != own.hidden_size
            || ad.total_experts != own.total_experts
            || ad.top_k != own.top_k
        {
            let _ = persistent.disconnect();
            if let Some(q) = &quic {
                let _ = q.disconnect();
            }
            return Err("remote model/shard inventory mismatch".into());
        }
        Ok(Self {
            peer,
            tls,
            persistent,
            quic,
            mode,
            address,
            ad,
            shard,
            per_layer,
            layers: total / per_layer,
            calls: 0,
            invocation_ms: 0.,
            pipelined: true,
            grouped: true,
            head_calls: 0,
            head_ms: 0.,
            qkv_calls: 0,
            qkv_ms: 0.,
            attend_calls: 0,
            attend_ms: 0.,
        })
    }
    /// The `rows` stacked query, key and value rows of `layer` that this shard holds, times `input` (the layer-normalized
    /// hidden row): `rows / 3` values of the query, then of the key, then of the value. A shard that does not hold them, or
    /// answers another number, fails the step.
    #[allow(dead_code)]
    pub fn project_qkv_rows(
        &mut self,
        layer: usize,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>> {
        let transport: &dyn Transport = match self.mode {
            "tls" => self.tls,
            "persistent" => &self.persistent,
            _ => self.quic.as_ref().ok_or("missing QUIC endpoint")?,
        };
        let clock = Instant::now();
        self.qkv_calls += 1;
        let result = self.peer.project_rows_with(
            transport,
            self.address,
            input,
            Duration::from_secs(10),
            &self.ad,
            mesh_peer::dense_rows::matrix::attention_qkv_of(self.layers, layer),
            rows,
        );
        self.qkv_ms += clock.elapsed().as_secs_f64() * 1000.;
        result.map_err(|error| {
            std::io::Error::new(
                error.kind(),
                format!(
                    "remote shard {} query, key and value rows of layer {layer} after {} calls failed: {error}",
                    self.shard, self.qkv_calls
                ),
            )
            .into()
        })
    }
    /// `project_qkv_rows` for `tokens` layer-normalized hidden rows laid out one after the other (the prompt, ADR 0089): for each token in
    /// order, the `rows` values (`rows / 3` of the query, then of the key, then of the value). The shard reads its rows once per request;
    /// a request is bounded by the frame, so a long prompt is split into as few requests as fit.
    #[allow(dead_code)]
    pub fn project_qkv_rows_tokens(
        &mut self,
        layer: usize,
        matrix: u32,
        input: &[f32],
        tokens: usize,
        rows: usize,
    ) -> Result<Vec<f32>> {
        let width = self.peer.advertisement().input_size as usize;
        if tokens == 0 || rows == 0 || input.len() != tokens * width {
            return Err("invalid query, key and value rows request".into());
        }
        let per_request = (mesh_protocol::MAX_ELEMENTS / rows)
            .min(mesh_protocol::MAX_ELEMENTS / width)
            .clamp(1, mesh_protocol::MAX_BATCH_TOKENS);
        let transport: &dyn Transport = match self.mode {
            "tls" => self.tls,
            "persistent" => &self.persistent,
            _ => self.quic.as_ref().ok_or("missing QUIC endpoint")?,
        };
        let mut out = Vec::with_capacity(tokens * rows);
        let mut start = 0;
        while start < tokens {
            let count = per_request.min(tokens - start);
            let clock = Instant::now();
            self.qkv_calls += 1;
            let part = self.peer.project_rows_tokens_with(
                transport,
                self.address,
                &input[start * width..(start + count) * width],
                count,
                Duration::from_secs(10),
                &self.ad,
                matrix,
                rows,
            );
            self.qkv_ms += clock.elapsed().as_secs_f64() * 1000.;
            out.extend(part.map_err(|error| {
                std::io::Error::new(
                    error.kind(),
                    format!(
                        "remote shard {} query, key and value rows of layer {layer} ({count} tokens) after {} calls failed: {error}",
                        self.shard, self.qkv_calls
                    ),
                )
            })?);
            start += count;
        }
        Ok(out)
    }
    /// The `rows` rows of the output projection of attention `layer` that this shard holds, times `input` (the attention context row)
    /// (ADR 0086). A shard that does not hold them, or answers another number, fails the step.
    #[allow(dead_code)]
    pub fn project_out_rows(
        &mut self,
        layer: usize,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>> {
        let transport: &dyn Transport = match self.mode {
            "tls" => self.tls,
            "persistent" => &self.persistent,
            _ => self.quic.as_ref().ok_or("missing QUIC endpoint")?,
        };
        self.peer
            .project_rows_with(
                transport,
                self.address,
                input,
                Duration::from_secs(10),
                &self.ad,
                mesh_peer::dense_rows::matrix::attention_out_of(self.layers, layer),
                rows,
            )
            .map_err(|error| {
                std::io::Error::new(
                    error.kind(),
                    format!(
                        "remote shard {} output rows of layer {layer} failed: {error}",
                        self.shard
                    ),
                )
                .into()
            })
    }
    /// The part of attention `layer` that the heads of this shard give for `tokens` layer-normalized rows (ADR 0100), on `session` whose cache the owner takes back to `start`
    /// positions first: `tokens * hidden` values. The parts of all the owners, added up, are the layer's attention output. A shard that holds no heads, has lost step with
    /// this session, or answers another number, fails the step.
    #[allow(dead_code)]
    pub fn attend(
        &mut self,
        session: u64,
        layer: usize,
        start: usize,
        tokens: usize,
        input: &[f32],
    ) -> Result<Vec<f32>> {
        let width = self.peer.advertisement().input_size as usize;
        let transport: &dyn Transport = match self.mode {
            "tls" => self.tls,
            "persistent" => &self.persistent,
            _ => self.quic.as_ref().ok_or("missing QUIC endpoint")?,
        };
        let clock = Instant::now();
        self.attend_calls += 1;
        let result = self.peer.attend_with(
            transport,
            self.address,
            session,
            layer,
            start,
            tokens,
            input,
            width,
            Duration::from_secs(10),
            &self.ad,
        );
        self.attend_ms += clock.elapsed().as_secs_f64() * 1000.;
        result.map_err(|error| {
            std::io::Error::new(
                error.kind(),
                format!(
                    "remote shard {} attention of layer {layer} (start {start}, {tokens} tokens) after {} calls failed: {error}",
                    self.shard, self.attend_calls
                ),
            )
            .into()
        })
    }
    /// Tells this shard to forget the caches of `session` (ADR 0100).
    #[allow(dead_code)]
    pub fn attend_end(&mut self, session: u64) -> Result<()> {
        let transport: &dyn Transport = match self.mode {
            "tls" => self.tls,
            "persistent" => &self.persistent,
            _ => self.quic.as_ref().ok_or("missing QUIC endpoint")?,
        };
        self.peer
            .attend_end_with(
                transport,
                self.address,
                session,
                Duration::from_secs(10),
                &self.ad,
            )
            .map_err(|error| {
                std::io::Error::new(
                    error.kind(),
                    format!(
                        "remote shard {} could not end attention session {session}: {error}",
                        self.shard
                    ),
                )
                .into()
            })
    }
    /// The experts this owner advertised (global identifiers, sorted): its own quarter and, when replicas are on, the previous one.
    #[allow(dead_code)]
    pub fn experts(&self) -> &[u32] {
        &self.ad.experts
    }
    /// The `rows` rows of the vocabulary head that this shard holds, times `input` (a normalized
    /// hidden row). A shard that does not hold them, or holds another number, fails the step.
    #[allow(dead_code)]
    pub fn project_head_rows(&mut self, input: &[f32], rows: usize) -> Result<Vec<f32>> {
        let transport: &dyn Transport = match self.mode {
            "tls" => self.tls,
            "persistent" => &self.persistent,
            _ => self.quic.as_ref().ok_or("missing QUIC endpoint")?,
        };
        let clock = Instant::now();
        self.head_calls += 1;
        let result = self.peer.project_rows_with(
            transport,
            self.address,
            input,
            Duration::from_secs(10),
            &self.ad,
            mesh_peer::dense_rows::matrix::VOCABULARY_HEAD,
            rows,
        );
        self.head_ms += clock.elapsed().as_secs_f64() * 1000.;
        result.map_err(|error| {
            std::io::Error::new(
                error.kind(),
                format!(
                    "remote shard {} head rows after {} calls failed: {error}",
                    self.shard, self.head_calls
                ),
            )
            .into()
        })
    }
    /// The `rows` rows of the vocabulary head that this shard holds, times each of `tokens` normalized hidden rows
    /// laid out one after the other in `input`: for each token in order, `rows` values. The shard reads its rows
    /// once per request; a reply is bounded by the frame, so a large batch is split into as few requests as fit.
    #[allow(dead_code)]
    pub fn project_head_rows_tokens(
        &mut self,
        input: &[f32],
        tokens: usize,
        rows: usize,
    ) -> Result<Vec<f32>> {
        let width = self.peer.advertisement().input_size as usize;
        if tokens == 0 || input.len() != tokens * width || rows == 0 {
            return Err("invalid head rows request".into());
        }
        let per_request =
            (mesh_protocol::MAX_ELEMENTS / rows).clamp(1, mesh_protocol::MAX_BATCH_TOKENS);
        let transport: &dyn Transport = match self.mode {
            "tls" => self.tls,
            "persistent" => &self.persistent,
            _ => self.quic.as_ref().ok_or("missing QUIC endpoint")?,
        };
        let mut out = Vec::with_capacity(tokens * rows);
        let mut start = 0;
        while start < tokens {
            let count = per_request.min(tokens - start);
            let clock = Instant::now();
            self.head_calls += 1;
            let part = self.peer.project_rows_tokens_with(
                transport,
                self.address,
                &input[start * width..(start + count) * width],
                count,
                Duration::from_secs(10),
                &self.ad,
                mesh_peer::dense_rows::matrix::VOCABULARY_HEAD,
                rows,
            );
            self.head_ms += clock.elapsed().as_secs_f64() * 1000.;
            out.extend(part.map_err(|error| {
                std::io::Error::new(
                    error.kind(),
                    format!(
                        "remote shard {} head rows ({count} tokens) after {} calls failed: {error}",
                        self.shard, self.head_calls
                    ),
                )
            })?);
            start += count;
        }
        Ok(out)
    }
    /// The experts of one layer owned by this shard, each over the tokens that chose it (`groups` holds the
    /// in-layer expert, the token rows laid out one after the other and their count): one output per group, in
    /// order. A group of one token is the `Execute` of before; pipelined, the peer starts the next group as soon
    /// as it finishes the previous one.
    #[allow(dead_code)]
    pub fn execute_token_groups(
        &mut self,
        layer: usize,
        groups: &[(usize, &[f32], usize)],
    ) -> Result<Vec<Vec<f32>>> {
        let mut flat = Vec::with_capacity(groups.len());
        for &(id, input, tokens) in groups {
            let id = u32::try_from(layer * self.per_layer + id)?;
            if !self.ad.experts.contains(&id) {
                return Err("expert not held by this remote shard".into());
            }
            flat.push((id, input, tokens));
        }
        let transport: &dyn Transport = match self.mode {
            "tls" => self.tls,
            "persistent" => &self.persistent,
            _ => self.quic.as_ref().ok_or("missing QUIC endpoint")?,
        };
        let clock = Instant::now();
        self.calls += flat.len();
        if self.grouped {
            // One request for all the groups of the layer (more only when the frame cannot hold them): the owner sees them together.
            let answered = self.peer.execute_advertised_groups_with(
                transport,
                self.address,
                Duration::from_secs(10),
                &self.ad,
                &flat,
            );
            self.invocation_ms += clock.elapsed().as_secs_f64() * 1000.;
            return answered.map_err(|error| {
                std::io::Error::new(
                    error.kind(),
                    format!(
                        "remote shard {} expert groups after {} calls failed: {error}",
                        self.shard, self.calls
                    ),
                )
                .into()
            });
        }
        // Not pipelined (the laboratory control): one group per operation.
        let window = if self.pipelined {
            mesh_peer::MAX_PIPELINED_GROUPS
        } else {
            1
        };
        let mut out = Vec::with_capacity(flat.len());
        let mut failed = None;
        for chunk in flat.chunks(window) {
            match self.peer.execute_advertised_token_groups_with(
                transport,
                self.address,
                Duration::from_secs(10),
                &self.ad,
                chunk,
            ) {
                Ok(part) => out.extend(part),
                Err(error) => {
                    failed = Some(error);
                    break;
                }
            }
        }
        self.invocation_ms += clock.elapsed().as_secs_f64() * 1000.;
        if let Some(error) = failed {
            return Err(std::io::Error::new(
                error.kind(),
                format!(
                    "remote shard {} token groups after {} calls failed: {error}",
                    self.shard, self.calls
                ),
            )
            .into());
        }
        Ok(out)
    }
    /// The experts of one layer owned by this shard, in order. Pipelined, the peer starts the next
    /// expert as soon as it finishes the previous one instead of waiting for a new request.
    pub fn execute_many(
        &mut self,
        layer: usize,
        ids: &[usize],
        input: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        if !self.pipelined {
            return ids
                .iter()
                .map(|id| self.execute_flat(layer * self.per_layer + id, input))
                .collect();
        }
        let mut flat = Vec::with_capacity(ids.len());
        for id in ids {
            let id = u32::try_from(layer * self.per_layer + id)?;
            if !self.ad.experts.contains(&id) {
                return Err("expert not held by this remote shard".into());
            }
            flat.push(id);
        }
        let transport: &dyn Transport = match self.mode {
            "tls" => self.tls,
            "persistent" => &self.persistent,
            _ => self.quic.as_ref().ok_or("missing QUIC endpoint")?,
        };
        let clock = Instant::now();
        self.calls += flat.len();
        let result = self.peer.execute_advertised_experts_with(
            transport,
            self.address,
            input,
            Duration::from_secs(10),
            &self.ad,
            &flat,
        );
        self.invocation_ms += clock.elapsed().as_secs_f64() * 1000.;
        result.map_err(|error| {
            std::io::Error::new(
                error.kind(),
                format!(
                    "remote shard {} experts {flat:?} after {} calls failed: {error}",
                    self.shard, self.calls
                ),
            )
            .into()
        })
    }
    pub fn execute_flat(&mut self, id: usize, input: &[f32]) -> Result<Vec<f32>> {
        if !self.ad.experts.contains(&u32::try_from(id)?) {
            return Err("expert not held by this remote shard".into());
        }
        let transport: &dyn Transport = match self.mode {
            "tls" => self.tls,
            "persistent" => &self.persistent,
            _ => self.quic.as_ref().ok_or("missing QUIC endpoint")?,
        };
        let clock = Instant::now();
        self.calls += 1;
        let result = self.peer.execute_advertised_expert_with(
            transport,
            self.address,
            input,
            Duration::from_secs(10),
            &self.ad,
            u32::try_from(id)?,
        );
        self.invocation_ms += clock.elapsed().as_secs_f64() * 1000.;
        result.map_err(|error| {
            std::io::Error::new(
                error.kind(),
                format!(
                    "remote shard {} expert {id} call {} failed: {error}",
                    self.shard, self.calls
                ),
            )
            .into()
        })
    }
    pub fn transport_stats(&self) -> Result<serde_json::Value> {
        let stats = match self.mode {
            "persistent" => self.persistent.stats()?,
            "quic" => self.quic.as_ref().ok_or("missing QUIC endpoint")?.stats()?,
            _ => return Ok(serde_json::Value::Null),
        };
        Ok(
            serde_json::json!({"connections":stats.connections,"requests":stats.requests,"reused_requests":stats.reused_requests,"failures":stats.failures,"setup_us":stats.setup_us,"tcp_connect_us":stats.tcp_connect_us}),
        )
    }
    /// Close measured sessions and drain the declared service budget outside inference.
    #[allow(dead_code)]
    pub fn finish_sessions(&self, bound: usize) -> Result<usize> {
        let used = match self.mode {
            "persistent" => self.persistent.stats()?.connections,
            _ => {
                self.quic
                    .as_ref()
                    .ok_or("missing endpoint")?
                    .stats()?
                    .connections
            }
        } as usize;
        self.disconnect()?;
        if used > bound {
            return Err("worker session budget exceeded".into());
        }
        for _ in used..bound {
            let transport: &dyn Transport = if self.mode == "persistent" {
                &self.persistent
            } else {
                self.quic.as_ref().ok_or("missing endpoint")?
            };
            let result = self
                .peer
                .describe_with(transport, self.address, Duration::from_secs(10));
            self.disconnect()?;
            result?;
        }
        Ok(bound - used)
    }
    pub fn disconnect(&self) -> Result<()> {
        let first = self.persistent.disconnect();
        let second = self.quic.as_ref().map(|q| q.disconnect()).transpose();
        first?;
        second?;
        Ok(())
    }
}

/// What a shard computes for the head: its `rows` logits from the normalized hidden row.
pub type ShardRows<'a> = &'a (dyn Fn(&[f32], usize) -> Result<Vec<f32>> + Sync);

/// Logits of the last position with the vocabulary head split into four equal row ranges: the
/// session peer computes the first from its own head while the three shards compute theirs in
/// parallel. Every logit is one independent dot product of one row with the same normalized
/// vector, so the joined row is bit-identical to `OutputHead::forward`. A shard that fails, or
/// returns another number of rows, fails the step.
#[allow(dead_code)]
pub fn sharded_logits(
    head: &OutputHead,
    last: &Tensor,
    shards: [ShardRows<'_>; 3],
    budget: usize,
) -> Result<Tensor> {
    sharded_logits_n(head, last, &shards, budget)
}

/// `sharded_logits` over `shards.len() + 1` equal row ranges (ADR 0083): the session peer computes the first from its own head while the
/// shards compute theirs in parallel, one thread each.
#[allow(dead_code)]
pub fn sharded_logits_n(
    head: &OutputHead,
    last: &Tensor,
    shards: &[ShardRows<'_>],
    budget: usize,
) -> Result<Tensor> {
    let vocabulary = head.vocabulary_size();
    let owners = shards.len() + 1;
    if vocabulary == 0 || !vocabulary.is_multiple_of(owners) {
        return Err("the vocabulary does not split into equal row ranges".into());
    }
    let part = vocabulary / owners;
    let normalized = head.normalize(last, budget)?;
    let input = normalized.data();
    let mut logits = vec![0_f32; vocabulary];
    std::thread::scope(|scope| -> Result<()> {
        let mut ranges = logits.chunks_mut(part);
        let local = ranges.next().ok_or("empty vocabulary")?;
        let jobs: Vec<_> = shards
            .iter()
            .copied()
            .zip(ranges)
            .map(|(shard, out)| {
                scope.spawn(move || -> Result<()> {
                    let rows = shard(input, part)?;
                    if rows.len() != part {
                        return Err("a head shard returned another number of rows".into());
                    }
                    out.copy_from_slice(&rows);
                    Ok(())
                })
            })
            .collect();
        let own = head.forward_rows(&normalized, 0..part, budget);
        // Join every shard before looking at any error or panic.
        let joined: Vec<_> = jobs.into_iter().map(|job| job.join()).collect();
        local.copy_from_slice(&own?);
        for job in joined {
            job.map_err(|_| "head shard panicked")??;
        }
        Ok(())
    })?;
    Ok(Tensor::new(1, vocabulary, logits)?)
}

/// What an owner computes for the query, key and value rows of a layer: from the normalized hidden row and the number of values
/// to return (`3 * part`), the rows of the query, then those of the key, then those of the value.
pub type ShardQkv<'a> = &'a (dyn Fn(&[f32], usize) -> Result<Vec<f32>> + Sync);

/// The query, key and value rows of a decode step of `width` rows each, with the three matrices split into four equal row
/// ranges held by four owners: the owner of range 0 runs on this thread while the other three run in parallel. Every row is
/// one independent dot product of one row with the same input, so the joined vectors are bit-identical to the layer's own
/// projections. A shard that fails, or returns another number of values, fails the step.
#[allow(dead_code)]
pub fn qkv_rows(width: usize, input: &[f32], shards: [ShardQkv<'_>; 4]) -> Result<[Vec<f32>; 3]> {
    qkv_rows_n(width, input, &shards)
}

/// `qkv_rows` over any number of owners, at least one (ADR 0083): the rows are split into `shards.len()` equal ranges.
#[allow(dead_code)]
pub fn qkv_rows_n(width: usize, input: &[f32], shards: &[ShardQkv<'_>]) -> Result<[Vec<f32>; 3]> {
    qkv_rows_split((width, width), input, shards)
}

/// `qkv_rows_n` for grouped attention, where the query has `widths.0` rows and the key and the value `widths.1` each (Qwen3-30B-A3B: 4,096
/// and 512; OLMoE: 2,048 for the three). Each owner holds `widths.0 / owners` rows of the query, then `widths.1 / owners` of the key and of
/// the value, and answers those `widths.0 / owners + 2 * widths.1 / owners` values in that order.
#[allow(dead_code)]
pub fn qkv_rows_split(
    widths: (usize, usize),
    input: &[f32],
    shards: &[ShardQkv<'_>],
) -> Result<[Vec<f32>; 3]> {
    let owners = shards.len();
    let (query, key) = widths;
    if owners == 0
        || query == 0
        || key == 0
        || !query.is_multiple_of(owners)
        || !key.is_multiple_of(owners)
    {
        return Err("the rows do not split into equal ranges".into());
    }
    let part = (query / owners, key / owners);
    let values = part.0 + 2 * part.1;
    let mut answers: Vec<Vec<f32>> = vec![Vec::new(); owners];
    let [first_shard, other_shards @ ..] = shards else {
        return Err("no owner".into());
    };
    let first_shard = *first_shard;
    std::thread::scope(|scope| -> Result<()> {
        let mut slots = answers.iter_mut();
        let first_slot = slots.next().ok_or("empty answers")?;
        let jobs: Vec<_> = other_shards
            .iter()
            .copied()
            .zip(slots)
            .map(|(shard, out)| {
                scope.spawn(move || -> Result<()> {
                    let rows = shard(input, values)?;
                    if rows.len() != values {
                        return Err(
                            "a query, key and value shard returned another number of rows".into(),
                        );
                    }
                    *out = rows;
                    Ok(())
                })
            })
            .collect();
        let own = first_shard(input, values);
        // Join every shard before looking at any error or panic.
        let joined: Vec<_> = jobs.into_iter().map(|job| job.join()).collect();
        *first_slot = own?;
        if first_slot.len() != values {
            return Err("a query, key and value shard returned another number of rows".into());
        }
        for job in joined {
            job.map_err(|_| "a query, key and value shard panicked")??;
        }
        Ok(())
    })?;
    join_qkv(owners, part, &answers)
}

/// The answers of the `owners` owners (`part.0 + 2 * part.1` values each: the rows of the query, then those of the key, then those of the
/// value, in the order of the owners) joined into the three vectors.
fn join_qkv(owners: usize, part: (usize, usize), answers: &[Vec<f32>]) -> Result<[Vec<f32>; 3]> {
    let (query, key) = part;
    if answers.len() != owners || answers.iter().any(|a| a.len() != query + 2 * key) {
        return Err("a query, key and value shard returned another number of rows".into());
    }
    let join = |from: usize, to: usize| -> Vec<f32> {
        answers
            .iter()
            .flat_map(|a| a[from..to].iter().copied())
            .collect()
    };
    Ok([
        join(0, query),
        join(query, query + key),
        join(query + key, query + 2 * key),
    ])
}

/// `join_qkv` for `tokens` tokens: each owner answers, for every token in order, its `part.0 + 2 * part.1` values (the rows of the query, then
/// those of the key, then those of the value); the three vectors come back token after token, `owners * part` values of each for each token.
fn join_qkv_tokens(
    owners: usize,
    part: (usize, usize),
    tokens: usize,
    answers: &[Vec<f32>],
) -> Result<[Vec<f32>; 3]> {
    let (query, key) = part;
    let row = query + 2 * key;
    if tokens == 0 || answers.len() != owners || answers.iter().any(|a| a.len() != tokens * row) {
        return Err("a query, key and value shard returned another number of rows".into());
    }
    let join = |from: usize, to: usize| -> Vec<f32> {
        (0..tokens)
            .flat_map(|token| {
                answers
                    .iter()
                    .flat_map(move |a| a[token * row + from..token * row + to].iter().copied())
            })
            .collect()
    };
    Ok([
        join(0, query),
        join(query, query + key),
        join(query + key, query + 2 * key),
    ])
}

/// What the owner on `lane` (0..4) answers for the query, key and value rows of `layer`, from the normalized hidden row: its
/// `3 * part` values.
pub type AskQkv<'a> = &'a (dyn Fn(usize, usize, &[f32]) -> Result<Vec<f32>> + Sync);

/// Three long-lived threads, one for each of lanes 1 to 3, that run `work(lane, job)` for the jobs they are handed, so that a caller
/// that fans a layer out over the four owners (it runs lane 0 itself) starts no thread at all. Starting a thread costs about
/// 0.03ms on Linux and a decode step fans out 16 or 32 times. The threads end when the fan is dropped, which the scope that started
/// them waits for. An error that says a thread is gone leaves the fan unusable.
#[allow(dead_code)]
pub struct Fan<'env, J, R> {
    work: Arc<dyn Fn(usize, J) -> R + Send + Sync + 'env>,
    jobs: Vec<mpsc::Sender<J>>,
    results: Vec<mpsc::Receiver<R>>,
}
#[allow(dead_code)]
impl<'env, J: Send + 'env, R: Send + 'env> Fan<'env, J, R> {
    pub fn start<'scope>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        name: &str,
        work: Arc<dyn Fn(usize, J) -> R + Send + Sync + 'env>,
    ) -> Self {
        Self::start_n(scope, name, 4, work)
    }
    /// `start` for a ring of `lanes` owners (ADR 0083): a thread for each of lanes 1 to `lanes - 1`.
    pub fn start_n<'scope>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        name: &str,
        lanes: usize,
        work: Arc<dyn Fn(usize, J) -> R + Send + Sync + 'env>,
    ) -> Self {
        let (mut jobs, mut results) = (Vec::new(), Vec::new());
        for lane in 1..lanes {
            let (job_sender, job_receiver) = mpsc::channel::<J>();
            let (result_sender, result_receiver) = mpsc::channel::<R>();
            let work = Arc::clone(&work);
            std::thread::Builder::new()
                .name(format!("{name}-{lane}"))
                .spawn_scoped(scope, move || {
                    while let Ok(job) = job_receiver.recv() {
                        if result_sender.send(work(lane, job)).is_err() {
                            break;
                        }
                    }
                })
                .expect("a thread for a lane of the fan");
            jobs.push(job_sender);
            results.push(result_receiver);
        }
        Self {
            work,
            jobs,
            results,
        }
    }
    /// The owners the fan asks, lane 0 included.
    pub fn lanes(&self) -> usize {
        self.jobs.len() + 1
    }
    /// Hands `job` to the thread of `lane` (1 to the last), which starts it at once.
    pub fn submit(&self, lane: usize, job: J) -> Result<()> {
        self.jobs
            .get(lane.wrapping_sub(1))
            .ok_or("lane out of range for the fan")?
            .send(job)
            .map_err(|_| "a thread of the fan is gone")?;
        Ok(())
    }
    /// Waits for the answer to the oldest job handed to `lane`.
    pub fn collect(&self, lane: usize) -> Result<R> {
        Ok(self
            .results
            .get(lane.wrapping_sub(1))
            .ok_or("lane out of range for the fan")?
            .recv()
            .map_err(|_| "a thread of the fan is gone")?)
    }
    /// Runs `job` for `lane` on the calling thread.
    pub fn run(&self, lane: usize, job: J) -> R {
        (self.work)(lane, job)
    }
}

/// `qkv_rows` without a thread started for every call: the three long-lived threads of a `Fan` wait for the next layer's request
/// while the calling thread asks lane 0, so a decode step (16 layers) starts no thread at all. The result is the same as `qkv_rows`.
/// An error that says a thread is gone leaves the fan unusable; any other error leaves it ready for the next call.
#[allow(dead_code)]
pub struct QkvFan<'env> {
    fan: Fan<'env, QkvJob, Result<Vec<f32>>>,
}
/// The layer and the normalized hidden row of one request for the query, key and value rows.
type QkvJob = (usize, Arc<Vec<f32>>);
#[allow(dead_code)]
impl<'env> QkvFan<'env> {
    pub fn start<'scope>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        ask: AskQkv<'env>,
    ) -> Self {
        Self::start_n(scope, 4, ask)
    }
    /// `start` for a ring of `owners` owners (ADR 0083).
    pub fn start_n<'scope>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        owners: usize,
        ask: AskQkv<'env>,
    ) -> Self {
        let work = move |lane: usize, (layer, input): QkvJob| ask(lane, layer, &input);
        Self {
            fan: Fan::start_n(scope, "mesh-qkv-lane", owners, Arc::new(work)),
        }
    }
    /// The query, key and value rows of `layer`, `width` each, from `input`.
    pub fn rows(&self, width: usize, layer: usize, input: &[f32]) -> Result<[Vec<f32>; 3]> {
        self.rows_split((width, width), layer, input)
    }
    /// `rows` for grouped attention: `widths.0` rows of the query, `widths.1` of the key and of the value (see `qkv_rows_split`).
    pub fn rows_split(
        &self,
        widths: (usize, usize),
        layer: usize,
        input: &[f32],
    ) -> Result<[Vec<f32>; 3]> {
        let owners = self.fan.lanes();
        let (query, key) = widths;
        if query == 0 || key == 0 || !query.is_multiple_of(owners) || !key.is_multiple_of(owners) {
            return Err("the rows do not split into equal ranges".into());
        }
        let part = (query / owners, key / owners);
        let shared = Arc::new(input.to_vec());
        for lane in 1..owners {
            self.fan.submit(lane, (layer, Arc::clone(&shared)))?;
        }
        let own = self.fan.run(0, (layer, shared));
        // Every answer is taken before any error is looked at, so that the next call never reads a stale one.
        let received: Vec<_> = (1..owners).map(|lane| self.fan.collect(lane)).collect();
        let mut all = vec![own?];
        for answer in received {
            all.push(answer??);
        }
        join_qkv(owners, part, &all)
    }
}

/// What the owner on `lane` answers for the query, key and value rows of `layer` over `tokens` normalized hidden rows laid out one after
/// the other (ADR 0089): for every token in order its `3 * part` values.
pub type AskQkvTokens<'a> = &'a (dyn Fn(usize, usize, usize, &[f32]) -> Result<Vec<f32>> + Sync);

/// The layer, the number of tokens and the normalized hidden rows of one request for the prompt's query, key and value rows.
type QkvTokensJob = (usize, usize, Arc<Vec<f32>>);

/// `QkvFan` for a chunk of several tokens, the prompt (ADR 0089): the same long-lived threads wait for the next layer's request, each owner
/// answers for all the tokens at once (it reads its rows once), and the answers join token by token into the three vectors of
/// `tokens * width` values. Every value is one independent dot product of one row with one token, so the joined vectors are bit-identical
/// to the layer's own projections. A shard that fails, or returns another number of values, fails the step.
#[allow(dead_code)]
pub struct QkvTokensFan<'env> {
    fan: Fan<'env, QkvTokensJob, Result<Vec<f32>>>,
}
#[allow(dead_code)]
impl<'env> QkvTokensFan<'env> {
    pub fn start_n<'scope>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        owners: usize,
        ask: AskQkvTokens<'env>,
    ) -> Self {
        let work = move |lane: usize, (layer, tokens, input): QkvTokensJob| {
            ask(lane, layer, tokens, &input)
        };
        Self {
            fan: Fan::start_n(scope, "mesh-qkv-prompt-lane", owners, Arc::new(work)),
        }
    }
    /// The query, key and value rows of `layer`, `width` each for every one of `tokens` tokens, from `input`.
    pub fn rows(
        &self,
        width: usize,
        layer: usize,
        tokens: usize,
        input: &[f32],
    ) -> Result<[Vec<f32>; 3]> {
        self.rows_split((width, width), layer, tokens, input)
    }
    /// `rows` for grouped attention: `widths.0` rows of the query, `widths.1` of the key and of the value (see `qkv_rows_split`).
    pub fn rows_split(
        &self,
        widths: (usize, usize),
        layer: usize,
        tokens: usize,
        input: &[f32],
    ) -> Result<[Vec<f32>; 3]> {
        let owners = self.fan.lanes();
        let (query, key) = widths;
        if query == 0
            || key == 0
            || tokens == 0
            || !query.is_multiple_of(owners)
            || !key.is_multiple_of(owners)
        {
            return Err("the rows do not split into equal ranges".into());
        }
        let part = (query / owners, key / owners);
        let shared = Arc::new(input.to_vec());
        for lane in 1..owners {
            self.fan
                .submit(lane, (layer, tokens, Arc::clone(&shared)))?;
        }
        let own = self.fan.run(0, (layer, tokens, shared));
        // Every answer is taken before any error is looked at, so that the next call never reads a stale one.
        let received: Vec<_> = (1..owners).map(|lane| self.fan.collect(lane)).collect();
        let mut all = vec![own?];
        for answer in received {
            all.push(answer??);
        }
        join_qkv_tokens(owners, part, tokens, &all)
    }
}

/// The output projection of attention (ADR 0086) asked from the first `owners` owners with the long-lived threads of a `Fan`: each
/// owner answers `width / owners` values for its range of rows and the answers join in the order of the owners into the `width`
/// values of the whole projection. Every value is one independent dot product of one row with the same context row, so the joined
/// row is bit-identical to the layer's own projection. A shard that fails, or returns another number of values, fails the step.
#[allow(dead_code)]
pub struct OutFan<'env> {
    fan: Fan<'env, QkvJob, Result<Vec<f32>>>,
}
#[allow(dead_code)]
impl<'env> OutFan<'env> {
    pub fn start_n<'scope>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        owners: usize,
        ask: AskQkv<'env>,
    ) -> Self {
        let work = move |lane: usize, (layer, input): QkvJob| ask(lane, layer, &input);
        Self {
            fan: Fan::start_n(scope, "mesh-out-lane", owners, Arc::new(work)),
        }
    }
    /// The `width` output values of `layer` from the attention context row `input`.
    pub fn rows(&self, width: usize, layer: usize, input: &[f32]) -> Result<Vec<f32>> {
        let owners = self.fan.lanes();
        if width == 0 || !width.is_multiple_of(owners) {
            return Err("the output rows do not split into equal ranges".into());
        }
        let part = width / owners;
        let shared = Arc::new(input.to_vec());
        for lane in 1..owners {
            self.fan.submit(lane, (layer, Arc::clone(&shared)))?;
        }
        let own = self.fan.run(0, (layer, shared));
        // Every answer is taken before any error is looked at, so that the next call never reads a stale one.
        let received: Vec<_> = (1..owners).map(|lane| self.fan.collect(lane)).collect();
        let mut joined = own?;
        if joined.len() != part {
            return Err("an output rows shard returned another number of values".into());
        }
        for answer in received {
            let values = answer??;
            if values.len() != part {
                return Err("an output rows shard returned another number of values".into());
            }
            joined.extend(values);
        }
        Ok(joined)
    }
}

/// What the owner on `lane` answers for the attention of `layer` on `session`, which it takes back to `start` positions first, over `tokens` normalized rows laid out one after the other
/// (ADR 0100): `tokens * hidden` values, the part of the layer's output that its heads give.
pub type AskAttend<'a> =
    &'a (dyn Fn(usize, u64, usize, usize, usize, &[f32]) -> Result<Vec<f32>> + Sync);

/// The session, the layer, the position count the owners' caches are taken back to, the number of rows and the rows of one request for the attention.
type AttendJob = (u64, usize, usize, usize, Arc<Vec<f32>>);

/// The attention of a layer asked from the first `owners` owners with the long-lived threads of a `Fan` (ADR 0100): every owner computes the part its heads give and the parts are added up,
/// in the order of the owners, into the output of the layer. A request carries at most `MAX_BATCH_TOKENS` rows, so a chunk longer than that (the prompt) goes in as many requests, each
/// from the position the previous ones reached. Every owner is asked every time; an owner that fails, or answers another number of values, fails the step.
#[allow(dead_code)]
pub struct AttendFan<'env> {
    fan: Fan<'env, AttendJob, Result<Vec<f32>>>,
}
#[allow(dead_code)]
impl<'env> AttendFan<'env> {
    pub fn start_n<'scope>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        owners: usize,
        ask: AskAttend<'env>,
    ) -> Self {
        let work = move |lane: usize, (session, layer, start, tokens, input): AttendJob| {
            ask(lane, session, layer, start, tokens, &input)
        };
        Self {
            fan: Fan::start_n(scope, "mesh-attend-lane", owners, Arc::new(work)),
        }
    }
    /// The owners asked.
    pub fn owners(&self) -> usize {
        self.fan.lanes()
    }
    /// The attention output of `layer`, `tokens * width` values, from `tokens` normalized rows of `width` values in `input`, for a session whose layer holds `start` positions.
    pub fn rows(
        &self,
        width: usize,
        session: u64,
        layer: usize,
        start: usize,
        tokens: usize,
        input: &[f32],
    ) -> Result<Vec<f32>> {
        if width == 0 || tokens == 0 || input.len() != tokens * width {
            return Err("invalid attention request".into());
        }
        let mut out = Vec::with_capacity(tokens * width);
        let mut done = 0;
        while done < tokens {
            let count = (tokens - done).min(mesh_protocol::MAX_BATCH_TOKENS);
            out.extend(self.chunk(
                width,
                session,
                layer,
                start + done,
                count,
                &input[done * width..(done + count) * width],
            )?);
            done += count;
        }
        Ok(out)
    }
    fn chunk(
        &self,
        width: usize,
        session: u64,
        layer: usize,
        start: usize,
        tokens: usize,
        input: &[f32],
    ) -> Result<Vec<f32>> {
        let owners = self.fan.lanes();
        let shared = Arc::new(input.to_vec());
        for lane in 1..owners {
            self.fan
                .submit(lane, (session, layer, start, tokens, Arc::clone(&shared)))?;
        }
        let own = self.fan.run(0, (session, layer, start, tokens, shared));
        // Every answer is taken before any error is looked at, so that the next call never reads a stale one.
        let received: Vec<_> = (1..owners).map(|lane| self.fan.collect(lane)).collect();
        let mut sum = own?;
        if sum.len() != tokens * width {
            return Err("an attention shard returned another number of values".into());
        }
        for answer in received {
            let part = answer??;
            if part.len() != sum.len() {
                return Err("an attention shard returned another number of values".into());
            }
            for (total, value) in sum.iter_mut().zip(part) {
                *total += value;
            }
        }
        if sum.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite attention sum".into());
        }
        Ok(sum)
    }
}

/// What a shard computes for the head over several tokens: its `rows` logits for each of the `tokens` normalized
/// hidden rows laid out one after the other, for each token in order.
pub type ShardRowsTokens<'a> = &'a (dyn Fn(&[f32], usize, usize) -> Result<Vec<f32>> + Sync);

/// `sharded_logits` for several tokens (the active sessions of a batch): one hidden row per token in `last`, one
/// row of logits per token back. Each shard reads its rows once for all the tokens; every logit is one
/// independent dot product, so each row is bit-identical to `OutputHead::forward` of that token alone.
#[allow(dead_code)]
pub fn sharded_logits_rows(
    head: &OutputHead,
    last: &Tensor,
    shards: [ShardRowsTokens<'_>; 3],
    budget: usize,
) -> Result<Tensor> {
    let vocabulary = head.vocabulary_size();
    if vocabulary == 0 || !vocabulary.is_multiple_of(4) {
        return Err("the vocabulary does not split into four equal row ranges".into());
    }
    let (part, tokens) = (vocabulary / 4, last.rows());
    let normalized = head.normalize(last, budget)?;
    let input = normalized.data();
    // Each range as `[token][row]`, joined into whole rows afterwards.
    let mut ranges: Vec<Vec<f32>> = vec![Vec::new(); 4];
    std::thread::scope(|scope| -> Result<()> {
        let mut slots = ranges.iter_mut();
        let local = slots.next().ok_or("empty vocabulary")?;
        let jobs: Vec<_> = shards
            .into_iter()
            .zip(slots)
            .map(|(shard, out)| {
                scope.spawn(move || -> Result<()> {
                    let rows = shard(input, tokens, part)?;
                    if rows.len() != tokens * part {
                        return Err("a head shard returned another number of rows".into());
                    }
                    *out = rows;
                    Ok(())
                })
            })
            .collect();
        let own = head.forward_rows(&normalized, 0..part, budget);
        // Join every shard before looking at any error or panic.
        let joined: Vec<_> = jobs.into_iter().map(|job| job.join()).collect();
        *local = own?;
        for job in joined {
            job.map_err(|_| "head shard panicked")??;
        }
        Ok(())
    })?;
    let mut logits = vec![0_f32; tokens * vocabulary];
    for (i, range) in ranges.iter().enumerate() {
        for t in 0..tokens {
            logits[t * vocabulary + i * part..t * vocabulary + (i + 1) * part]
                .copy_from_slice(&range[t * part..(t + 1) * part]);
        }
    }
    Ok(Tensor::new(tokens, vocabulary, logits)?)
}

/// `sharded_logits_rows` over `shards.len() + 1` equal row ranges (ADR 0100): the session peer computes the first range from its own head while the shards compute theirs in parallel,
/// one thread each, for every one of the rows of `last`. Each logit is one independent dot product, so each row is bit-identical to `OutputHead::forward` of that row alone.
#[allow(dead_code)]
pub fn sharded_logits_rows_n(
    head: &OutputHead,
    last: &Tensor,
    shards: &[ShardRowsTokens<'_>],
    budget: usize,
) -> Result<Tensor> {
    let vocabulary = head.vocabulary_size();
    let owners = shards.len() + 1;
    if vocabulary == 0 || !vocabulary.is_multiple_of(owners) {
        return Err("the vocabulary does not split into equal row ranges".into());
    }
    let (part, tokens) = (vocabulary / owners, last.rows());
    let normalized = head.normalize(last, budget)?;
    let input = normalized.data();
    // Each range as `[token][row]`, joined into whole rows afterwards.
    let mut ranges: Vec<Vec<f32>> = vec![Vec::new(); owners];
    std::thread::scope(|scope| -> Result<()> {
        let mut slots = ranges.iter_mut();
        let local = slots.next().ok_or("empty vocabulary")?;
        let jobs: Vec<_> = shards
            .iter()
            .copied()
            .zip(slots)
            .map(|(shard, out)| {
                scope.spawn(move || -> Result<()> {
                    let rows = shard(input, tokens, part)?;
                    if rows.len() != tokens * part {
                        return Err("a head shard returned another number of rows".into());
                    }
                    *out = rows;
                    Ok(())
                })
            })
            .collect();
        let own = head.forward_rows(&normalized, 0..part, budget);
        // Join every shard before looking at any error or panic.
        let joined: Vec<_> = jobs.into_iter().map(|job| job.join()).collect();
        *local = own?;
        for job in joined {
            job.map_err(|_| "head shard panicked")??;
        }
        Ok(())
    })?;
    let mut logits = vec![0_f32; tokens * vocabulary];
    for (i, range) in ranges.iter().enumerate() {
        for t in 0..tokens {
            logits[t * vocabulary + i * part..t * vocabulary + (i + 1) * part]
                .copy_from_slice(&range[t * part..(t + 1) * part]);
        }
    }
    Ok(Tensor::new(tokens, vocabulary, logits)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_engine::{RmsNorm, bf16::Bf16Tensor};
    const ROWS: usize = 1032;
    fn words() -> Vec<u16> {
        (0..ROWS * 2048)
            .map(|i| (((i as u32).wrapping_mul(2654435761) >> 16) as u16 & 0x807f) | 0x3c00)
            .collect()
    }
    fn head() -> OutputHead {
        let all = Bf16Tensor::new(ROWS, 2048, words(), ROWS * 2048 * 2).unwrap();
        OutputHead::new_bf16(RmsNorm::new(vec![1.; 2048], 1e-5).unwrap(), all).unwrap()
    }
    /// A quarter held by another peer: its own tensor, built from the same words.
    fn quarter(index: usize) -> Bf16Tensor {
        let part = ROWS / 4;
        let rows = words()[index * part * 2048..(index + 1) * part * 2048].to_vec();
        Bf16Tensor::new(part, 2048, rows, part * 2048 * 2).unwrap()
    }
    fn hidden() -> Tensor {
        let values = (0..2048)
            .map(|i| ((i * 7 % 23) as f32 - 11.) / 5.)
            .collect();
        Tensor::new(1, 2048, values).unwrap()
    }
    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|x| x.to_bits()).collect()
    }
    #[test]
    fn four_quarters_join_to_the_logits_of_the_whole_head_and_failures_fail_the_step() {
        let head = head();
        let whole = head.forward(&hidden(), 1 << 22).unwrap();
        let shards = [quarter(1), quarter(2), quarter(3)];
        let serve = |index: usize| {
            let held = &shards[index];
            move |input: &[f32], rows: usize| -> Result<Vec<f32>> {
                assert_eq!(rows, ROWS / 4);
                Ok(held.project_threads(input, 1 << 22, mesh_engine::bf16::Bf16Kernel::Auto, 2)?)
            }
        };
        let (a, b, c) = (serve(0), serve(1), serve(2));
        let joined = sharded_logits(&head, &hidden(), [&a, &b, &c], 1 << 22).unwrap();
        assert_eq!((joined.rows(), joined.cols()), (1, ROWS));
        assert_eq!(bits(joined.data()), bits(whole.data()));
        // One shard fails: the whole step fails, and the other shards were still joined.
        let failing = |_: &[f32], _: usize| -> Result<Vec<f32>> { Err("owner unreachable".into()) };
        assert!(sharded_logits(&head, &hidden(), [&a, &failing, &c], 1 << 22).is_err());
        // A shard returns the wrong number of rows.
        let short = |_: &[f32], rows: usize| -> Result<Vec<f32>> { Ok(vec![0.; rows - 1]) };
        assert!(sharded_logits(&head, &hidden(), [&a, &b, &short], 1 << 22).is_err());
        // A vocabulary that does not split into four is refused before any shard is asked.
        let odd = {
            let rows = 1031;
            let all = Bf16Tensor::new(rows, 2048, words()[..rows * 2048].to_vec(), rows * 2048 * 2)
                .unwrap();
            OutputHead::new_bf16(RmsNorm::new(vec![1.; 2048], 1e-5).unwrap(), all).unwrap()
        };
        let never = |_: &[f32], _: usize| -> Result<Vec<f32>> { panic!("asked") };
        assert!(sharded_logits(&odd, &hidden(), [&never, &never, &never], 1 << 22).is_err());
    }

    #[test]
    fn four_owners_join_to_the_query_key_and_value_of_the_whole_matrices_and_failures_fail_the_step()
     {
        use mesh_engine::bf16::{Bf16Kernel, ResidentLayout};
        const ROWS: usize = 64;
        const COLS: usize = 2048;
        let words = |salt: u32| -> Vec<u16> {
            (0..ROWS * COLS)
                .map(|i| {
                    (((i as u32).wrapping_mul(2654435761).wrapping_add(salt * 97) >> 16) as u16
                        & 0x807f)
                        | 0x3c00
                })
                .collect()
        };
        let input: Vec<f32> = (0..COLS)
            .map(|i| ((i * 7 % 23) as f32 - 11.) / 5.)
            .collect();
        // Both layouts must give the bits of the whole matrix: the split form is a different order of reading, not of adding.
        for layout in [ResidentLayout::Plain, ResidentLayout::Split12] {
            let whole: Vec<Vec<f32>> = (1..=3)
                .map(|salt| {
                    Bf16Tensor::new_with_layout(ROWS, COLS, words(salt), ROWS * COLS * 2, layout)
                        .unwrap()
                        .project_tokens(&input, 1, ROWS * 4, Bf16Kernel::Auto, 2)
                        .unwrap()
                })
                .collect();
            let part = ROWS / 4;
            let stacks: Vec<Bf16Tensor> = (0..4)
                .map(|shard| {
                    let mut stacked = Vec::new();
                    for salt in 1..=3 {
                        stacked.extend_from_slice(
                            &words(salt)[shard * part * COLS..(shard + 1) * part * COLS],
                        );
                    }
                    Bf16Tensor::new_with_layout(
                        3 * part,
                        COLS,
                        stacked,
                        3 * part * COLS * 2,
                        layout,
                    )
                    .unwrap()
                })
                .collect();
            let serve = |index: usize| {
                let held = &stacks[index];
                move |input: &[f32], rows: usize| -> Result<Vec<f32>> {
                    assert_eq!(rows, 3 * part);
                    Ok(held.project_threads(input, 1 << 20, Bf16Kernel::Auto, 2)?)
                }
            };
            let (a, b, c, d) = (serve(0), serve(1), serve(2), serve(3));
            let joined = qkv_rows(ROWS, &input, [&a, &b, &c, &d]).unwrap();
            for (got, want) in joined.iter().zip(&whole) {
                assert_eq!(bits(got), bits(want), "{layout:?}");
            }
            // One owner fails: the whole step fails, and the other owners were still joined.
            let failing =
                |_: &[f32], _: usize| -> Result<Vec<f32>> { Err("owner unreachable".into()) };
            for position in 0..4 {
                let mut set: [ShardQkv<'_>; 4] = [&a, &b, &c, &d];
                set[position] = &failing;
                assert!(qkv_rows(ROWS, &input, set).is_err(), "owner {position}");
            }
            // An owner answers with another number of values.
            let short = |_: &[f32], rows: usize| -> Result<Vec<f32>> { Ok(vec![0.; rows - 1]) };
            for position in 0..4 {
                let mut set: [ShardQkv<'_>; 4] = [&a, &b, &c, &d];
                set[position] = &short;
                assert!(
                    qkv_rows(ROWS, &input, set).is_err(),
                    "short owner {position}"
                );
            }
        }
        // A width that does not split into four is refused before any owner is asked.
        let never = |_: &[f32], _: usize| -> Result<Vec<f32>> { panic!("asked") };
        assert!(qkv_rows(62, &[0.; 4], [&never, &never, &never, &never]).is_err());
    }

    #[test]
    fn the_fan_of_long_lived_threads_gives_what_the_call_with_new_threads_gives_and_survives_failures()
     {
        const WIDTH: usize = 32;
        const PART: usize = WIDTH / 4;
        // An owner's answer depends on its lane, the layer and the input, so a swapped lane or layer shows.
        let value = |lane: usize, layer: usize, input: &[f32], i: usize| {
            (lane * 1000 + layer * 100 + i) as f32 + input[i % input.len()] / 8.
        };
        let failing_lane = std::sync::atomic::AtomicUsize::new(usize::MAX);
        let short_lane = std::sync::atomic::AtomicUsize::new(usize::MAX);
        let ask = |lane: usize, layer: usize, input: &[f32]| -> Result<Vec<f32>> {
            if failing_lane.load(std::sync::atomic::Ordering::SeqCst) == lane {
                return Err("owner unreachable".into());
            }
            let rows = if short_lane.load(std::sync::atomic::Ordering::SeqCst) == lane {
                3 * PART - 1
            } else {
                3 * PART
            };
            Ok((0..rows).map(|i| value(lane, layer, input, i)).collect())
        };
        let by_lane = |lane: usize, layer: usize| {
            let ask = &ask;
            move |input: &[f32], _: usize| ask(lane, layer, input)
        };
        std::thread::scope(|scope| {
            let fan = QkvFan::start(scope, &ask);
            for layer in 0..16 {
                let input: Vec<f32> = (0..WIDTH).map(|i| (i + layer) as f32).collect();
                let spawned = qkv_rows(
                    WIDTH,
                    &input,
                    [
                        &by_lane(0, layer),
                        &by_lane(1, layer),
                        &by_lane(2, layer),
                        &by_lane(3, layer),
                    ],
                )
                .unwrap();
                let fanned = fan.rows(WIDTH, layer, &input).unwrap();
                for (a, b) in spawned.iter().zip(&fanned) {
                    assert_eq!(bits(a), bits(b), "layer {layer}");
                }
                // Row `r` of the query comes from owner `r / PART`.
                assert_eq!(fanned[0][3 * PART + 1], value(3, layer, &input, 1));
                assert_eq!(fanned[2][PART + 2], value(1, layer, &input, 2 * PART + 2));
            }
            // An owner fails, or answers with the wrong number of values: the step fails, and the next call is not
            // confused by the answers the other threads gave to the one that failed.
            for lane in 0..4 {
                failing_lane.store(lane, std::sync::atomic::Ordering::SeqCst);
                assert!(
                    fan.rows(WIDTH, 3, &[1.; WIDTH]).is_err(),
                    "lane {lane} fails"
                );
                failing_lane.store(usize::MAX, std::sync::atomic::Ordering::SeqCst);
                short_lane.store(lane, std::sync::atomic::Ordering::SeqCst);
                assert!(
                    fan.rows(WIDTH, 3, &[1.; WIDTH]).is_err(),
                    "lane {lane} is short"
                );
                short_lane.store(usize::MAX, std::sync::atomic::Ordering::SeqCst);
                let again = fan.rows(WIDTH, 7, &[2.; WIDTH]).unwrap();
                assert_eq!(again[1][lane * PART], value(lane, 7, &[2.; WIDTH], PART));
            }
            // A width that does not split into four is refused before any owner is asked.
            assert!(fan.rows(30, 0, &[0.; 30]).is_err());
        });
    }

    #[test]
    fn an_owner_may_advertise_its_quarter_and_the_previous_one_and_nothing_else() {
        let own = |shard: u32| (0..1024).filter(|id| id % 4 == shard).collect::<Vec<u32>>();
        let ring = |shard: u32| {
            (0..1024)
                .filter(|id| id % 4 == shard || (id + 1) % 4 == shard)
                .collect::<Vec<u32>>()
        };
        for shard in 0..4 {
            assert!(
                inventory_ok(shard, 4, &own(shard), &own(shard)),
                "no replicas"
            );
            assert!(
                inventory_ok(shard, 4, &own(shard), &ring(shard)),
                "with replicas"
            );
            // Missing one of its own, or holding the next quarter or the opposite one: refused.
            let mut missing = own(shard);
            missing.pop();
            assert!(!inventory_ok(shard, 4, &own(shard), &missing));
            let next = (0..1024)
                .filter(|id| id % 4 == shard || id % 4 == (shard + 1) % 4)
                .collect::<Vec<u32>>();
            let opposite = (0..1024)
                .filter(|id| id % 4 == shard || id % 4 == (shard + 2) % 4)
                .collect::<Vec<u32>>();
            assert!(!inventory_ok(shard, 4, &own(shard), &next));
            assert!(!inventory_ok(shard, 4, &own(shard), &opposite));
        }
    }

    #[test]
    fn several_tokens_join_to_the_logits_of_each_token_alone_and_failures_fail_the_step() {
        let head = head();
        let rows: Vec<f32> = (0..5)
            .flat_map(|t| {
                (0..2048).map(move |i| (((i * 7 + t * 13) % 23) as f32 - 11.) / (5. + t as f32))
            })
            .collect();
        let hidden = Tensor::new(5, 2048, rows).unwrap();
        let whole = head.forward(&hidden, 1 << 24).unwrap();
        let shards = [quarter(1), quarter(2), quarter(3)];
        let serve = |index: usize| {
            let held = &shards[index];
            move |input: &[f32], tokens: usize, rows: usize| -> Result<Vec<f32>> {
                assert_eq!((rows, input.len()), (ROWS / 4, tokens * 2048));
                Ok(held.project_tokens(
                    input,
                    tokens,
                    1 << 24,
                    mesh_engine::bf16::Bf16Kernel::Auto,
                    2,
                )?)
            }
        };
        let (a, b, c) = (serve(0), serve(1), serve(2));
        let joined = sharded_logits_rows(&head, &hidden, [&a, &b, &c], 1 << 24).unwrap();
        assert_eq!((joined.rows(), joined.cols()), (5, ROWS));
        assert_eq!(bits(joined.data()), bits(whole.data()));
        // One token behaves as the single-token path does.
        let first = Tensor::new(1, 2048, hidden.data()[..2048].to_vec()).unwrap();
        let alone = sharded_logits_rows(&head, &first, [&a, &b, &c], 1 << 24).unwrap();
        assert_eq!(bits(alone.data()), bits(&whole.data()[..ROWS]));
        let failing =
            |_: &[f32], _: usize, _: usize| -> Result<Vec<f32>> { Err("owner unreachable".into()) };
        assert!(sharded_logits_rows(&head, &hidden, [&a, &failing, &c], 1 << 24).is_err());
        let short = |_: &[f32], tokens: usize, rows: usize| -> Result<Vec<f32>> {
            Ok(vec![0.; tokens * rows - 1])
        };
        assert!(sharded_logits_rows(&head, &hidden, [&a, &b, &short], 1 << 24).is_err());
    }

    /// Eight owners (ADR 0083): the vocabulary in eight equal ranges, each owner's rows from the same words, joined to the whole head's logits.
    #[test]
    fn eight_owners_join_to_the_logits_of_the_whole_head_and_failures_fail_the_step() {
        let head = head();
        let whole = head.forward(&hidden(), 1 << 22).unwrap();
        let part = ROWS / 8;
        let shards: Vec<Bf16Tensor> = (1..8)
            .map(|index| {
                let rows = words()[index * part * 2048..(index + 1) * part * 2048].to_vec();
                Bf16Tensor::new(part, 2048, rows, part * 2048 * 2).unwrap()
            })
            .collect();
        let serve = |index: usize| {
            let held = &shards[index];
            move |input: &[f32], rows: usize| -> Result<Vec<f32>> {
                assert_eq!(rows, part);
                Ok(held.project_threads(input, 1 << 22, mesh_engine::bf16::Bf16Kernel::Auto, 2)?)
            }
        };
        let owners: Vec<_> = (0..7).map(serve).collect();
        let refs: Vec<ShardRows<'_>> = owners.iter().map(|f| f as ShardRows<'_>).collect();
        let joined = sharded_logits_n(&head, &hidden(), &refs, 1 << 22).unwrap();
        assert_eq!(bits(joined.data()), bits(whole.data()));
        // One shard fails or is short: the step fails.
        let failing = |_: &[f32], _: usize| -> Result<Vec<f32>> { Err("owner unreachable".into()) };
        let short = |_: &[f32], rows: usize| -> Result<Vec<f32>> { Ok(vec![0.; rows - 1]) };
        for position in 0..7 {
            let mut set = refs.clone();
            set[position] = &failing;
            assert!(sharded_logits_n(&head, &hidden(), &set, 1 << 22).is_err());
            set[position] = &short;
            assert!(sharded_logits_n(&head, &hidden(), &set, 1 << 22).is_err());
        }
        // A vocabulary that does not split in eight is refused before any shard is asked.
        let never = |_: &[f32], _: usize| -> Result<Vec<f32>> { panic!("asked") };
        let nevers: Vec<ShardRows<'_>> = (0..7).map(|_| &never as ShardRows<'_>).collect();
        let odd = {
            let rows = 1030;
            let all = Bf16Tensor::new(rows, 2048, words()[..rows * 2048].to_vec(), rows * 2048 * 2)
                .unwrap();
            OutputHead::new_bf16(RmsNorm::new(vec![1.; 2048], 1e-5).unwrap(), all).unwrap()
        };
        assert!(sharded_logits_n(&odd, &hidden(), &nevers, 1 << 22).is_err());
    }

    #[test]
    fn eight_owners_join_to_the_query_key_and_value_of_the_whole_matrices_and_the_fan_asks_all_eight()
     {
        use mesh_engine::bf16::Bf16Kernel;
        const ROWS: usize = 64;
        const COLS: usize = 2048;
        let words = |salt: u32| -> Vec<u16> {
            (0..ROWS * COLS)
                .map(|i| {
                    (((i as u32).wrapping_mul(2654435761).wrapping_add(salt * 97) >> 16) as u16
                        & 0x807f)
                        | 0x3c00
                })
                .collect()
        };
        let input: Vec<f32> = (0..COLS)
            .map(|i| ((i * 7 % 23) as f32 - 11.) / 5.)
            .collect();
        let whole: Vec<Vec<f32>> = (1..=3)
            .map(|salt| {
                Bf16Tensor::new(ROWS, COLS, words(salt), ROWS * COLS * 2)
                    .unwrap()
                    .project_tokens(&input, 1, ROWS * 4, Bf16Kernel::Auto, 2)
                    .unwrap()
            })
            .collect();
        let part = ROWS / 8;
        let stacks: Vec<Bf16Tensor> = (0..8)
            .map(|shard| {
                let mut stacked = Vec::new();
                for salt in 1..=3 {
                    stacked.extend_from_slice(
                        &words(salt)[shard * part * COLS..(shard + 1) * part * COLS],
                    );
                }
                Bf16Tensor::new(3 * part, COLS, stacked, 3 * part * COLS * 2).unwrap()
            })
            .collect();
        let serve = |index: usize| {
            let held = &stacks[index];
            move |input: &[f32], rows: usize| -> Result<Vec<f32>> {
                assert_eq!(rows, 3 * part);
                Ok(held.project_threads(input, 1 << 20, Bf16Kernel::Auto, 2)?)
            }
        };
        let owners: Vec<_> = (0..8).map(serve).collect();
        let refs: Vec<ShardQkv<'_>> = owners.iter().map(|f| f as ShardQkv<'_>).collect();
        let joined = qkv_rows_n(ROWS, &input, &refs).unwrap();
        for (got, want) in joined.iter().zip(&whole) {
            assert_eq!(bits(got), bits(want));
        }
        let failing = |_: &[f32], _: usize| -> Result<Vec<f32>> { Err("owner unreachable".into()) };
        for position in 0..8 {
            let mut set = refs.clone();
            set[position] = &failing;
            assert!(qkv_rows_n(ROWS, &input, &set).is_err(), "owner {position}");
        }
        // A width that does not split in eight is refused before any owner is asked.
        let never = |_: &[f32], _: usize| -> Result<Vec<f32>> { panic!("asked") };
        let nevers: Vec<ShardQkv<'_>> = (0..8).map(|_| &never as ShardQkv<'_>).collect();
        assert!(qkv_rows_n(60, &[0.; 4], &nevers).is_err());
        // The fan of eight lanes gives what the call with new threads gives, lane 3 of the query rows coming from owner 3.
        const WIDTH: usize = 32;
        const PART: usize = WIDTH / 8;
        let value = |lane: usize, layer: usize, input: &[f32], i: usize| {
            (lane * 1000 + layer * 100 + i) as f32 + input[i % input.len()] / 8.
        };
        let ask = |lane: usize, layer: usize, input: &[f32]| -> Result<Vec<f32>> {
            Ok((0..3 * PART)
                .map(|i| value(lane, layer, input, i))
                .collect())
        };
        std::thread::scope(|scope| {
            let fan = QkvFan::start_n(scope, 8, &ask);
            assert_eq!(fan.fan.lanes(), 8);
            let input: Vec<f32> = (0..WIDTH).map(|i| i as f32).collect();
            let by_lane = |lane: usize| {
                let ask = &ask;
                let input = &input;
                move |_: &[f32], _: usize| ask(lane, 5, input)
            };
            let lanes: Vec<_> = (0..8).map(by_lane).collect();
            let refs: Vec<ShardQkv<'_>> = lanes.iter().map(|f| f as ShardQkv<'_>).collect();
            let spawned = qkv_rows_n(WIDTH, &input, &refs).unwrap();
            let fanned = fan.rows(WIDTH, 5, &input).unwrap();
            for (a, b) in spawned.iter().zip(&fanned) {
                assert_eq!(bits(a), bits(b));
            }
            assert_eq!(fanned[0][7 * PART + 1], value(7, 5, &input, 1));
            assert_eq!(fanned[2][3 * PART + 2], value(3, 5, &input, 2 * PART + 2));
            assert!(fan.rows(30, 0, &[0.; 30]).is_err());
        });
    }

    #[test]
    fn an_owner_of_a_ring_of_eight_may_advertise_its_residue_and_the_previous_one_and_nothing_else()
    {
        let own = |shard: u32| (0..1024).filter(|id| id % 8 == shard).collect::<Vec<u32>>();
        let ring = |shard: u32| {
            (0..1024)
                .filter(|id| id % 8 == shard || (id + 1) % 8 == shard)
                .collect::<Vec<u32>>()
        };
        for shard in 0..8 {
            assert!(
                inventory_ok(shard, 8, &own(shard), &own(shard)),
                "no replicas"
            );
            assert!(
                inventory_ok(shard, 8, &own(shard), &ring(shard)),
                "with replicas"
            );
            let mut missing = own(shard);
            missing.pop();
            assert!(!inventory_ok(shard, 8, &own(shard), &missing));
            let next = (0..1024)
                .filter(|id| id % 8 == shard || id % 8 == (shard + 1) % 8)
                .collect::<Vec<u32>>();
            let opposite = (0..1024)
                .filter(|id| id % 8 == shard || id % 8 == (shard + 4) % 8)
                .collect::<Vec<u32>>();
            assert!(!inventory_ok(shard, 8, &own(shard), &next));
            assert!(!inventory_ok(shard, 8, &own(shard), &opposite));
            // The inventory of a ring of four is not that of a ring of eight.
            assert!(!inventory_ok(
                shard,
                8,
                &own(shard),
                &(0..1024)
                    .filter(|id| id % 4 == shard % 4)
                    .collect::<Vec<u32>>()
            ));
        }
    }

    /// The attention by heads (ADR 0100) asked from sixteen owners: the parts add up in the order of the owners, a chunk longer than a request is asked in several from the
    /// position the previous reached, an owner that fails or answers short fails the step, and the fan is ready for the next call.
    #[test]
    fn the_attention_parts_of_sixteen_owners_add_up_in_order_chunk_by_chunk_and_a_failing_owner_fails_the_step()
     {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        const WIDTH: usize = 8;
        const OWNERS: usize = 16;
        let fail_on = AtomicUsize::new(usize::MAX);
        let short_on = AtomicUsize::new(usize::MAX);
        let asked: Mutex<Vec<(usize, u64, usize, usize, usize)>> = Mutex::new(Vec::new());
        // Owner `lane` gives `(lane + 1)` times the input, so the sum is the input times 136, and a sum in another order would round differently only if the values were not exact.
        let ask = |lane: usize,
                   session: u64,
                   layer: usize,
                   start: usize,
                   tokens: usize,
                   input: &[f32]|
         -> Result<Vec<f32>> {
            asked
                .lock()
                .unwrap()
                .push((lane, session, layer, start, tokens));
            if fail_on.load(Ordering::SeqCst) == lane {
                return Err("owner unreachable".into());
            }
            let count = if short_on.load(Ordering::SeqCst) == lane {
                tokens * WIDTH - 1
            } else {
                tokens * WIDTH
            };
            Ok(input[..count]
                .iter()
                .map(|x| x * (lane + 1) as f32)
                .collect())
        };
        std::thread::scope(|scope| {
            let fan = AttendFan::start_n(scope, OWNERS, &ask);
            assert_eq!(fan.owners(), OWNERS);
            // Three tokens: one request to each owner, from the position given.
            let input: Vec<f32> = (0..3 * WIDTH).map(|i| (i % 7) as f32).collect();
            let sum: f32 = (1..=OWNERS).sum::<usize>() as f32;
            let want: Vec<f32> = input.iter().map(|x| x * sum).collect();
            let got = fan.rows(WIDTH, 77, 5, 9, 3, &input).unwrap();
            assert_eq!(bits(&got), bits(&want));
            {
                let mut asked = asked.lock().unwrap();
                assert_eq!(asked.len(), OWNERS);
                assert!(asked.iter().all(|a| (a.1, a.2, a.3, a.4) == (77, 5, 9, 3)));
                asked.sort();
                assert_eq!(
                    asked.iter().map(|a| a.0).collect::<Vec<_>>(),
                    (0..OWNERS).collect::<Vec<_>>()
                );
                asked.clear();
            }
            // Twenty tokens (a prompt): a request of 16 from position 0 and one of 4 from position 16, every owner asked both times.
            let long: Vec<f32> = (0..20 * WIDTH).map(|i| (i % 5) as f32).collect();
            let want_long: Vec<f32> = long.iter().map(|x| x * sum).collect();
            let got = fan.rows(WIDTH, 77, 0, 0, 20, &long).unwrap();
            assert_eq!(bits(&got), bits(&want_long));
            {
                let asked = asked.lock().unwrap();
                assert_eq!(asked.len(), 2 * OWNERS);
                let mut shapes: Vec<(usize, usize)> = asked.iter().map(|a| (a.3, a.4)).collect();
                shapes.sort();
                shapes.dedup();
                assert_eq!(shapes, [(0, 16), (16, 4)]);
            }
            for lane in [0, 7, 15] {
                fail_on.store(lane, Ordering::SeqCst);
                assert!(fan.rows(WIDTH, 77, 5, 9, 3, &input).is_err(), "lane {lane}");
            }
            fail_on.store(usize::MAX, Ordering::SeqCst);
            for lane in [0, 9] {
                short_on.store(lane, Ordering::SeqCst);
                assert!(
                    fan.rows(WIDTH, 77, 5, 9, 3, &input).is_err(),
                    "short lane {lane}"
                );
            }
            short_on.store(usize::MAX, Ordering::SeqCst);
            // After the failures the fan answers the next call as it did the first.
            assert_eq!(
                bits(&fan.rows(WIDTH, 77, 5, 9, 3, &input).unwrap()),
                bits(&want)
            );
            // A request that does not fit its rows is refused before anything is asked.
            asked.lock().unwrap().clear();
            assert!(fan.rows(WIDTH, 77, 5, 9, 3, &input[..WIDTH]).is_err());
            assert!(fan.rows(WIDTH, 77, 5, 9, 0, &[]).is_err());
            assert!(asked.lock().unwrap().is_empty());
        });
    }

    /// The head for several rows (ADR 0100) over sixteen ranges joins into the logits of each row alone, bit for bit.
    #[test]
    fn the_logits_of_several_rows_over_sixteen_owners_equal_those_of_each_row_alone() {
        const VOCABULARY: usize = 64;
        const COLS: usize = 96;
        let words: Vec<u16> = (0..VOCABULARY * COLS)
            .map(|i| (((i as u32).wrapping_mul(2654435761) >> 16) as u16 & 0x807f) | 0x3c00)
            .collect();
        let all = Bf16Tensor::new(VOCABULARY, COLS, words.clone(), VOCABULARY * COLS * 2).unwrap();
        let head = OutputHead::new_bf16(RmsNorm::new(vec![1.; COLS], 1e-5).unwrap(), all).unwrap();
        let rows = |n: usize| {
            Tensor::new(
                n,
                COLS,
                (0..n * COLS)
                    .map(|i| ((i * 7 % 23) as f32 - 11.) / 5.)
                    .collect(),
            )
            .unwrap()
        };
        let part = VOCABULARY / 16;
        let ranges: Vec<Bf16Tensor> = (0..16)
            .map(|i| {
                Bf16Tensor::new(
                    part,
                    COLS,
                    words[i * part * COLS..(i + 1) * part * COLS].to_vec(),
                    part * COLS * 2,
                )
                .unwrap()
            })
            .collect();
        for n in [1usize, 2, 5, 16] {
            let hidden = rows(n);
            let normalized = head.normalize(&hidden, 1 << 22).unwrap();
            let serve = |index: usize| {
                let held = &ranges[index];
                let normalized = normalized.clone();
                move |input: &[f32], tokens: usize, wanted: usize| -> Result<Vec<f32>> {
                    assert_eq!(wanted, part);
                    assert_eq!(input.len(), tokens * COLS);
                    let mut out = Vec::new();
                    for t in 0..tokens {
                        out.extend(held.project_threads(
                            &normalized.data()[t * COLS..(t + 1) * COLS],
                            1 << 22,
                            mesh_engine::bf16::Bf16Kernel::Auto,
                            1,
                        )?);
                    }
                    Ok(out)
                }
            };
            let each: Vec<_> = (1..16).map(serve).collect();
            let refs: Vec<ShardRowsTokens<'_>> =
                each.iter().map(|f| f as ShardRowsTokens<'_>).collect();
            let joined = sharded_logits_rows_n(&head, &hidden, &refs, 1 << 22).unwrap();
            assert_eq!((joined.rows(), joined.cols()), (n, VOCABULARY));
            for t in 0..n {
                let alone = head
                    .forward(
                        &Tensor::new(1, COLS, hidden.data()[t * COLS..(t + 1) * COLS].to_vec())
                            .unwrap(),
                        1 << 22,
                    )
                    .unwrap();
                assert_eq!(
                    bits(&joined.data()[t * VOCABULARY..(t + 1) * VOCABULARY]),
                    bits(alone.data()),
                    "{n} rows, row {t}"
                );
            }
        }
    }

    /// The output projection (ADR 0086) asked from the first 8 owners of a ring: the answers join in the order of the owners, an owner
    /// that fails or answers short fails the step, and the fan is ready for the next call.
    #[test]
    fn the_output_rows_asked_from_eight_owners_join_in_order_and_a_failing_owner_fails_the_step() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        const WIDTH: usize = 32;
        let fail_on = AtomicUsize::new(usize::MAX);
        let short_on = AtomicUsize::new(usize::MAX);
        let ask = |lane: usize, layer: usize, input: &[f32]| -> Result<Vec<f32>> {
            if fail_on.load(Ordering::SeqCst) == lane {
                return Err("owner unreachable".into());
            }
            let part = WIDTH / 8;
            let count = if short_on.load(Ordering::SeqCst) == lane {
                part - 1
            } else {
                part
            };
            Ok((0..count)
                .map(|j| (lane * 1000 + layer * 100 + j) as f32 + input[j] / 8.)
                .collect())
        };
        std::thread::scope(|scope| {
            let fan = OutFan::start_n(scope, 8, &ask);
            let input: Vec<f32> = (0..WIDTH).map(|i| i as f32).collect();
            let want: Vec<f32> = (0..8)
                .flat_map(|lane| (0..WIDTH / 8).map(move |j| (lane * 1000 + 500 + j) as f32))
                .enumerate()
                .map(|(i, v)| v + input[i % (WIDTH / 8)] / 8.)
                .collect();
            let joined = fan.rows(WIDTH, 5, &input).unwrap();
            assert_eq!(bits(&joined), bits(&want));
            for lane in [0, 3, 7] {
                fail_on.store(lane, Ordering::SeqCst);
                assert!(fan.rows(WIDTH, 5, &input).is_err(), "lane {lane}");
            }
            fail_on.store(usize::MAX, Ordering::SeqCst);
            for lane in [0, 5] {
                short_on.store(lane, Ordering::SeqCst);
                assert!(fan.rows(WIDTH, 5, &input).is_err(), "short lane {lane}");
            }
            short_on.store(usize::MAX, Ordering::SeqCst);
            // After the failures the fan answers the next call as it did the first.
            assert_eq!(bits(&fan.rows(WIDTH, 5, &input).unwrap()), bits(&want));
            // A width that does not split in eight is refused before any owner is asked.
            assert!(fan.rows(30, 0, &[0.; 30]).is_err());
        });
    }

    /// Sixteen owners (ADR 0084): the vocabulary and the query, key and value rows in sixteen equal ranges join to the whole matrices, bit for bit,
    /// a failing owner fails the step, and the fan of sixteen lanes gives what the call with new threads gives.
    #[test]
    fn sixteen_owners_join_to_the_logits_and_to_the_query_key_and_value_of_the_whole_matrices() {
        use mesh_engine::bf16::Bf16Kernel;
        // 1088 head rows in sixteen ranges of 68 (the real 50,304 rows in sixteen of 3,144).
        const HEAD_ROWS: usize = 1088;
        let all: Vec<u16> = (0..HEAD_ROWS * 2048)
            .map(|i| (((i as u32).wrapping_mul(2654435761) >> 16) as u16 & 0x807f) | 0x3c00)
            .collect();
        let head = OutputHead::new_bf16(
            RmsNorm::new(vec![1.; 2048], 1e-5).unwrap(),
            Bf16Tensor::new(HEAD_ROWS, 2048, all.clone(), HEAD_ROWS * 2048 * 2).unwrap(),
        )
        .unwrap();
        let whole_logits = head.forward(&hidden(), 1 << 22).unwrap();
        let head_part = HEAD_ROWS / 16;
        let shards: Vec<Bf16Tensor> = (1..16)
            .map(|index| {
                let rows = all[index * head_part * 2048..(index + 1) * head_part * 2048].to_vec();
                Bf16Tensor::new(head_part, 2048, rows, head_part * 2048 * 2).unwrap()
            })
            .collect();
        let serve_head = |index: usize| {
            let held = &shards[index];
            move |input: &[f32], rows: usize| -> Result<Vec<f32>> {
                assert_eq!(rows, head_part);
                Ok(held.project_threads(input, 1 << 22, Bf16Kernel::Auto, 2)?)
            }
        };
        let head_owners: Vec<_> = (0..15).map(serve_head).collect();
        let head_refs: Vec<ShardRows<'_>> =
            head_owners.iter().map(|f| f as ShardRows<'_>).collect();
        let joined_logits = sharded_logits_n(&head, &hidden(), &head_refs, 1 << 22).unwrap();
        assert_eq!(bits(joined_logits.data()), bits(whole_logits.data()));
        let failing = |_: &[f32], _: usize| -> Result<Vec<f32>> { Err("owner unreachable".into()) };
        for position in 0..15 {
            let mut set = head_refs.clone();
            set[position] = &failing;
            assert!(sharded_logits_n(&head, &hidden(), &set, 1 << 22).is_err());
        }
        // The query, key and value rows: 64 rows in sixteen ranges of four.
        const ROWS: usize = 64;
        const COLS: usize = 2048;
        let words = |salt: u32| -> Vec<u16> {
            (0..ROWS * COLS)
                .map(|i| {
                    (((i as u32).wrapping_mul(2654435761).wrapping_add(salt * 97) >> 16) as u16
                        & 0x807f)
                        | 0x3c00
                })
                .collect()
        };
        let input: Vec<f32> = (0..COLS)
            .map(|i| ((i * 7 % 23) as f32 - 11.) / 5.)
            .collect();
        let whole: Vec<Vec<f32>> = (1..=3)
            .map(|salt| {
                Bf16Tensor::new(ROWS, COLS, words(salt), ROWS * COLS * 2)
                    .unwrap()
                    .project_tokens(&input, 1, ROWS * 4, Bf16Kernel::Auto, 2)
                    .unwrap()
            })
            .collect();
        let part = ROWS / 16;
        let stacks: Vec<Bf16Tensor> = (0..16)
            .map(|shard| {
                let mut stacked = Vec::new();
                for salt in 1..=3 {
                    stacked.extend_from_slice(
                        &words(salt)[shard * part * COLS..(shard + 1) * part * COLS],
                    );
                }
                Bf16Tensor::new(3 * part, COLS, stacked, 3 * part * COLS * 2).unwrap()
            })
            .collect();
        let serve = |index: usize| {
            let held = &stacks[index];
            move |input: &[f32], rows: usize| -> Result<Vec<f32>> {
                assert_eq!(rows, 3 * part);
                Ok(held.project_threads(input, 1 << 20, Bf16Kernel::Auto, 2)?)
            }
        };
        let owners: Vec<_> = (0..16).map(serve).collect();
        let refs: Vec<ShardQkv<'_>> = owners.iter().map(|f| f as ShardQkv<'_>).collect();
        let joined = qkv_rows_n(ROWS, &input, &refs).unwrap();
        for (got, want) in joined.iter().zip(&whole) {
            assert_eq!(bits(got), bits(want));
        }
        for position in 0..16 {
            let mut set = refs.clone();
            set[position] = &failing;
            assert!(qkv_rows_n(ROWS, &input, &set).is_err(), "owner {position}");
        }
        // A width that does not split in sixteen is refused before any owner is asked.
        let never = |_: &[f32], _: usize| -> Result<Vec<f32>> { panic!("asked") };
        let nevers: Vec<ShardQkv<'_>> = (0..16).map(|_| &never as ShardQkv<'_>).collect();
        assert!(qkv_rows_n(56, &[0.; 4], &nevers).is_err());
        // The fan of sixteen lanes gives what the call with new threads gives, lane 11 of the query rows coming from owner 11.
        const WIDTH: usize = 32;
        const FAN_PART: usize = WIDTH / 16;
        let value = |lane: usize, layer: usize, input: &[f32], i: usize| {
            (lane * 1000 + layer * 100 + i) as f32 + input[i % input.len()] / 8.
        };
        let ask = |lane: usize, layer: usize, input: &[f32]| -> Result<Vec<f32>> {
            Ok((0..3 * FAN_PART)
                .map(|i| value(lane, layer, input, i))
                .collect())
        };
        std::thread::scope(|scope| {
            let fan = QkvFan::start_n(scope, 16, &ask);
            assert_eq!(fan.fan.lanes(), 16);
            let input: Vec<f32> = (0..WIDTH).map(|i| i as f32).collect();
            let by_lane = |lane: usize| {
                let ask = &ask;
                let input = &input;
                move |_: &[f32], _: usize| ask(lane, 5, input)
            };
            let lanes: Vec<_> = (0..16).map(by_lane).collect();
            let refs: Vec<ShardQkv<'_>> = lanes.iter().map(|f| f as ShardQkv<'_>).collect();
            let spawned = qkv_rows_n(WIDTH, &input, &refs).unwrap();
            let fanned = fan.rows(WIDTH, 5, &input).unwrap();
            for (a, b) in spawned.iter().zip(&fanned) {
                assert_eq!(bits(a), bits(b));
            }
            assert_eq!(fanned[0][11 * FAN_PART + 1], value(11, 5, &input, 1));
            assert_eq!(
                fanned[2][3 * FAN_PART + 1],
                value(3, 5, &input, 2 * FAN_PART + 1)
            );
            assert!(fan.rows(30, 0, &[0.; 30]).is_err());
        });
    }

    /// The prompt (ADR 0089): five tokens asked together from eight owners that each hold their rows of the three matrices stacked give,
    /// joined token by token, the bits of the whole matrices over the same five tokens, and the same bits as five single-token steps.
    #[test]
    fn eight_owners_join_the_prompt_rows_to_the_whole_matrices_over_several_tokens_bit_for_bit() {
        use mesh_engine::bf16::Bf16Kernel;
        const ROWS: usize = 64;
        const COLS: usize = 2048;
        const TOKENS: usize = 5;
        let words = |salt: u32| -> Vec<u16> {
            (0..ROWS * COLS)
                .map(|i| {
                    (((i as u32).wrapping_mul(2654435761).wrapping_add(salt * 97) >> 16) as u16
                        & 0x807f)
                        | 0x3c00
                })
                .collect()
        };
        let input: Vec<f32> = (0..TOKENS * COLS)
            .map(|i| ((i * 7 % 23) as f32 - 11. + (i / COLS) as f32) / 5.)
            .collect();
        let matrices: Vec<Bf16Tensor> = (1..=3)
            .map(|salt| Bf16Tensor::new(ROWS, COLS, words(salt), ROWS * COLS * 2).unwrap())
            .collect();
        let whole: Vec<Vec<f32>> = matrices
            .iter()
            .map(|m| {
                m.project_tokens(&input, TOKENS, TOKENS * ROWS * 4, Bf16Kernel::Auto, 2)
                    .unwrap()
            })
            .collect();
        let part = ROWS / 8;
        let stacks: Vec<Bf16Tensor> = (0..8)
            .map(|shard| {
                let mut stacked = Vec::new();
                for salt in 1..=3 {
                    stacked.extend_from_slice(
                        &words(salt)[shard * part * COLS..(shard + 1) * part * COLS],
                    );
                }
                Bf16Tensor::new(3 * part, COLS, stacked, 3 * part * COLS * 2).unwrap()
            })
            .collect();
        let ask = |lane: usize, _layer: usize, tokens: usize, rows: &[f32]| -> Result<Vec<f32>> {
            Ok(stacks[lane].project_tokens(
                rows,
                tokens,
                tokens * 3 * part * 4,
                Bf16Kernel::Auto,
                2,
            )?)
        };
        std::thread::scope(|scope| {
            let fan = QkvTokensFan::start_n(scope, 8, &ask);
            let joined = fan.rows(ROWS, 0, TOKENS, &input).unwrap();
            for (got, want) in joined.iter().zip(&whole) {
                assert_eq!(bits(got), bits(want));
            }
            // Token by token, the single-token request gives the same bits as the token's share of the chunk.
            for token in 0..TOKENS {
                let one = fan
                    .rows(ROWS, 0, 1, &input[token * COLS..(token + 1) * COLS])
                    .unwrap();
                for (got, want) in one.iter().zip(&joined) {
                    assert_eq!(bits(got), bits(&want[token * ROWS..(token + 1) * ROWS]));
                }
            }
        });
    }

    /// The prompt's rows from all sixteen owners (ADR 0090), up to the sixteen tokens of one request.
    #[test]
    fn the_prompt_rows_of_sixteen_owners_join_token_by_token_in_the_order_of_the_owners() {
        const OWNERS: usize = 16;
        const WIDTH: usize = 64;
        const PART: usize = WIDTH / OWNERS;
        let cell = |layer: usize, matrix: usize, row: usize, token: usize| {
            (layer * 100_000 + matrix * 10_000 + row * 100 + token) as f32
        };
        let ask = |lane: usize, layer: usize, tokens: usize, input: &[f32]| -> Result<Vec<f32>> {
            assert_eq!(input.len(), tokens * 4);
            let mut out = Vec::new();
            for token in 0..tokens {
                for matrix in 0..3 {
                    out.extend((0..PART).map(|r| cell(layer, matrix, lane * PART + r, token)));
                }
            }
            Ok(out)
        };
        std::thread::scope(|scope| {
            let fan = QkvTokensFan::start_n(scope, OWNERS, &ask);
            for tokens in [2, 5, 16] {
                let input = vec![0.25_f32; tokens * 4];
                let joined = fan.rows(WIDTH, 11, tokens, &input).unwrap();
                for (matrix, got) in joined.iter().enumerate() {
                    assert_eq!(got.len(), tokens * WIDTH);
                    for token in 0..tokens {
                        for row in 0..WIDTH {
                            assert_eq!(got[token * WIDTH + row], cell(11, matrix, row, token));
                        }
                    }
                }
            }
            // 64 rows do not split among fifteen, and the fan of sixteen refuses a width of fifty.
            assert!(fan.rows(50, 0, 2, &[0.; 8]).is_err());
        });
    }

    #[test]
    fn the_prompt_rows_of_eight_owners_join_token_by_token_into_what_one_projection_gives() {
        const OWNERS: usize = 8;
        const WIDTH: usize = 32;
        const PART: usize = WIDTH / OWNERS;
        const TOKENS: usize = 5;
        // The value of a row of one of the three matrices for one token: what the whole projection would give.
        let cell = |layer: usize, matrix: usize, row: usize, token: usize| {
            (layer * 100_000 + matrix * 10_000 + row * 100 + token) as f32
        };
        let ask = |lane: usize, layer: usize, tokens: usize, input: &[f32]| -> Result<Vec<f32>> {
            assert_eq!(input.len(), tokens * 4);
            let mut out = Vec::new();
            for token in 0..tokens {
                for matrix in 0..3 {
                    out.extend((0..PART).map(|r| cell(layer, matrix, lane * PART + r, token)));
                }
            }
            Ok(out)
        };
        std::thread::scope(|scope| {
            let fan = QkvTokensFan::start_n(scope, OWNERS, &ask);
            let input = vec![0.5_f32; TOKENS * 4];
            for layer in [0, 3, 15] {
                let joined = fan.rows(WIDTH, layer, TOKENS, &input).unwrap();
                for (matrix, got) in joined.iter().enumerate() {
                    assert_eq!(got.len(), TOKENS * WIDTH);
                    for token in 0..TOKENS {
                        for row in 0..WIDTH {
                            assert_eq!(
                                got[token * WIDTH + row],
                                cell(layer, matrix, row, token),
                                "layer {layer} matrix {matrix} token {token} row {row}"
                            );
                        }
                    }
                }
            }
            // A width that does not split among the owners, or no token, is refused before any owner is asked.
            assert!(fan.rows(30, 0, TOKENS, &input).is_err());
            assert!(fan.rows(WIDTH, 0, 0, &[]).is_err());
            // The fan is ready for the next layer after a call that returned an error.
            assert!(fan.rows(WIDTH, 1, TOKENS, &input).is_ok());
        });
        // An owner that fails, or answers another number of values, fails the layer, whichever owner it is, and the next call still works.
        for broken in 0..OWNERS {
            let flaky = std::sync::atomic::AtomicBool::new(true);
            let ask_broken =
                |lane: usize, layer: usize, tokens: usize, input: &[f32]| -> Result<Vec<f32>> {
                    if lane == broken && flaky.load(std::sync::atomic::Ordering::SeqCst) {
                        return Err("owner gone".into());
                    }
                    ask(lane, layer, tokens, input)
                };
            let ask_short =
                |lane: usize, layer: usize, tokens: usize, input: &[f32]| -> Result<Vec<f32>> {
                    let mut out = ask(lane, layer, tokens, input)?;
                    if lane == broken {
                        out.pop();
                    }
                    Ok(out)
                };
            std::thread::scope(|scope| {
                let fan = QkvTokensFan::start_n(scope, OWNERS, &ask_broken);
                let input = vec![0.5_f32; TOKENS * 4];
                assert!(
                    fan.rows(WIDTH, 2, TOKENS, &input).is_err(),
                    "owner {broken}"
                );
                flaky.store(false, std::sync::atomic::Ordering::SeqCst);
                assert!(fan.rows(WIDTH, 2, TOKENS, &input).is_ok(), "owner {broken}");
                let fan = QkvTokensFan::start_n(scope, OWNERS, &ask_short);
                assert!(
                    fan.rows(WIDTH, 2, TOKENS, &input).is_err(),
                    "owner {broken}"
                );
            });
        }
    }

    #[test]
    fn an_owner_of_a_ring_of_sixteen_may_advertise_its_residue_and_the_previous_one_and_nothing_else()
     {
        let own = |shard: u32| {
            (0..1024)
                .filter(|id| id % 16 == shard)
                .collect::<Vec<u32>>()
        };
        let ring = |shard: u32| {
            (0..1024)
                .filter(|id| id % 16 == shard || (id + 1) % 16 == shard)
                .collect::<Vec<u32>>()
        };
        for shard in 0..16 {
            assert!(inventory_ok(shard, 16, &own(shard), &own(shard)));
            assert!(inventory_ok(shard, 16, &own(shard), &ring(shard)));
            let mut missing = own(shard);
            missing.pop();
            assert!(!inventory_ok(shard, 16, &own(shard), &missing));
            let next = (0..1024)
                .filter(|id| id % 16 == shard || id % 16 == (shard + 1) % 16)
                .collect::<Vec<u32>>();
            assert!(!inventory_ok(shard, 16, &own(shard), &next));
            // The inventory of a ring of eight is not that of a ring of sixteen.
            assert!(!inventory_ok(
                shard,
                16,
                &own(shard),
                &(0..1024)
                    .filter(|id| id % 8 == shard % 8)
                    .collect::<Vec<u32>>()
            ));
        }
    }
    /// Grouped attention (Qwen3-30B-A3B in small): a query of 16 rows and a key and a value of 4, among 2 and 4 owners. Each owner answers its range
    /// of the query, then of the key, then of the value; the joined vectors are the whole rows, in order, for the thread-per-call, the fan and
    /// the prompt's fan alike.
    #[test]
    fn grouped_attention_rows_of_unequal_width_join_into_the_whole_vectors() {
        const QUERY: usize = 16;
        const KEY: usize = 4;
        // The value of row `row` of matrix `which` (0 query, 1 key, 2 value) for a token that starts with `seed`.
        let value = |which: usize, row: usize, seed: f32| (which * 1000 + row) as f32 + seed / 8.;
        let answer = |owners: usize, lane: usize, seed: f32| -> Vec<f32> {
            let (q, k) = (QUERY / owners, KEY / owners);
            let mut out: Vec<f32> = (lane * q..(lane + 1) * q)
                .map(|r| value(0, r, seed))
                .collect();
            out.extend((lane * k..(lane + 1) * k).map(|r| value(1, r, seed)));
            out.extend((lane * k..(lane + 1) * k).map(|r| value(2, r, seed)));
            out
        };
        for owners in [1, 2, 4] {
            let whole = |which: usize, seed: f32| -> Vec<f32> {
                let rows = if which == 0 { QUERY } else { KEY };
                (0..rows).map(|r| value(which, r, seed)).collect()
            };
            let input = [3.0_f32; 4];
            let shards: Vec<Box<dyn Fn(&[f32], usize) -> Result<Vec<f32>> + Sync>> = (0..owners)
                .map(|lane| {
                    Box::new(move |input: &[f32], count: usize| -> Result<Vec<f32>> {
                        let (q, k) = (QUERY / owners, KEY / owners);
                        assert_eq!(count, q + 2 * k, "the owner is asked for its three ranges");
                        Ok(answer(owners, lane, input[0]))
                    }) as Box<dyn Fn(&[f32], usize) -> Result<Vec<f32>> + Sync>
                })
                .collect();
            let refs: Vec<ShardQkv<'_>> =
                shards.iter().map(|f| f.as_ref() as ShardQkv<'_>).collect();
            let joined = qkv_rows_split((QUERY, KEY), &input, &refs).unwrap();
            assert_eq!(joined, [whole(0, 3.), whole(1, 3.), whole(2, 3.)]);
            // Ranges that do not divide, or a key wider than the query's share, are refused; one owner that answers short fails the step.
            if owners > 1 {
                assert!(qkv_rows_split((QUERY, 3), &input, &refs).is_err());
                assert!(qkv_rows_split((QUERY + 1, KEY), &input, &refs).is_err());
                let short: ShardQkv<'_> = &|_: &[f32], _: usize| Ok(vec![0.; 1]);
                let mut broken = refs.clone();
                broken[owners - 1] = short;
                assert!(qkv_rows_split((QUERY, KEY), &input, &broken).is_err());
            }
            // The fans: one decode token, and a prompt of three tokens (each owner answers token after token).
            let ask = |lane: usize, layer: usize, input: &[f32]| -> Result<Vec<f32>> {
                Ok(answer(owners, lane, input[0] + layer as f32))
            };
            let ask_tokens =
                |lane: usize, layer: usize, tokens: usize, input: &[f32]| -> Result<Vec<f32>> {
                    Ok((0..tokens)
                        .flat_map(|t| answer(owners, lane, input[t * 4] + layer as f32))
                        .collect())
                };
            std::thread::scope(|scope| {
                let fan = QkvFan::start_n(scope, owners, &ask);
                let joined = fan.rows_split((QUERY, KEY), 5, &input).unwrap();
                assert_eq!(joined, [whole(0, 8.), whole(1, 8.), whole(2, 8.)]);
                if owners > 1 {
                    assert!(fan.rows_split((QUERY, 3), 5, &input).is_err());
                }
                let again = fan.rows_split((QUERY, KEY), 6, &input).unwrap();
                assert_eq!(again[1], whole(1, 9.));
                let prompt = QkvTokensFan::start_n(scope, owners, &ask_tokens);
                let tokens: Vec<f32> = [1.0_f32, 2., 3.]
                    .iter()
                    .flat_map(|&t| [t, 0., 0., 0.])
                    .collect();
                let joined = prompt.rows_split((QUERY, KEY), 2, 3, &tokens).unwrap();
                for (which, rows) in [QUERY, KEY, KEY].into_iter().enumerate() {
                    let want: Vec<f32> = [1.0_f32, 2., 3.]
                        .iter()
                        .flat_map(|&t| whole(which, t + 2.))
                        .collect();
                    assert_eq!(joined[which].len(), 3 * rows);
                    assert_eq!(joined[which], want, "matrix {which}");
                }
            });
        }
    }
}

impl Drop for Lane<'_> {
    fn drop(&mut self) {
        let _ = self.disconnect();
    }
}
