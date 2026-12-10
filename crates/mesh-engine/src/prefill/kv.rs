//! A session borrows one immutable layer; cached state cannot be rebound.
use super::*;

/// The K/V rows that an attention step over several sessions produced and has not committed: row `i` belongs to
/// session `i` of that step.
pub struct PendingKv {
    keys: Tensor,
    values: Tensor,
}
impl PendingKv {
    pub fn rows(&self) -> usize {
        self.keys.rows
    }
}

/// Where the query, key and value rows of a one-token step come from when the caller holds the rows of the three matrices
/// elsewhere (ADR 0075): the layer-normalized input row in, the three rows (before the query and key norms and the rotary
/// embedding) out. Every row must be bit-identical to the one the layer's own projection gives.
pub type QkvRows<'a> = dyn Fn(&[f32]) -> Result<[Vec<f32>; 3]> + 'a;

/// `QkvRows` for a chunk of several tokens, the prompt (ADR 0089): the layer-normalized input rows of the chunk laid out one
/// after the other and their number in, the three matrices' rows for every token out, token after token (`tokens * width` values
/// each). Every value must be bit-identical to the one the layer's own projection gives.
pub type QkvTokens<'a> = dyn Fn(&[f32], usize) -> Result<[Vec<f32>; 3]> + 'a;

/// Where the output projection of a one-token step comes from when the caller holds the rows of that matrix elsewhere (ADR 0086):
/// the attention context row in, the output row out. It must be bit-identical to the layer's own output projection.
pub type OutRows<'a> = dyn Fn(&[f32]) -> Result<Vec<f32>> + 'a;

/// Positions held by the sessions of a step together from which their attention goes to several threads (below, starting threads costs more than it saves).
const PARALLEL_POSITIONS: usize = 512;

pub struct AttentionSession<'a> {
    layer: &'a CausalAttention,
    keys: Vec<f32>,
    values: Vec<f32>,
    len: usize,
    capacity: usize,
}
impl CausalAttention {
    /// One new token for each of several sessions of this layer: row `i` of `input` is the next token of
    /// `sessions[i]`. The four projections run once over all rows, so their weights are read once for all of
    /// them; the rotary positions, the K/V caches and the attention scores stay each session's own. Nothing is
    /// committed: the rows to cache come back in a `PendingKv` and each session takes its row with `commit`.
    /// Row `i` of the output is bit-identical to what `sessions[i].append` produces for that token alone when
    /// the projections give per-row results that do not depend on the number of rows (the BF16 words and the
    /// reference kernel do). The sessions' attention (the scores against each cache) is spread over the threads
    /// of the layer's dense kernel when the caches are long enough to pay for it (ADR 0100): each session's
    /// context is the same bits whoever computes it.
    pub fn attend_next_tokens(
        &self,
        sessions: &[&AttentionSession<'_>],
        input: &Tensor,
        budget: usize,
    ) -> Result<(Tensor, PendingKv)> {
        self.attend_next_tokens_threads(
            sessions,
            input,
            budget,
            self.projection_kernel.dense_threads(),
        )
    }
    /// `attend_next_tokens` with the sessions' attention on up to `threads` threads (when the caches hold `PARALLEL_POSITIONS` positions together or more).
    pub fn attend_next_tokens_threads(
        &self,
        sessions: &[&AttentionSession<'_>],
        input: &Tensor,
        budget: usize,
        threads: usize,
    ) -> Result<(Tensor, PendingKv)> {
        let rows = sessions.len();
        if rows == 0
            || rows > MAX_TOKENS
            || input.rows != rows
            || input.cols != self.weights[0].cols()
        {
            return Err(EngineError::InvalidConfig("attention batch shape mismatch"));
        }
        let mut required = 0usize;
        for session in sessions {
            if !std::ptr::eq(session.layer, self) {
                return Err(EngineError::InvalidConfig(
                    "session of another attention layer",
                ));
            }
            if !session.holds_cache() {
                return Err(EngineError::InvalidConfig("the session holds no cache"));
            }
            required = add(required, session.workspace_bytes(1)?)?;
        }
        if required > budget {
            return Err(EngineError::MemoryBudget { required, budget });
        }
        let mut q = project(&self.weights[0], input, self.projection_kernel)?;
        let mut k = project(&self.weights[1], input, self.projection_kernel)?;
        let v = project(&self.weights[2], input, self.projection_kernel)?;
        self.normalize_query_key(&mut q, &mut k)?;
        let dim = self.head_dim();
        let positions: Vec<usize> = sessions.iter().map(|s| s.len).collect();
        rotate_positions(&mut q, dim, &positions, self.config.rope_theta);
        rotate_positions(&mut k, dim, &positions, self.config.rope_theta);
        finite(&q.data, "cached rotated query")?;
        finite(&k.data, "cached rotated key")?;
        let kv = k.cols;
        let mut context = vector_with(q.data.len(), || 0.)?;
        let width = q.cols;
        let one = |i: usize, out: &mut [f32]| -> Result<()> {
            let session = sessions[i];
            let query = Tensor::new(1, width, q.data[i * width..(i + 1) * width].to_vec())?;
            let row = attend(&query, self.config, session.len, |past| {
                if past < session.len {
                    (
                        &session.keys[past * kv..(past + 1) * kv],
                        &session.values[past * kv..(past + 1) * kv],
                    )
                } else {
                    (&k.data[i * kv..(i + 1) * kv], &v.data[i * kv..(i + 1) * kv])
                }
            })?;
            out.copy_from_slice(&row.data);
            Ok(())
        };
        let threads = threads.min(rows);
        let positions_held: usize = sessions.iter().map(|s| s.len).sum();
        if threads > 1 && positions_held >= PARALLEL_POSITIONS {
            // Sessions are independent: each thread takes every `threads`-th one, and writes only the context rows of its own.
            let mut mine: Vec<Vec<(usize, &mut [f32])>> =
                (0..threads).map(|_| Vec::new()).collect();
            for (i, out) in context.chunks_exact_mut(width).enumerate() {
                mine[i % threads].push((i, out));
            }
            let results: Vec<Result<()>> = std::thread::scope(|scope| {
                let handles: Vec<_> = mine
                    .into_iter()
                    .map(|share| {
                        let one = &one;
                        scope.spawn(move || -> Result<()> {
                            for (i, out) in share {
                                one(i, out)?;
                            }
                            Ok(())
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or(Err(EngineError::InvalidConfig(
                            "an attention thread failed",
                        )))
                    })
                    .collect()
            });
            for result in results {
                result?;
            }
        } else {
            for (i, out) in context.chunks_exact_mut(width).enumerate() {
                one(i, out)?;
            }
        }
        drop(q);
        let context = Tensor::new(rows, width, context)?;
        let output = project(&self.weights[3], &context, self.projection_kernel)?;
        Ok((output, PendingKv { keys: k, values: v }))
    }
    /// Validate capacity and calculate persistent payload without allocating.
    pub fn cache_payload_bytes(&self, capacity: usize) -> Result<usize> {
        if capacity == 0 || capacity > self.config.max_positions.min(4096) {
            return Err(EngineError::InvalidConfig(
                "cache capacity exceeds context or 4096",
            ));
        }
        mul(
            mul(mul(capacity, self.weights[1].rows())?, 2)?,
            size_of::<f32>(),
        )
    }
    /// Fixed K/V payload, excluding weights, input and per-append workspace.
    /// Allocation is admitted before either buffer is created. No sliding window.
    pub fn session(&self, capacity: usize, budget: usize) -> Result<AttentionSession<'_>> {
        let required = self.cache_payload_bytes(capacity)?;
        if required > budget {
            return Err(EngineError::MemoryBudget { required, budget });
        }
        let elements = mul(capacity, self.weights[1].rows())?;
        Ok(AttentionSession {
            layer: self,
            keys: vector_with(elements, || 0.)?,
            values: vector_with(elements, || 0.)?,
            len: 0,
            capacity,
        })
    }
    /// A session that holds no K/V at all and only counts positions (`advance`, `truncate`): for a model whose attention is computed elsewhere, by the owners of the heads
    /// (ADR 0100), where the cache of `session` was allocated (192 KiB a position for Qwen3-30B-A3B) and never written or read. The capacity is checked as for `session`;
    /// `append`, `commit` and `attend_next_tokens` refuse such a session.
    pub fn detached_session(&self, capacity: usize) -> Result<AttentionSession<'_>> {
        self.cache_payload_bytes(capacity)?;
        Ok(AttentionSession {
            layer: self,
            keys: Vec::new(),
            values: Vec::new(),
            len: 0,
            capacity,
        })
    }
}
impl AttentionSession<'_> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// Allocated float payload, not allocator capacity or RSS: fixed from `session` until `grow`, none for a `detached_session`.
    pub fn payload_bytes(&self) -> usize {
        (self.keys.len() + self.values.len()) * size_of::<f32>()
    }
    /// Whether this session holds K/V cells (a `detached_session` does not).
    fn holds_cache(&self) -> bool {
        !self.keys.is_empty()
    }
    /// Makes room for `capacity` positions, keeping the K/V of the `len` held: a cache that starts small and doubles as a run needs it, so that a session costs what it uses and
    /// not what its largest run could (ADR 0100). The new cells are zero, as in a new session. A capacity under the present one, over the layer's limit or over `budget`
    /// (for the whole cache) is refused and leaves the session unchanged.
    pub fn grow(&mut self, capacity: usize, budget: usize) -> Result<()> {
        if capacity < self.capacity || !self.holds_cache() {
            return Err(EngineError::InvalidConfig(
                "a cache grows to more positions only",
            ));
        }
        let required = self.layer.cache_payload_bytes(capacity)?;
        if required > budget {
            return Err(EngineError::MemoryBudget { required, budget });
        }
        let elements = mul(capacity, self.layer.weights[1].rows())?;
        let extra = elements - self.keys.len();
        self.keys
            .try_reserve_exact(extra)
            .map_err(|_| EngineError::AllocationFailed)?;
        self.values
            .try_reserve_exact(extra)
            .map_err(|_| EngineError::AllocationFailed)?;
        self.keys.resize(elements, 0.);
        self.values.resize(elements, 0.);
        self.capacity = capacity;
        Ok(())
    }
    /// Zero used K/V cells and reset positions to zero, retaining allocation.
    /// This is logical clearing, not guaranteed forensic/cryptographic erasure.
    pub fn reset(&mut self) {
        if self.holds_cache() {
            let used = self.len * self.layer.weights[1].rows();
            self.keys[..used].fill(0.);
            self.values[..used].fill(0.);
        }
        self.len = 0;
    }
    /// Forgets the positions from `len` on, keeping the first `len`: the session goes back to the state it had when it held that many (ADR 0100: the tokens of a
    /// pass that were not accepted). The cells beyond are zeroed, as `reset` does. A `len` over the length refuses.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        if len > self.len {
            return Err(EngineError::InvalidConfig(
                "cannot truncate beyond the length",
            ));
        }
        if self.holds_cache() {
            let kv = self.layer.weights[1].rows();
            self.keys[len * kv..self.len * kv].fill(0.);
            self.values[len * kv..self.len * kv].fill(0.);
        }
        self.len = len;
        Ok(())
    }
    /// Counts `tokens` more positions without writing any K/V: for a session whose attention is computed elsewhere (ADR 0100), which only keeps the position.
    /// The cells it skips stay zero and must never be read.
    pub fn advance(&mut self, tokens: usize) -> Result<()> {
        if tokens > self.capacity - self.len {
            return Err(EngineError::InvalidConfig("session capacity exceeded"));
        }
        self.len += tokens;
        Ok(())
    }
    /// Takes row `row` of `pending` as the next position of this session, which must have room. Only the K/V and
    /// the length change; a session of another layer or a row out of range is refused.
    pub fn commit(&mut self, pending: &PendingKv, row: usize) -> Result<()> {
        let kv = self.layer.weights[1].rows();
        if !self.holds_cache()
            || row >= pending.keys.rows
            || pending.keys.cols != kv
            || self.len >= self.capacity
        {
            return Err(EngineError::InvalidConfig(
                "pending K/V row or session capacity invalid",
            ));
        }
        let start = self.len * kv;
        self.keys[start..start + kv].copy_from_slice(&pending.keys.data[row * kv..(row + 1) * kv]);
        self.values[start..start + kv]
            .copy_from_slice(&pending.values.data[row * kv..(row + 1) * kv]);
        self.len += 1;
        Ok(())
    }
    /// Includes new projections/context/output and prefix+chunk score scratch.
    /// Persistent cache and caller-owned inputs/weights/outputs are excluded.
    pub fn workspace_bytes(&self, tokens: usize) -> Result<usize> {
        if tokens == 0 || tokens > MAX_TOKENS || add(self.len, tokens)? > self.capacity {
            return Err(EngineError::InvalidConfig(
                "cache chunk or context limit exceeded",
            ));
        }
        let h = self.layer.weights[0].rows();
        let kv = self.layer.weights[1].rows();
        mul(
            add(
                mul(tokens, add(mul(2, h)?, mul(2, kv)?)?)?,
                // The scores, the probabilities and the exponentials of the attention of the whole context (`attend_group`).
                mul(
                    add(self.len, tokens)?,
                    crate::attend_group::scratch_f32_per_position(
                        self.layer.config.query_heads / self.layer.config.kv_heads,
                        tokens,
                    ),
                )?,
            )?,
            size_of::<f32>(),
        )
    }
    /// Append a contiguous chunk at the next position. Only successful calls
    /// commit K/V and length; errors leave the session reusable and unchanged.
    pub fn append(&mut self, input: &Tensor, budget: usize) -> Result<Tensor> {
        self.append_with(input, budget, Ok::<Tensor, EngineError>)
    }
    /// Finish downstream work before committing K/V. Callback allocations and
    /// external side effects are caller-owned; an error rolls back cache only.
    pub fn append_with<T, E: From<EngineError>>(
        &mut self,
        input: &Tensor,
        budget: usize,
        finish: impl FnOnce(Tensor) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        self.append_with_qkv(input, budget, None, finish)
    }
    /// `append_with`, except that a step of one token takes its query, key and value rows from `qkv` when it is given
    /// (a failure fails the step and leaves the session unchanged); a chunk of several tokens always uses the layer's own
    /// matrices. The rest of the step (the norms, the rotary embedding, the scores against the cache, the output projection)
    /// is the same, so the output is bit-identical whenever `qkv` returns the bits of the local projections.
    pub fn append_with_qkv<T, E: From<EngineError>>(
        &mut self,
        input: &Tensor,
        budget: usize,
        qkv: Option<&QkvRows<'_>>,
        finish: impl FnOnce(Tensor) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        self.append_with_remote(input, budget, qkv, None, finish)
    }
    /// `append_with_qkv`, where the output projection of a step of one token also comes from the caller when `out` is given
    /// (ADR 0086): the attention context row in, the output row out; a chunk of several tokens always uses the layer's own matrix.
    /// A failure, a row of another width or a non-finite value fails the step and leaves the session unchanged; the output is
    /// bit-identical whenever `out` returns the bits of the local projection.
    pub fn append_with_remote<T, E: From<EngineError>>(
        &mut self,
        input: &Tensor,
        budget: usize,
        qkv: Option<&QkvRows<'_>>,
        out: Option<&OutRows<'_>>,
        finish: impl FnOnce(Tensor) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        self.append_with_prompt(input, budget, qkv, None, out, finish)
    }
    /// `append_with_remote`, where a chunk of several tokens (the prompt) takes its query, key and value rows from `qkv_tokens` when
    /// it is given (ADR 0089); a failure, a wrong number of values or a non-finite value fails the step and leaves the session
    /// unchanged. The output is bit-identical whenever `qkv_tokens` returns the bits of the local projections.
    pub fn append_with_prompt<T, E: From<EngineError>>(
        &mut self,
        input: &Tensor,
        budget: usize,
        qkv: Option<&QkvRows<'_>>,
        qkv_tokens: Option<&QkvTokens<'_>>,
        out: Option<&OutRows<'_>>,
        finish: impl FnOnce(Tensor) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        let required = self.workspace_bytes(input.rows)?;
        if input.cols != self.layer.weights[0].cols() {
            return Err(EngineError::InvalidConfig("cache input width mismatch").into());
        }
        if !self.holds_cache() {
            return Err(EngineError::InvalidConfig("the session holds no cache").into());
        }
        if required > budget {
            return Err(EngineError::MemoryBudget { required, budget }.into());
        }
        let tokens = input.rows;
        let supplied = if tokens == 1 {
            qkv.map(|source| source(&input.data)).transpose()?
        } else {
            qkv_tokens
                .map(|source| source(&input.data, tokens))
                .transpose()?
        };
        let (mut q, mut k, v) = match supplied {
            Some([q, k, v]) => {
                let (width, kv) = (self.layer.weights[0].rows(), self.layer.weights[1].rows());
                for (row, expected) in [(&q, tokens * width), (&k, tokens * kv), (&v, tokens * kv)]
                {
                    if row.len() != expected {
                        return Err(EngineError::DimensionMismatch {
                            expected,
                            actual: row.len(),
                        }
                        .into());
                    }
                }
                finite(&q, "supplied query rows")?;
                finite(&k, "supplied key rows")?;
                finite(&v, "supplied value rows")?;
                (
                    Tensor::new(tokens, width, q)?,
                    Tensor::new(tokens, kv, k)?,
                    Tensor::new(tokens, kv, v)?,
                )
            }
            None => {
                // The rows of the layer's own matrices; a decode step that asks the owners times this in the provider instead.
                let _span = crate::profile::span(crate::profile::Phase::Qkv);
                (
                    project(&self.layer.weights[0], input, self.layer.projection_kernel)?,
                    project(&self.layer.weights[1], input, self.layer.projection_kernel)?,
                    project(&self.layer.weights[2], input, self.layer.projection_kernel)?,
                )
            }
        };
        let rope_span = crate::profile::span(crate::profile::Phase::QkNormRope);
        self.layer.normalize_query_key(&mut q, &mut k)?;
        let dim = self.layer.head_dim();
        rotate(&mut q, dim, self.len, self.layer.config.rope_theta);
        rotate(&mut k, dim, self.len, self.layer.config.rope_theta);
        finite(&q.data, "cached rotated query")?;
        finite(&k.data, "cached rotated key")?;
        drop(rope_span);
        let kv = k.cols;
        let attend_span = crate::profile::span(crate::profile::Phase::Attend);
        let context = attend(&q, self.layer.config, self.len, |past| {
            if past < self.len {
                (
                    &self.keys[past * kv..(past + 1) * kv],
                    &self.values[past * kv..(past + 1) * kv],
                )
            } else {
                let row = past - self.len;
                (
                    &k.data[row * kv..(row + 1) * kv],
                    &v.data[row * kv..(row + 1) * kv],
                )
            }
        })?;
        drop(attend_span);
        drop(q); // O output replaces Q in the admitted peak while K/V remain live.
        let out_span = crate::profile::span(crate::profile::Phase::OutProjection);
        let output = match out.filter(|_| input.rows == 1) {
            Some(source) => {
                let row = source(&context.data)?;
                let width = self.layer.weights[3].rows();
                if row.len() != width {
                    return Err(EngineError::DimensionMismatch {
                        expected: width,
                        actual: row.len(),
                    }
                    .into());
                }
                finite(&row, "supplied output rows")?;
                Tensor::new(1, width, row)?
            }
            None => project(
                &self.layer.weights[3],
                &context,
                self.layer.projection_kernel,
            )?,
        };
        drop(out_span);
        drop(context);
        let result = finish(output)?;
        let start = self.len * kv;
        let end = start + k.data.len();
        self.keys[start..end].copy_from_slice(&k.data);
        self.values[start..end].copy_from_slice(&v.data);
        self.len += input.rows;
        Ok(result)
    }
}

#[cfg(test)]
#[path = "kv_tests.rs"]
mod tests;
