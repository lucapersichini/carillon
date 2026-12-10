//! Bounded CPU reference primitives, batch size one.
use super::*;
mod kv;
mod shard;
pub use kv::{AttentionSession, OutRows, PendingKv, QkvRows, QkvTokens};
pub use shard::HeadRange;

const MAX_TOKENS: usize = 128;

/// Development (ADR 0098): the bits of a weight at which the four attention matrices (query, key, value, output) are held, or none. With a setting, `new_bf16` reads the
/// BF16 words as always and turns each matrix into a low-bit copy of the plain fit as the layer is built, so every projection of the layer reads a third of the bytes
/// and is an approximation of the BF16 product. Off by default: the weights stay BF16 and exact. The owned-cloud examples switch it on from a laboratory variable.
#[cfg(feature = "bf16-cpu")]
static DENSE_LOWBIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Sets (bits 2 to 5 for the query, key, value and output matrices) or clears the low-bit copies of the attention matrices of the layers built from now on.
#[cfg(feature = "bf16-cpu")]
pub fn set_dense_lowbit(bits: Option<[u8; 4]>) -> Result<()> {
    let packed = match bits {
        None => 0,
        Some(b) => {
            if b.iter().any(|x| !(2..=5).contains(x)) {
                return Err(EngineError::InvalidConfig(
                    "the bits of a low-bit attention matrix are 2 to 5",
                ));
            }
            1 << 16
                | u32::from(b[0])
                | u32::from(b[1]) << 4
                | u32::from(b[2]) << 8
                | u32::from(b[3]) << 12
        }
    };
    DENSE_LOWBIT.store(packed, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}
/// The setting of `set_dense_lowbit`.
#[cfg(feature = "bf16-cpu")]
pub fn dense_lowbit() -> Option<[u8; 4]> {
    let packed = DENSE_LOWBIT.load(std::sync::atomic::Ordering::Relaxed);
    (packed != 0).then(|| std::array::from_fn(|i| ((packed >> (4 * i)) & 0xf) as u8))
}
fn admit(elements: usize, limit: usize) -> Result<()> {
    let required = mul(elements, size_of::<f32>())?;
    if required > limit {
        return Err(EngineError::MemoryBudget {
            required,
            budget: limit,
        });
    }
    Ok(())
}

/// Selected embedding rows; sorted unique vocabulary IDs need not be contiguous.
pub fn gather_embeddings(
    table: &Tensor,
    ids: &[u32],
    tokens: &[u32],
    budget: usize,
) -> Result<Tensor> {
    if ids.len() != table.rows
        || ids.windows(2).any(|w| w[0] >= w[1])
        || tokens.is_empty()
        || tokens.len() > MAX_TOKENS
    {
        return Err(EngineError::InvalidConfig(
            "invalid selected embedding table or sequence",
        ));
    }
    for token in tokens {
        if ids.binary_search(token).is_err() {
            return Err(EngineError::InvalidConfig(
                "token absent from selected embedding table",
            ));
        }
    }
    admit(mul(tokens.len(), table.cols)?, budget)?;
    let mut data = vector_with(mul(tokens.len(), table.cols)?, || 0.)?;
    for (row, token) in data.chunks_exact_mut(table.cols).zip(tokens) {
        let index = ids.binary_search(token).expect("validated token");
        row.copy_from_slice(&table.data[index * table.cols..(index + 1) * table.cols]);
    }
    Tensor::new(tokens.len(), table.cols, data)
}

pub struct RmsNorm {
    weights: Vec<f32>,
    epsilon: f32,
}
impl RmsNorm {
    pub fn width(&self) -> usize {
        self.weights.len()
    }
    pub fn new(weights: Vec<f32>, epsilon: f32) -> Result<Self> {
        if weights.is_empty() || !epsilon.is_finite() || epsilon <= 0. {
            return Err(EngineError::InvalidConfig("invalid RMS normalization"));
        }
        finite(&weights, "RMS weights")?;
        Ok(Self { weights, epsilon })
    }
    fn apply_in_place(&self, input: &mut Tensor) -> Result<()> {
        if input.cols != self.weights.len() {
            return Err(EngineError::DimensionMismatch {
                expected: self.weights.len(),
                actual: input.cols,
            });
        }
        for row in input.data.chunks_exact_mut(input.cols) {
            self.normalize(row);
        }
        finite(&input.data, "RMS output")
    }
    /// One row of exactly `weights.len()` values.
    fn normalize(&self, row: &mut [f32]) {
        // f64 reduction avoids overflow when squaring finite f32 inputs.
        let mean = row.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / row.len() as f64;
        let scale = (mean + f64::from(self.epsilon)).sqrt().recip();
        for (x, weight) in row.iter_mut().zip(&self.weights) {
            *x = (f64::from(*x) * scale * f64::from(*weight)) as f32;
        }
    }
    /// The query or key norm of an attention layer. Weights as wide as the projection normalize the whole row (OLMoE: one RMS norm over
    /// all the heads); weights as wide as a head normalize every head of the row on its own with the same weights (Qwen3). The arithmetic
    /// of a row is `normalize` in both.
    fn apply_to_projection(&self, input: &mut Tensor, head: usize) -> Result<()> {
        if input.cols == self.weights.len() {
            return self.apply_in_place(input);
        }
        if head == 0 || self.weights.len() != head || !input.cols.is_multiple_of(head) {
            return Err(EngineError::DimensionMismatch {
                expected: self.weights.len(),
                actual: input.cols,
            });
        }
        for row in input.data.chunks_exact_mut(input.cols) {
            for one in row.chunks_exact_mut(head) {
                self.normalize(one);
            }
        }
        finite(&input.data, "RMS output")
    }
    /// Output payload only; input/weights and allocator bookkeeping excluded.
    pub fn apply(&self, input: &Tensor, budget: usize) -> Result<Tensor> {
        if input.cols != self.weights.len() {
            return Err(EngineError::DimensionMismatch {
                expected: self.weights.len(),
                actual: input.cols,
            });
        }
        admit(input.data.len(), budget)?;
        let mut result = Tensor::new(
            input.rows,
            input.cols,
            vector_with(input.data.len(), || 0.)?,
        )?;
        result.data.copy_from_slice(&input.data);
        self.apply_in_place(&mut result)?;
        Ok(result)
    }
}

pub fn add_residual(a: &Tensor, b: &Tensor, budget: usize) -> Result<Tensor> {
    if a.rows != b.rows || a.cols != b.cols {
        return Err(EngineError::InvalidConfig("residual shapes disagree"));
    }
    admit(a.data.len(), budget)?;
    let mut data = vector_with(a.data.len(), || 0.)?;
    for ((out, x), y) in data.iter_mut().zip(&a.data).zip(&b.data) {
        *out = x + y;
    }
    Tensor::new(a.rows, a.cols, data)
}

#[derive(Clone, Copy)]
pub struct AttentionConfig {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub rope_theta: f32,
    pub max_positions: usize,
}

/// Bias-free MHA/GQA with split-half RoPE and optional Q/K RMSNorm, over the whole projection (OLMoE) or over each head (Qwen3).
/// The width of a head is the rows of the query matrix over the query heads, which need not be the hidden size over the heads (Qwen3-30B-A3B:
/// 32 heads of 128 over a hidden size of 2048), and the output matrix reads the query width back to the hidden size.
/// Not a production optimized backend. No masking API, padding or batching.
pub struct CausalAttention {
    config: AttentionConfig,
    weights: [DenseWeights; 4],
    query_norm: Option<RmsNorm>,
    key_norm: Option<RmsNorm>,
    projection_kernel: ProjectionKernel,
}
impl CausalAttention {
    /// Opt-in dense Q/K/V/O projection policy. Cannot change while a session
    /// borrows this attention layer; weights and attention scoring are unchanged.
    pub fn set_projection_kernel(&mut self, kernel: ProjectionKernel) {
        self.projection_kernel = kernel;
    }
    pub fn hidden_size(&self) -> usize {
        self.weights[0].cols()
    }
    /// Row-major F32 weights in [query, key, value, output] order.
    pub fn new(
        config: AttentionConfig,
        weights: [Tensor; 4],
        query_norm: Option<RmsNorm>,
        key_norm: Option<RmsNorm>,
    ) -> Result<Self> {
        Self::with_weights(config, weights.map(DenseWeights::F32), query_norm, key_norm)
    }
    /// Original BF16 words, same order and geometry; see `DenseWeights`.
    #[cfg(feature = "bf16-cpu")]
    pub fn new_bf16(
        config: AttentionConfig,
        weights: [crate::bf16::Bf16Tensor; 4],
        query_norm: Option<RmsNorm>,
        key_norm: Option<RmsNorm>,
    ) -> Result<Self> {
        if let Some(bits) = dense_lowbit() {
            let mut copies = Vec::with_capacity(4);
            for (w, b) in weights.iter().zip(bits) {
                copies.push(std::sync::Arc::new(
                    crate::bf16::select::LowBitMatrix::from_words(
                        b,
                        crate::bf16::select::LowBitFit::Largest,
                        w.rows(),
                        w.cols(),
                        &w.bits(),
                    )?,
                ));
            }
            let copies: [std::sync::Arc<crate::bf16::select::LowBitMatrix>; 4] = copies
                .try_into()
                .map_err(|_| EngineError::InvalidConfig("four attention matrices"))?;
            return Self::new_lowbit(config, copies, query_norm, key_norm);
        }
        Self::with_weights(
            config,
            weights.map(DenseWeights::Bf16),
            query_norm,
            key_norm,
        )
    }
    /// Low-bit copies of the four matrices (development, ADR 0098), same order and geometry.
    #[cfg(feature = "bf16-cpu")]
    pub fn new_lowbit(
        config: AttentionConfig,
        weights: [std::sync::Arc<crate::bf16::select::LowBitMatrix>; 4],
        query_norm: Option<RmsNorm>,
        key_norm: Option<RmsNorm>,
    ) -> Result<Self> {
        Self::with_weights(
            config,
            weights.map(DenseWeights::LowBit),
            query_norm,
            key_norm,
        )
    }
    fn with_weights(
        config: AttentionConfig,
        weights: [DenseWeights; 4],
        query_norm: Option<RmsNorm>,
        key_norm: Option<RmsNorm>,
    ) -> Result<Self> {
        let (hidden, query) = (weights[0].cols(), weights[0].rows());
        if config.query_heads == 0
            || config.query_heads > 128
            || config.kv_heads == 0
            || !config.query_heads.is_multiple_of(config.kv_heads)
            || !query.is_multiple_of(config.query_heads)
            || !(query / config.query_heads).is_multiple_of(2)
            || !config.rope_theta.is_finite()
            || config.rope_theta <= 1.
            || config.max_positions == 0
            || config.max_positions > 1_048_576
        {
            return Err(EngineError::InvalidConfig(
                "invalid attention geometry or RoPE",
            ));
        }
        let head = query / config.query_heads;
        let kv = mul(head, config.kv_heads)?;
        // query [query, hidden], key and value [kv, hidden], output [hidden, query].
        for (w, (rows, cols)) in
            weights
                .iter()
                .zip([(query, hidden), (kv, hidden), (kv, hidden), (hidden, query)])
        {
            if w.cols() != cols || w.rows() != rows {
                return Err(EngineError::InvalidConfig(
                    "attention projection shapes disagree",
                ));
            }
        }
        if query_norm
            .as_ref()
            .is_some_and(|n| n.weights.len() != query && n.weights.len() != head)
            || key_norm
                .as_ref()
                .is_some_and(|n| n.weights.len() != kv && n.weights.len() != head)
        {
            return Err(EngineError::InvalidConfig(
                "attention normalization shapes disagree",
            ));
        }
        Ok(Self {
            config,
            weights,
            query_norm,
            key_norm,
            projection_kernel: ProjectionKernel::Reference,
        })
    }
    /// The width of one head: the rows of the query matrix over the query heads.
    fn head_dim(&self) -> usize {
        self.weights[0].rows() / self.config.query_heads
    }
    /// The query and key norms of the layer, if it has them, over the projections of this step.
    fn normalize_query_key(&self, q: &mut Tensor, k: &mut Tensor) -> Result<()> {
        let head = self.head_dim();
        if let Some(norm) = &self.query_norm {
            norm.apply_to_projection(q, head)?;
        }
        if let Some(norm) = &self.key_norm {
            norm.apply_to_projection(k, head)?;
        }
        Ok(())
    }
    pub fn payload_bytes(&self) -> Result<usize> {
        let mut bytes = 0;
        for w in &self.weights {
            bytes = add(bytes, w.payload_bytes()?)?;
        }
        for n in [&self.query_norm, &self.key_norm].into_iter().flatten() {
            bytes = add(bytes, mul(n.weights.len(), size_of::<f32>())?)?;
        }
        Ok(bytes)
    }
    /// Includes live projections, context, score scratch and returned output.
    /// Excludes input/weights, allocator metadata and caller's other tensors.
    pub fn workspace_bytes(&self, tokens: usize) -> Result<usize> {
        if tokens == 0 || tokens > MAX_TOKENS {
            return Err(EngineError::InvalidConfig(
                "attention supports 1..128 tokens",
            ));
        }
        mul(
            add(
                mul(
                    tokens,
                    add(
                        mul(2, self.weights[0].rows())?,
                        mul(2, self.weights[1].rows())?,
                    )?,
                )?,
                mul(
                    tokens,
                    crate::attend_group::scratch_f32_per_position(
                        self.config.query_heads / self.config.kv_heads,
                        tokens,
                    ),
                )?,
            )?,
            size_of::<f32>(),
        )
    }
    /// Attend only within this supplied sequence. Offset changes rotary
    /// positions; it does not supply any previous tokens or KV cache.
    pub fn forward(&self, input: &Tensor, position_offset: usize, budget: usize) -> Result<Tensor> {
        let required = self.workspace_bytes(input.rows)?;
        if required > budget {
            return Err(EngineError::MemoryBudget { required, budget });
        }
        if input.cols != self.weights[0].cols()
            || position_offset
                .checked_add(input.rows)
                .is_none_or(|end| end > self.config.max_positions)
        {
            return Err(EngineError::InvalidConfig(
                "attention input shape or positions invalid",
            ));
        }
        let mut q = project(&self.weights[0], input, self.projection_kernel)?;
        let mut k = project(&self.weights[1], input, self.projection_kernel)?;
        let v = project(&self.weights[2], input, self.projection_kernel)?;
        self.normalize_query_key(&mut q, &mut k)?;
        let dim = self.head_dim();
        rotate(&mut q, dim, position_offset, self.config.rope_theta);
        rotate(&mut k, dim, position_offset, self.config.rope_theta);
        finite(&q.data, "rotated query")?;
        finite(&k.data, "rotated key")?;
        let context = attend(&q, self.config, 0, |past| {
            (
                &k.data[past * k.cols..(past + 1) * k.cols],
                &v.data[past * v.cols..(past + 1) * v.cols],
            )
        })?;
        drop((q, k, v));
        project(&self.weights[3], &context, self.projection_kernel)
    }
}
/// The scores, the softmax and the weighted values of every head. The side-by-side path (ADR 0088) computes the scores of eight positions at
/// once, each keeping the order of its own additions, and each exponential once; `attend_reference` is the same arithmetic one result at a
/// time, the oracle of the tests and the laboratory switch (`exact::set_reference`). The context is the same bit for bit.
fn attend<'a>(
    q: &Tensor,
    config: AttentionConfig,
    prefix: usize,
    rows: impl Fn(usize) -> (&'a [f32], &'a [f32]),
) -> Result<Tensor> {
    if crate::exact::reference() {
        attend_reference(q, config, prefix, rows)
    } else {
        attend_exact(q, config, prefix, rows)
    }
}
/// The heads that share a key/value head go through the cache together (`attend_group`, ADR 0100): groups of 8, 4 or 2 heads; a rest of one head (and a model with a single
/// query head to a key/value head) takes the single-head loop, which computes the scores of eight positions at once. Every result is the same bit for bit.
fn attend_exact<'a>(
    q: &Tensor,
    config: AttentionConfig,
    prefix: usize,
    rows: impl Fn(usize) -> (&'a [f32], &'a [f32]),
) -> Result<Tensor> {
    let dim = q.cols / config.query_heads;
    let group = config.query_heads / config.kv_heads;
    let mut context = Tensor::new(q.rows, q.cols, vector_with(q.data.len(), || 0.)?)?;
    let positions = add(prefix, q.rows)?;
    let mut scratch = crate::attend_group::Scratch::new(positions, dim, group, q.rows)?;
    let scale = (dim as f32).sqrt().recip();
    // The rows of a chunk go together (sub-batches of `ROWS_TOGETHER`) through the pieces of two and four heads, whose vectors they fill (ADR 0100); `queries` and `outs` hold one sub-batch.
    let batch = if q.rows >= 2 && group >= 2 {
        crate::attend_group::ROWS_TOGETHER.min(q.rows) * 4 * dim
    } else {
        0
    };
    let mut gathered = vector_with(batch, || 0.)?;
    let mut produced = vector_with(batch, || 0.)?;
    for kv_head in 0..config.kv_heads {
        let kv_range = kv_head * dim..(kv_head + 1) * dim;
        let key = |past: usize| &rows(past).0[kv_range.clone()];
        let value = |past: usize| &rows(past).1[kv_range.clone()];
        let mut first = 0;
        while first < group {
            let width = crate::attend_group::piece(group - first);
            if crate::attend_group::rows_pay(width, q.rows) {
                let mut r0 = 0;
                while r0 < q.rows {
                    let rb = crate::attend_group::ROWS_TOGETHER.min(q.rows - r0);
                    let used = rb * width * dim;
                    for t in 0..rb {
                        let start = (r0 + t) * q.cols + (kv_head * group + first) * dim;
                        gathered[t * width * dim..(t + 1) * width * dim]
                            .copy_from_slice(&q.data[start..start + width * dim]);
                    }
                    produced[..used].fill(0.);
                    match width {
                        4 => crate::attend_group::attend_group_rows::<4>(
                            &gathered[..used],
                            rb,
                            dim,
                            prefix + r0,
                            key,
                            value,
                            &mut scratch,
                            &mut produced[..used],
                        )?,
                        _ => crate::attend_group::attend_group_rows::<2>(
                            &gathered[..used],
                            rb,
                            dim,
                            prefix + r0,
                            key,
                            value,
                            &mut scratch,
                            &mut produced[..used],
                        )?,
                    }
                    for t in 0..rb {
                        let start = (r0 + t) * q.cols + (kv_head * group + first) * dim;
                        context.data[start..start + width * dim]
                            .copy_from_slice(&produced[t * width * dim..(t + 1) * width * dim]);
                    }
                    r0 += rb;
                }
                first += width;
                continue;
            }
            for token in 0..q.rows {
                let end = prefix + token;
                let start = token * q.cols + (kv_head * group + first) * dim;
                let queries = &q.data[start..start + width * dim];
                let out = &mut context.data[start..start + width * dim];
                match width {
                    8 => crate::attend_group::attend_group::<8>(
                        queries,
                        dim,
                        end,
                        key,
                        value,
                        &mut scratch,
                        out,
                    )?,
                    4 => crate::attend_group::attend_group::<4>(
                        queries,
                        dim,
                        end,
                        key,
                        value,
                        &mut scratch,
                        out,
                    )?,
                    2 => crate::attend_group::attend_group::<2>(
                        queries,
                        dim,
                        end,
                        key,
                        value,
                        &mut scratch,
                        out,
                    )?,
                    _ => attend_one_head(
                        queries,
                        end,
                        scale,
                        key,
                        value,
                        &mut scratch.scores,
                        &mut scratch.exps,
                        out,
                    )?,
                }
            }
            first += width;
        }
    }
    finite(&context.data, "attention context")?;
    Ok(context)
}
/// The attention of one query head: the scores of eight positions at once, the exponentials, the weighted values.
#[allow(clippy::too_many_arguments)]
fn attend_one_head<'a>(
    query: &[f32],
    end: usize,
    scale: f32,
    key: impl Fn(usize) -> &'a [f32],
    value: impl Fn(usize) -> &'a [f32],
    scores: &mut [f32],
    exps: &mut [f64],
    out: &mut [f32],
) -> Result<()> {
    let mut past = 0;
    while past + 8 <= end + 1 {
        let keys: [&[f32]; 8] = std::array::from_fn(|j| key(past + j));
        let dots = crate::exact::dot_eight(query, keys);
        for (score, dot) in scores[past..past + 8].iter_mut().zip(dots) {
            *score = dot * scale;
        }
        past += 8;
    }
    for (at, score) in scores[past..=end].iter_mut().enumerate() {
        *score = dot_reference(query, key(past + at)) * scale;
    }
    finite(&scores[..=end], "attention scores")?;
    let max = scores[..=end]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    for (exp, score) in exps[..=end].iter_mut().zip(&scores[..=end]) {
        *exp = (f64::from(*score) - f64::from(max)).exp();
    }
    let sum: f64 = exps[..=end].iter().sum();
    for (past, exp) in exps[..=end].iter().enumerate() {
        let probability = (exp / sum) as f32;
        for (total, x) in out.iter_mut().zip(value(past)) {
            *total += probability * x;
        }
    }
    Ok(())
}
fn attend_reference<'a>(
    q: &Tensor,
    config: AttentionConfig,
    prefix: usize,
    rows: impl Fn(usize) -> (&'a [f32], &'a [f32]),
) -> Result<Tensor> {
    let dim = q.cols / config.query_heads;
    let mut context = Tensor::new(q.rows, q.cols, vector_with(q.data.len(), || 0.)?)?;
    let mut scores = vector_with(add(prefix, q.rows)?, || 0.)?;
    let scale = (dim as f32).sqrt().recip();
    for token in 0..q.rows {
        let end = prefix + token;
        for head in 0..config.query_heads {
            let kv_head = head / (config.query_heads / config.kv_heads);
            let query = &q.data[token * q.cols + head * dim..token * q.cols + (head + 1) * dim];
            for (past, score) in scores[..=end].iter_mut().enumerate() {
                *score =
                    dot_reference(query, &rows(past).0[kv_head * dim..(kv_head + 1) * dim]) * scale;
            }
            finite(&scores[..=end], "attention scores")?;
            let max = scores[..=end]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = scores[..=end]
                .iter()
                .map(|s| (f64::from(*s) - f64::from(max)).exp())
                .sum();
            for (past, score) in scores[..=end].iter().enumerate() {
                let probability = ((f64::from(*score) - f64::from(max)).exp() / sum) as f32;
                let value = rows(past).1;
                for i in 0..dim {
                    context.data[token * q.cols + head * dim + i] +=
                        probability * value[kv_head * dim + i];
                }
            }
        }
    }
    finite(&context.data, "attention context")?;
    Ok(context)
}
fn project(weights: &DenseWeights, input: &Tensor, kernel: ProjectionKernel) -> Result<Tensor> {
    crate::linear::project_dense(weights, input, kernel)
}

fn rotate(tensor: &mut Tensor, dim: usize, offset: usize, theta: f32) {
    let cols = tensor.cols;
    let positions: Vec<usize> = (0..tensor.data.len() / cols).map(|t| offset + t).collect();
    rotate_positions(tensor, dim, &positions, theta);
}

/// Rotary embedding of row `i` at position `positions[i]`: the rows are tokens of different sessions. The sines and cosines of a position
/// are the same for every head, the query and the key, so they are computed once for the row with the same expressions (ADR 0088); the
/// numbers are the same bit for bit. `rotate_positions_reference` computes them for every head, as before.
fn rotate_positions(tensor: &mut Tensor, dim: usize, positions: &[usize], theta: f32) {
    if crate::exact::reference() {
        return rotate_positions_reference(tensor, dim, positions, theta);
    }
    let half = dim / 2;
    for (position, row) in positions
        .iter()
        .zip(tensor.data.chunks_exact_mut(tensor.cols))
    {
        let table = rotary_table(*position, dim, theta);
        for head in row.chunks_exact_mut(dim) {
            for (i, &(sin, cos)) in table.iter().enumerate() {
                let (a, b) = (head[i], head[i + half]);
                head[i] = a * cos - b * sin;
                head[i + half] = b * cos + a * sin;
            }
        }
    }
}
/// The sines and cosines of the `dim / 2` angles of a position, kept (the same table serves the query and the key of every layer and every later token at that position). The values are those the
/// expression gives, bit for bit; the cache holds at most `ROPE_CACHE_POSITIONS` positions of one `(dim, theta)` and is emptied when another pair asks, so it never grows with the context.
fn rotary_table(position: usize, dim: usize, theta: f32) -> std::sync::Arc<Vec<(f32, f32)>> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    const ROPE_CACHE_POSITIONS: usize = 8192;
    type Cache = Mutex<((usize, u32), HashMap<usize, Arc<Vec<(f32, f32)>>>)>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let compute = || {
        let half = dim / 2;
        Arc::new(
            (0..half)
                .map(|i| {
                    let angle = position as f32 * theta.powf(-((2 * i) as f32) / dim as f32);
                    sin_cos(angle)
                })
                .collect::<Vec<_>>(),
        )
    };
    let cache = CACHE.get_or_init(|| Mutex::new(((0, 0), HashMap::new())));
    let Ok(mut guard) = cache.lock() else {
        return compute();
    };
    let key = (dim, theta.to_bits());
    if guard.0 != key || guard.1.len() >= ROPE_CACHE_POSITIONS {
        *guard = (key, HashMap::new());
    }
    if let Some(table) = guard.1.get(&position) {
        return Arc::clone(table);
    }
    let table = compute();
    guard.1.insert(position, Arc::clone(&table));
    table
}
/// The sine and the cosine of an angle of the rotary embedding. They come from the `libm` crate and not from the C library: musl's and glibc's differ
/// in the last bit for about 1% of the angles (and glibc's math varies with the CPU), and the `libm` crate gives musl's bits on every system (ADR 0093).
fn sin_cos(angle: f32) -> (f32, f32) {
    libm::sincosf(angle)
}
fn rotate_positions_reference(tensor: &mut Tensor, dim: usize, positions: &[usize], theta: f32) {
    for (position, row) in positions
        .iter()
        .zip(tensor.data.chunks_exact_mut(tensor.cols))
    {
        for head in row.chunks_exact_mut(dim) {
            for i in 0..dim / 2 {
                let angle = *position as f32 * theta.powf(-((2 * i) as f32) / dim as f32);
                let (sin, cos) = sin_cos(angle);
                let (a, b) = (head[i], head[i + dim / 2]);
                head[i] = a * cos - b * sin;
                head[i + dim / 2] = b * cos + a * sin;
            }
        }
    }
}

#[cfg(test)]
#[path = "prefill_tests.rs"]
mod tests;

#[cfg(test)]
mod rotary_cache_tests {
    use super::*;
    fn direct(position: usize, dim: usize, theta: f32) -> Vec<(u32, u32)> {
        (0..dim / 2)
            .map(|i| {
                let angle = position as f32 * theta.powf(-((2 * i) as f32) / dim as f32);
                let (sin, cos) = sin_cos(angle);
                (sin.to_bits(), cos.to_bits())
            })
            .collect()
    }
    /// The cached table is the expression's own value bit for bit, the first time and when asked again, and another (dim, theta) in between does not mix them up.
    #[test]
    fn the_cached_rotary_table_is_the_direct_expression_bit_for_bit() {
        for (dim, theta) in [
            (128usize, 1_000_000_f32),
            (64, 10_000_f32),
            (128, 1_000_000_f32),
        ] {
            for position in [0usize, 1, 15, 16, 2047, 4095, 1, 15] {
                let got: Vec<(u32, u32)> = rotary_table(position, dim, theta)
                    .iter()
                    .map(|(sin, cos)| (sin.to_bits(), cos.to_bits()))
                    .collect();
                assert_eq!(
                    got,
                    direct(position, dim, theta),
                    "{dim} {theta} at {position}"
                );
            }
        }
    }
}
