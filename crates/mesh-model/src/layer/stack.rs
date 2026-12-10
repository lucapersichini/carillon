//! Nested completion keeps all layer K/V commits behind the final output gate.
use super::*;
use mesh_engine::{AttentionSession, EngineError, OutRows, QkvRows, QkvTokens};
/// The query, key and value rows of a one-token step of layer `n` (the first argument) from the layer-normalized input row,
/// for a caller that gets them from peers holding the rows of the three matrices (ADR 0075). It is shared (`Fn`): a caller
/// that keeps state puts it behind a lock.
pub type LayerQkv<'a> = dyn Fn(usize, &[f32]) -> Result<[Vec<f32>; 3]> + 'a;
/// The output projection of a one-token step of layer `n` (the first argument) from the attention context row, for a caller that
/// gets it from peers holding the rows of that matrix (ADR 0086).
pub type LayerOut<'a> = dyn Fn(usize, &[f32]) -> Result<Vec<f32>> + 'a;
/// The query, key and value rows of a chunk of several tokens, the prompt, of layer `n` (the first argument) from the layer-normalized
/// input rows laid out one after the other and their number, for a caller that gets them from peers holding the rows of the three
/// matrices (ADR 0089): the three vectors hold `tokens * width` values each, token after token.
pub type LayerQkvTokens<'a> = dyn Fn(usize, &[f32], usize) -> Result<[Vec<f32>; 3]> + 'a;
/// The whole attention of layer `n` (the first argument) for `tokens` rows (the fourth) of the layer-normalized input laid out one after the other (the third), when the session's
/// layer holds `start` positions (the second): the output rows of the layer, `tokens * width` values, for a caller that gets the attention from peers that hold the heads (ADR 0100).
/// The caller takes its cache back to `start` first, so that a step whose result was not kept leaves nothing behind. The layer's own K/V cache is not written or read; the
/// session only counts the positions, once the whole step has succeeded.
pub type LayerAttend<'a> = dyn Fn(usize, usize, &[f32], usize) -> Result<Vec<f32>> + 'a;
type TokenProvider<'a> = dyn FnMut(usize, &[TokenGroup], &Tensor) -> Result<Vec<Vec<f32>>> + 'a;
type GroupProvider<'a> = dyn FnMut(usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>> + 'a;
type Provider<'a> = dyn FnMut(usize, usize, &[f32]) -> Result<Vec<f32>> + 'a;
/// What finishes a layer once its attention is known: the layer's index, the layer, its input and its attention rows, and the budget (the experts, by rows or by token groups).
type Finisher<'a> = dyn FnMut(usize, &DecoderLayer, &Tensor, &Tensor, usize) -> Result<Tensor> + 'a;
/// OLMoE has 16 layers and Qwen3-30B-A3B 48; the bound is for a stack that is not a model.
const MAX_LAYERS: usize = 128;

pub struct DecoderStack {
    layers: Vec<DecoderLayer>,
}
pub struct DecoderStackSession<'a> {
    stack: &'a DecoderStack,
    sessions: Vec<DecoderSession<'a>>,
    capacity: usize,
    cache_bytes: usize,
}
fn sum(mut values: impl Iterator<Item = Result<usize>>) -> Result<usize> {
    values.try_fold(0_usize, |total, value| {
        total
            .checked_add(value?)
            .ok_or_else(|| "stack budget overflow".into())
    })
}
impl DecoderStack {
    pub fn new(layers: Vec<DecoderLayer>) -> Result<Self> {
        if layers.is_empty() || layers.len() > MAX_LAYERS {
            return Err("stack requires 1..128 layers".into());
        }
        let width = layers[0].router.cols();
        if layers.iter().any(|l| l.router.cols() != width) {
            return Err("stack layer widths disagree".into());
        }
        Ok(Self { layers })
    }
    /// Dense attention projections only; routing and expert providers retain
    /// their own policies. Exclusive borrow prevents changing live sessions.
    pub fn set_projection_kernel(&mut self, kernel: mesh_engine::ProjectionKernel) {
        for layer in &mut self.layers {
            layer.attention.set_projection_kernel(kernel);
        }
    }
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }
    /// Conservative sum accounts for staged outer-layer buffers in nested appends.
    /// Weights, input, persistent K/V and provider allocations remain separate.
    pub fn workspace_bytes(&self, rows: usize) -> Result<usize> {
        sum(self.layers.iter().map(|l| l.workspace_bytes(rows)))
    }
    pub fn cache_payload_bytes(&self, capacity: usize) -> Result<usize> {
        sum(self
            .layers
            .iter()
            .map(|l| Ok(l.attention.cache_payload_bytes(capacity)?)))
    }
    fn admit(&self, input: &Tensor, required: usize, budget: usize) -> Result<()> {
        if input.cols() != self.layers[0].router.cols() {
            return Err("stack input width mismatch".into());
        }
        if required > budget {
            return Err("stack workspace limit exceeded".into());
        }
        Ok(())
    }
    pub fn forward(
        &self,
        input: &Tensor,
        budget: usize,
        mut execute: impl FnMut(usize, usize, &[f32]) -> Result<Vec<f32>>,
    ) -> Result<Tensor> {
        self.admit(input, self.workspace_bytes(input.rows())?, budget)?;
        let mut current = None;
        for (index, layer) in self.layers.iter().enumerate() {
            let source = current.as_ref().unwrap_or(input);
            let next = layer.forward(source, budget, |id, x| execute(index, id, x))?;
            current = Some(next);
        }
        current.ok_or_else(|| "empty stack".into())
    }
    /// One new token for each of several sessions of this stack, advanced together: row `i` of `input` is the
    /// next token of `sessions[i]`. The dense projections of every layer run once over all rows, and the experts
    /// the tokens chose are asked for once per layer with the tokens that chose each (`execute`: layer, groups,
    /// the hidden rows). Returns the final hidden row of every token. Every session takes its K/V rows only when
    /// every layer has succeeded; an error leaves all of them unchanged. Each row is bit-identical to a step of
    /// that session alone when the dense projections and the provider give per-token results that do not depend
    /// on the other tokens (BF16 words, the reference kernel, one expert per token).
    pub fn append_batch(
        &self,
        sessions: &mut [&mut DecoderStackSession<'_>],
        input: &Tensor,
        budget: usize,
        mut execute: impl FnMut(usize, &[TokenGroup], &Tensor) -> Result<Vec<Vec<f32>>>,
    ) -> Result<Tensor> {
        self.append_batch_dyn(sessions, input, budget, &mut execute)
    }
    fn append_batch_dyn(
        &self,
        sessions: &mut [&mut DecoderStackSession<'_>],
        input: &Tensor,
        budget: usize,
        execute: &mut TokenProvider<'_>,
    ) -> Result<Tensor> {
        let rows = sessions.len();
        if rows == 0 || input.rows() != rows {
            return Err("batch needs one input row per session".into());
        }
        if sessions.iter().any(|s| !std::ptr::eq(s.stack, self)) {
            return Err("session of another stack".into());
        }
        self.admit(input, self.workspace_bytes(rows)?, budget)?;
        let mut current = Tensor::new(rows, input.cols(), input.data().to_vec())?;
        let mut pendings = Vec::new();
        pendings.try_reserve_exact(self.layers.len())?;
        for (index, layer) in self.layers.iter().enumerate() {
            layer.admit(&current, layer.workspace_bytes(rows)?, budget)?;
            let normalized = layer.input_norm.apply(&current, budget)?;
            let (attention, pending) = {
                let attention: Vec<&AttentionSession<'_>> = sessions
                    .iter()
                    .map(|s| &s.sessions[index].attention)
                    .collect();
                layer
                    .attention
                    .attend_next_tokens(&attention, &normalized, budget)?
            };
            current = layer.finish_tokens(&current, &attention, budget, |groups, hidden| {
                execute(index, groups, hidden)
            })?;
            pendings.push(pending);
        }
        // Every layer succeeded and every session had room: commit.
        for (index, pending) in pendings.iter().enumerate() {
            for (row, session) in sessions.iter_mut().enumerate() {
                session.sessions[index].attention.commit(pending, row)?;
            }
        }
        Ok(current)
    }
    /// All layers' context and aggregate payload are admitted before allocation.
    pub fn session(&self, capacity: usize, cache_budget: usize) -> Result<DecoderStackSession<'_>> {
        let cache_bytes = self.cache_payload_bytes(capacity)?;
        if cache_bytes > cache_budget {
            return Err("aggregate K/V cache budget exceeded".into());
        }
        let mut sessions = Vec::new();
        sessions.try_reserve_exact(self.layers.len())?;
        for layer in &self.layers {
            let bytes = layer.attention.cache_payload_bytes(capacity)?;
            sessions.push(layer.session(capacity, bytes)?);
        }
        Ok(DecoderStackSession {
            stack: self,
            sessions,
            capacity,
            cache_bytes,
        })
    }
}
impl DecoderStack {
    /// `session` for a run whose attention of every layer is computed by the owners of the heads (`append_grouped_attend`, `append_tokens_attend`, ADR 0100): the session
    /// holds no K/V (192 KiB a position for Qwen3-30B-A3B, allocated and never used before) and only counts the positions. `capacity` is checked as for `session`; a
    /// step that uses the layers' own attention (`append`, `append_grouped_with`...) is refused.
    pub fn attend_session(&self, capacity: usize) -> Result<DecoderStackSession<'_>> {
        let mut sessions = Vec::new();
        sessions.try_reserve_exact(self.layers.len())?;
        for layer in &self.layers {
            sessions.push(layer.detached_session(capacity)?);
        }
        Ok(DecoderStackSession {
            stack: self,
            sessions,
            capacity,
            cache_bytes: 0,
        })
    }
}
impl DecoderStackSession<'_> {
    pub fn len(&self) -> usize {
        self.sessions[0].len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn cache_payload_bytes(&self) -> usize {
        self.cache_bytes
    }
    pub fn layer_positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.sessions.iter().map(|s| s.len())
    }
    pub fn reset(&mut self) {
        for session in &mut self.sessions {
            session.reset();
        }
    }
    pub fn workspace_bytes(&self, rows: usize) -> Result<usize> {
        if self.sessions.iter().any(|s| s.len() != self.len()) {
            return Err("inconsistent stack cache positions".into());
        }
        sum(self.sessions.iter().map(|s| s.workspace_bytes(rows)))
    }
    /// Includes retained grouped result payloads across staged layers.
    pub fn grouped_workspace_bytes(&self, rows: usize) -> Result<usize> {
        self.workspace_bytes(rows)?
            .checked_add(sum(self
                .stack
                .layers
                .iter()
                .map(|l| grouped_workspace_extra(l.router.cols(), l.top_k)))?)
            .ok_or_else(|| "group stack workspace overflow".into())
    }
    /// Grouped provider owns bounded parallelism; all K/V commits remain transactional.
    pub fn append_grouped_with<T>(
        &mut self,
        input: &Tensor,
        budget: usize,
        execute: impl FnMut(usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
        finish: impl FnOnce(Tensor) -> Result<T>,
    ) -> Result<T> {
        self.append_grouped_with_qkv(input, budget, execute, None, finish)
    }
    /// `append_grouped_with`, where the query, key and value rows of every layer's one-token step come from `qkv` when it is
    /// given (a chunk of several tokens, the prompt, always uses the layers' own matrices). A failure of `qkv` fails the step
    /// and no K/V is committed.
    pub fn append_grouped_with_qkv<T>(
        &mut self,
        input: &Tensor,
        budget: usize,
        execute: impl FnMut(usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
        qkv: Option<&LayerQkv<'_>>,
        finish: impl FnOnce(Tensor) -> Result<T>,
    ) -> Result<T> {
        self.append_grouped_with_remote(input, budget, execute, qkv, None, finish)
    }
    /// `append_grouped_with_qkv`, where the output projection of every layer's one-token step also comes from `out` when it is
    /// given (ADR 0086). A failure of `qkv` or `out` fails the step and no K/V is committed.
    pub fn append_grouped_with_remote<T>(
        &mut self,
        input: &Tensor,
        budget: usize,
        execute: impl FnMut(usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
        qkv: Option<&LayerQkv<'_>>,
        out: Option<&LayerOut<'_>>,
        finish: impl FnOnce(Tensor) -> Result<T>,
    ) -> Result<T> {
        self.append_grouped_with_prompt(input, budget, execute, qkv, None, out, finish)
    }
    /// `append_grouped_with_remote`, where the query, key and value rows of every layer's chunk of several tokens (the prompt) come
    /// from `qkv_tokens` when it is given (ADR 0089). A failure of `qkv`, `qkv_tokens` or `out` fails the step and no K/V is committed.
    #[allow(clippy::too_many_arguments)]
    pub fn append_grouped_with_prompt<T>(
        &mut self,
        input: &Tensor,
        budget: usize,
        mut execute: impl FnMut(usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
        qkv: Option<&LayerQkv<'_>>,
        qkv_tokens: Option<&LayerQkvTokens<'_>>,
        out: Option<&LayerOut<'_>>,
        finish: impl FnOnce(Tensor) -> Result<T>,
    ) -> Result<T> {
        self.stack
            .admit(input, self.grouped_workspace_bytes(input.rows())?, budget)?;
        append_grouped_layers(
            &mut self.sessions,
            0,
            input,
            budget,
            &mut execute,
            qkv,
            qkv_tokens,
            out,
            finish,
        )
    }
    /// Takes every layer's position count back to `len` (the rows of a pass that were not accepted, ADR 0100).
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        if len > self.len() {
            return Err("cannot truncate beyond the length".into());
        }
        for session in &mut self.sessions {
            session.attention.truncate(len)?;
        }
        Ok(())
    }
    /// `append_grouped_with_prompt`, where the attention of every layer is computed by `attend` (ADR 0100) and the layer's own matrices and cache are not used. The input
    /// may be one token or a chunk. A failure fails the step; positions are counted only when the whole step has succeeded.
    pub fn append_grouped_attend<T>(
        &mut self,
        input: &Tensor,
        budget: usize,
        mut execute: impl FnMut(usize, &[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
        attend: &LayerAttend<'_>,
        finish: impl FnOnce(Tensor) -> Result<T>,
    ) -> Result<T> {
        self.stack
            .admit(input, self.grouped_workspace_bytes(input.rows())?, budget)?;
        let mut finisher = |index: usize,
                            layer: &DecoderLayer,
                            input: &Tensor,
                            attention: &Tensor,
                            budget: usize| {
            layer.finish_grouped(input, attention, budget, |ids, x| execute(index, ids, x))
        };
        append_attend_layers(
            &mut self.sessions,
            0,
            input,
            budget,
            &mut finisher,
            attend,
            finish,
        )
    }
    /// `append_grouped_attend` where the experts of the rows are asked together: once a layer, each expert any row chose with the rows that chose it (`TokenGroup`), as a batch
    /// of sessions does (ADR 0100). The pass of several tokens of a verification costs the experts once a layer, not once a row.
    pub fn append_tokens_attend<T>(
        &mut self,
        input: &Tensor,
        budget: usize,
        mut execute_tokens: impl FnMut(usize, &[TokenGroup], &Tensor) -> Result<Vec<Vec<f32>>>,
        attend: &LayerAttend<'_>,
        finish: impl FnOnce(Tensor) -> Result<T>,
    ) -> Result<T> {
        self.stack
            .admit(input, self.grouped_workspace_bytes(input.rows())?, budget)?;
        let mut finisher = |index: usize,
                            layer: &DecoderLayer,
                            input: &Tensor,
                            attention: &Tensor,
                            budget: usize| {
            layer.finish_tokens(input, attention, budget, |groups, hidden| {
                execute_tokens(index, groups, hidden)
            })
        };
        append_attend_layers(
            &mut self.sessions,
            0,
            input,
            budget,
            &mut finisher,
            attend,
            finish,
        )
    }
    /// Cache/positions commit only if every layer succeeds. External provider
    /// side effects are not rolled back, and no work is implicitly retried.
    pub fn append(
        &mut self,
        input: &Tensor,
        budget: usize,
        execute: impl FnMut(usize, usize, &[f32]) -> Result<Vec<f32>>,
    ) -> Result<Tensor> {
        self.append_with(input, budget, execute, Ok)
    }
    /// Final downstream work must succeed before any cache commits. Its memory
    /// and side effects are caller-owned, outside the stack workspace budget.
    pub fn append_with<T>(
        &mut self,
        input: &Tensor,
        budget: usize,
        mut execute: impl FnMut(usize, usize, &[f32]) -> Result<Vec<f32>>,
        finish: impl FnOnce(Tensor) -> Result<T>,
    ) -> Result<T> {
        self.stack
            .admit(input, self.workspace_bytes(input.rows())?, budget)?;
        append_layers(&mut self.sessions, 0, input, budget, &mut execute, finish)
    }
}
fn append_attend_layers<T>(
    sessions: &mut [DecoderSession<'_>],
    index: usize,
    input: &Tensor,
    budget: usize,
    finisher: &mut Finisher<'_>,
    attend: &LayerAttend<'_>,
    finish: impl FnOnce(Tensor) -> Result<T>,
) -> Result<T> {
    let (first, rest) = sessions
        .split_first_mut()
        .ok_or("empty stack continuation")?;
    let layer = first.layer;
    layer.admit(input, first.workspace_bytes(input.rows())?, budget)?;
    let normalized = {
        let _span = mesh_engine::profile::span(mesh_engine::profile::Phase::InputNorm);
        layer.input_norm.apply(input, budget)?
    };
    let rows = normalized.rows();
    let attention = {
        let _span = mesh_engine::profile::span(mesh_engine::profile::Phase::Attend);
        attend(index, first.attention.len(), normalized.data(), rows)?
    };
    let attention = Tensor::new(rows, input.cols(), attention)?;
    let output = finisher(index, layer, input, &attention, budget)?;
    let result = if rest.is_empty() {
        finish(output)
    } else {
        append_attend_layers(rest, index + 1, &output, budget, finisher, attend, finish)
    };
    if result.is_ok() {
        first.attention.advance(rows)?;
    }
    result
}

fn append_layers<T>(
    sessions: &mut [DecoderSession<'_>],
    index: usize,
    input: &Tensor,
    budget: usize,
    execute: &mut Provider<'_>,
    finish: impl FnOnce(Tensor) -> Result<T>,
) -> Result<T> {
    let (first, rest) = sessions
        .split_first_mut()
        .ok_or("empty stack continuation")?;
    let layer = first.layer;
    layer.admit(input, first.workspace_bytes(input.rows())?, budget)?;
    let normalized = layer.input_norm.apply(input, budget)?;
    first
        .attention
        .append_with(&normalized, budget, |attention| {
            let output = layer.finish(input, &attention, budget, |id, x| execute(index, id, x))?;
            if rest.is_empty() {
                finish(output)
            } else {
                append_layers(rest, index + 1, &output, budget, execute, finish)
            }
        })
}

#[allow(clippy::too_many_arguments)]
fn append_grouped_layers<T>(
    sessions: &mut [DecoderSession<'_>],
    index: usize,
    input: &Tensor,
    budget: usize,
    execute: &mut GroupProvider<'_>,
    qkv: Option<&LayerQkv<'_>>,
    qkv_tokens: Option<&LayerQkvTokens<'_>>,
    out: Option<&LayerOut<'_>>,
    finish: impl FnOnce(Tensor) -> Result<T>,
) -> Result<T> {
    let (first, rest) = sessions
        .split_first_mut()
        .ok_or("empty stack continuation")?;
    let layer = first.layer;
    layer.admit(input, first.workspace_bytes(input.rows())?, budget)?;
    let normalized = {
        let _span = mesh_engine::profile::span(mesh_engine::profile::Phase::InputNorm);
        layer.input_norm.apply(input, budget)?
    };
    let source = qkv.map(|provider| {
        move |row: &[f32]| -> mesh_engine::Result<[Vec<f32>; 3]> {
            provider(index, row).map_err(|error| EngineError::Provider(error.to_string()))
        }
    });
    let chunk_source = qkv_tokens.map(|provider| {
        move |rows: &[f32], tokens: usize| -> mesh_engine::Result<[Vec<f32>; 3]> {
            provider(index, rows, tokens).map_err(|error| EngineError::Provider(error.to_string()))
        }
    });
    let projected = out.map(|provider| {
        move |context: &[f32]| -> mesh_engine::Result<Vec<f32>> {
            provider(index, context).map_err(|error| EngineError::Provider(error.to_string()))
        }
    });
    first.attention.append_with_prompt(
        &normalized,
        budget,
        source.as_ref().map(|f| f as &QkvRows<'_>),
        chunk_source.as_ref().map(|f| f as &QkvTokens<'_>),
        projected.as_ref().map(|f| f as &OutRows<'_>),
        |attention| {
            let output =
                layer.finish_grouped(input, &attention, budget, |ids, x| execute(index, ids, x))?;
            if rest.is_empty() {
                finish(output)
            } else {
                append_grouped_layers(
                    rest,
                    index + 1,
                    &output,
                    budget,
                    execute,
                    qkv,
                    qkv_tokens,
                    out,
                    finish,
                )
            }
        },
    )
}

#[cfg(test)]
#[path = "stack_tests.rs"]
mod tests;
