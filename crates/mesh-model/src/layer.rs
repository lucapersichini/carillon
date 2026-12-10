//! Pre-norm attention/residual and routed FFN/residual, batch one, CPU reference.
use crate::{
    Result, SparseOutput, TokenGroup, execute_sparse, execute_sparse_grouped_with,
    execute_sparse_tokens_with, grouped_workspace_extra, sparse_workspace_bytes,
};
use mesh_engine::{
    AttentionSession, CausalAttention, RmsNorm, Tensor, add_residual, gated::RoutingNormalization,
};
mod stack;
pub use stack::{
    DecoderStack, DecoderStackSession, LayerAttend, LayerOut, LayerQkv, LayerQkvTokens,
};

pub struct DecoderLayer {
    attention: CausalAttention,
    input_norm: RmsNorm,
    post_norm: RmsNorm,
    router: Tensor,
    /// The router transposed once, for the side-by-side projection of the decode step (ADR 0088).
    router_t: Vec<f32>,
    top_k: usize,
    normalization: RoutingNormalization,
}
pub struct DecoderSession<'a> {
    layer: &'a DecoderLayer,
    attention: AttentionSession<'a>,
}
impl DecoderLayer {
    pub fn new(
        attention: CausalAttention,
        input_norm: RmsNorm,
        post_norm: RmsNorm,
        router: Tensor,
        top_k: usize,
        normalization: RoutingNormalization,
    ) -> Result<Self> {
        let h = attention.hidden_size();
        if input_norm.width() != h || post_norm.width() != h || router.cols() != h {
            return Err("decoder layer width mismatch".into());
        }
        sparse_workspace_bytes(&router, top_k)?;
        let router_t = mesh_engine::exact::transpose(router.data(), router.rows(), router.cols());
        Ok(Self {
            attention,
            input_norm,
            post_norm,
            router,
            router_t,
            top_k,
            normalization,
        })
    }
    fn workspace(&self, rows: usize, attention: usize) -> Result<usize> {
        let retained = rows
            .checked_mul(self.router.cols())
            .and_then(|n| n.checked_mul(6 * size_of::<f32>()))
            .ok_or("decoder workspace overflow")?;
        let sparse = sparse_workspace_bytes(&self.router, self.top_k)?;
        attention
            .checked_add(retained)
            .and_then(|n| n.checked_add(sparse))
            .ok_or_else(|| "decoder workspace overflow".into())
    }
    /// Conservative peak bound. Excludes weights, input, persistent K/V and
    /// provider loading/compute workspace; provider must admit its own resources.
    pub fn workspace_bytes(&self, rows: usize) -> Result<usize> {
        self.workspace(rows, self.attention.workspace_bytes(rows)?)
    }
    fn admit(&self, input: &Tensor, required: usize, budget: usize) -> Result<()> {
        if input.cols() != self.router.cols() {
            return Err("decoder input width mismatch".into());
        }
        if required > budget {
            return Err("decoder workspace limit exceeded".into());
        }
        Ok(())
    }
    pub fn forward(
        &self,
        input: &Tensor,
        budget: usize,
        execute: impl FnMut(usize, &[f32]) -> Result<Vec<f32>>,
    ) -> Result<Tensor> {
        self.admit(input, self.workspace_bytes(input.rows())?, budget)?;
        let normalized = self.input_norm.apply(input, budget)?;
        let attention = self.attention.forward(&normalized, 0, budget)?;
        self.finish(input, &attention, budget, execute)
    }
    fn finish(
        &self,
        input: &Tensor,
        attention: &Tensor,
        budget: usize,
        mut execute: impl FnMut(usize, &[f32]) -> Result<Vec<f32>>,
    ) -> Result<Tensor> {
        self.finish_sparse(input, attention, budget, |router, x| {
            execute_sparse(
                router,
                x,
                self.top_k,
                self.normalization,
                budget,
                &mut execute,
            )
        })
    }
    fn finish_grouped(
        &self,
        input: &Tensor,
        attention: &Tensor,
        budget: usize,
        mut execute: impl FnMut(&[usize], &[f32]) -> Result<Vec<Vec<f32>>>,
    ) -> Result<Tensor> {
        self.finish_sparse(input, attention, budget, |router, x| {
            execute_sparse_grouped_with(
                router,
                Some(&self.router_t),
                x,
                self.top_k,
                self.normalization,
                budget,
                &mut execute,
            )
        })
    }
    /// `finish` for one token of each of several sessions (row `t` of `input` and `attention`): the experts the
    /// tokens chose are asked for once, with the tokens that chose each (`execute_sparse_tokens_with`, routed on the transpose of the router like the single token).
    fn finish_tokens(
        &self,
        input: &Tensor,
        attention: &Tensor,
        budget: usize,
        mut execute: impl FnMut(&[TokenGroup], &Tensor) -> Result<Vec<Vec<f32>>>,
    ) -> Result<Tensor> {
        let residual = add_residual(input, attention, budget)?;
        let hidden = self.post_norm.apply(&residual, budget)?;
        let sparse = execute_sparse_tokens_with(
            &self.router,
            Some(&self.router_t),
            &hidden,
            self.top_k,
            self.normalization,
            budget,
            |groups| execute(groups, &hidden),
        )?;
        let h = input.cols();
        let mut output = Vec::new();
        output.try_reserve_exact(input.data().len())?;
        for (r, sparse) in residual.data().chunks_exact(h).zip(sparse) {
            for (base, value) in r.iter().zip(sparse.output) {
                let total = base + value;
                if !total.is_finite() {
                    return Err("nonfinite decoder residual".into());
                }
                output.push(total);
            }
        }
        Ok(Tensor::new(input.rows(), h, output)?)
    }
    fn finish_sparse(
        &self,
        input: &Tensor,
        attention: &Tensor,
        budget: usize,
        mut dispatch: impl FnMut(&Tensor, &[f32]) -> Result<SparseOutput>,
    ) -> Result<Tensor> {
        let (residual, hidden) = {
            let _span = mesh_engine::profile::span(mesh_engine::profile::Phase::ResidualPostNorm);
            let residual = add_residual(input, attention, budget)?;
            let hidden = self.post_norm.apply(&residual, budget)?;
            (residual, hidden)
        };
        let mut output = Vec::new();
        output.try_reserve_exact(input.data().len())?;
        let h = input.cols();
        for (x, r) in hidden
            .data()
            .chunks_exact(h)
            .zip(residual.data().chunks_exact(h))
        {
            let sparse = dispatch(&self.router, x)?;
            let _combine = mesh_engine::profile::span(mesh_engine::profile::Phase::Combine);
            if mesh_engine::exact::reference() {
                for (base, value) in r.iter().zip(sparse.output) {
                    let total = base + value;
                    if !total.is_finite() {
                        return Err("nonfinite decoder residual".into());
                    }
                    output.push(total);
                }
            } else {
                // The same sums without a test inside the loop: a non-finite total is found after (ADR 0088).
                let start = output.len();
                output.extend(
                    r.iter()
                        .zip(&sparse.output)
                        .map(|(base, value)| base + value),
                );
                if !output[start..].iter().all(|total| total.is_finite()) {
                    return Err("nonfinite decoder residual".into());
                }
            }
        }
        Ok(Tensor::new(input.rows(), h, output)?)
    }
    pub fn session(&self, capacity: usize, cache_budget: usize) -> Result<DecoderSession<'_>> {
        Ok(DecoderSession {
            layer: self,
            attention: self.attention.session(capacity, cache_budget)?,
        })
    }
    /// A session that holds no K/V and only counts positions, for a layer whose attention is computed by the owners of the heads (ADR 0100).
    pub fn detached_session(&self, capacity: usize) -> Result<DecoderSession<'_>> {
        Ok(DecoderSession {
            layer: self,
            attention: self.attention.detached_session(capacity)?,
        })
    }
}
impl DecoderSession<'_> {
    pub fn len(&self) -> usize {
        self.attention.len()
    }
    pub fn is_empty(&self) -> bool {
        self.attention.is_empty()
    }
    pub fn capacity(&self) -> usize {
        self.attention.capacity()
    }
    pub fn cache_payload_bytes(&self) -> usize {
        self.attention.payload_bytes()
    }
    pub fn reset(&mut self) {
        self.attention.reset();
    }
    pub fn workspace_bytes(&self, rows: usize) -> Result<usize> {
        self.layer
            .workspace(rows, self.attention.workspace_bytes(rows)?)
    }
    /// Any error preserves K/V/position. Already executed provider work is not
    /// undone or replayed, even if an error occurs on a later token.
    pub fn append(
        &mut self,
        input: &Tensor,
        budget: usize,
        execute: impl FnMut(usize, &[f32]) -> Result<Vec<f32>>,
    ) -> Result<Tensor> {
        self.layer
            .admit(input, self.workspace_bytes(input.rows())?, budget)?;
        let normalized = self.layer.input_norm.apply(input, budget)?;
        self.attention
            .append_with(&normalized, budget, |attention| {
                self.layer.finish(input, &attention, budget, execute)
            })
    }
}

#[cfg(test)]
#[path = "layer_tests.rs"]
mod tests;
