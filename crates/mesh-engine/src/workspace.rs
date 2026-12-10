//! Opt-in caller-owned f32 workspaces. Existing owned backend API stays usable.
use crate::*;

#[derive(Clone, Copy, Debug)]
pub enum WorkspaceMode {
    Buffered,
    Fused,
}

/// Separate trait: future device/quantized backends need not adopt f32 scratch.
pub trait WorkspaceBackend: ComputeBackend {
    fn execute_into(
        &self,
        expert: &ExpertWeights,
        input: &[f32],
        hidden: &mut [f32],
        output: &mut [f32],
    ) -> Result<()>;
    fn accumulate_into(
        &self,
        expert: &ExpertWeights,
        input: &[f32],
        weight: f32,
        hidden: &mut [f32],
        scratch: &mut [f32],
        output: &mut [f32],
    ) -> Result<()> {
        if !weight.is_finite() {
            return Err(EngineError::NonFinite("route weight"));
        }
        self.execute_into(expert, input, hidden, scratch)?;
        aggregate(output, scratch, weight)?;
        finite(output, "aggregate")
    }
}

pub struct InferenceWorkspace {
    input_size: usize,
    hidden_size: usize,
    experts: usize,
    routes: Vec<Route>,
    hidden: Vec<f32>,
    scratch: Vec<f32>,
    output: Vec<f32>,
}
impl InferenceWorkspace {
    pub fn required_bytes(config: &Config) -> Result<usize> {
        if config.experts == 0
            || config.input_size == 0
            || config.hidden_size == 0
            || config.top_k == 0
            || config.top_k > config.experts
        {
            return Err(EngineError::InvalidConfig("invalid workspace shape"));
        }
        add(
            mul(config.experts, size_of::<Route>())?,
            mul(
                add(config.hidden_size, mul(2, config.input_size)?)?,
                size_of::<f32>(),
            )?,
        )
    }
    /// Budget covers this workspace only, excluding model/inputs/backend packing/RSS.
    pub fn new(config: &Config, budget: usize) -> Result<Self> {
        let required = Self::required_bytes(config)?;
        if required > budget {
            return Err(EngineError::MemoryBudget { required, budget });
        }
        let mut routes = Vec::new();
        routes
            .try_reserve_exact(config.experts)
            .map_err(|_| EngineError::AllocationFailed)?;
        let workspace = Self {
            input_size: config.input_size,
            hidden_size: config.hidden_size,
            experts: config.experts,
            routes,
            hidden: vector_with(config.hidden_size, || 0.)?,
            scratch: vector_with(config.input_size, || 0.)?,
            output: vector_with(config.input_size, || 0.)?,
        };
        if workspace.payload_bytes() > budget {
            return Err(EngineError::MemoryBudget {
                required: workspace.payload_bytes(),
                budget,
            });
        }
        Ok(workspace)
    }
    /// Reserved Vec capacities, including padded Route elements; not allocator overhead.
    pub fn payload_bytes(&self) -> usize {
        self.routes.capacity() * size_of::<Route>()
            + (self.hidden.capacity() + self.scratch.capacity() + self.output.capacity())
                * size_of::<f32>()
    }
}
impl Model {
    /// Result borrows the caller workspace until its next exclusive use. No shared
    /// mutable scratch: concurrent calls need separate admitted workspaces.
    /// After Err buffers are partial/invalid; a later successful call resets them.
    pub fn infer_into<'a>(
        &self,
        input: &[f32],
        backend: &dyn WorkspaceBackend,
        workspace: &'a mut InferenceWorkspace,
        mode: WorkspaceMode,
    ) -> Result<&'a [f32]> {
        let c = &self.config;
        if workspace.input_size != c.input_size
            || workspace.hidden_size != c.hidden_size
            || workspace.experts != c.experts
        {
            return Err(EngineError::InvalidConfig("workspace/model mismatch"));
        }
        if input.len() != c.input_size {
            return Err(EngineError::DimensionMismatch {
                expected: c.input_size,
                actual: input.len(),
            });
        }
        finite(input, "input")?;
        workspace.routes.clear();
        for (expert, row) in self.router.data.chunks_exact(c.input_size).enumerate() {
            let weight = dot_reference(row, input);
            if !weight.is_finite() {
                return Err(EngineError::NonFinite("router logits"));
            }
            workspace.routes.push(Route { expert, weight });
        }
        select_routes_in_place(&mut workspace.routes, c.top_k);
        workspace.output.fill(0.);
        for route in &workspace.routes {
            let expert = self.storage.acquire(route.expert)?;
            match mode {
                WorkspaceMode::Buffered => {
                    backend.execute_into(
                        expert,
                        input,
                        &mut workspace.hidden,
                        &mut workspace.scratch,
                    )?;
                    aggregate(&mut workspace.output, &workspace.scratch, route.weight)?;
                }
                WorkspaceMode::Fused => backend.accumulate_into(
                    expert,
                    input,
                    route.weight,
                    &mut workspace.hidden,
                    &mut workspace.scratch,
                    &mut workspace.output,
                )?,
            }
        }
        finite(&workspace.output, "aggregated output")?;
        Ok(&workspace.output)
    }
}
fn check(e: &ExpertWeights, input: &[f32], hidden: &[f32], output: &[f32]) -> Result<()> {
    for (expected, actual) in [
        (e.input_size(), input.len()),
        (e.hidden_size(), hidden.len()),
        (e.input_size(), output.len()),
    ] {
        if expected != actual {
            return Err(EngineError::DimensionMismatch { expected, actual });
        }
    }
    finite(input, "input")
}
fn hidden_into(
    e: &ExpertWeights,
    input: &[f32],
    hidden: &mut [f32],
    dot: fn(&[f32], &[f32]) -> f32,
) -> Result<()> {
    for (i, row) in e.w1.data.chunks_exact(e.input_size()).enumerate() {
        let value = dot(row, input) + e.b1[i];
        if !value.is_finite() {
            return Err(EngineError::NonFinite("hidden activation"));
        }
        hidden[i] = value.max(0.);
    }
    Ok(())
}
fn execute_into(
    e: &ExpertWeights,
    input: &[f32],
    hidden: &mut [f32],
    output: &mut [f32],
    dot: fn(&[f32], &[f32]) -> f32,
) -> Result<()> {
    check(e, input, hidden, output)?;
    hidden_into(e, input, hidden, dot)?;
    for (i, row) in e.w2.data.chunks_exact(e.hidden_size()).enumerate() {
        output[i] = dot(row, hidden) + e.b2[i];
    }
    finite(output, "expert output")
}
fn accumulate_into(
    e: &ExpertWeights,
    input: &[f32],
    weight: f32,
    hidden: &mut [f32],
    output: &mut [f32],
    dot: fn(&[f32], &[f32]) -> f32,
) -> Result<()> {
    check(e, input, hidden, output)?;
    if !weight.is_finite() {
        return Err(EngineError::NonFinite("route weight"));
    }
    hidden_into(e, input, hidden, dot)?;
    for (i, row) in e.w2.data.chunks_exact(e.hidden_size()).enumerate() {
        let value = dot(row, hidden) + e.b2[i];
        if !value.is_finite() {
            return Err(EngineError::NonFinite("expert output"));
        }
        output[i] += weight * value;
    }
    finite(output, "aggregate")
}
macro_rules! implementation {
    ($backend:ty,$dot:ident) => {
        impl WorkspaceBackend for $backend {
            fn execute_into(
                &self,
                e: &ExpertWeights,
                x: &[f32],
                h: &mut [f32],
                out: &mut [f32],
            ) -> Result<()> {
                execute_into(e, x, h, out, $dot)
            }
            fn accumulate_into(
                &self,
                e: &ExpertWeights,
                x: &[f32],
                w: f32,
                h: &mut [f32],
                _scratch: &mut [f32],
                out: &mut [f32],
            ) -> Result<()> {
                accumulate_into(e, x, w, h, out, $dot)
            }
        }
    };
}
implementation!(ReferenceBackend, dot_reference);
implementation!(BlockedBackend, dot_blocked);
impl WorkspaceBackend for MatrixBackend {
    fn execute_into(
        &self,
        e: &ExpertWeights,
        x: &[f32],
        h: &mut [f32],
        out: &mut [f32],
    ) -> Result<()> {
        check(e, x, h, out)?;
        matrix::gemv_into(e.w1(), x, h)?;
        for (v, b) in h.iter_mut().zip(e.b1()) {
            *v += b;
            if !v.is_finite() {
                return Err(EngineError::NonFinite("hidden activation"));
            }
            *v = v.max(0.);
        }
        matrix::gemv_into(e.w2(), h, out)?;
        for (v, b) in out.iter_mut().zip(e.b2()) {
            *v += b;
        }
        finite(out, "expert output")
    }
    fn accumulate_into(
        &self,
        e: &ExpertWeights,
        x: &[f32],
        w: f32,
        h: &mut [f32],
        scratch: &mut [f32],
        out: &mut [f32],
    ) -> Result<()> {
        check(e, x, h, out)?;
        if scratch.len() != out.len() {
            return Err(EngineError::InvalidConfig("scratch shape"));
        }
        if !w.is_finite() {
            return Err(EngineError::NonFinite("route weight"));
        }
        matrix::gemv_into(e.w1(), x, h)?;
        for (v, b) in h.iter_mut().zip(e.b1()) {
            *v += b;
            if !v.is_finite() {
                return Err(EngineError::NonFinite("hidden activation"));
            }
            *v = v.max(0.);
        }
        matrix::gemv_into(e.w2(), h, scratch)?;
        // GEMM itself remains the mature kernel. This only combines its bias,
        // finite validation and weighted aggregation epilogue, not an FFN kernel.
        for ((sum, value), bias) in out.iter_mut().zip(scratch).zip(e.b2()) {
            let v = *value + bias;
            if !v.is_finite() {
                return Err(EngineError::NonFinite("expert output"));
            }
            *sum += w * v;
        }
        finite(out, "aggregate")
    }
}
#[cfg(test)]
mod tests;
