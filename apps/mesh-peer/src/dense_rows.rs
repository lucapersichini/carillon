//! Rows of a dense matrix that a peer serves besides its experts (row-sharded projections,
//! ADR 0066). Every output element is one independent dot product of one row with the input, so the
//! rows served by different peers join into exactly the projection a single peer would compute.
use mesh_engine::bf16::{Bf16Kernel, Bf16Tensor, expert_threads};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Matrix identifiers of the dense matrices that can be sharded.
pub mod matrix {
    /// The vocabulary projection (`lm_head`), rows indexed by token id.
    pub const VOCABULARY_HEAD: u32 = 0;
    /// First identifier of the attention rows: layer `l` has the query, key and value rows of its owner at `ATTENTION_QKV + l`
    /// (ADR 0075), stacked as one matrix.
    pub const ATTENTION_QKV: u32 = 16;
    /// The identifier of the stacked query, key and value rows of attention layer `layer`.
    pub fn attention_qkv(layer: usize) -> u32 {
        ATTENTION_QKV + layer as u32
    }
    /// First identifier of the output projection rows: layer `l` has the rows of the attention output matrix that its owner holds at
    /// `ATTENTION_OUT + l` (ADR 0086).
    pub const ATTENTION_OUT: u32 = 32;
    /// The identifier of the output projection rows of attention layer `layer`.
    pub fn attention_out(layer: usize) -> u32 {
        ATTENTION_OUT + layer as u32
    }
    /// First identifier of the prompt's query, key and value rows when they are split among more owners than the decode steps' are (ADR 0090):
    /// layer `l` has the rows of its owner at `ATTENTION_QKV_PROMPT + l`, stacked like those at `ATTENTION_QKV + l`.
    pub const ATTENTION_QKV_PROMPT: u32 = 48;
    /// The identifier of the prompt's stacked query, key and value rows of attention layer `layer`.
    pub fn attention_qkv_prompt(layer: usize) -> u32 {
        ATTENTION_QKV_PROMPT + layer as u32
    }
    /// The identifiers above are for a model of at most 16 layers (OLMoE: 16, 32 and 48 are the first of each family). A model of more layers has
    /// families as long as its layers rounded up to a multiple of 16 (`stride`): Qwen3-30B-A3B, 48 layers, has the attention rows at 48 to 95,
    /// the output rows at 96 to 143 and the prompt's rows at 144 to 191, none of them in another family or at the head (0). For 16 layers
    /// these are the identifiers above, so the peers of a model of 16 layers and the earlier campaigns are unchanged.
    pub fn stride(layers: usize) -> u32 {
        (layers.max(16).next_multiple_of(16)) as u32
    }
    /// `attention_qkv` for a model of `layers` layers.
    pub fn attention_qkv_of(layers: usize, layer: usize) -> u32 {
        stride(layers) + layer as u32
    }
    /// `attention_out` for a model of `layers` layers.
    pub fn attention_out_of(layers: usize, layer: usize) -> u32 {
        2 * stride(layers) + layer as u32
    }
    /// `attention_qkv_prompt` for a model of `layers` layers.
    pub fn attention_qkv_prompt_of(layers: usize, layer: usize) -> u32 {
        3 * stride(layers) + layer as u32
    }
}

/// Rows `[row_start, row_start + rows())` of dense matrix `matrix`, as the original BF16 words.
pub struct DenseRows {
    matrix: u32,
    row_start: usize,
    weights: Bf16Tensor,
    service: Service,
}
/// What serving the rows has cost so far, counted around the computation alone (not the network): the requests of one token and the
/// requests of several tokens apart.
#[derive(Default)]
struct Service {
    single_calls: AtomicU64,
    single_nanos: AtomicU64,
    multi_calls: AtomicU64,
    multi_tokens: AtomicU64,
    multi_nanos: AtomicU64,
}
/// The counters of `DenseRows::service`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServiceTotals {
    pub single_calls: u64,
    pub single_nanos: u64,
    pub multi_calls: u64,
    pub multi_tokens: u64,
    pub multi_nanos: u64,
}
impl DenseRows {
    pub fn new(matrix: u32, row_start: usize, weights: Bf16Tensor) -> Self {
        Self {
            matrix,
            row_start,
            weights,
            service: Service::default(),
        }
    }
    /// The calls served so far and the time the computation took in them (ADR 0090).
    pub fn service(&self) -> ServiceTotals {
        let s = &self.service;
        ServiceTotals {
            single_calls: s.single_calls.load(Ordering::Relaxed),
            single_nanos: s.single_nanos.load(Ordering::Relaxed),
            multi_calls: s.multi_calls.load(Ordering::Relaxed),
            multi_tokens: s.multi_tokens.load(Ordering::Relaxed),
            multi_nanos: s.multi_nanos.load(Ordering::Relaxed),
        }
    }
    pub fn matrix(&self) -> u32 {
        self.matrix
    }
    pub fn row_start(&self) -> usize {
        self.row_start
    }
    pub fn rows(&self) -> usize {
        self.weights.rows()
    }
    pub fn cols(&self) -> usize {
        self.weights.cols()
    }
    pub fn payload_bytes(&self) -> usize {
        self.weights.payload_bytes()
    }
    /// The held rows times each of `tokens` inputs laid out one after the other: for each token in order one value
    /// per row, each bit-identical to `project` of that token alone. The rows are read once for all the tokens.
    pub fn project_tokens(&self, input: &[f32], tokens: usize) -> io::Result<Vec<f32>> {
        let clock = Instant::now();
        let result = self
            .weights
            .project_tokens(
                input,
                tokens,
                tokens.saturating_mul(self.rows()).saturating_mul(4),
                Bf16Kernel::Auto,
                expert_threads(),
            )
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()));
        let s = &self.service;
        s.multi_calls.fetch_add(1, Ordering::Relaxed);
        s.multi_tokens.fetch_add(tokens as u64, Ordering::Relaxed);
        s.multi_nanos
            .fetch_add(clock.elapsed().as_nanos() as u64, Ordering::Relaxed);
        result
    }
    /// The held rows times `input`, one value per row in row order, on the process's expert thread
    /// count (the same default as experts: at most two, bounded by the CPUs available).
    pub fn project(&self, input: &[f32]) -> io::Result<Vec<f32>> {
        let clock = Instant::now();
        let result = self
            .weights
            .project_threads(
                input,
                self.rows().saturating_mul(4),
                Bf16Kernel::Auto,
                expert_threads(),
            )
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()));
        let s = &self.service;
        s.single_calls.fetch_add(1, Ordering::Relaxed);
        s.single_nanos
            .fetch_add(clock.elapsed().as_nanos() as u64, Ordering::Relaxed);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rows(count: usize, cols: usize) -> Bf16Tensor {
        let words: Vec<u16> = (0..count * cols)
            .map(|i| (((i as u32).wrapping_mul(2654435761) >> 16) as u16 & 0x807f) | 0x3c00)
            .collect();
        Bf16Tensor::new(count, cols, words, count * cols * 2).unwrap()
    }
    #[test]
    fn a_model_of_more_layers_has_longer_families_and_a_model_of_sixteen_keeps_the_identifiers() {
        for layers in 1..=16 {
            assert_eq!(matrix::stride(layers), 16);
            assert_eq!(
                (
                    matrix::attention_qkv_of(layers, 3),
                    matrix::attention_out_of(layers, 3),
                    matrix::attention_qkv_prompt_of(layers, 3)
                ),
                (
                    matrix::attention_qkv(3),
                    matrix::attention_out(3),
                    matrix::attention_qkv_prompt(3)
                )
            );
        }
        for layers in [17, 32, 48, 61, 64, 96] {
            let mut ids = vec![matrix::VOCABULARY_HEAD];
            ids.extend((0..layers).map(|l| matrix::attention_qkv_of(layers, l)));
            ids.extend((0..layers).map(|l| matrix::attention_out_of(layers, l)));
            ids.extend((0..layers).map(|l| matrix::attention_qkv_prompt_of(layers, l)));
            let mut sorted = ids.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), ids.len(), "{layers} layers");
        }
        assert_eq!(
            (
                matrix::attention_qkv_of(48, 0),
                matrix::attention_qkv_of(48, 47),
                matrix::attention_out_of(48, 0),
                matrix::attention_qkv_prompt_of(48, 47)
            ),
            (48, 95, 96, 191)
        );
    }
    #[test]
    fn the_identifiers_of_the_head_and_of_the_attention_rows_of_sixteen_layers_are_all_different() {
        let mut ids = vec![matrix::VOCABULARY_HEAD];
        ids.extend((0..16).map(matrix::attention_qkv));
        ids.extend((0..16).map(matrix::attention_out));
        ids.extend((0..16).map(matrix::attention_qkv_prompt));
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), ids.len());
        assert_eq!(
            (matrix::attention_out(0), matrix::attention_out(15)),
            (32, 47)
        );
        assert_eq!(
            (
                matrix::attention_qkv_prompt(0),
                matrix::attention_qkv_prompt(15)
            ),
            (48, 63)
        );
    }
    #[test]
    fn serving_rows_counts_the_calls_the_tokens_and_the_time_of_the_computation() {
        let held = DenseRows::new(matrix::attention_qkv(2), 0, rows(20, 64));
        assert_eq!(held.service(), ServiceTotals::default());
        let input: Vec<f32> = (0..64).map(|i| (i % 7) as f32 - 3.).collect();
        held.project(&input).unwrap();
        held.project(&input).unwrap();
        let five: Vec<f32> = input.iter().cycle().take(5 * 64).copied().collect();
        held.project_tokens(&five, 5).unwrap();
        let total = held.service();
        assert_eq!(
            (total.single_calls, total.multi_calls, total.multi_tokens),
            (2, 1, 5)
        );
        // A request that fails is counted too: it took the time it took.
        assert!(held.project(&input[..63]).is_err());
        assert_eq!(held.service().single_calls, 3);
    }
    #[test]
    fn rows_report_their_geometry_and_project_in_row_order() {
        let held = DenseRows::new(matrix::VOCABULARY_HEAD, 300, rows(20, 64));
        assert_eq!(
            (held.matrix(), held.row_start(), held.rows(), held.cols()),
            (0, 300, 20, 64)
        );
        assert_eq!(held.payload_bytes(), 20 * 64 * 2);
        let input: Vec<f32> = (0..64).map(|i| (i % 7) as f32 - 3.).collect();
        let out = held.project(&input).unwrap();
        assert_eq!(out.len(), 20);
        let single = rows(20, 64)
            .project_threads(&input, 80, Bf16Kernel::Auto, 1)
            .unwrap();
        assert_eq!(
            out.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            single.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        assert!(held.project(&input[..63]).is_err());
        assert!(held.project(&[f32::NAN; 64]).is_err());
    }
}
