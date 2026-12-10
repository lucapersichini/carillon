//! A layer's attention split by heads (ADR 0100): the query heads `query_start .. query_start + query_heads` of the layer, with the key and value heads they read, as a layer of
//! their own, and the columns of the output matrix that read those heads back. The output of every shard for the same input rows, added up, is the output of the whole layer:
//! the context of a head depends on that head's query, key and value alone, and the output matrix is a sum over the heads. The sum is not the whole matrix's dot product in
//! the order of its terms, so it equals it to the rounding of f32, not to the bit; it is the same for the same shards, in the same order.
use super::*;

/// The heads one shard of an attention layer serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadRange {
    pub query_start: usize,
    pub query_heads: usize,
    pub kv_start: usize,
    pub kv_heads: usize,
}

impl AttentionConfig {
    /// The heads of shard `shard` of `shards`: an equal number of query heads, in order, that read whole key/value heads (a shard of fewer heads than a group sits inside one group; a
    /// shard of more holds whole groups). A layer whose heads do not split that way is refused.
    pub fn head_range(&self, shard: usize, shards: usize) -> Result<HeadRange> {
        let ok = shards >= 1
            && shard < shards
            && self.kv_heads >= 1
            && self.query_heads.is_multiple_of(shards)
            && self.query_heads.is_multiple_of(self.kv_heads);
        if !ok {
            return Err(EngineError::InvalidConfig(
                "the heads do not split into equal shards",
            ));
        }
        let per = self.query_heads / shards;
        let group = self.query_heads / self.kv_heads;
        let (kv_start, kv_heads) = if per <= group {
            if !group.is_multiple_of(per) {
                return Err(EngineError::InvalidConfig(
                    "a shard of heads must sit inside a group of the key and value heads",
                ));
            }
            (shard * per / group, 1)
        } else {
            if !per.is_multiple_of(group) {
                return Err(EngineError::InvalidConfig(
                    "a shard of heads must hold whole groups of the key and value heads",
                ));
            }
            (shard * per / group, per / group)
        };
        Ok(HeadRange {
            query_start: shard * per,
            query_heads: per,
            kv_start,
            kv_heads,
        })
    }
}

/// Rows `start .. start + count` of a row-major matrix of `cols` columns.
fn rows_of<T: Copy>(data: &[T], cols: usize, start: usize, count: usize) -> Vec<T> {
    data[start * cols..(start + count) * cols].to_vec()
}

/// Columns `start .. start + count` of every row of a row-major matrix of `rows` x `cols`.
fn columns_of<T: Copy>(data: &[T], rows: usize, cols: usize, start: usize, count: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(rows * count);
    for row in 0..rows {
        out.extend_from_slice(&data[row * cols + start..row * cols + start + count]);
    }
    out
}

impl RmsNorm {
    /// The same norm again. Only for a norm that is applied to each head on its own (Qwen3): one over the whole projection (OLMoE) cannot be split by heads.
    fn for_shard(&self, head: usize) -> Result<Self> {
        if self.weights.len() != head {
            return Err(EngineError::InvalidConfig(
                "a query or key norm over the whole projection cannot be split by heads",
            ));
        }
        Self::new(self.weights.clone(), self.epsilon)
    }
}

impl CausalAttention {
    /// Shard `shard` of `shards` of the layer whose four row-major F32 matrices, in [query, key, value, output] order, are given.
    pub fn shard_f32(
        config: AttentionConfig,
        weights: &[Tensor; 4],
        query_norm: Option<&RmsNorm>,
        key_norm: Option<&RmsNorm>,
        shard: usize,
        shards: usize,
    ) -> Result<Self> {
        let range = config.head_range(shard, shards)?;
        let head = Self::shard_head(&config, weights[0].rows())?;
        let hidden = weights[0].cols();
        let (q, k, v, o) = (&weights[0], &weights[1], &weights[2], &weights[3]);
        if o.cols() != q.rows() || o.rows() != hidden {
            return Err(EngineError::InvalidConfig("output matrix geometry"));
        }
        let parts = [
            Tensor::new(
                range.query_heads * head,
                hidden,
                rows_of(
                    q.data(),
                    hidden,
                    range.query_start * head,
                    range.query_heads * head,
                ),
            )?,
            Tensor::new(
                range.kv_heads * head,
                hidden,
                rows_of(
                    k.data(),
                    hidden,
                    range.kv_start * head,
                    range.kv_heads * head,
                ),
            )?,
            Tensor::new(
                range.kv_heads * head,
                hidden,
                rows_of(
                    v.data(),
                    hidden,
                    range.kv_start * head,
                    range.kv_heads * head,
                ),
            )?,
            Tensor::new(
                hidden,
                range.query_heads * head,
                columns_of(
                    o.data(),
                    hidden,
                    o.cols(),
                    range.query_start * head,
                    range.query_heads * head,
                ),
            )?,
        ];
        Self::new(
            Self::shard_config(&config, &range),
            parts,
            query_norm.map(|n| n.for_shard(head)).transpose()?,
            key_norm.map(|n| n.for_shard(head)).transpose()?,
        )
    }

    /// `shard_f32` for the original BF16 words. With a low-bit setting (`set_dense_lowbit`) the slices become copies as `new_bf16` makes them.
    #[cfg(feature = "bf16-cpu")]
    pub fn shard_bf16(
        config: AttentionConfig,
        weights: &[crate::bf16::Bf16Tensor; 4],
        query_norm: Option<&RmsNorm>,
        key_norm: Option<&RmsNorm>,
        shard: usize,
        shards: usize,
    ) -> Result<Self> {
        use crate::bf16::Bf16Tensor;
        let range = config.head_range(shard, shards)?;
        let head = Self::shard_head(&config, weights[0].rows())?;
        let hidden = weights[0].cols();
        let (q, k, v, o) = (
            weights[0].bits(),
            weights[1].bits(),
            weights[2].bits(),
            weights[3].bits(),
        );
        if weights[3].cols() != weights[0].rows() || weights[3].rows() != hidden {
            return Err(EngineError::InvalidConfig("output matrix geometry"));
        }
        let make = |rows: usize, cols: usize, words: Vec<u16>| {
            Bf16Tensor::new(rows, cols, words, rows * cols * 2)
        };
        let parts = [
            make(
                range.query_heads * head,
                hidden,
                rows_of(
                    &q,
                    hidden,
                    range.query_start * head,
                    range.query_heads * head,
                ),
            )?,
            make(
                range.kv_heads * head,
                hidden,
                rows_of(&k, hidden, range.kv_start * head, range.kv_heads * head),
            )?,
            make(
                range.kv_heads * head,
                hidden,
                rows_of(&v, hidden, range.kv_start * head, range.kv_heads * head),
            )?,
            make(
                hidden,
                range.query_heads * head,
                columns_of(
                    &o,
                    hidden,
                    weights[3].cols(),
                    range.query_start * head,
                    range.query_heads * head,
                ),
            )?,
        ];
        Self::new_bf16(
            Self::shard_config(&config, &range),
            parts,
            query_norm.map(|n| n.for_shard(head)).transpose()?,
            key_norm.map(|n| n.for_shard(head)).transpose()?,
        )
    }

    fn shard_head(config: &AttentionConfig, query_rows: usize) -> Result<usize> {
        if config.query_heads == 0 || !query_rows.is_multiple_of(config.query_heads) {
            return Err(EngineError::InvalidConfig("query rows and heads"));
        }
        Ok(query_rows / config.query_heads)
    }

    fn shard_config(config: &AttentionConfig, range: &HeadRange) -> AttentionConfig {
        AttentionConfig {
            query_heads: range.query_heads,
            kv_heads: range.kv_heads,
            rope_theta: config.rope_theta,
            max_positions: config.max_positions,
        }
    }
}
