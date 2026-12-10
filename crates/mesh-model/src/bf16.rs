//! Original BF16 import without a full f32 decode or implicit quantization.
use crate::{Checkpoint, Result};
use mesh_engine::bf16::Bf16Tensor;
use safetensors::{Dtype, SafeTensors};
impl Checkpoint {
    /// Owned BF16 matrices; aggregate logical weight budget checked before
    /// allocating selected data. Retained source/parser/allocator are excluded.
    /// Only original BF16 is accepted; F32 is never rounded to fit this API.
    pub fn bf16_matrices(&self, names: &[&str], payload_limit: usize) -> Result<Vec<Bf16Tensor>> {
        if names.is_empty()
            || names.len() > 16
            || names.iter().any(|n| n.is_empty() || n.len() > 256)
        {
            return Err("invalid BF16 selection".into());
        }
        for (i, name) in names.iter().enumerate() {
            if names[..i].contains(name) {
                return Err("duplicate BF16 selection".into());
            }
        }
        let tensors = SafeTensors::deserialize(&self.bytes)?;
        let mut required = 0usize;
        for name in names {
            let v = tensors.tensor(name)?;
            if v.dtype() != Dtype::BF16 || v.shape().len() != 2 || v.shape().contains(&0) {
                return Err("nonempty rank-two original BF16 required".into());
            }
            required = required
                .checked_add(
                    v.shape()[0]
                        .checked_mul(v.shape()[1])
                        .and_then(|n| n.checked_mul(2))
                        .ok_or("BF16 size overflow")?,
                )
                .ok_or("BF16 budget overflow")?;
        }
        if required > payload_limit {
            return Err("BF16 payload limit exceeded".into());
        }
        let mut out = Vec::new();
        out.try_reserve_exact(names.len())?;
        for name in names {
            let v = tensors.tensor(name)?;
            let mut bits = Vec::new();
            bits.try_reserve_exact(v.data().len() / 2)?;
            bits.extend(
                v.data()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| u16::from_le_bytes(*b)),
            );
            out.push(Bf16Tensor::new(
                v.shape()[0],
                v.shape()[1],
                bits,
                payload_limit,
            )?);
        }
        Ok(out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{TensorView, serialize};
    use sha2::{Digest, Sha256};
    fn load(dtype: Dtype, shape: Vec<usize>, data: &[u8]) -> Checkpoint {
        let bytes = serialize([("w", TensorView::new(dtype, shape, data).unwrap())], None).unwrap();
        let sha = Sha256::digest(&bytes).into();
        Checkpoint::from_bytes(bytes, sha).unwrap()
    }
    #[test]
    fn original_words_and_aggregate_selection_budget_are_preserved() {
        let data = [0u16, 0x8000, 0x3f80, 1]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        let c = load(Dtype::BF16, vec![2, 2], &data);
        assert_eq!(
            c.bf16_matrices(&["w"], 8).unwrap()[0].bits().as_ref(),
            [0, 0x8000, 0x3f80, 1]
        );
        for names in [vec![], vec!["w", "w"], vec!["missing"], vec![""]] {
            assert!(c.bf16_matrices(&names, 100).is_err());
        }
        assert!(c.bf16_matrices(&["w"], 7).is_err());
        let bytes = serialize(
            [
                (
                    "a",
                    TensorView::new(Dtype::BF16, vec![2, 2], &data).unwrap(),
                ),
                (
                    "b",
                    TensorView::new(Dtype::BF16, vec![2, 2], &data).unwrap(),
                ),
            ],
            None,
        )
        .unwrap();
        let sha = Sha256::digest(&bytes).into();
        let c = Checkpoint::from_bytes(bytes, sha).unwrap();
        assert!(c.bf16_matrices(&["a", "b"], 15).is_err());
        assert_eq!(c.bf16_matrices(&["a", "b"], 16).unwrap().len(), 2);
    }
    #[test]
    fn f32_rank_and_nonfinite_are_not_silently_converted() {
        assert!(
            load(Dtype::F32, vec![1, 1], &1f32.to_le_bytes())
                .bf16_matrices(&["w"], 4)
                .is_err()
        );
        assert!(
            load(Dtype::BF16, vec![1], &[0, 0])
                .bf16_matrices(&["w"], 4)
                .is_err()
        );
        assert!(
            load(Dtype::BF16, vec![0, 1], &[])
                .bf16_matrices(&["w"], 4)
                .is_err()
        );
        assert!(
            load(Dtype::BF16, vec![1, 1], &[0x80, 0x7f])
                .bf16_matrices(&["w"], 4)
                .is_err()
        );
    }
    #[test]
    fn checksum_verified_bf16_bundle_executes_after_source_is_dropped() {
        use mesh_engine::{
            bf16::{Bf16GatedExpert, Bf16Kernel},
            gated::GatedExpert,
        };
        let data = [0x3c80u16; 6]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        let bytes = serialize(
            [
                (
                    "gate",
                    TensorView::new(Dtype::BF16, vec![2, 3], &data).unwrap(),
                ),
                (
                    "up",
                    TensorView::new(Dtype::BF16, vec![2, 3], &data).unwrap(),
                ),
                (
                    "down",
                    TensorView::new(Dtype::BF16, vec![3, 2], &data).unwrap(),
                ),
            ],
            None,
        )
        .unwrap();
        let sha = Sha256::digest(&bytes).into();
        let c = Checkpoint::from_bytes(bytes, sha).unwrap();
        let mut original = c.matrices(&["gate", "up", "down"], 72).unwrap();
        let d = original.pop().unwrap();
        let u = original.pop().unwrap();
        let g = original.pop().unwrap();
        let reference = GatedExpert::new(g, u, d).unwrap();
        let mut original = c.bf16_matrices(&["gate", "up", "down"], 36).unwrap();
        let d = original.pop().unwrap();
        let u = original.pop().unwrap();
        let g = original.pop().unwrap();
        let expert = Bf16GatedExpert::new(g, u, d, 36).unwrap();
        drop(c);
        let budget = expert.workspace_bytes().unwrap();
        let x = [0.25f32; 3];
        let gold = reference.execute(&x, budget).unwrap();
        for k in [Bf16Kernel::Auto, Bf16Kernel::Portable] {
            for (a, b) in expert.execute(&x, budget, k).unwrap().iter().zip(&gold) {
                assert!((a - b).abs() <= 1e-5 + 2e-4 * b.abs());
            }
        }
        assert_eq!(
            expert.payload_bytes().unwrap() * 2,
            reference.payload_bytes().unwrap()
        );
    }
}
