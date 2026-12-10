//! Read-only structural census. Counts are opportunities, never speedup claims.
use crate::Result;
use mesh_engine::gated::GatedExpert;
use std::collections::HashSet;

#[derive(Clone, Copy, Debug)]
pub struct ReuseAuditLimits {
    pub decoded_bytes: usize,
    pub block_records: usize,
    /// Conservative logical census envelope, excluding source/decoded weights/RSS.
    pub census_bytes: usize,
}
impl Default for ReuseAuditLimits {
    fn default() -> Self {
        Self {
            decoded_bytes: 32 * 1024 * 1024,
            block_records: 262144,
            census_bytes: 256 * 1024 * 1024,
        }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReuseAudit {
    pub decoded_bytes: usize,
    pub rows: usize,
    pub storage_unique_rows: usize,
    pub operation_unique_rows: usize,
    pub blocks: usize,
    pub storage_unique_blocks: usize,
    pub operation_unique_blocks: usize,
    pub zero_blocks: usize,
    pub coefficients: usize,
    /// Sum of per-row exact scalar groups, not global unique scalar values.
    pub scalar_groups: usize,
    pub census_envelope_bytes: usize,
}
#[derive(Hash, Eq, PartialEq)]
struct Block {
    len: u8,
    bits: [u32; 32],
}
impl ReuseAuditLimits {
    pub(crate) fn admit(self, input: usize, hidden: usize) -> Result<(usize, usize)> {
        if !(1..=256 * 1024 * 1024).contains(&self.decoded_bytes)
            || !(1..=1_048_576).contains(&self.block_records)
            || !(1..=512 * 1024 * 1024).contains(&self.census_bytes)
        {
            return Err("invalid reuse audit limits".into());
        }
        let calculate = || {
            let bytes = input.checked_mul(hidden)?.checked_mul(12)?;
            let blocks = hidden
                .checked_mul(input.div_ceil(32))?
                .checked_mul(2)?
                .checked_add(input.checked_mul(hidden.div_ceil(32))?)?;
            let rows = hidden.checked_mul(2)?.checked_add(input)?;
            let envelope = blocks
                .checked_mul(768)?
                .checked_add(bytes)?
                .checked_add(rows.checked_mul(128)?)?;
            Some((bytes, blocks, envelope))
        };
        let (bytes, blocks, envelope) = calculate().ok_or("audit size overflow")?;
        if input == 0
            || hidden == 0
            || bytes > self.decoded_bytes
            || blocks > self.block_records
            || envelope > self.census_bytes
        {
            return Err("reuse audit resource admission".into());
        }
        Ok((blocks, envelope))
    }
}

/// Exact f32 bits after supported checkpoint decoding; signed zero stays distinct.
/// Gate/up share the input scope; down uses a separate nonlinear hidden scope.
/// No cross-expert operation reuse or timing is inferred.
pub fn audit_expert_reuse(expert: &GatedExpert, limits: ReuseAuditLimits) -> Result<ReuseAudit> {
    let (gate, up, down) = expert.matrices();
    let (blocks, envelope) = limits.admit(gate.cols(), gate.rows())?;
    let rows = 2 * gate.rows() + down.rows();
    let mut storage_rows = HashSet::new();
    let mut operation_rows = HashSet::new();
    let mut storage_blocks = HashSet::new();
    let mut operation_blocks = HashSet::new();
    storage_rows.try_reserve(rows)?;
    operation_rows.try_reserve(rows)?;
    storage_blocks.try_reserve(blocks)?;
    operation_blocks.try_reserve(blocks)?;
    let mut scalars = HashSet::new();
    scalars.try_reserve(gate.cols().max(down.cols()))?;
    let (mut scalar_groups, mut zero_blocks) = (0, 0);
    for (matrix, scope) in [(gate, false), (up, false), (down, true)] {
        for row in matrix.data().chunks_exact(matrix.cols()) {
            let mut bits = Vec::new();
            bits.try_reserve_exact(row.len())?;
            bits.extend(row.iter().map(|v| v.to_bits()));
            let mut copy = Vec::new();
            copy.try_reserve_exact(bits.len())?;
            copy.extend_from_slice(&bits);
            storage_rows.insert(bits);
            operation_rows.insert((scope, copy));
            scalars.clear();
            scalars.extend(row.iter().map(|v| v.to_bits()));
            scalar_groups += scalars.len();
            for (offset, values) in row.chunks(32).enumerate() {
                let make = || {
                    let mut bits = [0; 32];
                    for (out, v) in bits.iter_mut().zip(values) {
                        *out = v.to_bits();
                    }
                    Block {
                        len: values.len() as u8,
                        bits,
                    }
                };
                zero_blocks += usize::from(values.iter().all(|v| *v == 0.));
                storage_blocks.insert(make());
                operation_blocks.insert((scope, offset * 32, make()));
            }
        }
    }
    Ok(ReuseAudit {
        decoded_bytes: expert.payload_bytes()?,
        rows,
        storage_unique_rows: storage_rows.len(),
        operation_unique_rows: operation_rows.len(),
        blocks,
        storage_unique_blocks: storage_blocks.len(),
        operation_unique_blocks: operation_blocks.len(),
        zero_blocks,
        coefficients: expert.payload_bytes()? / 4,
        scalar_groups,
        census_envelope_bytes: envelope,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_engine::Tensor;
    fn expert(input: usize, hidden: usize, values: Vec<f32>) -> GatedExpert {
        let m = || Tensor::new(hidden, input, values.clone()).unwrap();
        GatedExpert::new(m(), m(), Tensor::new(input, hidden, values).unwrap()).unwrap()
    }
    #[test]
    fn storage_equality_does_not_imply_equal_operations_or_inputs() {
        let a =
            audit_expert_reuse(&expert(64, 1, vec![1.; 64]), ReuseAuditLimits::default()).unwrap();
        assert_eq!(
            (a.rows, a.storage_unique_rows, a.operation_unique_rows),
            (66, 2, 2)
        );
        assert_eq!(
            (a.blocks, a.storage_unique_blocks, a.operation_unique_blocks),
            (68, 2, 3)
        );
        assert_eq!((a.coefficients, a.scalar_groups), (192, 66));
    }
    #[test]
    fn signed_zero_and_tail_length_are_not_collapsed() {
        let mut values = vec![0.; 33];
        values[0] = -0.;
        let a = audit_expert_reuse(&expert(33, 1, values), ReuseAuditLimits::default()).unwrap();
        assert_eq!((a.storage_unique_blocks, a.operation_unique_blocks), (3, 4));
        assert_eq!(a.zero_blocks, a.blocks);
    }
    #[test]
    fn unique_control_and_admission_failures() {
        let e = expert(2, 2, vec![1., 2., 3., 4.]);
        let a = audit_expert_reuse(&e, ReuseAuditLimits::default()).unwrap();
        assert_eq!(
            (a.blocks, a.storage_unique_blocks, a.operation_unique_blocks),
            (6, 2, 4)
        );
        for limit in [
            ReuseAuditLimits {
                decoded_bytes: 1,
                ..Default::default()
            },
            ReuseAuditLimits {
                block_records: 1,
                ..Default::default()
            },
            ReuseAuditLimits {
                census_bytes: 1,
                ..Default::default()
            },
            ReuseAuditLimits {
                block_records: 0,
                ..Default::default()
            },
        ] {
            assert!(audit_expert_reuse(&e, limit).is_err());
        }
        assert!(ReuseAuditLimits::default().admit(usize::MAX, 2).is_err());
    }
    #[test]
    fn no_repeated_rows_or_blocks_does_not_mean_no_scalar_groups() {
        let m = |values| Tensor::new(2, 2, values).unwrap();
        let e = GatedExpert::new(
            m(vec![1., 1., 2., 2.]),
            m(vec![3., 3., 4., 4.]),
            m(vec![5., 5., 6., 6.]),
        )
        .unwrap();
        let a = audit_expert_reuse(&e, ReuseAuditLimits::default()).unwrap();
        assert_eq!(
            (a.rows, a.storage_unique_rows, a.operation_unique_rows),
            (6, 6, 6)
        );
        assert_eq!(
            (a.blocks, a.storage_unique_blocks, a.operation_unique_blocks),
            (6, 6, 6)
        );
        assert_eq!((a.coefficients, a.scalar_groups), (12, 6));
    }
}
