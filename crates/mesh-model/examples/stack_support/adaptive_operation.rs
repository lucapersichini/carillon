//! Benchmark-only immutable per-expert selection. Calibration is never a token-path operation.
use super::{blocks::Expert, reuse::Weights};
use mesh_engine::gated::{GatedExpert, GatedKernel};
use mesh_model::Result;
use serde_json::{Value, json};
use std::{collections::HashSet, hint::black_box, time::Instant};

/// At most 3 matrices * 4 column positions * 16 rows * 32 weights = 24 KiB
/// of logical coefficient reads. A negative sample is a performance decision,
/// not proof that the entire model contains no duplicates.
pub fn sample_reuse(w: &Weights) -> (usize, usize) {
    let mut seen = HashSet::new();
    let (mut total, mut hits) = (0, 0);
    for (matrix, m) in [&w.gate, &w.up, &w.down].iter().enumerate() {
        let scope = usize::from(matrix == 2);
        let chunks = m.cols.div_ceil(32);
        let positions = chunks.min(4);
        let rows = m.rows.min(16);
        for position in 0..positions {
            let block = if positions == 1 {
                0
            } else {
                position * (chunks - 1) / (positions - 1)
            };
            let start = block * 32;
            let end = (start + 32).min(m.cols);
            for row in 0..rows {
                let index = if rows == 1 {
                    0
                } else {
                    row * (m.rows - 1) / (rows - 1)
                };
                let bits: Vec<_> = m.data[index * m.cols + start..index * m.cols + end]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                total += 1;
                if !seen.insert((scope, start, bits)) {
                    hits += 1;
                }
            }
        }
    }
    (total, hits)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice {
    Faer,
    BlockCse,
}
impl Choice {
    pub fn name(self) -> &'static str {
        match self {
            Self::Faer => "faer",
            Self::BlockCse => "block-cse",
        }
    }
}
/// Require >10% improvement in every paired round, not the best sample.
pub fn choose(eligible: bool, validated: bool, paired: &[[f64; 2]]) -> Choice {
    if !eligible || !validated || paired.len() != 3 {
        return Choice::Faer;
    }
    if paired
        .iter()
        .all(|p| p.iter().all(|v| v.is_finite() && *v > 0.) && p[1] < 0.9 * p[0])
    {
        Choice::BlockCse
    } else {
        Choice::Faer
    }
}
fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(&a, &b)| {
            a.is_finite()
                && b.is_finite()
                && (f64::from(a) - f64::from(b)).abs() <= 1e-5 + 2e-4 * f64::from(a).abs()
        })
}
pub fn input(n: usize, shift: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 17 + shift * 13 + 3) % 101) as f32 / 101. - 0.5)
        .collect()
}
pub struct Prepared {
    native: GatedExpert,
    blocks: Option<Expert>,
    input_size: usize,
    budget: usize,
    choice: Choice,
    dispatch: fn(&Prepared, &[f32]) -> Result<Vec<f32>>,
    pub report: Value,
}
impl Prepared {
    pub fn build(w: &Weights, calibration_ms: f64) -> Result<Self> {
        assert!(calibration_ms.is_finite() && (0. ..=1000.).contains(&calibration_ms));
        let t = Instant::now();
        let native = w.native();
        let native_ms = t.elapsed().as_secs_f64() * 1000.;
        let t = Instant::now();
        let (sampled, hits) = if calibration_ms > 0. {
            sample_reuse(w)
        } else {
            (0, 0)
        };
        let sample_ms = t.elapsed().as_secs_f64() * 1000.;
        let sampled_candidate = sampled > 0 && hits * 4 >= sampled;
        let t = Instant::now();
        let blocks = sampled_candidate.then(|| Expert::compile(w, 32, true));
        let plan_ms = if blocks.is_some() {
            t.elapsed().as_secs_f64() * 1000.
        } else {
            0.
        };
        let c = blocks.as_ref().map(Expert::operation_counts);
        let bytes = blocks
            .as_ref()
            .map_or(0, |b| b.weight_bytes() + b.plan_bytes() + b.memo_bytes());
        let eligible = c.is_some_and(|c| c.requested > 0 && c.executed <= c.requested / 2)
            && bytes <= 64 * 1024 * 1024;
        let budget = native.workspace_bytes()?;
        let mut prepared = Self {
            native,
            blocks,
            input_size: w.gate.cols,
            budget,
            choice: Choice::Faer,
            dispatch: Self::faer,
            report: json!({}),
        };
        let t = Instant::now();
        let mut paired = Vec::new();
        let mut validated = false;
        let mut calls = 0usize;
        let mut iterations = 0;
        let mut reason = if calibration_ms == 0. {
            "calibration-disabled"
        } else if !sampled_candidate {
            "sampled-reuse-below-quarter"
        } else if !eligible {
            "structural-or-payload-gate"
        } else {
            "no-convincing-measured-win"
        };
        if eligible && calibration_ms > 0. {
            validated = true;
            for shift in 0..4 {
                if t.elapsed().as_secs_f64() * 1000. >= calibration_ms {
                    validated = false;
                    reason = "calibration-deadline";
                    break;
                }
                let x = input(w.gate.cols, shift);
                let gold =
                    prepared
                        .native
                        .execute_with_kernel(&x, budget, GatedKernel::Reference)?;
                if !close(&gold, &prepared.cse(&x)?) {
                    validated = false;
                    reason = "numerical-probe-rejected";
                    break;
                }
            }
            if validated {
                let x = input(w.gate.cols, 0);
                let warm = Instant::now();
                black_box(prepared.faer(&x)?);
                calls += 1;
                iterations = (1. / (warm.elapsed().as_secs_f64() * 1000.))
                    .ceil()
                    .clamp(1., 32.) as usize;
                'rounds: for round in 0..3 {
                    let order = if round % 2 == 0 {
                        [0, 1, 1, 0]
                    } else {
                        [1, 0, 0, 1]
                    };
                    let mut sums = [0f64; 2];
                    for method in order {
                        let slot = Instant::now();
                        for _ in 0..iterations {
                            // Admission bound only: a running synchronous kernel is not preempted.
                            if t.elapsed().as_secs_f64() * 1000. >= calibration_ms {
                                reason = "calibration-deadline";
                                break 'rounds;
                            }
                            black_box(if method == 0 {
                                prepared.faer(&x)?
                            } else {
                                prepared.cse(&x)?
                            });
                            calls += 1;
                        }
                        sums[method] += slot.elapsed().as_secs_f64() * 1000. / iterations as f64;
                    }
                    paired.push([sums[0] / 2., sums[1] / 2.]);
                }
            }
        }
        prepared.choice = choose(eligible, validated, &paired);
        if prepared.choice == Choice::BlockCse {
            reason = "three-paired-rounds-over-ten-percent";
        }
        prepared.dispatch = match prepared.choice {
            Choice::Faer => Self::faer,
            Choice::BlockCse => Self::cse,
        };
        let plan_built = prepared.blocks.is_some();
        if prepared.choice == Choice::Faer {
            prepared.blocks = None;
        }
        prepared.report = json!({"choice":prepared.choice.name(),"reason":reason,"block_width":32,"sampled_blocks":sampled,"sampled_hits":hits,"sample_ms":sample_ms,"sampled_candidate":sampled_candidate,"plan_built":plan_built,"cse_plan_retained":prepared.blocks.is_some(),"requested_block_dots":c.map(|c|c.requested),"unique_block_dots":c.map(|c|c.executed),"reused_fraction":c.map(|c|1.-c.executed as f64/c.requested as f64),"construction_extra_payload_bytes":bytes,"retained_extra_payload_bytes":if prepared.blocks.is_some() {bytes} else {0},"logical_extra_payload_limit_bytes":64*1024*1024,"eligible":eligible,"validated_probes":validated,"calibration_limit_ms":calibration_ms,"calibration_ms":t.elapsed().as_secs_f64()*1000.,"native_setup_ms":native_ms,"block_plan_setup_ms":plan_ms,"timed_calibration_calls":calls,"calibration_iterations":iterations,"paired_round_ms":paired});
        Ok(prepared)
    }
    pub fn choice(&self) -> Choice {
        self.choice
    }
    pub fn faer(&self, x: &[f32]) -> Result<Vec<f32>> {
        Ok(self
            .native
            .execute_with_kernel(x, self.budget, GatedKernel::Faer)?)
    }
    pub fn reference(&self, x: &[f32]) -> Result<Vec<f32>> {
        Ok(self
            .native
            .execute_with_kernel(x, self.budget, GatedKernel::Reference)?)
    }
    pub fn cse(&self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.input_size || x.iter().any(|v| !v.is_finite()) {
            return Err("invalid CSE input".into());
        }
        Ok(self
            .blocks
            .as_ref()
            .ok_or("CSE plan not retained")?
            .execute(x, true)
            .0)
    }
    pub fn execute(&self, x: &[f32]) -> Result<Vec<f32>> {
        // No clocks, hashing, duplicate scan, calibration or policy mutation here.
        (self.dispatch)(self, x)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_repetition_or_failed_accuracy_always_uses_faer() {
        assert_eq!(choose(false, true, &[[10., 1.]; 3]), Choice::Faer);
        assert_eq!(choose(true, false, &[[10., 1.]; 3]), Choice::Faer);
    }
    #[test]
    fn sampled_unique_control_avoids_plan_and_calibration() {
        let w = super::super::reuse::fixture(256, 512, "unique", 42);
        let p = Prepared::build(&w, 100.).unwrap();
        assert_eq!(p.choice(), Choice::Faer);
        assert_eq!(p.report["plan_built"], false);
        assert_eq!(p.report["sampled_blocks"], 192);
        assert_eq!(p.report["timed_calibration_calls"], 0);
    }
    #[test]
    fn bounded_sample_detects_repeated_blocks_without_full_scan() {
        let w = super::super::blocks::repeated_fixture(512, 1024);
        let (total, hits) = sample_reuse(&w);
        assert_eq!(total, 192);
        assert!(hits * 4 >= total);
    }
    #[test]
    fn wins_must_exceed_margin_in_all_three_rounds() {
        assert_eq!(choose(true, true, &[[10., 9.]; 3]), Choice::Faer);
        assert_eq!(
            choose(true, true, &[[10., 1.], [10., 1.], [10., 11.]]),
            Choice::Faer
        );
        assert_eq!(choose(true, true, &[[10., 8.]; 3]), Choice::BlockCse);
    }
    #[test]
    fn invalid_or_incomplete_timing_fails_closed() {
        for bad in [f64::NAN, f64::INFINITY, 0., -1.] {
            assert_eq!(choose(true, true, &[[10., bad]; 3]), Choice::Faer);
        }
        assert_eq!(choose(true, true, &[[10., 1.]; 2]), Choice::Faer);
    }
    #[test]
    fn disabled_calibration_is_zero_probe_and_faer() {
        let w = super::super::blocks::repeated_fixture(64, 128);
        let p = Prepared::build(&w, 0.).unwrap();
        assert_eq!(p.choice(), Choice::Faer);
        assert_eq!(p.report["timed_calibration_calls"], 0);
        assert_eq!(p.report["sampled_blocks"], 0);
        assert_eq!(p.report["plan_built"], false);
        let x = input(64, 6);
        assert_eq!(p.execute(&x).unwrap(), p.faer(&x).unwrap());
    }
    #[test]
    fn unknown_inputs_are_not_reused_from_calibration() {
        let w = super::super::reuse::fixture(8, 16, "unique", 42);
        let p = Prepared::build(&w, 0.).unwrap();
        assert_ne!(
            p.execute(&input(8, 4)).unwrap(),
            p.execute(&input(8, 5)).unwrap()
        );
        assert!(p.execute(&[0.]).is_err());
    }
    #[test]
    fn repeated_execution_never_changes_policy_or_restarts_calibration() {
        let w = super::super::reuse::fixture(16, 32, "unique", 42);
        let p = Prepared::build(&w, 100.).unwrap();
        let before = p.report.clone();
        for shift in 4..8 {
            assert_eq!(
                p.execute(&input(16, shift)).unwrap(),
                p.faer(&input(16, shift)).unwrap()
            );
        }
        assert_eq!(p.report, before);
        assert_eq!(p.choice(), Choice::Faer);
    }
}
