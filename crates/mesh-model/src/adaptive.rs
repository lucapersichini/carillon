//! Opt-in, process-local decisions separate from decoded-weight residency.
use crate::{ExpertCacheKey, Result};
use mesh_engine::gated::{GatedExpert, GatedKernel};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, time::Instant};
mod plan;
use plan::Plan;

#[derive(Clone, Debug)]
pub struct AdaptiveConfig {
    /// Explicit consent to blocked floating-point reassociation. Off by default.
    pub allow_reassociation: bool,
    pub max_decisions: usize,
    /// Aggregate logical retained index/operation payload; excludes weights/RSS.
    pub plan_payload_budget: usize,
    /// Conservative logical construction envelope, not an allocator/RSS limit.
    pub build_payload_budget: usize,
    pub max_plan_records: usize,
    pub max_candidate_bytes: usize,
    pub workspace_budget: usize,
    /// Cold numerical-probe/timing admission only, not synchronous preemption.
    pub calibration_ms: u32,
}
impl Default for AdaptiveConfig {
    fn default() -> Self {
        Self {
            allow_reassociation: false,
            max_decisions: 1024,
            plan_payload_budget: 64 * 1024 * 1024,
            build_payload_budget: 128 * 1024 * 1024,
            max_plan_records: 262144,
            max_candidate_bytes: 32 * 1024 * 1024,
            workspace_budget: 1024 * 1024,
            calibration_ms: 100,
        }
    }
}
impl AdaptiveConfig {
    fn validate(&self) -> Result<()> {
        if !(1..=4096).contains(&self.max_decisions)
            || self.plan_payload_budget > 128 * 1024 * 1024
            || self.build_payload_budget > 256 * 1024 * 1024
            || !(1..=1_048_576).contains(&self.max_plan_records)
            || self.max_candidate_bytes > 256 * 1024 * 1024
            || !(16..=64 * 1024 * 1024).contains(&self.workspace_budget)
            || self.calibration_ms > 1000
        {
            return Err("invalid adaptive resource limits".into());
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdaptiveChoice {
    Faer,
    BlockCse,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AdaptiveMetrics {
    pub decision_hits: u64,
    pub decision_misses: u64,
    pub selections: u64,
    pub calibrations: u64,
    pub sample_rejections: u64,
    pub probe_rejections: u64,
    pub budget_rejections: u64,
    pub decision_evictions: u64,
    pub plan_evictions: u64,
    pub plan_builds: u64,
    pub plan_build_ns: u64,
    pub plan_rebuilds: u64,
    pub plan_hits: u64,
    pub faer_calls: u64,
    pub cse_calls: u64,
    pub cse_fallbacks: u64,
    pub entries: usize,
    pub plan_bytes: usize,
    pub peak_plan_bytes: usize,
    pub cold_selection_ns: u64,
}
struct Decision {
    choice: AdaptiveChoice,
    plan: Option<Plan>,
    used: u64,
}
pub(crate) struct State {
    config: AdaptiveConfig,
    context: [u8; 32],
    entries: HashMap<ExpertCacheKey, Decision>,
    tick: u64,
    metrics: AdaptiveMetrics,
    #[cfg(test)]
    pub(crate) test_cse_win: bool,
}
fn inc(value: &mut u64) {
    *value = value.saturating_add(1);
}
fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(&a, &b)| {
            a.is_finite()
                && b.is_finite()
                && (f64::from(a) - f64::from(b)).abs() <= 1e-5 + 2e-4 * f64::from(a).abs()
        })
}
fn choose(paired: &[[f64; 2]]) -> bool {
    paired.len() == 3
        && paired
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite() && *v > 0.) && p[1] < 0.9 * p[0])
}
fn cpu_features() -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        u8::from(std::is_x86_feature_detected!("avx2"))
            | u8::from(std::is_x86_feature_detected!("fma")) << 1
            | u8::from(std::is_x86_feature_detected!("avx512f")) << 2
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}
impl State {
    pub(crate) fn new(model: [u8; 32], config: AdaptiveConfig) -> Result<Self> {
        config.validate()?;
        let mut entries = HashMap::new();
        entries.try_reserve(config.max_decisions)?;
        let mut h = Sha256::new();
        h.update(b"mesh-adaptive-swiglu-v1/faer=0.24.4/f32/row-major/vector/seq");
        h.update(model);
        h.update(std::env::consts::ARCH.as_bytes());
        h.update([cpu_features()]);
        h.update(format!("{config:?}").as_bytes());
        Ok(Self {
            config,
            context: h.finalize().into(),
            entries,
            tick: 0,
            metrics: AdaptiveMetrics::default(),
            #[cfg(test)]
            test_cse_win: false,
        })
    }
    pub(crate) fn context(&self) -> [u8; 32] {
        self.context
    }
    pub(crate) fn metrics(&self) -> AdaptiveMetrics {
        self.metrics
    }
    pub(crate) fn decision(&self, key: ExpertCacheKey) -> Option<AdaptiveChoice> {
        self.entries.get(&key).map(|d| d.choice)
    }
    fn faer(&mut self, expert: &GatedExpert, x: &[f32]) -> Result<Vec<f32>> {
        inc(&mut self.metrics.faer_calls);
        Ok(expert.execute_with_kernel(x, self.config.workspace_budget, GatedKernel::Faer)?)
    }
    fn release_plan(&mut self, plan: Option<Plan>) {
        if let Some(p) = plan {
            self.metrics.plan_bytes -= p.bytes();
        }
    }
    fn admit(&mut self, exclude: ExpertCacheKey, bytes: usize) -> Result<()> {
        if bytes > self.config.plan_payload_budget {
            return Err("adaptive plan retention budget".into());
        }
        while self.metrics.plan_bytes > self.config.plan_payload_budget - bytes {
            let key = self
                .entries
                .iter()
                .filter(|(k, d)| **k != exclude && d.plan.is_some())
                .min_by_key(|(_, d)| d.used)
                .map(|(k, _)| *k)
                .ok_or("adaptive plan accounting invariant")?;
            let p = self.entries.get_mut(&key).and_then(|d| d.plan.take());
            self.release_plan(p);
            inc(&mut self.metrics.plan_evictions);
        }
        self.metrics.plan_bytes += bytes;
        self.metrics.peak_plan_bytes = self.metrics.peak_plan_bytes.max(self.metrics.plan_bytes);
        Ok(())
    }
    fn build(&mut self, expert: &GatedExpert) -> Option<Plan> {
        inc(&mut self.metrics.plan_builds);
        let start = Instant::now();
        let result = Plan::compile(expert, &self.config);
        self.metrics.plan_build_ns = self
            .metrics
            .plan_build_ns
            .saturating_add(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
        match result {
            Ok(p) => Some(p),
            Err(_) => {
                inc(&mut self.metrics.budget_rejections);
                None
            }
        }
    }
    fn select(&mut self, expert: &GatedExpert, x: &[f32]) -> Result<Decision> {
        inc(&mut self.metrics.selections);
        let faer = || Decision {
            choice: AdaptiveChoice::Faer,
            plan: None,
            used: self.tick,
        };
        if !self.config.allow_reassociation
            || self.config.calibration_ms == 0
            || self.config.plan_payload_budget == 0
            || self.config.build_payload_budget == 0
        {
            return Ok(faer());
        }
        if expert.payload_bytes()? > self.config.max_candidate_bytes {
            inc(&mut self.metrics.budget_rejections);
            return Ok(faer());
        }
        let (total, hits) = plan::sample(expert);
        if total == 0 || hits * 4 < total {
            inc(&mut self.metrics.sample_rejections);
            return Ok(faer());
        }
        let Some(plan) = self.build(expert) else {
            return Ok(Decision {
                choice: AdaptiveChoice::Faer,
                plan: None,
                used: self.tick,
            });
        };
        if plan.executed() > plan.requested() / 2 {
            inc(&mut self.metrics.sample_rejections);
            return Ok(Decision {
                choice: AdaptiveChoice::Faer,
                plan: None,
                used: self.tick,
            });
        }
        inc(&mut self.metrics.calibrations);
        let start = Instant::now();
        let limit = std::time::Duration::from_millis(u64::from(self.config.calibration_ms));
        for shift in 0..4 {
            if start.elapsed() >= limit {
                return Ok(Decision {
                    choice: AdaptiveChoice::Faer,
                    plan: None,
                    used: self.tick,
                });
            }
            let mut values = Vec::new();
            if shift != 0 {
                if values.try_reserve_exact(x.len()).is_err() {
                    inc(&mut self.metrics.budget_rejections);
                    return Ok(Decision {
                        choice: AdaptiveChoice::Faer,
                        plan: None,
                        used: self.tick,
                    });
                }
                values.extend(
                    (0..x.len()).map(|i| ((i * 17 + shift * 13 + 3) % 101) as f32 / 101. - 0.5),
                );
            }
            let probe = if shift == 0 { x } else { &values };
            let baseline = match expert.execute_with_kernel(
                probe,
                self.config.workspace_budget,
                GatedKernel::Faer,
            ) {
                Ok(y) => y,
                Err(_) => {
                    inc(&mut self.metrics.probe_rejections);
                    return Ok(Decision {
                        choice: AdaptiveChoice::Faer,
                        plan: None,
                        used: self.tick,
                    });
                }
            };
            match plan.execute(expert, probe, self.config.workspace_budget) {
                Ok(y) if close(&baseline, &y) => {}
                _ => {
                    inc(&mut self.metrics.probe_rejections);
                    return Ok(Decision {
                        choice: AdaptiveChoice::Faer,
                        plan: None,
                        used: self.tick,
                    });
                }
            }
        }
        #[cfg(test)]
        if self.test_cse_win {
            return Ok(Decision {
                choice: AdaptiveChoice::BlockCse,
                plan: Some(plan),
                used: self.tick,
            });
        }
        let warm = Instant::now();
        std::hint::black_box(expert.execute_with_kernel(
            x,
            self.config.workspace_budget,
            GatedKernel::Faer,
        )?);
        let iterations = (1. / (warm.elapsed().as_secs_f64() * 1000.))
            .ceil()
            .clamp(1., 32.) as usize;
        let mut paired = Vec::new();
        'rounds: for round in 0..3 {
            let mut totals = [0f64; 2];
            let order = if round % 2 == 0 {
                [0, 1, 1, 0]
            } else {
                [1, 0, 0, 1]
            };
            for backend in order {
                let t = Instant::now();
                for _ in 0..iterations {
                    if start.elapsed() >= limit {
                        break 'rounds;
                    }
                    std::hint::black_box(if backend == 0 {
                        expert.execute_with_kernel(
                            x,
                            self.config.workspace_budget,
                            GatedKernel::Faer,
                        )?
                    } else {
                        plan.execute(expert, x, self.config.workspace_budget)?
                    });
                }
                totals[backend] += t.elapsed().as_secs_f64() / iterations as f64;
            }
            paired.push([totals[0] / 2., totals[1] / 2.]);
        }
        Ok(if choose(&paired) {
            Decision {
                choice: AdaptiveChoice::BlockCse,
                plan: Some(plan),
                used: self.tick,
            }
        } else {
            Decision {
                choice: AdaptiveChoice::Faer,
                plan: None,
                used: self.tick,
            }
        })
    }
    /// Called only after the catalog obtained a verified immutable cache entry.
    pub(crate) fn execute(
        &mut self,
        key: ExpertCacheKey,
        expert: &GatedExpert,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        self.tick = self.tick.saturating_add(1);
        if let Some(entry) = self.entries.get_mut(&key) {
            inc(&mut self.metrics.decision_hits);
            entry.used = self.tick;
            if entry.choice == AdaptiveChoice::Faer {
                return self.faer(expert, x);
            }
            if let Some(plan) = entry.plan.as_ref() {
                inc(&mut self.metrics.plan_hits);
                inc(&mut self.metrics.cse_calls);
                match plan.execute(expert, x, self.config.workspace_budget) {
                    Ok(y) => return Ok(y),
                    Err(_) => {
                        entry.choice = AdaptiveChoice::Faer;
                        let plan = entry.plan.take();
                        self.release_plan(plan);
                        inc(&mut self.metrics.cse_fallbacks);
                        return self.faer(expert, x);
                    }
                }
            }
            // A plan-only eviction retains the choice. Rebuild indices, never
            // re-calibrate, and never retain an old activation or weight Arc.
            inc(&mut self.metrics.plan_rebuilds);
            let plan = self.build(expert);
            if let Some(plan) = plan {
                self.admit(key, plan.bytes())?;
                self.entries.get_mut(&key).ok_or("decision vanished")?.plan = Some(plan);
            } else {
                self.entries
                    .get_mut(&key)
                    .ok_or("decision vanished")?
                    .choice = AdaptiveChoice::Faer;
                return self.faer(expert, x);
            }
        } else {
            inc(&mut self.metrics.decision_misses);
            let start = Instant::now();
            let selected = self.select(expert, x);
            self.metrics.cold_selection_ns = self
                .metrics
                .cold_selection_ns
                .saturating_add(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
            let decision = selected?;
            if self.entries.len() >= self.config.max_decisions {
                let victim = self
                    .entries
                    .iter()
                    .min_by_key(|(_, d)| d.used)
                    .map(|(k, _)| *k)
                    .ok_or("decision accounting invariant")?;
                let old = self
                    .entries
                    .remove(&victim)
                    .ok_or("decision eviction failed")?;
                self.release_plan(old.plan);
                inc(&mut self.metrics.decision_evictions);
            }
            if let Some(plan) = decision.plan.as_ref() {
                self.admit(key, plan.bytes())?;
            }
            self.entries.insert(key, decision);
            self.metrics.entries = self.entries.len();
        }
        let entry = self
            .entries
            .get_mut(&key)
            .ok_or("missing prepared decision")?;
        if entry.choice == AdaptiveChoice::Faer {
            return self.faer(expert, x);
        }
        inc(&mut self.metrics.cse_calls);
        match entry.plan.as_ref().ok_or("missing prepared plan")?.execute(
            expert,
            x,
            self.config.workspace_budget,
        ) {
            Ok(y) => Ok(y),
            Err(_) => {
                entry.choice = AdaptiveChoice::Faer;
                let p = entry.plan.take();
                self.release_plan(p);
                inc(&mut self.metrics.cse_fallbacks);
                self.faer(expert, x)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_engine::Tensor;
    fn key() -> ExpertCacheKey {
        ExpertCacheKey::new(0, [7; 32], &["gate", "up", "down"]).unwrap()
    }
    fn expert(value: f32) -> GatedExpert {
        GatedExpert::new(
            Tensor::new(2, 2, vec![value; 4]).unwrap(),
            Tensor::new(2, 2, vec![value; 4]).unwrap(),
            Tensor::new(2, 2, vec![1.; 4]).unwrap(),
        )
        .unwrap()
    }
    #[test]
    fn timing_policy_requires_valid_margin_in_every_round() {
        assert!(choose(&[[10., 8.]; 3]));
        assert!(!choose(&[[10., 9.]; 3]));
        assert!(!choose(&[[10., 1.], [10., 1.], [10., 11.]]));
        assert!(!choose(&[[10., 1.]; 2]));
        assert!(!choose(&[[10., f64::NAN]; 3]));
        assert!(!choose(&[[0., 0.]; 3]));
    }
    #[test]
    fn synthetic_probe_failure_rejects_optimization_not_valid_actual_input() {
        let mut state = State::new(
            [1; 32],
            AdaptiveConfig {
                allow_reassociation: true,
                calibration_ms: 1000,
                ..Default::default()
            },
        )
        .unwrap();
        state.test_cse_win = true;
        assert_eq!(
            state.execute(key(), &expert(-f32::MAX), &[0., 0.]).unwrap(),
            [0., 0.]
        );
        assert_eq!(state.decision(key()), Some(AdaptiveChoice::Faer));
        assert_eq!(state.metrics.probe_rejections, 1);
        assert_eq!(state.metrics.plan_bytes, 0);
    }
    #[test]
    fn failed_cse_call_demotes_once_and_next_request_is_clean() {
        let mut state = State::new(
            [1; 32],
            AdaptiveConfig {
                allow_reassociation: true,
                calibration_ms: 1000,
                ..Default::default()
            },
        )
        .unwrap();
        state.test_cse_win = true;
        let expert = expert(0.5);
        state.execute(key(), &expert, &[0., 0.]).unwrap();
        assert_eq!(state.decision(key()), Some(AdaptiveChoice::BlockCse));
        assert!(
            state
                .execute(key(), &expert, &[f32::MAX, f32::MAX])
                .is_err()
        );
        assert_eq!(state.decision(key()), Some(AdaptiveChoice::Faer));
        assert_eq!(state.metrics.cse_fallbacks, 1);
        assert_eq!(state.metrics.plan_bytes, 0);
        state.execute(key(), &expert, &[0.1, 0.2]).unwrap();
        assert_eq!(state.metrics.calibrations, 1);
        assert_eq!(state.metrics.cse_fallbacks, 1);
    }
}
