//! Deterministic logical-time behavioral trace, not a hardware benchmark.
use mesh_scheduler::online::{
    CostKey, DecisionReason, Lane, Observations, StablePlanner, SwitchMargin,
};
use mesh_scheduler::{ExpertCost, Queues};
use std::time::{Duration, Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let context = [7; 32];
    let start = Instant::now();
    let mut book = Observations::new(Duration::from_millis(100))?;
    let key = |remote| CostKey {
        context,
        expert: 0,
        lane: if remote { Lane::Remote } else { Lane::Local },
    };
    book.observe(key(false), Duration::from_millis(10), start, start)?;
    book.observe(key(true), Duration::from_millis(8), start, start)?;
    let mut planner = StablePlanner::new(SwitchMargin {
        absolute: Duration::from_micros(500),
        relative_bps: 500,
    })?;
    let mut held = false;
    let mut switched = false;
    for (step, actual_ms) in [8, 9, 14, 10, 12, 12, 12, 20].into_iter().enumerate() {
        let now = start + Duration::from_millis(10 * (step as u64 + 1));
        let task = ExpertCost {
            expert: 0,
            local: book.estimate(key(false), now).map(|v| v.cost),
            remote: book.estimate(key(true), now).map(|v| v.cost),
        };
        let decision = planner.choose(context, &[task], Queues::default())?;
        let remote = decision.plan.remote()[0];
        held |= decision.reason == DecisionReason::HeldByMargin;
        switched |= decision.reason == DecisionReason::Switched;
        book.observe(key(remote), Duration::from_millis(actual_ms), now, now)?;
        println!(
            "{{\"synthetic_logical_time\":true,\"step\":{step},\"remote\":{remote},\"decision\":\"{:?}\",\"illustrative_elapsed_ms\":{actual_ms}}}",
            decision.reason
        );
    }
    if !held || !switched {
        return Err("trace did not exercise hysteresis and adaptation".into());
    }
    let now = start + Duration::from_millis(990);
    book.observe(key(false), Duration::from_millis(10), now, now)?;
    let task = ExpertCost {
        expert: 0,
        local: book.estimate(key(false), now).map(|v| v.cost),
        remote: book.estimate(key(true), now).map(|v| v.cost),
    };
    let decision = planner.choose(context, &[task], Queues::default())?;
    if decision.plan.remote()[0] || task.remote.is_some() {
        return Err("expired remote cost remained eligible".into());
    }
    println!(
        "{{\"synthetic_logical_time\":true,\"step\":8,\"expired_remote_excluded\":true,\"decision\":\"{:?}\"}}",
        decision.reason
    );
    let later = now + Duration::from_millis(100);
    let task = ExpertCost {
        expert: 0,
        local: book.estimate(key(false), later).map(|v| v.cost),
        remote: book.estimate(key(true), later).map(|v| v.cost),
    };
    if planner.choose(context, &[task], Queues::default()).is_ok() {
        return Err("expired costs produced a plan".into());
    }
    println!("{{\"synthetic_logical_time\":true,\"step\":9,\"all_expired_rejected\":true}}");
    Ok(())
}
