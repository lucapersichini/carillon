use super::*;
fn key() -> CostKey {
    CostKey {
        context: [1; 32],
        expert: 7,
        lane: Lane::Local,
    }
}
fn task(local: u64, remote: u64) -> ExpertCost {
    ExpertCost {
        expert: 7,
        local: Some(Duration::from_micros(local)),
        remote: Some(Duration::from_micros(remote)),
    }
}
#[test]
fn weighted_observations_include_variability_without_unbounded_history() {
    let at = Instant::now();
    let mut book = Observations::new(Duration::from_secs(1)).unwrap();
    book.observe(key(), Duration::from_micros(8), at, at)
        .unwrap();
    let next = at + Duration::from_millis(1);
    book.observe(key(), Duration::from_micros(24), next, next)
        .unwrap();
    let value = book.estimate(key(), next).unwrap();
    assert_eq!(
        (value.mean, value.deviation, value.cost, value.samples),
        (
            Duration::from_micros(12),
            Duration::from_micros(4),
            Duration::from_micros(16),
            2
        )
    );
    assert_eq!(book.len(), 1);
}
#[test]
fn exact_expiry_and_delayed_ingestion_do_not_refresh_old_work() {
    let at = Instant::now();
    let ttl = Duration::from_secs(1);
    let mut book = Observations::new(ttl).unwrap();
    book.observe(key(), Duration::from_millis(3), at, at)
        .unwrap();
    assert!(
        book.estimate(key(), at + ttl - Duration::from_nanos(1))
            .is_some()
    );
    assert!(book.estimate(key(), at + ttl).is_none());
    assert_eq!(
        book.observe(key(), Duration::from_millis(3), at, at + ttl),
        Err(ObservationError::Expired)
    );
    book.observe(key(), Duration::from_millis(5), at + ttl, at + ttl)
        .unwrap();
    let value = book.estimate(key(), at + ttl).unwrap();
    assert_eq!(value.samples, 1);
    assert_eq!(value.deviation, Duration::ZERO);
}
#[test]
fn invalid_future_duplicate_and_old_samples_leave_estimate_unchanged() {
    let at = Instant::now();
    let mut book = Observations::new(Duration::from_secs(1)).unwrap();
    book.observe(key(), Duration::from_millis(1), at, at)
        .unwrap();
    assert_eq!(
        book.observe(
            key(),
            Duration::from_millis(2),
            at + Duration::from_nanos(1),
            at
        ),
        Err(ObservationError::Future)
    );
    assert_eq!(
        book.observe(key(), Duration::from_millis(2), at, at),
        Err(ObservationError::OutOfOrder)
    );
    assert_eq!(
        book.observe(key(), Duration::from_secs(61), at, at),
        Err(ObservationError::InvalidSample)
    );
    assert_eq!(book.estimate(key(), at).unwrap().samples, 1);
    assert!(book.estimate(key(), at - Duration::from_nanos(1)).is_none());
    assert!(Observations::new(Duration::ZERO).is_err());
    assert!(Observations::new(Duration::from_secs(301)).is_err());
}
#[test]
fn contexts_experts_and_lanes_are_isolated_and_capacity_is_bounded() {
    let at = Instant::now();
    let mut book = Observations::new(Duration::from_secs(1)).unwrap();
    for expert in 0..MAX_OBSERVATIONS as u32 + 1 {
        let time = at + Duration::from_nanos(expert as u64);
        book.observe(
            CostKey { expert, ..key() },
            Duration::from_millis(1),
            time,
            time,
        )
        .unwrap();
    }
    let now = at + Duration::from_micros(1);
    assert_eq!(book.len(), MAX_OBSERVATIONS);
    assert!(book.estimate(CostKey { expert: 0, ..key() }, now).is_none());
    assert!(book.estimate(key(), now).is_some());
    assert!(
        book.estimate(
            CostKey {
                context: [2; 32],
                ..key()
            },
            now
        )
        .is_none()
    );
    assert!(
        book.estimate(
            CostKey {
                lane: Lane::Remote,
                ..key()
            },
            now
        )
        .is_none()
    );
}
#[test]
fn hysteresis_holds_small_changes_then_accepts_material_improvement() {
    let mut stable = StablePlanner::new(SwitchMargin {
        absolute: Duration::from_micros(500),
        relative_bps: 500,
    })
    .unwrap();
    let initial = stable
        .choose([1; 32], &[task(10_000, 8_000)], Queues::default())
        .unwrap();
    assert_eq!(initial.reason, DecisionReason::Initial);
    assert_eq!(initial.plan.remote(), &[true]);
    let equal = stable
        .choose([1; 32], &[task(7_500, 8_000)], Queues::default())
        .unwrap();
    assert_eq!(equal.reason, DecisionReason::HeldByMargin);
    assert_eq!(equal.plan.remote(), &[true]);
    let changed = stable
        .choose([1; 32], &[task(6_000, 8_000)], Queues::default())
        .unwrap();
    assert_eq!(changed.reason, DecisionReason::Switched);
    assert_eq!(changed.plan.remote(), &[false]);
    let unchanged = stable
        .choose([1; 32], &[task(6_100, 8_000)], Queues::default())
        .unwrap();
    assert_eq!(unchanged.reason, DecisionReason::Unchanged);
}
#[test]
fn hard_availability_overrides_margin_and_context_or_routes_reset_history() {
    let mut stable = StablePlanner::new(SwitchMargin {
        absolute: Duration::from_secs(60),
        relative_bps: 10_000,
    })
    .unwrap();
    stable
        .choose([1; 32], &[task(10, 8)], Queues::default())
        .unwrap();
    let forced = stable
        .choose(
            [1; 32],
            &[ExpertCost {
                remote: None,
                ..task(10, 8)
            }],
            Queues::default(),
        )
        .unwrap();
    assert_eq!(forced.reason, DecisionReason::Forced);
    assert_eq!(forced.plan.remote(), &[false]);
    assert_eq!(
        stable
            .choose([2; 32], &[task(10, 8)], Queues::default())
            .unwrap()
            .reason,
        DecisionReason::Initial
    );
    assert_eq!(
        stable
            .choose(
                [2; 32],
                &[ExpertCost {
                    expert: 8,
                    ..task(10, 8)
                }],
                Queues::default()
            )
            .unwrap()
            .reason,
        DecisionReason::Initial
    );
    assert!(
        StablePlanner::new(SwitchMargin {
            relative_bps: 10_001,
            ..SwitchMargin::default()
        })
        .is_err()
    );
}

#[test]
fn relative_margin_is_repriced_and_its_exact_boundary_holds() {
    let mut stable = StablePlanner::new(SwitchMargin {
        absolute: Duration::from_micros(1),
        relative_bps: 1000,
    })
    .unwrap();
    stable
        .choose([1; 32], &[task(10_000, 8_000)], Queues::default())
        .unwrap();
    let boundary = stable
        .choose([1; 32], &[task(7_200, 8_000)], Queues::default())
        .unwrap();
    assert_eq!(boundary.required_gain, Duration::from_micros(800));
    assert_eq!(boundary.reason, DecisionReason::HeldByMargin);
    let change = stable
        .choose([1; 32], &[task(7_199, 8_000)], Queues::default())
        .unwrap();
    assert_eq!(change.reason, DecisionReason::Switched);
}
