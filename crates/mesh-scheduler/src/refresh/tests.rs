use super::*;
fn candidate(expert: u32, age: Option<u64>) -> Candidate {
    Candidate {
        expert,
        remote: true,
        age: age.map(Duration::from_secs),
    }
}
fn grant(policy: &mut Policy, candidates: &[Candidate], now: Instant) -> Grant {
    let Admission::Ready(grant) = policy.admit([1; 32], candidates, now).unwrap() else {
        panic!("expected admission")
    };
    grant
}
#[test]
fn missing_first_then_oldest_without_repeating_failed_targets() {
    let now = Instant::now();
    let mut p = Policy::new([1; 32], Config::default(), now).unwrap();
    let candidates = [
        candidate(4, Some(9)),
        candidate(1, Some(6)),
        candidate(2, None),
        candidate(0, Some(1)),
    ];
    for (step, expected) in [2, 4, 1].into_iter().enumerate() {
        let at = now + Duration::from_millis(step as u64 * 10);
        assert_eq!(grant(&mut p, &candidates, at).candidate.expert, expected);
        p.finish(at + Duration::from_millis(1)).unwrap(); // success/failure both charged
    }
    assert!(matches!(
        p.admit([1; 32], &candidates, now + Duration::from_secs(1))
            .unwrap(),
        Admission::Skipped(Skip::NoDueCandidate)
    ));
    assert_eq!(p.usage().attempts, 3);
    assert_eq!(p.usage().wall_time, Duration::from_millis(3));
}
#[test]
fn deterministic_ties_and_exact_age_boundary() {
    let now = Instant::now();
    let mut p = Policy::new([1; 32], Config::default(), now).unwrap();
    let candidates = [
        candidate(2, Some(5)),
        Candidate {
            remote: false,
            ..candidate(2, Some(5))
        },
        candidate(3, Some(4)),
    ];
    let chosen = grant(&mut p, &candidates, now);
    assert!(!chosen.candidate.remote);
    p.finish(now).unwrap();
    assert!(grant(&mut p, &candidates, now).candidate.remote);
}
#[test]
fn time_budget_charges_overrun_and_resets_only_at_window_boundary() {
    let now = Instant::now();
    let mut p = Policy::new(
        [1; 32],
        Config {
            wall_budget: Duration::from_millis(10),
            ..Config::default()
        },
        now,
    )
    .unwrap();
    let candidates = [candidate(1, None), candidate(2, None)];
    assert_eq!(
        grant(&mut p, &candidates, now).timeout,
        Duration::from_millis(10)
    );
    p.finish(now + Duration::from_millis(11)).unwrap();
    assert_eq!(p.usage().wall_time, Duration::from_millis(11));
    assert!(matches!(
        p.admit([1; 32], &candidates, now + Duration::from_secs(29))
            .unwrap(),
        Admission::Skipped(Skip::WallBudgetExhausted)
    ));
    assert_eq!(
        grant(&mut p, &candidates, now + Duration::from_secs(30))
            .candidate
            .expert,
        1
    );
}
#[test]
fn attempt_budget_pending_guard_and_remaining_deadline() {
    let now = Instant::now();
    let mut p = Policy::new(
        [1; 32],
        Config {
            max_attempts: 2,
            ..Config::default()
        },
        now,
    )
    .unwrap();
    let candidates = [candidate(1, None), candidate(2, None), candidate(3, None)];
    grant(&mut p, &candidates, now);
    assert_eq!(
        p.admit([1; 32], &candidates, now).unwrap_err(),
        PolicyError::InFlight
    );
    p.finish(now + Duration::from_millis(100)).unwrap();
    assert_eq!(
        grant(&mut p, &candidates, now + Duration::from_secs(1)).timeout,
        Duration::from_millis(400)
    );
    p.finish(now + Duration::from_secs(1)).unwrap();
    assert!(matches!(
        p.admit([1; 32], &candidates, now + Duration::from_secs(2))
            .unwrap(),
        Admission::Skipped(Skip::AttemptsExhausted)
    ));
}
#[test]
fn invalid_inputs_and_clock_do_not_consume_budget() {
    let now = Instant::now();
    let mut p = Policy::new([1; 32], Config::default(), now).unwrap();
    assert_eq!(
        p.admit([2; 32], &[], now).unwrap_err(),
        PolicyError::WrongContext
    );
    assert_eq!(
        p.admit([1; 32], &[candidate(1, None); 2], now).unwrap_err(),
        PolicyError::InvalidCandidates
    );
    assert_eq!(
        p.admit([1; 32], &[candidate(1, None); 33], now)
            .unwrap_err(),
        PolicyError::InvalidCandidates
    );
    assert_eq!(
        p.admit([1; 32], &[], now - Duration::from_secs(1))
            .unwrap_err(),
        PolicyError::Clock
    );
    assert_eq!(p.finish(now).unwrap_err(), PolicyError::NoAttempt);
    assert_eq!(p.usage().attempts, 0);
    grant(&mut p, &[candidate(1, None)], now);
    assert_eq!(
        p.finish(now - Duration::from_secs(1)).unwrap_err(),
        PolicyError::Clock
    );
    p.finish(now).unwrap();
}
#[test]
fn configuration_bounds() {
    let now = Instant::now();
    for config in [
        Config {
            max_attempts: 0,
            ..Config::default()
        },
        Config {
            max_attempts: 33,
            ..Config::default()
        },
        Config {
            window: Duration::ZERO,
            ..Config::default()
        },
        Config {
            wall_budget: Duration::ZERO,
            ..Config::default()
        },
        Config {
            wall_budget: Duration::from_secs(31),
            ..Config::default()
        },
        Config {
            min_age: Duration::from_secs(301),
            ..Config::default()
        },
    ] {
        assert!(matches!(
            Policy::new([1; 32], config, now),
            Err(PolicyError::InvalidConfig)
        ));
    }
}
