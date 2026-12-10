use super::*;
#[test]
fn policy_refresh_selects_missing_remote_and_cooldown_skips_without_work() {
    let (peer, transport, mut seeds) = fixture(Duration::from_millis(1), Duration::from_secs(1));
    seeds.retain(|sample| !sample.remote);
    let address = "127.0.0.1:1".parse().unwrap();
    let ad = transport.peer.advertisement();
    let context = profile(&peer, &transport, ad, address);
    let mut state = AdaptiveState::new(context, &seeds, AdaptiveConfig::default()).unwrap();
    let mut policy = mesh_scheduler::refresh::Policy::new(
        context,
        mesh_scheduler::refresh::Config::default(),
        Instant::now(),
    )
    .unwrap();
    let input = peer.model().input();
    let expert = seeds.iter().map(|sample| sample.expert).min().unwrap();
    let expected = peer
        .model()
        .execute_expert(expert as usize, &input, &ReferenceBackend)
        .unwrap();
    let result = state
        .refresh_next(
            &mut policy,
            &peer,
            &transport,
            address,
            &input,
            ad,
            Duration::from_secs(1),
            |selected, remote, output| {
                assert_eq!(selected, expert);
                assert!(remote);
                assert_eq!(output, expected);
                Ok(())
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(policy.usage().attempts, 1);
    assert!(policy.usage().wall_time >= result.wall_time);
    assert_eq!(transport.calls.load(Ordering::Relaxed), 1);
    assert!(
        state
            .refresh_next(
                &mut policy,
                &peer,
                &transport,
                address,
                &input,
                ad,
                Duration::from_secs(1),
                |_, _, _| panic!("cooldown")
            )
            .unwrap()
            .is_none()
    );
    assert_eq!(policy.usage().attempts, 1);
    assert_eq!(transport.calls.load(Ordering::Relaxed), 1);
}

#[test]
fn policy_failed_verification_charges_attempt_and_exhaustion_never_dispatches() {
    let (peer, transport, mut seeds) = fixture(Duration::from_millis(1), Duration::from_secs(1));
    seeds.retain(|sample| !sample.remote);
    let address = "127.0.0.1:1".parse().unwrap();
    let ad = transport.peer.advertisement();
    let context = profile(&peer, &transport, ad, address);
    let mut state = AdaptiveState::new(context, &seeds, AdaptiveConfig::default()).unwrap();
    let mut policy = mesh_scheduler::refresh::Policy::new(
        context,
        mesh_scheduler::refresh::Config {
            max_attempts: 1,
            ..Default::default()
        },
        Instant::now(),
    )
    .unwrap();
    let input = peer.model().input();
    assert!(
        state
            .refresh_next(
                &mut policy,
                &peer,
                &transport,
                address,
                &input,
                ad,
                Duration::from_secs(1),
                |_, _, _| Err(invalid("reject"))
            )
            .is_err()
    );
    assert_eq!(policy.usage().attempts, 1);
    assert!(policy.usage().wall_time > Duration::ZERO);
    assert_eq!(state.retained_entries(), 2);
    state.last_refresh = Some(Instant::now() - REFRESH_INTERVAL);
    assert!(
        state
            .refresh_next(
                &mut policy,
                &peer,
                &transport,
                address,
                &input,
                ad,
                Duration::from_secs(1),
                |_, _, _| panic!("budget")
            )
            .unwrap()
            .is_none()
    );
    assert_eq!(transport.calls.load(Ordering::Relaxed), 1);
}

#[test]
fn policy_wrong_profile_and_unoffered_lanes_never_dispatch() {
    let (peer, transport, mut seeds) = fixture(Duration::from_millis(1), Duration::from_secs(1));
    seeds.retain(|sample| !sample.remote);
    let address = "127.0.0.1:1".parse().unwrap();
    let mut ad = transport.peer.advertisement().clone();
    let context = profile(&peer, &transport, &ad, address);
    let mut state = AdaptiveState::new(context, &seeds, AdaptiveConfig::default()).unwrap();
    let mut wrong =
        mesh_scheduler::refresh::Policy::new([0; 32], Default::default(), Instant::now()).unwrap();
    assert!(
        state
            .refresh_next(
                &mut wrong,
                &peer,
                &transport,
                address,
                &peer.model().input(),
                &ad,
                Duration::from_secs(1),
                |_, _, _| panic!("identity")
            )
            .is_err()
    );
    assert_eq!(wrong.usage().attempts, 0);
    ad.experts.clear();
    let mut policy =
        mesh_scheduler::refresh::Policy::new(context, Default::default(), Instant::now()).unwrap();
    assert!(
        state
            .refresh_next(
                &mut policy,
                &peer,
                &transport,
                address,
                &peer.model().input(),
                &ad,
                Duration::from_secs(1),
                |_, _, _| panic!("not offered")
            )
            .unwrap()
            .is_none()
    );
    assert_eq!(policy.usage().attempts, 0);
    assert_eq!(transport.calls.load(Ordering::Relaxed), 0);
}

fn refresh_request(expert: u32, remote: bool) -> RefreshRequest {
    RefreshRequest {
        expert,
        remote,
        timeout: Duration::from_secs(2),
    }
}

#[test]
fn refresh_does_not_reset_existing_assignment_history() {
    let (peer, transport, seeds) = fixture(Duration::from_micros(1), Duration::from_secs(1));
    let address = "127.0.0.1:1".parse().unwrap();
    let ad = transport.peer.advertisement();
    let mut state = AdaptiveState::new(
        profile(&peer, &transport, ad, address),
        &seeds,
        AdaptiveConfig::default(),
    )
    .unwrap();
    let input = peer.model().input();
    let first = state
        .infer(
            &peer,
            &transport,
            address,
            &input,
            Duration::from_secs(2),
            ad,
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(first.reason, DecisionReason::Initial);
    state
        .refresh(
            &peer,
            &transport,
            address,
            &input,
            ad,
            refresh_request(seeds[0].expert, true),
            |_| Ok(()),
        )
        .unwrap();
    let next = state
        .infer(
            &peer,
            &transport,
            address,
            &input,
            Duration::from_secs(2),
            ad,
            |_| Ok(()),
        )
        .unwrap();
    assert_ne!(next.reason, DecisionReason::Initial);
}

#[test]
fn refresh_verifier_over_deadline_commits_no_observation() {
    let (peer, transport, seeds) = fixture(Duration::from_millis(1), Duration::from_secs(1));
    let address = "127.0.0.1:1".parse().unwrap();
    let ad = transport.peer.advertisement();
    let mut state = AdaptiveState::new(
        profile(&peer, &transport, ad, address),
        &seeds,
        AdaptiveConfig::default(),
    )
    .unwrap();
    let request = RefreshRequest {
        expert: seeds[0].expert,
        remote: false,
        timeout: Duration::from_millis(100),
    };
    let error = state
        .refresh(
            &peer,
            &transport,
            address,
            &peer.model().input(),
            ad,
            request,
            |_| {
                std::thread::sleep(Duration::from_millis(110));
                Ok(())
            },
        )
        .err()
        .unwrap();
    assert_eq!(error.kind(), io::ErrorKind::TimedOut);
    assert_eq!(
        state
            .estimate(seeds[0].expert, false, Instant::now())
            .unwrap()
            .samples,
        1
    );
}

#[test]
fn refresh_recovers_expired_alternative_without_changing_other_lanes() {
    let (peer, transport, seeds) = fixture(Duration::from_millis(1), Duration::from_secs(1));
    let address = "127.0.0.1:1".parse().unwrap();
    let ad = transport.peer.advertisement();
    let mut state = AdaptiveState::new(
        profile(&peer, &transport, ad, address),
        &seeds,
        AdaptiveConfig::default(),
    )
    .unwrap();
    // Logical expiry without sleeps or refreshing the original completion time.
    let old = Instant::now() - Duration::from_secs(20);
    state.observations = Observations::new(Duration::from_secs(10)).unwrap();
    for seed in &seeds {
        state
            .observations
            .observe(state.key(seed.expert, seed.remote), seed.elapsed, old, old)
            .unwrap();
    }
    let expert = seeds[0].expert;
    assert!(state.estimate(expert, true, Instant::now()).is_none());
    let input = peer.model().input();
    let expected = peer
        .model()
        .execute_expert(expert as usize, &input, &ReferenceBackend)
        .unwrap();
    let result = state
        .refresh(
            &peer,
            &transport,
            address,
            &input,
            ad,
            refresh_request(expert, true),
            |output| {
                assert_eq!(output, expected);
                Ok(())
            },
        )
        .unwrap();
    assert!(result.wall_time >= result.observation.elapsed);
    assert_eq!(
        state
            .estimate(expert, true, Instant::now())
            .unwrap()
            .samples,
        1
    );
    assert!(state.estimate(expert, false, Instant::now()).is_none());
    assert_eq!(transport.calls.load(Ordering::Relaxed), 1);
}

#[test]
fn refresh_failed_verification_consumes_shared_interval_without_feedback() {
    let (peer, transport, seeds) = fixture(Duration::from_millis(1), Duration::from_secs(1));
    let address = "127.0.0.1:1".parse().unwrap();
    let ad = transport.peer.advertisement();
    let mut state = AdaptiveState::new(
        profile(&peer, &transport, ad, address),
        &seeds,
        AdaptiveConfig::default(),
    )
    .unwrap();
    let expert = seeds[0].expert;
    let input = peer.model().input();
    assert!(
        state
            .refresh(
                &peer,
                &transport,
                address,
                &input,
                ad,
                refresh_request(expert, true),
                |_| Err(invalid("reject"))
            )
            .is_err()
    );
    assert_eq!(
        state
            .estimate(expert, true, Instant::now())
            .unwrap()
            .samples,
        1
    );
    let error = state
        .refresh(
            &peer,
            &transport,
            address,
            &input,
            ad,
            refresh_request(expert, false),
            |_| panic!("rate limited"),
        )
        .err()
        .unwrap();
    assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
    assert_eq!(transport.calls.load(Ordering::Relaxed), 1);
    state.last_refresh = Some(Instant::now() - REFRESH_INTERVAL);
    state
        .refresh(
            &peer,
            &transport,
            address,
            &input,
            ad,
            refresh_request(expert, false),
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(
        state
            .estimate(expert, false, Instant::now())
            .unwrap()
            .samples,
        2
    );
}

#[test]
fn refresh_checks_profile_route_and_advertisement_before_dispatch() {
    let (peer, transport, seeds) = fixture(Duration::from_millis(1), Duration::from_secs(1));
    let address = "127.0.0.1:1".parse().unwrap();
    let ad = transport.peer.advertisement();
    let mut state = AdaptiveState::new(
        profile(&peer, &transport, ad, address),
        &seeds,
        AdaptiveConfig::default(),
    )
    .unwrap();
    let input = peer.model().input();
    let unrouted = (0..4)
        .find(|id| !seeds.iter().any(|seed| seed.expert == *id))
        .unwrap();
    for (target, expert, timeout) in [
        (
            "127.0.0.1:2".parse().unwrap(),
            seeds[0].expert,
            Duration::from_secs(1),
        ),
        (address, unrouted, Duration::from_secs(1)),
        (address, seeds[0].expert, Duration::ZERO),
    ] {
        assert!(
            state
                .refresh(
                    &peer,
                    &transport,
                    target,
                    &input,
                    ad,
                    RefreshRequest {
                        expert,
                        remote: true,
                        timeout
                    },
                    |_| panic!("invalid request")
                )
                .is_err()
        );
    }
    let mut subset = ad.clone();
    subset.experts.retain(|expert| *expert != seeds[0].expert);
    assert!(
        state
            .refresh(
                &peer,
                &transport,
                address,
                &input,
                &subset,
                refresh_request(seeds[0].expert, true),
                |_| panic!("unavailable")
            )
            .is_err()
    );
    assert_eq!(transport.calls.load(Ordering::Relaxed), 0);
    assert!(state.last_refresh.is_none());
}

#[test]
fn refresh_transport_failure_is_not_retried_and_preserves_estimate() {
    let (peer, mut transport, seeds) = fixture(Duration::from_millis(1), Duration::from_secs(1));
    transport.fail = true;
    let address = "127.0.0.1:1".parse().unwrap();
    let ad = transport.peer.advertisement();
    let mut state = AdaptiveState::new(
        profile(&peer, &transport, ad, address),
        &seeds,
        AdaptiveConfig::default(),
    )
    .unwrap();
    let expert = seeds[0].expert;
    let error = state
        .refresh(
            &peer,
            &transport,
            address,
            &peer.model().input(),
            ad,
            refresh_request(expert, true),
            |_| panic!("failed execution"),
        )
        .err()
        .unwrap();
    assert_eq!(error.kind(), io::ErrorKind::ConnectionReset);
    assert_eq!(transport.calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        state
            .estimate(expert, true, Instant::now())
            .unwrap()
            .samples,
        1
    );
    assert!(state.last_refresh.is_some());
}

#[test]
fn refresh_over_real_loopback_transport_matches_expert_reference() {
    let (peer, provider, seeds) = fixture(Duration::from_millis(1), Duration::from_secs(1));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let ad = provider.peer.advertisement().clone();
    let transport = LoopbackTransport;
    let mut state = AdaptiveState::new(
        profile(&peer, &transport, &ad, address),
        &seeds,
        AdaptiveConfig::default(),
    )
    .unwrap();
    listener.set_nonblocking(true).unwrap();
    let server = std::thread::spawn(move || -> io::Result<()> {
        let deadline = Instant::now() + Duration::from_secs(2);
        let stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(error)
                    if error.kind() == io::ErrorKind::WouldBlock && Instant::now() < deadline =>
                {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => return Err(error),
            }
        };
        let mut stream = DeadlineStream::new(stream, Duration::from_secs(2))?;
        let request = read_message(&mut stream)?;
        write_message(&mut stream, &provider.peer.handle(request))?;
        stream.flush()
    });
    let input = peer.model().input();
    let expert = seeds[0].expert;
    let expected = peer
        .model()
        .execute_expert(expert as usize, &input, &ReferenceBackend)
        .unwrap();
    let result = state.refresh(
        &peer,
        &transport,
        address,
        &input,
        &ad,
        refresh_request(expert, true),
        |output| {
            assert_eq!(output, expected);
            Ok(())
        },
    );
    let served = server.join().unwrap();
    result.unwrap();
    served.unwrap();
    assert_eq!(
        state
            .estimate(expert, true, Instant::now())
            .unwrap()
            .samples,
        2
    );
}
struct TestTransport {
    peer: Peer,
    calls: AtomicU64,
    fail: bool,
}
impl Transport for TestTransport {
    fn invoke(&self, _: SocketAddr, message: &Message, _: Duration) -> io::Result<Message> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if self.fail {
            return Err(io::Error::new(
                io::ErrorKind::ConnectionReset,
                "deliberate failure",
            ));
        }
        let Message::Execute {
            request_id,
            peer_id,
            model_id,
            expert,
            input,
        } = message
        else {
            panic!("unexpected request")
        };
        Ok(self.peer.handle(Message::Execute {
            request_id: *request_id,
            peer_id: *peer_id,
            model_id: *model_id,
            expert: *expert,
            input: input.clone(),
        }))
    }
    fn validate_advertisement(&self, ad: &Advertisement) -> io::Result<()> {
        if ad.peer_id != self.peer.advertisement().peer_id {
            return Err(invalid("wrong target"));
        }
        Ok(())
    }
}
fn fixture(local: Duration, remote: Duration) -> (Peer, TestTransport, Vec<ExecutionObservation>) {
    let config = Config {
        experts: 4,
        top_k: 2,
        input_size: 8,
        hidden_size: 16,
        ..Config::default()
    };
    let peer = Peer::new(config.clone()).unwrap();
    let seeds = peer
        .model()
        .routes(&peer.model().input())
        .unwrap()
        .into_iter()
        .flat_map(|route| {
            [false, true].map(|is_remote| ExecutionObservation {
                expert: route.expert as u32,
                remote: is_remote,
                elapsed: if is_remote { remote } else { local },
                completed_at: Instant::now(),
            })
        })
        .collect();
    (
        peer,
        TestTransport {
            peer: Peer::new(config).unwrap(),
            calls: AtomicU64::new(0),
            fail: false,
        },
        seeds,
    )
}
#[test]
fn accepted_selected_jobs_update_only_their_own_lanes() {
    for (local, remote, count) in [
        (Duration::from_micros(1), Duration::from_secs(1), 0),
        (Duration::from_millis(8), Duration::from_millis(10), 1),
    ] {
        let (peer, transport, seeds) = fixture(local, remote);
        let address = "127.0.0.1:1".parse().unwrap();
        let input = peer.model().input();
        let mut state = AdaptiveState::new(
            profile(&peer, &transport, transport.peer.advertisement(), address),
            &seeds,
            AdaptiveConfig::default(),
        )
        .unwrap();
        let expected = peer.model().infer(&input, &ReferenceBackend).unwrap();
        let result = state
            .infer(
                &peer,
                &transport,
                address,
                &input,
                Duration::from_secs(2),
                transport.peer.advertisement(),
                |output| {
                    assert_eq!(output, expected);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(result.result.plan.remote_count(), count);
        assert_eq!((result.accepted, result.rejected), (2, 0));
        assert_eq!(transport.calls.load(Ordering::Relaxed), count as u64);
        for observation in result.result.observations {
            assert_eq!(
                state
                    .estimate(observation.expert, observation.remote, Instant::now())
                    .unwrap()
                    .samples,
                2
            );
            assert_eq!(
                state
                    .estimate(observation.expert, !observation.remote, Instant::now())
                    .unwrap()
                    .samples,
                1
            );
        }
    }
}
#[test]
fn verifier_failure_keeps_observations_and_previous_plan_uncommitted() {
    let (peer, transport, seeds) = fixture(Duration::from_micros(1), Duration::from_secs(1));
    let address = "127.0.0.1:1".parse().unwrap();
    let mut state = AdaptiveState::new(
        profile(&peer, &transport, transport.peer.advertisement(), address),
        &seeds,
        AdaptiveConfig::default(),
    )
    .unwrap();
    let error = state
        .infer(
            &peer,
            &transport,
            address,
            &peer.model().input(),
            Duration::from_secs(2),
            transport.peer.advertisement(),
            |_| Err(invalid("verification rejected")),
        )
        .err()
        .unwrap();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    for seed in &seeds {
        assert_eq!(
            state
                .estimate(seed.expert, seed.remote, Instant::now())
                .unwrap()
                .samples,
            1
        );
    }
    let result = state
        .infer(
            &peer,
            &transport,
            address,
            &peer.model().input(),
            Duration::from_secs(2),
            transport.peer.advertisement(),
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(result.reason, DecisionReason::Initial);
}
#[test]
fn failed_dispatch_and_wrong_profile_do_not_import_partial_work() {
    let (peer, mut transport, seeds) = fixture(Duration::from_millis(8), Duration::from_millis(10));
    let address = "127.0.0.1:1".parse().unwrap();
    let mut state = AdaptiveState::new(
        profile(&peer, &transport, transport.peer.advertisement(), address),
        &seeds,
        AdaptiveConfig::default(),
    )
    .unwrap();
    assert!(
        state
            .infer(
                &peer,
                &transport,
                "127.0.0.1:2".parse().unwrap(),
                &peer.model().input(),
                Duration::from_secs(2),
                transport.peer.advertisement(),
                |_| Ok(())
            )
            .is_err()
    );
    assert_eq!(transport.calls.load(Ordering::Relaxed), 0);
    transport.fail = true;
    let error = state
        .infer(
            &peer,
            &transport,
            address,
            &peer.model().input(),
            Duration::from_secs(2),
            transport.peer.advertisement(),
            |_| panic!("must not verify failed inference"),
        )
        .err()
        .unwrap();
    assert_eq!(error.kind(), io::ErrorKind::ConnectionReset);
    assert_eq!(transport.calls.load(Ordering::Relaxed), 1);
    for seed in &seeds {
        assert_eq!(
            state
                .estimate(seed.expert, seed.remote, Instant::now())
                .unwrap()
                .samples,
            1
        );
    }
}
#[test]
fn stale_calibration_is_rejected_without_minting_fresh_timestamps() {
    let (peer, transport, mut seeds) = fixture(Duration::from_millis(1), Duration::from_secs(1));
    for seed in &mut seeds {
        seed.completed_at = Instant::now() - Duration::from_secs(2);
    }
    assert!(
        AdaptiveState::new(
            profile(
                &peer,
                &transport,
                transport.peer.advertisement(),
                "127.0.0.1:1".parse().unwrap()
            ),
            &seeds,
            AdaptiveConfig {
                ttl: Duration::from_secs(1),
                ..AdaptiveConfig::default()
            }
        )
        .is_err()
    );
}

#[test]
fn changed_transport_domain_cannot_reuse_seeded_costs() {
    struct OtherDomain<'a>(&'a TestTransport);
    impl Transport for OtherDomain<'_> {
        fn cost_domain(&self) -> &'static str {
            "different/session-mode"
        }
        fn invoke(
            &self,
            address: SocketAddr,
            message: &Message,
            timeout: Duration,
        ) -> io::Result<Message> {
            self.0.invoke(address, message, timeout)
        }
        fn validate_advertisement(&self, ad: &Advertisement) -> io::Result<()> {
            self.0.validate_advertisement(ad)
        }
    }
    let (peer, transport, seeds) = fixture(Duration::from_micros(1), Duration::from_secs(1));
    let address = "127.0.0.1:1".parse().unwrap();
    let mut state = AdaptiveState::new(
        profile(&peer, &transport, transport.peer.advertisement(), address),
        &seeds,
        AdaptiveConfig::default(),
    )
    .unwrap();
    assert!(
        state
            .infer(
                &peer,
                &OtherDomain(&transport),
                address,
                &peer.model().input(),
                Duration::from_secs(2),
                transport.peer.advertisement(),
                |_| Ok(())
            )
            .is_err()
    );
    assert_eq!(transport.calls.load(Ordering::Relaxed), 0);
}
