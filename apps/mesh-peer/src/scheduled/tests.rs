use super::*;
use std::sync::atomic::AtomicUsize;

#[test]
fn both_lanes_start_before_either_finishes_and_are_joined() {
    let (a_tx, a_rx) = std::sync::mpsc::channel();
    let (b_tx, b_rx) = std::sync::mpsc::channel();
    let caller = std::thread::current().id();
    let (local, remote) = run_lanes(
        move || {
            a_tx.send(()).map_err(io::Error::other)?;
            b_rx.recv_timeout(Duration::from_secs(2))
                .map_err(io::Error::other)?;
            Ok(std::thread::current().id())
        },
        move || {
            b_tx.send(()).map_err(io::Error::other)?;
            a_rx.recv_timeout(Duration::from_secs(2))
                .map_err(io::Error::other)?;
            Ok(std::thread::current().id())
        },
    )
    .unwrap();
    assert_eq!(local, caller);
    assert_ne!(local, remote);
}
struct FixtureTransport {
    remote: Peer,
    calls: AtomicUsize,
    fail: bool,
}
impl Transport for FixtureTransport {
    fn invoke(&self, _: SocketAddr, message: &Message, _: Duration) -> io::Result<Message> {
        let Message::Execute {
            request_id,
            peer_id,
            model_id,
            expert,
            input,
        } = message
        else {
            panic!("unexpected metadata/retry")
        };
        self.calls.fetch_add(1, Ordering::Relaxed);
        if self.fail {
            return Err(io::Error::new(
                io::ErrorKind::ConnectionReset,
                "deliberate dispatch failure",
            ));
        }
        Ok(self.remote.handle(Message::Execute {
            request_id: *request_id,
            peer_id: *peer_id,
            model_id: *model_id,
            expert: *expert,
            input: input.clone(),
        }))
    }
    fn validate_advertisement(&self, ad: &Advertisement) -> io::Result<()> {
        if ad.peer_id != self.remote.advertisement().peer_id {
            return Err(invalid("untrusted metadata"));
        }
        Ok(())
    }
}
fn fixture() -> (Peer, FixtureTransport) {
    let config = Config {
        experts: 4,
        top_k: 2,
        input_size: 8,
        hidden_size: 16,
        ..Config::default()
    };
    (
        Peer::new(config.clone()).unwrap(),
        FixtureTransport {
            remote: Peer::new(config).unwrap(),
            calls: AtomicUsize::new(0),
            fail: false,
        },
    )
}
fn costs(peer: &Peer, local: Option<Duration>, remote: Option<Duration>) -> Vec<ExpertCost> {
    peer.model
        .routes(&peer.model.input())
        .unwrap()
        .into_iter()
        .map(|route| ExpertCost {
            expert: route.expert as u32,
            local,
            remote,
        })
        .collect()
}
#[test]
fn local_remote_and_split_plans_preserve_reference_and_dispatch_counts() {
    for (local, remote, count) in [
        (
            Some(Duration::from_millis(1)),
            Some(Duration::from_secs(1)),
            0,
        ),
        (None, Some(Duration::from_millis(1)), 2),
        (
            Some(Duration::from_millis(8)),
            Some(Duration::from_millis(10)),
            1,
        ),
    ] {
        let (peer, transport) = fixture();
        let input = peer.model.input();
        let result = peer
            .infer_scheduled_advertised_with(
                &transport,
                "127.0.0.1:1".parse().unwrap(),
                &input,
                Duration::from_secs(2),
                transport.remote.advertisement(),
                &costs(&peer, local, remote),
                Queues::default(),
            )
            .unwrap();
        assert_eq!(
            result.output,
            peer.model.infer(&input, &ReferenceBackend).unwrap()
        );
        assert_eq!(result.plan.remote_count(), count);
        assert_eq!(transport.calls.load(Ordering::Relaxed), count);
    }
}
#[test]
fn metadata_costs_and_availability_are_rechecked_before_dispatch() {
    let (peer, transport) = fixture();
    let input = peer.model.input();
    let valid = costs(&peer, None, Some(Duration::from_millis(1)));
    let mut altered = transport.remote.advertisement().clone();
    altered.model_id = [0; 32];
    assert!(
        peer.infer_scheduled_advertised_with(
            &transport,
            "127.0.0.1:1".parse().unwrap(),
            &input,
            Duration::from_secs(2),
            &altered,
            &valid,
            Queues::default()
        )
        .is_err()
    );
    altered = transport.remote.advertisement().clone();
    altered.experts.clear();
    assert!(
        peer.infer_scheduled_advertised_with(
            &transport,
            "127.0.0.1:1".parse().unwrap(),
            &input,
            Duration::from_secs(2),
            &altered,
            &valid,
            Queues::default()
        )
        .is_err()
    );
    let mut wrong = valid.clone();
    wrong.reverse();
    assert!(
        peer.infer_scheduled_advertised_with(
            &transport,
            "127.0.0.1:1".parse().unwrap(),
            &input,
            Duration::from_secs(2),
            transport.remote.advertisement(),
            &wrong,
            Queues::default()
        )
        .is_err()
    );
    assert_eq!(transport.calls.load(Ordering::Relaxed), 0);
}
#[test]
fn dispatch_failure_is_propagated_without_replay() {
    for local in [None, Some(Duration::from_millis(8))] {
        let (peer, mut transport) = fixture();
        transport.fail = true;
        let error = peer
            .infer_scheduled_advertised_with(
                &transport,
                "127.0.0.1:1".parse().unwrap(),
                &peer.model.input(),
                Duration::from_secs(2),
                transport.remote.advertisement(),
                &costs(&peer, local, Some(Duration::from_millis(10))),
                Queues::default(),
            )
            .err()
            .unwrap();
        assert_eq!(error.kind(), io::ErrorKind::ConnectionReset);
        assert_eq!(transport.calls.load(Ordering::Relaxed), 1);
    }
}

#[test]
fn late_remote_completion_is_rejected_and_no_next_expert_is_sent() {
    struct Late(FixtureTransport);
    impl Transport for Late {
        fn invoke(
            &self,
            address: SocketAddr,
            message: &Message,
            timeout: Duration,
        ) -> io::Result<Message> {
            std::thread::sleep(timeout + Duration::from_millis(10));
            self.0.invoke(address, message, timeout)
        }
        fn validate_advertisement(&self, ad: &Advertisement) -> io::Result<()> {
            self.0.validate_advertisement(ad)
        }
    }
    let (peer, transport) = fixture();
    let late = Late(transport);
    let error = peer
        .infer_scheduled_advertised_with(
            &late,
            "127.0.0.1:1".parse().unwrap(),
            &peer.model.input(),
            Duration::from_millis(50),
            late.0.remote.advertisement(),
            &costs(&peer, None, Some(Duration::from_millis(1))),
            Queues::default(),
        )
        .err()
        .unwrap();
    assert_eq!(error.kind(), io::ErrorKind::TimedOut);
    assert_eq!(late.0.calls.load(Ordering::Relaxed), 1);
}

#[test]
fn explicit_assignment_cannot_bypass_current_eligibility() {
    let (peer, transport) = fixture();
    let input = peer.model.input();
    let address = "127.0.0.1:1".parse().unwrap();
    for (local, remote, mask) in [
        (Some(Duration::from_millis(1)), None, vec![true, true]),
        (None, Some(Duration::from_millis(1)), vec![false, false]),
        (
            Some(Duration::from_millis(1)),
            Some(Duration::from_millis(1)),
            vec![],
        ),
    ] {
        assert!(
            peer.infer_planned_advertised_with(
                &transport,
                address,
                &input,
                Duration::from_secs(2),
                transport.remote.advertisement(),
                &costs(&peer, local, remote),
                Queues::default(),
                &mask
            )
            .is_err()
        );
    }
    assert_eq!(transport.calls.load(Ordering::Relaxed), 0);
}
