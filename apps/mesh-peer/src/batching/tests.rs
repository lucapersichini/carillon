use super::*;
use crate::Config;
use std::sync::atomic::{AtomicUsize, Ordering};
struct Direct {
    peer: Peer,
    calls: AtomicUsize,
    fail: bool,
}
impl Transport for Direct {
    fn invoke(&self, _: SocketAddr, message: &Message, _: Duration) -> io::Result<Message> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.fail && matches!(message, Message::ExecuteBatch { .. }) {
            return Ok(Message::Failure {
                request_id: message.request_id(),
                code: 6,
            });
        }
        Ok(self.peer.handle(mesh_protocol::read_message(
            &mut mesh_protocol::encode(message)?.as_slice(),
        )?))
    }
}
fn config() -> Config {
    Config {
        experts: 4,
        top_k: 4,
        input_size: 7,
        hidden_size: 11,
        ..Config::default()
    }
}
fn direct(subset: Vec<u32>) -> Direct {
    Direct {
        peer: Peer::with_experts(config(), subset)
            .unwrap()
            .with_expert_batches(),
        calls: AtomicUsize::new(0),
        fail: false,
    }
}
fn address() -> SocketAddr {
    "127.0.0.1:7777".parse().unwrap()
}
#[test]
fn grouping_preserves_route_order_and_reduces_calls_for_mixed_placement() {
    let local = Peer::new(config()).unwrap();
    let transport = direct(vec![0, 2]);
    let lease = local
        .prepare_metadata_with(
            &transport,
            address(),
            Duration::from_secs(1),
            MAX_METADATA_AGE,
        )
        .unwrap();
    for index in 0..32 {
        let input = mesh_engine::trace_input(&config(), index).unwrap();
        let expected = local.model.infer(&input, &ReferenceBackend).unwrap();
        let sequential = local
            .infer_leased_with(&transport, &lease, &input, Duration::from_secs(1), false)
            .unwrap();
        let grouped = local
            .infer_leased_with(&transport, &lease, &input, Duration::from_secs(1), true)
            .unwrap();
        assert_eq!(sequential.output, expected);
        assert_eq!(grouped.output, expected);
        assert_eq!(grouped.remote_experts, 2);
    }
    assert_eq!(transport.calls.load(Ordering::SeqCst), 1 + 32 * 3);
}
#[test]
fn expiry_owner_and_trust_are_checked_before_any_dispatch() {
    let local = Peer::new(config()).unwrap();
    let transport = direct(vec![0, 2]);
    let mut lease = local
        .prepare_metadata_with(
            &transport,
            address(),
            Duration::from_secs(1),
            MAX_METADATA_AGE,
        )
        .unwrap();
    let other = Peer::new(config()).unwrap();
    assert!(
        other
            .infer_leased_with(
                &transport,
                &lease,
                &other.model.input(),
                Duration::from_secs(1),
                true
            )
            .is_err()
    );
    lease.domain = "different-transport";
    assert!(
        local
            .infer_leased_with(
                &transport,
                &lease,
                &local.model.input(),
                Duration::from_secs(1),
                true
            )
            .is_err()
    );
    lease.domain = transport.cost_domain();
    lease.advertisement.model_id[0] ^= 1;
    assert!(
        local
            .infer_leased_with(
                &transport,
                &lease,
                &local.model.input(),
                Duration::from_secs(1),
                true
            )
            .is_err()
    );
    lease.expires = Instant::now();
    assert!(
        local
            .infer_leased_with(
                &transport,
                &lease,
                &local.model.input(),
                Duration::from_secs(1),
                true
            )
            .is_err()
    );
    assert_eq!(transport.calls.load(Ordering::SeqCst), 1);
    assert!(
        local
            .prepare_metadata_with(
                &transport,
                address(),
                Duration::from_secs(1),
                Duration::from_secs(31)
            )
            .is_err()
    );
    assert_eq!(transport.calls.load(Ordering::SeqCst), 1);
}
#[test]
fn invalid_envelopes_and_stale_serving_subsets_fail() {
    let server = Peer::with_experts(config(), vec![0, 2])
        .unwrap()
        .with_expert_batches();
    let input = server.model.input();
    let a = server.advertisement();
    for (ids, values, peer_id, model_id) in [
        (vec![0, 0], input.clone(), a.peer_id, a.model_id),
        (vec![0, 1], input.clone(), a.peer_id, a.model_id),
        (vec![0, 2], vec![f32::NAN; 7], a.peer_id, a.model_id),
        (vec![0, 2], vec![0.; 6], a.peer_id, a.model_id),
        (vec![0, 2], input.clone(), [0; 32], a.model_id),
        (vec![0, 2], input, a.peer_id, [0; 32]),
    ] {
        assert!(matches!(
            server.handle_batch(5, peer_id, model_id, &ids, &values, None),
            Message::Failure { request_id: 5, .. }
        ));
    }
    // A once-valid observation is not permission to execute an expert removed by the provider.
    let local = Peer::new(config()).unwrap();
    let mut transport = direct(vec![0, 2]);
    let lease = local
        .prepare_metadata_with(
            &transport,
            address(),
            Duration::from_secs(1),
            MAX_METADATA_AGE,
        )
        .unwrap();
    transport.peer.advertisement.experts = vec![0];
    assert!(
        local
            .infer_leased_with(
                &transport,
                &lease,
                &local.model.input(),
                Duration::from_secs(1),
                true
            )
            .is_err()
    );
    assert_eq!(transport.calls.load(Ordering::SeqCst), 2);
}
#[test]
fn failed_batch_is_not_replayed_as_individual_experts() {
    let local = Peer::new(config()).unwrap();
    let mut transport = direct(vec![0, 1, 2, 3]);
    transport.fail = true;
    let lease = local
        .prepare_metadata_with(
            &transport,
            address(),
            Duration::from_secs(1),
            MAX_METADATA_AGE,
        )
        .unwrap();
    assert!(
        local
            .infer_leased_with(
                &transport,
                &lease,
                &local.model.input(),
                Duration::from_secs(1),
                true
            )
            .is_err()
    );
    assert_eq!(transport.calls.load(Ordering::SeqCst), 2);
}
