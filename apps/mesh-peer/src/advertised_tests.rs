use super::*;

struct ExecuteOnly {
    remote: Peer,
    calls: AtomicU64,
}
impl Transport for ExecuteOnly {
    fn invoke(&self, _: SocketAddr, message: &Message, _: Duration) -> io::Result<Message> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        assert!(
            matches!(message, Message::Execute { .. }),
            "unexpected metadata request after selection"
        );
        let Message::Execute {
            request_id,
            peer_id,
            model_id,
            expert,
            input,
        } = message
        else {
            unreachable!("only expert invocations are permitted");
        };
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
            return Err(invalid("wrong pinned target"));
        }
        Ok(())
    }
}
fn pair() -> (Peer, ExecuteOnly) {
    let config = Config {
        experts: 4,
        top_k: 2,
        input_size: 8,
        hidden_size: 16,
        ..Config::default()
    };
    (
        Peer::new(config.clone()).unwrap(),
        ExecuteOnly {
            remote: Peer::new(config).unwrap(),
            calls: AtomicU64::new(0),
        },
    )
}

#[test]
fn selected_metadata_executes_once_per_route_without_second_describe() {
    let (peer, transport) = pair();
    let input = peer.model().input();
    let expected = peer.model().infer(&input, &ReferenceBackend).unwrap();
    let result = peer
        .infer_advertised_with(
            &transport,
            "127.0.0.1:1".parse().unwrap(),
            &input,
            Duration::from_secs(1),
            transport.remote.advertisement(),
        )
        .unwrap();
    assert_eq!(result.output, expected);
    assert_eq!(result.remote_experts, 2);
    assert_eq!(result.discovery_us, 0.);
    assert_eq!(transport.calls.load(Ordering::Relaxed), 2);
}

#[test]
fn selected_metadata_is_revalidated_before_any_dispatch() {
    let (peer, transport) = pair();
    for field in 0..6 {
        let mut altered = transport.remote.advertisement().clone();
        match field {
            0 => altered.peer_id[0] ^= 1,
            1 => altered.model_id[0] ^= 1,
            2 => altered.input_size += 1,
            3 => altered.hidden_size += 1,
            4 => altered.total_experts += 1,
            _ => altered.top_k = 1,
        }
        assert!(
            peer.infer_advertised_with(
                &transport,
                "127.0.0.1:1".parse().unwrap(),
                &peer.model().input(),
                Duration::from_secs(1),
                &altered
            )
            .is_err()
        );
    }
    assert!(
        peer.infer_advertised_with(
            &transport,
            "127.0.0.1:1".parse().unwrap(),
            &[f32::NAN; 8],
            Duration::from_secs(1),
            transport.remote.advertisement()
        )
        .is_err()
    );
    assert_eq!(transport.calls.load(Ordering::Relaxed), 0);
}

#[test]
fn several_experts_in_one_operation_match_single_calls_and_are_validated() {
    let (peer, transport) = pair();
    let input = peer.model().input();
    let address: SocketAddr = "127.0.0.1:1".parse().unwrap();
    let ad = transport.remote.advertisement();
    let timeout = Duration::from_secs(1);
    let experts = [0u32, 2, 3];
    let single: Vec<_> = experts
        .iter()
        .map(|e| {
            peer.execute_advertised_expert_with(&transport, address, &input, timeout, ad, *e)
                .unwrap()
        })
        .collect();
    let many = peer
        .execute_advertised_experts_with(&transport, address, &input, timeout, ad, &experts)
        .unwrap();
    assert_eq!(single, many);
    let calls = transport.calls.load(Ordering::Relaxed);
    let nan = vec![f32::NAN; input.len()];
    let cases: [(&[f32], &[u32], Duration); 5] = [
        (&input, &[], timeout),
        (&input, &[99], timeout),
        (&input, &[0; MAX_PIPELINED_EXPERTS + 1], timeout),
        (&nan, &[0], timeout),
        (&input, &[0], Duration::ZERO),
    ];
    for (input, experts, timeout) in cases {
        assert!(
            peer.execute_advertised_experts_with(&transport, address, input, timeout, ad, experts)
                .is_err()
        );
    }
    // Nothing is sent for a rejected operation.
    assert_eq!(transport.calls.load(Ordering::Relaxed), calls);
}

#[cfg(feature = "real-model")]
mod dense_rows_tests {
    use super::*;
    use crate::dense_rows::{DenseRows, matrix};
    use mesh_engine::bf16::{Bf16Kernel, Bf16Tensor};
    struct RowsOnly {
        remote: Peer,
        calls: AtomicU64,
    }
    impl Transport for RowsOnly {
        fn invoke(&self, _: SocketAddr, message: &Message, _: Duration) -> io::Result<Message> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let Message::ProjectRows {
                request_id,
                peer_id,
                model_id,
                matrix,
                input,
            } = message
            else {
                panic!("only row requests are permitted");
            };
            Ok(self.remote.handle(Message::ProjectRows {
                request_id: *request_id,
                peer_id: *peer_id,
                model_id: *model_id,
                matrix: *matrix,
                input: input.clone(),
            }))
        }
        fn validate_advertisement(&self, ad: &Advertisement) -> io::Result<()> {
            if ad.peer_id != self.remote.advertisement().peer_id {
                return Err(invalid("wrong pinned target"));
            }
            Ok(())
        }
    }
    fn weights(rows: usize) -> Bf16Tensor {
        let words: Vec<u16> = (0..rows * 8)
            .map(|i| (((i as u32).wrapping_mul(2654435761) >> 16) as u16 & 0x807f) | 0x3c00)
            .collect();
        Bf16Tensor::new(rows, 8, words, rows * 8 * 2).unwrap()
    }
    fn config() -> Config {
        Config {
            experts: 4,
            top_k: 2,
            input_size: 8,
            hidden_size: 16,
            ..Config::default()
        }
    }
    fn serving(rows: Option<DenseRows>) -> (Peer, RowsOnly) {
        let mut remote = Peer::new(config()).unwrap();
        if let Some(rows) = rows {
            remote = remote.with_dense_rows(rows).unwrap();
        }
        (
            Peer::new(config()).unwrap(),
            RowsOnly {
                remote,
                calls: AtomicU64::new(0),
            },
        )
    }
    #[test]
    fn a_peer_serves_its_rows_bit_identically_and_refuses_what_it_does_not_hold() {
        let (peer, transport) =
            serving(Some(DenseRows::new(matrix::VOCABULARY_HEAD, 6, weights(6))));
        let address: SocketAddr = "127.0.0.1:1".parse().unwrap();
        let ad = transport.remote.advertisement();
        let timeout = Duration::from_secs(1);
        let input: Vec<f32> = (0..8).map(|i| i as f32 - 3.5).collect();
        let got = peer
            .project_rows_with(
                &transport,
                address,
                &input,
                timeout,
                ad,
                matrix::VOCABULARY_HEAD,
                6,
            )
            .unwrap();
        let expected = weights(6)
            .project_threads(&input, 24, Bf16Kernel::Auto, 1)
            .unwrap();
        assert_eq!(
            got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        let calls = transport.calls.load(Ordering::Relaxed);
        // The peer does not hold this matrix, and the caller expects another row count.
        assert!(
            peer.project_rows_with(&transport, address, &input, timeout, ad, 9, 6)
                .is_err()
        );
        assert!(
            peer.project_rows_with(
                &transport,
                address,
                &input,
                timeout,
                ad,
                matrix::VOCABULARY_HEAD,
                5
            )
            .is_err()
        );
        assert_eq!(transport.calls.load(Ordering::Relaxed), calls + 2);
        // Rejected before anything is sent.
        let nan = vec![f32::NAN; 8];
        let cases: [(&[f32], usize, Duration); 4] = [
            (&nan, 6, timeout),
            (&input[..7], 6, timeout),
            (&input, 0, timeout),
            (&input, 6, Duration::ZERO),
        ];
        for (input, rows, timeout) in cases {
            assert!(
                peer.project_rows_with(
                    &transport,
                    address,
                    input,
                    timeout,
                    ad,
                    matrix::VOCABULARY_HEAD,
                    rows
                )
                .is_err()
            );
        }
        // The width of an input is that of the matrix asked for (ADR 0098), so the peer that holds it refuses a width that is not that: the seven values reach it.
        assert_eq!(transport.calls.load(Ordering::Relaxed), calls + 3);
    }
    #[test]
    fn a_peer_without_rows_answers_with_a_failure_and_bad_row_sets_are_refused() {
        let (peer, transport) = serving(None);
        let address: SocketAddr = "127.0.0.1:1".parse().unwrap();
        let input = vec![1.0_f32; 8];
        assert!(
            peer.project_rows_with(
                &transport,
                address,
                &input,
                Duration::from_secs(1),
                transport.remote.advertisement(),
                matrix::VOCABULARY_HEAD,
                6,
            )
            .is_err()
        );
        // A matrix has its own width (ADR 0098), so one narrower than the hidden size is served; a duplicate is still refused (below).
        let bare = Peer::new(config()).unwrap();
        let narrower = Bf16Tensor::new(2, 4, vec![0x3c00; 8], 16).unwrap();
        assert!(bare.with_dense_rows(DenseRows::new(0, 0, narrower)).is_ok());
        let twice = Peer::new(config())
            .unwrap()
            .with_dense_rows(DenseRows::new(0, 0, weights(2)))
            .unwrap();
        assert!(
            twice
                .with_dense_rows(DenseRows::new(0, 2, weights(2)))
                .is_err()
        );
    }
    /// ADR 0075: an owner holds the stacked query, key and value rows of every layer under their own identifier, next to the
    /// rows of the head, and answers each request with the matrix that was named.
    #[test]
    fn an_owner_answers_the_attention_rows_of_the_layer_that_was_named() {
        assert_eq!(
            (matrix::attention_qkv(0), matrix::attention_qkv(15)),
            (16, 31)
        );
        let salted = |rows: usize, salt: u32| {
            let words: Vec<u16> = (0..rows * 8)
                .map(|i| {
                    (((i as u32)
                        .wrapping_mul(2654435761)
                        .wrapping_add(salt * 7919)
                        >> 16) as u16
                        & 0x807f)
                        | 0x3c00
                })
                .collect();
            Bf16Tensor::new(rows, 8, words, rows * 8 * 2).unwrap()
        };
        let mut remote = Peer::new(config())
            .unwrap()
            .with_dense_rows(DenseRows::new(matrix::VOCABULARY_HEAD, 0, salted(6, 99)))
            .unwrap();
        for layer in [0, 3, 15] {
            remote = remote
                .with_dense_rows(DenseRows::new(
                    matrix::attention_qkv(layer),
                    0,
                    salted(6, layer as u32 + 1),
                ))
                .unwrap();
        }
        // The same layer twice is refused, as any duplicate identifier.
        assert!(
            Peer::new(config())
                .unwrap()
                .with_dense_rows(DenseRows::new(matrix::attention_qkv(3), 0, salted(6, 4)))
                .unwrap()
                .with_dense_rows(DenseRows::new(matrix::attention_qkv(3), 0, salted(6, 5)))
                .is_err()
        );
        let transport = RowsOnly {
            remote,
            calls: AtomicU64::new(0),
        };
        let peer = Peer::new(config()).unwrap();
        let address: SocketAddr = "127.0.0.1:1".parse().unwrap();
        let ad = transport.remote.advertisement();
        let input: Vec<f32> = (0..8).map(|i| i as f32 - 3.5).collect();
        let ask = |matrix: u32| {
            peer.project_rows_with(
                &transport,
                address,
                &input,
                Duration::from_secs(1),
                ad,
                matrix,
                6,
            )
        };
        for (matrix, salt) in [
            (matrix::VOCABULARY_HEAD, 99),
            (matrix::attention_qkv(0), 1),
            (matrix::attention_qkv(3), 4),
            (matrix::attention_qkv(15), 16),
        ] {
            let expected = salted(6, salt)
                .project_threads(&input, 24, Bf16Kernel::Auto, 1)
                .unwrap();
            assert_eq!(
                ask(matrix)
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "matrix {matrix}"
            );
        }
        // A layer this owner holds no rows for is a failure, not another layer's rows.
        assert!(ask(matrix::attention_qkv(7)).is_err());
    }
}
