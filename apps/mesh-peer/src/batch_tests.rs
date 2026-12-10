//! Expert token groups and head rows over the wire answer like the same work one token at a time, bit for bit.
//! Authored BF16 experts, an in-process transport.
use super::{
    Peer, Transport,
    catalog_fixture::{EXPERTS, INPUT, POLICY, fixture, transport},
    dense_rows::{DenseRows, matrix},
};
use mesh_engine::bf16::{Bf16Kernel, Bf16Tensor};
use mesh_model::RealCatalog;
use mesh_protocol::{Advertisement, Message};
use std::{io, net::SocketAddr, sync::Mutex, time::Duration};

/// Hands every request to a peer in this process and remembers which kinds were sent.
struct Direct {
    remote: Peer,
    sent: Mutex<Vec<&'static str>>,
}
fn copy(message: &Message) -> Message {
    match message {
        Message::Execute {
            request_id,
            peer_id,
            model_id,
            expert,
            input,
        } => Message::Execute {
            request_id: *request_id,
            peer_id: *peer_id,
            model_id: *model_id,
            expert: *expert,
            input: input.clone(),
        },
        Message::ExecuteTokens {
            request_id,
            peer_id,
            model_id,
            expert,
            tokens,
            input,
        } => Message::ExecuteTokens {
            request_id: *request_id,
            peer_id: *peer_id,
            model_id: *model_id,
            expert: *expert,
            tokens: *tokens,
            input: input.clone(),
        },
        Message::ProjectRows {
            request_id,
            peer_id,
            model_id,
            matrix,
            input,
        } => Message::ProjectRows {
            request_id: *request_id,
            peer_id: *peer_id,
            model_id: *model_id,
            matrix: *matrix,
            input: input.clone(),
        },
        Message::ProjectRowsTokens {
            request_id,
            peer_id,
            model_id,
            matrix,
            tokens,
            input,
        } => Message::ProjectRowsTokens {
            request_id: *request_id,
            peer_id: *peer_id,
            model_id: *model_id,
            matrix: *matrix,
            tokens: *tokens,
            input: input.clone(),
        },
        Message::ExecuteGroups {
            request_id,
            peer_id,
            model_id,
            experts,
            tokens,
            input,
        } => Message::ExecuteGroups {
            request_id: *request_id,
            peer_id: *peer_id,
            model_id: *model_id,
            experts: experts.clone(),
            tokens: tokens.clone(),
            input: input.clone(),
        },
        other => panic!("not used by these tests: {other:?}"),
    }
}
impl Transport for Direct {
    fn invoke(&self, _: SocketAddr, message: &Message, _: Duration) -> io::Result<Message> {
        self.sent.lock().unwrap().push(match message {
            Message::Execute { .. } => "execute",
            Message::ExecuteTokens { .. } => "execute-tokens",
            Message::ExecuteGroups { .. } => "execute-groups",
            Message::ProjectRows { .. } => "project-rows",
            Message::ProjectRowsTokens { .. } => "project-rows-tokens",
            _ => "other",
        });
        // The wire is part of what is under test: the request travels as bytes.
        let frame = mesh_protocol::encode(message)?;
        let decoded = mesh_protocol::read_message(&mut frame.as_slice())?;
        let reply = self.remote.handle(copy(&decoded));
        let frame = mesh_protocol::encode(&reply)?;
        mesh_protocol::read_message(&mut frame.as_slice())
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}
fn row(salt: usize) -> Vec<f32> {
    (0..INPUT)
        .map(|j| 0.5 * (((j * 17 + salt * 29 + 3) % 101) as f32 / 101. - 0.5))
        .collect()
}
fn peers(rows: Option<DenseRows>) -> (Peer, Direct, std::path::PathBuf) {
    if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
        // The authored experts use the split layout wherever the CPU allows; both layouts are exact.
    }
    // Tests run side by side: each takes a directory of its own.
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let root = std::env::temp_dir().join(format!(
        "mesh-batch-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&root);
    fixture(&root);
    let tls = transport();
    let all: Vec<u32> = (0..EXPERTS as u32).collect();
    let open = || RealCatalog::open(&root, 64 << 20, 1 << 30).unwrap();
    let mut remote = Peer::with_real_experts_policy(open(), all.clone(), &tls, POLICY).unwrap();
    if let Some(rows) = rows {
        remote = remote.with_dense_rows(rows).unwrap();
    }
    let local = Peer::with_real_experts_policy(open(), Vec::new(), &tls, POLICY).unwrap();
    (
        local,
        Direct {
            remote,
            sent: Mutex::new(Vec::new()),
        },
        root,
    )
}
/// The same, with the experts as a sealed resident shard, which is what an owner serves from and what can run groups side by side.
fn sealed_peers() -> (Peer, Direct, std::path::PathBuf) {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let root = std::env::temp_dir().join(format!(
        "mesh-sealed-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&root);
    fixture(&root);
    let tls = transport();
    let all: Vec<u32> = (0..EXPERTS as u32).collect();
    let open = || RealCatalog::open(&root, 64 << 20, 1 << 30).unwrap();
    let remote = Peer::with_resident_real_experts(open(), all, &tls, POLICY).unwrap();
    let local = Peer::with_real_experts_policy(open(), Vec::new(), &tls, POLICY).unwrap();
    (
        local,
        Direct {
            remote,
            sent: Mutex::new(Vec::new()),
        },
        root,
    )
}
fn ad(direct: &Direct) -> Advertisement {
    direct.remote.advertisement().clone()
}

#[test]
fn expert_token_groups_over_the_wire_equal_each_token_alone() {
    let (local, direct, root) = peers(None);
    let address: SocketAddr = "127.0.0.1:1".parse().unwrap();
    let advertisement = ad(&direct);
    let timeout = Duration::from_secs(1);
    let mut reference = RealCatalog::open(&root, 64 << 20, 1 << 30).unwrap();
    let rows: Vec<Vec<f32>> = (0..5).map(row).collect();
    let flat = |from: usize, count: usize| -> Vec<f32> { rows[from..from + count].concat() };
    let (three, one, two) = (flat(0, 3), flat(3, 1), flat(3, 2));
    let groups: [(u32, &[f32], usize); 3] = [(3, &three, 3), (5, &one, 1), (0, &two, 2)];
    let got = local
        .execute_advertised_token_groups_with(&direct, address, timeout, &advertisement, &groups)
        .unwrap();
    for ((expert, input, tokens), result) in groups.iter().zip(&got) {
        assert_eq!(result.len(), tokens * INPUT);
        for t in 0..*tokens {
            let want = reference
                .execute_bf16(
                    *expert as usize,
                    &input[t * INPUT..(t + 1) * INPUT],
                    Bf16Kernel::Auto,
                )
                .unwrap();
            assert_eq!(
                bits(&result[t * INPUT..(t + 1) * INPUT]),
                bits(&want),
                "expert {expert} token {t}"
            );
        }
    }
    // One token travels as the `Execute` of before; several as one `ExecuteTokens` each.
    assert_eq!(
        *direct.sent.lock().unwrap(),
        ["execute-tokens", "execute", "execute-tokens"]
    );
    // The ones that are not allowed.
    let bad: [&[(u32, &[f32], usize)]; 5] = [
        &[],
        &[(3, &three, 2)],
        &[(3, &one, 0)],
        &[(EXPERTS as u32, &one, 1)],
        &[(3, &three[..INPUT * 2 + 5], 3)],
    ];
    for groups in bad {
        assert!(
            local
                .execute_advertised_token_groups_with(
                    &direct,
                    address,
                    timeout,
                    &advertisement,
                    groups
                )
                .is_err()
        );
    }
    let many: Vec<(u32, &[f32], usize)> = (0..=super::MAX_PIPELINED_GROUPS as u32)
        .map(|e| (e % EXPERTS as u32, &one[..], 1))
        .collect();
    assert!(
        local
            .execute_advertised_token_groups_with(&direct, address, timeout, &advertisement, &many)
            .is_err()
    );
    // A peer that does not serve the expert refuses it with the code of "not served".
    let mut other = advertisement.clone();
    other.experts.retain(|&e| e != 3);
    assert!(
        local
            .execute_advertised_token_groups_with(&direct, address, timeout, &other, &groups)
            .is_err()
    );
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn the_groups_of_a_layer_in_one_request_equal_each_token_alone_side_by_side_or_one_by_one() {
    let (local, direct, root) = sealed_peers();
    let address: SocketAddr = "127.0.0.1:1".parse().unwrap();
    let advertisement = ad(&direct);
    let timeout = Duration::from_secs(1);
    let mut reference = RealCatalog::open(&root, 64 << 20, 1 << 30).unwrap();
    let rows: Vec<Vec<f32>> = (0..16).map(row).collect();
    let flat = |from: usize, count: usize| -> Vec<f32> { rows[from..from + count].concat() };
    // Seven experts with 1 to 5 tokens: more than three, so the pool has them side by side; a lone token among them.
    let sizes = [
        (3u32, 3usize),
        (5, 1),
        (0, 2),
        (9, 5),
        (11, 1),
        (7, 2),
        (1, 4),
    ];
    let inputs: Vec<Vec<f32>> = sizes
        .iter()
        .enumerate()
        .map(|(i, (_, t))| flat(i, *t))
        .collect();
    let groups: Vec<(u32, &[f32], usize)> = sizes
        .iter()
        .zip(&inputs)
        .map(|((e, t), input)| (*e, input.as_slice(), *t))
        .collect();
    let got = local
        .execute_advertised_groups_with(&direct, address, timeout, &advertisement, &groups)
        .unwrap();
    assert_eq!(got.len(), groups.len());
    for ((expert, input, tokens), result) in groups.iter().zip(&got) {
        assert_eq!(result.len(), tokens * INPUT);
        for t in 0..*tokens {
            let want = reference
                .execute_bf16(
                    *expert as usize,
                    &input[t * INPUT..(t + 1) * INPUT],
                    Bf16Kernel::Auto,
                )
                .unwrap();
            assert_eq!(
                bits(&result[t * INPUT..(t + 1) * INPUT]),
                bits(&want),
                "expert {expert} token {t}"
            );
        }
    }
    // All the groups travelled as one request.
    assert_eq!(*direct.sent.lock().unwrap(), ["execute-groups"]);
    // The same peer told to run them one by one, and the groups asked the way before (one request each): the same bits.
    let Direct { remote, .. } = direct;
    let one_by_one = Direct {
        remote: remote.with_groups_one_by_one().unwrap(),
        sent: Mutex::new(Vec::new()),
    };
    let again = local
        .execute_advertised_groups_with(&one_by_one, address, timeout, &advertisement, &groups)
        .unwrap();
    let apart = local
        .execute_advertised_token_groups_with(
            &one_by_one,
            address,
            timeout,
            &advertisement,
            &groups[..super::MAX_PIPELINED_GROUPS.min(groups.len())],
        )
        .unwrap();
    for ((a, b), c) in got.iter().zip(&again).zip(&apart) {
        assert_eq!(bits(a), bits(b));
        assert_eq!(bits(a), bits(c));
    }
    // Two groups, and a single one, are the same too.
    for count in [1usize, 2] {
        let few = local
            .execute_advertised_groups_with(
                &one_by_one,
                address,
                timeout,
                &advertisement,
                &groups[..count],
            )
            .unwrap();
        for (a, b) in got.iter().zip(&few) {
            assert_eq!(bits(a), bits(b));
        }
    }
    // The ones that are not allowed: none, a repeated expert, a wrong number of values, an expert the peer does not serve, too many tokens.
    let bad: Vec<Vec<(u32, &[f32], usize)>> = vec![
        vec![],
        vec![(3, &inputs[0], 3), (3, &inputs[0], 3)],
        vec![(3, &inputs[0], 2)],
        vec![(EXPERTS as u32, &inputs[0], 3)],
        vec![(3, &inputs[0][..INPUT], 0)],
    ];
    for groups in &bad {
        assert!(
            local
                .execute_advertised_groups_with(
                    &one_by_one,
                    address,
                    timeout,
                    &advertisement,
                    groups
                )
                .is_err()
        );
    }
    let mut other = advertisement.clone();
    other.experts.retain(|&e| e != 3);
    assert!(
        local
            .execute_advertised_groups_with(&one_by_one, address, timeout, &other, &groups)
            .is_err()
    );
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn the_groups_of_a_layer_are_cut_into_requests_by_their_number_and_their_values() {
    use super::group_chunks;
    let all = |chunks: &[std::ops::Range<usize>]| -> Vec<usize> {
        chunks.iter().flat_map(|c| c.clone()).collect()
    };
    // Few small groups: one request.
    assert_eq!(group_chunks(&[2048, 4096, 2048]), vec![0..3]);
    // More than sixteen groups: a request of sixteen and the rest.
    let many = vec![2048usize; 20];
    assert_eq!(group_chunks(&many), [0..16, 16..20]);
    // Values: 31 rows of 2,048 and the table of the groups fit, the 32nd does not.
    let wide = vec![2048usize; 32];
    let chunks = group_chunks(&wide);
    assert_eq!(chunks, [0..16, 16..32]);
    let big = vec![16 * 2048usize; 5];
    let chunks = group_chunks(&big);
    assert_eq!(chunks, [0..1, 1..2, 2..3, 3..4, 4..5]);
    assert_eq!(group_chunks(&[30_000, 30_000, 5_000]), vec![0..3]);
    for sizes in [
        many.clone(),
        wide,
        big,
        vec![30_000, 30_000, 5_000],
        vec![65_534],
    ] {
        let chunks = group_chunks(&sizes);
        assert_eq!(all(&chunks), (0..sizes.len()).collect::<Vec<_>>());
        for c in &chunks {
            let values: usize = sizes[c.clone()].iter().sum();
            assert!(c.len() <= mesh_protocol::MAX_GROUPS);
            assert!(values + 2 * c.len() <= mesh_protocol::MAX_ELEMENTS, "{c:?}");
        }
    }
    assert!(group_chunks(&[]).is_empty());
}

/// The attention output of Qwen3-30B-A3B is 2048 rows of 4096 columns, wider than the hidden size of 2048 (ADR 0098): a peer serves the rows of a matrix with the
/// width that matrix has, alone and for several tokens, and refuses an input of any other width.
#[test]
fn rows_of_a_matrix_wider_than_the_hidden_size_are_served_alone_and_together() {
    let wide = 2 * INPUT;
    let words: Vec<u16> = (0..8 * wide)
        .map(|i| (((i as u32).wrapping_mul(2654435761) >> 16) as u16 & 0x807f) | 0x3c00)
        .collect();
    let weights = Bf16Tensor::new(8, wide, words, 8 * wide * 2).unwrap();
    let id = matrix::attention_out(0);
    let (local, direct, root) = peers(Some(DenseRows::new(id, 0, weights)));
    let address: SocketAddr = "127.0.0.1:1".parse().unwrap();
    let advertisement = ad(&direct);
    let timeout = Duration::from_secs(1);
    let wide_row = |salt: usize| -> Vec<f32> {
        (0..wide)
            .map(|j| 0.5 * (((j * 13 + salt * 31 + 7) % 97) as f32 / 97. - 0.5))
            .collect()
    };
    for tokens in [1usize, 2, 5, 16] {
        let input: Vec<f32> = (0..tokens).flat_map(wide_row).collect();
        let together = if tokens == 1 {
            local
                .project_rows_with(&direct, address, &input, timeout, &advertisement, id, 8)
                .unwrap()
        } else {
            local
                .project_rows_tokens_with(
                    &direct,
                    address,
                    &input,
                    tokens,
                    timeout,
                    &advertisement,
                    id,
                    8,
                )
                .unwrap()
        };
        assert_eq!(together.len(), tokens * 8);
        for t in 0..tokens {
            let alone = local
                .project_rows_with(
                    &direct,
                    address,
                    &input[t * wide..(t + 1) * wide],
                    timeout,
                    &advertisement,
                    id,
                    8,
                )
                .unwrap();
            assert_eq!(
                bits(&together[t * 8..(t + 1) * 8]),
                bits(&alone),
                "tokens {tokens} token {t}"
            );
        }
    }
    // The hidden size is not the width of this matrix: an input of that width is refused by the peer that holds it, alone and in a group.
    assert!(
        local
            .project_rows_with(&direct, address, &row(0), timeout, &advertisement, id, 8)
            .is_err()
    );
    let narrow: Vec<f32> = (0..2).flat_map(row).collect();
    assert!(
        local
            .project_rows_tokens_with(&direct, address, &narrow, 2, timeout, &advertisement, id, 8)
            .is_err()
    );
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn head_rows_over_the_wire_equal_each_token_alone() {
    let words: Vec<u16> = (0..24 * INPUT)
        .map(|i| (((i as u32).wrapping_mul(2654435761) >> 16) as u16 & 0x807f) | 0x3c00)
        .collect();
    let weights = Bf16Tensor::new(24, INPUT, words, 24 * INPUT * 2).unwrap();
    let (local, direct, root) = peers(Some(DenseRows::new(matrix::VOCABULARY_HEAD, 0, weights)));
    let address: SocketAddr = "127.0.0.1:1".parse().unwrap();
    let advertisement = ad(&direct);
    let timeout = Duration::from_secs(1);
    for tokens in [1usize, 2, 3, 7, 16] {
        let input: Vec<f32> = (0..tokens).flat_map(row).collect();
        let together = local
            .project_rows_tokens_with(
                &direct,
                address,
                &input,
                tokens,
                timeout,
                &advertisement,
                matrix::VOCABULARY_HEAD,
                24,
            )
            .unwrap();
        assert_eq!(together.len(), tokens * 24);
        for t in 0..tokens {
            let alone = local
                .project_rows_with(
                    &direct,
                    address,
                    &input[t * INPUT..(t + 1) * INPUT],
                    timeout,
                    &advertisement,
                    matrix::VOCABULARY_HEAD,
                    24,
                )
                .unwrap();
            assert_eq!(
                bits(&together[t * 24..(t + 1) * 24]),
                bits(&alone),
                "tokens {tokens} token {t}"
            );
        }
    }
    // A batch whose reply would not fit a frame, a row count that is not what the peer holds, and too many tokens.
    let input: Vec<f32> = (0..2).flat_map(row).collect();
    assert!(
        local
            .project_rows_tokens_with(
                &direct,
                address,
                &input,
                2,
                timeout,
                &advertisement,
                matrix::VOCABULARY_HEAD,
                mesh_protocol::MAX_ELEMENTS
            )
            .is_err()
    );
    assert!(
        local
            .project_rows_tokens_with(
                &direct,
                address,
                &input,
                2,
                timeout,
                &advertisement,
                matrix::VOCABULARY_HEAD,
                25
            )
            .is_err()
    );
    assert!(
        local
            .project_rows_tokens_with(&direct, address, &input, 2, timeout, &advertisement, 9, 24)
            .is_err()
    );
    let too_many: Vec<f32> = (0..17).flat_map(row).collect();
    assert!(
        local
            .project_rows_tokens_with(
                &direct,
                address,
                &too_many,
                17,
                timeout,
                &advertisement,
                matrix::VOCABULARY_HEAD,
                24
            )
            .is_err()
    );
    std::fs::remove_dir_all(&root).unwrap();
}
