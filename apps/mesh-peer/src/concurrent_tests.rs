//! A sealed resident peer serves many requests at once, and answers each as the same peer one at a time does (ADR 0073).
//! Authored BF16 experts, no network.
use super::{
    Peer,
    catalog_fixture::{EXPERTS, INPUT, POLICY, fixture, transport},
};
use mesh_engine::ReferenceBackend;
use mesh_model::RealCatalog;
use mesh_protocol::Message;

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}
fn row(salt: usize) -> Vec<f32> {
    (0..INPUT)
        .map(|j| 0.5 * (((j * 17 + salt * 29 + 3) % 101) as f32 / 101. - 0.5))
        .collect()
}

#[test]
fn a_resident_peer_answers_concurrent_requests_exactly_as_when_asked_one_at_a_time() {
    let root = std::env::temp_dir().join(format!("mesh-concurrent-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    fixture(&root);
    let tls = transport();
    let all: Vec<u32> = (0..EXPERTS as u32).collect();
    let open = || RealCatalog::open(&root, 64 << 20, 1 << 30).unwrap();
    // The same experts through the locked path (not sealed) and through the sealed shard.
    let locked = Peer::with_real_experts_policy(open(), all.clone(), &tls, POLICY).unwrap();
    let sealed = Peer::with_resident_real_experts(open(), all.clone(), &tls, POLICY).unwrap();
    let cases: Vec<(usize, usize, Vec<f32>)> = (0..EXPERTS)
        .flat_map(|id| {
            [1usize, 2, 5].map(|tokens| {
                (
                    id,
                    tokens,
                    (0..tokens).flat_map(|t| row(id * 7 + t)).collect(),
                )
            })
        })
        .collect();
    let want: Vec<Vec<u32>> = cases
        .iter()
        .map(|(id, tokens, input)| {
            bits(
                &locked
                    .model()
                    .execute_expert_tokens(*id, input, *tokens, &ReferenceBackend)
                    .unwrap(),
            )
        })
        .collect();
    // Many threads at once, directly and through the message handler.
    std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..8)
            .map(|worker| {
                let (sealed, cases, want) = (&sealed, &cases, &want);
                scope.spawn(move || {
                    for round in 0..10 {
                        for (i, (id, tokens, input)) in cases.iter().enumerate() {
                            let got = sealed
                                .model()
                                .execute_expert_tokens(*id, input, *tokens, &ReferenceBackend)
                                .unwrap();
                            assert_eq!(
                                &bits(&got),
                                &want[i],
                                "worker {worker} round {round} case {i}"
                            );
                        }
                    }
                })
            })
            .collect();
        for job in jobs {
            job.join().expect("a worker panicked");
        }
    });
    // The message handler (what a connection runs) is concurrent too: one-token executes from several threads. The
    // locked peer answers one request at a time (a concurrent one is refused as busy), so its answers come first.
    let advertisement = sealed.advertisement().clone();
    let ask = |worker: usize, id: usize| Message::Execute {
        request_id: (worker * 1000 + id) as u64,
        peer_id: advertisement.peer_id,
        model_id: advertisement.model_id,
        expert: id as u32,
        input: row(100 + id + worker),
    };
    let answers: Vec<Vec<Vec<u32>>> = (0..4)
        .map(|worker| {
            (0..EXPERTS)
                .map(|id| match locked.handle(ask(worker, id)) {
                    Message::Output { output, .. } => bits(&output),
                    other => panic!("the locked peer failed: {other:?}"),
                })
                .collect()
        })
        .collect();
    std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..4)
            .map(|worker| {
                let (sealed, ask, answers) = (&sealed, &ask, &answers);
                scope.spawn(move || {
                    for _ in 0..10 {
                        for (id, expected) in answers[worker].iter().enumerate() {
                            let Message::Output { output, .. } = sealed.handle(ask(worker, id))
                            else {
                                panic!("a request failed: worker {worker} expert {id}");
                            };
                            assert_eq!(&bits(&output), expected, "worker {worker} expert {id}");
                        }
                    }
                })
            })
            .collect();
        for job in jobs {
            job.join().expect("a handler thread panicked");
        }
    });
    std::fs::remove_dir_all(&root).unwrap();
}
