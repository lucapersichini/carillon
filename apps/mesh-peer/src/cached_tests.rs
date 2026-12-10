use super::*;
use mesh_storage::{CachedModel, DiskStore};
use std::{fs, path::PathBuf};
struct Store {
    path: PathBuf,
    disk: DiskStore,
}
impl Store {
    fn new(config: Config) -> Self {
        let mut nonce = [0; 8];
        getrandom::fill(&mut nonce).unwrap();
        let path = std::env::temp_dir().join(format!(
            "mesh-peer-cache-{:016x}",
            u64::from_be_bytes(nonce)
        ));
        let disk = DiskStore::create(&path, config, 16 * 1024 * 1024).unwrap();
        Self { path, disk }
    }
    fn model(&self) -> CachedModel {
        CachedModel::open(&self.path, self.disk.expert_payload_bytes(), 1024 * 1024).unwrap()
    }
    fn keep(&self, ids: &[usize]) {
        for id in 0..self.disk.config().experts {
            if !ids.contains(&id) {
                fs::remove_file(self.disk.expert_path(id).unwrap()).unwrap();
            }
        }
    }
}
impl Drop for Store {
    fn drop(&mut self) {
        if let Ok(entries) = fs::read_dir(&self.path) {
            for e in entries.flatten() {
                let _ = fs::remove_file(e.path());
            }
            let _ = fs::remove_dir(&self.path);
        }
    }
}
fn config() -> Config {
    Config {
        experts: 16,
        top_k: 2,
        input_size: 8,
        hidden_size: 16,
        memory_budget_bytes: 1024 * 1024,
        ..Config::default()
    }
}
fn request(peer: &Peer, id: u32) -> Message {
    Message::Execute {
        request_id: 42,
        peer_id: peer.advertisement.peer_id,
        model_id: peer.advertisement.model_id,
        expert: id,
        input: peer.model.input(),
    }
}

#[test]
fn scheduled_manifest_only_requester_uses_remote_weights_with_one_expert_cache() {
    use mesh_scheduler::{ExpertCost, Queues};
    let reference = Model::new(config()).unwrap();
    let input = reference.input();
    let a = Store::new(config());
    a.keep(&[]);
    let b = Store::new(config());
    let local = Peer::with_cached_experts(a.model(), vec![]).unwrap();
    let remote = Arc::new(Peer::with_cached_experts(b.model(), (0..16).collect()).unwrap());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let service = remote.clone();
    let worker = std::thread::spawn(move || service.serve(listener, 2, Duration::from_secs(2)));
    let costs: Vec<_> = reference
        .routes(&input)
        .unwrap()
        .iter()
        .map(|route| ExpertCost {
            expert: route.expert as u32,
            local: None,
            remote: Some(Duration::from_millis(1)),
        })
        .collect();
    let result = local
        .infer_scheduled_advertised_with(
            &LoopbackTransport,
            address,
            &input,
            Duration::from_secs(2),
            remote.advertisement(),
            &costs,
            Queues::default(),
        )
        .unwrap();
    worker.join().unwrap().unwrap();
    assert_eq!(
        result.output,
        reference.infer(&input, &ReferenceBackend).unwrap()
    );
    assert_eq!(result.plan.remote_count(), 2);
    let local_stats = local.model.cache_stats().unwrap().unwrap();
    let remote_stats = remote.model.cache_stats().unwrap().unwrap();
    assert_eq!((local_stats.loads, local_stats.bytes_read), (0, 0));
    assert_eq!((remote_stats.loads, remote_stats.evictions), (2, 1));
    assert!(remote_stats.peak_payload_bytes <= b.disk.expert_payload_bytes());
}
#[test]
fn cached_advertisement_and_rejections_do_not_materialize_weights() {
    let store = Store::new(config());
    store.keep(&[]);
    let peer = Peer::with_cached_experts(store.model(), vec![0]).unwrap();
    assert_eq!(peer.model.cache_stats().unwrap().unwrap().loads, 0);
    assert!(matches!(
        peer.handle(Message::Describe { request_id: 1 }),
        Message::Advertise { .. }
    ));
    assert!(matches!(
        peer.handle(request(&peer, 1)),
        Message::Failure { code: 4, .. }
    ));
    let mut wrong = request(&peer, 0);
    if let Message::Execute { model_id, .. } = &mut wrong {
        model_id[0] ^= 1;
    }
    assert!(matches!(
        peer.handle(wrong),
        Message::Failure { code: 3, .. }
    ));
    for input in [vec![0.], vec![f32::NAN; 8]] {
        let mut bad = request(&peer, 0);
        if let Message::Execute { input: values, .. } = &mut bad {
            *values = input;
        }
        assert!(matches!(peer.handle(bad), Message::Failure { code: 1, .. }));
    }
    let stats = peer.model.cache_stats().unwrap().unwrap();
    assert_eq!((stats.misses, stats.bytes_read), (0, 0));
}
#[test]
fn distributed_output_matches_with_complementary_missing_files() {
    let reference = Model::new(config()).unwrap();
    let input = reference.input();
    let routes = reference.routes(&input).unwrap();
    let remote = routes[0].expert;
    let local = routes[1].expert;
    let a = Store::new(config());
    a.keep(&[local]);
    let b = Store::new(config());
    b.keep(&[remote]);
    let client = Peer::with_cached_experts(a.model(), vec![local as u32]).unwrap();
    let server = Peer::with_cached_experts(b.model(), vec![remote as u32]).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let thread = std::thread::spawn(move || {
        server.serve(listener, 4, Duration::from_secs(2)).unwrap();
        server.model.cache_stats().unwrap().unwrap()
    });
    for _ in 0..2 {
        let actual = client
            .infer_remote_report_with(&LoopbackTransport, address, &input, Duration::from_secs(2))
            .unwrap();
        assert_eq!(
            actual.output,
            reference.infer(&input, &ReferenceBackend).unwrap()
        );
        assert_eq!(actual.remote_experts, 1);
    }
    let local_stats = client.model.cache_stats().unwrap().unwrap();
    let remote_stats = thread.join().unwrap();
    for stats in [local_stats, remote_stats] {
        assert_eq!((stats.loads, stats.hits), (1, 1));
        assert!(stats.peak_payload_bytes <= a.disk.expert_payload_bytes());
    }
}
#[test]
fn missing_and_corrupt_weights_fail_then_recover_and_pinning_is_explicit() {
    let store = Store::new(config());
    let model = store.model();
    let lease = model.cache().acquire(0).unwrap();
    let peer = Peer::with_cached_experts(model, vec![0, 1]).unwrap();
    assert!(matches!(
        peer.handle(request(&peer, 1)),
        Message::Failure { code: 6, .. }
    ));
    drop(lease);
    let path = store.disk.expert_path(1).unwrap();
    let original = fs::read(&path).unwrap();
    fs::remove_file(&path).unwrap();
    assert!(matches!(
        peer.handle(request(&peer, 1)),
        Message::Failure { code: 1, .. }
    ));
    let mut bad = original.clone();
    bad[21] ^= 1;
    fs::write(&path, bad).unwrap();
    assert!(matches!(
        peer.handle(request(&peer, 1)),
        Message::Failure { code: 1, .. }
    ));
    assert_eq!(peer.model.cache_stats().unwrap().unwrap().resident_bytes, 0);
    fs::write(&path, original).unwrap();
    assert!(matches!(
        peer.handle(request(&peer, 1)),
        Message::Output { .. }
    ));
    let stats = peer.model.cache_stats().unwrap().unwrap();
    assert_eq!((stats.load_errors, stats.busy), (2, 1));
}
#[test]
fn memory_and_cached_peers_share_model_identity() {
    let invalid_config = Config {
        experts: MAX_EXPERTS + 1,
        memory_budget_bytes: 0,
        ..config()
    };
    assert_eq!(
        Peer::with_experts(invalid_config, vec![])
            .err()
            .unwrap()
            .kind(),
        io::ErrorKind::InvalidData
    );
    let store = Store::new(config());
    let cached = Peer::with_cached_experts(store.model(), vec![0]).unwrap();
    let memory = Peer::new(config()).unwrap();
    assert_eq!(cached.advertisement.model_id, memory.advertisement.model_id);
    assert_eq!(
        cached
            .model
            .infer(&cached.model.input(), &ReferenceBackend)
            .unwrap(),
        memory
            .model
            .infer(&memory.model.input(), &ReferenceBackend)
            .unwrap()
    );
    assert!(Peer::with_cached_experts(store.model(), vec![1, 0]).is_err());
}

#[test]
fn batch_prevalidation_touches_no_weights_and_sequential_loading_stays_bounded() {
    let store = Store::new(config());
    store.keep(&[0, 2]);
    let peer = Peer::with_cached_experts(store.model(), vec![0, 2]).unwrap();
    assert!(matches!(
        peer.handle(Message::ExecuteBatch {
            request_id: 9,
            peer_id: peer.advertisement.peer_id,
            model_id: peer.advertisement.model_id,
            experts: vec![0, 2],
            input: peer.model.input()
        }),
        Message::Failure { code: 7, .. }
    ));
    assert_eq!(peer.model.cache_stats().unwrap().unwrap().loads, 0);
    let peer = peer.with_expert_batches();
    let a = peer.advertisement();
    let request = |experts| Message::ExecuteBatch {
        request_id: 9,
        peer_id: a.peer_id,
        model_id: a.model_id,
        experts,
        input: peer.model.input(),
    };
    assert!(matches!(
        peer.handle(request(vec![0, 1])),
        Message::Failure { code: 4, .. }
    ));
    assert_eq!(peer.model.cache_stats().unwrap().unwrap().loads, 0);
    assert!(
        matches!(peer.handle(request(vec![0,2])),Message::BatchOutput{output,..} if output.len()==16)
    );
    let stats = peer.model.cache_stats().unwrap().unwrap();
    assert_eq!(stats.loads, 2);
    assert_eq!(stats.evictions, 1);
    assert_eq!(stats.peak_payload_bytes, store.disk.expert_payload_bytes());
    // A failure after one expert has executed discards partial output, not its cache effects.
    fs::remove_file(store.disk.expert_path(2).unwrap()).unwrap();
    assert!(matches!(
        peer.handle(request(vec![0, 2])),
        Message::Failure { code: 1, .. }
    ));
}
