use super::*;
use mesh_engine::{Config, Model, ReferenceBackend};
use mesh_storage::DiskStore;
use std::{fs, io::Read, path::PathBuf};
struct Store {
    path: PathBuf,
    disk: DiskStore,
}
impl Store {
    fn new(config: Config, parity: Option<usize>) -> Self {
        let mut nonce = [0; 8];
        getrandom::fill(&mut nonce).unwrap();
        let path = std::env::temp_dir().join(format!(
            "mesh-peer-process-cache-{:016x}",
            u64::from_be_bytes(nonce)
        ));
        let owned: Vec<_> = (0..config.experts)
            .filter(|id| parity.is_some_and(|p| id % 2 == p))
            .collect();
        let disk = DiskStore::create_subset(&path, config, 1024 * 1024, &owned).unwrap();
        Self { path, disk }
    }
    fn flags(&self) -> Vec<std::ffi::OsString> {
        vec![
            "--cache-dir".into(),
            self.path.as_os_str().to_owned(),
            "--cache-budget-mib".into(),
            "1".into(),
        ]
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
fn reference() -> Model {
    (0..100)
        .map(|seed| {
            Model::new(Config {
                experts: 16,
                input_size: 8,
                hidden_size: 16,
                seed,
                memory_budget_bytes: 1024 * 1024,
                ..Config::default()
            })
            .unwrap()
        })
        .find(|m| {
            let r = m.routes(&m.input()).unwrap();
            r[0].expert % 2 != r[1].expert % 2
        })
        .unwrap()
}
fn start_cached(
    store: &Store,
    security: Vec<std::ffi::OsString>,
    subset: &str,
    connections: usize,
) -> (Guard, String, mpsc::Receiver<String>) {
    start_cached_mode(store, security, subset, connections, false)
}
fn start_cached_mode(
    store: &Store,
    security: Vec<std::ffi::OsString>,
    subset: &str,
    connections: usize,
    persistent: bool,
) -> (Guard, String, mpsc::Receiver<String>) {
    start_cached_transport(store, security, subset, connections, persistent, false)
}
fn start_cached_transport(
    store: &Store,
    security: Vec<std::ffi::OsString>,
    subset: &str,
    connections: usize,
    persistent: bool,
    quic: bool,
) -> (Guard, String, mpsc::Receiver<String>) {
    let mut server = Guard(
        Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
            .args(["serve", "127.0.0.1:0", &connections.to_string(), subset])
            .args(store.flags())
            .args(security)
            .args(if persistent {
                vec!["--persistent"]
            } else {
                vec![]
            })
            .args(if quic { vec!["--quic"] } else { vec![] })
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let stdout = server.0.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    let (end_tx, end_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let _ = tx.send(line);
        let mut rest = String::new();
        reader.read_to_string(&mut rest).unwrap();
        let _ = end_tx.send(rest);
    });
    let ready = rx.recv_timeout(Duration::from_secs(10)).unwrap();
    let address = ready
        .trim()
        .strip_prefix("READY ")
        .expect("cached READY")
        .to_owned();
    (server, address, end_rx)
}
#[test]
fn quic_partial_stores_match_reference_and_reuse_authenticated_connection() {
    let model = reference();
    let expected = model
        .infer(&model.input(), &ReferenceBackend)
        .unwrap()
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let local = Store::new(model.config().clone(), Some(1));
    let remote = Store::new(model.config().clone(), Some(0));
    let a = TestIdentity::new();
    let b = TestIdentity::new();
    let (_server, address, summary) =
        start_cached_transport(&remote, b.flags(&a), "even", 1, false, true);
    let result = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
        .args(["run-distributed", &address, "--quic", "--iterations", "3"])
        .args(local.flags())
        .args(a.flags(&b))
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let text = String::from_utf8(result.stdout).unwrap();
    assert_eq!(text.lines().count(), 3);
    for line in text.lines() {
        assert!(line.ends_with(&format!("\"output\":[{expected}]}}")));
        assert!(line.contains("\"transport\":\"quic-mtls\""));
        assert!(line.contains("\"connections\":1"));
        assert!(line.contains("\"failures\":0"));
    }
    let last = text.lines().last().unwrap();
    assert!(last.contains("\"requests\":6"));
    assert!(last.contains("\"reused_requests\":5"));
    assert!(
        summary
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
            .contains("\"hits\":2")
    );
}
#[test]
fn quic_rollover_preserves_all_inferences() {
    let model = reference();
    let local = Store::new(model.config().clone(), Some(1));
    let remote = Store::new(model.config().clone(), Some(0));
    let a = TestIdentity::new();
    let b = TestIdentity::new();
    let (_server, address, summary) =
        start_cached_transport(&remote, b.flags(&a), "even", 2, false, true);
    let result = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
        .args(["run-distributed", &address, "--quic", "--iterations", "130"])
        .args(local.flags())
        .args(a.flags(&b))
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let text = String::from_utf8(result.stdout).unwrap();
    assert_eq!(text.lines().count(), 130);
    let last = text.lines().last().unwrap();
    assert!(last.contains("\"connections\":2"));
    assert!(last.contains("\"requests\":260"));
    assert!(last.contains("\"failures\":0"));
    assert!(
        summary
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
            .contains("\"hits\":129")
    );
}
#[test]
fn quic_untrusted_server_never_loads_experts_and_options_are_explicit() {
    assert!(
        !Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
            .args(["serve", "127.0.0.1:0", "--quic"])
            .output()
            .unwrap()
            .status
            .success()
    );
    assert!(
        !Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
            .args(["serve", "127.0.0.1:0", "--quic", "--persistent"])
            .output()
            .unwrap()
            .status
            .success()
    );
    let model = reference();
    let local = Store::new(model.config().clone(), Some(1));
    let remote = Store::new(model.config().clone(), Some(0));
    let a = TestIdentity::new();
    let b = TestIdentity::new();
    let wrong = TestIdentity::new();
    let (_server, address, summary) =
        start_cached_transport(&remote, b.flags(&a), "even", 1, false, true);
    let result = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
        .args(["run-distributed", &address, "--quic"])
        .args(local.flags())
        .args(a.flags(&wrong))
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    let summary = summary.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(summary.contains("\"loads\":0"));
    assert!(summary.contains("\"bytes_read\":0"));
}
#[test]
fn persistent_partial_stores_reuse_one_plaintext_or_tls_connection() {
    let reference = reference();
    let expected = reference
        .infer(&reference.input(), &ReferenceBackend)
        .unwrap()
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let a = TestIdentity::new();
    let b = TestIdentity::new();
    for tls in [false, true] {
        let local = Store::new(reference.config().clone(), Some(1));
        let remote = Store::new(reference.config().clone(), Some(0));
        let (_server, address, summary) = start_cached_mode(
            &remote,
            if tls { b.flags(&a) } else { vec![] },
            "even",
            1,
            true,
        );
        let result = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
            .args([
                "run-distributed",
                &address,
                "--persistent",
                "--iterations",
                "3",
            ])
            .args(local.flags())
            .args(if tls { a.flags(&b) } else { vec![] })
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let text = String::from_utf8(result.stdout).unwrap();
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        for line in &lines {
            assert!(line.ends_with(&format!("\"output\":[{expected}]}}")));
            assert!(line.contains("\"connections\":1"));
            assert!(line.contains("\"failures\":0"));
        }
        assert!(lines[2].contains("\"requests\":6"));
        assert!(lines[2].contains("\"reused_requests\":5"));
        assert!(
            summary
                .recv_timeout(Duration::from_secs(10))
                .unwrap()
                .contains("\"loads\":1")
        );
    }
}
#[test]
fn persistent_request_limit_rolls_over_without_lost_or_duplicate_work() {
    let reference = reference();
    let local = Store::new(reference.config().clone(), Some(1));
    let remote = Store::new(reference.config().clone(), Some(0));
    let (_server, address, summary) = start_cached_mode(&remote, vec![], "even", 2, true);
    let result = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
        .args([
            "run-distributed",
            &address,
            "--persistent",
            "--iterations",
            "130",
        ])
        .args(local.flags())
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let text = String::from_utf8(result.stdout).unwrap();
    assert_eq!(text.lines().count(), 130);
    let last = text.lines().last().unwrap();
    assert!(last.contains("\"connections\":2"));
    assert!(last.contains("\"requests\":260"));
    assert!(last.contains("\"reused_requests\":258"));
    assert!(last.contains("\"failures\":0"));
    assert!(
        summary
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
            .contains("\"hits\":129")
    );
}
#[test]
fn persistent_tls_rejects_untrusted_server_before_loading_experts() {
    let reference = reference();
    let local = Store::new(reference.config().clone(), Some(1));
    let remote = Store::new(reference.config().clone(), Some(0));
    let a = TestIdentity::new();
    let b = TestIdentity::new();
    let unrelated = TestIdentity::new();
    let (_server, address, summary) = start_cached_mode(&remote, b.flags(&a), "even", 1, true);
    let result = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
        .args(["run-distributed", &address, "--persistent"])
        .args(local.flags())
        .args(a.flags(&unrelated))
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    let summary = summary.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(summary.contains("\"loads\":0"));
    assert!(summary.contains("\"bytes_read\":0"));
}
#[test]
fn separate_partial_stores_execute_plaintext_and_mutual_tls() {
    let reference = reference();
    let expected = reference
        .infer(&reference.input(), &ReferenceBackend)
        .unwrap()
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let a = TestIdentity::new();
    let b = TestIdentity::new();
    for tls in [false, true] {
        let local = Store::new(reference.config().clone(), Some(1));
        let remote = Store::new(reference.config().clone(), Some(0));
        assert_eq!(fs::read_dir(&local.path).unwrap().count(), 9);
        let (_server, address, summary) =
            start_cached(&remote, if tls { b.flags(&a) } else { vec![] }, "even", 6);
        let result = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
            .args(["run-distributed", &address, "--iterations", "3"])
            .args(local.flags())
            .args(if tls { a.flags(&b) } else { vec![] })
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let text = String::from_utf8(result.stdout).unwrap();
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        for line in &lines {
            assert!(line.ends_with(&format!("\"output\":[{expected}]}}")));
            assert!(line.contains("\"remote_experts\":1"));
            assert!(line.contains("\"loads\":1"));
        }
        assert!(lines[0].contains("\"hits\":0"));
        assert!(lines[2].contains("\"hits\":2"));
        let summary = summary.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(summary.contains("\"loads\":1"));
        assert!(summary.contains("\"hits\":2"));
    }
}
#[test]
fn all_selected_experts_can_be_remote_without_local_weight_files() {
    let reference = reference();
    let mut c = reference.config().clone();
    // Find a seed where both selected experts are even, then keep only the even provider files.
    c.seed = (0..100)
        .find(|seed| {
            let mut c = c.clone();
            c.seed = *seed;
            let m = Model::new(c).unwrap();
            m.routes(&m.input())
                .unwrap()
                .iter()
                .all(|r| r.expert % 2 == 0)
        })
        .unwrap();
    let model = Model::new(c.clone()).unwrap();
    let expected = model
        .infer(&model.input(), &ReferenceBackend)
        .unwrap()
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let local = Store::new(c.clone(), None);
    let remote = Store::new(c, Some(0));
    let (_server, address, summary) = start_cached(&remote, vec![], "even", 3);
    let result = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
        .args(["run-distributed", &address])
        .args(local.flags())
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let output = String::from_utf8(result.stdout).unwrap();
    assert!(output.contains("\"remote_experts\":2"));
    assert!(output.contains("\"loads\":0"));
    assert!(output.contains(&format!("\"output\":[{expected}]")));
    assert!(
        summary
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
            .contains("\"loads\":2")
    );
    assert_eq!(fs::read_dir(&local.path).unwrap().count(), 1);
}
#[test]
fn corrupted_remote_weight_propagates_failure_without_output() {
    let model = reference();
    let remote = Store::new(model.config().clone(), Some(0));
    let local = Store::new(model.config().clone(), Some(1));
    let id = model
        .routes(&model.input())
        .unwrap()
        .iter()
        .find(|r| r.expert % 2 == 0)
        .unwrap()
        .expert;
    let path = remote.disk.expert_path(id).unwrap();
    let mut bytes = fs::read(&path).unwrap();
    bytes[21] ^= 1;
    fs::write(path, bytes).unwrap();
    let (_server, address, summary) = start_cached(&remote, vec![], "even", 2);
    let result = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
        .args(["run-distributed", &address])
        .args(local.flags())
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8_lossy(&result.stderr).contains("remote expert error 1"));
    let summary = summary.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(summary.contains("\"load_errors\":1"));
    assert!(summary.contains("\"resident_bytes\":0"));
}
#[test]
fn invalid_cache_options_fail_before_listening() {
    for flags in [
        vec!["--cache-budget-mib", "1"],
        vec!["--iterations", "0"],
        vec![
            "--cache-dir",
            "missing-store",
            "--router-budget-mib",
            "18446744073709551615",
        ],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
            .args(["serve", "127.0.0.1:0"])
            .args(flags)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
    }
}

#[test]
fn varying_trace_matches_external_oracle_on_complementary_stores() {
    let model = reference();
    let local = Store::new(model.config().clone(), Some(0));
    let remote = Store::new(model.config().clone(), Some(1));
    let a = TestIdentity::new();
    let b = TestIdentity::new();
    for quic in [false, true] {
        let (_server, address, _) =
            start_cached_transport(&remote, b.flags(&a), "odd", 1, !quic, quic);
        let result = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
            .args(["run-trace", &address, "--iterations", "32"])
            .arg(if quic { "--quic" } else { "--persistent" })
            .args(local.flags())
            .args(a.flags(&b))
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let text = String::from_utf8(result.stdout).unwrap();
        assert_eq!(text.lines().count(), 32);
        let mut seen = std::collections::BTreeSet::new();
        for (index, line) in text.lines().enumerate() {
            let input = mesh_engine::trace_input(model.config(), index).unwrap();
            let routes = model.routes(&input).unwrap();
            seen.extend(routes.iter().map(|route| route.expert));
            let expected = model
                .infer(&input, &ReferenceBackend)
                .unwrap()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",");
            assert!(line.contains(&format!("\"input_index\":{index},")));
            assert!(line.ends_with(&format!("\"output\":[{expected}]}}")));
            assert!(line.contains("\"failures\":0"));
        }
        assert!(seen.len() > 8);
        assert_eq!(fs::read_dir(&local.path).unwrap().count(), 9);
        assert_eq!(fs::read_dir(&remote.path).unwrap().count(), 9);
    }
    // A manifest-only local executor cannot regenerate a selected missing expert.
    let empty = Store::new(model.config().clone(), None);
    let (_server, address, _) = start_cached_mode(&remote, b.flags(&a), "odd", 1, true);
    let index = (0..32)
        .find(|index| {
            let input = mesh_engine::trace_input(model.config(), *index).unwrap();
            model
                .routes(&input)
                .unwrap()
                .iter()
                .any(|route| route.expert % 2 == 0)
        })
        .unwrap();
    let failed = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
        .args([
            "run-trace",
            &address,
            "--persistent",
            "--trace-start",
            &index.to_string(),
        ])
        .args(empty.flags())
        .args(a.flags(&b))
        .output()
        .unwrap();
    assert!(!failed.status.success());
    assert!(failed.stdout.is_empty());
    assert_eq!(fs::read_dir(&empty.path).unwrap().count(), 1);
}

#[test]
fn roundtrip_variants_match_reference_over_authenticated_tcp_and_quic() {
    let model = reference();
    let local = Store::new(model.config().clone(), Some(0));
    // This benchmark has an explicit complete local oracle, not a capacity claim.
    let full = Store::new(model.config().clone(), Some(1));
    for id in (1..model.config().experts).step_by(2) {
        fs::copy(
            full.disk.expert_path(id).unwrap(),
            local.disk.expert_path(id).unwrap(),
        )
        .unwrap();
    }
    let a = TestIdentity::new();
    let b = TestIdentity::new();
    for quic in [false, true] {
        let (_server, address, summary) = start_cached_transport(
            &local,
            {
                let mut flags = b.flags(&a);
                flags.push("--expert-batches".into());
                flags
            },
            "all",
            1,
            !quic,
            quic,
        );
        let result = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
            .args(["bench-roundtrips", &address, "--iterations", "3"])
            .arg(if quic { "--quic" } else { "--persistent" })
            .args(local.flags())
            .args(a.flags(&b))
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let text = String::from_utf8(result.stdout).unwrap();
        let rows: Vec<_> = text.lines().collect();
        assert_eq!(rows.len(), 3);
        for row in &rows {
            assert!(row.contains("\"matched\":true"));
            assert!(row.contains("\"max_abs_error\":0"));
        }
        assert!(
            rows[2].contains(
                "\"connections\":1,\"requests\":22,\"reused_requests\":21,\"failures\":0"
            )
        );
        assert!(rows[1].contains("\"metadata_prepare_us\":0,"));
        assert!(
            summary
                .recv_timeout(Duration::from_secs(10))
                .unwrap()
                .contains("\"loads\":2")
        );
    }
}
