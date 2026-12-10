//! Independent-process acceptance tests for the universal peer command.
use mesh_engine::{Config, Model, ReferenceBackend};
use mesh_peer::node_identity;
use mesh_storage::DiskStore;
use std::{fs, net::TcpListener, path::Path, process::Command, time::Duration};

// Helpers are private to this test binary; cleanup removes only known files.
mod common {
    use super::*;
    use std::{
        io::{BufRead, BufReader, Read},
        path::PathBuf,
        process::{Child, ExitStatus, Stdio},
        sync::mpsc::{self, Receiver},
        time::Instant,
    };
    pub const DEADLINE: Duration = Duration::from_secs(30);
    pub struct Fixture {
        root: PathBuf,
        files: Vec<PathBuf>,
        dirs: Vec<PathBuf>,
    }
    impl Fixture {
        pub fn new() -> Self {
            let mut nonce = [0; 8];
            getrandom::fill(&mut nonce).unwrap();
            let root = std::env::temp_dir().join(format!(
                "mesh-node-process-{:016x}",
                u64::from_be_bytes(nonce)
            ));
            fs::create_dir(&root).unwrap();
            Self {
                root,
                files: vec![],
                dirs: vec![],
            }
        }
        pub fn identity(&mut self, name: &str) -> PathBuf {
            let path = self.root.join(name);
            self.dirs.push(path.clone());
            for file in ["node-key.protobuf", "cert.der", "key.der"] {
                self.files.push(path.join(file));
            }
            node_identity::create(&path).unwrap();
            path
        }
        pub fn catalogs(&mut self, name: &str, config: Config) -> (PathBuf, PathBuf) {
            let provider = self.root.join(format!("{name}-weights"));
            self.dirs.push(provider.clone());
            self.files.push(provider.join("manifest.bin"));
            let store = DiskStore::create(&provider, config, 1024 * 1024).unwrap();
            for id in 0..store.config().experts {
                self.files.push(store.expert_path(id).unwrap());
            }
            let catalog = self.root.join(format!("{name}-manifest"));
            fs::create_dir(&catalog).unwrap();
            self.dirs.push(catalog.clone());
            self.files.push(catalog.join("manifest.bin"));
            fs::copy(provider.join("manifest.bin"), catalog.join("manifest.bin")).unwrap();
            (provider, catalog)
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            for file in self.files.iter().rev() {
                let _ = fs::remove_file(file);
            }
            for dir in self.dirs.iter().rev() {
                let _ = fs::remove_dir(dir);
            }
            let _ = fs::remove_dir(&self.root);
        }
    }
    pub struct Process {
        child: Child,
        lines: Receiver<String>,
    }
    impl Process {
        pub fn start(cmd: &mut Command) -> Self {
            let mut child = cmd
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .unwrap();
            let stdout = child.stdout.take().unwrap();
            let (tx, lines) = mpsc::sync_channel(128);
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stdout);
                loop {
                    let mut line = String::new();
                    match reader.by_ref().take(8193).read_line(&mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) if line.len() > 8192 => break,
                        Ok(_) => {
                            if tx.try_send(line).is_err() {
                                break;
                            }
                        }
                    }
                }
            });
            Self { child, lines }
        }
        pub fn line(&self, prefix: &str) -> String {
            let deadline = Instant::now() + DEADLINE;
            loop {
                let line = self
                    .lines
                    .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                    .unwrap_or_else(|e| panic!("waiting for {prefix}: {e}"));
                if let Some(value) = line.trim().strip_prefix(prefix) {
                    return value.to_owned();
                }
            }
        }
        pub fn finish(&mut self) -> (ExitStatus, String) {
            let deadline = Instant::now() + DEADLINE;
            let mut output = String::new();
            loop {
                while let Ok(line) = self.lines.try_recv() {
                    output.push_str(&line);
                }
                if let Some(status) = self.child.try_wait().unwrap() {
                    // Wait for the reader to observe pipe EOF, without guessing a sleep.
                    while let Ok(line) = self
                        .lines
                        .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                    {
                        output.push_str(&line);
                    }
                    return (status, output);
                }
                assert!(Instant::now() < deadline, "child process deadline exceeded");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
    impl Drop for Process {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
    pub fn binary() -> Command {
        Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
    }
    pub fn output(cmd: &mut Command) -> (ExitStatus, String) {
        Process::start(cmd).finish()
    }
    pub fn success(cmd: &mut Command) -> String {
        let (status, output) = output(cmd);
        assert!(status.success(), "command failed: {output}");
        output
    }
    pub fn field(json: &str, key: &str) -> String {
        let marker = format!("\"{key}\":\"");
        json.split_once(&marker)
            .unwrap_or_else(|| panic!("missing {key}: {json}"))
            .1
            .split('"')
            .next()
            .unwrap()
            .to_owned()
    }
    pub fn experts(json: &str) -> Vec<usize> {
        let values = json
            .split_once("\"experts\":[")
            .expect("experts field")
            .1
            .split(']')
            .next()
            .unwrap();
        if values.trim().is_empty() {
            vec![]
        } else {
            values
                .split(',')
                .map(|v| v.trim().parse().unwrap())
                .collect()
        }
    }
}
use common::*;

#[path = "support/restart.rs"]
mod restart;

fn config() -> Config {
    Config {
        experts: 16,
        top_k: 2,
        input_size: 8,
        hidden_size: 16,
        seed: 42,
        memory_budget_bytes: 1024 * 1024,
    }
}
fn node_command(identity: &Path, catalog: &Path, trust: &Path) -> Command {
    let mut cmd = binary();
    cmd.args(["node", "--seconds", "30", "--ttl-secs", "10"])
        .arg("--node-dir")
        .arg(identity)
        .arg("--catalog")
        .arg(catalog)
        .arg("--trusted-cert")
        .arg(trust);
    cmd
}
fn request(command: &str, identity: &Path, catalog: &Path, bootstrap: &str) -> Command {
    let mut cmd = binary();
    cmd.args([command, "--bootstrap", bootstrap, "--timeout-secs", "8"])
        .arg("--node-dir")
        .arg(identity)
        .arg("--catalog")
        .arg(catalog);
    cmd
}
fn inspect(address: &str, requester: &Path, provider: &Path) -> Command {
    let mut cmd = binary();
    cmd.args(["inspect", address])
        .arg("--tls-cert")
        .arg(requester.join("cert.der"))
        .arg("--tls-key")
        .arg(requester.join("key.der"))
        .arg("--trust-cert")
        .arg(provider.join("cert.der"));
    cmd
}

#[test]
fn universal_node_serves_discovered_experts_in_one_process() {
    let mut fixture = Fixture::new();
    let (weights, manifest) = fixture.catalogs("remote", config());
    let root = fixture.identity("root");
    let provider = fixture.identity("provider");
    let requester = fixture.identity("requester");
    let mut root_cmd = binary();
    root_cmd
        .args(["dht-node", "--seconds", "30", "--ttl-secs", "10"])
        .arg("--node-dir")
        .arg(&root)
        .arg("--catalog")
        .arg(&manifest);
    let root_process = Process::start(&mut root_cmd);
    let bootstrap = root_process.line("DHT_READY ");
    let mut provider_cmd = node_command(&provider, &weights, &requester.join("cert.der"));
    provider_cmd.args(["--bootstrap", &bootstrap, "--provide", "all"]);
    let provider_process = Process::start(&mut provider_cmd);
    let ready = provider_process.line("NODE_READY ");
    let peer_id = field(&ready, "node_id");
    assert_eq!(provider_process.line("NODE_PUBLICATION_PROGRESS "), peer_id);
    assert_eq!(experts(&ready), (0..16).collect::<Vec<_>>());
    let lookup = success(&mut request(
        "dht-lookup",
        &requester,
        &manifest,
        &bootstrap,
    ));
    assert!(
        lookup.contains(&format!("\"node_id\":\"{peer_id}\"")),
        "{lookup}"
    );
    let mut inference = request("dht-infer", &requester, &manifest, &bootstrap);
    inference
        .arg("--trusted-cert")
        .arg(provider.join("cert.der"));
    let result = success(&mut inference);
    let reference = Model::new(config()).unwrap();
    let expected = reference
        .infer(&reference.input(), &ReferenceBackend)
        .unwrap()
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");
    assert!(result.contains("\"remote_experts\":2"), "{result}");
    assert!(
        result.contains(&format!("\"output\":[{expected}]")),
        "{result}"
    );
    assert_eq!(fs::read_dir(&manifest).unwrap().count(), 1);
}

#[test]
fn subsets_match_tls_advertisement_and_omit_unserved_experts() {
    let mut fixture = Fixture::new();
    let (weights, manifest) = fixture.catalogs("subsets", config());
    let requester = fixture.identity("requester");
    for (subset, parity) in [("even", 0), ("odd", 1)] {
        let provider = fixture.identity(subset);
        let mut cmd = node_command(&provider, &weights, &requester.join("cert.der"));
        cmd.args(["--provide", subset]);
        let process = Process::start(&mut cmd);
        let ready = process.line("NODE_READY ");
        process.line("NODE_PUBLICATION_PROGRESS ");
        let expected: Vec<_> = (0..16).filter(|id| id % 2 == parity).collect();
        assert_eq!(experts(&ready), expected);
        let advertisement = success(&mut inspect(
            &field(&ready, "inference_address"),
            &requester,
            &provider,
        ));
        assert_eq!(experts(&advertisement), expected);
        let bootstrap = field(&ready, "discovery_address");
        let mut served = request("dht-lookup", &requester, &manifest, &bootstrap);
        served.args(["--expert", &parity.to_string()]);
        let result = success(&mut served);
        assert!(result.contains("\"provider_count\":1"), "{result}");
        let mut absent = request("dht-lookup", &requester, &manifest, &bootstrap);
        absent.args(["--expert", &(1 - parity).to_string()]);
        let result = success(&mut absent);
        assert!(result.contains("\"provider_count\":0"), "{result}");
    }
}

#[test]
fn startup_validation_fails_before_ready_or_publication() {
    let mut fixture = Fixture::new();
    let provider = fixture.identity("provider");
    let requester = fixture.identity("requester");
    let (weights, _) = fixture.catalogs("valid", config());
    let mut invalid_trust = node_command(&provider, &weights, &weights.join("manifest.bin"));
    let mut nonloopback = node_command(&provider, &weights, &requester.join("cert.der"));
    nonloopback.args(["--listen", "0.0.0.0:0"]);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut occupied = node_command(&provider, &weights, &requester.join("cert.der"));
    occupied.args(["--listen", &listener.local_addr().unwrap().to_string()]);
    let (missing, _) = fixture.catalogs("missing", config());
    let missing_store = DiskStore::open(&missing, 1024 * 1024).unwrap();
    fs::remove_file(missing_store.expert_path(0).unwrap()).unwrap();
    let mut missing_cmd = node_command(&provider, &missing, &requester.join("cert.der"));
    missing_cmd.args(["--provide", "all"]);
    let (corrupt, _) = fixture.catalogs("corrupt", config());
    let corrupt_store = DiskStore::open(&corrupt, 1024 * 1024).unwrap();
    fs::write(corrupt_store.expert_path(0).unwrap(), b"corrupt expert").unwrap();
    let mut corrupt_cmd = node_command(&provider, &corrupt, &requester.join("cert.der"));
    corrupt_cmd.args(["--provide", "all"]);
    for command in [
        &mut invalid_trust,
        &mut nonloopback,
        &mut occupied,
        &mut missing_cmd,
        &mut corrupt_cmd,
    ] {
        let (status, output) = output(command);
        assert!(!status.success(), "invalid startup succeeded: {output}");
        assert!(!output.contains("NODE_READY"), "{output}");
        assert!(!output.contains("NODE_PUBLICATION_PROGRESS"), "{output}");
    }
}

#[test]
fn idle_shutdown_is_bounded_and_restart_preserves_identity() {
    let mut fixture = Fixture::new();
    let (_, manifest) = fixture.catalogs("idle", config());
    let provider = fixture.identity("provider");
    let requester = fixture.identity("requester");
    let mut ids = Vec::new();
    for _ in 0..2 {
        let mut cmd = node_command(&provider, &manifest, &requester.join("cert.der"));
        // Replace the helper's duration argument rather than supply a duplicate flag.
        let mut args: Vec<_> = cmd.get_args().map(|a| a.to_owned()).collect();
        let index = args.iter().position(|a| a == "--seconds").unwrap();
        args[index + 1] = "1".into();
        cmd = binary();
        cmd.args(args);
        let mut process = Process::start(&mut cmd);
        let ready = process.line("NODE_READY ");
        assert!(experts(&ready).is_empty());
        ids.push(field(&ready, "node_id"));
        let (status, output) = process.finish();
        assert!(status.success(), "{output}");
        assert!(!output.contains("NODE_PUBLICATION_PROGRESS"), "{output}");
        assert!(
            output
                .lines()
                .any(|line| line.starts_with('{') && line.ends_with('}')),
            "missing summary: {output}"
        );
    }
    assert_eq!(ids[0], ids[1]);
}

#[test]
fn connection_limit_stops_both_runtime_services() {
    let mut fixture = Fixture::new();
    let (weights, _) = fixture.catalogs("limit", config());
    let provider = fixture.identity("provider");
    let requester = fixture.identity("requester");
    let mut cmd = node_command(&provider, &weights, &requester.join("cert.der"));
    cmd.args(["--max-connections", "1", "--provide", "all"]);
    let mut process = Process::start(&mut cmd);
    let ready = process.line("NODE_READY ");
    process.line("NODE_PUBLICATION_PROGRESS ");
    let address = field(&ready, "inference_address");
    success(&mut inspect(&address, &requester, &provider));
    let (status, summary) = process.finish();
    assert!(status.success(), "{summary}");
    assert!(
        summary
            .lines()
            .any(|line| line.starts_with('{') && line.ends_with('}')),
        "missing summary: {summary}"
    );
    let (status, _) = output(&mut inspect(&address, &requester, &provider));
    assert!(
        !status.success(),
        "inference listener survived node shutdown"
    );
}

#[test]
fn offered_weight_corruption_after_ready_stops_node_and_closes_inference() {
    let mut fixture = Fixture::new();
    let (weights, manifest) = fixture.catalogs("runtime-corruption", config());
    let provider = fixture.identity("provider");
    let requester = fixture.identity("requester");
    let reference = Model::new(config()).unwrap();
    let selected = reference.routes(&reference.input()).unwrap()[0].expert;
    let store = DiskStore::open(&weights, 1024 * 1024).unwrap();
    let mut cmd = node_command(&provider, &weights, &requester.join("cert.der"));
    cmd.args(["--provide", "all", "--max-connections", "1000"]);
    let mut process = Process::start(&mut cmd);
    let ready = process.line("NODE_READY ");
    process.line("NODE_PUBLICATION_PROGRESS ");
    // Preflight verified this artifact, but must not leave its decoded weights
    // resident: a later cache miss must observe this on-disk corruption.
    fs::write(
        store.expert_path(selected).unwrap(),
        b"corrupted after readiness",
    )
    .unwrap();
    let address = field(&ready, "inference_address");
    let mut inference = request(
        "dht-infer",
        &requester,
        &manifest,
        &field(&ready, "discovery_address"),
    );
    inference
        .arg("--trusted-cert")
        .arg(provider.join("cert.der"));
    let (status, inference_output) = output(&mut inference);
    assert!(!status.success(), "corrupted expert inference succeeded");
    assert!(inference_output.is_empty(), "{inference_output}");
    let (status, summary) = process.finish();
    assert!(
        !status.success(),
        "storage failure exited successfully: {summary}"
    );
    assert!(
        summary.contains("\"reason\":\"storage-error\""),
        "{summary}"
    );
    let (status, _) = output(&mut inspect(&address, &requester, &provider));
    assert!(
        !status.success(),
        "inference listener survived storage failure"
    );
    assert_eq!(fs::read_dir(&manifest).unwrap().count(), 1);
}

#[test]
fn last_allowed_connection_storage_failure_is_not_reported_as_clean_shutdown() {
    use mesh_peer::{Transport, tls::TlsTransport};
    use mesh_protocol::Message;

    let mut fixture = Fixture::new();
    let (weights, _) = fixture.catalogs("last-connection-corruption", config());
    let provider = fixture.identity("provider");
    let requester = fixture.identity("requester");
    let store = DiskStore::open(&weights, 1024 * 1024).unwrap();
    let transport = TlsTransport::load(
        &requester.join("cert.der"),
        &requester.join("key.der"),
        &provider.join("cert.der"),
    )
    .unwrap();
    let mut cmd = node_command(&provider, &weights, &requester.join("cert.der"));
    cmd.args(["--provide", "all", "--max-connections", "1"]);
    let mut process = Process::start(&mut cmd);
    let ready = process.line("NODE_READY ");
    let address = field(&ready, "inference_address").parse().unwrap();
    fs::write(store.expert_path(0).unwrap(), b"corrupted after readiness").unwrap();
    // Execute directly: Describe/DHT selection would consume the one allowed
    // connection before reaching the storage failure under regression test.
    let response = transport
        .invoke(
            address,
            &Message::Execute {
                request_id: 41,
                peer_id: transport.trusted_id(),
                model_id: store.model_id(),
                expert: 0,
                input: Model::new(config()).unwrap().input(),
            },
            Duration::from_secs(5),
        )
        .unwrap();
    assert!(matches!(response, Message::Failure { request_id: 41, .. }));
    let (status, summary) = process.finish();
    assert!(
        !status.success(),
        "last-connection storage error was hidden: {summary}"
    );
    assert!(
        summary.contains("\"reason\":\"storage-error\""),
        "{summary}"
    );
    let (status, _) = output(&mut inspect(&address.to_string(), &requester, &provider));
    assert!(
        !status.success(),
        "inference listener survived storage failure"
    );
}
