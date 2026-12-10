//! Multi-process replica selection and explicit trust regression tests.
use mesh_engine::{Config, Model, ReferenceBackend};
use mesh_peer::node_identity;
use mesh_storage::DiskStore;
use std::{fs, path::Path, process::Command, time::Duration};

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
        pub fn stop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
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
fn node(identity: &Path, weights: &Path, trust: &Path, bootstrap: Option<&str>) -> Command {
    let mut cmd = binary();
    cmd.args([
        "node",
        "--seconds",
        "180",
        "--ttl-secs",
        "30",
        "--provide",
        "all",
    ])
    .arg("--node-dir")
    .arg(identity)
    .arg("--catalog")
    .arg(weights)
    .arg("--trusted-cert")
    .arg(trust);
    if let Some(address) = bootstrap {
        cmd.args(["--bootstrap", address]);
    }
    cmd
}
fn root(identity: &Path, manifest: &Path) -> Process {
    let mut cmd = binary();
    cmd.args(["dht-node", "--seconds", "180", "--ttl-secs", "30"])
        .arg("--node-dir")
        .arg(identity)
        .arg("--catalog")
        .arg(manifest);
    Process::start(&mut cmd)
}
fn request(command: &str, identity: &Path, manifest: &Path, bootstrap: &str) -> Command {
    let mut cmd = binary();
    cmd.args([command, "--bootstrap", bootstrap, "--timeout-secs", "12"])
        .arg("--node-dir")
        .arg(identity)
        .arg("--catalog")
        .arg(manifest);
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
fn number(json: &str, key: &str) -> u64 {
    let marker = format!("\"{key}\":");
    let value = json
        .split_once(&marker)
        .unwrap_or_else(|| panic!("missing {key}: {json}"))
        .1;
    value
        .trim_start()
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .unwrap()
}
fn expected_output() -> String {
    let model = Model::new(config()).unwrap();
    model
        .infer(&model.input(), &ReferenceBackend)
        .unwrap()
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

#[test]
fn ordered_explicit_trust_selects_live_replica_then_fails_over_before_execution() {
    let mut fixture = Fixture::new();
    let (weights_b, manifest) = fixture.catalogs("b", config());
    let (weights_c, _) = fixture.catalogs("c", config());
    let a = fixture.identity("a");
    let b = fixture.identity("b");
    let c = fixture.identity("c");
    let e = fixture.identity("e");
    let root = root(&a, &manifest);
    let bootstrap = root.line("DHT_READY ");
    let mut b_process = Process::start(&mut node(
        &b,
        &weights_b,
        &e.join("cert.der"),
        Some(&bootstrap),
    ));
    let b_ready = b_process.line("NODE_READY ");
    b_process.line("NODE_PUBLICATION_PROGRESS ");
    let mut c_process = Process::start(&mut node(
        &c,
        &weights_c,
        &e.join("cert.der"),
        Some(&bootstrap),
    ));
    let c_ready = c_process.line("NODE_READY ");
    c_process.line("NODE_PUBLICATION_PROGRESS ");
    let lookup = success(&mut request("dht-lookup", &e, &manifest, &bootstrap));
    assert!(lookup.contains("\"provider_count\":2"), "{lookup}");
    let mut inference = request("dht-infer", &e, &manifest, &bootstrap);
    inference
        .arg("--trusted-cert")
        .arg(b.join("cert.der"))
        .arg("--trusted-cert")
        .arg(c.join("cert.der"));
    let first = success(&mut inference);
    assert_eq!(field(&first, "provider"), field(&b_ready, "node_id"));
    assert!(
        first.contains(&format!("\"output\":[{}]", expected_output())),
        "{first}"
    );
    assert_eq!(number(&first, "remote_experts"), 2);
    b_process.stop();
    // B's signed descriptor/provider record is still within its TTL. Selection
    // must probe/reject that dead endpoint before considering C, not hang.
    inference.args(["--iterations", "3", "--health-cache", "on"]);
    let batch = success(&mut inference);
    let results: Vec<_> = batch.lines().filter(|line| !line.is_empty()).collect();
    assert_eq!(results.len(), 3, "{batch}");
    for (index, result) in results.iter().enumerate() {
        assert_eq!(field(result, "provider"), field(&c_ready, "node_id"));
        assert!(
            result.contains(&format!("\"output\":[{}]", expected_output())),
            "{result}"
        );
        assert_eq!(number(result, "iteration"), index as u64 + 1, "{result}");
        assert_eq!(number(result, "remote_experts"), 2, "{result}");
        assert_eq!(
            number(result, "probe_attempts"),
            if index == 0 { 2 } else { 1 },
            "{result}"
        );
        assert_eq!(
            number(result, "probe_failures"),
            u64::from(index == 0),
            "{result}"
        );
        assert_eq!(
            number(result, "cooldown_skips"),
            u64::from(index > 0),
            "{result}"
        );
        assert!(
            result.contains(if index == 0 {
                "\"lookup_reused\":false"
            } else {
                "\"lookup_reused\":true"
            }),
            "{result}"
        );
        if index > 0 {
            assert_eq!(number(result, "lookup_us"), 0, "{result}");
            assert!(result.contains("\"lookup_phases\":null"), "{result}");
        } else {
            assert!(
                result.contains("\"lookup_phases\":{\"setup_us\":"),
                "{result}"
            );
            assert!(result.contains("\"binding_attempts\":[{"), "{result}");
            assert!(!result.contains("\"first_provider_us\":null"), "{result}");
            assert_eq!(
                number(result, "provider_requests"),
                number(result, "provider_successes")
                    + number(result, "provider_failures")
                    + number(result, "provider_pending"),
                "{result}"
            );
        }
    }
    let mut early = request("dht-infer", &e, &manifest, &bootstrap);
    early
        .args(["--discovery-mode", "early"])
        .arg("--trusted-cert")
        .arg(b.join("cert.der"))
        .arg("--trusted-cert")
        .arg(c.join("cert.der"));
    let result = success(&mut early);
    assert_eq!(field(&result, "provider"), field(&c_ready, "node_id"));
    assert!(
        result.contains(&format!("\"output\":[{}]", expected_output())),
        "{result}"
    );
    assert_eq!(number(&result, "remote_experts"), 2, "{result}");
    c_process.stop();
    let (status, failed) = output(&mut early);
    assert!(
        !status.success(),
        "all-unavailable early inference succeeded"
    );
    assert!(failed.is_empty(), "{failed}");
    assert_eq!(fs::read_dir(&manifest).unwrap().count(), 1);
}

#[test]
fn invalid_batch_configuration_is_rejected_before_identity_or_network() {
    let cases = [
        (
            "dht-infer",
            "--discovery-mode",
            "invalid",
            "discovery-mode must be full or early",
        ),
        ("dht-infer", "--iterations", "0", "iterations must be 1..32"),
        ("dht-infer", "--iterations", "33", "--iterations exceeds 32"),
        (
            "dht-infer",
            "--health-cache",
            "invalid",
            "health-cache must be on or off",
        ),
        (
            "dht-lookup",
            "--iterations",
            "2",
            "batch options require dht-infer",
        ),
        (
            "dht-lookup",
            "--health-cache",
            "off",
            "batch options require dht-infer",
        ),
        (
            "dht-node",
            "--iterations",
            "2",
            "batch options require dht-infer",
        ),
        (
            "dht-node",
            "--health-cache",
            "off",
            "batch options require dht-infer",
        ),
    ];
    for (command, option, value, expected) in cases {
        // Missing required identity is deliberate: the option error must win.
        let result = binary().args([command, option, value]).output().unwrap();
        assert!(!result.status.success(), "{command} {option} {value}");
        assert!(result.stdout.is_empty());
        let stderr = String::from_utf8(result.stderr).unwrap();
        assert!(stderr.contains(expected), "expected {expected}: {stderr}");
    }
}

#[test]
fn two_paired_requesters_are_accepted_and_unpaired_requester_is_rejected() {
    let mut fixture = Fixture::new();
    let (weights, _) = fixture.catalogs("pairing", config());
    let b = fixture.identity("b");
    let e = fixture.identity("e");
    let f = fixture.identity("f");
    let g = fixture.identity("g");
    let mut cmd = node(&b, &weights, &e.join("cert.der"), None);
    cmd.arg("--trusted-cert").arg(f.join("cert.der"));
    let process = Process::start(&mut cmd);
    let ready = process.line("NODE_READY ");
    let address = field(&ready, "inference_address");
    for requester in [&e, &f] {
        let inspected = success(&mut inspect(&address, requester, &b));
        assert_eq!(experts(&inspected), (0..16).collect::<Vec<_>>());
    }
    let (status, stdout) = output(&mut inspect(&address, &g, &b));
    assert!(!status.success(), "unpaired requester accepted");
    assert!(stdout.is_empty(), "{stdout}");
}

#[test]
fn early_discovery_ignores_untrusted_replica_without_contacting_it() {
    let mut fixture = Fixture::new();
    let (weights_b, manifest) = fixture.catalogs("untrusted-b", config());
    let (weights_c, _) = fixture.catalogs("trusted-c", config());
    let a = fixture.identity("a");
    let b = fixture.identity("b");
    let c = fixture.identity("c");
    let e = fixture.identity("e");
    let root = root(&a, &manifest);
    let bootstrap = root.line("DHT_READY ");
    let mut b_cmd = node(&b, &weights_b, &e.join("cert.der"), Some(&bootstrap));
    b_cmd.args(["--max-connections", "1"]);
    let mut b_process = Process::start(&mut b_cmd);
    let b_ready = b_process.line("NODE_READY ");
    b_process.line("NODE_PUBLICATION_PROGRESS ");
    let c_process = Process::start(&mut node(
        &c,
        &weights_c,
        &e.join("cert.der"),
        Some(&bootstrap),
    ));
    let c_ready = c_process.line("NODE_READY ");
    c_process.line("NODE_PUBLICATION_PROGRESS ");
    let lookup = success(&mut request("dht-lookup", &e, &manifest, &bootstrap));
    assert!(lookup.contains("\"provider_count\":2"), "{lookup}");
    let mut inference = request("dht-infer", &e, &manifest, &bootstrap);
    inference
        .args(["--discovery-mode", "early"])
        .arg("--trusted-cert")
        .arg(c.join("cert.der"));
    let result = success(&mut inference);
    assert_eq!(field(&result, "provider"), field(&c_ready, "node_id"));
    assert!(
        result.contains(&format!("\"output\":[{}]", expected_output())),
        "{result}"
    );
    assert_eq!(number(&result, "remote_experts"), 2, "{result}");
    // One explicit inspect must consume B's first and only accepted connection.
    // This checks absence of both probes and activations to an untrusted hint.
    success(&mut inspect(&field(&b_ready, "inference_address"), &e, &b));
    let (status, summary) = b_process.finish();
    assert!(status.success(), "{summary}");
    assert_eq!(number(&summary, "accepted"), 1, "{summary}");
    assert_eq!(number(&summary, "completed"), 1, "{summary}");
    assert_eq!(number(&summary, "failed"), 0, "{summary}");
}

#[test]
fn trust_configuration_is_required_valid_unique_and_bounded_before_readiness() {
    let mut fixture = Fixture::new();
    let (weights, manifest) = fixture.catalogs("invalid", config());
    let provider = fixture.identity("provider");
    let paired = fixture.identity("paired");
    let mut duplicate = node(&provider, &weights, &paired.join("cert.der"), None);
    duplicate.arg("--trusted-cert").arg(paired.join("cert.der"));
    let mut malformed = node(&provider, &weights, &weights.join("manifest.bin"), None);
    let mut unknown = node(&provider, &weights, &paired.join("cert.der"), None);
    unknown.args(["--unknown-option", "invalid"]);
    let mut too_many = node(&provider, &weights, &paired.join("cert.der"), None);
    for id in 0..8 {
        let identity = fixture.identity(&format!("extra-{id}"));
        too_many
            .arg("--trusted-cert")
            .arg(identity.join("cert.der"));
    }
    for cmd in [&mut duplicate, &mut malformed, &mut unknown, &mut too_many] {
        let (status, stdout) = output(cmd);
        assert!(!status.success(), "invalid trust configuration accepted");
        assert!(!stdout.contains("NODE_READY"), "{stdout}");
        assert!(!stdout.contains("NODE_PUBLICATION_PROGRESS"), "{stdout}");
    }
    let root = root(&provider, &manifest);
    let bootstrap = root.line("DHT_READY ");
    let (status, stdout) = output(&mut request("dht-infer", &paired, &manifest, &bootstrap));
    assert!(!status.success(), "inference acquired implicit trust");
    assert!(stdout.is_empty(), "{stdout}");
}

#[test]
fn expert_failure_is_not_replayed_to_a_second_trusted_replica() {
    execution_failure_is_not_replayed("full");
}

fn execution_failure_is_not_replayed(mode: &str) {
    let mut fixture = Fixture::new();
    let (weights_b, manifest) = fixture.catalogs("failure-b", config());
    let (weights_c, _) = fixture.catalogs("failure-c", config());
    let a = fixture.identity("a");
    let b = fixture.identity("b");
    let c = fixture.identity("c");
    let e = fixture.identity("e");
    let root = root(&a, &manifest);
    let bootstrap = root.line("DHT_READY ");
    let mut b_process = Process::start(&mut node(
        &b,
        &weights_b,
        &e.join("cert.der"),
        Some(&bootstrap),
    ));
    b_process.line("NODE_READY ");
    b_process.line("NODE_PUBLICATION_PROGRESS ");
    let mut c_cmd = node(&c, &weights_c, &e.join("cert.der"), Some(&bootstrap));
    c_cmd.args(["--max-connections", "1"]);
    let mut c_process = Process::start(&mut c_cmd);
    let c_ready = c_process.line("NODE_READY ");
    c_process.line("NODE_PUBLICATION_PROGRESS ");
    let model = Model::new(config()).unwrap();
    let selected = model.routes(&model.input()).unwrap()[0].expert;
    let store = DiskStore::open(&weights_b, 1024 * 1024).unwrap();
    fs::write(
        store.expert_path(selected).unwrap(),
        b"runtime expert corruption",
    )
    .unwrap();
    let mut inference = request("dht-infer", &e, &manifest, &bootstrap);
    inference
        .args(["--discovery-mode", mode])
        .arg("--trusted-cert")
        .arg(b.join("cert.der"))
        .arg("--trusted-cert")
        .arg(c.join("cert.der"));
    let (status, stdout) = output(&mut inference);
    assert!(
        !status.success(),
        "execution failure retried another replica"
    );
    assert!(stdout.is_empty(), "{stdout}");
    let (status, summary) = b_process.finish();
    assert!(!status.success(), "{summary}");
    assert!(
        summary.contains("\"reason\":\"storage-error\""),
        "{summary}"
    );
    // C permits one TLS connection. A successful fresh Describe followed by a
    // clean accepted=completed=1 summary proves selection never contacted C.
    success(&mut inspect(&field(&c_ready, "inference_address"), &e, &c));
    let (status, summary) = c_process.finish();
    assert!(status.success(), "{summary}");
    assert_eq!(number(&summary, "accepted"), 1, "{summary}");
    assert_eq!(number(&summary, "completed"), 1, "{summary}");
    assert_eq!(number(&summary, "failed"), 0, "{summary}");
}
