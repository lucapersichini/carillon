use mesh_engine::{Config, Model, ReferenceBackend};
use mesh_peer::node_identity;
use mesh_storage::DiskStore;
use std::{
    fs,
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    sync::mpsc::{self, Receiver},
    time::{Duration, Instant},
};

const DEADLINE: Duration = Duration::from_secs(25);

// Track only paths created by this test; never recursively delete a directory.
struct Fixture {
    root: PathBuf,
    files: Vec<PathBuf>,
    dirs: Vec<PathBuf>,
}
impl Fixture {
    fn new() -> Self {
        let mut nonce = [0; 8];
        getrandom::fill(&mut nonce).unwrap();
        let root = std::env::temp_dir().join(format!(
            "mesh-discovery-process-{:016x}",
            u64::from_be_bytes(nonce)
        ));
        fs::create_dir(&root).unwrap();
        Self {
            root,
            files: vec![],
            dirs: vec![],
        }
    }
    fn identity(&mut self, name: &str) -> PathBuf {
        let path = self.root.join(name);
        self.dirs.push(path.clone());
        for file in ["node-key.protobuf", "cert.der", "key.der"] {
            self.files.push(path.join(file));
        }
        node_identity::create(&path).unwrap();
        path
    }
    fn catalogs(&mut self, config: Config) -> (PathBuf, PathBuf) {
        let provider = self.root.join("provider-store");
        self.dirs.push(provider.clone());
        self.files.push(provider.join("manifest.bin"));
        let store = DiskStore::create(&provider, config, 1024 * 1024).unwrap();
        for id in 0..store.config().experts {
            self.files.push(store.expert_path(id).unwrap());
        }
        let catalog = self.root.join("requester-catalog");
        fs::create_dir(&catalog).unwrap();
        self.dirs.push(catalog.clone());
        self.files.push(catalog.join("manifest.bin"));
        fs::copy(provider.join("manifest.bin"), catalog.join("manifest.bin")).unwrap();
        (provider, catalog)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        for path in self.files.iter().rev() {
            let _ = fs::remove_file(path);
        }
        for path in self.dirs.iter().rev() {
            let _ = fs::remove_dir(path);
        }
        let _ = fs::remove_dir(&self.root);
    }
}

struct Process {
    child: Child,
    lines: Receiver<String>,
}
impl Process {
    fn start(command: &mut Command) -> Self {
        let mut child = command
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, lines) = mpsc::sync_channel(16);
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                // Bound both an individual line and the pending output queue.
                let mut line = String::new();
                match reader.by_ref().take(8193).read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) if line.len() > 8192 => break,
                    Ok(_) => {
                        let _ = tx.try_send(line);
                    }
                }
            }
        });
        Self { child, lines }
    }
    fn line(&self, prefix: &str) -> String {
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
    fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        self.stop();
    }
}

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
}

fn bounded_output(command: &mut Command) -> Output {
    let mut child = command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + DEADLINE;
    loop {
        if child.try_wait().unwrap().is_some() {
            return child.wait_with_output().unwrap();
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let output = child.wait_with_output().unwrap();
            panic!(
                "CLI deadline exceeded: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn dht(node: &Path, catalog: &Path, bootstrap: Option<&str>) -> Command {
    let mut command = binary();
    command
        .args(["dht-node", "--seconds", "180", "--ttl-secs", "20"])
        .arg("--node-dir")
        .arg(node)
        .arg("--catalog")
        .arg(catalog);
    if let Some(address) = bootstrap {
        command.args(["--bootstrap", address]);
    }
    command
}

fn request(command: &str, node: &Path, catalog: &Path, bootstrap: &str) -> Command {
    let mut cmd = binary();
    cmd.args([command, "--bootstrap", bootstrap, "--timeout-secs", "8"])
        .arg("--node-dir")
        .arg(node)
        .arg("--catalog")
        .arg(catalog);
    cmd
}

fn success(output: &Output) -> String {
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout.clone()).unwrap()
}

#[test]
fn multihop_discovery_executes_cached_experts_with_explicit_tls_trust() {
    // Topology: provider D -> relay B -> root A <- relay C <- requester E.
    // E receives only C's address and the model manifest, never D's endpoint.
    let mut fixture = Fixture::new();
    let config = Config {
        experts: 16,
        top_k: 2,
        input_size: 8,
        hidden_size: 16,
        seed: 42,
        memory_budget_bytes: 1024 * 1024,
    };
    let reference = Model::new(config.clone()).unwrap();
    let expected = reference
        .infer(&reference.input(), &ReferenceBackend)
        .unwrap()
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let (provider_store, catalog) = fixture.catalogs(config);
    let identities: Vec<_> = ["a", "b", "c", "d", "e"]
        .iter()
        .map(|name| fixture.identity(name))
        .collect();
    let [a, b, c, d, e] = identities.as_slice() else {
        unreachable!()
    };
    let provider_id = node_identity::load(d).unwrap().peer_id().to_string();

    let mut server_command = binary();
    server_command
        .args(["serve", "127.0.0.1:0", "100", "all"])
        .arg("--cache-dir")
        .arg(&provider_store)
        .arg("--tls-cert")
        .arg(d.join("cert.der"))
        .arg("--tls-key")
        .arg(d.join("key.der"))
        .arg("--trust-cert")
        .arg(e.join("cert.der"));
    let mut server = Process::start(&mut server_command);
    let inference_address = server.line("READY ");

    let root = Process::start(&mut dht(a, &catalog, None));
    let root_address = root.line("DHT_READY ");
    let relay_b = Process::start(&mut dht(b, &catalog, Some(&root_address)));
    let b_address = relay_b.line("DHT_READY ");
    let relay_c = Process::start(&mut dht(c, &catalog, Some(&root_address)));
    let c_address = relay_c.line("DHT_READY ");
    let mut provider_command = dht(d, &provider_store, Some(&b_address));
    provider_command.args([
        "--provide",
        "all",
        "--inference-address",
        &inference_address,
    ]);
    let mut provider = Process::start(&mut provider_command);
    provider.line("DHT_READY ");
    assert_eq!(provider.line("DHT_PUBLISHED "), provider_id);

    let lookup = bounded_output(&mut request("dht-lookup", e, &catalog, &c_address));
    let lookup = success(&lookup);
    assert!(
        lookup.contains(&format!("\"node_id\":\"{provider_id}\"")),
        "{lookup}"
    );
    assert!(
        lookup.contains(&format!("\"inference_address\":\"{inference_address}\"")),
        "{lookup}"
    );

    let mut inference = request("dht-infer", e, &catalog, &c_address);
    inference.arg("--trusted-cert").arg(d.join("cert.der"));
    let result = success(&bounded_output(&mut inference));
    assert!(
        result.contains(&format!("\"provider\":\"{provider_id}\"")),
        "{result}"
    );
    assert!(result.contains("\"remote_experts\":2"), "{result}");
    assert!(
        result.contains(&format!("\"output\":[{expected}]")),
        "{result}"
    );
    // A manifest-only requester proves neither selected expert executed locally.
    assert_eq!(fs::read_dir(&catalog).unwrap().count(), 1);

    let mut wrong_trust = request("dht-infer", e, &catalog, &c_address);
    wrong_trust.arg("--trusted-cert").arg(a.join("cert.der"));
    let rejected = bounded_output(&mut wrong_trust);
    assert!(!rejected.status.success());
    assert!(rejected.stdout.is_empty());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("no live provider"));

    provider.stop();
    server.stop();
    let started = Instant::now();
    let failed = bounded_output(&mut inference);
    assert!(!failed.status.success());
    assert!(failed.stdout.is_empty());
    assert!(started.elapsed() < DEADLINE);
}

#[test]
fn stable_node_identity_reopens_and_corrupt_key_is_never_regenerated() {
    let mut fixture = Fixture::new();
    let path = fixture.identity("stable");
    let before = node_identity::load(&path).unwrap().peer_id();
    assert_eq!(node_identity::load(&path).unwrap().peer_id(), before);
    let cert = fs::read(path.join("cert.der")).unwrap();
    let key = path.join("node-key.protobuf");
    fs::write(&key, b"corrupt node key").unwrap();
    assert!(node_identity::load(&path).is_err());
    let result = bounded_output(binary().arg("init-node").arg(&path));
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    assert_eq!(fs::read(key).unwrap(), b"corrupt node key");
    assert_eq!(fs::read(path.join("cert.der")).unwrap(), cert);
}
