//! Included by node.rs to reuse its bounded process/fixture ownership.
use super::*;
use std::time::Instant;

#[test]
fn crashed_provider_republishes_new_endpoint_with_persistent_identity() {
    let mut fixture = Fixture::new();
    let (weights, manifest) = fixture.catalogs("restart", config());
    let root = fixture.identity("root");
    let provider = fixture.identity("provider");
    let requester = fixture.identity("requester");
    let identity_before: Vec<_> = ["node-key.protobuf", "cert.der", "key.der"]
        .map(|file| fs::read(provider.join(file)).unwrap())
        .into();
    let mut root_cmd = binary();
    root_cmd
        .args(["dht-node", "--seconds", "60", "--ttl-secs", "30"])
        .arg("--node-dir")
        .arg(&root)
        .arg("--catalog")
        .arg(&manifest);
    let root_process = Process::start(&mut root_cmd);
    let bootstrap = root_process.line("DHT_READY ");
    let start_provider = || {
        let mut cmd = node_command(&provider, &weights, &requester.join("cert.der"));
        cmd.args(["--bootstrap", &bootstrap, "--provide", "all"]);
        Process::start(&mut cmd)
    };
    let first = start_provider();
    let before = first.line("NODE_READY ");
    first.line("NODE_PUBLICATION_PROGRESS ");
    let old_address = field(&before, "inference_address");
    let initial = success(&mut request(
        "dht-lookup",
        &requester,
        &manifest,
        &bootstrap,
    ));
    assert!(initial.contains(&old_address), "{initial}");
    let crash = Instant::now();
    // Drop kills and waits for the independent production provider process.
    drop(first);
    let (status, _) = output(&mut inspect(&old_address, &requester, &provider));
    assert!(!status.success(), "crashed provider still accepts TLS");
    let crash_rejection_ms = crash.elapsed().as_secs_f64() * 1000.0;
    // Holding the old port makes endpoint migration explicit and deterministic.
    let old_port_guard = TcpListener::bind(&old_address).unwrap();
    let restarted_at = Instant::now();
    let second = start_provider();
    let after = second.line("NODE_READY ");
    second.line("NODE_PUBLICATION_PROGRESS ");
    assert_eq!(field(&before, "node_id"), field(&after, "node_id"));
    assert_eq!(field(&before, "tls_id"), field(&after, "tls_id"));
    let new_address = field(&after, "inference_address");
    assert_ne!(old_address, new_address);
    for (index, file) in ["node-key.protobuf", "cert.der", "key.der"]
        .iter()
        .enumerate()
    {
        assert_eq!(
            identity_before[index],
            fs::read(provider.join(file)).unwrap()
        );
    }
    let mut attempts = 0;
    let mut failed_lookups = 0;
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        attempts += 1;
        let mut lookup = request("dht-lookup", &requester, &manifest, &bootstrap);
        // A fresh CLI query per attempt: retained batch claims do not refresh.
        let args: Vec<_> = lookup.get_args().map(|arg| arg.to_owned()).collect();
        let mut args = args;
        let timeout = args.iter().position(|arg| arg == "--timeout-secs").unwrap();
        args[timeout + 1] = "2".into();
        lookup = binary();
        lookup.args(args);
        let (status, result) = output(&mut lookup);
        if status.success() && result.contains(&new_address) {
            break;
        }
        failed_lookups += 1;
        assert!(
            Instant::now() < deadline && attempts < 8,
            "new signed endpoint not discovered after restart: {result}"
        );
    }
    let rediscovery_ms = restarted_at.elapsed().as_secs_f64() * 1000.0;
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
    let recovery_ms = restarted_at.elapsed().as_secs_f64() * 1000.0;
    drop(second);
    drop(old_port_guard);
    println!(
        "RESTART_REPORT {{\"result\":\"pass\",\"crash_rejection_ms\":{crash_rejection_ms},\"rediscovery_ms\":{rediscovery_ms},\"recovery_ms\":{recovery_ms},\"lookup_attempts\":{attempts},\"failed_lookups\":{failed_lookups}}}"
    );
}
