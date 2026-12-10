use std::{
    io::{BufRead, BufReader},
    process::{Child, Command, Output, Stdio},
    sync::mpsc,
    time::Duration,
};
struct Guard(Child);
#[path = "support/cached.rs"]
mod cached;
impl Drop for Guard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
fn start(limit: &str, subset: &str, seed: &str) -> (Guard, String) {
    let mut server = Guard(
        Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
            .args(["serve", "127.0.0.1:0", limit, subset, seed])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let stdout = server.0.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut line = String::new();
        let result = BufReader::new(stdout).read_line(&mut line).map(|_| line);
        let _ = tx.send(result);
    });
    let ready = rx
        .recv_timeout(Duration::from_secs(10))
        .expect("server readiness deadline")
        .unwrap();
    let address = ready.trim().strip_prefix("READY ").unwrap().to_owned();
    (server, address)
}
fn command(command: &str, address: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
        .args([command, address])
        .output()
        .unwrap()
}
#[test]
fn independent_processes_match_and_disconnection_fails() {
    let (mut server, address) = start("4", "all", "42");
    let result = command("compare", &address);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let output = String::from_utf8_lossy(&result.stdout);
    assert!(output.contains("\"matched\":true"));
    assert!(output.contains("\"protocol_version\":2"));
    assert!(output.contains("\"remote_experts\":2"));
    let _ = server.0.kill();
    let _ = server.0.wait();
    assert!(!command("compare", &address).status.success());
}
#[test]
fn incompatible_model_between_processes_is_rejected() {
    let (_server, address) = start("2", "all", "43");
    let result = command("compare", &address);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("remote model mismatch"));
    assert!(result.stdout.is_empty());
}
#[test]
fn inspect_reports_actual_serving_subset() {
    // Metadata inspection also works for a different model; execution rejects it.
    let (_server, address) = start("1", "even", "43");
    let result = command("inspect", &address);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let output = String::from_utf8_lossy(&result.stdout);
    assert!(output.contains("\"experts\":[0, 2, 4, 6, 8, 10, 12, 14]"));
    assert!(output.contains("\"model_id\":\""));
    assert!(output.contains("\"peer_id\":\""));
}

struct TestIdentity(std::path::PathBuf);
impl TestIdentity {
    fn new() -> Self {
        let mut nonce = [0; 8];
        getrandom::fill(&mut nonce).unwrap();
        let path = std::env::temp_dir().join(format!(
            "mesh-moe-process-tls-{:016x}",
            u64::from_be_bytes(nonce)
        ));
        let result = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
            .arg("init-identity")
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        Self(path)
    }
    fn flags(&self, trusted: &Self) -> Vec<std::ffi::OsString> {
        vec![
            "--tls-cert".into(),
            self.0.join("cert.der").into_os_string(),
            "--tls-key".into(),
            self.0.join("key.der").into_os_string(),
            "--trust-cert".into(),
            trusted.0.join("cert.der").into_os_string(),
        ]
    }
}
impl Drop for TestIdentity {
    fn drop(&mut self) {
        for name in ["cert.der", "key.der"] {
            let _ = std::fs::remove_file(self.0.join(name));
        }
        let _ = std::fs::remove_dir(&self.0);
    }
}
fn start_tls(local: &TestIdentity, trusted: &TestIdentity) -> (Guard, String) {
    start_tls_mode(local, trusted, "5", false)
}
fn start_tls_mode(
    local: &TestIdentity,
    trusted: &TestIdentity,
    limit: &str,
    persistent: bool,
) -> (Guard, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mesh-peer"));
    command
        .args(["serve", "127.0.0.1:0", limit])
        .args(local.flags(trusted));
    if persistent {
        command.arg("--persistent");
    }
    let mut server = Guard(
        command
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let stdout = server.0.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut line = String::new();
        let mut reader = BufReader::new(stdout);
        let result = reader.read_line(&mut line).map(|_| line);
        let _ = tx.send(result);
        // Keep draining through the final summary; closing the read end after
        // READY makes an otherwise clean server exit fail with a broken pipe.
        let _ = std::io::copy(&mut reader, &mut std::io::sink());
    });
    let ready = rx
        .recv_timeout(Duration::from_secs(10))
        .expect("TLS server readiness deadline")
        .unwrap();
    let address = ready.trim().strip_prefix("READY ").unwrap().to_owned();
    (server, address)
}
#[test]
fn authenticated_independent_processes_can_swap_requesting_and_serving_roles() {
    let a = TestIdentity::new();
    let b = TestIdentity::new();
    for (local, remote) in [(&a, &b), (&b, &a)] {
        let (_server, address) = start_tls(remote, local);
        let inspect = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
            .args(["inspect", &address])
            .args(local.flags(remote))
            .output()
            .unwrap();
        assert!(
            inspect.status.success(),
            "{}",
            String::from_utf8_lossy(&inspect.stderr)
        );
        assert!(String::from_utf8_lossy(&inspect.stdout).contains("\"transport\":\"tls13-mtls\""));
        let result = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
            .args(["compare", &address])
            .args(local.flags(remote))
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let text = String::from_utf8_lossy(&result.stdout);
        assert!(text.contains("\"transport\":\"tls13-mtls\""));
        assert!(text.contains("\"matched\":true"));
        assert!(text.contains("\"remote_experts\":2"));
    }
}
#[test]
fn partial_tls_configuration_is_an_error_without_plaintext_fallback() {
    let result = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
        .args(["compare", "127.0.0.1:1", "--tls-cert", "missing.der"])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("TLS requires"));
}

#[test]
fn benchmark_validates_each_authenticated_sample_and_persistent_reuse() {
    let a = TestIdentity::new();
    let b = TestIdentity::new();
    for persistent in [false, true] {
        let (mut server, address) =
            start_tls_mode(&b, &a, if persistent { "1" } else { "12" }, persistent);
        let mut command = Command::new(env!("CARGO_BIN_EXE_mesh-peer"));
        command
            .args([
                "bench-peer",
                &address,
                "--iterations",
                "3",
                "--timeout-secs",
                "3",
            ])
            .args(a.flags(&b));
        if persistent {
            command.arg("--persistent");
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 3);
        for (iteration, line) in lines.iter().enumerate() {
            for expected in [
                "\"command\":\"bench-peer\"",
                "\"matched\":true",
                "\"remote_experts\":2",
                "\"max_abs_error\":0",
                "\"timeout_secs\":3",
            ] {
                assert!(line.contains(expected), "{line}");
            }
            assert!(line.contains(&format!("\"iteration\":{iteration}")));
            assert!(line.contains(&format!("\"local_first\":{}", iteration % 2 == 0)));
            for field in [
                "ping_us",
                "local_us",
                "distributed_us",
                "discovery_us",
                "execution_us",
            ] {
                let marker = format!("\"{field}\":");
                let value: f64 = line
                    .split_once(&marker)
                    .unwrap()
                    .1
                    .split(',')
                    .next()
                    .unwrap()
                    .parse()
                    .unwrap();
                assert!(value.is_finite() && value >= 0.0);
            }
        }
        if persistent {
            assert!(lines[2].contains(
                "\"connections\":1,\"requests\":12,\"reused_requests\":11,\"failures\":0"
            ));
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(status) = server.0.try_wait().unwrap() {
                assert!(status.success());
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "server did not stop at its configured limit"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

#[test]
fn benchmark_rejects_plaintext_and_invalid_deadlines_before_dialing() {
    for (flags, expected) in [
        (vec![], "requires explicit mutual TLS"),
        (vec!["--timeout-secs", "0"], "must be positive"),
        (vec!["--timeout-secs", "61"], "must be 1..60"),
        (vec!["--iterations", "1001"], "at most 1000"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
            .args(["bench-peer", "127.0.0.1:1"])
            .args(flags)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains(expected));
    }
}

#[test]
fn calibrated_scheduler_compares_three_paths_over_authenticated_processes() {
    let a = TestIdentity::new();
    let b = TestIdentity::new();
    let (mut server, address) = start_tls_mode(&b, &a, "1", true);
    let output = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
        .args([
            "bench-schedule",
            &address,
            "--iterations",
            "3",
            "--persistent",
        ])
        .args(a.flags(&b))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<_> = text.lines().collect();
    assert_eq!(lines.len(), 4);
    assert!(lines[0].contains("\"command\":\"schedule-calibration\""));
    for (index, line) in lines[1..].iter().enumerate() {
        assert!(line.contains("\"matched\":true"));
        assert!(line.contains("\"static_remote_experts\":2"));
        assert!(line.contains(&format!("\"order_start\":{index}")));
        assert!(line.contains("\"connections\":1"));
        for name in [
            "local_us",
            "static_remote_us",
            "scheduled_us",
            "planning_us",
            "predicted_critical_us",
        ] {
            let value: f64 = line
                .split_once(&format!("\"{name}\":"))
                .unwrap()
                .1
                .split(',')
                .next()
                .unwrap()
                .parse()
                .unwrap();
            assert!(value.is_finite() && value >= 0.0);
        }
    }
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = server.0.try_wait().unwrap() {
            assert!(status.success());
            break;
        }
        assert!(std::time::Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn online_scheduler_updates_only_selected_observations_over_tls() {
    let a = TestIdentity::new();
    let b = TestIdentity::new();
    let (mut server, address) = start_tls_mode(&b, &a, "1", true);
    let output = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
        .args([
            "bench-adaptive",
            &address,
            "--iterations",
            "4",
            "--persistent",
        ])
        .args(a.flags(&b))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<_> = text.lines().collect();
    assert_eq!(lines.len(), 5);
    assert!(lines[0].contains("\"command\":\"adaptive-calibration\""));
    for (index, line) in lines[1..].iter().enumerate() {
        for expected in [
            "\"matched\":true",
            "\"observations_accepted\":2",
            "\"observations_rejected\":0",
            "\"retained_entries\":4",
            "\"connections\":1",
        ] {
            assert!(line.contains(expected), "{line}");
        }
        assert!(line.contains(&format!("\"order_start\":{index}")));
        assert_eq!(line.matches("\"estimate\":{").count(), 4);
        assert_eq!(line.matches("\"elapsed_us\":").count(), 2);
    }
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = server.0.try_wait().unwrap() {
            assert!(status.success());
            break;
        }
        assert!(std::time::Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn online_options_are_bounded_and_not_silently_ignored_by_other_commands() {
    for (command, flags, expected) in [
        (
            "bench-peer",
            vec!["--refresh-policy"],
            "--refresh-policy requires bench-refresh",
        ),
        ("bench-refresh", vec![], "requires explicit mutual TLS"),
        (
            "bench-refresh",
            vec!["--iterations", "2"],
            "--iterations requires",
        ),
        ("bench-adaptive", vec![], "requires explicit mutual TLS"),
        (
            "bench-adaptive",
            vec!["--estimate-ttl-ms", "0"],
            "must be positive",
        ),
        (
            "bench-adaptive",
            vec!["--estimate-ttl-ms", "300001"],
            "exceed their bounds",
        ),
        (
            "bench-adaptive",
            vec!["--switch-margin-bps", "10001"],
            "exceed their bounds",
        ),
        (
            "bench-peer",
            vec!["--estimate-ttl-ms", "10"],
            "require bench-adaptive",
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
            .args([command, "127.0.0.1:1"])
            .args(flags)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains(expected));
    }
}

#[test]
fn explicit_refresh_then_inference_match_reference_between_tls_processes() {
    for use_policy in [false, true] {
        let a = TestIdentity::new();
        let b = TestIdentity::new();
        let (mut server, address) = start_tls_mode(&b, &a, "1", true);
        let mut command = Command::new(env!("CARGO_BIN_EXE_mesh-peer"));
        command
            .args(["bench-refresh", &address, "--persistent"])
            .args(a.flags(&b));
        if use_policy {
            command.arg("--refresh-policy");
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains(&format!("\"policy\":{use_policy}")));
        assert!(text.contains(&format!("\"policy_attempts\":{}", usize::from(use_policy))));
        assert_eq!(text.lines().count(), 1);
        for field in [
            "\"command\":\"bench-refresh\"",
            "\"matched\":true",
            "\"initial_remote_samples\":0",
            "\"refreshed_remote_samples\":1",
            "\"observations_accepted\":2",
            "\"observations_rejected\":0",
        ] {
            assert!(text.contains(field), "{text}");
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(status) = server.0.try_wait().unwrap() {
                assert!(status.success());
                break;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

#[test]
fn benchmark_stalled_tls_obeys_configured_deadline_without_success_rows() {
    let a = TestIdentity::new();
    let b = TestIdentity::new();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let started = std::time::Instant::now();
    let output = Command::new(env!("CARGO_BIN_EXE_mesh-peer"))
        .args([
            "bench-peer",
            &listener.local_addr().unwrap().to_string(),
            "--timeout-secs",
            "1",
        ])
        .args(a.flags(&b))
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    // The deadline asked for is 1 s; the bound only proves it is obeyed, with room for a loaded machine.
    assert!(started.elapsed() < Duration::from_secs(15));
}
