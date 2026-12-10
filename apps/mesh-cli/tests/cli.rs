use std::process::{Command, Output};
fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mesh-cli"))
        .args(args)
        .output()
        .expect("run CLI")
}
#[test]
fn prepare_and_execute_cached_model() {
    let path = std::env::temp_dir().join(format!(
        "mesh-cli-cache-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let directory = path.to_str().unwrap();
    let prepared = cli(&[
        "prepare-cache",
        "--cache-dir",
        directory,
        "--experts",
        "16",
        "--input-size",
        "8",
        "--hidden-size",
        "16",
    ]);
    assert!(
        prepared.status.success(),
        "{}",
        String::from_utf8_lossy(&prepared.stderr)
    );
    let cached = cli(&["run-cached", "--cache-dir", directory]);
    assert!(
        cached.status.success(),
        "{}",
        String::from_utf8_lossy(&cached.stderr)
    );
    let local = cli(&[
        "run-local",
        "--experts",
        "16",
        "--input-size",
        "8",
        "--hidden-size",
        "16",
    ]);
    let cached = String::from_utf8(cached.stdout).unwrap();
    let local = String::from_utf8(local.stdout).unwrap();
    assert_eq!(
        cached.split("\"output\":").nth(1),
        local.split("\"output\":").nth(1)
    );
    let bench = cli(&[
        "bench-cached",
        "--cache-dir",
        directory,
        "--iterations",
        "3",
        "--backend",
        "matrix",
    ]);
    assert!(bench.status.success());
    let bench = String::from_utf8(bench.stdout).unwrap();
    assert!(bench.contains("\"hits\":6"));
    assert!(bench.contains("\"loads\":2"));
    let samples: Vec<f64> = bench
        .split_once("\"warm_samples_us\":[")
        .unwrap()
        .1
        .split(']')
        .next()
        .unwrap()
        .split(',')
        .map(|value| value.trim().parse().unwrap())
        .collect();
    assert_eq!(samples.len(), 3);
    assert!(
        samples
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
    );
    let mean: f64 = bench
        .split_once("\"warm_mean_us\":")
        .unwrap()
        .1
        .split(',')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!((mean - samples.iter().sum::<f64>() / samples.len() as f64).abs() < 1e-9);
    assert!(
        !cli(&["run-cached", "--cache-dir", directory, "--seed", "99"])
            .status
            .success()
    );
    for entry in std::fs::read_dir(&path).unwrap() {
        std::fs::remove_file(entry.unwrap().path()).unwrap();
    }
    std::fs::remove_dir(path).unwrap();
}
#[test]
fn deterministic_local_output() {
    let args = [
        "run-local",
        "--experts",
        "4",
        "--input-size",
        "8",
        "--hidden-size",
        "16",
    ];
    let a = cli(&args);
    let b = cli(&args);
    assert!(a.status.success(), "{}", String::from_utf8_lossy(&a.stderr));
    assert!(b.status.success());
    let a = String::from_utf8(a.stdout).unwrap();
    let b = String::from_utf8(b.stdout).unwrap();
    assert!(a.starts_with("{\"command\":\"run-local\","));
    assert!(a.trim_end().ends_with("]}"));
    assert!(a.contains("\"weight_bytes\":"));
    assert_eq!(a.split("\"input\":").nth(1), b.split("\"input\":").nth(1));
}
#[test]
fn backend_benchmarks_emit_metrics() {
    for backend in ["reference", "blocked", "matrix"] {
        let a = cli(&[
            "bench",
            "--experts",
            "4",
            "--input-size",
            "8",
            "--hidden-size",
            "16",
            "--iterations",
            "2",
            "--backend",
            backend,
        ]);
        assert!(a.status.success(), "{}", String::from_utf8_lossy(&a.stderr));
        let s = String::from_utf8(a.stdout).unwrap();
        assert!(s.contains("\"iterations\":2"));
        assert!(s.contains("\"mean_us\":"));
        assert!(s.contains("\"inferences_per_second\":"));
        assert!(s.starts_with('{') && s.trim_end().ends_with('}'));
    }
}
#[test]
fn invalid_arguments_fail() {
    for args in [
        vec![],
        vec!["unknown"],
        vec!["run-local", "--unknown", "1"],
        vec!["run-local", "--experts"],
        vec!["run-local", "--experts", "0"],
        vec!["run-local", "--top-k", "33"],
        vec!["run-local", "--backend", "cuda"],
        vec!["run-local", "--seed", "-1"],
        vec!["run-local", "--experts", "4", "--experts", "8"],
        vec!["bench", "--iterations", "100001"],
    ] {
        let a = cli(&args);
        assert!(!a.status.success(), "unexpected success: {args:?}");
        assert!(!a.stderr.is_empty());
        assert!(a.stdout.is_empty());
    }
}

#[test]
fn cached_trace_is_bounded_reproducible_and_partition_creation_is_explicit() {
    let path = std::env::temp_dir().join(format!(
        "mesh-cli-trace-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let directory = path.to_str().unwrap();
    let result = cli(&[
        "prepare-cache",
        "--cache-dir",
        directory,
        "--experts",
        "16",
        "--input-size",
        "8",
        "--hidden-size",
        "16",
        "--owned-parity",
        "all",
    ]);
    assert!(result.status.success());
    let args = [
        "trace-cached",
        "--cache-dir",
        directory,
        "--iterations",
        "4",
        "--trace-start",
        "0",
    ];
    let first = cli(&args);
    let second = cli(&args);
    assert!(first.status.success() && second.status.success());
    let first = String::from_utf8(first.stdout).unwrap();
    let second = String::from_utf8(second.stdout).unwrap();
    assert_eq!(first.lines().count(), 4);
    for (a, b) in first.lines().zip(second.lines()) {
        assert_eq!(a.split("\"output\":").nth(1), b.split("\"output\":").nth(1));
    }
    for extra in [["--iterations", "257"], ["--trace-start", "4096"]] {
        assert!(
            !cli(&["trace-cached", "--cache-dir", directory, extra[0], extra[1]])
                .status
                .success()
        );
    }
    for entry in std::fs::read_dir(&path).unwrap() {
        std::fs::remove_file(entry.unwrap().path()).unwrap();
    }
    std::fs::remove_dir(&path).unwrap();
    let result = cli(&[
        "prepare-cache",
        "--cache-dir",
        directory,
        "--experts",
        "16",
        "--input-size",
        "8",
        "--hidden-size",
        "16",
        "--owned-parity",
        "even",
    ]);
    assert!(result.status.success());
    assert_eq!(std::fs::read_dir(&path).unwrap().count(), 9);
    for entry in std::fs::read_dir(&path).unwrap() {
        std::fs::remove_file(entry.unwrap().path()).unwrap();
    }
    std::fs::remove_dir(&path).unwrap();
}
