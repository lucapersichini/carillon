//! Explicit local-only numerical policy, parsed before loading any model files.
use mesh_engine::{ProjectionKernel, gated::GatedKernel};
use mesh_model::Result;
#[derive(Debug)]
pub struct Policy {
    pub cache_bytes: usize,
    pub auto_experts: bool,
    pub profile_experts: bool,
    pub source_buffer_reuse: bool,
    pub name: &'static str,
    pub projection: ProjectionKernel,
    pub expert: GatedKernel,
}
pub fn capabilities() -> serde_json::Value {
    serde_json::json!({"schema":"mesh-cloud-cpu-capabilities-v1","backends":if cfg!(feature="faer-cpu") {vec!["reference","matrix","faer","auto"]} else {vec!["reference","matrix"]},"default":"reference","route_trace":true,"expert_profiling":true,"kernel_threads":1,"optimized_dispatch":"local-only","auto_scope":"experts-only; dense faer; reports selected backend","source_buffer_reuse":{"default":true,"local_only":true,"scope":"allocation only; every miss re-read and SHA256 verified"},"expert_cache_mib":{"default":420,"min":64,"max":4096,"local_only":true}})
}
pub fn profile_report(profile: Option<mesh_model::CatalogProfile>) -> serde_json::Value {
    let Some(p) = profile else {
        return serde_json::Value::Null;
    };
    let phase = |p: mesh_model::PhaseProfile| serde_json::json!({"calls":p.calls,"failures":p.failures,"wall_ns":p.wall_ns});
    serde_json::json!({"schema":"mesh-expert-profile-v1","scope":"catalog-experts-only","cache_access_inclusive":phase(p.cache_access),"source_read":phase(p.load.source_read),"sha256":phase(p.load.sha256),"structure_validation":phase(p.load.structure_validation),"decode":phase(p.load.decode),"expert_compute":phase(p.expert_compute)})
}
pub fn parse(args: &[String], dispatch: &str) -> Result<Policy> {
    if !matches!(dispatch, "local" | "serial" | "parallel") {
        return Err("invalid CPU dispatch".into());
    }
    let mut cache_bytes = 420 * 1024 * 1024;
    let mut cache_seen = false;
    let mut source_buffer_reuse = true;
    let mut source_seen = false;
    let mut filtered = Vec::new();
    let mut index = 0;
    while index < args.len() {
        if args[index] == "--source-buffer-reuse" {
            if source_seen || dispatch != "local" {
                return Err("source buffer override must be unique and local-only".into());
            }
            source_buffer_reuse = match args.get(index + 1).map(String::as_str) {
                Some("on") => true,
                Some("off") => false,
                _ => return Err("expected --source-buffer-reuse on|off".into()),
            };
            source_seen = true;
            index += 2;
        } else if args[index] == "--expert-cache-mib" {
            if cache_seen || dispatch != "local" {
                return Err("expert cache override must be unique and local-only".into());
            }
            let value = args.get(index + 1).ok_or("missing cache MiB")?;
            if value.is_empty() || !value.bytes().all(|c| c.is_ascii_digit()) || value.len() > 4 {
                return Err("invalid cache MiB".into());
            }
            let mib: usize = value.parse()?;
            if !(64..=4096).contains(&mib) {
                return Err("cache must be 64..4096 MiB".into());
            }
            cache_bytes = mib.checked_mul(1024 * 1024).ok_or("cache byte overflow")?;
            cache_seen = true;
            index += 2;
        } else {
            filtered.push(args[index].clone());
            index += 1;
        }
    }
    let args = &filtered;
    let profile_experts = args.iter().any(|s| s == "--profile-experts");
    if args.iter().filter(|s| *s == "--profile-experts").count() > 1 {
        return Err("duplicate --profile-experts".into());
    }
    if profile_experts && dispatch != "local" {
        return Err(
            "expert profiling is local-only; remote worker clocks are not collected".into(),
        );
    }
    let args: Vec<_> = args
        .iter()
        .filter(|s| *s != "--profile-experts")
        .cloned()
        .collect();
    let name = match args.as_slice() {
        [] => "reference",
        [flag, name] if flag == "--cpu-backend" => name.as_str(),
        _ => return Err("expected optional --cpu-backend reference|matrix|faer|auto".into()),
    };
    if dispatch != "local" && name != "reference" {
        return Err("CPU backend comparison is local-only until worker policy is explicit".into());
    }
    Ok(match name {
        "reference" => Policy {
            cache_bytes,
            auto_experts: false,
            profile_experts,
            source_buffer_reuse,
            name: "reference",
            projection: ProjectionKernel::Reference,
            expert: GatedKernel::Reference,
        },
        "matrix" => Policy {
            cache_bytes,
            auto_experts: false,
            profile_experts,
            source_buffer_reuse,
            name: "matrix",
            projection: ProjectionKernel::MatrixMultiply,
            expert: GatedKernel::MatrixMultiply,
        },
        #[cfg(feature = "faer-cpu")]
        "faer" => Policy {
            cache_bytes,
            auto_experts: false,
            profile_experts,
            source_buffer_reuse,
            name: "faer",
            projection: ProjectionKernel::Faer,
            expert: GatedKernel::Faer,
        },
        #[cfg(not(feature = "faer-cpu"))]
        "faer" => return Err("faer CPU backend unavailable in this build".into()),
        #[cfg(feature = "faer-cpu")]
        "auto" => Policy {
            cache_bytes,
            auto_experts: true,
            profile_experts,
            source_buffer_reuse,
            name: "auto",
            projection: ProjectionKernel::Faer,
            expert: GatedKernel::Faer,
        },
        #[cfg(not(feature = "faer-cpu"))]
        "auto" => return Err("Auto comparison requires faer-cpu for matched dense kernels".into()),
        _ => return Err("unknown CPU backend".into()),
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn args(name: &str) -> Vec<String> {
        vec!["--cpu-backend".into(), name.into()]
    }
    #[test]
    fn source_buffer_override_is_explicit_local_unique_and_boolean() {
        assert!(parse(&[], "local").unwrap().source_buffer_reuse);
        for value in ["on", "off"] {
            let a = vec!["--source-buffer-reuse".into(), value.into()];
            assert_eq!(
                parse(&a, "local").unwrap().source_buffer_reuse,
                value == "on"
            );
            assert!(parse(&a, "parallel").is_err());
            let repeated = [a.clone(), a].concat();
            assert!(parse(&repeated, "local").is_err());
        }
        for a in [
            vec!["--source-buffer-reuse".into()],
            vec!["--source-buffer-reuse".into(), "true".into()],
        ] {
            assert!(parse(&a, "local").is_err());
        }
    }
    #[test]
    fn cache_budget_is_bounded_explicit_and_local_before_io() {
        assert_eq!(parse(&[], "local").unwrap().cache_bytes, 420 * 1024 * 1024);
        for mib in ["64", "420", "1536", "4096"] {
            let v = vec![
                "--expert-cache-mib".into(),
                mib.into(),
                "--profile-experts".into(),
            ];
            assert_eq!(
                parse(&v, "local").unwrap().cache_bytes,
                mib.parse::<usize>().unwrap() * 1024 * 1024
            );
            for remote in ["serial", "parallel"] {
                assert!(parse(&v, remote).is_err());
            }
        }
        for mib in ["0", "63", "4097", "99999", "+420", "-1", "1.5", ""] {
            assert!(parse(&["--expert-cache-mib".into(), mib.into()], "local").is_err());
        }
        assert!(parse(&["--expert-cache-mib".into()], "local").is_err());
        assert!(
            parse(
                &[
                    "--expert-cache-mib".into(),
                    "420".into(),
                    "--expert-cache-mib".into(),
                    "420".into()
                ],
                "local"
            )
            .is_err()
        );
        let mut backends = vec!["reference", "matrix"];
        if cfg!(feature = "faer-cpu") {
            backends.extend(["faer", "auto"]);
        }
        for name in backends {
            let mut values = args(name);
            values.extend([
                "--expert-cache-mib".into(),
                "1536".into(),
                "--profile-experts".into(),
            ]);
            let p = parse(&values, "local").unwrap();
            assert_eq!(p.cache_bytes, 1536 * 1024 * 1024);
            assert_eq!(p.name, name);
            assert!(p.profile_experts);
        }
    }
    #[test]
    fn profiling_is_opt_in_local_only_and_report_has_bounded_aggregate_fields() {
        assert!(!parse(&[], "local").unwrap().profile_experts);
        let flag = vec!["--profile-experts".into()];
        assert!(parse(&flag, "local").unwrap().profile_experts);
        let mut combined = args("matrix");
        combined.extend(flag.clone());
        assert!(parse(&combined, "local").unwrap().profile_experts);
        combined.push("--profile-experts".into());
        assert!(parse(&combined, "local").is_err());
        for mode in ["serial", "parallel"] {
            assert!(parse(&flag, mode).is_err());
        }
        assert!(profile_report(None).is_null());
        let report = profile_report(Some(mesh_model::CatalogProfile::default()));
        assert_eq!(report["source_read"]["calls"], 0);
        assert_eq!(report["expert_compute"]["wall_ns"], 0);
        assert_eq!(report.as_object().unwrap().len(), 8);
    }
    #[test]
    fn legacy_defaults_and_local_matrix_are_explicit() {
        for dispatch in ["local", "serial", "parallel"] {
            assert_eq!(parse(&[], dispatch).unwrap().name, "reference");
            assert_eq!(
                parse(&args("reference"), dispatch).unwrap().projection,
                ProjectionKernel::Reference
            );
        }
        let p = parse(&args("matrix"), "local").unwrap();
        assert_eq!(p.expert, GatedKernel::MatrixMultiply);
    }
    #[test]
    fn reject_unknown_malformed_or_mixed_remote_policy_before_io() {
        for v in [
            vec!["--cpu-backend".into()],
            vec!["--other".into(), "matrix".into()],
            args("unknown"),
        ] {
            assert!(parse(&v, "local").is_err());
        }
        assert!(parse(&[], "unknown").is_err());
        for dispatch in ["serial", "parallel"] {
            for name in ["matrix", "faer", "auto"] {
                assert!(parse(&args(name), dispatch).is_err());
            }
        }
    }
    #[test]
    fn faer_requires_compiled_capability() {
        let values = capabilities();
        assert_eq!(
            values["backends"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v == "faer"),
            cfg!(feature = "faer-cpu")
        );
        let p = parse(&args("faer"), "local");
        #[cfg(feature = "faer-cpu")]
        assert_eq!(p.unwrap().expert, GatedKernel::Faer);
        #[cfg(not(feature = "faer-cpu"))]
        assert!(p.is_err());
    }
    #[test]
    fn auto_is_explicit_local_and_uses_the_same_dense_kernel_as_faer() {
        assert!(!parse(&[], "local").unwrap().auto_experts);
        let auto = parse(&args("auto"), "local");
        #[cfg(feature = "faer-cpu")]
        {
            let auto = auto.unwrap();
            assert!(auto.auto_experts);
            assert_eq!(
                auto.projection,
                parse(&args("faer"), "local").unwrap().projection
            );
            assert!(
                capabilities()["backends"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|x| x == "auto")
            );
        }
        #[cfg(not(feature = "faer-cpu"))]
        assert!(auto.is_err());
    }
}
