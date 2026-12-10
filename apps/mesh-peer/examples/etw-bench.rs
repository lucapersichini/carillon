//! Windows-only telemetry experiment. Never logs prompts, tensors or identities.
#[cfg(not(windows))]
fn main() {
    eprintln!("ETW benchmark requires Windows");
}

#[cfg(windows)]
mod windows {
    use mesh_engine::{Config, Model, ReferenceBackend};
    use std::{fs::OpenOptions, hint::black_box, io, sync::Mutex, time::Instant};
    use tracelogging as tlg;
    tlg::define_provider!(
        PROVIDER,
        "MeshMoE.Benchmark",
        id("f3b7288f-637b-4623-94a9-523cf7f8d3be")
    );
    struct Registration;
    impl Drop for Registration {
        fn drop(&mut self) {
            PROVIDER.unregister();
        }
    }
    fn emit(mode: usize, request: u64) -> u32 {
        match mode {
            0 => {
                black_box((request, 23_u64));
                0
            }
            1 => tlg::write_event!(
                PROVIDER,
                "ExpertDone",
                level(Informational),
                keyword(1),
                u64("RequestId", &request),
                u64("ElapsedUs", &23_u64)
            ),
            2..=4 => {
                tracing::info!(request_id = request, elapsed_us = 23_u64, "ExpertDone");
                0
            }
            _ => unreachable!(),
        }
    }
    pub fn run() -> Result<(), Box<dyn std::error::Error>> {
        let enabled = match std::env::args().nth(1).as_deref() {
            Some("enabled") => true,
            Some("disabled") => false,
            _ => return Err("expected enabled|disabled".into()),
        };
        let log_path = std::env::args()
            .nth(2)
            .ok_or("missing owned benchmark log path")?;
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(log_path)?;
        let file_sync = file.try_clone()?;
        // SAFETY: static provider resides in this EXE, never an unloaded DLL.
        // Registration guard unregisters before normal return/error or unwind.
        let code = unsafe { PROVIDER.register() };
        if code != 0 {
            return Err(io::Error::from_raw_os_error(code as i32).into());
        }
        let _guard = Registration;
        let observed = PROVIDER.enabled(tlg::Level::Informational, 1);
        if observed != enabled {
            return Err(format!("expected enabled={enabled}, observed={observed}").into());
        }
        let off = tracing::Dispatch::new(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::ERROR)
                .with_writer(io::sink)
                .with_ansi(false)
                .without_time()
                .finish(),
        );
        let format = tracing::Dispatch::new(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::INFO)
                .with_writer(io::sink)
                .with_ansi(false)
                .with_target(false)
                .without_time()
                .finish(),
        );
        let format_file = tracing::Dispatch::new(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::INFO)
                .with_writer(Mutex::new(file))
                .with_ansi(false)
                .with_target(false)
                .without_time()
                .finish(),
        );
        let config = Config {
            experts: 16,
            top_k: 2,
            input_size: 32,
            hidden_size: 128,
            seed: 42,
            memory_budget_bytes: 1024 * 1024,
        };
        let model = Model::new(config)?;
        let input = model.input();
        let mut rows = Vec::with_capacity(1000);
        let (trials, samples, repetitions) = (5, 20, 64);
        let mut emitted = 0;
        for workload in [false, true] {
            for trial in 0..trials {
                for offset in 0..5 {
                    let mode = (offset + trial) % 5;
                    let dispatch = match mode {
                        3 => &format,
                        4 => &format_file,
                        _ => &off,
                    };
                    let result: Result<(), Box<dyn std::error::Error>> =
                        tracing::dispatcher::with_default(dispatch, || {
                            for warm in 0..8 {
                                if workload {
                                    black_box(model.infer(&input, &ReferenceBackend)?);
                                }
                                if emit(mode, warm) != 0 {
                                    return Err("warm ETW write error".into());
                                }
                                if mode == 1 && enabled {
                                    emitted += 1;
                                }
                            }
                            for sample in 0..samples {
                                let start = Instant::now();
                                for request in 0..repetitions {
                                    if workload {
                                        black_box(
                                            model.infer(black_box(&input), &ReferenceBackend)?,
                                        );
                                    }
                                    if black_box(emit(mode, black_box(request))) != 0 {
                                        return Err("ETW write error".into());
                                    }
                                }
                                let elapsed =
                                    start.elapsed().as_secs_f64() * 1e6 / repetitions as f64;
                                if mode == 1 && enabled {
                                    emitted += repetitions;
                                }
                                rows.push((workload, trial, sample, mode, elapsed));
                            }
                            Ok(())
                        });
                    result?;
                }
            }
        }
        if PROVIDER.enabled(tlg::Level::Informational, 1) != enabled {
            return Err("provider enable state changed during experiment".into());
        }
        let sync_started = Instant::now();
        file_sync.sync_data()?;
        let file_sync_us = sync_started.elapsed().as_secs_f64() * 1e6;
        let file_bytes = file_sync.metadata()?.len();
        println!(
            "{{\"command\":\"etw-metadata\",\"format_file\":true,\"file_bytes\":{file_bytes},\"file_sync_us\":{file_sync_us},\"enabled\":{enabled},\"trials\":{trials},\"samples\":{samples},\"repetitions\":{repetitions},\"successful_etw_writes\":{emitted},\"provider\":\"f3b7288f-637b-4623-94a9-523cf7f8d3be\",\"payload\":\"synthetic request id and constant elapsed_us=23, not measured phase duration\"}}"
        );
        for (workload, trial, sample, mode, us) in rows {
            let mode = [
                "none",
                "etw",
                "tracing-filtered",
                "format-sink",
                "format-file",
            ][mode];
            println!(
                "{{\"command\":\"etw-timing\",\"workload\":{workload},\"trial\":{trial},\"sample\":{sample},\"mode\":\"{mode}\",\"elapsed_us\":{us}}}"
            );
        }
        Ok(())
    }
}
#[cfg(windows)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    windows::run()
}
