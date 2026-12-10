use mesh_scheduler::{ExpertCost, Queues, plan};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let iterations: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "20".into())
        .parse()?;
    if !(1..=1000).contains(&iterations) {
        return Err("iterations must be 1..1000".into());
    }
    for count in [2, 8, 16] {
        // Illustrative cost inputs, not measurements of expert hardware.
        let tasks: Vec<_> = (0..count)
            .map(|id| ExpertCost {
                expert: id,
                local: Some(Duration::from_micros(3 + id as u64)),
                remote: Some(Duration::from_micros(5 + id as u64)),
            })
            .collect();
        black_box(plan(&tasks, Queues::default())?);
        let mut samples = Vec::new();
        for _ in 0..iterations {
            let start = Instant::now();
            black_box(plan(black_box(&tasks), Queues::default())?);
            samples.push(start.elapsed().as_secs_f64() * 1e6);
        }
        let mean = samples.iter().sum::<f64>() / iterations as f64;
        println!(
            "{{\"benchmark\":\"planner-only\",\"tasks\":{count},\"iterations\":{iterations},\"warmups\":1,\"mean_us\":{mean},\"samples_us\":{samples:?}}}"
        );
    }
    Ok(())
}
