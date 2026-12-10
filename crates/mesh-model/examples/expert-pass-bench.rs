//! A reading, not a product change (ADR 0100, step (a)): what one owner of a ring of sixteen takes for the experts of one layer of a pass of Qwen3-30B-A3B at the real widths
//! (hidden 2048, inner 768: three matrices of 1.57M weights an expert), for the few experts a pass gives it, each with one to three tokens.
//!
//! Today an owner runs the groups of a layer one after the other, each on the four threads of the engine (the caller plus three parked helpers shared by the whole process). The
//! alternative read here: the groups side by side, each on one thread (a worker per CPU, the caller one of them). Every expert is read from a bank far larger than any cache, as
//! the owner's 768 experts are, in turn. Both forms, BF16 (the default split layout) and the `4/5` copy, give the same bits.
//!
//! `expert-pass-bench [--rounds N] [--bank N]`. Run it pinned to four logical CPUs of two cores to look like an `4 vCPU / 32 GiB (AMD EPYC 9R14)` (on Windows: `cmd /c start /wait /affinity F ...`).
use mesh_engine::bf16::select::{self, LowBitSetting};
use mesh_engine::bf16::{Bf16GatedExpert, Bf16Kernel, Bf16Tensor};
use std::{
    hint::black_box,
    sync::{Arc, mpsc},
    time::Instant,
};

const INPUT: usize = 2048;
const INNER: usize = 768;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        (-2. * self.unit().ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }
}

fn to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// Normal weights of standard deviation 0.02 (the scale of the trained experts).
fn gaussian(rows: usize, cols: usize, seed: u64) -> Vec<u16> {
    let mut rng = Rng(seed);
    (0..rows * cols)
        .map(|_| to_bf16((0.02 * rng.normal()) as f32))
        .collect()
}

fn bank(copies: bool, count: usize) -> Vec<Bf16GatedExpert> {
    if copies {
        select::set_lowbit_setting_for_this_thread(Some(LowBitSetting::parse("4/5").unwrap()));
    }
    let out = (0..count)
        .map(|i| {
            let seed = 42 + 17 * i as u64;
            let t = |rows, cols, seed| {
                Bf16Tensor::new(rows, cols, gaussian(rows, cols, seed), usize::MAX).expect("tensor")
            };
            Bf16GatedExpert::new(
                t(INNER, INPUT, seed),
                t(INNER, INPUT, seed + 1),
                t(INPUT, INNER, seed + 2),
                usize::MAX,
            )
            .expect("expert")
        })
        .collect();
    if copies {
        select::clear_lowbit_for_this_thread();
    }
    out
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn run(expert: &Bf16GatedExpert, x: &[f32], tokens: usize, threads: usize) -> Vec<f32> {
    expert
        .execute_tokens_threads(
            &x[..tokens * INPUT],
            tokens,
            usize::MAX,
            Bf16Kernel::Auto,
            threads,
        )
        .expect("expert")
}

/// Workers parked between passes; the caller is the first of them. A pass is a list of (expert, tokens); they are dealt out in turn, the largest first.
struct Pool {
    jobs: Vec<mpsc::Sender<Vec<(usize, usize)>>>,
    done: mpsc::Receiver<()>,
}
impl Pool {
    fn start(bank: &Arc<Vec<Bf16GatedExpert>>, x: &Arc<Vec<f32>>, workers: usize) -> Self {
        let (done_sender, done) = mpsc::channel();
        let mut jobs = Vec::new();
        for _ in 1..workers {
            let (sender, receiver) = mpsc::channel::<Vec<(usize, usize)>>();
            let (bank, x, done_sender) = (Arc::clone(bank), Arc::clone(x), done_sender.clone());
            std::thread::spawn(move || {
                for list in receiver {
                    for (expert, tokens) in list {
                        black_box(run(&bank[expert], &x, tokens, 1));
                    }
                    let _ = done_sender.send(());
                }
            });
            jobs.push(sender);
        }
        Self { jobs, done }
    }
    fn run(&self, bank: &[Bf16GatedExpert], x: &[f32], pass: &[(usize, usize)]) {
        let workers = self.jobs.len() + 1;
        let mut lists = vec![Vec::new(); workers];
        for (i, job) in pass.iter().enumerate() {
            lists[i % workers].push(*job);
        }
        let mut sent = 0;
        for (w, list) in lists.iter().enumerate().skip(1) {
            if !list.is_empty() {
                self.jobs[w - 1].send(list.clone()).expect("worker");
                sent += 1;
            }
        }
        for &(expert, tokens) in &lists[0] {
            black_box(run(&bank[expert], x, tokens, 1));
        }
        for _ in 0..sent {
            self.done.recv().expect("worker");
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut rounds, mut bank_len) = (150usize, 32usize);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--rounds" => {
                rounds = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .expect("--rounds N")
            }
            "--bank" => bank_len = args.next().and_then(|v| v.parse().ok()).expect("--bank N"),
            _ => panic!("usage: expert-pass-bench [--rounds N] [--bank N]"),
        }
    }
    println!(
        "expert-pass-bench: hidden {INPUT}, inner {INNER}, bank of {bank_len} experts, {rounds} rounds, {} CPUs available to the process, {} expert threads",
        std::thread::available_parallelism().map_or(0, |n| n.get()),
        mesh_engine::bf16::expert_threads()
    );
    let x: Arc<Vec<f32>> = Arc::new(
        (0..16 * INPUT)
            .map(|j| ((j * 17 + 3) % 101) as f32 / 101. - 0.5)
            .collect(),
    );
    // Each pass is the tokens of the groups an owner has at a layer. The launch of ADR 0100 read, over all the layers of the replay, about 20 groups a layer for the passes of 5 rows
    // (73,965 groups in 3,744 layer asks: 40 pairs of row and expert in 20 groups, two tokens a group) and about 24 for those of 16 rows (five tokens a group), spread over 12 to 13
    // of the 16 owners: 1.55 groups for each owner asked, up to 4.
    let passes: [(&str, &[usize]); 11] = [
        ("1 expert, 1 token (one token's share)", &[1]),
        ("2 experts, 1 token each", &[1, 1]),
        ("3 experts, 1 token each", &[1, 1, 1]),
        ("3 experts, tokens 2,1,1", &[2, 1, 1]),
        ("4 experts, 1 token each", &[1, 1, 1, 1]),
        ("5 experts, tokens 2,2,1,1,1", &[2, 2, 1, 1, 1]),
        ("6 experts, 1 token each", &[1, 1, 1, 1, 1, 1]),
        ("2 experts, 2 tokens each (5-row passes)", &[2, 2]),
        ("3 experts, 2 tokens each (5-row passes)", &[2, 2, 2]),
        ("2 experts, 5 tokens each (16-row passes)", &[5, 5]),
        ("3 experts, tokens 6,4,3 (16-row passes)", &[6, 4, 3]),
    ];
    for copies in [false, true] {
        let started = Instant::now();
        let bank = Arc::new(bank(copies, bank_len));
        println!(
            "\n=== {} (built in {:.1} s; an expert is {:.2} MB in memory) ===",
            if copies {
                "the 4/5 copy"
            } else {
                "BF16, split layout"
            },
            started.elapsed().as_secs_f64(),
            bank[0].resident_bytes().unwrap() as f64 / 1e6
        );
        // The same bits on any thread count.
        let raw = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        assert_eq!(raw(run(&bank[0], &x, 3, 4)), raw(run(&bank[0], &x, 3, 1)));
        let mut cursor = 0usize;
        // The processor leaves its idle clock only after some work: a second and a half of experts on all the threads before the first reading.
        let warm = Instant::now();
        while warm.elapsed().as_secs_f64() < 1.5 {
            black_box(run(&bank[cursor % bank.len()], &x, 2, 4));
            cursor += 1;
        }
        println!("one expert, ms a call (median of {rounds}):");
        for tokens in [1usize, 2, 3] {
            let mut line = format!("  {tokens} token(s):");
            for threads in [1usize, 2, 4] {
                let mut times = Vec::new();
                for round in 0..rounds + 10 {
                    let clock = Instant::now();
                    black_box(run(&bank[cursor % bank.len()], &x, tokens, threads));
                    cursor += 1;
                    if round >= 10 {
                        times.push(clock.elapsed().as_secs_f64() * 1e3);
                    }
                }
                line += &format!("  {threads} thread(s) {:.3}", median(&mut times));
            }
            println!("{line}");
        }
        // Many tokens through one expert: together (the tokens-at-once path, ADR 0100) against one token after the other, each its own call; four threads.
        println!(
            "one expert, many tokens, 4 threads, ms a call: together | one by one | per token together:"
        );
        for tokens in [2usize, 3, 4, 5, 8, 12, 16] {
            let (mut together, mut apart) = (Vec::new(), Vec::new());
            for round in 0..rounds + 10 {
                let clock = Instant::now();
                black_box(run(&bank[cursor % bank.len()], &x, tokens, 4));
                cursor += 1;
                let mid = clock.elapsed().as_secs_f64() * 1e3;
                let clock = Instant::now();
                let expert = &bank[cursor % bank.len()];
                cursor += 1;
                for t in 0..tokens {
                    black_box(run(expert, &x[t * INPUT..], 1, 4));
                }
                if round >= 10 {
                    together.push(mid);
                    apart.push(clock.elapsed().as_secs_f64() * 1e3);
                }
            }
            let (a, b) = (median(&mut together), median(&mut apart));
            println!(
                "  {tokens:>2} tokens: {a:>6.3} | {b:>6.3} | {:.3}   (together = {:.2}x one by one)",
                a / tokens as f64,
                a / b
            );
        }
        let pool2 = Pool::start(&bank, &x, 2);
        let pool4 = Pool::start(&bank, &x, 4);
        println!(
            "a layer's groups of one owner, ms a pass (median of {rounds}); the strategies take turns on different experts:"
        );
        println!(
            "  {:<40} {:>14} {:>14} {:>14} {:>14}",
            "", "one by one, 4t", "one by one, 1t", "2 side by side", "4 side by side"
        );
        for (name, pass) in passes {
            let mut times: [Vec<f64>; 4] = Default::default();
            let order: Vec<(usize, usize)> = {
                let mut v: Vec<(usize, usize)> = pass.iter().copied().enumerate().collect();
                v.sort_by_key(|&(_, tokens)| std::cmp::Reverse(tokens));
                v
            };
            for round in 0..rounds + 10 {
                let pick = |cursor: &mut usize| -> Vec<(usize, usize)> {
                    let experts: Vec<(usize, usize)> = order
                        .iter()
                        .map(|&(i, tokens)| ((*cursor + i) % bank.len(), tokens))
                        .collect();
                    *cursor += pass.len();
                    experts
                };
                for (strategy, slot) in times.iter_mut().enumerate() {
                    let job = pick(&mut cursor);
                    let clock = Instant::now();
                    match strategy {
                        0 => {
                            for &(e, t) in &job {
                                black_box(run(&bank[e], &x, t, 4));
                            }
                        }
                        1 => {
                            for &(e, t) in &job {
                                black_box(run(&bank[e], &x, t, 1));
                            }
                        }
                        2 => pool2.run(&bank, &x, &job),
                        _ => pool4.run(&bank, &x, &job),
                    }
                    if round >= 10 {
                        slot.push(clock.elapsed().as_secs_f64() * 1e3);
                    }
                }
            }
            let m: Vec<f64> = times.iter_mut().map(|t| median(t)).collect();
            println!(
                "  {name:<40} {:>14.3} {:>14.3} {:>14.3} {:>14.3}   (4 side by side = {:.2}x one by one)",
                m[0],
                m[1],
                m[2],
                m[3],
                m[3] / m[0]
            );
        }
    }
}
