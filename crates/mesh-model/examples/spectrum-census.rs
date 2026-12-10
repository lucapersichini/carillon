//! Spectrum census of an original BF16 checkpoint: how low-rank, and how Toeplitz or circulant, a
//! fixed sample of its weight matrices is. Reads safetensors files in place (a tensor at a time),
//! runs no inference and writes nothing.
//! `spectrum-census DIR [--layers 0,5,10,15] [--experts 0,21,42,63] [--limit N] [--threads N]`
//! prints one JSON report.
//!
//! The sample is, for each layer, the gate, up and down projections of each listed expert and then
//! the attention q, k, v and o projections (by default 4 layers x 4 experts x 3 + 4 layers x 4 = 64
//! matrices); `--limit` keeps the first N of that order, and a sampled tensor that is missing is an
//! error. For every matrix it reports the captured energy E(k) = sum_{i<=k} s_i^2 / sum_i s_i^2 of
//! the singular values at fixed ranks k (with the relative Frobenius error sqrt(1 - E(k)) and the
//! bytes of the two factors of a rank-k product against the dense matrix), the smallest ranks that
//! reach 90%, 99% and 99.9% of the energy, the stable rank sum_i s_i^2 / s_1^2, and the share of
//! the squared Frobenius norm kept by the best Toeplitz approximation (the mean along every diagonal
//! j - i) and, for square matrices, by the best circulant one (the mean along every wrapped
//! diagonal). A matrix that is all zero has no shares and reports null. Per kind of matrix the
//! median, minimum and maximum over the sample are added.
use mesh_engine::{
    InputBasis, Moment, RankReport, SITE_ATTENTION, SITE_EXPERT_INPUT, SPLIT_FIT, SPLIT_TEST,
    Sample, low_rank_factors, moment_index, read_moment, read_samples, singular_values,
    weighted_ranks,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

const HEADER_LIMIT: u64 = 64 * 1024 * 1024;
const TENSOR_LIMIT: u64 = 512 * 1024 * 1024;
const USAGE: &str = "usage: spectrum-census DIR [--layers 0,5,10,15] [--experts 0,21,42,63] [--limit N] [--threads N] [--covariance FILE [--ridge 0.001] [--samples FILE] [--skip-matrices 1]]";
/// Ranks of the activation-weighted census (ADR 0081).
const WEIGHTED_RANKS: [usize; 4] = [64, 128, 256, 512];
const LAYERS: [usize; 4] = [0, 5, 10, 15];
const EXPERTS: [usize; 4] = [0, 21, 42, 63];
/// Ranks of the two-factor products that are scored (a rank above the smaller dimension is left out).
const RANKS: [usize; 8] = [8, 16, 32, 64, 128, 256, 512, 1024];
/// Fractions of the energy whose smallest rank is reported.
const LEVELS: [(&str, f64); 3] = [("0.9", 0.9), ("0.99", 0.99), ("0.999", 0.999)];

struct Options {
    layers: Vec<usize>,
    experts: Vec<usize>,
    limit: Option<usize>,
    threads: usize,
    ranks: Vec<usize>,
    /// A second moment file of the inputs: measure the activation-weighted low-rank products instead (ADR 0081).
    covariance: Option<PathBuf>,
    /// Share of the mean eigenvalue added to every eigenvalue of the second moment before it is inverted.
    ridge: f64,
    /// Expert calls of the session peer: also measure how well summaries of the gate and up predict the active neurons.
    samples: Option<PathBuf>,
    /// Ranks of those summaries.
    predictor_ranks: Vec<usize>,
    /// Skip the low-rank products of the matrices and only evaluate the predictors.
    skip_matrices: bool,
}
impl Options {
    fn new() -> Self {
        Self {
            layers: LAYERS.to_vec(),
            experts: EXPERTS.to_vec(),
            limit: None,
            threads: std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(4),
            ranks: RANKS.to_vec(),
            covariance: None,
            ridge: 0.001,
            samples: None,
            predictor_ranks: vec![16, 32, 64, 128],
            skip_matrices: false,
        }
    }
}

fn parse_list(flag: &str, value: &str) -> Result<Vec<usize>, String> {
    let list = value
        .split(',')
        .map(|v| {
            v.trim()
                .parse::<usize>()
                .map_err(|_| format!("{flag}: {v:?} is not a non-negative integer"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if (1..list.len()).any(|i| list[..i].contains(&list[i])) {
        return Err(format!("{flag}: {value:?} repeats a value"));
    }
    Ok(list)
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<(PathBuf, Options), String> {
    let mut args = args.into_iter();
    let dir = args.next().ok_or("missing DIR")?;
    let mut options = Options::new();
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let number = |max: usize| match value.parse::<usize>() {
            Ok(n) if (1..=max).contains(&n) => Ok(n),
            _ => Err(format!("{flag}: {value:?} is not a number in 1..={max}")),
        };
        match flag.as_str() {
            "--layers" => options.layers = parse_list(&flag, &value)?,
            "--experts" => options.experts = parse_list(&flag, &value)?,
            "--limit" => options.limit = Some(number(usize::MAX)?),
            "--threads" => options.threads = number(16)?,
            "--covariance" => options.covariance = Some(PathBuf::from(&value)),
            "--samples" => options.samples = Some(PathBuf::from(&value)),
            "--skip-matrices" => {
                options.skip_matrices = match value.as_str() {
                    "0" => false,
                    "1" => true,
                    _ => return Err(format!("{flag}: {value:?} is 0 or 1")),
                };
            }
            "--ridge" => {
                options.ridge = value
                    .parse::<f64>()
                    .ok()
                    .filter(|r| *r > 0. && *r < 1.)
                    .ok_or_else(|| format!("{flag}: {value:?} is not a number in (0, 1)"))?;
            }
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    if options.samples.is_some() && options.covariance.is_none() {
        return Err("--samples needs --covariance".into());
    }
    if options.covariance.is_some() {
        options.ranks = WEIGHTED_RANKS.to_vec();
    }
    Ok((PathBuf::from(dir), options))
}

/// A sampled tensor: its Hugging Face name and the kind it is reported under.
struct Wanted {
    name: String,
    kind: &'static str,
}

fn sample(options: &Options) -> Vec<Wanted> {
    let mut wanted = Vec::new();
    for layer in &options.layers {
        for expert in &options.experts {
            for (kind, part) in [
                ("expert_gate", "gate_proj"),
                ("expert_up", "up_proj"),
                ("expert_down", "down_proj"),
            ] {
                wanted.push(Wanted {
                    name: format!("model.layers.{layer}.mlp.experts.{expert}.{part}.weight"),
                    kind,
                });
            }
        }
        for (kind, part) in [
            ("attention_q", "q_proj"),
            ("attention_k", "k_proj"),
            ("attention_v", "v_proj"),
            ("attention_o", "o_proj"),
        ] {
            wanted.push(Wanted {
                name: format!("model.layers.{layer}.self_attn.{part}.weight"),
                kind,
            });
        }
    }
    if let Some(limit) = options.limit {
        wanted.truncate(limit);
    }
    wanted
}

struct Item {
    file: usize,
    dtype: String,
    shape: Vec<usize>,
    start: u64,
    end: u64,
}

fn files_in(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(format!("{}: no safetensors files", dir.display()));
    }
    Ok(files)
}

/// Every tensor of one safetensors file, whatever its dtype, with absolute byte ranges.
fn listing(path: &Path, file: usize) -> Result<Vec<(String, Item)>, String> {
    let fail = |what: &dyn std::fmt::Display| format!("{}: {what}", path.display());
    let mut f = File::open(path).map_err(|e| fail(&e))?;
    let mut length = [0_u8; 8];
    f.read_exact(&mut length).map_err(|e| fail(&e))?;
    let length = u64::from_le_bytes(length);
    if length > HEADER_LIMIT {
        return Err(fail(&"header bound"));
    }
    let mut header = vec![0; length as usize];
    f.read_exact(&mut header).map_err(|e| fail(&e))?;
    let header: Value = serde_json::from_slice(&header).map_err(|e| fail(&e))?;
    let base = 8 + length;
    let mut items = Vec::new();
    for (name, entry) in header.as_object().ok_or_else(|| fail(&"header object"))? {
        if name == "__metadata__" {
            continue;
        }
        let malformed = || fail(&format!("malformed header entry {name}"));
        let offsets = entry["data_offsets"].as_array().ok_or_else(malformed)?;
        let (Some(start), Some(end)) = (
            offsets.first().and_then(Value::as_u64),
            offsets.get(1).and_then(Value::as_u64),
        ) else {
            return Err(malformed());
        };
        if end < start || end - start > TENSOR_LIMIT {
            return Err(fail(&format!("tensor bound of {name}")));
        }
        let shape = entry["shape"]
            .as_array()
            .ok_or_else(malformed)?
            .iter()
            .map(|d| d.as_u64().map(|d| d as usize))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(malformed)?;
        items.push((
            name.clone(),
            Item {
                file,
                dtype: entry["dtype"].as_str().ok_or_else(malformed)?.to_string(),
                shape,
                start: base + start,
                end: base + end,
            },
        ));
    }
    Ok(items)
}

/// One BF16 matrix read in place and widened exactly to f32 (a BF16 word is the high half of an f32).
fn matrix(files: &[PathBuf], name: &str, item: &Item) -> Result<(usize, usize, Vec<f32>), String> {
    if item.dtype != "BF16" {
        return Err(format!("{name}: dtype {} is not BF16", item.dtype));
    }
    let [rows, cols] = item.shape[..] else {
        return Err(format!("{name}: shape {:?} is not a matrix", item.shape));
    };
    let expected = (rows as u64)
        .checked_mul(cols as u64)
        .and_then(|n| n.checked_mul(2));
    if rows == 0 || cols == 0 || expected != Some(item.end - item.start) {
        return Err(format!(
            "{name}: byte range does not fit shape {rows}x{cols}"
        ));
    }
    let fail = |e: std::io::Error| format!("{name}: {}: {e}", files[item.file].display());
    let mut f = File::open(&files[item.file]).map_err(fail)?;
    f.seek(SeekFrom::Start(item.start)).map_err(fail)?;
    let mut bytes = vec![0_u8; (item.end - item.start) as usize];
    f.read_exact(&mut bytes).map_err(fail)?;
    let values = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
        .collect();
    Ok((rows, cols, values))
}

/// Energy captured by a rank-`rank` truncation of the singular values.
struct Point {
    rank: usize,
    energy: f64,
    error: f64,
    bytes_ratio: f64,
}

struct Analysis {
    points: Vec<Point>,
    /// Smallest rank reaching each of `LEVELS`.
    rank_for: [Option<usize>; 3],
    stable_rank: f64,
    toeplitz: f64,
    circulant: Option<f64>,
}

/// Shares of the squared Frobenius norm kept by the best Toeplitz approximation (the mean of every
/// diagonal j - i, which captures `sum^2 / length` of it) and, for a square matrix, by the best
/// circulant one (the mean of every wrapped diagonal (j - i) mod n). NaN for a matrix of zeros.
fn structured_shares(rows: usize, cols: usize, data: &[f32]) -> (f64, Option<f64>) {
    // Sums of the diagonal j - i at index j + rows - 1 - i.
    let mut diagonals = vec![0_f64; rows + cols - 1];
    let mut norm = 0_f64;
    for (i, row) in data.chunks_exact(cols).enumerate() {
        for (j, &x) in row.iter().enumerate() {
            let x = f64::from(x);
            norm += x * x;
            diagonals[j + rows - 1 - i] += x;
        }
    }
    let share = |captured: f64| if norm > 0. { captured / norm } else { f64::NAN };
    let toeplitz = diagonals
        .iter()
        .enumerate()
        .map(|(t, sum)| sum * sum / (t + 1).min(rows).min(cols).min(rows + cols - 1 - t) as f64)
        .sum();
    let circulant = (rows == cols).then(|| {
        // The wrapped diagonal k joins the diagonals j - i = k and j - i = k - n.
        let n = cols;
        (0..n)
            .map(|k| {
                let sum = diagonals[k + n - 1] + if k > 0 { diagonals[k - 1] } else { 0. };
                sum * sum / n as f64
            })
            .sum()
    });
    (share(toeplitz), circulant.map(share))
}

fn analyse(rows: usize, cols: usize, data: &[f32], ranks: &[usize]) -> Result<Analysis, String> {
    let s = singular_values(rows, cols, data).map_err(|e| e.to_string())?;
    // Squared singular values summed from the largest; the last sum is the total.
    let mut sum = 0_f64;
    let cumulative: Vec<f64> = s
        .iter()
        .map(|&x| {
            sum += f64::from(x) * f64::from(x);
            sum
        })
        .collect();
    let total = sum;
    let points = ranks
        .iter()
        .filter(|&&k| (1..=s.len()).contains(&k))
        .map(|&k| {
            let energy = if total > 0. {
                cumulative[k - 1] / total
            } else {
                f64::NAN
            };
            Point {
                rank: k,
                energy,
                error: if energy.is_finite() {
                    (1. - energy).max(0.).sqrt()
                } else {
                    f64::NAN
                },
                bytes_ratio: (k * (rows + cols)) as f64 / (rows * cols) as f64,
            }
        })
        .collect();
    let rank_for = LEVELS.map(|(_, level)| {
        if total > 0. {
            cumulative
                .iter()
                .position(|&c| c >= level * total)
                .map(|p| p + 1)
        } else {
            None
        }
    });
    let (toeplitz, circulant) = structured_shares(rows, cols, data);
    Ok(Analysis {
        points,
        rank_for,
        stable_rank: if total > 0. {
            total / (f64::from(s[0]) * f64::from(s[0]))
        } else {
            f64::NAN
        },
        toeplitz,
        circulant,
    })
}

struct Record {
    name: String,
    kind: &'static str,
    rows: usize,
    cols: usize,
    analysis: Analysis,
    seconds: f64,
}

fn number(x: f64) -> Value {
    if x.is_finite() { json!(x) } else { Value::Null }
}

/// Median, minimum and maximum of the finite values (null when there are none).
fn summary(values: impl IntoIterator<Item = f64>) -> Value {
    let mut v: Vec<f64> = values.into_iter().filter(|x| x.is_finite()).collect();
    v.sort_by(f64::total_cmp);
    let (Some(&min), Some(&max)) = (v.first(), v.last()) else {
        return json!({"count": 0, "median": null, "min": null, "max": null});
    };
    let mid = v.len() / 2;
    let median = if v.len() % 2 == 1 {
        v[mid]
    } else {
        (v[mid - 1] + v[mid]) / 2.
    };
    json!({"count": v.len(), "median": median, "min": min, "max": max})
}

impl Record {
    fn json(&self) -> Value {
        let a = &self.analysis;
        let mut rank_for = serde_json::Map::new();
        for ((label, _), rank) in LEVELS.iter().zip(a.rank_for) {
            rank_for.insert((*label).to_string(), json!(rank));
        }
        json!({
            "name": self.name,
            "kind": self.kind,
            "shape": [self.rows, self.cols],
            "energy_at_rank": a.points.iter().map(|p| json!({
                "rank": p.rank,
                "energy": number(p.energy),
                "relative_frobenius_error": number(p.error),
                "bytes_ratio": p.bytes_ratio,
            })).collect::<Vec<_>>(),
            "rank_for_energy": rank_for,
            "stable_rank": number(a.stable_rank),
            "toeplitz_share": number(a.toeplitz),
            "circulant_share": a.circulant.map_or(Value::Null, number),
            "analysis_seconds": self.seconds,
        })
    }
}

/// Medians and ranges over the matrices of one kind.
fn aggregate(records: &[&Record], ranks: &[usize]) -> Value {
    let energy_at_rank: Vec<Value> = ranks
        .iter()
        .filter_map(|&k| {
            let points: Vec<&Point> = records
                .iter()
                .flat_map(|r| r.analysis.points.iter().filter(|p| p.rank == k))
                .collect();
            (!points.is_empty()).then(|| {
                json!({
                    "rank": k,
                    "matrices": points.len(),
                    "bytes_ratio": summary(points.iter().map(|p| p.bytes_ratio))["median"],
                    "energy": summary(points.iter().map(|p| p.energy)),
                })
            })
        })
        .collect();
    let mut rank_for = serde_json::Map::new();
    for (i, (label, _)) in LEVELS.iter().enumerate() {
        let ranks = records
            .iter()
            .filter_map(|r| r.analysis.rank_for[i].map(|k| k as f64));
        rank_for.insert((*label).to_string(), summary(ranks));
    }
    json!({
        "matrices": records.len(),
        "shapes": records.iter().map(|r| format!("{}x{}", r.rows, r.cols)).collect::<std::collections::BTreeSet<_>>(),
        "energy_at_rank": energy_at_rank,
        "rank_for_energy": rank_for,
        "stable_rank": summary(records.iter().map(|r| r.analysis.stable_rank)),
        "toeplitz_share": summary(records.iter().map(|r| r.analysis.toeplitz)),
        "circulant_share": summary(records.iter().filter_map(|r| r.analysis.circulant)),
    })
}

fn measure(
    files: &[PathBuf],
    want: &Wanted,
    item: &Item,
    ranks: &[usize],
) -> Result<Record, String> {
    let (rows, cols, data) = matrix(files, &want.name, item)?;
    let started = Instant::now();
    let analysis = analyse(rows, cols, &data, ranks).map_err(|e| format!("{}: {e}", want.name))?;
    Ok(Record {
        name: want.name.clone(),
        kind: want.kind,
        rows,
        cols,
        analysis,
        seconds: started.elapsed().as_secs_f64(),
    })
}

type Tensors = (Vec<PathBuf>, BTreeMap<String, Item>);

/// The safetensors files of a directory and every tensor in them.
fn tensors_of(dir: &Path) -> Result<Tensors, String> {
    let files = files_in(dir)?;
    let mut tensors = BTreeMap::new();
    for (index, path) in files.iter().enumerate() {
        for (name, item) in listing(path, index)? {
            if tensors.insert(name.clone(), item).is_some() {
                return Err(format!("tensor {name} is in more than one file"));
            }
        }
    }
    Ok((files, tensors))
}

fn census(dir: &Path, options: &Options) -> Result<Value, String> {
    let started = Instant::now();
    let (files, tensors) = tensors_of(dir)?;
    let wanted = sample(options);
    let missing: Vec<&str> = wanted
        .iter()
        .filter(|w| !tensors.contains_key(&w.name))
        .map(|w| w.name.as_str())
        .collect();
    if let Some(first) = missing.first() {
        return Err(format!(
            "{} of {} sampled tensors are missing from {}, first: {first}",
            missing.len(),
            wanted.len(),
            dir.display()
        ));
    }
    let threads = options.threads.min(wanted.len()).max(1);
    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<(usize, Result<Record, String>)>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(want) = wanted.get(i) else { break };
                    let result = measure(&files, want, &tensors[&want.name], &options.ranks);
                    let failed = result.is_err();
                    done.lock().unwrap().push((i, result));
                    if failed {
                        // The rest of the sample is not worth measuring once one matrix failed.
                        next.store(wanted.len(), Ordering::Relaxed);
                    }
                }
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|(i, _)| *i);
    let records = done
        .into_iter()
        .map(|(_, r)| r)
        .collect::<Result<Vec<_>, _>>()?;
    let mut kinds: BTreeMap<&'static str, Vec<&Record>> = BTreeMap::new();
    for record in &records {
        kinds.entry(record.kind).or_default().push(record);
    }
    let by_kind: serde_json::Map<String, Value> = kinds
        .iter()
        .map(|(kind, records)| ((*kind).to_string(), aggregate(records, &options.ranks)))
        .collect();
    Ok(json!({
        "schema": "mesh-spectrum-census-v1",
        "files": files.iter().map(|p| p.file_name().unwrap().to_string_lossy().to_string()).collect::<Vec<_>>(),
        "layers": options.layers,
        "experts": options.experts,
        "limit": options.limit,
        "ranks": options.ranks,
        "threads": threads,
        "matrices_analysed": records.len(),
        "wall_seconds": started.elapsed().as_secs_f64(),
        "by_kind": by_kind,
        "matrices": records.iter().map(Record::json).collect::<Vec<_>>(),
    }))
}

/// Where the inputs of a kind of matrix were seen, for the kinds whose inputs a second moment file summarizes (the output
/// projection reads the attention output and the down projection an activation, neither of which the file has).
fn input_site(kind: &str) -> Option<u8> {
    match kind {
        "attention_q" | "attention_k" | "attention_v" => Some(SITE_ATTENTION),
        "expert_gate" | "expert_up" => Some(SITE_EXPERT_INPUT),
        _ => None,
    }
}

/// The layer of a tensor named `model.layers.N...`.
fn layer_of(name: &str) -> Option<u32> {
    name.strip_prefix("model.layers.")?
        .split('.')
        .next()?
        .parse()
        .ok()
}

/// The number of leading eigenvalues (largest first) that hold `share` of their sum.
fn directions_for(eigenvalues: &[f64], share: f64) -> usize {
    let total: f64 = eigenvalues.iter().sum();
    let mut held = 0.;
    for (i, v) in eigenvalues.iter().enumerate() {
        held += v;
        if held >= share * total {
            return i + 1;
        }
    }
    eigenvalues.len()
}

struct Site {
    basis: InputBasis,
    test: Moment,
    info: Value,
}

fn site_of(path: &Path, layer: u32, site: u8, ridge: f64) -> Result<Site, String> {
    let get = |split: u8| {
        read_moment(path, layer, site, split)
            .map_err(|e| format!("layer {layer}: {e}"))?
            .ok_or_else(|| {
                format!("layer {layer} site {site} has no second moment of half {split}")
            })
    };
    let (fit, test) = (get(SPLIT_FIT)?, get(SPLIT_TEST)?);
    let basis = InputBasis::new(&fit.sum, basis_dim(&fit), fit.count, ridge)
        .map_err(|e| format!("layer {layer} site {site}: {e}"))?;
    let values = basis.eigenvalues();
    let trace: f64 = values.iter().sum();
    let info = json!({
        "layer": layer,
        "site": if site == SITE_ATTENTION { "attention_input" } else { "expert_input" },
        "fitting_inputs": fit.count,
        "held_out_inputs": test.count,
        "dimension": values.len(),
        "largest_eigenvalue_share": number(values[0] / trace),
        "directions_for_90_percent": directions_for(values, 0.9),
        "directions_for_99_percent": directions_for(values, 0.99),
        "directions_with_eigenvalue_over_1e-4_of_the_largest": values.iter().filter(|v| **v > 1e-4 * values[0]).count(),
    });
    Ok(Site { basis, test, info })
}

fn basis_dim(moment: &Moment) -> usize {
    (moment.sum.len() as f64).sqrt().round() as usize
}

struct WeightedRecord {
    name: String,
    kind: &'static str,
    layer: u32,
    rows: usize,
    cols: usize,
    ranks: Vec<RankReport>,
    seconds: f64,
}

impl WeightedRecord {
    fn bytes_ratio(&self, rank: usize) -> f64 {
        (rank * (self.rows + self.cols)) as f64 / (self.rows * self.cols) as f64
    }
    fn json(&self) -> Value {
        json!({
            "name": self.name,
            "kind": self.kind,
            "layer": self.layer,
            "shape": [self.rows, self.cols],
            "ranks": self.ranks.iter().map(|r| json!({
                "rank": r.rank,
                "bytes_ratio": self.bytes_ratio(r.rank),
                "weighted_energy": number(r.weighted_energy),
                "test_error": number(r.test_error),
                "test_error_plain_svd": number(r.test_error_plain),
            })).collect::<Vec<_>>(),
            "analysis_seconds": self.seconds,
        })
    }
}

/// Medians and ranges over the matrices of one kind, per rank.
fn weighted_aggregate(records: &[&WeightedRecord], ranks: &[usize]) -> Value {
    let per_rank: Vec<Value> = ranks
        .iter()
        .map(|&k| {
            let at: Vec<(&WeightedRecord, &RankReport)> = records
                .iter()
                .filter_map(|r| r.ranks.iter().find(|p| p.rank == k).map(|p| (*r, p)))
                .collect();
            json!({
                "rank": k,
                "matrices": at.len(),
                "bytes_ratio": summary(at.iter().map(|(r, p)| r.bytes_ratio(p.rank))),
                "weighted_energy": summary(at.iter().map(|(_, p)| p.weighted_energy)),
                "test_error": summary(at.iter().map(|(_, p)| p.test_error)),
                "test_error_plain_svd": summary(at.iter().map(|(_, p)| p.test_error_plain)),
                "test_error_over_plain": summary(at.iter().map(|(_, p)| p.test_error / p.test_error_plain)),
            })
        })
        .collect();
    json!({
        "matrices": records.len(),
        "shapes": records.iter().map(|r| format!("{}x{}", r.rows, r.cols)).collect::<std::collections::BTreeSet<_>>(),
        "by_rank": per_rank,
    })
}

fn weighted_measure(
    files: &[PathBuf],
    want: &Wanted,
    item: &Item,
    site: &Site,
    ranks: &[usize],
) -> Result<WeightedRecord, String> {
    let (rows, cols, data) = matrix(files, &want.name, item)?;
    let started = Instant::now();
    let reports = weighted_ranks(
        rows,
        cols,
        &data,
        &site.basis,
        &site.test.sum,
        site.test.count,
        ranks,
    )
    .map_err(|e| format!("{}: {e}", want.name))?;
    Ok(WeightedRecord {
        name: want.name.clone(),
        kind: want.kind,
        layer: layer_of(&want.name).unwrap_or(u32::MAX),
        rows,
        cols,
        ranks: reports,
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// Shares of the neurons of an expert kept by a selection.
const KEEP: [f64; 4] = [0.25, 0.4, 0.55, 0.75];

fn silu(v: f32) -> f32 {
    v / (1. + (-v).exp())
}

fn dot32(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(p, q)| f64::from(*p) * f64::from(*q))
        .sum::<f64>() as f32
}

/// `W x` for the `rows x cols` row-major `w`.
fn project_dense(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|i| dot32(&w[i * cols..(i + 1) * cols], x))
        .collect()
}

/// `a (b x)` with the first `rank` columns of `a` (`rows x stride`) and the first `rank` rows of `b` (`stride x cols`).
fn project_factors(f: &Factors, rows: usize, cols: usize, rank: usize, x: &[f32]) -> Vec<f32> {
    let inner: Vec<f32> = (0..rank)
        .map(|k| dot32(&f.b[k * cols..(k + 1) * cols], x))
        .collect();
    (0..rows)
        .map(|i| dot32(&f.a[i * f.stride..i * f.stride + rank], &inner))
        .collect()
}

struct Factors {
    a: Vec<f32>,
    b: Vec<f32>,
    stride: usize,
}

/// One expert with its down projection transposed (one contiguous column per neuron).
struct Expert {
    gate: Vec<f32>,
    up: Vec<f32>,
    down_by_neuron: Vec<f32>,
    hidden: usize,
}

/// What a selection of neurons does to the output of an expert: the relative error of `sum_{i in selected} down[:, i] a_i` against
/// the full output `y`, and the share of the activation's energy it holds.
fn selection_effect(e: &Expert, a: &[f32], y: &[f64], selected: &[usize]) -> (f64, f64) {
    let mut part = vec![0_f64; e.hidden];
    let mut held = 0_f64;
    for &i in selected {
        let ai = f64::from(a[i]);
        held += ai * ai;
        for (p, d) in part
            .iter_mut()
            .zip(&e.down_by_neuron[i * e.hidden..(i + 1) * e.hidden])
        {
            *p += f64::from(*d) * ai;
        }
    }
    let total: f64 = a.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
    let norm: f64 = y.iter().map(|v| v * v).sum();
    let error: f64 = y.iter().zip(&part).map(|(p, q)| (p - q) * (p - q)).sum();
    (
        if norm > 0. {
            (error / norm).sqrt()
        } else {
            f64::NAN
        },
        if total > 0. { held / total } else { f64::NAN },
    )
}

/// The indices of the `keep` largest scores.
fn top_indices(scores: &[f32], keep: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    let keep = keep.min(order.len());
    if keep > 0 && keep < order.len() {
        order.select_nth_unstable_by(keep - 1, |p, q| scores[*q].total_cmp(&scores[*p]));
    }
    order.truncate(keep);
    order
}

/// The calls evaluated for one expert, the shape of its matrices and the outcomes.
type Evaluated = (usize, usize, usize, Vec<Outcome>);

/// One result of a predictor at a share of neurons kept, on one call.
struct Outcome {
    predictor: String,
    rank: usize,
    keep: usize,
    layer: u32,
    error: f64,
    recall: f64,
}

/// Bits per group of weights quantized for a predictor, input components kept for a partial product.
const PREDICTOR_BITS: [usize; 4] = [1, 2, 3, 4];
/// Input components kept by a partial product, as a share of the width: 1/16, 1/8 and 1/4 (128, 256 and 512 of 2,048).
const PREDICTOR_COMPONENTS: [usize; 3] = [16, 8, 4];
/// Weights quantized together share one scale.
const GROUP: usize = 32;
/// Held-out calls evaluated per expert (evenly spread over those the sample holds): enough to measure a mean.
const MAX_TEST_CALLS: usize = 256;

/// The values a `bits`-bit quantization of `w` (`rows x cols` row-major) gives back: per group of 32 along a row, one bit gives the sign times the
/// mean magnitude, more bits give uniform levels over the group's range, each reconstructed at the middle of its level.
fn quantized(w: &[f32], rows: usize, cols: usize, bits: usize) -> Vec<f32> {
    let mut out = vec![0_f32; rows * cols];
    for row in 0..rows {
        for start in (0..cols).step_by(GROUP) {
            let end = (start + GROUP).min(cols);
            let group = &w[row * cols + start..row * cols + end];
            let target = &mut out[row * cols + start..row * cols + end];
            let max = group.iter().fold(0_f32, |m, v| m.max(v.abs()));
            if max == 0. {
                continue;
            }
            if bits == 1 {
                let mean = group.iter().map(|v| v.abs()).sum::<f32>() / group.len() as f32;
                for (t, v) in target.iter_mut().zip(group) {
                    *t = if *v >= 0. { mean } else { -mean };
                }
            } else {
                let levels = (1_usize << bits) as f32;
                let step = 2. * max / levels;
                for (t, v) in target.iter_mut().zip(group) {
                    let k = ((v + max) / step).floor().clamp(0., levels - 1.);
                    *t = -max + (k + 0.5) * step;
                }
            }
        }
    }
    out
}

/// `W x` using only the `components` entries of `x` of largest magnitude.
fn project_partial(w: &[f32], rows: usize, cols: usize, x: &[f32], components: usize) -> Vec<f32> {
    let kept = top_indices(&x.iter().map(|v| v.abs()).collect::<Vec<_>>(), components);
    (0..rows)
        .map(|i| {
            let row = &w[i * cols..(i + 1) * cols];
            kept.iter()
                .map(|j| f64::from(row[*j]) * f64::from(x[*j]))
                .sum::<f64>() as f32
        })
        .collect()
}

/// What an expert call did: the pre-activations of gate and up, the activations and the full output.
struct Call {
    g: Vec<f32>,
    a: Vec<f32>,
    y: Vec<f64>,
}

fn run_call(e: &Expert, inter: usize, hidden: usize, x: &[f32]) -> Call {
    let g = project_dense(&e.gate, inter, hidden, x);
    let u = project_dense(&e.up, inter, hidden, x);
    let a: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
    let mut y = vec![0_f64; hidden];
    for (i, ai) in a.iter().enumerate() {
        for (p, d) in y
            .iter_mut()
            .zip(&e.down_by_neuron[i * hidden..(i + 1) * hidden])
        {
            *p += f64::from(*d) * f64::from(*ai);
        }
    }
    Call { g, a, y }
}

/// For the calls of the sample in which the router chose expert `expert` of `layer`: how well each predictor of the active neurons picks
/// the neurons to compute, and what computing only those does to the output of the expert, on the calls of the held-out half. The
/// predictors: the true values (an oracle), a random choice, the true gate alone, the plain and the activation-weighted low-rank gate and up,
/// a fixed profile learned on the fitting half (the neurons that are large for this expert on average), a product over the largest entries of
/// the input only, and a copy of gate and up quantized to a few bits (used to choose, never to compute).
fn predict_one(
    files: &[PathBuf],
    tensors: &BTreeMap<String, Item>,
    layer: u32,
    expert: usize,
    calls: &[&Sample],
    basis: &InputBasis,
    ranks: &[usize],
) -> Result<(usize, usize, usize, Vec<Outcome>), String> {
    let name = |part: &str| format!("model.layers.{layer}.mlp.experts.{expert}.{part}_proj.weight");
    let load = |part: &str| {
        let n = name(part);
        matrix(files, &n, &tensors[&n])
    };
    let (inter, hidden, gate) = load("gate")?;
    let (up_rows, up_cols, up) = load("up")?;
    let (down_rows, down_cols, down) = load("down")?;
    if (up_rows, up_cols) != (inter, hidden) || (down_rows, down_cols) != (hidden, inter) {
        return Err(format!(
            "{}: gate, up and down shapes disagree",
            name("gate")
        ));
    }
    let fit_calls: Vec<&&Sample> = calls.iter().filter(|c| c.split == SPLIT_FIT).collect();
    let test_calls: Vec<&&Sample> = calls.iter().filter(|c| c.split == SPLIT_TEST).collect();
    if fit_calls.is_empty() || test_calls.is_empty() {
        return Ok((0, inter, hidden, Vec::new()));
    }
    let stride = test_calls.len().div_ceil(MAX_TEST_CALLS).max(1);
    let test_calls: Vec<&&Sample> = test_calls.into_iter().step_by(stride).collect();
    let valid: Vec<usize> = ranks
        .iter()
        .copied()
        .filter(|k| *k <= inter.min(hidden))
        .collect();
    let top = valid.iter().copied().max();
    let components: std::collections::BTreeSet<usize> = PREDICTOR_COMPONENTS
        .iter()
        .map(|share| (hidden / share).max(1))
        .collect();
    let mut down_by_neuron = vec![0_f32; inter * hidden];
    for j in 0..hidden {
        for i in 0..inter {
            down_by_neuron[i * hidden + j] = down[j * inter + i];
        }
    }
    let expert_weights = Expert {
        gate,
        up,
        down_by_neuron,
        hidden,
    };
    let factors = |weights: &[f32], fit: Option<&InputBasis>| -> Result<Option<Factors>, String> {
        let Some(top) = top else { return Ok(None) };
        let (a, b) = low_rank_factors(inter, hidden, weights, fit, top)
            .map_err(|e| format!("{}: {e}", name("gate")))?;
        Ok(Some(Factors { a, b, stride: top }))
    };
    let weighted = (
        factors(&expert_weights.gate, Some(basis))?,
        factors(&expert_weights.up, Some(basis))?,
    );
    let plain = (
        factors(&expert_weights.gate, None)?,
        factors(&expert_weights.up, None)?,
    );
    let low_bit: Vec<(usize, Vec<f32>, Vec<f32>)> = PREDICTOR_BITS
        .iter()
        .map(|b| {
            (
                *b,
                quantized(&expert_weights.gate, inter, hidden, *b),
                quantized(&expert_weights.up, inter, hidden, *b),
            )
        })
        .collect();
    // The fixed profile: how large each neuron is for this expert on the fitting half, on average.
    let mut profile = vec![0_f64; inter];
    for call in &fit_calls {
        let done = run_call(&expert_weights, inter, hidden, &call.input);
        for (p, a) in profile.iter_mut().zip(&done.a) {
            *p += f64::from(*a) * f64::from(*a) / fit_calls.len() as f64;
        }
    }
    let profile: Vec<f32> = profile.iter().map(|p| *p as f32).collect();
    let mut out = Vec::new();
    for (call_index, call) in test_calls.iter().enumerate() {
        let x = &call.input;
        let done = run_call(&expert_weights, inter, hidden, x);
        let scored_by = |g: &[f32], u: &[f32]| -> Vec<f32> {
            g.iter().zip(u).map(|(g, u)| (silu(*g) * u).abs()).collect()
        };
        let mut scored: Vec<(String, usize, Vec<f32>)> = vec![
            ("oracle".into(), 0, done.a.iter().map(|v| v.abs()).collect()),
            (
                "random".into(),
                0,
                (0..inter)
                    .map(|i| {
                        let h = (i as u64 + 1 + 7919 * (call_index as u64 + 1))
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        (h >> 40) as f32
                    })
                    .collect(),
            ),
            (
                "true_gate".into(),
                0,
                done.g.iter().map(|v| silu(*v).abs()).collect(),
            ),
            ("fixed_profile".into(), 0, profile.clone()),
        ];
        for &k in &valid {
            for (label, pair) in [("weighted_low_rank", &weighted), ("plain_low_rank", &plain)] {
                if let (Some(fg), Some(fu)) = (&pair.0, &pair.1) {
                    let gh = project_factors(fg, inter, hidden, k, x);
                    let uh = project_factors(fu, inter, hidden, k, x);
                    scored.push((label.into(), k, scored_by(&gh, &uh)));
                }
            }
        }
        for m in &components {
            let gh = project_partial(&expert_weights.gate, inter, hidden, x, *m);
            let uh = project_partial(&expert_weights.up, inter, hidden, x, *m);
            scored.push(("partial_input".into(), *m, scored_by(&gh, &uh)));
        }
        for (bits, qg, qu) in &low_bit {
            let gh = project_dense(qg, inter, hidden, x);
            let uh = project_dense(qu, inter, hidden, x);
            scored.push(("low_bit".into(), *bits, scored_by(&gh, &uh)));
        }
        for (predictor, rank, scores) in scored {
            for (keep_index, share) in KEEP.iter().enumerate() {
                let chosen = top_indices(&scores, (share * inter as f64).round() as usize);
                let (error, recall) = selection_effect(&expert_weights, &done.a, &done.y, &chosen);
                out.push(Outcome {
                    predictor: predictor.clone(),
                    rank,
                    keep: keep_index,
                    layer,
                    error,
                    recall,
                });
            }
        }
    }
    Ok((test_calls.len(), inter, hidden, out))
}

/// Mean, median, minimum and maximum of the finite values.
fn spread(values: &[f64]) -> Value {
    let mut v = summary(values.iter().copied());
    if let Some(object) = v.as_object_mut() {
        let finite: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
        object.insert(
            "mean".into(),
            number(finite.iter().sum::<f64>() / finite.len().max(1) as f64),
        );
    }
    v
}

/// The bytes read to compute an expert with a predictor and a share of its neurons, over the bytes of the expert: the summary of the
/// predictor (two rank-`rank` products of `hidden x inter`, in BF16 like the weights) or the true gate, plus the neurons selected.
fn read_ratio(predictor: &str, rank: usize, keep: f64, inter: usize, hidden: usize) -> f64 {
    let expert = 3. * (inter * hidden) as f64;
    let summary = match predictor {
        "weighted_low_rank" | "plain_low_rank" => 2. * (rank * (inter + hidden)) as f64,
        "true_gate" => (inter * hidden) as f64,
        // Columns of gate and up for the input components kept, in BF16.
        "partial_input" => 2. * (rank * inter) as f64,
        // One copy of gate and up at `rank` bits a weight and a 16-bit scale per 32 weights, against 16 bits a weight.
        "low_bit" => 2. * (inter * hidden) as f64 * (rank as f64 + 0.5) / 16.,
        _ => 0.,
    };
    // With the true gate in hand a selected neuron still needs its up row and its down column, not its gate row.
    let per_neuron = if predictor == "true_gate" { 2. } else { 3. };
    (summary + keep * per_neuron * (inter * hidden) as f64) / expert
}

fn prediction_report(outcomes: &[Outcome], inter: usize, hidden: usize, calls: usize) -> Value {
    let mut groups: BTreeMap<(String, usize, usize), Vec<&Outcome>> = BTreeMap::new();
    for o in outcomes {
        groups
            .entry((o.predictor.clone(), o.rank, o.keep))
            .or_default()
            .push(o);
    }
    let results: Vec<Value> = groups
        .iter()
        .map(|((predictor, rank, keep), rows)| {
            let errors: Vec<f64> = rows.iter().map(|o| o.error).collect();
            let recalls: Vec<f64> = rows.iter().map(|o| o.recall).collect();
            let mut by_layer = BTreeMap::new();
            for o in rows {
                by_layer.entry(o.layer).or_insert_with(Vec::new).push(o.error);
            }
            json!({
                "predictor": predictor,
                "rank": rank,
                "neurons_kept": KEEP[*keep],
                "read_over_expert_bytes": read_ratio(predictor, *rank, KEEP[*keep], inter, hidden),
                "output_error": spread(&errors),
                "energy_recall": spread(&recalls),
                "output_error_mean_by_layer": by_layer
                    .iter()
                    .map(|(layer, v)| (layer.to_string(), number(v.iter().sum::<f64>() / v.len() as f64)))
                    .collect::<serde_json::Map<String, Value>>(),
            })
        })
        .collect();
    json!({
        "expert_calls_evaluated": calls,
        "neurons_per_expert": inter,
        "hidden": hidden,
        "keep": KEEP,
        "results": results,
    })
}

/// The census of ADR 0081: for the matrices whose inputs a second moment file summarizes, the error of their activation-weighted
/// low-rank products on held-out inputs, against the plain SVD's, layer by layer.
fn weighted_census(dir: &Path, options: &Options, moments: &Path) -> Result<Value, String> {
    let started = Instant::now();
    let (dim, index) = moment_index(moments).map_err(|e| e.to_string())?;
    let (files, tensors) = tensors_of(dir)?;
    let wanted: Vec<Wanted> = sample(options)
        .into_iter()
        .filter(|w| input_site(w.kind).is_some())
        .collect();
    let missing: Vec<&str> = wanted
        .iter()
        .filter(|w| !tensors.contains_key(&w.name))
        .map(|w| w.name.as_str())
        .collect();
    if let Some(first) = missing.first() {
        return Err(format!(
            "{} of {} sampled tensors are missing from {}, first: {first}",
            missing.len(),
            wanted.len(),
            dir.display()
        ));
    }
    let mut layers: Vec<u32> = wanted.iter().filter_map(|w| layer_of(&w.name)).collect();
    layers.sort_unstable();
    layers.dedup();
    let threads = options.threads.min(wanted.len()).max(1);
    let mut records: Vec<WeightedRecord> = Vec::new();
    let mut sites = Vec::new();
    let sample_file = match &options.samples {
        Some(path) => Some(read_samples(path).map_err(|e| format!("{}: {e}", path.display()))?),
        None => None,
    };
    let (mut outcomes, mut evaluated, mut shape): (Vec<Outcome>, usize, (usize, usize)) =
        (Vec::new(), 0, (0, 0));
    for layer in layers {
        for site in [SITE_ATTENTION, SITE_EXPERT_INPUT] {
            for split in [SPLIT_FIT, SPLIT_TEST] {
                if !index
                    .iter()
                    .any(|e| (e.0, e.1, e.2) == (layer, site, split))
                {
                    return Err(format!(
                        "layer {layer} has no second moment of site {site}, half {split}, in {}",
                        moments.display()
                    ));
                }
            }
        }
        // The two places of a layer are decomposed side by side.
        let (attention, experts) = std::thread::scope(|scope| {
            let a = scope.spawn(|| site_of(moments, layer, SITE_ATTENTION, options.ridge));
            let e = site_of(moments, layer, SITE_EXPERT_INPUT, options.ridge);
            (
                a.join()
                    .unwrap_or_else(|_| Err("a decomposition panicked".into())),
                e,
            )
        });
        let (attention, experts) = (attention?, experts?);
        let mine: Vec<&Wanted> = wanted
            .iter()
            .filter(|w| layer_of(&w.name) == Some(layer) && !options.skip_matrices)
            .collect();
        let next = AtomicUsize::new(0);
        let done: Mutex<Vec<(usize, Result<WeightedRecord, String>)>> = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(want) = mine.get(i) else { break };
                        let site = if input_site(want.kind) == Some(SITE_ATTENTION) {
                            &attention
                        } else {
                            &experts
                        };
                        let result = weighted_measure(
                            &files,
                            want,
                            &tensors[&want.name],
                            site,
                            &options.ranks,
                        );
                        let failed = result.is_err();
                        done.lock().unwrap().push((i, result));
                        if failed {
                            next.store(mine.len(), Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        let mut done = done.into_inner().unwrap();
        done.sort_by_key(|(i, _)| *i);
        for (_, r) in done {
            records.push(r?);
        }
        if let Some((sample_dim, all)) = &sample_file {
            if *sample_dim != dim {
                return Err(format!(
                    "the samples are {sample_dim} wide, the second moments {dim}"
                ));
            }
            let layer_calls: Vec<&Sample> = all.iter().filter(|s| s.layer == layer).collect();
            let tasks: Vec<(usize, Vec<&Sample>)> = options
                .experts
                .iter()
                .map(|e| {
                    (
                        *e,
                        layer_calls
                            .iter()
                            .copied()
                            .filter(|s| s.experts.contains(&(*e as u8)))
                            .collect::<Vec<&Sample>>(),
                    )
                })
                .filter(|(_, calls)| !calls.is_empty())
                .collect();
            let next = AtomicUsize::new(0);
            let done: Mutex<Vec<Result<Evaluated, String>>> = Mutex::new(Vec::new());
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(|| {
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some((expert, calls)) = tasks.get(i) else {
                                break;
                            };
                            let result = predict_one(
                                &files,
                                &tensors,
                                layer,
                                *expert,
                                calls,
                                &experts.basis,
                                &options.predictor_ranks,
                            );
                            let failed = result.is_err();
                            done.lock().unwrap().push(result);
                            if failed {
                                next.store(tasks.len(), Ordering::Relaxed);
                            }
                        }
                    });
                }
            });
            for result in done.into_inner().unwrap() {
                let (calls, inter, hidden, out) = result?;
                evaluated += calls;
                shape = (inter, hidden);
                outcomes.extend(out);
            }
        }
        sites.push(attention.info);
        sites.push(experts.info);
    }
    let mut kinds: BTreeMap<&'static str, Vec<&WeightedRecord>> = BTreeMap::new();
    for record in &records {
        kinds.entry(record.kind).or_default().push(record);
    }
    let by_kind: serde_json::Map<String, Value> = kinds
        .iter()
        .map(|(kind, records)| {
            (
                (*kind).to_string(),
                weighted_aggregate(records, &options.ranks),
            )
        })
        .collect();
    Ok(json!({
        "schema": "mesh-weighted-spectrum-v1",
        "dimension": dim,
        "ridge_share_of_mean_eigenvalue": options.ridge,
        "layers": options.layers,
        "experts": options.experts,
        "ranks": options.ranks,
        "threads": threads,
        "matrices_analysed": records.len(),
        "wall_seconds": started.elapsed().as_secs_f64(),
        "sites": sites,
        "by_kind": by_kind,
        "neuron_prediction": if sample_file.is_some() {
            prediction_report(&outcomes, shape.0, shape.1, evaluated)
        } else {
            Value::Null
        },
        "matrices": records.iter().map(WeightedRecord::json).collect::<Vec<_>>(),
    }))
}

fn main() {
    let (dir, options) = parse_args(std::env::args().skip(1)).unwrap_or_else(|e| {
        eprintln!("spectrum-census: {e}\n{USAGE}");
        std::process::exit(2)
    });
    let report = match &options.covariance {
        Some(moments) => weighted_census(&dir, &options, moments),
        None => census(&dir, &options),
    };
    match report {
        Ok(report) => println!("{}", serde_json::to_string_pretty(&report).unwrap()),
        Err(e) => {
            eprintln!("spectrum-census: {e}");
            std::process::exit(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Dense = (usize, usize, Vec<f32>);

    fn from_fn(rows: usize, cols: usize, mut make: impl FnMut(usize, usize) -> f32) -> Dense {
        (
            rows,
            cols,
            (0..rows * cols).map(|k| make(k / cols, k % cols)).collect(),
        )
    }
    /// The sum of three outer products of small integer vectors: exactly rank 3.
    fn rank3(rows: usize, cols: usize) -> Dense {
        from_fn(rows, cols, |i, j| {
            (0..3)
                .map(|r| {
                    (((i * (2 * r + 2) + r) % 5) as f32 - 2.)
                        * (((j * (r + 3) + 2 * r + 1) % 7) as f32 - 3.)
                })
                .sum()
        })
    }
    /// Constant along every diagonal j - i, with a different value on each.
    fn toeplitz(rows: usize, cols: usize) -> Dense {
        from_fn(rows, cols, |i, j| {
            ((((j + rows - i) * 7 + 1) % 13) as f32) - 6.
        })
    }
    /// Constant along every wrapped diagonal (j - i) mod n.
    fn circulant(n: usize) -> Dense {
        from_fn(n, n, |i, j| ((((j + n - i) % n) * 5 + 3) % 11) as f32 - 5.)
    }
    /// Integers in -127..=127 from a linear congruential generator, exact in BF16.
    fn random(rows: usize, cols: usize, seed: u64) -> Dense {
        let mut state = seed;
        from_fn(rows, cols, |_, _| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) % 255) as f32 - 127.
        })
    }

    fn bf16(x: f32) -> u16 {
        assert_eq!(x.to_bits() & 0xffff, 0, "{x} is not exactly BF16");
        (x.to_bits() >> 16) as u16
    }
    fn write_file(path: &Path, tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)>) {
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".into(), json!({"format": "pt"}));
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend(bytes);
            header.insert(
                name,
                json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
            );
        }
        let mut header = serde_json::to_vec(&header).unwrap();
        while header.len() % 8 != 0 {
            header.push(b' ');
        }
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(data);
        std::fs::write(path, file).unwrap();
    }
    /// A checkpoint of two files (tensors alternate between them, plus an unrelated F32 tensor in
    /// the first); the directory is `tag` under the temporary directory and the caller removes it.
    fn checkpoint(tag: &str, tensors: &[(String, Dense)]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mesh-spectrum-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (file, parity) in [(1, 0), (2, 1)] {
            let mut entries: Vec<_> = tensors
                .iter()
                .skip(parity)
                .step_by(2)
                .map(|(name, (rows, cols, values))| {
                    let bytes = values.iter().flat_map(|x| bf16(*x).to_le_bytes()).collect();
                    (name.clone(), "BF16", vec![*rows, *cols], bytes)
                })
                .collect();
            if file == 1 {
                entries.push(("scale".into(), "F32", vec![2], vec![0; 8]));
            }
            write_file(
                &dir.join(format!("model-0000{file}-of-00002.safetensors")),
                entries,
            );
        }
        dir
    }
    fn layer_zero(make: impl Fn(&str) -> Dense, experts: &[usize]) -> Vec<(String, Dense)> {
        let mut options = Options::new();
        options.layers = vec![0];
        options.experts = experts.to_vec();
        sample(&options)
            .into_iter()
            .map(|w| {
                let matrix = make(&w.name);
                (w.name, matrix)
            })
            .collect()
    }
    fn options(layers: &[usize], experts: &[usize], ranks: &[usize]) -> Options {
        Options {
            layers: layers.to_vec(),
            experts: experts.to_vec(),
            ranks: ranks.to_vec(),
            ..Options::new()
        }
    }
    fn find<'a>(report: &'a Value, name: &str) -> &'a Value {
        report["matrices"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["name"] == format!("model.layers.0.{name}.weight"))
            .unwrap_or_else(|| panic!("{name} is not in the report"))
    }
    fn energy(matrix: &Value, rank: u64) -> f64 {
        let point = matrix["energy_at_rank"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["rank"] == rank)
            .unwrap();
        point["energy"].as_f64().unwrap()
    }
    fn num(value: &Value) -> f64 {
        value
            .as_f64()
            .unwrap_or_else(|| panic!("{value} is not a number"))
    }

    #[test]
    fn the_default_sample_is_the_documented_64_matrices_and_limit_keeps_a_prefix() {
        let wanted = sample(&Options::new());
        assert_eq!(wanted.len(), 4 * 4 * 3 + 4 * 4);
        let names: std::collections::BTreeSet<_> = wanted.iter().map(|w| &w.name).collect();
        assert_eq!(names.len(), 64);
        assert_eq!(
            wanted[0].name,
            "model.layers.0.mlp.experts.0.gate_proj.weight"
        );
        assert_eq!(wanted[0].kind, "expert_gate");
        assert_eq!(
            wanted[1].name,
            "model.layers.0.mlp.experts.0.up_proj.weight"
        );
        assert_eq!(
            wanted[2].name,
            "model.layers.0.mlp.experts.0.down_proj.weight"
        );
        assert_eq!(
            wanted[3].name,
            "model.layers.0.mlp.experts.21.gate_proj.weight"
        );
        assert_eq!(wanted[12].name, "model.layers.0.self_attn.q_proj.weight");
        assert_eq!(wanted[15].name, "model.layers.0.self_attn.o_proj.weight");
        assert_eq!(wanted[15].kind, "attention_o");
        assert_eq!(
            wanted[16].name,
            "model.layers.5.mlp.experts.0.gate_proj.weight"
        );
        assert_eq!(wanted[63].name, "model.layers.15.self_attn.o_proj.weight");
        let mut limited = Options::new();
        limited.limit = Some(5);
        let prefix = sample(&limited);
        assert_eq!(prefix.len(), 5);
        assert!(prefix.iter().zip(&wanted).all(|(a, b)| a.name == b.name));
    }

    #[test]
    fn arguments_are_parsed_and_bad_ones_are_rejected() {
        let args = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
        let (dir, o) =
            parse_args(args("ckpt --layers 1,2 --experts 7 --limit 9 --threads 3")).unwrap();
        assert_eq!(dir, PathBuf::from("ckpt"));
        assert_eq!(
            (o.layers, o.experts, o.limit, o.threads),
            (vec![1, 2], vec![7], Some(9), 3)
        );
        let (_, d) = parse_args(args("ckpt")).unwrap();
        assert_eq!(
            (d.layers, d.experts, d.limit),
            (LAYERS.to_vec(), EXPERTS.to_vec(), None)
        );
        assert_eq!(d.ranks, RANKS.to_vec());
        assert!((1..=4).contains(&d.threads));
        for bad in [
            "",
            "ckpt --layers",
            "ckpt --layers 1,x",
            "ckpt --layers 1,1",
            "ckpt --layers ",
            "ckpt --limit 0",
            "ckpt --threads 17",
            "ckpt --experts -1",
            "ckpt --unknown 1",
        ] {
            assert!(parse_args(args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn known_matrices_report_their_rank_and_their_toeplitz_and_circulant_shares() {
        // Layer 0, experts 0 and 1, ranks 3 and 8 (the default ranks do not fit 16x24 matrices).
        let tensors = layer_zero(
            |name| match name {
                "model.layers.0.mlp.experts.0.gate_proj.weight" => rank3(16, 24),
                // A rectangular identity: sixteen equal singular values.
                "model.layers.0.mlp.experts.1.gate_proj.weight" => {
                    from_fn(16, 24, |i, j| f32::from(i == j))
                }
                "model.layers.0.mlp.experts.0.up_proj.weight" => toeplitz(16, 24),
                "model.layers.0.mlp.experts.1.up_proj.weight" => random(16, 24, 5),
                "model.layers.0.self_attn.q_proj.weight" => random(64, 64, 11),
                "model.layers.0.self_attn.k_proj.weight" => circulant(16),
                "model.layers.0.self_attn.v_proj.weight" => {
                    from_fn(16, 16, |i, j| f32::from(i == j))
                }
                "model.layers.0.self_attn.o_proj.weight" => from_fn(16, 16, |_, _| 0.),
                _ => random(24, 16, 3),
            },
            &[0, 1],
        );
        let dir = checkpoint("known", &tensors);
        let report = census(&dir, &options(&[0], &[0, 1], &[3, 8, 32])).unwrap();
        assert_eq!(report["matrices_analysed"], 10);
        assert_eq!(report["files"].as_array().unwrap().len(), 2);

        // (a) Exactly rank 3.
        let m = find(&report, "mlp.experts.0.gate_proj");
        assert_eq!(m["shape"], json!([16, 24]));
        assert!((energy(m, 3) - 1.).abs() < 1e-6, "{}", energy(m, 3));
        // The smallest rank reaching 99% and 99.9% is 3, so the rank is not lower than 3.
        assert_eq!(m["rank_for_energy"]["0.99"], 3);
        assert_eq!(m["rank_for_energy"]["0.999"], 3);
        assert!(num(&m["rank_for_energy"]["0.9"]) <= 3.);
        assert!((1. ..=3.).contains(&num(&m["stable_rank"])));
        assert!(num(&m["energy_at_rank"][0]["relative_frobenius_error"]) < 1e-3);
        // Rank 32 does not fit a 16x24 matrix.
        assert_eq!(m["energy_at_rank"].as_array().unwrap().len(), 2);
        assert_eq!(num(&m["energy_at_rank"][0]["bytes_ratio"]), 3. * 40. / 384.);

        // (b) Exactly circulant, hence also Toeplitz.
        let m = find(&report, "self_attn.k_proj");
        assert!((num(&m["circulant_share"]) - 1.).abs() < 1e-9);
        assert!((num(&m["toeplitz_share"]) - 1.).abs() < 1e-9);
        assert_eq!(m["energy_at_rank"].as_array().unwrap().len(), 2);

        // (c) Exactly Toeplitz and not square: no circulant share.
        let m = find(&report, "mlp.experts.0.up_proj");
        assert!((num(&m["toeplitz_share"]) - 1.).abs() < 1e-9);
        assert_eq!(m["circulant_share"], Value::Null);

        // (d) A random-looking matrix keeps about 1/n of its norm in the best circulant.
        let m = find(&report, "self_attn.q_proj");
        let (circulant, toeplitz) = (num(&m["circulant_share"]), num(&m["toeplitz_share"]));
        assert!(circulant < 0.05, "{circulant}");
        assert!(circulant <= toeplitz && toeplitz < 0.1, "{toeplitz}");
        assert!(energy(m, 8) < 0.5);

        // The identity: all singular values one, so energy is linear in the rank.
        let m = find(&report, "self_attn.v_proj");
        assert!((energy(m, 8) - 0.5).abs() < 1e-5);
        assert_eq!(
            m["rank_for_energy"],
            json!({"0.9": 15, "0.99": 16, "0.999": 16})
        );
        assert!((num(&m["stable_rank"]) - 16.).abs() < 1e-3);
        assert!((num(&m["circulant_share"]) - 1.).abs() < 1e-9);

        // A matrix of zeros has no shares: null, not an error and not NaN.
        let m = find(&report, "self_attn.o_proj");
        assert_eq!(m["energy_at_rank"][0]["energy"], Value::Null);
        assert_eq!(
            m["rank_for_energy"],
            json!({"0.9": null, "0.99": null, "0.999": null})
        );
        for key in ["stable_rank", "toeplitz_share", "circulant_share"] {
            assert_eq!(m[key], Value::Null, "{key}");
        }

        // Per kind: two expert gates, E(3) = 1 and 3/16, so the median is their mean.
        let gate = &report["by_kind"]["expert_gate"];
        assert_eq!(gate["matrices"], 2);
        assert_eq!(gate["shapes"], json!(["16x24"]));
        let at3 = &gate["energy_at_rank"][0]["energy"];
        assert_eq!(gate["energy_at_rank"][0]["rank"], 3);
        assert!((num(&at3["max"]) - 1.).abs() < 1e-6);
        assert!((num(&at3["min"]) - 3. / 16.).abs() < 1e-5);
        assert!((num(&at3["median"]) - (1. + 3. / 16.) / 2.).abs() < 1e-5);
        assert_eq!(gate["rank_for_energy"]["0.9"]["max"], 15.0);
        let up = &report["by_kind"]["expert_up"]["toeplitz_share"];
        assert!((num(&up["max"]) - 1.).abs() < 1e-9 && num(&up["min"]) < 0.5);
        assert_eq!(
            report["by_kind"]["expert_up"]["circulant_share"]["count"],
            0
        );
        assert_eq!(
            report["by_kind"]["attention_o"]["stable_rank"]["median"],
            Value::Null
        );
        assert_eq!(report["by_kind"].as_object().unwrap().len(), 7);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn threads_do_not_change_the_report() {
        let tensors = layer_zero(
            |name| random(16 + name.len() % 5, 20, name.len() as u64),
            &[3],
        );
        let dir = checkpoint("threads", &tensors);
        let one = census(
            &dir,
            &Options {
                threads: 1,
                ..options(&[0], &[3], &[4])
            },
        )
        .unwrap();
        let many = census(
            &dir,
            &Options {
                threads: 5,
                ..options(&[0], &[3], &[4])
            },
        )
        .unwrap();
        assert_eq!(many["threads"], 5);
        assert_eq!(one["by_kind"], many["by_kind"]);
        let names = |r: &Value| -> Vec<Value> {
            r["matrices"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| m["name"].clone())
                .collect()
        };
        assert_eq!(names(&one), names(&many));
        assert_eq!(names(&one).len(), 7);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_missing_tensor_is_a_clear_error_and_limit_bounds_the_work() {
        // Only the first two sampled tensors of layer 0, expert 0 exist.
        let tensors: Vec<_> = layer_zero(|_| rank3(16, 16), &[0])
            .into_iter()
            .take(2)
            .collect();
        let dir = checkpoint("missing", &tensors);
        let all = options(&[0], &[0], &[3]);
        let error = census(&dir, &all).unwrap_err();
        assert!(
            error.contains("5 of 7 sampled tensors are missing"),
            "{error}"
        );
        assert!(
            error.contains("model.layers.0.mlp.experts.0.down_proj.weight"),
            "{error}"
        );
        // The limit cuts the sample before it is looked up and before any matrix is read.
        let limited = Options {
            limit: Some(2),
            ..options(&[0], &[0], &[3])
        };
        let report = census(&dir, &limited).unwrap();
        assert_eq!(report["matrices_analysed"], 2);
        assert_eq!(report["limit"], 2);
        assert_eq!(report["by_kind"].as_object().unwrap().len(), 2);
        assert!(
            census(
                &dir,
                &Options {
                    limit: Some(3),
                    ..options(&[0], &[0], &[3])
                }
            )
            .is_err()
        );
        // Another layer or expert is missing as well.
        assert!(census(&dir, &options(&[0], &[0, 1], &[3])).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(
            census(&dir, &limited)
                .unwrap_err()
                .contains("mesh-spectrum-missing")
        );
    }

    #[test]
    fn tensors_that_are_not_bf16_matrices_or_not_finite_name_themselves_in_the_error() {
        let name = "model.layers.0.self_attn.q_proj.weight";
        let wanted = || Options {
            limit: Some(1),
            ..options(&[0], &[], &[3])
        };
        let dir = std::env::temp_dir().join(format!("mesh-spectrum-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("model.safetensors");
        let words = |values: &[f32]| -> Vec<u8> {
            values.iter().flat_map(|x| bf16(*x).to_le_bytes()).collect()
        };
        for (dtype, shape, bytes, expect) in [
            ("F32", vec![2, 2], vec![0; 16], "dtype F32 is not BF16"),
            ("BF16", vec![4], words(&[1.; 4]), "is not a matrix"),
            (
                "BF16",
                vec![2, 3],
                words(&[1.; 4]),
                "does not fit shape 2x3",
            ),
            (
                "BF16",
                vec![2, 2],
                words(&[1., f32::INFINITY, 0., 1.]),
                "nonfinite",
            ),
        ] {
            write_file(&file, vec![(name.into(), dtype, shape, bytes)]);
            let error = census(&dir, &wanted()).unwrap_err();
            assert!(error.contains(name) && error.contains(expect), "{error}");
        }
        // A directory without safetensors files.
        std::fs::remove_file(&file).unwrap();
        assert!(
            census(&dir, &wanted())
                .unwrap_err()
                .contains("no safetensors files")
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_matrix_of_zeros_and_tiny_shapes_are_handled() {
        let a = analyse(3, 3, &[0.; 9], &[1, 2]).unwrap();
        assert!(
            a.points
                .iter()
                .all(|p| p.energy.is_nan() && p.error.is_nan())
        );
        assert_eq!(a.rank_for, [None; 3]);
        assert!(a.stable_rank.is_nan() && a.toeplitz.is_nan() && a.circulant.unwrap().is_nan());
        // 1x1 and a single row: one singular value, every diagonal has one entry.
        let a = analyse(1, 1, &[-2.], &[1]).unwrap();
        assert_eq!(
            (a.points[0].energy, a.stable_rank, a.toeplitz),
            (1., 1., 1.)
        );
        assert_eq!(a.circulant, Some(1.));
        let a = analyse(1, 4, &[1., -2., 3., 0.5], &[1, 2]).unwrap();
        assert_eq!(a.points.len(), 1);
        assert_eq!((a.toeplitz, a.circulant), (1., None));
        assert_eq!(a.rank_for, [Some(1); 3]);
        // A single column: every diagonal has one entry.
        let a = analyse(4, 1, &[1., 1., 1., 1.], &[1]).unwrap();
        assert_eq!((a.toeplitz, a.circulant), (1., None));
    }

    /// Second moments of inputs that live in the first three of `dim` coordinates, for both places and both halves of the given layers.
    fn moments_file(tag: &str, dim: usize, layers: &[u32]) -> PathBuf {
        use mesh_engine::{Moment, write_moments};
        let block = [[10., 2., 1.], [2., 5., 0.5], [1., 0.5, 2.]];
        let mut sum = vec![0.; dim * dim];
        for (i, row) in block.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                sum[i * dim + j] = *v;
            }
        }
        let mut moments = Vec::new();
        for layer in layers {
            for site in [SITE_ATTENTION, SITE_EXPERT_INPUT] {
                for split in [SPLIT_FIT, SPLIT_TEST] {
                    moments.push(Moment {
                        layer: *layer,
                        site,
                        split,
                        count: 100,
                        sum: sum.clone(),
                    });
                }
            }
        }
        let path =
            std::env::temp_dir().join(format!("mesh-moments-{tag}-{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&path);
        write_moments(&path, dim, &moments).unwrap();
        path
    }

    #[test]
    fn the_weighted_census_is_exact_at_the_rank_of_the_inputs_and_the_plain_svd_is_not() {
        let dim = 12;
        let make = |name: &str| -> Dense {
            let seed = name.len() as u64 * 7919;
            if name.contains("gate_proj") || name.contains("up_proj") {
                random(6, dim, seed)
            } else if name.contains("down_proj") {
                random(dim, 6, seed)
            } else {
                random(dim, dim, seed)
            }
        };
        let tensors = layer_zero(make, &[0, 21]);
        let dir = checkpoint("weighted", &tensors);
        let moments = moments_file("weighted", dim, &[0]);
        let mut run = options(&[0], &[0, 21], &[2, 3, 6]);
        run.threads = 3;
        run.ridge = 1e-9;
        let report = weighted_census(&dir, &run, &moments).unwrap();
        assert_eq!(report["schema"], "mesh-weighted-spectrum-v1");
        // Gate, up, q, k and v are measured (two experts: 4 + 3 matrices); down and o are not, their inputs are not summarized.
        assert_eq!(report["matrices_analysed"], 7);
        assert!(report["by_kind"].get("expert_down").is_none());
        assert!(report["by_kind"].get("attention_o").is_none());
        for kind in ["expert_gate", "expert_up", "attention_q"] {
            let at = |rank: u64| {
                report["by_kind"][kind]["by_rank"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|r| r["rank"] == rank)
                    .unwrap()
                    .clone()
            };
            // The inputs span three directions: from rank 3 on the weighted product is exact on the held-out inputs.
            assert!(num(&at(3)["test_error"]["max"]) < 1e-9, "{kind}");
            assert!(num(&at(3)["weighted_energy"]["min"]) > 1. - 1e-9);
            assert!(num(&at(2)["test_error"]["min"]) > 1e-6, "{kind}");
            // A random matrix keeps nothing of the right directions at a low rank: the plain SVD is far worse.
            assert!(num(&at(3)["test_error_plain_svd"]["min"]) > 0.05, "{kind}");
        }
        let sites = report["sites"].as_array().unwrap();
        assert_eq!(sites.len(), 2);
        assert!(
            sites
                .iter()
                .all(|s| s["directions_for_99_percent"].as_u64().unwrap() <= 3)
        );
        assert!(
            sites
                .iter()
                .all(|s| s["fitting_inputs"] == 100 && s["held_out_inputs"] == 100)
        );
        // A layer the file does not hold is an error that names it.
        let run = options(&[0, 5], &[0], &[2]);
        let error = weighted_census(&dir, &run, &moments).unwrap_err();
        assert!(
            error.contains("missing") || error.contains("layer 5"),
            "{error}"
        );
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_file(&moments);
    }

    #[test]
    fn the_weighted_options_and_helpers_are_checked() {
        let args = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let (_, parsed) =
            parse_args(args(&["dir", "--covariance", "m.bin", "--ridge", "0.01"])).unwrap();
        assert_eq!(parsed.covariance, Some(PathBuf::from("m.bin")));
        assert_eq!(
            (parsed.ridge, parsed.ranks.clone()),
            (0.01, WEIGHTED_RANKS.to_vec())
        );
        for bad in ["0", "1", "-0.5", "x"] {
            assert!(parse_args(args(&["dir", "--ridge", bad])).is_err(), "{bad}");
        }
        assert_eq!(parse_args(args(&["dir"])).unwrap().1.covariance, None);
        assert_eq!(
            layer_of("model.layers.12.self_attn.q_proj.weight"),
            Some(12)
        );
        assert_eq!(layer_of("model.embed_tokens.weight"), None);
        assert_eq!(input_site("expert_up"), Some(SITE_EXPERT_INPUT));
        assert_eq!(input_site("attention_v"), Some(SITE_ATTENTION));
        assert_eq!(input_site("attention_o"), None);
        assert_eq!(input_site("expert_down"), None);
        let values = [6., 3., 1., 0.];
        assert_eq!(directions_for(&values, 0.5), 1);
        assert_eq!(directions_for(&values, 0.9), 2);
        assert_eq!(directions_for(&values, 1.0), 3);
    }

    #[test]
    fn a_predictor_fitted_on_the_inputs_finds_the_neurons_that_matter_and_a_random_choice_does_not()
    {
        use mesh_engine::write_samples;
        let (hidden, inter) = (12, 8);
        let make = |name: &str| -> Dense {
            let seed = name.len() as u64 * 104729 + name.bytes().map(u64::from).sum::<u64>();
            if name.contains("gate_proj") || name.contains("up_proj") {
                random(inter, hidden, seed)
            } else if name.contains("down_proj") {
                random(hidden, inter, seed)
            } else {
                random(hidden, hidden, seed)
            }
        };
        let tensors = layer_zero(make, &[0, 21]);
        let dir = checkpoint("prediction", &tensors);
        let moments = moments_file("prediction", hidden, &[0]);
        // Forty calls whose inputs live in the first three coordinates, the router having chosen four experts, two of them sampled.
        let calls: Vec<Sample> = (0..40)
            .map(|i| Sample {
                split: (i % 2) as u8,
                layer: 0,
                experts: vec![0, 5, 21, 40],
                input: (0..hidden)
                    .map(|j| {
                        if j < 3 {
                            ((i * 7 + j * 3) % 11) as f32 - 5.
                        } else {
                            0.
                        }
                    })
                    .collect(),
            })
            .collect();
        let samples =
            std::env::temp_dir().join(format!("mesh-pred-{}.samples", std::process::id()));
        let _ = std::fs::remove_file(&samples);
        write_samples(&samples, hidden, &calls).unwrap();
        let mut run = options(&[0], &[0, 21], &[2]);
        run.samples = Some(samples.clone());
        run.predictor_ranks = vec![2, 3, 64];
        run.threads = 2;
        run.ridge = 1e-9;
        let report = weighted_census(&dir, &run, &moments).unwrap();
        let prediction = &report["neuron_prediction"];
        // 40 calls, the odd ones held out, for each of the two sampled experts.
        assert_eq!(prediction["expert_calls_evaluated"], 40);
        assert_eq!(prediction["neurons_per_expert"], inter);
        let find = |predictor: &str, rank: u64, keep: f64| -> Value {
            prediction["results"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| {
                    r["predictor"] == predictor
                        && r["rank"] == rank
                        && (num(&r["neurons_kept"]) - keep).abs() < 1e-9
                })
                .unwrap_or_else(|| panic!("{predictor} {rank} {keep}"))
                .clone()
        };
        let error = |r: &Value| num(&r["output_error"]["mean"]);
        let recall = |r: &Value| num(&r["energy_recall"]["mean"]);
        for keep in [0.25, 0.55, 0.75] {
            let oracle = find("oracle", 0, keep);
            let weighted = find("weighted_low_rank", 3, keep);
            let random = find("random", 0, keep);
            let plain = find("plain_low_rank", 3, keep);
            // Inputs in three directions: the weighted rank-3 summary predicts exactly what the true values say.
            assert!((error(&weighted) - error(&oracle)).abs() < 1e-3, "{keep}");
            assert!(error(&random) > error(&oracle) + 1e-3, "{keep}");
            assert!(recall(&oracle) > recall(&random), "{keep}");
            // The plain SVD of the weights knows nothing of the inputs and does no better than the weighted one.
            assert!(error(&plain) >= error(&weighted) - 1e-6, "{keep}");
            // The inputs live in three coordinates: the three largest entries are all of them, so the partial product is exact.
            let partial = find("partial_input", 3, keep);
            assert!((error(&partial) - error(&oracle)).abs() < 1e-3, "{keep}");
            // Four bits a weight rank the neurons far better than chance; a profile learned on the fitting half is better than chance too.
            assert!(error(&find("low_bit", 4, keep)) < error(&random), "{keep}");
            assert!(
                error(&find("fixed_profile", 0, keep)) < error(&random) + 1e-9,
                "{keep}"
            );
        }
        // The bytes read: a copy at 2 bits (and a 16-bit scale per 32 weights) of gate and up, and the columns of the input components kept.
        let two_bits = find("low_bit", 2, 0.55);
        let expected = (2. * (inter * hidden) as f64 * 2.5 / 16.
            + 0.55 * 3. * (inter * hidden) as f64)
            / (3. * (inter * hidden) as f64);
        assert!((num(&two_bits["read_over_expert_bytes"]) - expected).abs() < 1e-9);
        let columns = find("partial_input", 3, 0.55);
        let expected = (2. * (3 * inter) as f64 + 0.55 * 3. * (inter * hidden) as f64)
            / (3. * (inter * hidden) as f64);
        assert!((num(&columns["read_over_expert_bytes"]) - expected).abs() < 1e-9);
        assert_eq!(
            num(&find("fixed_profile", 0, 0.55)["read_over_expert_bytes"]),
            0.55
        );
        // A rank above the shape is left out; the others are reported.
        assert!(
            prediction["results"]
                .as_array()
                .unwrap()
                .iter()
                .all(|r| r["rank"] != 64)
        );
        // Bytes read: the summary (two products of rank 3) plus 55% of the three rows of each of the 8 neurons, over the expert.
        let weighted = find("weighted_low_rank", 3, 0.55);
        let expected = (2. * 3. * (inter + hidden) as f64 + 0.55 * 3. * (inter * hidden) as f64)
            / (3. * (inter * hidden) as f64);
        assert!((num(&weighted["read_over_expert_bytes"]) - expected).abs() < 1e-9);
        let gate_read = find("true_gate", 0, 0.55);
        let expected = ((inter * hidden) as f64 + 0.55 * 2. * (inter * hidden) as f64)
            / (3. * (inter * hidden) as f64);
        assert!((num(&gate_read["read_over_expert_bytes"]) - expected).abs() < 1e-9);
        // Samples of another width are refused.
        let wide =
            std::env::temp_dir().join(format!("mesh-pred-wide-{}.samples", std::process::id()));
        let _ = std::fs::remove_file(&wide);
        write_samples(
            &wide,
            5,
            &[Sample {
                split: SPLIT_TEST,
                layer: 0,
                experts: vec![0],
                input: vec![1.; 5],
            }],
        )
        .unwrap();
        run.samples = Some(wide.clone());
        assert!(weighted_census(&dir, &run, &moments).is_err());
        for path in [&samples, &wide, &moments] {
            let _ = std::fs::remove_file(path);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
