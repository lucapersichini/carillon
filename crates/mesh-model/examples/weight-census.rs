//! Structural census of an original BF16 checkpoint: how far a lossless representation can go.
//! Reads safetensors files in place (a tensor at a time), keeps only counts, runs no inference and
//! writes nothing. `weight-census DIR [--threads N] [--limit-tensors M]` prints one JSON report.
//!
//! For every kind of tensor (expert gate/up/down, attention q/k/v/o, router, embedding, head, norms)
//! it reports the order-0 Shannon entropy of the 16-bit values (the limit of any dictionary of
//! values, however it is indexed), the entropy of the exponent alone and the size of a Huffman code
//! on it, how much a per-row dictionary of values with indices would cost, and how much the exponent
//! depends on the previous weight or on the column. Entropies conditioned on a context are plug-in
//! estimates and are biased low when contexts have few samples.
use serde_json::{Value, json};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap},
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

/// Shannon entropy in bits per symbol of a histogram.
fn entropy(counts: &[u64]) -> f64 {
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return 0.;
    }
    let total = total as f64;
    counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / total;
            -p * p.log2()
        })
        .sum()
}

/// Expected Huffman code length in bits per symbol (0 for a single symbol: no bits are needed to
/// name it, which is the ideal and ignores the table).
fn huffman_bits(counts: &[u64]) -> f64 {
    let total: u64 = counts.iter().sum();
    let mut heap: BinaryHeap<Reverse<u64>> = counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| Reverse(c))
        .collect();
    if total == 0 || heap.len() < 2 {
        return 0.;
    }
    let mut weighted = 0_u128;
    while heap.len() > 1 {
        let (Reverse(a), Reverse(b)) = (heap.pop().unwrap(), heap.pop().unwrap());
        weighted += u128::from(a + b);
        heap.push(Reverse(a + b));
    }
    weighted as f64 / total as f64
}

/// Entropy of the exponent given a context, from a `contexts x 256` table of counts.
fn conditional_exponent_entropy(table: &[u64], contexts: usize) -> (f64, u64) {
    let mut bits = 0.;
    let mut total = 0;
    for context in 0..contexts {
        let row = &table[context * 256..(context + 1) * 256];
        let n: u64 = row.iter().sum();
        total += n;
        bits += n as f64 * entropy(row);
    }
    (if total == 0 { 0. } else { bits / total as f64 }, total)
}

fn ceil_log2(n: usize) -> u32 {
    if n <= 1 {
        0
    } else {
        usize::BITS - (n - 1).leading_zeros()
    }
}

fn kind_of(name: &str) -> &'static str {
    if name == "model.embed_tokens.weight" {
        "embedding"
    } else if name == "lm_head.weight" {
        "lm_head"
    } else if name.contains(".mlp.experts.") && name.ends_with(".gate_proj.weight") {
        "expert_gate"
    } else if name.contains(".mlp.experts.") && name.ends_with(".up_proj.weight") {
        "expert_up"
    } else if name.contains(".mlp.experts.") && name.ends_with(".down_proj.weight") {
        "expert_down"
    } else if name.ends_with(".mlp.gate.weight") {
        "router"
    } else if name.ends_with(".self_attn.q_proj.weight") {
        "attention_q"
    } else if name.ends_with(".self_attn.k_proj.weight") {
        "attention_k"
    } else if name.ends_with(".self_attn.v_proj.weight") {
        "attention_v"
    } else if name.ends_with(".self_attn.o_proj.weight") {
        "attention_o"
    } else if name.ends_with("norm.weight") {
        "norm"
    } else {
        "other"
    }
}

/// Counts accumulated over all tensors of one kind.
struct Acc {
    tensors: u64,
    weights: u64,
    zeros: u64,
    equal_to_previous: u64,
    values: Vec<u64>,
    exponents: [u64; 256],
    pairs: Vec<u64>,
    // Sums of `weights x bits` over tensors, so that per-tensor codes can be compared with a pooled one.
    value_bits: f64,
    exponent_bits: f64,
    huffman_exponent_bits: f64,
    column_bits: f64,
    column_weights: u64,
    rows: u64,
    row_distinct: u64,
    row_dictionary_bits: f64,
    // Fixed 12-bit split layouts (ADR 0068), table chosen per tensor: tensors whose rows are whole
    // 32-weight tiles only. "sign_mantissa" indexes the 8-bit exponent, "high_byte" the high byte
    // (sign and upper seven exponent bits); a weight whose field is outside the 15 most frequent of
    // its tensor is an escape.
    split_tensors: u64,
    split_weights: u64,
    split_tiles: u64,
    escaped_weights_sign_mantissa: u64,
    escaped_weights_high_byte: u64,
    escaped_tiles_sign_mantissa: u64,
    escaped_tiles_high_byte: u64,
}
impl Acc {
    fn new() -> Self {
        Self {
            tensors: 0,
            weights: 0,
            zeros: 0,
            equal_to_previous: 0,
            values: vec![0; 65536],
            exponents: [0; 256],
            pairs: vec![0; 256 * 256],
            value_bits: 0.,
            exponent_bits: 0.,
            huffman_exponent_bits: 0.,
            column_bits: 0.,
            column_weights: 0,
            rows: 0,
            row_distinct: 0,
            row_dictionary_bits: 0.,
            split_tensors: 0,
            split_weights: 0,
            split_tiles: 0,
            escaped_weights_sign_mantissa: 0,
            escaped_weights_high_byte: 0,
            escaped_tiles_sign_mantissa: 0,
            escaped_tiles_high_byte: 0,
        }
    }
    fn merge(&mut self, other: &Acc) {
        self.tensors += other.tensors;
        self.weights += other.weights;
        self.zeros += other.zeros;
        self.equal_to_previous += other.equal_to_previous;
        for (a, b) in self.values.iter_mut().zip(&other.values) {
            *a += b;
        }
        for (a, b) in self.exponents.iter_mut().zip(&other.exponents) {
            *a += b;
        }
        for (a, b) in self.pairs.iter_mut().zip(&other.pairs) {
            *a += b;
        }
        self.value_bits += other.value_bits;
        self.exponent_bits += other.exponent_bits;
        self.huffman_exponent_bits += other.huffman_exponent_bits;
        self.column_bits += other.column_bits;
        self.column_weights += other.column_weights;
        self.rows += other.rows;
        self.row_distinct += other.row_distinct;
        self.row_dictionary_bits += other.row_dictionary_bits;
        self.split_tensors += other.split_tensors;
        self.split_weights += other.split_weights;
        self.split_tiles += other.split_tiles;
        self.escaped_weights_sign_mantissa += other.escaped_weights_sign_mantissa;
        self.escaped_weights_high_byte += other.escaped_weights_high_byte;
        self.escaped_tiles_sign_mantissa += other.escaped_tiles_sign_mantissa;
        self.escaped_tiles_high_byte += other.escaped_tiles_high_byte;
    }
    /// Escapes of the two 12-bit split layouts for one tensor of whole 32-weight tiles.
    fn split_layouts(&mut self, words: &[u16], exponents: &[u64; 256]) {
        let mut high = [0_u64; 256];
        for &w in words {
            high[usize::from(w >> 8)] += 1;
        }
        let table = |counts: &[u64; 256]| {
            let mut keys: Vec<usize> = (0..256).collect();
            keys.sort_by_key(|&k| (Reverse(counts[k]), k));
            let mut inside = [false; 256];
            for &k in keys.iter().take(15).filter(|&&k| counts[k] > 0) {
                inside[k] = true;
            }
            inside
        };
        let (sign_mantissa, high_byte) = (table(exponents), table(&high));
        for tile in words.as_chunks::<32>().0 {
            let a = tile
                .iter()
                .filter(|&&w| !sign_mantissa[usize::from((w >> 7) & 0xff)])
                .count() as u64;
            let b = tile
                .iter()
                .filter(|&&w| !high_byte[usize::from(w >> 8)])
                .count() as u64;
            self.escaped_weights_sign_mantissa += a;
            self.escaped_weights_high_byte += b;
            self.escaped_tiles_sign_mantissa += u64::from(a > 0);
            self.escaped_tiles_high_byte += u64::from(b > 0);
            self.split_tiles += 1;
        }
        self.split_tensors += 1;
        self.split_weights += words.len() as u64;
    }
    /// One tensor of little-endian BF16 words with the given shape (last dimension = row width).
    fn tensor(&mut self, bytes: &[u8], shape: &[usize]) {
        let words: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect();
        let n = words.len();
        let cols = shape.last().copied().filter(|&c| c > 0).unwrap_or(n.max(1));
        let rows = n / cols;
        let by_column = rows >= 16 && cols <= 65536;
        let mut values = vec![0_u64; 65536];
        let mut exponents = [0_u64; 256];
        let mut column_table = if by_column {
            vec![0_u32; cols * 256]
        } else {
            Vec::new()
        };
        let mut scratch = Vec::with_capacity(cols);
        for row in words.chunks_exact(cols) {
            scratch.clear();
            scratch.extend_from_slice(row);
            scratch.sort_unstable();
            let distinct = 1 + scratch.windows(2).filter(|w| w[0] != w[1]).count();
            self.row_distinct += distinct as u64;
            self.row_dictionary_bits +=
                (distinct * 16) as f64 + (cols as f64) * f64::from(ceil_log2(distinct));
            self.rows += 1;
            let mut previous = 0_usize;
            for (column, &word) in row.iter().enumerate() {
                let exponent = usize::from((word >> 7) & 0xff);
                values[usize::from(word)] += 1;
                exponents[exponent] += 1;
                if word & 0x7fff == 0 {
                    self.zeros += 1;
                }
                if column > 0 {
                    self.pairs[previous * 256 + exponent] += 1;
                    if row[column - 1] == word {
                        self.equal_to_previous += 1;
                    }
                }
                if by_column {
                    column_table[column * 256 + exponent] += 1;
                }
                previous = exponent;
            }
        }
        let weighted = n as f64;
        self.value_bits += weighted * entropy(&values);
        self.exponent_bits += weighted * entropy(&exponents);
        self.huffman_exponent_bits += weighted * huffman_bits(&exponents);
        if by_column {
            let table: Vec<u64> = column_table.iter().map(|&c| u64::from(c)).collect();
            let (bits, samples) = conditional_exponent_entropy(&table, cols);
            self.column_bits += bits * samples as f64;
            self.column_weights += samples;
        }
        if cols.is_multiple_of(32) && cols <= 65535 && n > 0 {
            self.split_layouts(&words, &exponents);
        }
        for (a, b) in self.values.iter_mut().zip(&values) {
            *a += b;
        }
        for (a, b) in self.exponents.iter_mut().zip(&exponents) {
            *a += b;
        }
        self.tensors += 1;
        self.weights += n as u64;
    }
    fn report(&self) -> Value {
        let n = self.weights.max(1) as f64;
        let pooled_value = entropy(&self.values);
        let pooled_exponent = entropy(&self.exponents);
        let huffman_pooled = huffman_bits(&self.exponents);
        let mut sorted = self.exponents;
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        let top15 = sorted.iter().take(15).sum::<u64>() as f64 / n;
        let (given_previous, _) = conditional_exponent_entropy(&self.pairs, 256);
        let given_column = if self.column_weights > 0 {
            self.column_bits / self.column_weights as f64
        } else {
            f64::NAN
        };
        let per_tensor_value = self.value_bits / n;
        let per_tensor_huffman = self.huffman_exponent_bits / n + 8.;
        let row_dictionary = self.row_dictionary_bits / n;
        let saving = |bits: f64| (1. - bits / 16.) * 100.;
        let number = |x: f64| if x.is_finite() { json!(x) } else { Value::Null };
        let split_n = self.split_weights.max(1) as f64;
        let split_t = self.split_tiles.max(1) as f64;
        json!({
            "tensors": self.tensors,
            "weights": self.weights,
            "zero_fraction": self.zeros as f64 / n,
            "distinct_values_pooled": self.values.iter().filter(|&&c| c > 0).count(),
            "most_common_value_share": *self.values.iter().max().unwrap_or(&0) as f64 / n,
            "rows": self.rows,
            "mean_row_distinct_fraction": self.row_distinct as f64 / n,
            "equal_to_previous_fraction": self.equal_to_previous as f64 / n,
            "bits_per_weight": {
                "bf16": 16.0,
                "entropy_of_value_pooled": pooled_value,
                "entropy_of_value_per_tensor": per_tensor_value,
                "entropy_of_exponent_pooled": pooled_exponent,
                "entropy_of_sign_and_mantissa_given_exponent_pooled": pooled_value - pooled_exponent,
                "huffman_exponent_plus_8_pooled": huffman_pooled + 8.,
                "huffman_exponent_plus_8_per_tensor": per_tensor_huffman,
                "exponent_top15_coverage": top15,
                "fixed_12_bit_packing_with_escape": 12.0,
                "entropy_of_exponent_given_previous_pooled": given_previous,
                "entropy_of_exponent_given_column_per_tensor_plug_in": number(given_column),
                "per_row_dictionary_with_indices": row_dictionary,
            },
            "split12_layouts": {
                "tensors": self.split_tensors,
                "weights": self.split_weights,
                "escape_rate_sign_mantissa": self.escaped_weights_sign_mantissa as f64 / split_n,
                "escape_rate_high_byte": self.escaped_weights_high_byte as f64 / split_n,
                "escaped_tile_rate_sign_mantissa": self.escaped_tiles_sign_mantissa as f64 / split_t,
                "escaped_tile_rate_high_byte": self.escaped_tiles_high_byte as f64 / split_t,
            },
            "saving_percent_against_bf16": {
                "ideal_order0_pooled": saving(pooled_value),
                "ideal_order0_per_tensor": saving(per_tensor_value),
                "huffman_exponent_pooled": saving(huffman_pooled + 8.),
                "huffman_exponent_per_tensor": saving(per_tensor_huffman),
                "fixed_12_bit_packing_with_escape": saving(12.),
                "per_row_dictionary_with_indices": saving(row_dictionary),
            }
        })
    }
}

struct Item {
    file: usize,
    name: String,
    shape: Vec<usize>,
    start: u64,
    end: u64,
}

fn files_in(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .expect("checkpoint directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    files.sort();
    files
}

/// BF16 tensors of one safetensors file, with absolute byte ranges, and the bytes skipped as other dtypes.
fn listing(path: &Path, file: usize) -> (Vec<Item>, u64) {
    let mut f = File::open(path).expect("open safetensors");
    let mut length = [0_u8; 8];
    f.read_exact(&mut length).expect("header length");
    let length = u64::from_le_bytes(length);
    assert!(length <= HEADER_LIMIT, "header bound");
    let mut header = vec![0; length as usize];
    f.read_exact(&mut header).expect("header");
    let header: Value = serde_json::from_slice(&header).expect("header json");
    let base = 8 + length;
    let (mut items, mut skipped) = (Vec::new(), 0);
    for (name, entry) in header.as_object().expect("header object") {
        if name == "__metadata__" {
            continue;
        }
        let offsets = entry["data_offsets"].as_array().expect("offsets");
        let (start, end) = (offsets[0].as_u64().unwrap(), offsets[1].as_u64().unwrap());
        assert!(end >= start && end - start <= TENSOR_LIMIT, "tensor bound");
        if entry["dtype"] == "BF16" {
            let shape = entry["shape"]
                .as_array()
                .expect("shape")
                .iter()
                .map(|d| d.as_u64().unwrap() as usize)
                .collect();
            items.push(Item {
                file,
                name: name.clone(),
                shape,
                start: base + start,
                end: base + end,
            });
        } else {
            skipped += end - start;
        }
    }
    (items, skipped)
}

fn census(dir: &Path, threads: usize, limit: Option<usize>) -> Value {
    let started = Instant::now();
    let files = files_in(dir);
    assert!(!files.is_empty(), "no safetensors files");
    let mut items = Vec::new();
    let mut skipped = 0;
    for (index, path) in files.iter().enumerate() {
        let (mut found, other) = listing(path, index);
        items.append(&mut found);
        skipped += other;
    }
    items.sort_by_key(|a| (a.file, a.start));
    if let Some(limit) = limit {
        items.truncate(limit);
    }
    let next = AtomicUsize::new(0);
    let total: Mutex<BTreeMap<&'static str, Acc>> = Mutex::new(BTreeMap::new());
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                let mut local: BTreeMap<&'static str, Acc> = BTreeMap::new();
                let mut handles: BTreeMap<usize, File> = BTreeMap::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(i) else { break };
                    let handle = handles
                        .entry(item.file)
                        .or_insert_with(|| File::open(&files[item.file]).expect("open"));
                    handle.seek(SeekFrom::Start(item.start)).expect("seek");
                    let mut bytes = vec![0_u8; (item.end - item.start) as usize];
                    handle.read_exact(&mut bytes).expect("tensor bytes");
                    local
                        .entry(kind_of(&item.name))
                        .or_insert_with(Acc::new)
                        .tensor(&bytes, &item.shape);
                }
                let mut shared = total.lock().unwrap();
                for (kind, acc) in local {
                    shared.entry(kind).or_insert_with(Acc::new).merge(&acc);
                }
            });
        }
    });
    let total = total.into_inner().unwrap();
    let mut everything = Acc::new();
    let mut by_kind = serde_json::Map::new();
    for (kind, acc) in &total {
        everything.merge(acc);
        by_kind.insert((*kind).to_string(), acc.report());
    }
    json!({
        "schema": "mesh-weight-census-v1",
        "files": files.iter().map(|p| p.file_name().unwrap().to_string_lossy().to_string()).collect::<Vec<_>>(),
        "bf16_tensors": items.len(),
        "skipped_non_bf16_bytes": skipped,
        "threads": threads,
        "wall_seconds": started.elapsed().as_secs_f64(),
        "by_kind": by_kind,
        "all_bf16": everything.report(),
    })
}

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args.next().unwrap_or_else(|| {
        eprintln!("usage: weight-census DIR [--threads N] [--limit-tensors M]");
        std::process::exit(2)
    });
    let (mut threads, mut limit) = (
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(4),
        None,
    );
    while let Some(flag) = args.next() {
        let value = args.next().and_then(|v| v.parse::<usize>().ok());
        match (flag.as_str(), value) {
            ("--threads", Some(n)) if (1..=16).contains(&n) => threads = n,
            ("--limit-tensors", Some(n)) if n > 0 => limit = Some(n),
            _ => {
                eprintln!("usage: weight-census DIR [--threads N] [--limit-tensors M]");
                std::process::exit(2)
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&census(Path::new(&dir), threads, limit)).unwrap()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16(sign: u16, exponent: u16, mantissa: u16) -> u16 {
        sign << 15 | exponent << 7 | mantissa
    }

    #[test]
    fn entropy_and_huffman_agree_on_dyadic_distributions_and_degenerate_cases() {
        assert_eq!(entropy(&[5, 5, 5, 5]), 2.);
        assert_eq!(entropy(&[9, 0, 0]), 0.);
        assert_eq!(entropy(&[]), 0.);
        // 1/8, 1/8, 1/4, 1/2: lengths 3, 3, 2, 1.
        assert_eq!(huffman_bits(&[1, 1, 2, 4]), 1.75);
        assert_eq!(entropy(&[1, 1, 2, 4]), 1.75);
        assert_eq!(huffman_bits(&[7]), 0.);
        assert_eq!(huffman_bits(&[]), 0.);
        // Huffman never beats the entropy and is within one bit of it.
        let counts = [50, 30, 10, 5, 3, 2];
        let (h, l) = (entropy(&counts), huffman_bits(&counts));
        assert!(h <= l + 1e-12 && l < h + 1.);
        assert_eq!(
            [
                ceil_log2(1),
                ceil_log2(2),
                ceil_log2(3),
                ceil_log2(2048),
                ceil_log2(2049)
            ],
            [0, 1, 2, 11, 12]
        );
    }

    #[test]
    fn tensor_names_map_to_kinds() {
        for (name, kind) in [
            ("model.embed_tokens.weight", "embedding"),
            ("lm_head.weight", "lm_head"),
            (
                "model.layers.3.mlp.experts.17.gate_proj.weight",
                "expert_gate",
            ),
            ("model.layers.3.mlp.experts.17.up_proj.weight", "expert_up"),
            (
                "model.layers.3.mlp.experts.17.down_proj.weight",
                "expert_down",
            ),
            ("model.layers.3.mlp.gate.weight", "router"),
            ("model.layers.3.self_attn.q_proj.weight", "attention_q"),
            ("model.layers.3.self_attn.o_proj.weight", "attention_o"),
            ("model.layers.3.self_attn.q_norm.weight", "norm"),
            ("model.layers.3.input_layernorm.weight", "norm"),
            ("model.norm.weight", "norm"),
            ("something.else", "other"),
        ] {
            assert_eq!(kind_of(name), kind, "{name}");
        }
    }

    #[test]
    fn a_tensor_with_known_rows_gives_known_counts() {
        // Two rows of eight: the first has two values (one repeated seven times), the second eight distinct.
        let one = bf16(0, 120, 5);
        let mut words = vec![one; 7];
        words.push(bf16(1, 121, 9));
        words.extend((0..8).map(|i| bf16(0, 118 + i % 3, i)));
        words[8] = 0; // a zero
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut acc = Acc::new();
        acc.tensor(&bytes, &[2, 8]);
        assert_eq!(
            (acc.tensors, acc.weights, acc.rows, acc.zeros),
            (1, 16, 2, 1)
        );
        // Row one: 2 distinct. Row two (zero, then seven values): all distinct except none repeated.
        assert_eq!(acc.row_distinct, 2 + 8);
        // Dictionary bits: 2*16 + 8*1, plus 8*16 + 8*3.
        assert_eq!(
            acc.row_dictionary_bits,
            (2. * 16. + 8.) + (8. * 16. + 8. * 3.)
        );
        // Seven equal neighbours in the first row, none in the second.
        assert_eq!(acc.equal_to_previous, 6);
        let report = acc.report();
        assert_eq!(report["weights"], 16);
        // One value of the second row equals the repeated value of the first.
        assert_eq!(report["distinct_values_pooled"], 2 + 8 - 1);
        let bits = &report["bits_per_weight"];
        assert!(bits["entropy_of_value_pooled"].as_f64().unwrap() > 0.);
        assert!(bits["entropy_of_value_pooled"].as_f64().unwrap() <= 4.);
        assert_eq!(
            bits["entropy_of_exponent_given_column_per_tensor_plug_in"],
            Value::Null
        );
    }

    #[test]
    fn split_layout_escapes_are_counted_per_tensor_and_per_tile() {
        // Two rows of 32: 16 exponents (both signs) cannot all be in a 15-entry table.
        let words: Vec<u16> = (0..64u16)
            .map(|i| bf16(i % 2, 100 + i / 4, i % 5))
            .collect();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut acc = Acc::new();
        acc.tensor(&bytes, &[2, 32]);
        assert_eq!(
            (acc.split_tensors, acc.split_weights, acc.split_tiles),
            (1, 64, 2)
        );
        // 16 exponents of 4 weights each: one exponent outside the table, 4 escapes, both tiles.
        assert_eq!(acc.escaped_weights_sign_mantissa, 4);
        assert_eq!(acc.escaped_tiles_sign_mantissa, 1);
        let report = acc.report();
        assert_eq!(report["split12_layouts"]["weights"], 64);
        // Rows that are not whole tiles are left out.
        let mut other = Acc::new();
        other.tensor(&bytes[..48], &[3, 8]);
        assert_eq!(other.split_tensors, 0);
    }

    #[test]
    fn a_checkpoint_directory_is_counted_by_kind_and_other_dtypes_are_skipped() {
        let dir = std::env::temp_dir().join(format!("mesh-census-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tensor_a: Vec<u8> = (0..64u16)
            .flat_map(|i| bf16(0, 120 + i % 4, i % 7).to_le_bytes())
            .collect();
        let tensor_b: Vec<u8> = (0..32u16)
            .flat_map(|_| bf16(0, 127, 0).to_le_bytes())
            .collect();
        let tensor_c = vec![0_u8; 16]; // F32 data, skipped
        let header = json!({
            "__metadata__": {"format": "pt"},
            "model.layers.0.mlp.experts.0.gate_proj.weight": {"dtype": "BF16", "shape": [8, 8], "data_offsets": [0, 128]},
            "model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [4, 8], "data_offsets": [128, 192]},
            "scale": {"dtype": "F32", "shape": [4], "data_offsets": [192, 208]},
        });
        let mut header = serde_json::to_vec(&header).unwrap();
        while header.len() % 8 != 0 {
            header.push(b' ');
        }
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(tensor_a);
        file.extend(tensor_b);
        file.extend(tensor_c);
        std::fs::write(dir.join("model-00001-of-00001.safetensors"), file).unwrap();
        for threads in [1, 3] {
            let report = census(&dir, threads, None);
            assert_eq!(report["bf16_tensors"], 2);
            assert_eq!(report["skipped_non_bf16_bytes"], 16);
            assert_eq!(report["by_kind"]["expert_gate"]["weights"], 64);
            assert_eq!(report["by_kind"]["attention_q"]["weights"], 32);
            assert_eq!(report["by_kind"]["attention_q"]["zero_fraction"], 0.0);
            assert_eq!(report["all_bf16"]["weights"], 96);
            // Every weight of the attention tensor is the same value: no bit is needed to name it.
            assert_eq!(
                report["by_kind"]["attention_q"]["bits_per_weight"]["entropy_of_value_pooled"],
                0.0
            );
            assert_eq!(
                report["by_kind"]["attention_q"]["distinct_values_pooled"],
                1
            );
        }
        assert_eq!(census(&dir, 2, Some(1))["bf16_tensors"], 1);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
