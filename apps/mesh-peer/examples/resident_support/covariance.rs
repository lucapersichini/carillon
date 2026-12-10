//! Second moments of the inputs of the projections of some layers, accumulated while a text is scored (ADR 0081), laboratory only.
//! For each of `LAYERS` two places are summarized: the normalized hidden state the query, key and value projections read, and the one
//! the gate and up projections of every expert read. The inputs of the chunks of the text go alternately to a fitting half and to a held-out
//! half, so that the low-rank products of a later analysis are fitted on one half and measured on the other. Inputs are gathered 64 at a
//! time and added to the sum with one matrix product, in f64.
use mesh_engine::{
    Moment, SITE_ATTENTION, SITE_EXPERT_INPUT, SPLIT_FIT, SPLIT_TEST, Sample, gram_accumulate,
    write_moments, write_samples,
};
use std::{path::Path, sync::Mutex};

/// Width of the hidden state of OLMoE-1B-7B.
pub const DIM: usize = 2048;
/// Layers whose inputs are summarized.
pub const LAYERS: [usize; 6] = [0, 3, 6, 9, 12, 15];
const BATCH: usize = 64;
/// Expert calls kept per layer, from both halves, to train and test predictors of the active neurons (ADR 0081).
pub const SAMPLES_PER_LAYER: usize = 20_000;

#[derive(Default)]
struct Place {
    sum: [Vec<f64>; 2],
    count: [u64; 2],
    pending: Vec<f32>,
    pending_split: u8,
}
impl Place {
    fn flush(&mut self, dim: usize) -> Result<(), String> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let split = usize::from(self.pending_split);
        if self.sum[split].is_empty() {
            self.sum[split] = vec![0.; dim * dim];
        }
        gram_accumulate(dim, &self.pending, &mut self.sum[split]).map_err(|e| e.to_string())?;
        self.count[split] += (self.pending.len() / dim) as u64;
        self.pending.clear();
        Ok(())
    }
}

struct State {
    split: u8,
    places: Vec<Place>,
    samples: Vec<Sample>,
    /// Samples kept per summarized layer.
    kept: Vec<usize>,
}

pub struct Moments {
    dim: usize,
    layers: Vec<usize>,
    state: Mutex<State>,
}

impl Moments {
    /// The places of OLMoE: `LAYERS` of hidden states of width `DIM`.
    pub fn new() -> Self {
        Self::with(DIM, &LAYERS)
    }
    pub fn with(dim: usize, layers: &[usize]) -> Self {
        Self {
            dim,
            layers: layers.to_vec(),
            state: Mutex::new(State {
                split: SPLIT_FIT,
                places: (0..layers.len() * 2).map(|_| Place::default()).collect(),
                samples: Vec::new(),
                kept: vec![0; layers.len()],
            }),
        }
    }
    /// The half the inputs added from now on belong to.
    pub fn set_split(&self, split: u8) -> Result<(), String> {
        if split != SPLIT_FIT && split != SPLIT_TEST {
            return Err("a half of the inputs is the fitting or the held-out one".into());
        }
        self.state.lock().map_err(|_| "moments poisoned")?.split = split;
        Ok(())
    }
    /// Adds the rows (a whole number of hidden states) read at `site` of `layer`; a layer that is not summarized is ignored.
    pub fn add(&self, layer: usize, site: u8, rows: &[f32]) -> Result<(), String> {
        let Some(at) = self.layers.iter().position(|l| *l == layer) else {
            return Ok(());
        };
        if (site != SITE_ATTENTION && site != SITE_EXPERT_INPUT)
            || rows.is_empty()
            || !rows.len().is_multiple_of(self.dim)
        {
            return Err("inputs of a place are whole hidden states".into());
        }
        let mut state = self.state.lock().map_err(|_| "moments poisoned")?;
        let split = state.split;
        let place = &mut state.places[at * 2 + usize::from(site)];
        if place.pending_split != split {
            place.flush(self.dim)?;
            place.pending_split = split;
        }
        place.pending.extend_from_slice(rows);
        if place.pending.len() >= BATCH * self.dim {
            place.flush(self.dim)?;
        }
        Ok(())
    }
    /// Keeps the input of one expert call, with the half it belongs to and the experts the router chose for it, if the layer is summarized
    /// and has room for it.
    pub fn sample(&self, layer: usize, experts: &[usize], input: &[f32]) -> Result<(), String> {
        if !self.layers.contains(&layer) {
            return Ok(());
        }
        if input.len() != self.dim
            || experts.is_empty()
            || experts.len() > 16
            || experts.iter().any(|e| *e > 255)
        {
            return Err("a sample is one hidden state and the experts chosen for it".into());
        }
        let mut state = self.state.lock().map_err(|_| "moments poisoned")?;
        let at = self.layers.iter().position(|l| *l == layer).unwrap_or(0);
        if state.kept[at] < SAMPLES_PER_LAYER {
            state.kept[at] += 1;
            let split = state.split;
            state.samples.push(Sample {
                layer: layer as u32,
                split,
                experts: experts.iter().map(|e| *e as u8).collect(),
                input: input.to_vec(),
            });
        }
        Ok(())
    }
    /// Writes the sums to `path` and the samples to `path` followed by `.samples` (never over a file) and returns how many inputs the
    /// fitting and the held-out half hold at the place with the fewest, and how many samples were kept. Every place must hold some of
    /// both halves.
    pub fn finish(self, path: &Path) -> Result<(u64, u64, usize), String> {
        let mut state = self.state.into_inner().map_err(|_| "moments poisoned")?;
        let mut moments = Vec::new();
        let (mut fit, mut test) = (u64::MAX, u64::MAX);
        for (index, place) in state.places.iter_mut().enumerate() {
            place.flush(self.dim)?;
            fit = fit.min(place.count[0]);
            test = test.min(place.count[1]);
            for split in [SPLIT_FIT, SPLIT_TEST] {
                let count = place.count[usize::from(split)];
                if count > 0 {
                    moments.push(Moment {
                        layer: self.layers[index / 2] as u32,
                        site: (index % 2) as u8,
                        split,
                        count,
                        sum: std::mem::take(&mut place.sum[usize::from(split)]),
                    });
                }
            }
        }
        if fit == 0 || test == 0 {
            return Err("both halves of the inputs need at least one input at every place".into());
        }
        let mut samples_path = path.as_os_str().to_owned();
        samples_path.push(".samples");
        write_moments(path, self.dim, &moments).map_err(|e| e.to_string())?;
        write_samples(Path::new(&samples_path), self.dim, &state.samples)
            .map_err(|e| e.to_string())?;
        Ok((fit, test, state.samples.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_engine::{moment_index, read_moment};

    const SMALL: usize = 8;

    fn row(seed: usize) -> Vec<f32> {
        (0..SMALL)
            .map(|i| (((i * 31 + seed * 17) % 29) as f32 - 14.) / 7.)
            .collect()
    }
    fn dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("mesh-cov-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn the_places_and_the_width_of_olmoe_are_those_of_the_model() {
        assert_eq!((DIM, LAYERS.len()), (2048, 6));
        assert!(LAYERS.iter().all(|l| *l < 16) && LAYERS.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn a_place_without_inputs_of_both_halves_cannot_be_written() {
        let moments = Moments::with(SMALL, &[0, 3]);
        for layer in [0, 3] {
            for site in [SITE_ATTENTION, SITE_EXPERT_INPUT] {
                moments.set_split(SPLIT_FIT).unwrap();
                for s in 0..70 {
                    moments.add(layer, site, &row(s)).unwrap();
                }
            }
        }
        // A layer that is not summarized is ignored.
        moments.add(1, SITE_ATTENTION, &row(5)).unwrap();
        let dir = dir("none");
        let path = dir.join("none.bin");
        assert!(moments.finish(&path).is_err(), "no held-out inputs");
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_full_run_writes_every_place_and_the_sums_equal_the_outer_products_in_any_batching() {
        let moments = Moments::with(SMALL, &[0, 3]);
        for layer in [0, 3] {
            for site in [SITE_ATTENTION, SITE_EXPERT_INPUT] {
                moments.set_split(SPLIT_FIT).unwrap();
                // 70 inputs: a batch of 64 and a rest, one row at a time and three at a time.
                for s in 0..64 {
                    moments.add(layer, site, &row(s)).unwrap();
                }
                let mut three = row(64);
                three.extend(row(65));
                three.extend(row(66));
                moments.add(layer, site, &three).unwrap();
                for s in 67..70 {
                    moments.add(layer, site, &row(s)).unwrap();
                }
                moments.set_split(SPLIT_TEST).unwrap();
                moments.add(layer, site, &row(100 + layer)).unwrap();
            }
            // Samples: both halves count, only up to the room of a layer, and only of summarized layers.
            moments.set_split(SPLIT_FIT).unwrap();
            moments.sample(layer, &[1, 2, 3], &row(1)).unwrap();
            moments.set_split(SPLIT_TEST).unwrap();
            for s in 0..SAMPLES_PER_LAYER + 5 {
                moments.sample(layer, &[1, 2, 3], &row(s)).unwrap();
            }
        }
        moments.sample(1, &[1], &row(1)).unwrap();
        assert!(moments.sample(0, &[], &row(1)).is_err());
        assert!(moments.sample(0, &[256], &row(1)).is_err());
        assert!(moments.sample(0, &[1], &row(1)[..SMALL - 1]).is_err());
        let dir = dir("full");
        let path = dir.join("all.bin");
        assert_eq!(
            moments.finish(&path).unwrap(),
            (70, 1, 2 * SAMPLES_PER_LAYER)
        );
        let mut samples_path = path.as_os_str().to_owned();
        samples_path.push(".samples");
        let (sample_dim, kept) = mesh_engine::read_samples(Path::new(&samples_path)).unwrap();
        assert_eq!((sample_dim, kept.len()), (SMALL, 2 * SAMPLES_PER_LAYER));
        assert_eq!(kept[0].layer, 0);
        assert_eq!((kept[0].split, kept[1].split), (SPLIT_FIT, SPLIT_TEST));
        assert_eq!(kept[0].experts, vec![1, 2, 3]);
        assert_eq!(kept[0].input, row(1));
        assert_eq!(kept[1].input, row(0));
        assert_eq!(kept.last().unwrap().layer, 3);
        let (dim, index) = moment_index(&path).unwrap();
        assert_eq!(dim, SMALL);
        assert_eq!(index.len(), 8);
        let fit = read_moment(&path, 3, SITE_EXPERT_INPUT, SPLIT_FIT)
            .unwrap()
            .unwrap();
        assert_eq!(fit.count, 70);
        let mut expected = vec![0.; SMALL * SMALL];
        for s in 0..70 {
            let r = row(s);
            for i in 0..SMALL {
                for j in 0..SMALL {
                    expected[i * SMALL + j] += f64::from(r[i]) * f64::from(r[j]);
                }
            }
        }
        for k in 0..SMALL * SMALL {
            assert!((fit.sum[k] - expected[k]).abs() < 1e-9, "{k}");
        }
        let held = read_moment(&path, 0, SITE_ATTENTION, SPLIT_TEST)
            .unwrap()
            .unwrap();
        assert_eq!(held.count, 1);
        let r = row(100);
        assert!((held.sum[SMALL + 2] - f64::from(r[1]) * f64::from(r[2])).abs() < 1e-9);
        // A second write to the same path is refused.
        let again = Moments::with(SMALL, &[0]);
        for site in [SITE_ATTENTION, SITE_EXPERT_INPUT] {
            again.set_split(SPLIT_FIT).unwrap();
            again.add(0, site, &row(1)).unwrap();
            again.set_split(SPLIT_TEST).unwrap();
            again.add(0, site, &row(2)).unwrap();
        }
        assert!(again.finish(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bad_inputs_and_halves_are_refused() {
        let moments = Moments::with(SMALL, &[0]);
        assert!(moments.set_split(2).is_err());
        assert!(moments.add(0, SITE_ATTENTION, &[]).is_err());
        assert!(
            moments
                .add(0, SITE_ATTENTION, &vec![0.; SMALL - 1])
                .is_err()
        );
        assert!(moments.add(0, 2, &row(1)).is_err());
        // A layer that is not summarized is ignored even if its rows are malformed: nothing reads them.
        assert!(moments.add(1, SITE_ATTENTION, &[]).is_ok());
        // A value that is not a number surfaces when the batch is summed.
        moments
            .add(0, SITE_ATTENTION, &vec![f32::NAN; SMALL])
            .unwrap();
        let dir = dir("bad");
        assert!(moments.finish(&dir.join("never.bin")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
