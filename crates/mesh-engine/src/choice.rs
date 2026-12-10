//! How a ring chooses the next token: the likeliest one (greedy), or one drawn as the model's makers configure it
//! (`generation_config.json`: a temperature, the `top_k` likeliest tokens, the smallest set of them whose probability reaches
//! `top_p`), in that order, as `transformers` applies them.
//!
//! The draw of the token at position `i` of a sequence takes one number made of the choice's seed and `i`, and the token is
//! the first of the kept ones, likeliest first, at which their probabilities summed pass that number. So the token is a
//! function of the model's probabilities at that position, the seed and the position alone: a ring writes the same tokens
//! with drafts and without (a draft is taken when it is the token drawn, as under greedy choice when it is the likeliest),
//! alone or beside other conversations, and every node draws the same. A draft is then taken as often as the model gives it
//! probability, which is what drawing costs the drafts.
//!
//! The arithmetic of the draw uses only additions, multiplications and divisions of `f64` and an exponential written here
//! with them, so that it gives the same bits on every system (a library's `exp` may differ in its last bit between systems,
//! and two nodes must never draw differently).

/// The largest `top_k` a draw takes.
pub const MOST_TOP_K: u32 = 64;

/// How a sequence chooses its next token. The temperature and `top_p` are kept in ten-thousandths, whole numbers that a
/// command hands to every node exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Choice {
    /// The temperature in ten-thousandths; 0: the likeliest token.
    pub temperature: u32,
    /// The likeliest tokens drawn from, 1 to `MOST_TOP_K`; 1: the likeliest token.
    pub top_k: u32,
    /// `top_p` in ten-thousandths, 1 to 10,000.
    pub top_p: u32,
    /// The draw's seed: the token at position `i` is drawn with a number made of it and `i`.
    pub seed: u64,
}

impl Choice {
    /// The likeliest token, always.
    pub const GREEDY: Choice = Choice {
        temperature: 0,
        top_k: 1,
        top_p: 10_000,
        seed: 0,
    };

    /// A draw at `temperature` (0 to 2) from the `top_k` likeliest tokens (1 to `MOST_TOP_K`) and the fewest of them whose
    /// probability reaches `top_p` (above 0, at most 1), with `seed`; `None` if a number is out of its range. The
    /// temperature and `top_p` are rounded to ten-thousandths.
    pub fn draw(temperature: f64, top_k: u32, top_p: f64, seed: u64) -> Option<Choice> {
        let ok = (0. ..=2.).contains(&temperature)
            && (1..=MOST_TOP_K).contains(&top_k)
            && top_p > 0.
            && top_p <= 1.;
        ok.then(|| Choice {
            temperature: (temperature * 1e4).round() as u32,
            top_k,
            top_p: ((top_p * 1e4).round() as u32).max(1),
            seed,
        })
    }

    /// Whether it is the likeliest token, always (a temperature of 0, or one token to draw from).
    pub fn is_greedy(&self) -> bool {
        self.temperature == 0 || self.top_k <= 1
    }

    /// The numbers a command carries: all below 2^22, whole.
    pub fn to_numbers(&self) -> [u32; 6] {
        let mask = (1 << 22) - 1;
        [
            self.temperature,
            self.top_k,
            self.top_p,
            (self.seed & mask) as u32,
            ((self.seed >> 22) & mask) as u32,
            (self.seed >> 44) as u32,
        ]
    }

    /// The choice of `to_numbers`, or `None` if they are not one.
    pub fn from_numbers(n: [u32; 6]) -> Option<Choice> {
        let choice = Choice {
            temperature: n[0],
            top_k: n[1],
            top_p: n[2],
            seed: u64::from(n[3]) | u64::from(n[4]) << 22 | u64::from(n[5]) << 44,
        };
        let ok = choice.temperature <= 20_000
            && (1..=MOST_TOP_K).contains(&choice.top_k)
            && (1..=10_000).contains(&choice.top_p)
            && n[3..].iter().all(|&v| v < 1 << 22)
            && n[5] < 1 << 20;
        ok.then_some(choice)
    }
}

impl Default for Choice {
    fn default() -> Self {
        Choice::GREEDY
    }
}

/// The choice of one row of logits: how, and the position in its sequence of the token chosen (the positions before it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowChoice {
    pub choice: Choice,
    pub position: u64,
}

impl RowChoice {
    pub fn greedy() -> RowChoice {
        RowChoice {
            choice: Choice::GREEDY,
            position: 0,
        }
    }
}

/// A well-mixed 64-bit number of `x` (splitmix64's finalizer).
fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The number in [0, 1) with which the token at `position` is drawn under `seed`: 53 random bits.
pub fn uniform(seed: u64, position: u64) -> f64 {
    (mix(seed ^ mix(position)) >> 11) as f64 / (1_u64 << 53) as f64
}

/// e^x for x <= 0 from additions, multiplications and divisions only (the same bits on every system): x = k ln 2 + r with
/// |r| <= ln 2 / 2, e^r by its series to the 16th power (the next term is below 2^-53 of the sum), times 2^k.
pub fn exp_same_everywhere(x: f64) -> f64 {
    if x.is_nan() || x > 0. {
        return if x > 0. { f64::INFINITY } else { f64::NAN };
    }
    if x < -745. {
        return 0.;
    }
    // ln 2 split so that k * LN2_HI is exact for the k met here
    // (fdlibm's ln2_hi = 6.93147180369123816490e-01 and ln2_lo = 1.90821492927058770002e-10, by their bits)
    const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
    const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);
    let k = (x / std::f64::consts::LN_2).round();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let (mut term, mut sum) = (1.0_f64, 1.0_f64);
    for n in 1..=16 {
        term = term * r / f64::from(n);
        sum += term;
    }
    // 2^k in two steps, so that it holds below the smallest normal number too
    let k = k as i64;
    let half = k / 2;
    let power = |e: i64| f64::from_bits(((e + 1023) as u64) << 52);
    sum * power(half) * power(k - half)
}

/// The token drawn from `candidates`: (logit, token) of the likeliest tokens of a row, likeliest first and of equal logits
/// the lower token first, at least one and at least `choice.top_k` of them unless the vocabulary has fewer. Greedy: the first.
pub fn draw_token(candidates: &[(f32, u32)], row: RowChoice) -> u32 {
    let choice = row.choice;
    if choice.is_greedy() || candidates.len() < 2 {
        return candidates[0].1;
    }
    let kept = &candidates[..candidates.len().min(choice.top_k as usize)];
    let temperature = f64::from(choice.temperature) / 1e4;
    let top = f64::from(kept[0].0);
    let weights: Vec<f64> = kept
        .iter()
        .map(|&(logit, _)| exp_same_everywhere((f64::from(logit) - top) / temperature))
        .collect();
    let total: f64 = weights.iter().sum();
    // the fewest likeliest tokens whose probability reaches top_p: a token is kept when those before it hold less than top_p
    let top_p = f64::from(choice.top_p) / 1e4 * total;
    let (mut before, mut nucleus) = (0., 0);
    for &w in &weights {
        if nucleus > 0 && before >= top_p {
            break;
        }
        before += w;
        nucleus += 1;
    }
    let target = uniform(choice.seed, row.position) * before;
    let mut summed = 0.;
    for (i, &w) in weights[..nucleus].iter().enumerate() {
        summed += w;
        if summed > target {
            return kept[i].1;
        }
    }
    kept[nucleus - 1].1
}

/// Puts (logit, token) in `best`, kept likeliest first (of equal logits the lower token first) and at most `k` long.
pub fn keep_best(best: &mut Vec<(f32, u32)>, k: usize, logit: f32, token: u32) {
    let before = |a: &(f32, u32), b: &(f32, u32)| a.0 > b.0 || (a.0 == b.0 && a.1 < b.1);
    let new = (logit, token);
    if best.len() == k && !before(&new, &best[k - 1]) {
        return;
    }
    let at = best
        .iter()
        .position(|b| before(&new, b))
        .unwrap_or(best.len());
    best.insert(at, new);
    best.truncate(k);
}

/// The `k` likeliest of two lists of `keep_best`, in its order: the same list whichever comes first.
pub fn merge_best(a: &[(f32, u32)], b: &[(f32, u32)], k: usize) -> Vec<(f32, u32)> {
    let mut out = Vec::with_capacity(k);
    let (mut i, mut j) = (0, 0);
    while out.len() < k && (i < a.len() || j < b.len()) {
        let take_a = j >= b.len()
            || (i < a.len() && (a[i].0 > b[j].0 || (a[i].0 == b[j].0 && a[i].1 < b[j].1)));
        if take_a {
            out.push(a[i]);
            i += 1;
        } else {
            out.push(b[j]);
            j += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_exponential_is_close_to_the_library_one() {
        let mut x = 0.;
        while x > -740. {
            let (ours, theirs) = (exp_same_everywhere(x), x.exp());
            // a few units of the last place: what matters is that it is the same everywhere, not that it is the library's
            assert!(
                (ours - theirs).abs() <= theirs * 2e-15 + f64::MIN_POSITIVE,
                "{x}: {ours} {theirs}"
            );
            x -= 0.0137;
        }
        assert_eq!(exp_same_everywhere(0.), 1.);
        assert_eq!(exp_same_everywhere(-800.), 0.);
    }

    #[test]
    fn a_choice_goes_through_its_numbers() {
        for choice in [
            Choice::GREEDY,
            Choice::draw(1.0, 20, 0.95, u64::MAX).unwrap(),
            Choice::draw(0.6, 64, 1.0, 12_345_678_901).unwrap(),
        ] {
            let numbers = choice.to_numbers();
            assert!(numbers.iter().all(|&n| n < 1 << 22));
            assert_eq!(Choice::from_numbers(numbers), Some(choice));
        }
        assert_eq!(Choice::draw(2.5, 20, 0.95, 0), None);
        assert_eq!(Choice::draw(1.0, 0, 0.95, 0), None);
        assert_eq!(Choice::draw(1.0, 20, 0., 0), None);
        assert_eq!(Choice::from_numbers([0, 0, 1, 0, 0, 0]), None);
    }

    #[test]
    fn greedy_takes_the_likeliest_and_the_lower_of_equals() {
        let candidates = [(3.0, 9), (3.0, 4), (1.0, 2)];
        let mut best = Vec::new();
        for &(v, t) in &candidates {
            keep_best(&mut best, 2, v, t);
        }
        assert_eq!(best, vec![(3.0, 4), (3.0, 9)]);
        assert_eq!(
            draw_token(
                &best,
                RowChoice {
                    choice: Choice::GREEDY,
                    position: 7
                }
            ),
            4
        );
        // a draw from one token is that token
        let one = Choice::draw(1.0, 1, 0.95, 3).unwrap();
        assert_eq!(
            draw_token(
                &best,
                RowChoice {
                    choice: one,
                    position: 7
                }
            ),
            4
        );
    }

    #[test]
    fn merging_lists_gives_the_best_of_all_in_either_order() {
        let a = [(5.0, 1), (2.0, 3), (2.0, 8)];
        let b = [(4.0, 0), (2.0, 5), (-1.0, 6)];
        let merged = merge_best(&a, &b, 4);
        assert_eq!(merged, vec![(5.0, 1), (4.0, 0), (2.0, 3), (2.0, 5)]);
        assert_eq!(merge_best(&b, &a, 4), merged);
    }

    /// The probabilities `transformers` gives the kept tokens: softmax of logits / temperature over the top_k, then the
    /// tokens whose predecessors hold less than top_p, renormalized.
    fn reference(
        candidates: &[(f32, u32)],
        temperature: f64,
        top_k: usize,
        top_p: f64,
    ) -> Vec<(u32, f64)> {
        let kept = &candidates[..top_k.min(candidates.len())];
        let top = f64::from(kept[0].0);
        let w: Vec<f64> = kept
            .iter()
            .map(|c| ((f64::from(c.0) - top) / temperature).exp())
            .collect();
        let total: f64 = w.iter().sum();
        let (mut before, mut out) = (0., Vec::new());
        for (c, w) in kept.iter().zip(&w) {
            if !out.is_empty() && before >= top_p {
                break;
            }
            before += w / total;
            out.push((c.1, w / total));
        }
        let mass: f64 = out.iter().map(|o| o.1).sum();
        out.into_iter().map(|(t, p)| (t, p / mass)).collect()
    }

    #[test]
    fn draws_follow_the_probabilities_of_the_reference() {
        let candidates: Vec<(f32, u32)> = [
            (2.0, 10),
            (1.5, 11),
            (1.2, 12),
            (0.3, 13),
            (-0.5, 14),
            (-3.0, 15),
        ]
        .to_vec();
        for (temperature, top_k, top_p) in [
            (1.0, 20, 0.95),
            (0.6, 20, 0.95),
            (1.0, 3, 1.0),
            (1.3, 20, 0.5),
        ] {
            let choice = Choice::draw(temperature, top_k, top_p, 42).unwrap();
            let want = reference(&candidates, temperature, top_k as usize, top_p);
            let draws = 200_000;
            let mut seen = std::collections::HashMap::new();
            for position in 0..draws {
                *seen
                    .entry(draw_token(&candidates, RowChoice { choice, position }))
                    .or_insert(0_u32) += 1;
            }
            for &(token, p) in &want {
                let got = f64::from(*seen.get(&token).unwrap_or(&0)) / draws as f64;
                assert!(
                    (got - p).abs() < 4. * (p * (1. - p) / draws as f64).sqrt() + 1e-4,
                    "T {temperature} k {top_k} p {top_p}: token {token} {got} against {p}"
                );
            }
            // nothing outside the kept ones
            assert_eq!(
                seen.keys()
                    .filter(|t| !want.iter().any(|w| w.0 == **t))
                    .count(),
                0,
                "T {temperature} k {top_k} p {top_p}"
            );
        }
    }

    #[test]
    fn a_token_depends_on_the_seed_and_the_position_only() {
        let candidates = [(1.0, 1), (0.9, 2), (0.8, 3), (0.7, 4)];
        let choice = Choice::draw(1.0, 20, 0.95, 7).unwrap();
        let one: Vec<u32> = (0..64)
            .map(|position| draw_token(&candidates, RowChoice { choice, position }))
            .collect();
        let again: Vec<u32> = (0..64)
            .map(|position| draw_token(&candidates, RowChoice { choice, position }))
            .collect();
        assert_eq!(one, again);
        let other = Choice { seed: 8, ..choice };
        let differs = (0..64)
            .filter(|&position| {
                draw_token(
                    &candidates,
                    RowChoice {
                        choice: other,
                        position,
                    },
                ) != one[position as usize]
            })
            .count();
        assert!(
            differs > 20,
            "another seed draws otherwise: {differs} of 64"
        );
    }
}
