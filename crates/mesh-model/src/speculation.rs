//! Several tokens a pass (ADR 0100): the model verifies a few tokens that something else guessed, and keeps the longest prefix that it would have generated itself, plus
//! one token of its own. The text that comes out is the one greedy decoding gives, token for token: a guess that is wrong only costs the work done on it.

/// Most rows one pass may carry (the last token and its guesses): a request to an owner carries at most this many tokens.
pub const MAX_SPECULATION_ROWS: usize = 16;

/// Guesses the tokens that follow a context.
pub trait Drafter {
    /// Up to `max` tokens that may follow `context` (the prompt and what was generated, the last token included). May return fewer, or none.
    fn propose(&mut self, context: &[u32], max: usize) -> Vec<u32>;
    /// What the pass that carried the last `propose` did with its guesses: `drafted` were sent and `accepted` of them confirmed (the longest confirmed prefix). A drafter that learns from it
    /// overrides this; the default ignores it.
    fn observe(&mut self, _drafted: usize, _accepted: usize) {}
}

/// The guess by repetition: the last `n` tokens of the context, for `n` from `longest` down to `shortest`, are looked for earlier in the context, the latest occurrence first,
/// and the tokens that followed that occurrence are the guess. No model, no cost beyond a scan of the context. Good on text that repeats itself (code, quotations, lists,
/// a question answered by quoting it), poor on text that does not.
#[derive(Clone, Copy, Debug)]
pub struct RepetitionDrafter {
    pub shortest: usize,
    pub longest: usize,
}

impl Default for RepetitionDrafter {
    fn default() -> Self {
        Self {
            shortest: 1,
            longest: 4,
        }
    }
}

impl Drafter for RepetitionDrafter {
    fn propose(&mut self, context: &[u32], max: usize) -> Vec<u32> {
        let len = context.len();
        if max == 0 || self.shortest == 0 || self.shortest > self.longest {
            return Vec::new();
        }
        for n in (self.shortest..=self.longest.min(len.saturating_sub(1))).rev() {
            let suffix = &context[len - n..];
            // The latest earlier occurrence that is followed by at least one token.
            for start in (0..len - n).rev() {
                if &context[start..start + n] == suffix {
                    let from = start + n;
                    let to = (from + max).min(len);
                    if from < to {
                        return context[from..to].to_vec();
                    }
                }
            }
        }
        Vec::new()
    }
}

/// The time of a pass of `rows` rows as a straight line: `fixed_ms` for one row, `per_row_ms` for each further one (the exchange after every layer and the owners' work for a row). A row is cheap or dear
/// according to the ring: the default is the hybrid model on ordinary PCs with the exact stack of ADR 0101 (38.3 ms and 14.7 ms: a guess is dear there), a cloud ring of Linux nodes has cheaper rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowCost {
    pub fixed_ms: f64,
    pub per_row_ms: f64,
}

impl RowCost {
    pub fn new(fixed_ms: f64, per_row_ms: f64) -> Self {
        Self {
            fixed_ms,
            per_row_ms,
        }
    }
    pub fn pass_ms(&self, rows: usize) -> f64 {
        self.fixed_ms + self.per_row_ms * rows.saturating_sub(1) as f64
    }
}

impl Default for RowCost {
    fn default() -> Self {
        Self::new(38.3, 14.7)
    }
}

/// Buckets of the length of the match that a guess rests on: a long match is a copy and its guesses are right far more often than those of a one-token match.
const MATCH_BUCKETS: [(usize, usize); 7] = [
    (1, 1),
    (2, 2),
    (3, 3),
    (4, 5),
    (6, 8),
    (9, 16),
    (17, usize::MAX),
];
/// Before a bucket has been seen, the first guess is taken to be right this often, and each further one 1.5 percent less often than the one before.
const PRIOR_FIRST: [f64; 7] = [0.25, 0.40, 0.55, 0.65, 0.75, 0.85, 0.95];
const PRIOR_DECAY: f64 = 0.985;
/// The prior weighs as much as this many trials.
const PRIOR_TRIALS: f64 = 4.0;
/// A bucket that sends nothing sends one guess every this many chances, to keep learning (otherwise it could never find out that its guesses became good).
const PROBE_EVERY: usize = 16;

/// The guess by repetition with the number of guesses chosen by what a row costs and how often a guess of that kind is right (ADR 0101, PERF-185). It looks for the earlier place whose preceding
/// tokens match the end of the context the longest (the latest of the ties, up to `longest` tokens) and may send the tokens that followed it; how many of them it sends is the number that
/// maximizes the expected tokens a millisecond, `(1 + expected confirmed) / pass_ms(1 + sent)`, where the chance that guess `j` is right given that the ones before it were is learned from the passes
/// themselves (`observe`), bucket by match length, from a prior. Nothing is read from the user's text beyond the context, and a wrong guess only costs rows: the tokens generated are the greedy ones.
#[derive(Clone, Debug)]
pub struct CostAwareDrafter {
    cost: RowCost,
    longest: usize,
    wins: [[f64; MAX_SPECULATION_ROWS + 1]; MATCH_BUCKETS.len()],
    trials: [[f64; MAX_SPECULATION_ROWS + 1]; MATCH_BUCKETS.len()],
    skipped: [usize; MATCH_BUCKETS.len()],
    pending: Option<usize>,
}

impl CostAwareDrafter {
    pub fn new(cost: RowCost) -> Self {
        Self {
            cost,
            longest: 32,
            wins: [[0.0; MAX_SPECULATION_ROWS + 1]; MATCH_BUCKETS.len()],
            trials: [[0.0; MAX_SPECULATION_ROWS + 1]; MATCH_BUCKETS.len()],
            skipped: [0; MATCH_BUCKETS.len()],
            pending: None,
        }
    }

    fn bucket(n: usize) -> usize {
        MATCH_BUCKETS
            .iter()
            .position(|&(lo, hi)| (lo..=hi).contains(&n))
            .unwrap_or(0)
    }

    /// The chance that guess `j` (1-based) is right when the ones before it were, for a match of that bucket.
    fn chance(&self, bucket: usize, j: usize) -> f64 {
        let prior = PRIOR_FIRST[bucket] * PRIOR_DECAY.powi(j as i32 - 1);
        (self.wins[bucket][j] + prior * PRIOR_TRIALS) / (self.trials[bucket][j] + PRIOR_TRIALS)
    }

    /// Where the tokens that would follow begin, and how long the match before that place is: the longest match, the latest of the ties.
    fn best_match(&self, context: &[u32]) -> Option<(usize, usize)> {
        let len = context.len();
        let (mut found, mut found_n) = (0, 0);
        for start in (1..len).rev() {
            let mut n = 0;
            while n < self.longest && start > n && context[start - 1 - n] == context[len - 1 - n] {
                n += 1;
            }
            if n > found_n {
                (found, found_n) = (start, n);
                if n == self.longest {
                    break;
                }
            }
        }
        (found_n > 0).then_some((found, found_n))
    }

    /// The number of guesses (at most `available`) that gives the most tokens a millisecond; 0 when none beats a pass of one row.
    fn guesses_worth_sending(&self, bucket: usize, available: usize) -> usize {
        let mut best = (1.0 / self.cost.pass_ms(1), 0);
        let (mut expected, mut reach) = (0.0, 1.0);
        for k in 1..=available.min(MAX_SPECULATION_ROWS - 1) {
            reach *= self.chance(bucket, k);
            expected += reach;
            let rate = (1.0 + expected) / self.cost.pass_ms(1 + k);
            if rate > best.0 {
                best = (rate, k);
            }
        }
        best.1
    }
}

impl Default for CostAwareDrafter {
    fn default() -> Self {
        Self::new(RowCost::default())
    }
}

impl Drafter for CostAwareDrafter {
    fn propose(&mut self, context: &[u32], max: usize) -> Vec<u32> {
        self.pending = None;
        if max == 0 {
            return Vec::new();
        }
        let Some((start, n)) = self.best_match(context) else {
            return Vec::new();
        };
        let available = (context.len() - start).min(max);
        let bucket = Self::bucket(n);
        let mut k = self.guesses_worth_sending(bucket, available);
        if k == 0 {
            self.skipped[bucket] += 1;
            if self.skipped[bucket] >= PROBE_EVERY {
                self.skipped[bucket] = 0;
                k = 1;
            }
        }
        if k == 0 {
            return Vec::new();
        }
        self.pending = Some(bucket);
        context[start..start + k].to_vec()
    }

    fn observe(&mut self, drafted: usize, accepted: usize) {
        let Some(bucket) = self.pending.take() else {
            return;
        };
        for j in 1..=drafted.min(MAX_SPECULATION_ROWS) {
            if j <= accepted {
                self.trials[bucket][j] += 1.0;
                self.wins[bucket][j] += 1.0;
            } else {
                // The first wrong guess is a trial that lost; the ones after it were never tested.
                self.trials[bucket][j] += 1.0;
                break;
            }
        }
    }
}

/// How many of `drafts` the model confirms. `predictions[i]` is the token the model predicts after the `i`-th row of the pass (row 0 is the last token that was already
/// accepted, row `i` the draft `i - 1`), so draft `j` is confirmed when it equals `predictions[j]` and every draft before it was. The model then adds its own prediction after
/// the last confirmed row: `predictions[accepted]`.
pub fn accepted(drafts: &[u32], predictions: &[u32]) -> usize {
    drafts
        .iter()
        .zip(predictions)
        .take_while(|(draft, prediction)| draft == prediction)
        .count()
}

/// What a speculative generation did, besides the tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeculationStats {
    /// Passes of the stack after the prompt's.
    pub passes: usize,
    /// Tokens guessed and sent to be verified.
    pub drafted: usize,
    /// Of those, the ones the model confirmed.
    pub accepted: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_guess_by_repetition_follows_the_latest_longest_match_and_is_empty_without_one() {
        let mut d = RepetitionDrafter::default();
        // "a b c d | a b c" : the suffix of 3 occurred at the start, followed by d.
        assert_eq!(d.propose(&[1, 2, 3, 4, 1, 2, 3], 3), vec![4, 1, 2]);
        assert_eq!(d.propose(&[1, 2, 3, 4, 1, 2, 3], 1), vec![4]);
        // The longest suffix wins over a shorter one that matches somewhere else.
        assert_eq!(d.propose(&[9, 2, 3, 7, 5, 2, 3, 6, 8, 2, 3], 2), vec![6, 8]);
        // The latest occurrence of the same suffix wins.
        assert_eq!(d.propose(&[5, 6, 1, 5, 6, 2, 5, 6], 1), vec![2]);
        // No repetition, a context of one token, no room asked for: nothing.
        assert!(d.propose(&[1, 2, 3, 4], 3).is_empty());
        assert!(d.propose(&[7], 3).is_empty());
        assert!(d.propose(&[1, 2, 1], 0).is_empty());
        assert!(d.propose(&[], 3).is_empty());
        // A match that runs to the end of the context gives what is there, not more.
        assert_eq!(d.propose(&[8, 8, 8], 5), vec![8]);
        // The lengths are bounded and an inverted range gives nothing.
        let mut inverted = RepetitionDrafter {
            shortest: 3,
            longest: 2,
        };
        assert!(inverted.propose(&[1, 2, 1, 2], 2).is_empty());
        let mut only_long = RepetitionDrafter {
            shortest: 3,
            longest: 4,
        };
        assert!(only_long.propose(&[1, 2, 9, 1, 2], 2).is_empty());
        assert_eq!(only_long.propose(&[1, 2, 3, 9, 1, 2, 3], 2), vec![9, 1]);
    }

    /// A context whose last 25 tokens repeat its first 25 (a match of 25 tokens, followed by 125, 126, ...).
    fn long_copy() -> Vec<u32> {
        let mut ctx: Vec<u32> = (100..140).collect();
        ctx.extend(100..125);
        ctx
    }

    #[test]
    fn the_cost_aware_drafter_sends_nothing_on_a_weak_match_when_a_row_is_dear_and_a_run_on_a_long_one()
     {
        let mut d = CostAwareDrafter::new(RowCost::new(40.0, 14.0));
        // A one-token match: its guess is right 1 time in 4 and a row costs a third of a pass: not worth it.
        assert!(d.propose(&[1, 2, 3, 9, 4, 5, 3], 7).is_empty());
        // No match at all, no room asked for, a context of one token: nothing.
        assert!(d.propose(&[1, 2, 3, 4], 7).is_empty());
        assert!(d.propose(&long_copy(), 0).is_empty());
        assert!(d.propose(&[5], 3).is_empty());
        // A 25-token match: a run of the tokens that followed it (at least 3 of the 7 that fit).
        let drafts = d.propose(&long_copy(), 7);
        assert!(drafts.len() >= 3, "{drafts:?}");
        assert_eq!(drafts, (125..125 + drafts.len() as u32).collect::<Vec<_>>());
        // Rows that cost nothing: everything that fits is sent, even on a weak match.
        let mut free = CostAwareDrafter::new(RowCost::new(1.0, 0.0));
        assert_eq!(free.propose(&[1, 2, 3, 9, 4, 5, 3], 3), vec![9, 4, 5]);
    }

    #[test]
    fn the_cost_aware_drafter_learns_from_what_the_passes_confirm_and_keeps_probing() {
        let ctx = long_copy();
        let mut d = CostAwareDrafter::new(RowCost::new(40.0, 14.0));
        assert!(!d.propose(&ctx, 7).is_empty());
        // Every pass confirms nothing: guesses of this kind are worth less and less until none is sent (but for the probes).
        let mut sent = Vec::new();
        for _ in 0..200 {
            let n = d.propose(&ctx, 7).len();
            d.observe(n, 0);
            sent.push(n);
        }
        let late: usize = sent[100..].iter().sum();
        assert!(late <= 100 / PROBE_EVERY + 1, "still sending: {late}");
        // The probes find that the guesses are right again, and the drafter goes back to sending runs.
        let mut back = false;
        for _ in 0..600 {
            let n = d.propose(&ctx, 7).len();
            d.observe(n, n);
            if n >= 3 {
                back = true;
                break;
            }
        }
        assert!(back, "the drafter never recovered");
        // `observe` with nothing pending (no guess was sent) changes nothing.
        let before = d.clone().propose(&ctx, 7);
        d.observe(0, 0);
        assert_eq!(d.clone().propose(&ctx, 7), before);
    }

    #[test]
    fn the_drafts_confirmed_are_the_longest_prefix_that_equals_the_predictions() {
        assert_eq!(accepted(&[], &[5]), 0);
        assert_eq!(accepted(&[5, 6, 7], &[5, 6, 7, 8]), 3);
        assert_eq!(accepted(&[5, 6, 7], &[5, 9, 7, 8]), 1);
        assert_eq!(accepted(&[4, 6, 7], &[5, 6, 7, 8]), 0);
        // Fewer predictions than drafts never confirms what was not predicted.
        assert_eq!(accepted(&[5, 6, 7], &[5, 6]), 2);
    }
}
