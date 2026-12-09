//! The proposal board's host side (council item 8; sources design 4.1-4.4): every guess source
//! prices each of its tokens in one currency, the chance the target picks it once it picked the
//! token before, so the scheduler can weigh a host (suffix) draft against the draft model's.
//!
//! A host draft's chances come from load-wide tables: a cell per source (the request's own text or
//! its namespace's recent outputs), match length, depth and agreement with the draft model's
//! proposal (its token there, another of its candidates, none of them, or no draft this step).
//! Every step labels the step's host draft from the tokens it committed, checked or not ("free
//! labels"): each token up to the first that differs, none past what the step committed. Counts
//! decay with a half-life of [`HALF_LIFE`] labels; a cell's prior is the source's own estimate (the
//! token's share of its context's continuations), worth [`PRIOR`] labels. Each table's
//! calibration (estimate against outcome, by tenths of chance) prints with the guess counters.
//!
//! Which source proposes a row never changes the row's math, so the board changes which rows a
//! check runs, never output.

use larch_model::odds::RowOdds;

/// Where a host draft's tokens come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    /// The request's own tokens.
    Own = 0,
    /// Its namespace's recent finished outputs.
    History = 1,
}

const SOURCES: usize = 2;

/// How a host token stands against the draft model's proposal at its place (sources design 4.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Agree {
    /// The draft's own token there (a chain's guess, or a tree's first child: DFlash2 lists a
    /// row's children likeliest first).
    Top = 0,
    /// Another of the draft's candidates there (a later sibling in its tree).
    Other = 1,
    /// The draft proposed there, none of it this token.
    Absent = 2,
    /// No draft there: none ran this step, or the host left the draft's proposal before.
    Unknown = 3,
}

const AGREES: usize = 4;
/// Match lengths 2, 3, 4-7 and 8 or more tokens.
const MATCHES: usize = 4;
/// Depths 1, 2, 3-4 and 5 or more.
const DEPTHS: usize = 4;
const CELLS: usize = SOURCES * MATCHES * DEPTHS * AGREES;

/// Labels after which a count weighs half (Splash's load-wide counts; sources design 4.3).
pub(crate) const HALF_LIFE: f64 = 4096.0;
/// The labels a cell's prior is worth.
pub(crate) const PRIOR: f64 = 4.0;
/// Past this weight a label's weight and every count scale back down, so neither overflows.
const RESCALE: f64 = 1e100;

/// A host draft of one step: its tokens, where they came from, the match they continue, how each
/// stands against the draft model's proposal, and each one's share of its context's continuations.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Proposal {
    pub(crate) tokens: Vec<u32>,
    pub(crate) shares: Vec<f32>,
    pub(crate) agree: Vec<Agree>,
    pub(crate) source: Option<Source>,
    pub(crate) matched: u32,
}

impl Proposal {
    /// Sets how each token stands against a draft chain `draft`: the draft's own token while the
    /// two agree, Absent at the first difference, Unknown past it (and past the draft's end).
    pub(crate) fn against_chain(&mut self, draft: &[u32]) {
        let mut on = true;
        self.agree = (self.tokens.iter().enumerate())
            .map(|(i, &t)| match (on, draft.get(i)) {
                (true, Some(&d)) if d == t => Agree::Top,
                (true, Some(_)) => {
                    on = false;
                    Agree::Absent
                }
                _ => {
                    on = false;
                    Agree::Unknown
                }
            })
            .collect();
    }

    /// Sets how each token stands against a draft tree (`draft` and `parents`, each parent row
    /// before its row: 0 the last token's row, guess i row i + 1), walking down the tree: a child of
    /// the row reached so far that holds the token is Top as its parent's first child, else Other;
    /// none is Absent, and every token past it Unknown. Returns the rows the walk reached (row
    /// numbers, the first guess's row 1), which [`Proposal::graft`] hangs the rest under.
    pub(crate) fn against_tree(&mut self, draft: &[u32], parents: &[i32]) -> Vec<i32> {
        let (mut at, mut reached) = (Some(0i32), Vec::new());
        self.agree.clear();
        for &t in &self.tokens {
            let Some(row) = at else {
                self.agree.push(Agree::Unknown);
                continue;
            };
            let children: Vec<usize> = (0..draft.len()).filter(|&r| parents[r] == row).collect();
            at = None;
            self.agree
                .push(match children.iter().position(|&r| draft[r] == t) {
                    Some(j) => {
                        at = Some(children[j] as i32 + 1);
                        reached.push(children[j] as i32 + 1);
                        if j == 0 { Agree::Top } else { Agree::Other }
                    }
                    None if children.is_empty() => Agree::Unknown,
                    None => Agree::Absent,
                });
        }
        reached
    }

    /// Hangs this draft's tokens past the rows `reached` ([`Proposal::against_tree`]) under the
    /// last of them (row 0 for none) as new rows of the draft tree `draft`, `parents` and `odds`,
    /// up to `max` rows in all: each with its path chance (its parent's times its own of
    /// `chances`), no draft probability (NaN, so the draft's own fit never takes its label,
    /// [`larch_model::odds::Label`]) and no cap. Returns how many it hung.
    pub(crate) fn graft(
        &self,
        chances: &[f32],
        reached: &[i32],
        draft: &mut Vec<u32>,
        parents: &mut Vec<i32>,
        odds: &mut Vec<RowOdds>,
        max: usize,
    ) -> usize {
        let mut parent = reached.last().copied().unwrap_or(0);
        let mut chance = match parent {
            0 => 1.0,
            r => odds[r as usize - 1].chance,
        };
        let start = draft.len();
        for (&t, &c) in self.tokens.iter().zip(chances).skip(reached.len()) {
            if draft.len() >= max {
                break;
            }
            chance *= c.clamp(0.0, 1.0);
            draft.push(t);
            parents.push(parent);
            odds.push(RowOdds {
                chance,
                feature: f32::NAN,
                cap: 1.0,
            });
            parent = draft.len() as i32;
        }
        draft.len() - start
    }

    /// No draft model proposal this step: every token Unknown.
    pub(crate) fn alone(&mut self) {
        self.agree = vec![Agree::Unknown; self.tokens.len()];
    }
}

/// A cell's decayed counts: labels and the kept among them, each weighed by its label's weight.
#[derive(Clone, Copy, Debug, Default)]
struct Cell {
    kept: f64,
    seen: f64,
}

/// One tenth of chance's calibration: labels, their estimates' sum and how many were kept.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Tenth {
    pub(crate) n: u64,
    pub(crate) est: f64,
    pub(crate) kept: u64,
}

/// The host sources' tables and their calibration, shared by every request of the load under
/// one sampling rule.
#[derive(Clone, Debug)]
pub(crate) struct Board {
    cells: Vec<Cell>,
    /// The next label's weight: it grows 2^(1 / HALF_LIFE) a label, so a label HALF_LIFE labels
    /// older weighs half as much.
    weight: f64,
    pub(crate) calib: [[Tenth; 10]; SOURCES],
}

impl Default for Board {
    fn default() -> Board {
        Board {
            cells: vec![Cell::default(); CELLS],
            weight: 1.0,
            calib: [[Tenth::default(); 10]; SOURCES],
        }
    }
}

fn cell(source: Source, matched: u32, depth: usize, agree: Agree) -> usize {
    let m = match matched {
        0..=2 => 0,
        3 => 1,
        4..=7 => 2,
        _ => 3,
    };
    let d = match depth {
        0 | 1 => 0,
        2 => 1,
        3 | 4 => 2,
        _ => 3,
    };
    ((source as usize * MATCHES + m) * DEPTHS + d) * AGREES + agree as usize
}

impl Board {
    /// The chance the target picks token i of `p` (depth i + 1) once it picked the ones before.
    pub(crate) fn chance(&self, p: &Proposal, i: usize) -> f32 {
        let Some(source) = p.source else {
            return 0.0;
        };
        let agree = p.agree.get(i).copied().unwrap_or(Agree::Unknown);
        let c = self.cells[cell(source, p.matched, i + 1, agree)];
        let prior = f64::from(p.shares.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0));
        let w = PRIOR * self.weight;
        ((c.kept + w * prior) / (c.seen + w)) as f32
    }

    /// Every token's chance ([`Board::chance`]).
    pub(crate) fn chances(&self, p: &Proposal) -> Vec<f32> {
        (0..p.tokens.len()).map(|i| self.chance(p, i)).collect()
    }

    /// Labels `p` from the tokens its step committed: each token up to the first that differs
    /// (kept until then, that one not), none past `committed`. Returns how many it labelled.
    pub(crate) fn label(&mut self, p: &Proposal, committed: &[u32]) -> usize {
        let Some(source) = p.source else {
            return 0;
        };
        let mut n = 0;
        for (i, (&t, &c)) in p.tokens.iter().zip(committed).enumerate() {
            let kept = t == c;
            let est = f64::from(self.chance(p, i));
            let tenth = &mut self.calib[source as usize][((est * 10.0) as usize).min(9)];
            tenth.n += 1;
            tenth.est += est;
            tenth.kept += u64::from(kept);
            let agree = p.agree.get(i).copied().unwrap_or(Agree::Unknown);
            let cl = &mut self.cells[cell(source, p.matched, i + 1, agree)];
            cl.seen += self.weight;
            cl.kept += if kept { self.weight } else { 0.0 };
            self.weight *= (std::f64::consts::LN_2 / HALF_LIFE).exp();
            if self.weight > RESCALE {
                for c in &mut self.cells {
                    c.kept /= self.weight;
                    c.seen /= self.weight;
                }
                self.weight = 1.0;
            }
            n += 1;
            if !kept {
                break;
            }
        }
        n
    }

    /// The calibration line's fields: per source, its labels, mean estimate and kept rate, and the
    /// largest gap between a tenth's mean estimate and its kept rate over tenths with 32 labels or
    /// more (the design's bar is 0.02).
    pub(crate) fn line(&self) -> String {
        let name = ["own", "history"];
        (self.calib.iter().zip(name))
            .map(|(tenths, name)| {
                let n: u64 = tenths.iter().map(|t| t.n).sum();
                let est: f64 = tenths.iter().map(|t| t.est).sum();
                let kept: u64 = tenths.iter().map(|t| t.kept).sum();
                let gap = (tenths.iter().filter(|t| t.n >= 32))
                    .map(|t| (t.est / t.n as f64 - t.kept as f64 / t.n as f64).abs())
                    .fold(0.0, f64::max);
                let per = |x: f64| if n == 0 { 0.0 } else { x / n as f64 };
                format!(
                    "{name}:{n}:{:.3}:{:.3}:{gap:.3}",
                    per(est),
                    per(kept as f64)
                )
            })
            .collect::<Vec<_>>()
            .join(";")
    }
}

/// The tokens a check of the first `k` of `chances` emits on average: 1 + c_0 + c_0 c_1 + ...
pub(crate) fn path_tokens(chances: &[f32], k: usize) -> f64 {
    let mut p = 1.0f64;
    1.0 + (chances[..k.min(chances.len())].iter())
        .map(|&c| {
            p *= f64::from(c.clamp(0.0, 1.0));
            p
        })
        .sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host(tokens: &[u32], shares: &[f32]) -> Proposal {
        let mut p = Proposal {
            tokens: tokens.to_vec(),
            shares: shares.to_vec(),
            source: Some(Source::Own),
            matched: 3,
            ..Proposal::default()
        };
        p.alone();
        p
    }

    /// With no labels a token's chance is its share; labels pull its cell to their rate, the
    /// prior worth PRIOR of them.
    #[test]
    fn a_cell_starts_at_the_share_and_learns_its_rate() {
        let mut b = Board::default();
        let p = host(&[5, 6], &[0.5, 0.5]);
        assert_eq!(b.chances(&p), [0.5, 0.5]);
        for _ in 0..1000 {
            b.label(&p, &[5, 6]);
        }
        assert!(b.chance(&p, 0) > 0.99 && b.chance(&p, 1) > 0.99, "{b:?}");
        let other = host(&[5, 6], &[0.5, 0.5]);
        let mut deep = other.clone();
        deep.matched = 8;
        assert_eq!(
            b.chance(&deep, 0),
            0.5,
            "another match length is another cell"
        );
        // Old labels fade: 20,000 misses (about five half-lives) bury the 1,000 kept.
        for _ in 0..20_000 {
            b.label(&p, &[9]);
        }
        assert!(b.chance(&p, 0) < 0.01, "{}", b.chance(&p, 0));
        // A miss labels nothing past it: that cell only fades toward its prior.
        assert!(b.chance(&p, 1) > 0.9, "{}", b.chance(&p, 1));
    }

    /// Labels go up to the first difference and stop at what the step committed.
    #[test]
    fn free_labels_stop_at_the_first_miss_and_the_commit() {
        let mut b = Board::default();
        let p = host(&[1, 2, 3, 4], &[0.5; 4]);
        assert_eq!(b.label(&p, &[1, 2, 9, 4]), 3);
        assert_eq!(b.label(&p, &[1, 2]), 2);
        assert_eq!(b.label(&p, &[]), 0);
        let kept: u64 = b.calib[0].iter().map(|t| t.kept).sum();
        let n: u64 = b.calib[0].iter().map(|t| t.n).sum();
        assert_eq!((n, kept), (5, 4));
        let none = Proposal::default();
        assert_eq!(b.label(&none, &[1]), 0);
    }

    /// A count HALF_LIFE labels old weighs half a new one: one kept label, then HALF_LIFE - 1
    /// misses of weights 2^(i / HALF_LIFE), and the prior (share 0) at the last weight, 2.
    #[test]
    fn counts_decay_by_half_life() {
        let mut b = Board::default();
        let p = host(&[1], &[0.0]);
        b.label(&p, &[1]);
        let n = HALF_LIFE as usize;
        for _ in 1..n {
            b.label(&p, &[2]);
        }
        let misses: f64 = (1..n).map(|i| (i as f64 / HALF_LIFE).exp2()).sum();
        let want = 1.0 / (1.0 + misses + PRIOR * 2.0);
        let c = f64::from(b.chance(&p, 0));
        assert!((c - want).abs() < 1e-3 * want, "{c} {want}");
    }

    #[test]
    fn agreement_with_a_chain() {
        let mut p = host(&[1, 2, 3, 4], &[0.5; 4]);
        p.against_chain(&[1, 2, 7]);
        use Agree::*;
        assert_eq!(p.agree, [Top, Top, Absent, Unknown]);
        p.against_chain(&[1]);
        assert_eq!(p.agree, [Top, Unknown, Unknown, Unknown]);
    }

    /// The walk follows the token down the tree: first children are Top, later ones Other.
    #[test]
    fn agreement_with_a_tree() {
        // Rows 1-5: 1 and 4 under the last token, 2 and 3 under row 1, 5 under row 4.
        let (draft, parents) = ([10, 11, 12, 20, 21], [0, 1, 1, 0, 4]);
        use Agree::*;
        let mut p = host(&[20, 21, 9], &[0.5; 3]);
        assert_eq!(p.against_tree(&draft, &parents), [4, 5]);
        assert_eq!(p.agree, [Other, Top, Unknown]);
        let mut p = host(&[10, 12, 5, 6], &[0.5; 4]);
        assert_eq!(p.against_tree(&draft, &parents), [1, 3]);
        assert_eq!(p.agree, [Top, Other, Unknown, Unknown]);
        let mut p = host(&[10, 9, 5], &[0.5; 3]);
        assert_eq!(p.against_tree(&draft, &parents), [1]);
        assert_eq!(p.agree, [Top, Absent, Unknown]);
    }

    /// The host's rows past the walk hang under its last reached row at their path chances.
    #[test]
    fn a_host_draft_grafts_onto_the_tree() {
        let odds = |c: f32| RowOdds {
            chance: c,
            feature: 0.0,
            cap: 1.0,
        };
        let (mut draft, mut parents) = (vec![10, 11, 20], vec![0, 1, 0]);
        let mut o = vec![odds(0.8), odds(0.4), odds(0.1)];
        let mut p = host(&[10, 12, 13, 14], &[0.5; 4]);
        let reached = p.against_tree(&draft, &parents);
        assert_eq!(reached, [1]);
        let hung = p.graft(
            &[0.9, 0.5, 0.5, 0.5],
            &reached,
            &mut draft,
            &mut parents,
            &mut o,
            5,
        );
        assert_eq!(hung, 2, "5 rows at most");
        assert_eq!(
            (draft, parents),
            (vec![10, 11, 20, 12, 13], vec![0, 1, 0, 1, 4])
        );
        assert_eq!(o[3].chance, 0.4);
        assert_eq!(o[4].chance, 0.2);
        assert!(o[3].feature.is_nan() && o[4].cap == 1.0);
        let (mut draft, mut parents, mut o) = (vec![], vec![], vec![]);
        let hung = p.graft(&[0.5; 4], &[], &mut draft, &mut parents, &mut o, 9);
        assert_eq!((hung, parents), (4, vec![0, 1, 2, 3]));
    }

    #[test]
    fn path_tokens_multiply_along_the_path() {
        assert_eq!(path_tokens(&[0.5, 0.5, 1.0], 3), 1.0 + 0.5 + 0.25 + 0.25);
        assert_eq!(path_tokens(&[0.5], 3), 1.5);
        assert_eq!(path_tokens(&[], 0), 1.0);
    }

    /// The line reports each source's labels, mean estimate, kept rate and worst tenth's gap.
    #[test]
    fn the_calibration_line() {
        let mut b = Board::default();
        for i in 0..64 {
            b.label(&host(&[1], &[0.55]), &[if i % 2 == 0 { 1 } else { 2 }]);
        }
        let line = b.line();
        assert!(line.starts_with("own:64:"), "{line}");
        assert!(line.ends_with(";history:0:0.000:0.000:0.000"), "{line}");
    }
}
