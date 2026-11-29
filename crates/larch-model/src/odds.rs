//! The odds that a target keeps a draft tree's rows, and their online refit: a port of Splash's
//! `VerifyBudget` (Apache-2.0, runtime/model/VerifyBudget.{hpp,cpp}).
//!
//! A row's own chance, that the target selects its token where it kept the row's parent, is
//! sigmoid(slope logit(q) + intercept\[position\]) for its draft probability q at its proposal
//! position (its depth less one), at most its cap (what its earlier siblings left of 1). A row's
//! chance is its own times its parent's. Labels of checked rows refit slope and intercepts by
//! damped Newton steps under a prior worth about twenty labels per parameter.

/// The proposal positions with their own intercept; deeper rows share the last.
pub const POSITIONS: usize = 7;

/// Refit every this many observed checks (Splash's kRefitCycles).
const REFIT_ROUNDS: u64 = 64;
/// The labels kept, the latest (kLabels).
const LABELS: usize = 4096;
/// The prior's precision on the slope and on each intercept (kSlopePrecision,
/// kInterceptPrecision): a label tells the slope about its logit squared, some 2.5, times what it
/// tells its intercept.
const SLOPE_PRECISION: f64 = 50.0;
const INTERCEPT_PRECISION: f64 = 4.0;
/// Newton steps a refit takes at most.
const ITERATIONS: usize = 16;

/// The acceptance model: a row's own chance is sigmoid(slope logit(q) + intercepts\[position\]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Acceptance {
    pub slope: f32,
    pub intercepts: [f32; POSITIONS],
}

impl Acceptance {
    /// Splash's fit of its measured targets' logged checks (kPrior; slopes 0.65-0.71 on the
    /// hybrid MoE and Flash targets), within 0.016 of the rate a 16-row tree's rows are kept at.
    pub const PRIOR: Acceptance = Acceptance {
        slope: 0.7,
        intercepts: [0.0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45],
    };

    /// The chance the target keeps a row of draft probability `q` at proposal `position`, given
    /// its parent, before its cap.
    pub fn own(&self, q: f32, position: usize) -> f32 {
        let z = self.slope * logit(q) + self.intercepts[position.min(POSITIONS - 1)];
        1.0 / (1.0 + (-z).exp())
    }

    fn params(&self) -> [f64; 1 + POSITIONS] {
        let mut p = [f64::from(self.slope); 1 + POSITIONS];
        for (p, &b) in p[1..].iter_mut().zip(&self.intercepts) {
            *p = f64::from(b);
        }
        p
    }

    fn of(p: &[f64; 1 + POSITIONS]) -> Acceptance {
        let mut a = Acceptance {
            slope: p[0] as f32,
            intercepts: [0.0; POSITIONS],
        };
        for (b, &p) in a.intercepts.iter_mut().zip(&p[1..]) {
            *b = p as f32;
        }
        a
    }
}

/// logit(q), q clamped to [1e-6, 1 - 1e-6].
pub fn logit(q: f32) -> f32 {
    let q = q.clamp(1.0e-6, 1.0 - 1.0e-6);
    (q / (1.0 - q)).ln()
}

/// What a tree's row holds of the model: its chance of being kept (its own times its parent's,
/// never above its parent's), its draft probability's logit and its cap.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RowOdds {
    pub chance: f32,
    pub feature: f32,
    pub cap: f32,
}

/// A checked row whose parent the target kept: its proposal position, its draft probability's
/// logit, whether the target selected its token there, and its cap, at which the model's chance
/// stops (where the cap bounds it, the label tells the fit nothing).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Label {
    pub position: usize,
    pub feature: f32,
    pub accepted: bool,
    pub cap: f32,
}

impl Label {
    fn valid(&self) -> bool {
        self.position < POSITIONS && self.feature.is_finite() && (0.0..=1.0).contains(&self.cap)
    }

    /// Whether the cap bounds its chance at logit z: then the chance is the cap's.
    fn capped(&self, z: f64) -> bool {
        self.cap < 1.0 && z > f64::from(logit(self.cap))
    }
}

/// The greedy checks' model, refit from their latest labels every [`REFIT_ROUNDS`] checks.
#[derive(Clone, Debug)]
pub struct Odds {
    pub model: Acceptance,
    labels: Vec<Label>,
    next: usize,
    rounds: u64,
}

impl Default for Odds {
    fn default() -> Odds {
        Odds {
            model: Acceptance::PRIOR,
            labels: Vec::new(),
            next: 0,
            rounds: 0,
        }
    }
}

impl Odds {
    /// A check's labels, of which it keeps the valid ones; every [`REFIT_ROUNDS`]th check refits.
    pub fn observe(&mut self, labels: impl IntoIterator<Item = Label>) {
        for l in labels.into_iter().filter(Label::valid) {
            if self.labels.len() < LABELS {
                self.labels.push(l);
            } else {
                self.labels[self.next] = l;
                self.next = (self.next + 1) % LABELS;
            }
        }
        self.rounds += 1;
        if self.rounds.is_multiple_of(REFIT_ROUNDS) && !self.labels.is_empty() {
            self.model = fit(&self.labels, &self.model);
        }
    }
}

/// The negative log posterior of `theta` (slope, then intercepts), up to a constant.
fn objective(labels: &[Label], theta: &[f64; 1 + POSITIONS], prior: &[f64; 1 + POSITIONS]) -> f64 {
    let mut v = 0.0;
    for l in labels {
        let z = theta[0] * f64::from(l.feature) + theta[1 + l.position];
        if l.capped(z) {
            let cap = f64::from(l.cap).clamp(1.0e-6, 1.0 - 1.0e-6);
            v -= if l.accepted { cap.ln() } else { (-cap).ln_1p() };
            continue;
        }
        // log(1 + e^-margin), stably.
        let m = if l.accepted { z } else { -z };
        v += match m > 0.0 {
            true => (-m).exp().ln_1p(),
            false => -m + m.exp().ln_1p(),
        };
    }
    for i in 0..=POSITIONS {
        v += 0.5 * precision(i) * (theta[i] - prior[i]).powi(2);
    }
    v
}

fn precision(i: usize) -> f64 {
    if i == 0 {
        SLOPE_PRECISION
    } else {
        INTERCEPT_PRECISION
    }
}

/// x with h x = g, h positive definite, by Gaussian elimination with partial pivoting.
#[allow(clippy::needless_range_loop)]
fn solve(
    mut h: [[f64; 1 + POSITIONS]; 1 + POSITIONS],
    mut g: [f64; 1 + POSITIONS],
) -> [f64; 1 + POSITIONS] {
    const N: usize = 1 + POSITIONS;
    for c in 0..N {
        let pivot = (c..N)
            .max_by(|&a, &b| h[a][c].abs().total_cmp(&h[b][c].abs()))
            .unwrap_or(c);
        h.swap(c, pivot);
        g.swap(c, pivot);
        for r in c + 1..N {
            let f = h[r][c] / h[c][c];
            for k in c..N {
                h[r][k] -= f * h[c][k];
            }
            g[r] -= f * g[c];
        }
    }
    let mut x = [0.0; N];
    for r in (0..N).rev() {
        let s: f64 = (r + 1..N).map(|k| h[r][k] * x[k]).sum();
        x[r] = (g[r] - s) / h[r][r];
    }
    x
}

/// The maximum a posteriori model of `labels` under [`Acceptance::PRIOR`], by damped Newton steps
/// from `start` (Splash's VerifyBudget::fit). Invalid labels are skipped.
pub fn fit(labels: &[Label], start: &Acceptance) -> Acceptance {
    let labels: Vec<Label> = labels.iter().copied().filter(Label::valid).collect();
    let prior = Acceptance::PRIOR.params();
    let mut theta = start.params();
    let mut current = objective(&labels, &theta, &prior);
    for _ in 0..ITERATIONS {
        let mut g = [0.0; 1 + POSITIONS];
        let mut h = [[0.0; 1 + POSITIONS]; 1 + POSITIONS];
        for l in &labels {
            let (b, x) = (1 + l.position, f64::from(l.feature));
            let z = theta[0] * x + theta[b];
            if l.capped(z) {
                continue;
            }
            let p = 1.0 / (1.0 + (-z).exp());
            let (res, w) = (p - f64::from(u8::from(l.accepted)), p * (1.0 - p));
            g[0] += res * x;
            g[b] += res;
            h[0][0] += w * x * x;
            h[0][b] += w * x;
            h[b][0] += w * x;
            h[b][b] += w;
        }
        for i in 0..=POSITIONS {
            g[i] += precision(i) * (theta[i] - prior[i]);
            h[i][i] += precision(i);
        }
        let step = solve(h, g);
        // Damped: the Newton step, halved until the objective does not grow.
        let (mut scale, mut moved) = (1.0, None);
        for _ in 0..30 {
            let next: [f64; 1 + POSITIONS] = std::array::from_fn(|i| theta[i] - scale * step[i]);
            let v = objective(&labels, &next, &prior);
            if v <= current {
                moved = Some((next, v));
                break;
            }
            scale *= 0.5;
        }
        let Some((next, v)) = moved else {
            break;
        };
        let largest = (0..=POSITIONS)
            .map(|i| (next[i] - theta[i]).abs())
            .fold(0.0, f64::max);
        (theta, current) = (next, v);
        if largest < 1.0e-9 {
            break;
        }
    }
    Acceptance::of(&theta)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No labels: the prior. Many labels drawn from a known model: the fit lands near it.
    #[test]
    fn the_fit_recovers_a_known_model() {
        let prior = Acceptance::PRIOR;
        assert_eq!(fit(&[], &prior), prior);
        let truth = Acceptance {
            slope: 1.1,
            intercepts: [0.6, 0.2, -0.3, -0.5, -1.0, -1.2, 0.1],
        };
        // A fixed xorshift, so the draw is the same every run.
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut u = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let labels: Vec<Label> = (0..40_000)
            .map(|i| {
                let q = (0.02 + 0.96 * u()) as f32;
                let position = i % POSITIONS;
                let accepted = u() < f64::from(truth.own(q, position));
                Label {
                    position,
                    feature: logit(q),
                    accepted,
                    cap: 1.0,
                }
            })
            .collect();
        let got = fit(&labels, &prior);
        assert!((got.slope - truth.slope).abs() < 0.05, "{got:?}");
        for (g, t) in got.intercepts.iter().zip(&truth.intercepts) {
            assert!((g - t).abs() < 0.1, "{got:?}");
        }
    }

    /// Capped labels tell the fit nothing where the cap binds; invalid labels are dropped; the
    /// model refits only every 64th check.
    #[test]
    fn odds_refit_every_64_checks() {
        let label = |accepted| Label {
            position: 0,
            feature: 3.0,
            accepted,
            cap: 1.0,
        };
        let mut o = Odds::default();
        for _ in 0..63 {
            o.observe([
                label(false),
                Label {
                    position: POSITIONS,
                    ..label(true)
                },
            ]);
        }
        assert_eq!(o.model, Acceptance::PRIOR);
        assert_eq!(o.labels.len(), 63);
        o.observe([label(false)]);
        assert!(
            o.model.intercepts[0] < Acceptance::PRIOR.intercepts[0],
            "{:?}",
            o.model
        );
        // At logit 3 the prior's chance (~0.89) is past a cap of 0.1: no pull either way.
        let capped = vec![
            Label {
                cap: 0.1,
                ..label(false)
            };
            500
        ];
        assert_eq!(fit(&capped, &Acceptance::PRIOR), Acceptance::PRIOR);
    }
}
