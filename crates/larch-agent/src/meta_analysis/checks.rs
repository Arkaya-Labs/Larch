//! Checks of extracted values against each other and against what the paper reports. A check
//! never changes a value: it says what it found, so the model can read the page again and the
//! person can see why a value is flagged. Every check allows for rounding: a value printed as 2.1
//! stands for anything from 2.05 to 2.15.
//!
//! Two kinds: checks that are sure (counts that cannot be, a reported p value that the reported
//! statistic cannot give, LSD letters that contradict the LSD) send feedback to the model, and
//! soft flags (an outlying study, arms whose SDs differ more than threefold) are only shown to the
//! person, since real data can do both.

use super::{
    Invalid, Printed,
    dist::{chi2_upper, f_upper, normal_cdf, t_two_sided},
    effect::Counts,
};

/// A test statistic as printed, with its degrees of freedom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Statistic {
    /// t on `df` degrees of freedom.
    T {
        /// The t value.
        t: Printed,
        /// Degrees of freedom.
        df: f64,
    },
    /// F on `df1` and `df2` degrees of freedom.
    F {
        /// The F value.
        f: Printed,
        /// Numerator degrees of freedom.
        df1: f64,
        /// Denominator degrees of freedom.
        df2: f64,
    },
    /// Chi-square on `df` degrees of freedom.
    Chi2 {
        /// The chi-square value.
        x: Printed,
        /// Degrees of freedom.
        df: f64,
    },
    /// A z statistic.
    Z {
        /// The z value.
        z: Printed,
    },
}

/// A p value as reported: "p = .031", "p < .05" or "p > .05".
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ReportedP {
    /// "p = value".
    Equals(Printed),
    /// "p < bound".
    Below(f64),
    /// "p > bound".
    Above(f64),
}

/// What a p check found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PCheck {
    /// The reported p fits the reported statistic, with rounding.
    Consistent,
    /// The reported p does not fit; `computed` is the p of the statistic as printed.
    Inconsistent {
        /// The p value the printed statistic gives.
        computed: f64,
    },
    /// As `Inconsistent`, and the two disagree on significance at the given alpha.
    DecisionError {
        /// The p value the printed statistic gives.
        computed: f64,
    },
}

impl Statistic {
    /// The two-sided p value at a statistic's absolute value `s` (for F and chi-square, the upper
    /// tail).
    fn p_at(&self, s: f64) -> f64 {
        match *self {
            Statistic::T { df, .. } => t_two_sided(s, df),
            Statistic::F { df1, df2, .. } => f_upper(s, df1, df2),
            Statistic::Chi2 { df, .. } => chi2_upper(s, df),
            Statistic::Z { .. } => 2.0 * normal_cdf(-s),
        }
    }

    fn printed(&self) -> Printed {
        match *self {
            Statistic::T { t, .. } => t,
            Statistic::F { f, .. } => f,
            Statistic::Chi2 { x, .. } => x,
            Statistic::Z { z } => z,
        }
    }

    /// The p of the statistic as printed, and the smallest and largest p its rounding allows.
    fn p_range(&self) -> (f64, f64, f64) {
        let printed = self.printed();
        let (lo, hi) = printed.bounds();
        // p falls as |s| grows; the bounds of |s| are the bounds of s folded at zero.
        let (abs_lo, abs_hi) = if lo <= 0.0 && hi >= 0.0 {
            (0.0, lo.abs().max(hi.abs()))
        } else {
            (lo.abs().min(hi.abs()), lo.abs().max(hi.abs()))
        };
        (
            self.p_at(printed.value.abs()),
            self.p_at(abs_hi),
            self.p_at(abs_lo),
        )
    }
}

/// Whether `reported` fits `stat`, as statcheck does it: the statistic and the p are both read as
/// ranges their printed digits allow, and they fit when the ranges meet. `alpha` (usually 0.05)
/// decides whether a misfit also changes the result's significance.
pub fn check_p(stat: &Statistic, reported: ReportedP, alpha: f64) -> PCheck {
    let (computed, p_min, p_max) = stat.p_range();
    let fits = match reported {
        ReportedP::Equals(p) => {
            let (lo, hi) = p.bounds();
            // "p = .000" is how some papers print p < .0005.
            hi >= p_min && lo <= p_max
        }
        ReportedP::Below(bound) => p_min < bound,
        ReportedP::Above(bound) => p_max > bound,
    };
    if fits {
        return PCheck::Consistent;
    }
    let reported_significant = match reported {
        ReportedP::Equals(p) => p.value <= alpha,
        ReportedP::Below(bound) => bound <= alpha,
        ReportedP::Above(bound) => bound < alpha,
    };
    if reported_significant != (computed <= alpha) {
        PCheck::DecisionError { computed }
    } else {
        PCheck::Inconsistent { computed }
    }
}

/// An arm's spread as printed, under the name the paper's own words give it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Spread {
    /// A standard deviation.
    Sd(Printed),
    /// A standard error of the mean.
    Se(Printed),
}

/// An arm's mean and spread as printed, and its size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrintedArm {
    /// The mean as printed.
    pub mean: Printed,
    /// The spread as printed.
    pub spread: Spread,
    /// The arm's size: replicates in a field trial.
    pub n: f64,
}

impl PrintedArm {
    /// The SD as (lowest, printed, highest) that its rounding allows.
    fn sd_bounds(&self) -> (f64, f64, f64) {
        let (printed, scale) = match self.spread {
            Spread::Sd(p) => (p, 1.0),
            Spread::Se(p) => (p, self.n.sqrt()),
        };
        let (lo, hi) = printed.bounds();
        (lo.max(0.0) * scale, printed.value * scale, hi * scale)
    }
}

/// Which two-sample t test a paper used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TTest {
    /// Welch's test, with unequal variances.
    Welch,
    /// Student's test, with a pooled variance: a one-way ANOVA on two treatments.
    Student,
    /// Not said: the value fits if either test can give it.
    Either,
}

/// Whether two arms' extracted means and spreads can give the p value the paper reports for
/// their two-sample t test, at any values their rounding allows. This is the check that catches
/// an SE read as an SD, or a mean from another row: the t from the extracted values then misses
/// the paper's own p by far. Swapped arms give the same two-sided p, so this check cannot see
/// them. The computed p in a failure is Welch's, unless the paper used Student's test.
pub fn check_arms_p(
    a: &PrintedArm,
    b: &PrintedArm,
    test: TTest,
    reported: ReportedP,
    alpha: f64,
) -> Result<PCheck, Invalid> {
    if a.n < 2.0 || b.n < 2.0 {
        return Err(Invalid::new("a t test needs at least 2 units per arm"));
    }
    let (s1_lo, s1, s1_hi) = a.sd_bounds();
    let (s2_lo, s2, s2_hi) = b.sd_bounds();
    let t_of = |pooled: bool, diff: f64, s1: f64, s2: f64| -> Option<(f64, f64)> {
        let (v1, v2) = (s1 * s1 / a.n, s2 * s2 / b.n);
        let (se, df) = if pooled {
            let df = a.n + b.n - 2.0;
            let sp2 = ((a.n - 1.0) * s1 * s1 + (b.n - 1.0) * s2 * s2) / df;
            ((sp2 * (1.0 / a.n + 1.0 / b.n)).sqrt(), df)
        } else {
            (
                (v1 + v2).sqrt(),
                (v1 + v2).powi(2) / (v1 * v1 / (a.n - 1.0) + v2 * v2 / (b.n - 1.0)),
            )
        };
        (se > 0.0).then(|| (diff.abs() / se, df))
    };
    // |t| is largest with the means as far apart and the SDs as small as rounding allows, and
    // smallest the other way.
    let (a_lo, a_hi) = a.mean.bounds();
    let (b_lo, b_hi) = b.mean.bounds();
    let gap = (a.mean.value - b.mean.value).abs();
    let gap_far = (a_hi - b_lo).abs().max((b_hi - a_lo).abs());
    let gap_near = (gap - (a_hi - a_lo) / 2.0 - (b_hi - b_lo) / 2.0).max(0.0);
    let one = |pooled: bool| -> Option<(bool, f64)> {
        let (t, df) = t_of(pooled, gap, s1, s2)?;
        let p_min = t_of(pooled, gap_far, s1_lo, s2_lo).map_or(0.0, |(t, df)| t_two_sided(t, df));
        let p_max = t_of(pooled, gap_near, s1_hi, s2_hi).map_or(1.0, |(t, df)| t_two_sided(t, df));
        let fits = match reported {
            ReportedP::Equals(p) => {
                let (lo, hi) = p.bounds();
                hi >= p_min && lo <= p_max
            }
            ReportedP::Below(bound) => p_min < bound,
            ReportedP::Above(bound) => p_max > bound,
        };
        Some((fits, t_two_sided(t, df)))
    };
    let tried: Vec<(bool, f64)> = match test {
        TTest::Welch => vec![one(false)],
        TTest::Student => vec![one(true)],
        TTest::Either => vec![one(false), one(true)],
    }
    .into_iter()
    .collect::<Option<_>>()
    .ok_or_else(|| Invalid::new("both SDs are zero"))?;
    if tried.iter().any(|&(fits, _)| fits) {
        return Ok(PCheck::Consistent);
    }
    let reported_significant = match reported {
        ReportedP::Equals(p) => p.value <= alpha,
        ReportedP::Below(bound) => bound <= alpha,
        ReportedP::Above(bound) => bound < alpha,
    };
    let computed = tried[0].1;
    Ok(
        if tried
            .iter()
            .all(|&(_, p)| reported_significant != (p <= alpha))
        {
            PCheck::DecisionError { computed }
        } else {
            PCheck::Inconsistent { computed }
        },
    )
}

/// What is wrong with a study's counts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CountProblem {
    /// A count is not a whole number.
    NotWhole,
    /// An arm has more events than participants, or fewer than zero.
    EventsOutOfRange,
    /// The arms do not add up to the total the paper gives.
    ArmsDoNotAddUp {
        /// The sum of the arm sizes.
        sum: f64,
        /// The total the paper gives.
        total: f64,
    },
}

/// The problems with `c`, given the study's total when the paper prints one. Empty when none.
pub fn check_counts(c: &Counts, total: Option<f64>) -> Vec<CountProblem> {
    let mut problems = Vec::new();
    let all = [c.events1, c.n1, c.events2, c.n2];
    if all.iter().chain(total.iter()).any(|v| v.fract() != 0.0) {
        problems.push(CountProblem::NotWhole);
    }
    if c.events1 < 0.0 || c.events2 < 0.0 || c.events1 > c.n1 || c.events2 > c.n2 {
        problems.push(CountProblem::EventsOutOfRange);
    }
    if let Some(total) = total
        && c.n1 + c.n2 != total
    {
        problems.push(CountProblem::ArmsDoNotAddUp {
            sum: c.n1 + c.n2,
            total,
        });
    }
    problems
}

/// A treatment mean as printed with its mean-separation letters ("12.3 a", "10.9 bc").
#[derive(Clone, Debug, PartialEq)]
pub struct Lettered {
    /// The mean as printed.
    pub mean: Printed,
    /// Its letters, such as "bc"; superscript letters count as plain ones.
    pub letters: String,
}

/// The letters of `s` as plain lowercase ASCII, so "ᵃᵇ", "AB" and "a b" all read as "ab".
fn letter_set(s: &str) -> Vec<char> {
    const SUPERSCRIPT: [(char, char); 24] = [
        ('ᵃ', 'a'),
        ('ᵇ', 'b'),
        ('ᶜ', 'c'),
        ('ᵈ', 'd'),
        ('ᵉ', 'e'),
        ('ᶠ', 'f'),
        ('ᵍ', 'g'),
        ('ʰ', 'h'),
        ('ⁱ', 'i'),
        ('ʲ', 'j'),
        ('ᵏ', 'k'),
        ('ˡ', 'l'),
        ('ᵐ', 'm'),
        ('ⁿ', 'n'),
        ('ᵒ', 'o'),
        ('ᵖ', 'p'),
        ('ʳ', 'r'),
        ('ˢ', 's'),
        ('ᵗ', 't'),
        ('ᵘ', 'u'),
        ('ᵛ', 'v'),
        ('ʷ', 'w'),
        ('ˣ', 'x'),
        ('ʸ', 'y'),
    ];
    let mut set: Vec<char> = s
        .chars()
        .filter_map(|c| {
            SUPERSCRIPT
                .iter()
                .find(|(sup, _)| *sup == c)
                .map(|(_, plain)| *plain)
                .or_else(|| c.is_ascii_alphabetic().then(|| c.to_ascii_lowercase()))
        })
        .collect();
    set.sort_unstable();
    set.dedup();
    set
}

/// The pairs of means (by index) whose letters contradict the printed LSD: two means further
/// apart than the LSD that share a letter, or two means closer than the LSD that share none. Call
/// it only when the paper says the letters come from this LSD; letters from Tukey's or Duncan's
/// test follow other limits. Rounding of the means and the LSD counts in the means' favour, so a
/// pair is listed only when no rounding can explain it.
pub fn check_lsd_letters(means: &[Lettered], lsd: Printed) -> Vec<(usize, usize)> {
    let (lsd_lo, lsd_hi) = lsd.bounds();
    let sets: Vec<Vec<char>> = means.iter().map(|m| letter_set(&m.letters)).collect();
    let mut wrong = Vec::new();
    for i in 0..means.len() {
        for j in i + 1..means.len() {
            let (a_lo, a_hi) = means[i].mean.bounds();
            let (b_lo, b_hi) = means[j].mean.bounds();
            let gap_max = (a_hi - b_lo).abs().max((b_hi - a_lo).abs());
            let gap_min = (a_lo.max(b_lo) - a_hi.min(b_hi)).max(0.0);
            let share = sets[i].iter().any(|c| sets[j].contains(c));
            if (share && gap_min > lsd_hi) || (!share && gap_max < lsd_lo) {
                wrong.push((i, j));
            }
        }
    }
    wrong
}

/// A study whose standardized deleted residual is beyond this does not fit with the others: the
/// two-sided 1% point of the normal. In the 28 Dec planted-error test on 22 published
/// meta-analyses it flagged 2.5% of clean studies of means and 0.5% of studies of events.
pub const OUTLIER_Z: f64 = 2.58;

/// Arms whose SDs differ more than this many times are flagged for a person (5.1% of clean
/// studies in the same test), since an SE read as an SD often shows up this way, but real arms
/// can differ too.
pub const SD_RATIO: f64 = 3.0;

/// Whether two arms' SDs differ more than `SD_RATIO` times. A soft flag, never feedback.
pub fn sd_ratio_flag(sd1: f64, sd2: f64) -> bool {
    let (lo, hi) = if sd1 < sd2 { (sd1, sd2) } else { (sd2, sd1) };
    lo > 0.0 && hi / lo > SD_RATIO
}

#[cfg(test)]
mod tests {
    use super::*;

    fn printed(s: &str) -> Printed {
        Printed::parse(s).unwrap()
    }

    #[test]
    fn p_checks_follow_statcheck() {
        // t(18) = 2.1 gives p = 0.0501 (R 4.6.2: 2 * pt(-2.1, 18)).
        let t = Statistic::T {
            t: printed("2.10"),
            df: 18.0,
        };
        assert_eq!(
            check_p(&t, ReportedP::Equals(printed(".05")), 0.05),
            PCheck::Consistent
        );
        // Reported as below .05: rounding lets t reach 2.105, p = 0.0497, so it still fits.
        assert_eq!(
            check_p(&t, ReportedP::Below(0.05), 0.05),
            PCheck::Consistent
        );
        // t(18) = 3.0 gives p = 0.0077: "p = .02" does not fit, but both are below .05.
        let t3 = Statistic::T {
            t: printed("3.00"),
            df: 18.0,
        };
        assert!(matches!(
            check_p(&t3, ReportedP::Equals(printed(".02")), 0.05),
            PCheck::Inconsistent { .. }
        ));
        // F(2, 9) = 1.2 gives p = 0.35; "p < .05" is a decision error.
        let f = Statistic::F {
            f: printed("1.20"),
            df1: 2.0,
            df2: 9.0,
        };
        assert!(matches!(
            check_p(&f, ReportedP::Below(0.05), 0.05),
            PCheck::DecisionError { .. }
        ));
        // chi2(1) = 3.84 sits on .05: "p = .05" fits.
        let c = Statistic::Chi2 {
            x: printed("3.84"),
            df: 1.0,
        };
        assert_eq!(
            check_p(&c, ReportedP::Equals(printed(".05")), 0.05),
            PCheck::Consistent
        );
    }

    #[test]
    fn arms_p_catches_an_se_read_as_an_sd() {
        // Means 5.42 and 4.87 with SDs 0.61 and 0.55 over 4 replicates: Welch p = 0.229 (R 4.6.2).
        // A paper reporting p = .23 fits.
        let a = PrintedArm {
            mean: printed("5.42"),
            spread: Spread::Sd(printed("0.61")),
            n: 4.0,
        };
        let b = PrintedArm {
            mean: printed("4.87"),
            spread: Spread::Sd(printed("0.55")),
            n: 4.0,
        };
        let p23 = ReportedP::Equals(printed("0.23"));
        assert_eq!(
            check_arms_p(&a, &b, TTest::Welch, p23, 0.05).unwrap(),
            PCheck::Consistent
        );
        // The paper printed SEs (0.305, 0.275). Named as SEs they fit; taken as SDs they give
        // p = 0.037, a decision error against the paper's p = .23.
        let (a_se, b_se) = (
            PrintedArm {
                spread: Spread::Se(printed("0.305")),
                ..a
            },
            PrintedArm {
                spread: Spread::Se(printed("0.275")),
                ..b
            },
        );
        assert_eq!(
            check_arms_p(&a_se, &b_se, TTest::Either, p23, 0.05).unwrap(),
            PCheck::Consistent
        );
        let (a_bad, b_bad) = (
            PrintedArm {
                spread: Spread::Sd(printed("0.305")),
                ..a
            },
            PrintedArm {
                spread: Spread::Sd(printed("0.275")),
                ..b
            },
        );
        assert!(matches!(
            check_arms_p(&a_bad, &b_bad, TTest::Either, p23, 0.05).unwrap(),
            PCheck::DecisionError { .. }
        ));
    }

    #[test]
    fn arms_p_accepts_either_test_when_the_paper_does_not_say() {
        // Unequal arms: 10.0 (SD 1.0, n 3) against 12.0 (SD 3.0, n 12). R 4.6.2: Student's
        // p = 0.2864, Welch's p = 0.0809. A paper printing p = .29 used Student's test.
        let a = PrintedArm {
            mean: printed("10.0"),
            spread: Spread::Sd(printed("1.0")),
            n: 3.0,
        };
        let b = PrintedArm {
            mean: printed("12.0"),
            spread: Spread::Sd(printed("3.0")),
            n: 12.0,
        };
        let p29 = ReportedP::Equals(printed("0.29"));
        assert!(matches!(
            check_arms_p(&a, &b, TTest::Welch, p29, 0.05).unwrap(),
            PCheck::Inconsistent { .. }
        ));
        assert_eq!(
            check_arms_p(&a, &b, TTest::Student, p29, 0.05).unwrap(),
            PCheck::Consistent
        );
        assert_eq!(
            check_arms_p(&a, &b, TTest::Either, p29, 0.05).unwrap(),
            PCheck::Consistent
        );
    }

    #[test]
    fn counts_that_cannot_be() {
        let c = Counts {
            events1: 12.0,
            n1: 50.0,
            events2: 20.0,
            n2: 48.0,
        };
        assert!(check_counts(&c, Some(98.0)).is_empty());
        assert_eq!(
            check_counts(&c, Some(100.0)),
            vec![CountProblem::ArmsDoNotAddUp {
                sum: 98.0,
                total: 100.0
            }]
        );
        let over = Counts { events1: 52.0, ..c };
        assert_eq!(
            check_counts(&over, None),
            vec![CountProblem::EventsOutOfRange]
        );
        let half = Counts { events1: 12.5, ..c };
        assert_eq!(check_counts(&half, None), vec![CountProblem::NotWhole]);
    }

    #[test]
    fn lsd_letters() {
        let m = |v: &str, l: &str| Lettered {
            mean: printed(v),
            letters: l.into(),
        };
        // LSD 0.8: 6.1 and 4.9 differ by 1.2 and must not share a letter; 6.1 and 5.8 must share one.
        let good = [m("6.1", "a"), m("5.8", "ab"), m("4.9", "b")];
        // 5.8 and 4.9 share "b" though 0.9 apart, but rounding allows a gap of 0.8 and an LSD of
        // 0.85, so nothing is listed.
        assert!(check_lsd_letters(&good, printed("0.8")).is_empty());
        let bad = [m("6.1", "a"), m("4.9", "a"), m("5.9", "ᵇ")];
        // 6.1 and 4.9 share "a" though 1.2 apart; 6.1 and 5.9 share nothing though 0.2 apart.
        assert_eq!(
            check_lsd_letters(&bad, printed("0.8")),
            vec![(0, 1), (0, 2)]
        );
    }

    #[test]
    fn sd_ratio() {
        assert!(sd_ratio_flag(0.2, 0.7));
        assert!(!sd_ratio_flag(0.5, 0.6));
        assert!(!sd_ratio_flag(0.0, 0.6));
    }
}
