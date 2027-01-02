//! Checks of extracted values against each other and against what the paper reports. A check
//! never changes a value: it says what it found, so the model can read the page again and the
//! person can see why a value is flagged. Every check allows for rounding: a value printed as 2.1
//! stands for anything from 2.05 to 2.15.
//!
//! Two kinds: checks that are sure (a reported p value that the two arms' values cannot give)
//! send feedback to the model, and soft flags (an outlying study, arms whose SDs differ more than
//! threefold) are only shown to the person, since real data can do both.

use super::{Invalid, Printed, dist::t_two_sided};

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

/// What the p check of two arms found (`check_arms_p`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PCheck {
    /// The reported p fits the arms' values, with rounding.
    Consistent,
    /// The reported p does not fit; `computed` is the p of the arms' values as printed.
    Inconsistent {
        /// The p value the printed values give.
        computed: f64,
    },
    /// As `Inconsistent`, and the two disagree on significance at the given alpha.
    DecisionError {
        /// The p value the printed values give.
        computed: f64,
    },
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
    fn sd_ratio() {
        assert!(sd_ratio_flag(0.2, 0.7));
        assert!(!sd_ratio_flag(0.5, 0.6));
        assert!(!sd_ratio_flag(0.0, 0.6));
    }
}
