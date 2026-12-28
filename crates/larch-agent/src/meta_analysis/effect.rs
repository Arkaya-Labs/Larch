//! Effect sizes from two arms, the way R's metafor `escalc` computes them with its defaults, so a
//! pooled result from Larch can be checked against metafor on the same table. The treatment arm
//! comes first and the control arm second, as in `escalc` (group 1 minus or over group 2).

use super::{Invalid, dist::ln_gamma};

/// One study's effect on the analysis scale (`yi`) and its sampling variance (`vi`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Effect {
    /// The effect: a log odds ratio, a log risk ratio, a mean difference, Hedges' g or a log
    /// response ratio.
    pub yi: f64,
    /// Its sampling variance.
    pub vi: f64,
}

/// The event counts of two arms, treatment first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Counts {
    /// Events in the treatment arm.
    pub events1: f64,
    /// Size of the treatment arm.
    pub n1: f64,
    /// Events in the control arm.
    pub events2: f64,
    /// Size of the control arm.
    pub n2: f64,
}

/// The means, SDs and sizes of two arms, treatment first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arms {
    /// Mean of the treatment arm.
    pub m1: f64,
    /// SD of the treatment arm.
    pub sd1: f64,
    /// Size of the treatment arm (for a field trial, its replicates).
    pub n1: f64,
    /// Mean of the control arm.
    pub m2: f64,
    /// SD of the control arm.
    pub sd2: f64,
    /// Size of the control arm.
    pub n2: f64,
}

/// The 2×2 cells of `c`, with 1/2 added to all four when one is zero: `escalc`'s defaults
/// (`add = 1/2`, `to = "only0"`, `drop00 = FALSE`), so a study with no events in either arm
/// still gets an effect, as in metafor.
fn cells(c: &Counts) -> Result<[f64; 4], Invalid> {
    let all = [c.events1, c.n1, c.events2, c.n2];
    if all.iter().any(|v| !v.is_finite()) {
        return Err(Invalid::new("a count is not a number"));
    }
    if c.n1 <= 0.0 || c.n2 <= 0.0 {
        return Err(Invalid::new("an arm has no participants"));
    }
    if c.events1 < 0.0 || c.events2 < 0.0 || c.events1 > c.n1 || c.events2 > c.n2 {
        return Err(Invalid::new("events must be between 0 and the arm's size"));
    }
    let mut cells = [c.events1, c.n1 - c.events1, c.events2, c.n2 - c.events2];
    if cells.contains(&0.0) {
        cells.iter_mut().for_each(|v| *v += 0.5);
    }
    Ok(cells)
}

/// The log odds ratio of `c` (`escalc(measure = "OR")`).
pub fn log_odds_ratio(c: &Counts) -> Result<Effect, Invalid> {
    let [a, b, cc, d] = cells(c)?;
    Ok(Effect {
        yi: (a * d / (b * cc)).ln(),
        vi: 1.0 / a + 1.0 / b + 1.0 / cc + 1.0 / d,
    })
}

/// The log risk ratio of `c` (`escalc(measure = "RR")`).
pub fn log_risk_ratio(c: &Counts) -> Result<Effect, Invalid> {
    let [a, b, cc, d] = cells(c)?;
    let (n1, n2) = (a + b, cc + d);
    Ok(Effect {
        yi: ((a / n1) / (cc / n2)).ln(),
        vi: 1.0 / a - 1.0 / n1 + 1.0 / cc - 1.0 / n2,
    })
}

/// Rejects arms that no mean-based effect can use.
fn arms(a: &Arms) -> Result<(), Invalid> {
    if [a.m1, a.sd1, a.n1, a.m2, a.sd2, a.n2]
        .iter()
        .any(|v| !v.is_finite())
    {
        return Err(Invalid::new("a mean, SD or size is not a number"));
    }
    if a.sd1 < 0.0 || a.sd2 < 0.0 {
        return Err(Invalid::new("an SD is negative"));
    }
    if a.n1 < 1.0 || a.n2 < 1.0 {
        return Err(Invalid::new("an arm has no participants"));
    }
    Ok(())
}

/// The raw mean difference m1 - m2 (`escalc(measure = "MD")`, variance sd1²/n1 + sd2²/n2).
pub fn mean_difference(a: &Arms) -> Result<Effect, Invalid> {
    arms(a)?;
    Ok(Effect {
        yi: a.m1 - a.m2,
        vi: a.sd1 * a.sd1 / a.n1 + a.sd2 * a.sd2 / a.n2,
    })
}

/// Hedges' g, the bias-corrected standardized mean difference (`escalc(measure = "SMD")`): the
/// difference over the pooled SD, times the exact correction factor, with the large-sample
/// variance 1/n1 + 1/n2 + g²/(2(n1 + n2)).
pub fn hedges_g(a: &Arms) -> Result<Effect, Invalid> {
    arms(a)?;
    let m = a.n1 + a.n2 - 2.0;
    if m < 2.0 {
        return Err(Invalid::new(
            "Hedges' g needs at least 4 participants in all",
        ));
    }
    let pooled = (((a.n1 - 1.0) * a.sd1 * a.sd1 + (a.n2 - 1.0) * a.sd2 * a.sd2) / m).sqrt();
    if pooled <= 0.0 {
        return Err(Invalid::new("both SDs are zero"));
    }
    let correction = (ln_gamma(m / 2.0) - (m / 2.0).sqrt().ln() - ln_gamma((m - 1.0) / 2.0)).exp();
    let g = correction * (a.m1 - a.m2) / pooled;
    Ok(Effect {
        yi: g,
        vi: 1.0 / a.n1 + 1.0 / a.n2 + g * g / (2.0 * (a.n1 + a.n2)),
    })
}

/// The log response ratio ln(m1 / m2), the usual effect in crop and ecology meta-analyses, as
/// `escalc(measure = "ROM")` computes it by default: with the small-sample bias correction of
/// Lajeunesse (2015, equation 8), + (sd1²/(n1 m1²) - sd2²/(n2 m2²)) / 2, and the variance
/// sd1²/(n1 m1²) + sd2²/(n2 m2²). Both means must be positive, as yields and masses are.
pub fn log_response_ratio(a: &Arms) -> Result<Effect, Invalid> {
    arms(a)?;
    if a.m1 <= 0.0 || a.m2 <= 0.0 {
        return Err(Invalid::new("a response ratio needs two positive means"));
    }
    let (r1, r2) = (
        a.sd1 * a.sd1 / (a.n1 * a.m1 * a.m1),
        a.sd2 * a.sd2 / (a.n2 * a.m2 * a.m2),
    );
    Ok(Effect {
        yi: (a.m1 / a.m2).ln() + (r1 - r2) / 2.0,
        vi: r1 + r2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, want: f64) {
        let err = (got - want).abs() / want.abs().max(1e-12);
        assert!(err <= 1e-12, "got {got:.17}, want {want:.17}");
    }

    // Reference values: metafor 5.0-1 on R 4.6.2, `escalc` with its defaults (ROM bias-corrected).
    #[test]
    fn binary_effects_match_metafor() {
        let c = Counts {
            events1: 12.0,
            n1: 50.0,
            events2: 20.0,
            n2: 48.0,
        };
        let or = log_odds_ratio(&c).unwrap();
        close(or.yi, OR_YI);
        close(or.vi, OR_VI);
        let rr = log_risk_ratio(&c).unwrap();
        close(rr.yi, RR_YI);
        close(rr.vi, RR_VI);
        // A zero cell gets 1/2 added to all four cells.
        let z = log_odds_ratio(&Counts {
            events1: 0.0,
            n1: 30.0,
            events2: 4.0,
            n2: 31.0,
        })
        .unwrap();
        close(z.yi, OR0_YI);
        close(z.vi, OR0_VI);
    }

    #[test]
    fn mean_effects_match_metafor() {
        let a = Arms {
            m1: 5.42,
            sd1: 0.61,
            n1: 4.0,
            m2: 4.87,
            sd2: 0.55,
            n2: 4.0,
        };
        let md = mean_difference(&a).unwrap();
        close(md.yi, MD_YI);
        close(md.vi, MD_VI);
        let g = hedges_g(&a).unwrap();
        close(g.yi, SMD_YI);
        close(g.vi, SMD_VI);
        let rom = log_response_ratio(&a).unwrap();
        close(rom.yi, ROM_YI);
        close(rom.vi, ROM_VI);
    }

    #[test]
    fn rejects_impossible_inputs() {
        assert!(
            log_odds_ratio(&Counts {
                events1: 51.0,
                n1: 50.0,
                events2: 1.0,
                n2: 9.0
            })
            .is_err()
        );
        let a = Arms {
            m1: -1.0,
            sd1: 1.0,
            n1: 4.0,
            m2: 2.0,
            sd2: 1.0,
            n2: 4.0,
        };
        assert!(log_response_ratio(&a).is_err());
        assert!(
            hedges_g(&Arms {
                n1: 1.0,
                n2: 2.0,
                ..a
            })
            .is_err()
        );
    }

    const OR_YI: f64 = -0.8162072733171728;
    const OR_VI: f64 = 0.19536340852130324;
    const RR_YI: f64 = -0.551647618286246;
    const RR_VI: f64 = 0.0925;
    const OR0_YI: f64 = -2.3007652562770597;
    const OR0_VI: f64 = 2.29137274383176;
    const MD_YI: f64 = 0.5499999999999998;
    const MD_VI: f64 = 0.16865000000000002;
    const SMD_YI: f64 = 0.8225980723546765;
    const SMD_VI: f64 = 0.5422917242901019;
    const ROM_YI: f64 = 0.1069908798997237;
    const ROM_VI: f64 = 0.0063553120928356065;
}
