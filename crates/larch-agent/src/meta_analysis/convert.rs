//! Conversions of what papers print into the SD a meta-analysis needs. Code does every one of
//! them, so the model never computes a number: it only copies what is printed and names what it
//! is (an SE, a CI or a CV). Each conversion says where its formula comes from.

use super::{Invalid, dist::t_quantile};

fn positive(v: f64, what: &'static str) -> Result<f64, Invalid> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(Invalid::new(what))
    }
}

/// The SD from a standard error of a mean over `n` units: SE × √n (Cochrane Handbook 6.5.2.2).
pub fn sd_from_se(se: f64, n: f64) -> Result<f64, Invalid> {
    positive(se, "the SE must be positive")?;
    positive(n, "the size must be positive")?;
    Ok(se * n.sqrt())
}

/// The SD from a confidence interval of a mean over `n` units at `level` (0.95 for 95%):
/// √n × (upper - lower) / (2 t), with t the two-sided quantile on n - 1 degrees of freedom. The
/// Cochrane Handbook (6.5.2.2) gives this t form for small samples, and it tends to its
/// large-sample 3.92 as n grows. Field trials have 3 to 6 replicates, where the difference is
/// large (2 t is 6.4 for n = 3, against 3.92).
pub fn sd_from_ci(lower: f64, upper: f64, n: f64, level: f64) -> Result<f64, Invalid> {
    if !(lower.is_finite() && upper.is_finite() && upper > lower) {
        return Err(Invalid::new(
            "the interval's upper end must be above its lower end",
        ));
    }
    if n.is_nan() || n < 2.0 {
        return Err(Invalid::new("an interval of a mean needs at least 2 units"));
    }
    if !(level > 0.0 && level < 1.0) {
        return Err(Invalid::new("the interval level must be between 0 and 1"));
    }
    let t = t_quantile(1.0 - (1.0 - level) / 2.0, n - 1.0);
    Ok(n.sqrt() * (upper - lower) / (2.0 * t))
}

/// The SD from a coefficient of variation in percent and its mean: CV / 100 × |mean|.
pub fn sd_from_cv(cv_percent: f64, mean: f64) -> Result<f64, Invalid> {
    positive(cv_percent, "the CV must be positive")?;
    if !mean.is_finite() || mean == 0.0 {
        return Err(Invalid::new("the mean must be a non-zero number"));
    }
    Ok(cv_percent / 100.0 * mean.abs())
}

/// One arm of a study that printed its SD: the SD, the mean and the size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reported {
    /// The SD.
    pub sd: f64,
    /// The mean.
    pub mean: f64,
    /// The size (replicates).
    pub n: f64,
}

/// The size-weighted mean coefficient of variation (SD / mean) of the arms that printed an SD,
/// Σ n CV / Σ n, for one group (treatment or control arms, each on their own). Nakagawa et al.
/// (2023) use it to give log response ratios a sampling variance when some studies print no SD,
/// and metafor's `escalc(measure = "ROM", vtype = "AV")` computes the same weighted mean: a study
/// then gets the variance CV̄₁²/n₁ + CV̄₂²/n₂, which is what `log_response_ratio` gives for
/// SD = CV̄ × mean per arm. Such an SD is filled in, not printed, and the table must say so.
pub fn pooled_cv(arms: &[Reported]) -> Result<f64, Invalid> {
    let (mut weighted, mut total) = (0.0, 0.0);
    for a in arms {
        if !(a.sd.is_finite() && a.sd >= 0.0 && a.mean.is_finite() && a.mean != 0.0 && a.n > 0.0) {
            return Err(Invalid::new(
                "each arm needs an SD of at least 0, a non-zero mean and a size",
            ));
        }
        weighted += a.n * a.sd / a.mean.abs();
        total += a.n;
    }
    if total == 0.0 {
        return Err(Invalid::new("no arm printed an SD"));
    }
    Ok(weighted / total)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, want: f64) {
        let err = (got - want).abs() / want.abs().max(1e-12);
        assert!(err <= 1e-12, "got {got:.17}, want {want:.17}");
    }

    #[test]
    fn se_cv_and_ci_conversions() {
        close(sd_from_se(0.25, 4.0).unwrap(), 0.5);
        close(sd_from_cv(12.0, 5.0).unwrap(), 0.6);
        // A 95% CI 4.1 to 5.9 of a mean of 4 replicates: R 4.6.2, sqrt(4) * 1.8 / (2 * qt(0.975, 3)).
        close(sd_from_ci(4.1, 5.9, 4.0, 0.95).unwrap(), CI_SD);
        assert!(sd_from_ci(5.9, 4.1, 4.0, 0.95).is_err());
    }

    #[test]
    fn pooled_cv_matches_metafor_av() {
        let t = [
            Reported {
                sd: 0.61,
                mean: 5.42,
                n: 4.0,
            },
            Reported {
                sd: 1.1,
                mean: 7.9,
                n: 6.0,
            },
            Reported {
                sd: 0.3,
                mean: 3.1,
                n: 3.0,
            },
        ];
        let c = [
            Reported {
                sd: 0.55,
                mean: 4.87,
                n: 4.0,
            },
            Reported {
                sd: 0.9,
                mean: 6.6,
                n: 6.0,
            },
            Reported {
                sd: 0.4,
                mean: 2.8,
                n: 3.0,
            },
        ];
        let (cv1, cv2) = (pooled_cv(&t).unwrap(), pooled_cv(&c).unwrap());
        // metafor 5.0-1: escalc("ROM", ..., vtype = "AV")$vi for the first study (n = 4 and 4).
        close(cv1 * cv1 / 4.0 + cv2 * cv2 / 4.0, AV_VI);
        assert!(pooled_cv(&[]).is_err());
    }

    const CI_SD: f64 = 0.5656026299678713;
    const AV_VI: f64 = 0.007941592258664736;
}
