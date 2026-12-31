//! Random-effects pooling as R's metafor `rma` does it: the between-study variance τ² by
//! DerSimonian-Laird or by REML (Fisher scoring, as in `rma.uni`), the Wald or Knapp-Hartung
//! (Hartung-Knapp-Sidik-Jonkman) test and interval, Q, I² and H², and each study's standardized
//! deleted residual (metafor's `rstudent`), the leave-one-out outlier measure.

use super::{
    Invalid,
    dist::{chi2_upper, normal_cdf, normal_quantile, t_quantile, t_two_sided},
    effect::Effect,
};

/// How τ², the variance of the true effects between studies, is estimated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tau2 {
    /// DerSimonian-Laird, the method of moments (`method = "DL"`).
    DerSimonianLaird,
    /// Restricted maximum likelihood (`method = "REML"`, metafor's default).
    Reml,
}

/// How the test and interval of the pooled effect are made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Test {
    /// A z test and a normal interval (`test = "z"`).
    Wald,
    /// Knapp-Hartung: the variance scaled by the weighted residual spread, and a t test on k - 1
    /// degrees of freedom (`test = "knha"`), which keeps its coverage with few studies.
    KnappHartung,
}

/// A pooled random-effects result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pooled {
    /// Number of studies.
    pub k: usize,
    /// The pooled effect.
    pub estimate: f64,
    /// Its standard error.
    pub se: f64,
    /// The lower end of its interval.
    pub ci_lower: f64,
    /// The upper end of its interval.
    pub ci_upper: f64,
    /// The z or t statistic.
    pub statistic: f64,
    /// Its two-sided p value.
    pub p: f64,
    /// The between-study variance τ².
    pub tau2: f64,
    /// I², the share (in %) of the total variance that is between studies.
    pub i2: f64,
    /// H², the total variance over the typical within-study variance.
    pub h2: f64,
    /// Cochran's Q from the inverse-variance (fixed) weights.
    pub q: f64,
    /// The p value of Q on k - 1 degrees of freedom.
    pub q_p: f64,
    /// The lower end of the prediction interval at the same level: where the true effect of a
    /// new study (for a field trial, a new site or year) is expected to fall, estimate ± crit ×
    /// √(SE² + τ²), as metafor's `predict` gives it.
    pub pi_lower: f64,
    /// The upper end of the prediction interval.
    pub pi_upper: f64,
}

/// REML stops when τ² moves no more than this in a Fisher scoring step (metafor's default
/// `threshold`).
const REML_THRESHOLD: f64 = 1e-5;
/// REML gives up after this many steps (metafor's default `maxiter`).
const REML_MAX_STEPS: usize = 100;
/// How much higher the likelihood at τ² = 0 must be than at the REML end point before τ² is set
/// to zero (metafor's default `tol`, the fourth root of machine epsilon).
const REML_LL0_TOL: f64 = 1.220_703_125e-4;

fn validate(studies: &[Effect]) -> Result<(), Invalid> {
    if studies.is_empty() {
        return Err(Invalid::new("no studies to pool"));
    }
    if studies
        .iter()
        .any(|s| !s.yi.is_finite() || !s.vi.is_finite() || s.vi <= 0.0)
    {
        return Err(Invalid::new(
            "an effect or its variance is not a positive number",
        ));
    }
    Ok(())
}

/// The inverse-variance weighted mean of `studies` with τ² added to each variance, and the sum
/// of those weights.
fn weighted_mean(studies: &[Effect], tau2: f64) -> (f64, f64) {
    let (sw, swy) = studies.iter().fold((0.0, 0.0), |(sw, swy), s| {
        let w = 1.0 / (s.vi + tau2);
        (sw + w, swy + w * s.yi)
    });
    (swy / sw, sw)
}

/// τ² by DerSimonian-Laird.
fn tau2_dl(studies: &[Effect]) -> f64 {
    let k = studies.len() as f64;
    let (mean, sw) = weighted_mean(studies, 0.0);
    let sw2: f64 = studies.iter().map(|s| 1.0 / (s.vi * s.vi)).sum();
    let q: f64 = studies.iter().map(|s| (s.yi - mean).powi(2) / s.vi).sum();
    ((q - (k - 1.0)) / (sw - sw2 / sw)).max(0.0)
}

/// τ² by the Hedges estimator: the unweighted variance of the effects less their mean sampling
/// variance, at least zero. metafor starts REML here.
fn tau2_he(studies: &[Effect]) -> f64 {
    let k = studies.len() as f64;
    let mean = studies.iter().map(|s| s.yi).sum::<f64>() / k;
    let rss: f64 = studies.iter().map(|s| (s.yi - mean).powi(2)).sum();
    let trace_pv = (1.0 - 1.0 / k) * studies.iter().map(|s| s.vi).sum::<f64>();
    ((rss - trace_pv) / (k - 1.0)).max(0.0)
}

/// The restricted log-likelihood of an intercept-only model at `tau2`.
fn reml_log_likelihood(studies: &[Effect], tau2: f64) -> f64 {
    let k = studies.len() as f64;
    let (mean, sw) = weighted_mean(studies, tau2);
    let (log_v, rss) = studies.iter().fold((0.0, 0.0), |(lv, rss), s| {
        let v = s.vi + tau2;
        (lv + v.ln(), rss + (s.yi - mean).powi(2) / v)
    });
    -0.5 * (k - 1.0) * (2.0 * std::f64::consts::PI).ln() - 0.5 * log_v - 0.5 * sw.ln() - 0.5 * rss
}

/// τ² by REML the way `rma.uni` finds it with its default controls, so the answer is the one R
/// gives: Fisher scoring from the Hedges value, with step halving that keeps τ² at or above zero,
/// until a step moves τ² by no more than 1e-5; then τ² = 0 if the likelihood there is clearly
/// higher. For an intercept-only model the scoring step is (Σw²(y - μ)² - tr P) / tr(P²), with
/// w = 1/(v + τ²) and P = W - w wᵀ/Σw.
fn tau2_reml(studies: &[Effect]) -> Result<f64, Invalid> {
    let mut tau2 = tau2_he(studies);
    let mut converged = false;
    for _ in 0..REML_MAX_STEPS {
        let (mean, sw) = weighted_mean(studies, tau2);
        let (mut sw2, mut sw3, mut swr2) = (0.0, 0.0, 0.0);
        for s in studies {
            let w = 1.0 / (s.vi + tau2);
            sw2 += w * w;
            sw3 += w * w * w;
            swr2 += (w * (s.yi - mean)).powi(2);
        }
        let trace_p = sw - sw2 / sw;
        let trace_pp = sw2 - 2.0 * sw3 / sw + (sw2 / sw).powi(2);
        let mut step = (swr2 - trace_p) / trace_pp;
        if !step.is_finite() {
            step = 0.0;
        }
        // Halving ends: a negative step shrinks until τ² + step is no longer below zero, at the
        // latest when it underflows to -0.
        while tau2 + step < 0.0 {
            step /= 2.0;
        }
        let old = tau2;
        tau2 += step;
        if (tau2 - old).abs() <= REML_THRESHOLD {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(Invalid::new("REML did not converge"));
    }
    if tau2 > REML_THRESHOLD
        && reml_log_likelihood(studies, 0.0) - reml_log_likelihood(studies, tau2) > REML_LL0_TOL
    {
        tau2 = 0.0;
    }
    Ok(tau2)
}

/// The between-study variance of `studies` by `method`.
pub fn tau2(studies: &[Effect], method: Tau2) -> Result<f64, Invalid> {
    validate(studies)?;
    if studies.len() == 1 {
        return Ok(0.0);
    }
    match method {
        Tau2::DerSimonianLaird => Ok(tau2_dl(studies)),
        Tau2::Reml => tau2_reml(studies),
    }
}

/// Pools `studies` under a random-effects model, with an interval at `level` (0.95 for 95%).
/// Knapp-Hartung needs at least two studies.
pub fn random_effects(
    studies: &[Effect],
    method: Tau2,
    test: Test,
    level: f64,
) -> Result<Pooled, Invalid> {
    validate(studies)?;
    if !(level > 0.0 && level < 1.0) {
        return Err(Invalid::new("the interval level must be between 0 and 1"));
    }
    let k = studies.len();
    if test == Test::KnappHartung && k < 2 {
        return Err(Invalid::new("Knapp-Hartung needs at least two studies"));
    }
    let tau2 = tau2(studies, method)?;
    let (estimate, sw) = weighted_mean(studies, tau2);
    let mut se = (1.0 / sw).sqrt();
    let alpha = 1.0 - level;
    let (statistic, p, crit) = match test {
        Test::Wald => {
            let z = estimate / se;
            (
                z,
                2.0 * normal_cdf(-z.abs()),
                normal_quantile(1.0 - alpha / 2.0),
            )
        }
        Test::KnappHartung => {
            let df = (k - 1) as f64;
            let spread: f64 = studies
                .iter()
                .map(|s| (s.yi - estimate).powi(2) / (s.vi + tau2))
                .sum();
            se *= (spread / df).sqrt();
            let t = estimate / se;
            (t, t_two_sided(t, df), t_quantile(1.0 - alpha / 2.0, df))
        }
    };
    // Q and the typical within-study variance come from the fixed (inverse-variance) weights.
    let (fixed, w_sum) = weighted_mean(studies, 0.0);
    let w2_sum: f64 = studies.iter().map(|s| 1.0 / (s.vi * s.vi)).sum();
    let q: f64 = studies.iter().map(|s| (s.yi - fixed).powi(2) / s.vi).sum();
    let typical = (k as f64 - 1.0) * w_sum / (w_sum * w_sum - w2_sum);
    let (i2, h2, q_p) = if k > 1 {
        (
            100.0 * tau2 / (tau2 + typical),
            (tau2 + typical) / typical,
            chi2_upper(q, k as f64 - 1.0),
        )
    } else {
        (0.0, 1.0, 1.0)
    };
    Ok(Pooled {
        k,
        estimate,
        se,
        ci_lower: estimate - crit * se,
        ci_upper: estimate + crit * se,
        statistic,
        p,
        tau2,
        i2,
        h2,
        q,
        q_p,
        pi_lower: estimate - crit * (se * se + tau2).sqrt(),
        pi_upper: estimate + crit * (se * se + tau2).sqrt(),
    })
}

/// The pooled effect's test and interval made robust to studies that are not independent, such
/// as several rows of one paper sharing a control, a site or a year.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clustered {
    /// Number of clusters (papers).
    pub clusters: usize,
    /// The cluster-robust standard error.
    pub se: f64,
    /// The lower end of its interval.
    pub ci_lower: f64,
    /// The upper end of its interval.
    pub ci_upper: f64,
    /// The t statistic.
    pub statistic: f64,
    /// Its two-sided p value.
    pub p: f64,
    /// The degrees of freedom of the t test: clusters - 1.
    pub df: f64,
}

/// The cluster-robust (sandwich) standard error of `fit`'s pooled effect, with `cluster[i]`
/// naming the cluster of `studies[i]`, the way metafor's `robust(fit, cluster)` does it by
/// default (`adjust = TRUE`, `clubSandwich = FALSE`): with w = 1/(v + τ²) and e = y - estimate,
/// SE² = m/(m - 1) × Σ_clusters (Σ w e)² / (Σ w)², and a t test on m - 1 degrees of freedom, for
/// m clusters. The estimate stays `fit`'s. Needs at least two clusters.
pub fn clustered(
    studies: &[Effect],
    cluster: &[usize],
    fit: &Pooled,
    level: f64,
) -> Result<Clustered, Invalid> {
    validate(studies)?;
    if cluster.len() != studies.len() {
        return Err(Invalid::new("each study needs its cluster"));
    }
    let mut sums: std::collections::BTreeMap<usize, f64> = std::collections::BTreeMap::new();
    let mut sw = 0.0;
    for (s, c) in studies.iter().zip(cluster) {
        let w = 1.0 / (s.vi + fit.tau2);
        sw += w;
        *sums.entry(*c).or_default() += w * (s.yi - fit.estimate);
    }
    let m = sums.len();
    if m < 2 {
        return Err(Invalid::new(
            "a clustered interval needs at least two clusters",
        ));
    }
    let df = (m - 1) as f64;
    let meat: f64 = sums.values().map(|v| v * v).sum();
    let se = (meat / (sw * sw) * m as f64 / df).sqrt();
    let crit = t_quantile(1.0 - (1.0 - level) / 2.0, df);
    let t = fit.estimate / se;
    Ok(Clustered {
        clusters: m,
        se,
        ci_lower: fit.estimate - crit * se,
        ci_upper: fit.estimate + crit * se,
        statistic: t,
        p: t_two_sided(t, df),
        df,
    })
}

/// Each study's standardized deleted residual: its distance from the pooled effect of the other
/// studies, over sqrt(v + τ² + SE²) of that leave-one-out fit (metafor's `rstudent` with
/// `test = "z"`). Values beyond about ±2.58 mark a study that does not fit with the rest. `None`
/// for a study whose leave-one-out REML fit does not converge, where `rstudent` gives `NA`.
/// Needs at least three studies, so each fit without one study still has two.
pub fn deleted_residuals(studies: &[Effect], method: Tau2) -> Result<Vec<Option<f64>>, Invalid> {
    validate(studies)?;
    if studies.len() < 3 {
        return Err(Invalid::new("leave-one-out needs at least three studies"));
    }
    Ok((0..studies.len())
        .map(|i| {
            let rest: Vec<Effect> = studies
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, s)| *s)
                .collect();
            // The rest are valid, so the only way this fit fails is REML not converging.
            let fit = random_effects(&rest, method, Test::Wald, 0.95).ok()?;
            let s = studies[i];
            Some((s.yi - fit.estimate) / (s.vi + fit.tau2 + fit.se * fit.se).sqrt())
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn studies() -> Vec<Effect> {
        STUDIES.iter().map(|&(yi, vi)| Effect { yi, vi }).collect()
    }

    fn close(got: f64, want: f64, rel: f64) {
        let err = (got - want).abs() / want.abs().max(1e-12);
        assert!(err <= rel, "got {got:.17}, want {want:.17}");
    }

    // Reference values for STUDIES: metafor 5.0-1 on R 4.6.2 with its default controls,
    // rma(yi, vi, method = ..., test = ...), and rstudent(...)$z.
    #[test]
    fn dl_wald_matches_metafor() {
        let p = random_effects(&studies(), Tau2::DerSimonianLaird, Test::Wald, 0.95).unwrap();
        let [est, se, lo, hi, z, pv, tau2, i2, h2, q, qp] = DL_Z;
        close(p.estimate, est, 1e-12);
        close(p.se, se, 1e-12);
        close(p.ci_lower, lo, 1e-12);
        close(p.ci_upper, hi, 1e-12);
        close(p.statistic, z, 1e-12);
        close(p.p, pv, 1e-10);
        close(p.tau2, tau2, 1e-12);
        close(p.i2, i2, 1e-12);
        close(p.h2, h2, 1e-12);
        close(p.q, q, 1e-12);
        close(p.q_p, qp, 1e-10);
    }

    #[test]
    fn reml_knapp_hartung_matches_metafor() {
        let p = random_effects(&studies(), Tau2::Reml, Test::KnappHartung, 0.95).unwrap();
        let [est, se, lo, hi, t, pv, tau2, i2, h2, q, qp] = REML_KNHA;
        close(p.estimate, est, 1e-12);
        close(p.se, se, 1e-12);
        close(p.ci_lower, lo, 1e-12);
        close(p.ci_upper, hi, 1e-12);
        close(p.statistic, t, 1e-12);
        close(p.p, pv, 1e-12);
        close(p.tau2, tau2, 1e-12);
        close(p.i2, i2, 1e-12);
        close(p.h2, h2, 1e-12);
        close(p.q, q, 1e-12);
        close(p.q_p, qp, 1e-12);
    }

    #[test]
    fn deleted_residuals_match_metafor() {
        let z = deleted_residuals(&studies(), Tau2::Reml).unwrap();
        assert_eq!(z.len(), RSTUDENT.len());
        for (got, want) in z.iter().zip(RSTUDENT) {
            close(got.expect("every leave-one-out fit converges"), want, 1e-12);
        }
    }

    #[test]
    fn reml_near_the_boundary_matches_metafor() {
        // Studies that vary less than their variances explain: metafor's REML stops, at its
        // default threshold, with τ² = 6.5e-6, and the pooled effect is almost the fixed one.
        let flat: Vec<Effect> = [0.12, 0.05, 0.31, -0.04, 0.18, 0.22, 0.09, 0.41, 0.15, -0.11]
            .iter()
            .zip(STUDIES.iter())
            .map(|(&yi, &(_, vi))| Effect { yi, vi })
            .collect();
        let p = random_effects(&flat, Tau2::Reml, Test::Wald, 0.95).unwrap();
        close(p.tau2, 6.468476717343714e-06, 1e-9);
        close(p.estimate, 0.08873665233993155, 1e-12);
        close(p.se, 0.031619814609709605, 1e-12);
    }

    /// metafor 5.3-7 on R 4.3: f <- rma(yi, vi) on STUDIES; robust(f, cluster = c(1, 1, 1, 2,
    /// 2, 3, 4, 4, 4, 4)) and predict(f).
    #[test]
    fn clustered_and_prediction_intervals_match_metafor() {
        let s = studies();
        let fit = random_effects(&s, Tau2::Reml, Test::Wald, 0.95).unwrap();
        close(fit.pi_lower, -0.22230496130695626, 1e-12);
        close(fit.pi_upper, 0.637_121_109_237_661_6, 1e-12);
        let r = clustered(&s, &[1, 1, 1, 2, 2, 3, 4, 4, 4, 4], &fit, 0.95).unwrap();
        assert_eq!((r.clusters, r.df), (4, 3.0));
        close(r.se, 0.043691385028751334, 1e-12);
        close(r.ci_lower, 0.068_362_587_107_875_07, 1e-12);
        close(r.ci_upper, 0.34645356082283035, 1e-12);
        close(r.statistic, 4.747_116_023_647_838, 1e-12);
        close(r.p, 0.017734312764988065, 1e-10);
        assert!(clustered(&s, &[7; 10], &fit, 0.95).is_err());
    }

    #[test]
    fn no_heterogeneity_gives_zero_tau2() {
        let same = [
            Effect { yi: 0.3, vi: 0.04 },
            Effect { yi: 0.3, vi: 0.09 },
            Effect { yi: 0.3, vi: 0.01 },
        ];
        assert_eq!(tau2(&same, Tau2::Reml).unwrap(), 0.0);
        assert_eq!(tau2(&same, Tau2::DerSimonianLaird).unwrap(), 0.0);
    }

    /// Made-up effects and variances, ten studies with clear heterogeneity.
    const STUDIES: [(f64, f64); 10] = [
        (0.12, 0.010),
        (0.45, 0.004),
        (-0.20, 0.025),
        (0.31, 0.008),
        (0.05, 0.012),
        (0.62, 0.030),
        (-0.08, 0.006),
        (0.27, 0.040),
        (0.18, 0.009),
        (0.40, 0.015),
    ];
    const DL_Z: [f64; 11] = [
        0.20751701855651464,
        0.07673626231252358,
        0.057116708115750175,
        0.3579173289972791,
        2.7042888499228774,
        0.006845075784640294,
        0.04478108169269067,
        81.02684342501392,
        5.270604266863979,
        47.43543840177582,
        3.2556451277726186e-07,
    ];
    const REML_KNHA: [f64; 11] = [
        0.2074080739653527,
        0.07639903758603808,
        0.03458144385920739,
        0.38023470407149806,
        2.7147995644811176,
        0.023809659970786854,
        0.04242233031930377,
        80.18098318201508,
        5.045658970794869,
        47.43543840177582,
        3.2556451277726186e-07,
    ];
    const RSTUDENT: [f64; 10] = [
        -0.38178882460852376,
        1.279172476395263,
        -1.7485093083499619,
        0.4561105019127174,
        -0.6893321632294451,
        1.6841374933319877,
        -1.5420176813714805,
        0.2189182342492392,
        -0.12070347504428419,
        0.8319703986273413,
    ];
}
