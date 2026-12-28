//! The normal, t, F and chi-square distributions the checks and the pooling need, from the
//! log-gamma function and the regularized incomplete beta and gamma functions (Numerical Recipes,
//! 3rd ed., 6.1, 6.2 and 6.4). Plain `f64` code: no crate in the lock has them, and these few
//! functions are all the meta-analysis uses. The tests compare them with R's `pnorm`, `pt`, `pf`,
//! `pchisq` and `qt`.

/// The relative precision the series and continued fractions stop at.
const EPS: f64 = 1e-15;
/// The most terms a series or continued fraction takes; each converges in far fewer for the
/// shapes a meta-analysis meets (degrees of freedom from 1 to many thousands).
const MAX_TERMS: usize = 10_000;
/// A number near the smallest `f64`, so a continued fraction never divides by zero.
const TINY: f64 = 1e-300;

/// ln Γ(x) for x > 0 (Lanczos, g = 7, nine terms: about 15 correct digits).
pub fn ln_gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        // Reflection: Γ(x) Γ(1 - x) = π / sin(πx).
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + G + 0.5;
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// The regularized incomplete beta function I_x(a, b), for a, b > 0 and x in [0, 1].
pub fn beta_inc(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let front =
        (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    // The continued fraction converges fast below the mean; above it, use the symmetry
    // I_x(a, b) = 1 - I_(1-x)(b, a).
    if x < (a + 1.0) / (a + b + 2.0) {
        front * beta_fraction(a, b, x) / a
    } else {
        1.0 - front * beta_fraction(b, a, 1.0 - x) / b
    }
}

/// The continued fraction of the incomplete beta function, by the modified Lentz method.
fn beta_fraction(a: f64, b: f64, x: f64) -> f64 {
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..MAX_TERMS {
        let m = m as f64;
        let m2 = 2.0 * m;
        // The even step.
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;
        // The odd step.
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let step = d * c;
        h *= step;
        if (step - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// The regularized upper incomplete gamma function Q(a, x) = Γ(a, x) / Γ(a), for a > 0, x >= 0.
pub fn gamma_q(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if x < a + 1.0 {
        // The series for P converges here.
        let mut sum = 1.0 / a;
        let mut term = sum;
        let mut ap = a;
        for _ in 0..MAX_TERMS {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() < sum.abs() * EPS {
                break;
            }
        }
        1.0 - sum * (-x + a * x.ln() - ln_gamma(a)).exp()
    } else {
        // The continued fraction for Q, by the modified Lentz method.
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..MAX_TERMS {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let step = d * c;
            h *= step;
            if (step - 1.0).abs() < EPS {
                break;
            }
        }
        (-x + a * x.ln() - ln_gamma(a)).exp() * h
    }
}

/// P(Z <= z) for a standard normal Z.
pub fn normal_cdf(z: f64) -> f64 {
    // Φ(z) = erfc(-z / √2) / 2, and erfc(y) = Q(1/2, y²) for y >= 0.
    let y = -z / std::f64::consts::SQRT_2;
    if y >= 0.0 {
        0.5 * gamma_q(0.5, y * y)
    } else {
        1.0 - 0.5 * gamma_q(0.5, y * y)
    }
}

/// The z with P(Z <= z) = p for a standard normal Z, for p in (0, 1): Wichura's AS 241
/// (PPND16), about 16 correct digits.
pub fn normal_quantile(p: f64) -> f64 {
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180_625 - q * q;
        return q
            * (((((((2_509.080_928_730_122_7 * r + 33430.57558358813) * r
                + 67_265.770_927_008_7)
                * r
                + 45_921.953_931_549_87)
                * r
                + 13731.69376550946)
                * r
                + 1_971.590_950_306_551_3)
                * r
                + 133.141_667_891_784_38)
                * r
                + 3.387_132_872_796_366_5)
            / (((((((5_226.495_278_852_545 * r + 28_729.085_735_721_943) * r
                + 39_307.895_800_092_71)
                * r
                + 21_213.794_301_586_597)
                * r
                + 5_394.196_021_424_751)
                * r
                + 687.187_007_492_057_9)
                * r
                + 42.313_330_701_600_91)
                * r
                + 1.0);
    }
    let r = if q < 0.0 { p } else { 1.0 - p };
    let r = (-r.ln()).sqrt();
    let z = if r <= 5.0 {
        let r = r - 1.6;
        (((((((7.745_450_142_783_414e-4 * r + 0.022_723_844_989_269_184) * r
            + 0.241_780_725_177_450_6)
            * r
            + 1.270_458_252_452_368_4)
            * r
            + 3.647_848_324_763_204_5)
            * r
            + 5.769_497_221_460_691)
            * r
            + 4.630_337_846_156_546)
            * r
            + 1.423_437_110_749_683_5)
            / (((((((1.050_750_071_644_416_9e-9 * r + 5.475_938_084_995_345e-4) * r
                + 0.015_198_666_563_616_457)
                * r
                + 0.148_103_976_427_480_08)
                * r
                + 0.689_767_334_985_1)
                * r
                + 1.676_384_830_183_803_8)
                * r
                + 2.053_191_626_637_759)
                * r
                + 1.0)
    } else {
        let r = r - 5.0;
        (((((((2.010_334_399_292_288_1e-7 * r + 2.711_555_568_743_487_6e-5) * r
            + 0.001_242_660_947_388_078_4)
            * r
            + 0.026_532_189_526_576_124)
            * r
            + 0.296_560_571_828_504_9)
            * r
            + 1.784_826_539_917_291_3)
            * r
            + 5.463_784_911_164_114)
            * r
            + 6.657_904_643_501_103)
            / (((((((2.044_263_103_389_939_7e-15 * r + 1.421_511_758_316_446e-7) * r
                + 1.846_318_317_510_054_8e-5)
                * r
                + 7.868_691_311_456_133e-4)
                * r
                + 0.014_875_361_290_850_615)
                * r
                + 0.136_929_880_922_735_8)
                * r
                + 0.599_832_206_555_888)
                * r
                + 1.0)
    };
    if q < 0.0 { -z } else { z }
}

/// P(|T| >= |t|) for T with a t distribution on `df` degrees of freedom: a two-sided p value.
pub fn t_two_sided(t: f64, df: f64) -> f64 {
    beta_inc(df / 2.0, 0.5, df / (df + t * t))
}

/// P(T <= t) for T with a t distribution on `df` degrees of freedom.
pub fn t_cdf(t: f64, df: f64) -> f64 {
    let tail = 0.5 * t_two_sided(t, df);
    if t >= 0.0 { 1.0 - tail } else { tail }
}

/// The t with P(T <= t) = p on `df` degrees of freedom, for p in (0, 1), by bisection on
/// `t_cdf`: slower than a series, but exact to the last few bits for every df, and the pooling
/// calls it a handful of times.
pub fn t_quantile(p: f64, df: f64) -> f64 {
    if p == 0.5 {
        return 0.0;
    }
    // The t quantile is wider than the normal one; widen until the bracket holds it.
    let mut hi = normal_quantile(p).abs().max(1.0);
    while t_cdf(hi, df) < p.max(1.0 - p) {
        hi *= 2.0;
    }
    let (mut lo, mut hi) = (-hi, hi);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if t_cdf(mid, df) < p {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 4.0 * f64::EPSILON * hi.abs().max(1.0) {
            break;
        }
    }
    0.5 * (lo + hi)
}

/// P(F >= f) for F with an F distribution on `d1` and `d2` degrees of freedom.
pub fn f_upper(f: f64, d1: f64, d2: f64) -> f64 {
    if f <= 0.0 {
        return 1.0;
    }
    beta_inc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * f))
}

/// P(X >= x) for X with a chi-square distribution on `k` degrees of freedom.
pub fn chi2_upper(x: f64, k: f64) -> f64 {
    gamma_q(k / 2.0, x / 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, want: f64, rel: f64) {
        let err = (got - want).abs() / want.abs().max(1e-300);
        assert!(
            err <= rel,
            "got {got:e}, want {want:e} (relative error {err:e})"
        );
    }

    // Reference values from R 4.6.2 (conda-forge r-base), printed with sprintf("%.17g").
    #[test]
    fn normal_matches_r() {
        close(normal_cdf(1.96), 0.9750021048517796, 1e-14);
        close(normal_cdf(-3.5), 0.00023262907903552494, 1e-12);
        close(normal_cdf(-8.0), 6.220960574271785e-16, 1e-10);
        close(normal_quantile(0.975), 1.9599639845400536, 1e-14);
        close(normal_quantile(0.995), 2.5758293035489, 1e-14);
        close(normal_quantile(1e-10), -6.361340902404056, 1e-13);
    }

    #[test]
    fn t_matches_r() {
        close(t_two_sided(2.1, 18.0), 0.050090405709568346, 1e-12);
        close(t_two_sided(0.4, 3.0), 0.7159351539743701, 1e-12);
        close(t_two_sided(12.0, 1.0), 0.05292935211917974, 1e-12);
        close(t_quantile(0.975, 3.0), 3.1824463052837078, 1e-12);
        close(t_quantile(0.975, 9.0), 2.262157162798205, 1e-12);
        close(t_quantile(0.975, 1000.0), 1.9623390808264076, 1e-12);
        close(t_quantile(0.025, 4.0), -2.7764451051977943, 1e-12);
    }

    #[test]
    fn f_and_chi2_match_r() {
        close(f_upper(4.26, 2.0, 9.0), 0.04991003038154899, 1e-12);
        close(f_upper(18.5, 3.0, 12.0), 8.522844988049236e-05, 1e-11);
        close(chi2_upper(3.84, 1.0), 0.050043521248705224, 1e-12);
        close(chi2_upper(25.0, 10.0), 0.005345505487134064, 1e-12);
    }
}
