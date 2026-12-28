//! Planted extraction errors against the meta-analysis checks, with no model and no GPU. Each
//! study's real arm values become a simulated crop paper that prints means ± SE, the replicates
//! and the p value of its two-sample test. One error at a time is planted in what a model would
//! extract, and the example counts how often each check flags it, and how often each check flags
//! a right value.
//!
//! ```text
//! Rscript bench/meta-analysis/export_arms.R /tmp/arms.csv   # needs R with metafor
//! cargo run --release -p larch-agent --example meta_planted -- /tmp/arms.csv
//! ```
//!
//! The CSV has the columns `set,paper,label,m1,sd1,n1,m2,sd2,n2`, one row per comparison. The
//! data are other people's (metadat, GPL-2.0-or-later): keep them out of the repository. The R
//! script also prints metafor's pooled log response ratio for the crop set, which the example's
//! first line must match.
//!
//! What the simulation assumes, so a reader knows what the numbers cover: the paper prints every
//! value to 3 significant figures and every p to 3 decimals (or as stars in the second column),
//! half of the papers used Student's test and half Welch's without saying which, and the model
//! read the right table. Errors in reading the page itself (a quote from the wrong row, a number
//! the text layer split) are for the development set, where a model reads real PDFs.

use std::{collections::BTreeMap, fs};

use anyhow::{Context, bail};
use larch_agent::meta_analysis::{
    Printed,
    checks::{
        OUTLIER_Z, PCheck, PrintedArm, ReportedP, Spread, TTest, check_arms_p, sd_ratio_flag,
    },
    dist::t_two_sided,
    effect::{Arms, Effect, hedges_g, log_response_ratio},
    pool::{Tau2, Test, deleted_residuals, random_effects},
};

/// One comparison as the meta-analysis recorded it.
#[derive(Clone, Debug)]
struct Study {
    set: String,
    paper: String,
    m1: f64,
    sd1: f64,
    n1: f64,
    m2: f64,
    sd2: f64,
    n2: f64,
}

/// What a model extracts for one comparison: two arms as printed, spreads named as the model
/// read them.
type Extracted = (PrintedArm, PrintedArm);

/// The planted errors, in the order the table prints them.
const PLANTS: [&str; 8] = [
    "SE named as SD, both arms",
    "SE named as SD, one arm",
    "mean x10, one arm",
    "SE x10, one arm",
    "two digits swapped in a mean",
    "total N as each arm's N",
    "means and SEs from another row, p from the right one",
    "arms swapped",
];

fn main() -> anyhow::Result<()> {
    let path = std::env::args()
        .nth(1)
        .context("usage: meta_planted <arms.csv>")?;
    let studies = read(&path)?;
    let crop: Vec<Study> = studies
        .iter()
        .filter(|s| s.set == "curtis1998")
        .cloned()
        .collect();
    let other: Vec<Study> = studies
        .iter()
        .filter(|s| s.set != "curtis1998")
        .cloned()
        .collect();
    if crop.is_empty() {
        bail!("no curtis1998 rows in {path}");
    }

    // The crop set's pooled log response ratio, to compare with metafor's printed by export_arms.R.
    let effects: Vec<Effect> = crop
        .iter()
        .map(|s| log_response_ratio(&arms(s)))
        .collect::<Result<_, _>>()?;
    let p = random_effects(&effects, Tau2::Reml, Test::Wald, 0.95)?;
    println!(
        "curtis1998 lnRR, REML: estimate {:.12} se {:.12} tau2 {:.12} I2 {:.6} (k = {})",
        p.estimate, p.se, p.tau2, p.i2, p.k
    );

    for (name, group, lnrr) in [
        ("Crop: curtis1998 (woody plants, raised CO2)", &crop, true),
        ("Medicine: colds, stroke stays, asthma", &other, false),
    ] {
        report(name, group, lnrr)?;
    }
    Ok(())
}

/// Scores every check on one group of studies and prints a table.
fn report(name: &str, group: &[Study], lnrr: bool) -> anyhow::Result<()> {
    // Per set, so the soft flags compare each study with its own meta-analysis.
    let mut sets: BTreeMap<&str, Vec<&Study>> = BTreeMap::new();
    for s in group {
        sets.entry(s.set.as_str()).or_default().push(s);
    }
    // check name -> (flagged clean, clean total); plant -> check name -> (caught, planted).
    let mut clean: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    let mut caught: BTreeMap<&str, BTreeMap<&str, (usize, usize)>> = BTreeMap::new();
    // Leave-one-out fits that did not converge (metafor gives up on the same ones).
    let mut no_fit = 0;
    for rows in sets.values() {
        let effect = |a: &Arms| {
            if lnrr {
                log_response_ratio(a)
            } else {
                hedges_g(a)
            }
        };
        // Effects from what the model extracts (printed values), as the product would pool them.
        let clean_effects: Vec<Effect> = rows
            .iter()
            .map(|s| effect(&values(&extract(s))))
            .collect::<Result<_, _>>()?;
        let set = rows[0].set.as_str();
        let clean_z = deleted_residuals(&clean_effects, Tau2::Reml)
            .with_context(|| format!("{set}: leave-one-out on the right values"))?;
        for (i, s) in rows.iter().enumerate() {
            let student = i % 2 == 0;
            let paper_p = true_p(s, student);
            let right = extract(s);
            // A study whose leave-one-out fit does not converge has no residual, so no flag.
            let flags = |x: &Extracted, z: Option<f64>| -> anyhow::Result<[bool; 4]> {
                Ok([
                    misfit(check_arms_p(
                        &x.0,
                        &x.1,
                        TTest::Either,
                        exact(paper_p),
                        0.05,
                    )?),
                    misfit(check_arms_p(
                        &x.0,
                        &x.1,
                        TTest::Either,
                        stars(paper_p),
                        0.05,
                    )?),
                    z.is_some_and(|z| z.abs() > OUTLIER_Z),
                    sd_ratio_flag(sd_of(&x.0), sd_of(&x.1)),
                ])
            };
            const CHECKS: [&str; 4] = [
                "p check, exact p printed",
                "p check, stars only",
                "outlier z > 2.58",
                "arm SDs differ > 3x",
            ];
            no_fit += usize::from(clean_z[i].is_none());
            let base = flags(&right, clean_z[i])?;
            for (c, &f) in CHECKS.iter().zip(&base) {
                let e = clean.entry(c).or_default();
                e.0 += usize::from(f);
                e.1 += 1;
            }
            let other_row = rows
                .iter()
                .enumerate()
                .find(|&(j, o)| j != i && o.paper == s.paper)
                .map(|(_, o)| extract(o));
            for plant in PLANTS {
                let Some(bad) = planted(plant, &right, other_row.as_ref()) else {
                    continue;
                };
                let mut effects = clean_effects.clone();
                effects[i] = effect(&values(&bad))?;
                let z = deleted_residuals(&effects, Tau2::Reml)
                    .with_context(|| format!("{set} row {i}: leave-one-out with {plant}"))?[i];
                no_fit += usize::from(z.is_none());
                let got = flags(&bad, z)?;
                for (c, (&f, &b)) in CHECKS.iter().zip(got.iter().zip(&base)) {
                    let e = caught.entry(plant).or_default().entry(c).or_default();
                    // A check catches a planted error only if it flags the study and did not
                    // already flag the right values.
                    e.0 += usize::from(f && !b);
                    e.1 += 1;
                }
                let any = caught.entry(plant).or_default().entry("any").or_default();
                any.0 += usize::from(got.iter().zip(&base).any(|(&f, &b)| f && !b));
                any.1 += 1;
            }
        }
    }
    let total = clean.values().next().map_or(0, |c| c.1);
    println!("\n## {name}: {} sets, {total} comparisons\n", sets.len());
    let cols = [
        "p check, exact p printed",
        "p check, stars only",
        "outlier z > 2.58",
        "arm SDs differ > 3x",
    ];
    println!("| planted error | n | {} |", cols.join(" | "));
    println!("|---|---|{}", "---|".repeat(cols.len()));
    for plant in PLANTS {
        let Some(per) = caught.get(plant) else {
            continue;
        };
        let n = per.values().next().map_or(0, |c| c.1);
        let cells: Vec<String> = cols.iter().map(|c| pct(per[c])).collect();
        println!("| {plant} | {n} | {} |", cells.join(" | "));
    }
    let cells: Vec<String> = cols.iter().map(|c| pct(clean[c])).collect();
    println!(
        "| right values flagged (false alarms) | {total} | {} |",
        cells.join(" | ")
    );
    if no_fit > 0 {
        println!(
            "\n{no_fit} leave-one-out fits did not converge; those studies got no outlier flag."
        );
    }
    Ok(())
}

/// The planted version of a right extraction, or `None` where the error cannot happen (digits
/// that are the same both ways, a paper with only one row).
fn planted(plant: &str, right: &Extracted, other_row: Option<&Extracted>) -> Option<Extracted> {
    let (a, b) = *right;
    let as_sd = |x: PrintedArm| PrintedArm {
        spread: Spread::Sd(spread_printed(&x)),
        ..x
    };
    Some(match plant {
        "SE named as SD, both arms" => (as_sd(a), as_sd(b)),
        "SE named as SD, one arm" => (as_sd(a), b),
        "mean x10, one arm" => (
            PrintedArm {
                mean: shift(a.mean),
                ..a
            },
            b,
        ),
        "SE x10, one arm" => (
            PrintedArm {
                spread: Spread::Se(shift(spread_printed(&a))),
                ..a
            },
            b,
        ),
        "two digits swapped in a mean" => (
            PrintedArm {
                mean: swap_last_digits(a.mean)?,
                ..a
            },
            b,
        ),
        "total N as each arm's N" => {
            let n = a.n + b.n;
            (PrintedArm { n, ..a }, PrintedArm { n, ..b })
        }
        "means and SEs from another row, p from the right one" => {
            let o = *other_row?;
            if o == *right {
                return None;
            }
            o
        }
        "arms swapped" => (b, a),
        _ => return None,
    })
}

/// A two-sample t test's two-sided p on the recorded (unrounded) values: what the paper printed.
fn true_p(s: &Study, student: bool) -> f64 {
    let (v1, v2) = (s.sd1 * s.sd1 / s.n1, s.sd2 * s.sd2 / s.n2);
    let (se, df) = if student {
        let df = s.n1 + s.n2 - 2.0;
        let sp2 = ((s.n1 - 1.0) * s.sd1 * s.sd1 + (s.n2 - 1.0) * s.sd2 * s.sd2) / df;
        ((sp2 * (1.0 / s.n1 + 1.0 / s.n2)).sqrt(), df)
    } else {
        (
            (v1 + v2).sqrt(),
            (v1 + v2).powi(2) / (v1 * v1 / (s.n1 - 1.0) + v2 * v2 / (s.n2 - 1.0)),
        )
    };
    t_two_sided((s.m1 - s.m2) / se, df)
}

/// The p as a paper prints it to 3 decimals, or as `< 0.001`.
fn exact(p: f64) -> ReportedP {
    if p < 0.001 {
        ReportedP::Below(0.001)
    } else {
        ReportedP::Equals(print(p, 3))
    }
}

/// The p as stars: `***`, `**`, `*` or `ns`.
fn stars(p: f64) -> ReportedP {
    match p {
        p if p < 0.001 => ReportedP::Below(0.001),
        p if p < 0.01 => ReportedP::Below(0.01),
        p if p < 0.05 => ReportedP::Below(0.05),
        _ => ReportedP::Above(0.05),
    }
}

/// The right extraction: means and SEs as the simulated paper prints them.
fn extract(s: &Study) -> Extracted {
    let arm = |m: f64, sd: f64, n: f64| PrintedArm {
        mean: sig3(m),
        spread: Spread::Se(sig3(sd / n.sqrt())),
        n,
    };
    (arm(s.m1, s.sd1, s.n1), arm(s.m2, s.sd2, s.n2))
}

/// The arms code computes effects from: SDs from the extracted spread as named.
fn values(x: &Extracted) -> Arms {
    Arms {
        m1: x.0.mean.value,
        sd1: sd_of(&x.0),
        n1: x.0.n,
        m2: x.1.mean.value,
        sd2: sd_of(&x.1),
        n2: x.1.n,
    }
}

fn arms(s: &Study) -> Arms {
    Arms {
        m1: s.m1,
        sd1: s.sd1,
        n1: s.n1,
        m2: s.m2,
        sd2: s.sd2,
        n2: s.n2,
    }
}

fn sd_of(a: &PrintedArm) -> f64 {
    match a.spread {
        Spread::Sd(p) => p.value,
        Spread::Se(p) => p.value * a.n.sqrt(),
    }
}

fn spread_printed(a: &PrintedArm) -> Printed {
    match a.spread {
        Spread::Sd(p) | Spread::Se(p) => p,
    }
}

fn misfit(c: PCheck) -> bool {
    !matches!(c, PCheck::Consistent)
}

/// `x` printed to `decimals` decimals.
fn print(x: f64, decimals: u32) -> Printed {
    Printed::parse(&format!("{x:.*}", decimals as usize)).expect("a formatted number parses")
}

/// `x` printed to 3 significant figures, as a results table would.
fn sig3(x: f64) -> Printed {
    let magnitude = x.abs().log10().floor();
    let decimals = if x == 0.0 {
        2
    } else {
        (2.0 - magnitude).max(0.0) as u32
    };
    print(x, decimals)
}

/// The decimal point moved one place right: 6.82 read as 68.2.
fn shift(p: Printed) -> Printed {
    print(p.value * 10.0, p.decimals.saturating_sub(1))
}

/// The last two digits swapped: 6.82 read as 6.28. `None` when they are the same digit.
fn swap_last_digits(p: Printed) -> Option<Printed> {
    let s = format!("{:.*}", p.decimals as usize, p.value);
    let mut chars: Vec<char> = s.chars().collect();
    let digits: Vec<usize> = (0..chars.len())
        .filter(|&i| chars[i].is_ascii_digit())
        .collect();
    let [.., i, j] = digits[..] else {
        return None;
    };
    if chars[i] == chars[j] {
        return None;
    }
    chars.swap(i, j);
    Printed::parse(&chars.into_iter().collect::<String>())
}

fn pct((hit, of): (usize, usize)) -> String {
    if of == 0 {
        return "-".into();
    }
    format!("{:.0}%", 100.0 * hit as f64 / of as f64)
}

/// Reads the CSV that export_arms.R writes: quoted text, plain numbers, no commas inside fields.
fn read(path: &str) -> anyhow::Result<Vec<Study>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let mut lines = text.lines();
    let header: Vec<String> = lines
        .next()
        .context("empty CSV")?
        .split(',')
        .map(|f| f.trim_matches('"').to_string())
        .collect();
    let want = [
        "set", "paper", "label", "m1", "sd1", "n1", "m2", "sd2", "n2",
    ];
    if header != want {
        bail!("{path}: columns {header:?}, want {want:?}");
    }
    lines
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| {
            let f: Vec<&str> = l.split(',').map(|f| f.trim_matches('"')).collect();
            if f.len() != want.len() {
                bail!("{path} line {}: {} fields", i + 2, f.len());
            }
            let num = |k: usize| -> anyhow::Result<f64> {
                f[k].parse()
                    .with_context(|| format!("{path} line {}: {}", i + 2, want[k]))
            };
            Ok(Study {
                set: f[0].to_string(),
                paper: f[1].to_string(),
                m1: num(3)?,
                sd1: num(4)?,
                n1: num(5)?,
                m2: num(6)?,
                sd2: num(7)?,
                n2: num(8)?,
            })
        })
        .collect()
}
