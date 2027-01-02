//! Meta-analysis arithmetic and checks for extracted study data: effect sizes, conversions of
//! printed spreads to SDs, random-effects pooling, crop yield units, and checks of the values
//! against each other and against what the paper reports. The model copies numbers from papers
//! and says what they are; this module does all the math on them, so no number in a pooled
//! result was typed by the model.
//!
//! Every formula follows R's metafor (`escalc`, `rma`, `rstudent`, `conv.fivenum`) or a cited
//! method, and the tests compare with metafor 5.0-1 on R 4.6.2. Plain functions, no model and no
//! I/O: the extraction skill calls them on the values it extracted.

use std::fmt;

pub mod chart_labels;
pub mod charts;
pub mod checks;
pub mod convert;
pub mod dist;
pub mod effect;
pub mod extract;
pub mod gaps;
pub mod measures;
pub mod method;
pub mod pool;
pub mod protocol;
pub mod report;
pub mod run;
pub mod serve;
pub mod units;
pub mod verify;

/// Why a computation cannot run on the values it was given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Invalid(String);

impl Invalid {
    fn new(why: &str) -> Self {
        Invalid(why.to_owned())
    }
}

impl fmt::Display for Invalid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Invalid {}

/// A number as a paper printed it: its value and how many decimals it shows, so a check knows the
/// range rounding allows (2.1 stands for 2.05 to 2.15).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Printed {
    /// The value.
    pub value: f64,
    /// Decimals printed after the point.
    pub decimals: u32,
}

impl Printed {
    /// Reads a number as printed: an optional sign (`-`, `+`, the Unicode minus `−` or an en dash
    /// `–`), digits with optional thousands commas (`1,234.5`), and an optional decimal point
    /// (`.05` counts). `None` for anything else, including a decimal comma (`12,3`), which a caller
    /// must resolve from the paper's own convention before calling this. Journals set a minus as
    /// an en dash too: a hip trial prints subsidence as "–0.38 (0.37)", and that value, copied as
    /// printed, was not read as a number (dev papers, 30 Dec).
    pub fn parse(s: &str) -> Option<Printed> {
        let s = s.trim();
        let (negative, digits) = match s.chars().next()? {
            '-' | '\u{2212}' | '\u{2013}' => (true, &s[s.chars().next()?.len_utf8()..]),
            '+' => (false, &s[1..]),
            _ => (false, s),
        };
        let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));
        if whole.is_empty() && fraction.is_empty() {
            return None;
        }
        if !fraction.chars().all(|c| c.is_ascii_digit())
            || (digits.contains('.') && fraction.is_empty())
        {
            return None;
        }
        // Thousands commas only in groups of three after a first group of one to three digits,
        // which does not start with 0: "0,310" is a decimal comma (0.310), not 310 (PR 118
        // review, finding 17).
        let groups: Vec<&str> = whole.split(',').collect();
        let grouped = groups.len() > 1;
        let whole_ok = groups.iter().enumerate().all(|(i, g)| {
            g.chars().all(|c| c.is_ascii_digit())
                && if !grouped {
                    true
                } else if i == 0 {
                    (1..=3).contains(&g.len()) && !g.starts_with('0')
                } else {
                    g.len() == 3
                }
        });
        if !whole_ok {
            return None;
        }
        let plain: String = groups.concat();
        let text = if plain.is_empty() {
            format!("0.{fraction}")
        } else {
            format!("{plain}.{fraction}0")
        };
        let value: f64 = text.parse().ok()?;
        Some(Printed {
            value: if negative { -value } else { value },
            decimals: fraction.len() as u32,
        })
    }

    /// The lowest and highest values that print as this one.
    pub fn bounds(&self) -> (f64, f64) {
        let half = 0.5 * 10f64.powi(-(self.decimals as i32));
        (self.value - half, self.value + half)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A comma after a leading 0 is a decimal comma, which the caller resolves: "0,310" was read
    /// as 310. A thousands comma after another first group still reads.
    #[test]
    fn a_decimal_comma_after_zero_is_no_thousands_comma() {
        assert_eq!(Printed::parse("0,310"), None);
        assert_eq!(Printed::parse("-0,310"), None);
        assert_eq!(Printed::parse("012,345"), None);
        assert_eq!(Printed::parse("4,050").map(|p| p.value), Some(4050.0));
        assert_eq!(Printed::parse("10,310.5").map(|p| p.value), Some(10310.5));
    }

    #[test]
    fn reads_printed_numbers() {
        assert_eq!(
            Printed::parse("2.10"),
            Some(Printed {
                value: 2.1,
                decimals: 2
            })
        );
        assert_eq!(
            Printed::parse(".05"),
            Some(Printed {
                value: 0.05,
                decimals: 2
            })
        );
        assert_eq!(
            Printed::parse("\u{2212}0.4"),
            Some(Printed {
                value: -0.4,
                decimals: 1
            })
        );
        assert_eq!(
            Printed::parse("\u{2013}0.38"),
            Some(Printed {
                value: -0.38,
                decimals: 2
            })
        );
        assert_eq!(
            Printed::parse("1,234.5"),
            Some(Printed {
                value: 1234.5,
                decimals: 1
            })
        );
        assert_eq!(
            Printed::parse("12"),
            Some(Printed {
                value: 12.0,
                decimals: 0
            })
        );
        for bad in ["12,3", "1,23", "abc", "", "-", "\u{2013}", "1.2.3", "3."] {
            assert_eq!(Printed::parse(bad), None, "{bad}");
        }
        let (lo, hi) = Printed::parse("2.1").unwrap().bounds();
        assert!((lo - 2.05).abs() < 1e-12 && (hi - 2.15).abs() < 1e-12);
    }
}
