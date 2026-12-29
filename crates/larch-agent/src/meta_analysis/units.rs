//! Crop yield units, so values from papers in t/ha, g/m² or bu/acre can share one table. A log
//! response ratio needs no conversion when both arms use the same unit; a mean difference across
//! studies does.

/// Pounds in a bushel, by crop: the U.S. standard test weights (USDA Agriculture Handbook 697,
/// "Weights, Measures, and Conversion Factors for Agricultural Commodities").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Crop {
    /// Shelled corn (maize), 56 lb.
    Corn,
    /// Soybeans, 60 lb.
    Soybean,
    /// Wheat, 60 lb.
    Wheat,
    /// Sorghum grain, 56 lb.
    Sorghum,
    /// Barley, 48 lb.
    Barley,
    /// Oats, 32 lb.
    Oats,
    /// Rye, 56 lb.
    Rye,
}

impl Crop {
    /// Pounds per bushel.
    pub fn bushel_lb(self) -> f64 {
        match self {
            Crop::Corn | Crop::Sorghum | Crop::Rye => 56.0,
            Crop::Soybean | Crop::Wheat => 60.0,
            Crop::Barley => 48.0,
            Crop::Oats => 32.0,
        }
    }
}

/// A unit of yield per area.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YieldUnit {
    /// kg/ha.
    KgPerHa,
    /// t/ha, the same as Mg/ha.
    TPerHa,
    /// g/m².
    GPerM2,
    /// Quintals (100 kg) per hectare.
    QPerHa,
    /// lb/acre.
    LbPerAcre,
    /// Bushels per acre, which needs the crop's bushel weight.
    BuPerAcre(Crop),
}

/// kg/ha in one lb/acre: 0.45359237 kg over 0.40468564224 ha (both exact by definition).
const LB_PER_ACRE: f64 = 0.453_592_37 / 0.404_685_642_24;

impl YieldUnit {
    /// The unit a paper prints, such as "kg ha-1", "kg/ha", "t ha⁻¹", "Mg ha-1", "g m-2", "q/ha",
    /// "lb/A" or "bu/acre" (with the crop for a bushel), or `None` when it is not one of these.
    pub fn parse(s: &str, crop: Option<Crop>) -> Option<YieldUnit> {
        let compact: String = s
            .chars()
            .filter(|c| !c.is_whitespace())
            .map(|c| match c {
                '⁻' | '−' => '-',
                '¹' => '1',
                '²' => '2',
                _ => c.to_ascii_lowercase(),
            })
            .collect();
        let per = |area: &[&str]| area.iter().any(|a| compact.ends_with(a));
        let (amount, ha, m2, acre) = (
            compact.as_str(),
            per(&["/ha", "ha-1"]),
            per(&["/m2", "m-2"]),
            per(&["/acre", "acre-1", "/ac", "ac-1", "/a"]),
        );
        let starts = |p: &str| amount.starts_with(p);
        if ha && starts("kg") {
            Some(YieldUnit::KgPerHa)
        } else if ha && (s.trim_start().starts_with("Mg") || starts("t")) {
            Some(YieldUnit::TPerHa)
        } else if ha && starts("q") {
            Some(YieldUnit::QPerHa)
        } else if m2 && starts("g") {
            Some(YieldUnit::GPerM2)
        } else if acre && starts("lb") {
            Some(YieldUnit::LbPerAcre)
        } else if acre && starts("bu") {
            crop.map(YieldUnit::BuPerAcre)
        } else {
            None
        }
    }

    /// kg/ha in one of this unit.
    pub fn kg_per_ha(self) -> f64 {
        match self {
            YieldUnit::KgPerHa => 1.0,
            YieldUnit::TPerHa => 1_000.0,
            YieldUnit::GPerM2 => 10.0,
            YieldUnit::QPerHa => 100.0,
            YieldUnit::LbPerAcre => LB_PER_ACRE,
            YieldUnit::BuPerAcre(crop) => crop.bushel_lb() * LB_PER_ACRE,
        }
    }
}

/// `value` in `from` as kg/ha. An SD converts the same way.
pub fn to_kg_per_ha(value: f64, from: YieldUnit) -> f64 {
    value * from.kg_per_ha()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_printed_units() {
        assert_eq!(YieldUnit::parse("kg ha⁻¹", None), Some(YieldUnit::KgPerHa));
        assert_eq!(YieldUnit::parse("Mg ha-1", None), Some(YieldUnit::TPerHa));
        assert_eq!(YieldUnit::parse("t/ha", None), Some(YieldUnit::TPerHa));
        assert_eq!(YieldUnit::parse("g m⁻²", None), Some(YieldUnit::GPerM2));
        assert_eq!(YieldUnit::parse("lb/A", None), Some(YieldUnit::LbPerAcre));
        assert_eq!(
            YieldUnit::parse("bu/acre", Some(Crop::Soybean)),
            Some(YieldUnit::BuPerAcre(Crop::Soybean))
        );
        // A bushel without its crop has no weight.
        assert_eq!(YieldUnit::parse("bu/acre", None), None);
        assert_eq!(YieldUnit::parse("plants m-1", None), None);
        // Milligrams are not megagrams, and "ha-1" is not an acre.
        assert_eq!(YieldUnit::parse("mg ha-1", None), None);
        assert_eq!(YieldUnit::parse("lb ha-1", None), None);
    }

    #[test]
    fn converts_to_kg_per_ha() {
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        close(to_kg_per_ha(3.2, YieldUnit::TPerHa), 3_200.0);
        close(to_kg_per_ha(450.0, YieldUnit::GPerM2), 4_500.0);
        // 60 bu/acre of soybeans = 3,600 lb/acre = 4,035.06 kg/ha.
        close(
            to_kg_per_ha(60.0, YieldUnit::BuPerAcre(Crop::Soybean)),
            3_600.0 * 0.453_592_37 / 0.404_685_642_24,
        );
        // 200 bu/acre of corn = 11,200 lb/acre ≈ 12,553.5 kg/ha.
        assert!((to_kg_per_ha(200.0, YieldUnit::BuPerAcre(Crop::Corn)) - 12_553.5).abs() < 0.1);
    }
}
