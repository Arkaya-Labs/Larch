//! LaTeX math in replies. A display formula (`$$…$$`, `\[…\]`, a ```` ```math ```` fence) is laid
//! out by RaTeX, a Rust port of KaTeX, into an SVG of glyph outlines that gpui draws as an image.
//! Inline math (`$…$`, `\(…\)`) stays in its line as Unicode (`x²`, `α/β`, `√(n+1)`), so it wraps
//! and selects with the words around it. Where Unicode cannot say it (`e^{i\pi}`, a fraction: see
//! `lossy`), the formula is drawn over those words' place in the line (`inline`), which still
//! hold the text a copy takes.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use gpui::{Hsla, Image, ImageFormat, Rgba};

/// A display formula drawn: the SVG and its size in the design's pixels.
#[derive(Clone)]
pub struct Formula {
    pub image: Arc<Image>,
    pub width: f32,
    pub height: f32,
    /// From the image's top down to the formula's baseline.
    pub ascent: f32,
}

/// The em, in design pixels, an inline formula is drawn at; it is scaled to its line's text.
pub const INLINE_EM: f32 = 16.;

/// The SVG is drawn this many times larger than it shows, so it stays sharp on a Retina screen:
/// gpui rasterizes an SVG image at its own size.
const SHARP: f64 = 2.;

/// A formula's source, color, size and whether it is inline.
type Key = (String, u32, u32, bool);

/// Formulas drawn so far: the chat renders every item each frame, and a formula is laid out once.
/// Only formulas that drew are kept: one that fails is cheap to fail again (RaTeX stops early),
/// and keeping failures would fill the cache.
#[derive(Default)]
struct Drawn {
    formulas: HashMap<Key, Formula>,
    /// The keys, oldest first.
    order: VecDeque<Key>,
    /// The size of the formulas' SVGs.
    bytes: usize,
}

/// The SVGs kept, in bytes: some 4000 formulas of 15 KB. A chat with more than fit lays them out
/// again on every frame.
const MAX_DRAWN: usize = 64 << 20;

impl Drawn {
    /// Keeps `f`, which `key` did not hold yet; the oldest go when it is one too many.
    fn keep(&mut self, key: Key, f: Formula) {
        self.bytes += f.image.bytes().len();
        self.order.push_back(key.clone());
        self.formulas.insert(key, f);
        while self.bytes > MAX_DRAWN
            && let Some(old) = self.order.pop_front()
        {
            let old = self.formulas.remove(&old);
            self.bytes -= old.map_or(0, |f| f.image.bytes().len());
        }
    }
}

/// The largest formula drawn, in design pixels; past it the reply shows the source. gpui keeps
/// every image's raster for the life of the app and its GPU atlas holds at most 16384 px a side,
/// so `\rule{600em}{600em}` (3 GB) or a 400-term sum (29,000 px wide) would cost memory or show
/// an empty box.
const MAX_W: f64 = 4000.;
const MAX_H: f64 = 2000.;

/// The longest formula source laid out; a 200 x 30 matrix took 640 ms.
const MAX_SOURCE: usize = 4000;

thread_local! {
    static DRAWN: RefCell<Drawn> = RefCell::default();
}

/// `tex` as a display formula in `color`, its em `size` px; None when RaTeX cannot parse it (a
/// formula cut off mid-stream, or a command it does not know), and the reply shows the source.
pub fn display(tex: &str, color: Hsla, size: f32) -> Option<Formula> {
    cached(tex, color, size, false)
}

/// `tex` as an inline formula in `color` (TeX's text style: small fractions, limits beside their
/// operator), its em `INLINE_EM` px; None as for `display`.
pub fn inline(tex: &str, color: Hsla) -> Option<Formula> {
    cached(tex, color, INLINE_EM, true)
}

/// Whether inline `tex` loses its shape as `unicode` text: a script Unicode has no characters for
/// (`e^(iπ)`, `2^N`), a fraction, a binomial or a root.
pub fn lossy(tex: &str, unicode: &str) -> bool {
    unicode.contains(['^', '_']) || ["frac", "binom", "\\sqrt"].iter().any(|c| tex.contains(c))
}

fn cached(tex: &str, color: Hsla, size: f32, inline: bool) -> Option<Formula> {
    let rgba = Rgba::from(color);
    let key = (tex.to_owned(), rgba_u32(rgba), size.to_bits(), inline);
    if let Some(f) = DRAWN.with(|d| d.borrow().formulas.get(&key).cloned()) {
        return Some(f);
    }
    let f = draw(tex, rgba, size, inline)?;
    DRAWN.with(|d| d.borrow_mut().keep(key, f.clone()));
    Some(f)
}

fn rgba_u32(c: Rgba) -> u32 {
    let b = |v: f32| (v.clamp(0., 1.) * 255.).round() as u32;
    b(c.r) << 24 | b(c.g) << 16 | b(c.b) << 8 | b(c.a)
}

fn draw(tex: &str, c: Rgba, size: f32, inline: bool) -> Option<Formula> {
    use ratex_layout::{LayoutOptions, layout, to_display_list, validate_layout};
    use ratex_svg::{SvgOptions, render_to_svg};
    use ratex_types::{color::Color, math_style::MathStyle};

    if tex.len() > MAX_SOURCE {
        return None;
    }
    let ast = ratex_parser::parser::parse(tex).ok()?;
    let opts = LayoutOptions::default()
        .with_style(if inline {
            MathStyle::Text
        } else {
            MathStyle::Display
        })
        .with_color(Color::new(c.r, c.g, c.b, c.a));
    let lbox = layout(&ast, &opts);
    validate_layout(&lbox).ok()?;
    let list = to_display_list(&lbox);
    let em = f64::from(size) * SHARP;
    let w = (list.width * em + 4. * SHARP) / SHARP;
    let h = ((list.height + list.depth) * em + 4. * SHARP) / SHARP;
    if !(w > 0. && h > 0. && w <= MAX_W && h <= MAX_H) {
        return None;
    }
    // ratex-svg writes its size in pt, which usvg reads as 96/72 px: draw at 3/4 to rasterize at
    // `SHARP` times the design size.
    let pt = 0.75;
    let svg = render_to_svg(
        &list,
        &SvgOptions {
            font_size: em * pt,
            padding: 2. * SHARP * pt,
            stroke_width: 1.2 * SHARP * pt,
            embed_glyphs: true,
            font_dir: String::new(),
        },
    );
    Some(Formula {
        image: Arc::new(Image::from_bytes(ImageFormat::Svg, svg.into_bytes())),
        width: w as f32,
        height: h as f32,
        // The padding above, then the formula's height over its baseline.
        ascent: (list.height * f64::from(size) + 2.) as f32,
    })
}

/// Inline `tex` as plain Unicode: Greek letters and symbols as their characters, scripts as
/// superscript and subscript characters where Unicode has them (else `^(…)`), `\frac{a}{b}` as
/// `a/b`, `\sqrt{x}` as `√x`, font commands as their letters.
pub fn unicode(tex: &str) -> String {
    let mut p = Reader {
        s: tex.chars().collect(),
        at: 0,
        depth: 0,
    };
    let out = p.until(None);
    // Spaces in the source are not spaces in math (`atom`); the ones relations and named
    // functions bring are, once each, never just inside brackets.
    let mut tidy = String::with_capacity(out.len());
    let mut chars = out.chars().peekable();
    while let Some(c) = chars.next() {
        let space_ok = !(tidy.is_empty() || tidy.ends_with([' ', '(', '[']));
        if c == ' ' && (!space_ok || matches!(chars.peek(), Some(')' | ']' | ' ' | ',') | None)) {
            continue;
        }
        // A minus after an operand takes a binary operator's spaces; a sign does not.
        let operand = tidy.trim_end().ends_with(|p: char| {
            p.is_alphanumeric() || matches!(p, ')' | ']' | '}' | '|') || superscript_of(p)
        });
        if c == '−' && operand {
            tidy.truncate(tidy.trim_end().len());
            tidy.push_str(" − ");
            while chars.peek() == Some(&' ') {
                chars.next();
            }
            continue;
        }
        tidy.push(c);
    }
    tidy
}

struct Reader {
    s: Vec<char>,
    at: usize,
    /// How deep `atom` is nested: past `MAX_DEPTH` the rest reads as written, so a formula
    /// nested thousands deep (a model in a loop, a page that asks for it) cannot overflow the
    /// stack.
    depth: usize,
}

/// The nesting `unicode` converts; deeper groups and scripts keep their source.
const MAX_DEPTH: usize = 32;

impl Reader {
    fn peek(&self) -> Option<char> {
        self.s.get(self.at).copied()
    }

    /// Everything up to `end` (a closing brace) or the end of the source.
    fn until(&mut self, end: Option<char>) -> String {
        let mut out = String::new();
        // Where the fraction just before this atom starts.
        let mut frac = None;
        while let Some(c) = self.peek() {
            if Some(c) == end {
                self.at += 1;
                break;
            }
            let is_frac = self.at_frac();
            let atom = self.atom();
            if atom.is_empty() {
                continue;
            }
            // `\frac12x` is (1/2)x, not 1/2x; `2\frac12` is 2 1/2, not 21/2.
            if let Some(at) = frac
                && atom.starts_with(char::is_alphanumeric)
            {
                out.insert(at, '(');
                out.push(')');
            }
            if is_frac && out.ends_with(char::is_alphanumeric) {
                out.push(' ');
            }
            frac = is_frac.then_some(out.len());
            out.push_str(&atom);
        }
        out
    }

    /// Whether the comma just read stands between digits, or alone in braces.
    fn in_number(&self) -> bool {
        let before = self.at.checked_sub(2).and_then(|i| self.s.get(i));
        match (before, self.peek()) {
            (Some(a), Some(b)) => a.is_ascii_digit() && b.is_ascii_digit() || (*a, b) == ('{', '}'),
            _ => false,
        }
    }

    /// Whether a fraction command comes next.
    fn at_frac(&self) -> bool {
        ["\\frac", "\\dfrac", "\\tfrac", "\\cfrac"].iter().any(|f| {
            f.chars()
                .eq(self.s[self.at..].iter().copied().take(f.len()))
        })
    }

    /// One argument: a `{group}`, a command, or one character.
    fn arg(&mut self) -> String {
        while self.peek() == Some(' ') {
            self.at += 1;
        }
        match self.peek() {
            Some('{') => {
                self.at += 1;
                self.until(Some('}'))
            }
            Some(_) => self.atom(),
            None => String::new(),
        }
    }

    /// An argument's source as written, for `\text{…}`: no symbols, no scripts.
    fn raw_arg(&mut self) -> String {
        if self.peek() != Some('{') {
            return self.arg();
        }
        self.at += 1;
        let mut depth = 0;
        let mut out = String::new();
        while let Some(c) = self.peek() {
            self.at += 1;
            match c {
                '{' => depth += 1,
                '}' if depth == 0 => break,
                '}' => depth -= 1,
                _ => {}
            }
            out.push(c);
        }
        out
    }

    fn atom(&mut self) -> String {
        if self.depth >= MAX_DEPTH {
            let rest: String = self.s[self.at..].iter().collect();
            self.at = self.s.len();
            return rest;
        }
        self.depth += 1;
        let out = self.atom_in();
        self.depth -= 1;
        out
    }

    fn atom_in(&mut self) -> String {
        let Some(c) = self.peek() else {
            return String::new();
        };
        self.at += 1;
        match c {
            '\\' => self.command(),
            '{' => self.until(Some('}')),
            '}' => String::new(),
            '^' => script(&self.arg(), true),
            '_' => script(&self.arg(), false),
            ' ' | '\n' | '\t' => String::new(),
            '&' | '~' => " ".into(),
            // `1,234` and `1{,}234` are one number, not a list.
            ',' if self.in_number() => ",".into(),
            ',' => ", ".into(),
            '*' => "∗".into(),
            '-' => "−".into(),
            '\'' => "′".into(),
            '=' | '<' | '>' | '+' => format!(" {c} "),
            _ => c.to_string(),
        }
    }

    fn command(&mut self) -> String {
        let start = self.at;
        while self.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
            self.at += 1;
        }
        if self.at == start {
            // A one-character command: `\{`, `\,`, `\\` ….
            let Some(c) = self.peek() else {
                return String::new();
            };
            self.at += 1;
            return match c {
                ',' | ':' | ';' | ' ' => " ".into(),
                '!' => String::new(),
                '\\' => "; ".into(),
                _ => c.to_string(),
            };
        }
        let name: String = self.s[start..self.at].iter().collect();
        match name.as_str() {
            "frac" | "dfrac" | "tfrac" | "cfrac" => {
                let (a, b) = (self.arg(), self.arg());
                format!("{}/{}", group(&a), group(&b))
            }
            "binom" | "dbinom" | "tbinom" => {
                let (a, b) = (self.arg(), self.arg());
                format!("C({}, {})", a.trim(), b.trim())
            }
            "sqrt" => {
                let n = if self.peek() == Some('[') {
                    self.at += 1;
                    let mut n = String::new();
                    while let Some(c) = self.peek() {
                        self.at += 1;
                        if c == ']' {
                            break;
                        }
                        n.push(c);
                    }
                    n
                } else {
                    String::new()
                };
                let root = match n.trim() {
                    "" | "2" => "√".to_owned(),
                    "3" => "∛".to_owned(),
                    "4" => "∜".to_owned(),
                    n => format!("{}√", script(n, true)),
                };
                format!("{root}{}", group(&self.arg()))
            }
            "text" | "textrm" | "textit" | "textbf" | "texttt" | "textsf" | "mbox" => {
                self.raw_arg()
            }
            "mathrm" | "mathit" | "mathbf" | "mathsf" | "mathtt" | "boldsymbol" | "bm"
            | "operatorname" | "mathnormal" | "displaystyle" | "textstyle" | "scriptstyle" => {
                if name.ends_with("style") {
                    String::new()
                } else {
                    self.arg()
                }
            }
            "mathbb" => self.arg().chars().map(double_struck).collect(),
            "mathcal" | "mathscr" => self.arg().chars().map(script_letter).collect(),
            "hat" | "widehat" => accent(&self.arg(), '\u{302}'),
            "bar" | "overline" => accent(&self.arg(), '\u{304}'),
            "vec" | "overrightarrow" => accent(&self.arg(), '\u{20D7}'),
            "dot" => accent(&self.arg(), '\u{307}'),
            "ddot" => accent(&self.arg(), '\u{308}'),
            "tilde" | "widetilde" => accent(&self.arg(), '\u{303}'),
            "color" => {
                self.arg();
                String::new()
            }
            "underline" | "boxed" => self.arg(),
            "begin" | "end" => {
                self.raw_arg();
                String::new()
            }
            "left" | "right" | "big" | "Big" | "bigg" | "Bigg" | "bigl" | "bigr" | "Bigl"
            | "Bigr" | "biggl" | "biggr" | "middle" | "limits" | "nolimits" => {
                // `\left.` is no delimiter.
                if self.peek() == Some('.') {
                    self.at += 1;
                }
                String::new()
            }
            "quad" => "  ".into(),
            "qquad" => "    ".into(),
            "mod" | "bmod" => " mod ".into(),
            "pmod" => format!(" (mod {})", self.arg()),
            "sum" | "prod" | "coprod" | "int" | "iint" | "iiint" | "oint" | "bigcup" | "bigcap"
            | "lim" => {
                // A big operator, its limits, then a space before what it applies to.
                let mut out = symbol(&name).unwrap_or(&name).to_owned();
                loop {
                    while self.peek() == Some(' ') {
                        self.at += 1;
                    }
                    if !matches!(self.peek(), Some('^' | '_')) {
                        break;
                    }
                    out.push_str(&self.atom());
                }
                out.push(' ');
                out
            }
            _ => symbol(&name).map_or_else(
                || match name.as_str() {
                    // Named functions read as their names.
                    "sin" | "cos" | "tan" | "cot" | "sec" | "csc" | "log" | "ln" | "exp"
                    | "max" | "min" | "sup" | "inf" | "det" | "dim" | "ker" | "deg" | "gcd"
                    | "arg" | "Pr" | "arcsin" | "arccos" | "arctan" | "sinh" | "cosh" | "tanh"
                    | "lg" | "liminf" | "limsup" | "argmax" | "argmin" => {
                        format!(" {name} ")
                    }
                    _ => format!("\\{name} "),
                },
                str::to_owned,
            ),
        }
    }
}

/// `s` in parentheses when it is more than one term, for `a/b` and `√x`.
fn group(s: &str) -> String {
    let s = s.trim();
    if s.chars().count() <= 1 || s.chars().all(|c| c.is_ascii_digit() || c == '.') {
        s.to_owned()
    } else {
        format!("({s})")
    }
}

/// `s` raised (or lowered) in Unicode's script characters, or `^(s)` / `_(s)` when one of its
/// characters has none.
fn script(s: &str, up: bool) -> String {
    let s: String = s.chars().filter(|c| *c != ' ').collect();
    let one: Option<String> = s
        .chars()
        .map(|c| if up { superscript(c) } else { subscript(c) })
        .collect();
    match one {
        Some(t) if !t.is_empty() => t,
        _ if s.chars().count() == 1 => format!("{}{s}", if up { '^' } else { '_' }),
        _ => format!("{}({s})", if up { '^' } else { '_' }),
    }
}

/// Whether `c` is a superscript or subscript digit or letter, which ends an operand.
fn superscript_of(c: char) -> bool {
    "⁰¹²³⁴⁵⁶⁷⁸⁹ⁿⁱ₀₁₂₃₄₅₆₇₈₉ₙᵢⱼₖ′°".contains(c)
}

fn superscript(c: char) -> Option<char> {
    Some(match c {
        '0' => '⁰',
        '1' => '¹',
        '2' => '²',
        '3' => '³',
        '4' => '⁴',
        '5' => '⁵',
        '6' => '⁶',
        '7' => '⁷',
        '8' => '⁸',
        '9' => '⁹',
        '+' => '⁺',
        '-' | '−' => '⁻',
        '=' => '⁼',
        '(' => '⁽',
        ')' => '⁾',
        'n' => 'ⁿ',
        'i' => 'ⁱ',
        'a' => 'ᵃ',
        'b' => 'ᵇ',
        'c' => 'ᶜ',
        'd' => 'ᵈ',
        'e' => 'ᵉ',
        'f' => 'ᶠ',
        'g' => 'ᵍ',
        'h' => 'ʰ',
        'j' => 'ʲ',
        'k' => 'ᵏ',
        'l' => 'ˡ',
        'm' => 'ᵐ',
        'o' => 'ᵒ',
        'p' => 'ᵖ',
        'r' => 'ʳ',
        's' => 'ˢ',
        't' => 'ᵗ',
        'u' => 'ᵘ',
        'v' => 'ᵛ',
        'w' => 'ʷ',
        'x' => 'ˣ',
        'y' => 'ʸ',
        'z' => 'ᶻ',
        'T' => 'ᵀ',
        '′' => '′',
        '∘' => '°',
        _ => return None,
    })
}

fn subscript(c: char) -> Option<char> {
    Some(match c {
        '0' => '₀',
        '1' => '₁',
        '2' => '₂',
        '3' => '₃',
        '4' => '₄',
        '5' => '₅',
        '6' => '₆',
        '7' => '₇',
        '8' => '₈',
        '9' => '₉',
        '+' => '₊',
        '-' | '−' => '₋',
        '=' => '₌',
        '(' => '₍',
        ')' => '₎',
        'a' => 'ₐ',
        'e' => 'ₑ',
        'h' => 'ₕ',
        'i' => 'ᵢ',
        'j' => 'ⱼ',
        'k' => 'ₖ',
        'l' => 'ₗ',
        'm' => 'ₘ',
        'n' => 'ₙ',
        'o' => 'ₒ',
        'p' => 'ₚ',
        'r' => 'ᵣ',
        's' => 'ₛ',
        't' => 'ₜ',
        'u' => 'ᵤ',
        'v' => 'ᵥ',
        'x' => 'ₓ',
        _ => return None,
    })
}

/// `s` with the combining `mark` on its last character.
fn accent(s: &str, mark: char) -> String {
    let s = s.trim();
    if s.chars().count() == 1 {
        format!("{s}{mark}")
    } else {
        format!("({s}){mark}")
    }
}

fn double_struck(c: char) -> char {
    match c {
        'C' => 'ℂ',
        'H' => 'ℍ',
        'N' => 'ℕ',
        'P' => 'ℙ',
        'Q' => 'ℚ',
        'R' => 'ℝ',
        'Z' => 'ℤ',
        'A'..='Z' => char::from_u32(0x1D538 + (c as u32 - 'A' as u32)).unwrap_or(c),
        '1' => '𝟙',
        _ => c,
    }
}

fn script_letter(c: char) -> char {
    match c {
        'B' => 'ℬ',
        'E' => 'ℰ',
        'F' => 'ℱ',
        'H' => 'ℋ',
        'I' => 'ℐ',
        'L' => 'ℒ',
        'M' => 'ℳ',
        'R' => 'ℛ',
        'A'..='Z' => char::from_u32(0x1D49C + (c as u32 - 'A' as u32)).unwrap_or(c),
        _ => c,
    }
}

/// A command that is one character (or a few, with the spaces a relation takes).
fn symbol(name: &str) -> Option<&'static str> {
    Some(match name {
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "delta" => "δ",
        "epsilon" => "ϵ",
        "varepsilon" => "ε",
        "zeta" => "ζ",
        "eta" => "η",
        "theta" => "θ",
        "vartheta" => "ϑ",
        "iota" => "ι",
        "kappa" => "κ",
        "lambda" => "λ",
        "mu" => "μ",
        "nu" => "ν",
        "xi" => "ξ",
        "pi" => "π",
        "varpi" => "ϖ",
        "rho" => "ρ",
        "varrho" => "ϱ",
        "sigma" => "σ",
        "varsigma" => "ς",
        "tau" => "τ",
        "upsilon" => "υ",
        "phi" => "ϕ",
        "varphi" => "φ",
        "chi" => "χ",
        "psi" => "ψ",
        "omega" => "ω",
        "Gamma" => "Γ",
        "Delta" => "Δ",
        "Theta" => "Θ",
        "Lambda" => "Λ",
        "Xi" => "Ξ",
        "Pi" => "Π",
        "Sigma" => "Σ",
        "Upsilon" => "Υ",
        "Phi" => "Φ",
        "Psi" => "Ψ",
        "Omega" => "Ω",
        "times" => " × ",
        "cdot" => " · ",
        "div" => " ÷ ",
        "pm" => " ± ",
        "mp" => " ∓ ",
        "ast" => "∗",
        "star" => "⋆",
        "circ" => "∘",
        "bullet" => "∙",
        "oplus" => " ⊕ ",
        "otimes" => " ⊗ ",
        "le" | "leq" => " ≤ ",
        "ge" | "geq" => " ≥ ",
        "ne" | "neq" => " ≠ ",
        "ll" => " ≪ ",
        "gg" => " ≫ ",
        "approx" => " ≈ ",
        "sim" => " ∼ ",
        "simeq" => " ≃ ",
        "cong" => " ≅ ",
        "equiv" => " ≡ ",
        "propto" => " ∝ ",
        "in" => " ∈ ",
        "notin" => " ∉ ",
        "ni" => " ∋ ",
        "subset" => " ⊂ ",
        "subseteq" => " ⊆ ",
        "supset" => " ⊃ ",
        "supseteq" => " ⊇ ",
        "cup" => " ∪ ",
        "cap" => " ∩ ",
        "setminus" => " ∖ ",
        "emptyset" | "varnothing" => "∅",
        "forall" => "∀",
        "exists" => "∃",
        "nexists" => "∄",
        "neg" | "lnot" => "¬",
        "land" | "wedge" => " ∧ ",
        "lor" | "vee" => " ∨ ",
        "to" | "rightarrow" => " → ",
        "leftarrow" | "gets" => " ← ",
        "leftrightarrow" => " ↔ ",
        "Rightarrow" | "implies" => " ⇒ ",
        "Leftarrow" => " ⇐ ",
        "Leftrightarrow" | "iff" => " ⇔ ",
        "mapsto" => " ↦ ",
        "uparrow" => "↑",
        "downarrow" => "↓",
        "infty" => "∞",
        "partial" => "∂",
        "nabla" => "∇",
        "sum" => "∑",
        "prod" => "∏",
        "coprod" => "∐",
        "int" => "∫",
        "iint" => "∬",
        "iiint" => "∭",
        "oint" => "∮",
        "bigcup" => "⋃",
        "bigcap" => "⋂",
        "angle" => "∠",
        "perp" => " ⊥ ",
        "parallel" => " ∥ ",
        "mid" => " ∣ ",
        "triangle" => "△",
        "degree" => "°",
        "prime" => "′",
        "ell" => "ℓ",
        "hbar" => "ℏ",
        "Re" => "ℜ",
        "Im" => "ℑ",
        "aleph" => "ℵ",
        "ldots" | "dots" | "dotsc" | "dotsb" => "…",
        "cdots" => "⋯",
        "vdots" => "⋮",
        "ddots" => "⋱",
        "langle" => "⟨",
        "rangle" => "⟩",
        "lfloor" => "⌊",
        "rfloor" => "⌋",
        "lceil" => "⌈",
        "rceil" => "⌉",
        "vert" | "lvert" | "rvert" => "|",
        "Vert" | "lVert" | "rVert" => "‖",
        "lbrace" => "{",
        "rbrace" => "}",
        "colon" => ":",
        "checkmark" => "✓",
        "dagger" => "†",
        "S" => "§",
        "%" => "%",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_math_reads_as_unicode() {
        assert_eq!(unicode(r"x^2 + y^2 = r^2"), "x² + y² = r²");
        assert_eq!(unicode(r"\alpha_i \le \beta_{ij}"), "αᵢ ≤ βᵢⱼ");
        assert_eq!(unicode(r"\frac{a+b}{2}"), "(a + b)/2");
        assert_eq!(unicode(r"\frac{1}{n}"), "1/n");
        assert_eq!(unicode(r"\sqrt{n+1}"), "√(n + 1)");
        assert_eq!(unicode(r"b^2-4ac"), "b² − 4ac");
        assert_eq!(unicode(r"x^{-1} = -y"), "x⁻¹ = −y");
        assert_eq!(unicode(r"\sqrt[3]{x}"), "∛x");
        assert_eq!(unicode(r"\mathbb{R}^n"), "ℝⁿ");
        assert_eq!(unicode(r"\text{if } x > 0"), "if x > 0");
        assert_eq!(unicode(r"\sum_{i=1}^{n} i"), "∑ᵢ₌₁ⁿ i");
        assert_eq!(unicode(r"\lim_{x \to 0} f(x)"), "lim_(x→0) f(x)");
        assert_eq!(unicode(r"e^{i\pi} = -1"), "e^(iπ) = −1");
        assert_eq!(unicode(r"f(x, y) = \sin x"), "f(x, y) = sin x");
        // A comma between digits groups one number, as written.
        assert_eq!(unicode("x = 1,234,567"), "x = 1,234,567");
        assert_eq!(unicode(r"1{,}234 + 1, 2"), "1,234 + 1, 2");
        assert_eq!(unicode(r"\hat{x}"), "x\u{302}");
        assert_eq!(unicode(r"\left( x \right)"), "(x)");
        assert_eq!(unicode(r"O(n \log n)"), "O(n log n)");
        assert_eq!(unicode(r"\$5"), "$5");
        // Something unknown keeps its source.
        assert_eq!(unicode(r"\foo x"), r"\foo x");
    }

    /// A mixed number stays one (`2\frac12` is not 21/2), a fraction before a factor keeps its
    /// own denominator, and either spelling of a fraction is drawn.
    #[test]
    fn a_fraction_keeps_apart_from_its_neighbours() {
        assert_eq!(unicode(r"2\frac12"), "2 1/2");
        assert_eq!(unicode(r"3\tfrac14 + 1"), "3 1/4 + 1");
        assert_eq!(unicode(r"2 \frac{1}{2}"), "2 1/2");
        assert_eq!(unicode(r"\frac12x"), "(1/2)x");
        assert_eq!(unicode(r"\frac{1}{2} \pi r^2"), "(1/2)πr²");
        assert_eq!(unicode(r"2\frac12\frac13"), "2 (1/2)1/3");
        assert_eq!(unicode(r"x^{\frac12} = \frac12"), "x^(1/2) = 1/2");
        assert_eq!(unicode(r"\frac12 \cdot 3"), "1/2 · 3");
        for tex in [r"2\frac12", r"3\tfrac14", r"\dfrac{1}{2}", r"\binom52"] {
            assert!(lossy(tex, &unicode(tex)), "{tex}");
        }
    }

    /// Degrees read as degrees, and a script Unicode has no character for is drawn.
    #[test]
    fn degrees_and_capital_exponents_keep_their_shape() {
        assert_eq!(unicode(r"25^\circ\text{C}"), "25°C");
        assert_eq!(unicode(r"90^{\circ} - x"), "90° − x");
        assert_eq!(unicode(r"f \circ g"), "f∘g");
        assert!(!lossy(r"25^\circ", &unicode(r"25^\circ")));
        for tex in ["2^N", "x_A", "2^{AB}"] {
            assert!(lossy(tex, &unicode(tex)), "{tex}");
        }
    }

    /// Inline math is drawn only where its Unicode form loses its shape, smaller than the
    /// display formula, its baseline inside the image.
    #[test]
    fn inline_math_is_drawn_where_unicode_cannot_say_it() {
        let shows = |tex: &str| lossy(tex, &unicode(tex));
        assert!(shows(r"e^{i\pi} + 1 = 0") && shows(r"\frac{a+b}{c}") && shows(r"\sqrt{x+1}"));
        assert!(!shows("x^2") && !shows(r"\alpha + \beta") && !shows("a_1"));
        let ink = gpui::black();
        let small = inline(r"\frac{a}{b}", ink).expect("drawn");
        let big = display(r"\frac{a}{b}", ink, INLINE_EM).expect("drawn");
        assert!(
            small.height < big.height,
            "{} < {}",
            small.height,
            big.height
        );
        assert!(small.ascent > 0. && small.ascent < small.height);
        assert!(inline(r"\frac{a", ink).is_none());
    }

    #[test]
    fn a_display_formula_draws_and_a_cut_one_does_not() {
        let ink = gpui::black();
        let f = display(r"\frac{-b \pm \sqrt{b^2-4ac}}{2a}", ink, 18.).expect("drawn");
        assert!(
            f.width > 40. && f.height > 30.,
            "{} x {}",
            f.width,
            f.height
        );
        let svg = String::from_utf8_lossy(f.image.bytes());
        assert!(
            svg.contains("<path") && !svg.contains("<text"),
            "glyphs as outlines"
        );
        assert!(display(r"\frac{a", ink, 18.).is_none());
        // Rasterized at twice the design size: the SVG's pt size is 3/4 of that in px.
        let pt: f32 = svg
            .split(r#"width=""#)
            .nth(1)
            .and_then(|w| w.split('p').next())
            .and_then(|w| w.parse().ok())
            .expect("a width in pt");
        assert!(
            (pt * 4. / 3. - 2. * f.width).abs() < 2.,
            "{pt} pt for {} px",
            f.width
        );
        // Too big to draw: the reply shows the source.
        assert!(display(r"\rule{600em}{600em}", ink, 18.).is_none());
        assert!(display(r"\hspace{2000em}x", ink, 18.).is_none());
    }

    /// A chat with many formulas lays each out once, not all of them again on every frame.
    #[test]
    fn a_long_maths_chat_keeps_its_formulas() {
        let draw = |n: usize| inline(&format!(r"\frac{{{n}}}{{7}}"), gpui::black()).expect("drawn");
        let first = draw(0);
        (1..600).for_each(|n| drop(draw(n)));
        assert!(Arc::ptr_eq(&first.image, &draw(0).image));
        // Past the limit only the oldest go.
        let svg = vec![0; MAX_DRAWN / 4];
        let big = Formula {
            image: Arc::new(Image::from_bytes(ImageFormat::Svg, svg)),
            ..first
        };
        let mut drawn = Drawn::default();
        let key = |n: u32| (String::new(), n, 0, false);
        (0..6).for_each(|n| drawn.keep(key(n), big.clone()));
        assert!((0..6).all(|n| drawn.formulas.contains_key(&key(n)) == (n >= 2)));
        assert_eq!((drawn.order.len(), drawn.bytes), (4, MAX_DRAWN));
    }

    /// Nesting thousands deep would overflow the stack (Windows' main thread has 1 MB); past
    /// `MAX_DEPTH` the source stays as written.
    #[test]
    fn deep_inline_math_stops_converting() {
        let deep =
            |open: &str, close: &str| format!("{}x{}", open.repeat(5000), close.repeat(5000));
        let run = |tex: String| {
            std::thread::Builder::new()
                .stack_size(256 << 10)
                .spawn(move || unicode(&tex))
                .expect("a thread")
                .join()
                .expect("no overflow")
        };
        // No overflow, and the innermost source is still there.
        assert!(run(deep("{", "}")).contains('x'));
        assert!(run("^".repeat(5000) + "x").contains('x'));
        assert!(run(r"\frac1".repeat(5000) + "x").contains('x'));
        assert!(run(r"\sqrt{".repeat(5000) + "x").contains('x'));
    }
}
