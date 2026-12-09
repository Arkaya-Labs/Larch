//! Names in memory lines, for name-aware recall (`memory_links`): who and what each fact and
//! daily note line mentions, and the roles lines give them ("my sister Ines" makes "sister" a name
//! of Ines). Rules, no model: capitalised runs and the words before them, measured in
//! bench/agent/memory-links/README.md (that set and its five held-out sets).
//!
//! Derived from the index's own rows at each recall, never stored, so an edit, a forget or an
//! undo needs nothing more.
// ponytail: extracted per recall from every fact and note row: 52 ms a recall at 5,000 facts, 200
// ms at 20,000 (plain recall 22 and 88); keep a table in index.sqlite past about 20,000 lines

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    sync::LazyLock,
};

use regex::Regex;

use super::capture::SAID_LINE;

/// Words just before a name that are no role of it: "my trip to Porto", "the user's flight from
/// London", "my lunch with Priya". Any other word there is one ("my cousin Dev", "the user's
/// flatmate Sol"): a fixed list of roles missed most of a set worded as capture saves facts.
const NOT_ROLES: [&str; 24] = [
    "to", "from", "with", "at", "in", "on", "for", "of", "by", "and", "or", "about", "near",
    "into", "via", "is", "was", "are", "called", "named", "user", "own", "than", "like",
];
/// Capitalised words that start a sentence or name a day or a currency, not someone. Other
/// sentence starts ("Dinner with Ines", "Boiler pressure dropped") are told apart from names by
/// `Graph::of`.
const SKIP: [&str; 19] = [
    "My",
    "Our",
    "The",
    "I",
    "A",
    "An",
    "In",
    "On",
    "At",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
    "EUR",
    "USD",
    "GBP",
];
/// Words any question says, besides `ASKS_ALL`'s: what a person's lines are not ranked by. A
/// small memory has few lines with "does" (one `Said: "tom next door does IT"`), so search ranks
/// it above "train" in "which train does my husband take".
const ASKS: [&str; 30] = [
    "what", "when", "where", "which", "who", "whom", "why", "how", "does", "did", "are", "was",
    "were", "be", "been", "am", "a", "an", "in", "at", "to", "for", "from", "by", "it", "its",
    "this", "that", "get", "your",
];
/// Words a query asks for everything about someone with, besides their name or role: "tell me
/// everything I know about my sister", "my history with Dr Hale".
const ASKS_ALL: [&str; 28] = [
    "tell",
    "me",
    "everything",
    "all",
    "i",
    "know",
    "about",
    "my",
    "our",
    "the",
    "what",
    "do",
    "you",
    "have",
    "on",
    "anything",
    "history",
    "of",
    "with",
    "remember",
    "show",
    "list",
    "things",
    "s",
    "is",
    "there",
    "a",
    "us",
];
const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const TITLES: [&str; 4] = ["dr", "mr", "mrs", "ms"];
/// A name: an optional title, a capitalised word ("Élodie" too), then capitalised words or whole
/// numbers ("Edith's 92nd birthday" names Edith).
const NAME: &str = r"(?:(?:Dr|Mr|Mrs|Ms) )?\p{Lu}[\w'’-]*(?: (?:\p{Lu}[\w'’-]*|\d+\b))*";

static NAMES: LazyLock<Regex> = LazyLock::new(|| Regex::new(NAME).expect("a valid pattern"));
/// "my sister Ines", "my manager at Calder Works is Priya Raman", "Biscuit's vet is Dr Moreau",
/// "my GP is Dr Hale": a lowercase word or an acronym.
static ROLE_BEFORE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"\b(?:[Mm]y|[Oo]ur|'s) ([a-z][\w-]*|[A-Z]{{2,}})(?: at [A-Z][\w ]*? is| is)? ({NAME})"
    ))
    .expect("a valid pattern")
});
/// "the dentist is Dr Okafor": after "the", only with "is", as "the new Kindle" names no role.
static ROLE_THE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"\b[Tt]he ([a-z][\w-]*|[A-Z]{{2,}})(?: at [A-Z][\w ]*?)? is ({NAME})"
    ))
    .expect("a valid pattern")
});
/// "my best friend Kai", "the user's physical therapist is Lucia Brandt", "the user's line
/// manager at Halyard Systems is Owen Thackeray": a word between, and both words are a role too.
/// Its own pattern, as one optional word in `ROLE_BEFORE` would read "my manager at Calder Works"
/// as "at" Calder Works.
static ROLE_BEFORE_ADJ: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"\b(?:[Mm]y|[Oo]ur|'s) ([a-z]+) ([a-z][\w-]*|[A-Z]{{2,}})(?: at [A-Z][\w ]*? is| is)? ({NAME})"
    ))
    .expect("a valid pattern")
});
/// "Marta Silva in flat 1 is our neighbour", "Anna Kowal is my physio", "Fiona Walsh is the
/// user's accountant", and between commas, "Theo, my brother, works" (not "Called Tom, my phone
/// died"). Before "is", only a short phrase that starts with a preposition: "Tom thinks the
/// problem is my router" gives Tom no role.
static ROLE_AFTER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"({NAME})(?:(?: (?:in|at|from|of|on|by|near|across)(?: [\w'’-]+){{1,3}})? is |, )(?:my|our|the user's) ([a-z][\w-]*|[A-Z]{{2,}})(,)?"
    ))
    .expect("a valid pattern")
});
/// A daily note line's time and chat ("- 08:42Z chat <id>: "), or a captured fact's words before
/// the user's (`Said: "`). A note's tool and path stay: they are lowercase, and a `remember`
/// note's text comes where a path would ("remember My sister Ines lives in Porto: <slug>").
static PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"^(?:- \d\d:\d\dZ chat [\d-]+: |Said: ")"#).expect("a valid pattern")
});

fn skip(word: &str) -> bool {
    SKIP.contains(&word) || MONTHS.contains(&word)
}

/// A name's identity: its words, lowercase, without a title or a possessive.
fn norm(name: &str) -> String {
    let words: Vec<String> = (name.split(|c: char| !c.is_alphanumeric()))
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect();
    (words.iter().enumerate())
        .filter(|(i, w)| !TITLES.contains(&w.as_str()) && !(*i > 0 && *w == "s"))
        .map(|(_, w)| w.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

/// The names `text` mentions, as written: capitalised runs without a leading sentence word, and
/// none with a date or a number after its first word. A run that starts a sentence loses its first
/// word unless `known` has it as a name elsewhere, it is a title, or it is a possessive ("Called
/// Tom" names Tom, "Edith's" stays); a lone word left with nothing is no name ("Dinner with Ines").
fn names_in(text: &str, known: &HashSet<String>) -> Vec<String> {
    let mut out = Vec::new();
    for m in NAMES.find_iter(text) {
        let mut words: Vec<&str> = m.as_str().split(' ').skip_while(|w| skip(w)).collect();
        let Some(first) = words.first() else {
            continue;
        };
        let skipped = m.as_str().len() - words.join(" ").len();
        if starts(text, m.start() + skipped)
            && !TITLES.contains(&first.to_lowercase().as_str())
            && !first.ends_with("'s")
            && !first.ends_with("’s")
            && !known.contains(&norm(first))
        {
            words.remove(0);
        }
        let Some(first) = words.first() else {
            continue;
        };
        if first.starts_with(|c: char| c.is_ascii_digit())
            || words[1..]
                .iter()
                .any(|w| skip(w) || w.chars().all(|c| c.is_ascii_digit()))
        {
            continue;
        }
        out.push(words.join(" "));
    }
    out
}

/// Whether `at` starts a sentence of `text`: its start, or after a full stop, colon or quote.
fn starts(text: &str, at: usize) -> bool {
    let before = text[..at].trim_end();
    before.is_empty() || before.ends_with(['.', '!', '?', ':', '"', '“'])
}

/// The names `text` says where no sentence starts, and the names a role is given: what tells
/// "Ines" in "Ines was born" from "Dinner" in "Dinner with Ines". A run that starts a sentence
/// counts from its second word ("Called Tom" knows Tom, not "called").
fn known_in(text: &str, known: &mut HashSet<String>) {
    for m in NAMES.find_iter(text) {
        let words: Vec<&str> = m.as_str().split(' ').skip_while(|w| skip(w)).collect();
        let skipped = m.as_str().len() - words.join(" ").len();
        let from = usize::from(starts(text, m.start() + skipped));
        known.extend(
            words
                .iter()
                .skip(from)
                .map(|w| norm(w))
                .filter(|w| !w.is_empty()),
        );
    }
    for (name, _) in role_after(text) {
        known.extend(name.split(' ').map(norm).filter(|w| !w.is_empty()));
    }
}

/// `ROLE_AFTER`'s (name, role) pairs: one between commas needs its closing comma.
fn role_after(text: &str) -> impl Iterator<Item = (&str, String)> {
    ROLE_AFTER.captures_iter(text).filter_map(|c| {
        let (whole, name) = (c.get(0)?.as_str(), c.get(1)?.as_str());
        let between = &whole[name.len()..];
        let closed = !between.starts_with(", ") || between.contains(" is ") || c.get(3).is_some();
        closed.then(|| (name, c[2].to_lowercase()))
    })
}

/// One person, pet, place or thing: the names it is written as, then the roles lines give it.
#[derive(Debug, Default)]
struct Node {
    names: Vec<String>,
    roles: Vec<String>,
}

/// The names of a set of lines, and which lines mention which.
#[derive(Debug, Default)]
pub(crate) struct Graph {
    nodes: Vec<Node>,
    /// Each line's key (its index row's path and line) and the nodes it mentions.
    lines: Vec<((String, u32), Vec<usize>)>,
    /// Each name, as `norm` has it, and its node: a scan of every node per name took 2 s a
    /// recall at 5,000 facts.
    whole: HashMap<String, usize>,
    /// The first word of each name, and its node: for a short form ("Bern").
    firsts: HashMap<String, usize>,
    /// For each word, the names of more than one word in all the lines that it starts or ends:
    /// "Priya" joins "Priya Raman" only when no other name starts or ends with Priya.
    longer: HashMap<String, BTreeSet<String>>,
    /// The first word of every name in all the lines, as `norm` has it, and the names of more
    /// than one word it starts: "Anne" starts two people when "Anne Smith" and "Anne Jones" are
    /// both there.
    corpus: BTreeMap<String, BTreeSet<String>>,
    /// Each one-word name the lines also write in lowercase, but in the user's own words
    /// (`Said:`), typed as it came: "bill" in "the electricity bill", so a lowercase query's
    /// "bill" is no Bill.
    lower: HashSet<String>,
}

impl Graph {
    /// The graph of `rows`: (path, line, text) of fact and daily note rows, in any order, with
    /// the same result for any order.
    pub(crate) fn of<'a>(rows: impl IntoIterator<Item = (&'a str, u32, &'a str)>) -> Graph {
        let mut g = Graph::default();
        let raw: Vec<(&str, u32, &str)> = rows.into_iter().collect();
        let rows: Vec<(&str, u32, &str)> = (raw.iter())
            .map(|&(p, l, t)| (p, l, PREFIX.find(t).map_or(t, |m| &t[m.end()..])))
            .collect();
        let mut known = HashSet::new();
        for (_, _, text) in &rows {
            known_in(text, &mut known);
        }
        // Every line's names, so a name joins by all the names there are, not those seen first.
        let names: Vec<Vec<String>> = rows.iter().map(|(_, _, t)| names_in(t, &known)).collect();
        for name in names.iter().flatten() {
            let key = norm(name);
            let w: Vec<&str> = key.split(' ').collect();
            let starts = g.corpus.entry(w[0].to_owned()).or_default();
            if w.len() > 1 {
                starts.insert(key.clone());
                for end in [w[0], w[w.len() - 1]] {
                    g.longer
                        .entry(end.to_owned())
                        .or_default()
                        .insert(key.clone());
                }
            }
        }
        for ((path, line, text), found) in rows.into_iter().zip(names) {
            let mut ids = Vec::new();
            for name in found {
                if let Some(id) = g.node(&name)
                    && !ids.contains(&id)
                {
                    ids.push(id);
                }
            }
            let mut roles: Vec<(String, &str)> = (ROLE_BEFORE.captures_iter(text))
                .chain(ROLE_THE.captures_iter(text))
                .map(|c| (c[1].to_lowercase(), c.get(2).map_or("", |m| m.as_str())))
                .chain(role_after(text).map(|(name, role)| (role, name)))
                .collect();
            for c in ROLE_BEFORE_ADJ.captures_iter(text) {
                let (word, role) = (c[1].to_lowercase(), c[2].to_lowercase());
                let name = c.get(3).map_or("", |m| m.as_str());
                if !NOT_ROLES.contains(&word.as_str()) && !NOT_ROLES.contains(&role.as_str()) {
                    roles.push((format!("{word} {role}"), name));
                }
                roles.push((role, name));
            }
            for (role, name) in roles {
                if !NOT_ROLES.contains(&role.as_str())
                    && let Some(id) = g.node(name)
                    && !g.nodes[id].roles.contains(&role)
                {
                    g.nodes[id].roles.push(role);
                }
            }
            g.lines.push(((path.to_owned(), line), ids));
        }
        // Only the words of a one-word name: every word of every line took a third of a recall.
        for (_, _, text) in raw.iter().filter(|(_, _, t)| !t.starts_with(SAID_LINE)) {
            for w in text.split(|c: char| !c.is_alphanumeric()) {
                if w.starts_with(char::is_lowercase)
                    && g.whole.contains_key(w)
                    && !g.lower.contains(w)
                {
                    g.lower.insert(w.to_owned());
                }
            }
        }
        g
    }

    /// Adds `rows`, (path, line, text) of ledger rows, as lines that mention the names the graph
    /// has (`find`): a payee joins the person or company a fact or note names, and makes no name,
    /// role or alias of its own, so a payment never changes who the other lines are about.
    pub(crate) fn join<'a>(&mut self, rows: impl IntoIterator<Item = (&'a str, u32, &'a str)>) {
        let known = HashSet::new();
        for (path, line, text) in rows {
            let mut ids = Vec::new();
            for name in names_in(text, &known) {
                if let Some(id) = self.find(&norm(&name))
                    && !ids.contains(&id)
                {
                    ids.push(id);
                }
            }
            if !ids.is_empty() {
                self.lines.push(((path.to_owned(), line), ids));
            }
        }
    }

    /// The node the name `key` (as `norm` has it) is already. A one-word name and the one longer
    /// name in all the lines that it starts or ends are one ("Priya", "Priya Raman"; "Dr Vance",
    /// "Dr Imogen Vance"); a word two longer names share joins neither, and they stay apart
    /// ("Harbour", "Harbour Mutual", "Harbour Lettings").
    fn find(&self, key: &str) -> Option<usize> {
        let (first, last) = (key.split(' ').next()?, key.rsplit(' ').next()?);
        let only = |word: &str| {
            let names = self.longer.get(word)?;
            (names.len() == 1).then(|| names.first()).flatten()
        };
        let found = if let Some(&id) = self.whole.get(key) {
            Some(id)
        } else if !key.contains(' ') {
            only(key).and_then(|long| self.whole.get(long).copied())
        } else {
            [first, last]
                .into_iter()
                .filter(|w| only(w).is_some_and(|long| long == key))
                .find_map(|w| self.whole.get(w).copied())
        };
        found.or_else(|| self.short_form(key, first))
    }

    /// The node `name` is (`find`), made when new.
    fn node(&mut self, name: &str) -> Option<usize> {
        let key = norm(name);
        if key.is_empty() {
            return None;
        }
        let first = key.split(' ').next()?;
        let id = self.find(&key).unwrap_or_else(|| {
            self.nodes.push(Node::default());
            self.nodes.len() - 1
        });
        self.whole.entry(key.clone()).or_insert(id);
        self.firsts.entry(first.to_owned()).or_insert(id);
        if !self.nodes[id].names.iter().any(|n| n == name) {
            self.nodes[id].names.push(name.to_owned());
        }
        Some(id)
    }

    /// The node a short form joins: a one-word name of 3 letters or more and the one name in all
    /// the lines whose first word it starts ("Bern", "Bernadette"), in either order. A short form
    /// two names start ("Dan": Daniel, Danielle) stays its own, and so does one whose longer first
    /// word is two people's ("Ann": Anne Smith, Anne Jones).
    fn short_form(&self, key: &str, first: &str) -> Option<usize> {
        let only = |short: &str| {
            let mut longer = (self.corpus.range(short.to_owned()..))
                .take_while(|(w, _)| w.starts_with(short))
                .filter(|(w, _)| w.as_str() != short);
            let (word, people) = longer.next().filter(|_| longer.next().is_none())?;
            (people.len() <= 1).then_some(word)
        };
        let long = |short: &str| short.chars().count() >= 3;
        if !key.contains(' ')
            && long(key)
            && let Some(id) = only(key).and_then(|w| self.firsts.get(w))
        {
            return Some(*id);
        }
        (first.char_indices())
            .map(|(i, _)| &first[..i])
            .filter(|p| long(p) && only(p).is_some_and(|w| w == first))
            .find_map(|p| self.whole.get(p).copied())
    }

    /// Who `query` names, word for word ("my sister" says Ines's role).
    pub(crate) fn said(&self, query: &str) -> Said {
        let raw: Vec<&str> = (query.split(|c: char| !c.is_alphanumeric()))
            .filter(|w| !w.is_empty())
            .collect();
        let q: Vec<String> = raw.iter().map(|w| w.to_lowercase()).collect();
        // A name as `norm` has it: "Edith's" is said by "Edith", "Dr Hale" by "Hale". In a query
        // with any capital, a name is said only capitalised: "Will", not "When will my passport
        // expire". A query all in lowercase, or a query's first word, says a one-word name only
        // if the lines never write it in lowercase: "when is the electricity bill due" names no
        // Bill when a line says "the electricity bill".
        let cased = query.chars().any(char::is_uppercase);
        let lower_ok = |i: usize, words: usize| words > 1 || !self.lower.contains(&q[i]);
        // Where in `q` a name or role is said: (start, words).
        let spans = |name: &str, role: bool| -> Vec<(usize, usize)> {
            let name = norm(name);
            let w: Vec<&str> = name.split(' ').filter(|w| !w.is_empty()).collect();
            if w.is_empty() || w.len() > q.len() {
                return Vec::new();
            }
            (0..=q.len() - w.len())
                .filter(|&i| {
                    q[i..i + w.len()] == w[..]
                        && (role
                            || if cased {
                                raw[i].starts_with(char::is_uppercase)
                                    && (i > 0 || lower_ok(i, w.len()))
                            } else {
                                lower_ok(i, w.len())
                            })
                })
                .map(|i| (i, w.len()))
                .collect()
        };
        let said_at: Vec<(usize, Vec<(usize, usize)>)> = (0..self.nodes.len())
            .map(|i| {
                let n = &self.nodes[i];
                let at = (n.names.iter().flat_map(|a| spans(a, false)))
                    .chain(n.roles.iter().flat_map(|r| spans(r, true)))
                    .collect();
                (i, at)
            })
            .filter(|(_, at): &(usize, Vec<_>)| !at.is_empty())
            .collect();
        // A name said only inside a longer one is not said: "Dan Ross" does not name Dan.
        let inside = |&(s, n): &(usize, usize), other: usize| {
            (said_at.iter()).any(|(j, at)| {
                *j != other && at.iter().any(|&(t, m)| m > n && t <= s && s + n <= t + m)
            })
        };
        let spoken: Vec<(usize, Vec<(usize, usize)>)> = (said_at.iter())
            .map(|(i, at)| (*i, at.iter().filter(|s| !inside(s, *i)).copied().collect()))
            .filter(|(_, at): &(usize, Vec<_>)| !at.is_empty())
            .collect();
        let named: Vec<usize> = spoken.iter().map(|(i, _)| *i).collect();
        // The words left once the names are read, and "my" before one and the "s" of "'s" after
        // one: every question says "my" and so does every captured fact's `Said:` line.
        let mut used = vec![false; q.len()];
        for &(s, n) in spoken.iter().flat_map(|(_, at)| at) {
            used[s..s + n].fill(true);
            if s > 0 && ["my", "our", "the"].contains(&q[s - 1].as_str()) {
                used[s - 1] = true;
            }
            if q.get(s + n).is_some_and(|w| w == "s") {
                used[s + n] = true;
            }
        }
        let rest = (raw.iter().zip(&q).zip(used))
            .filter(|((_, w), u)| {
                !u && !ASKS.contains(&w.as_str()) && !ASKS_ALL.contains(&w.as_str())
            })
            .map(|((w, _), _)| *w)
            .collect::<Vec<_>>()
            .join(" ");
        let said: Vec<String> = (named.iter())
            .flat_map(|&i| self.nodes[i].names.iter().chain(&self.nodes[i].roles))
            .flat_map(|a| a.split(|c: char| !c.is_alphanumeric()))
            .map(str::to_lowercase)
            .collect();
        let all = !named.is_empty()
            && (q.iter()).all(|w| said.contains(w) || ASKS_ALL.contains(&w.as_str()));
        Said { named, all, rest }
    }

    /// The lines that mention who `said` names, rarest names first, then by `rank` (lower is
    /// better), then fewest other names, then by key.
    pub(crate) fn lines<K: Ord>(
        &self,
        said: &Said,
        rank: impl Fn(&(String, u32)) -> K,
    ) -> Vec<(String, u32)> {
        let named = &said.named;
        let idf = self.idf();
        // Each line's score, and how many names it says besides the query's: of equal lines, the
        // ones about them alone come first ("Ines was born on 14 March" before a note that also
        // names Porto and a street).
        let found = (self.lines.iter())
            .filter_map(|(key, ids)| {
                let s: f64 = ids
                    .iter()
                    .filter(|i| named.contains(i))
                    .map(|&i| idf(i))
                    .sum();
                let others = ids.iter().filter(|i| !named.contains(i)).count();
                (s > 0.0).then(|| (s, rank(key), others, key))
            })
            .collect();
        best_first(found)
    }

    /// The lines that share a name with the seeds, none of them a seed: `seed` gives a seed
    /// line's place (0 is the best). A shared name counts its rarity divided by one more than its
    /// seed's place, so a line about whom the best seed names comes first ("Boiler quote from
    /// Tomasz Nowak" leads to "Tomasz Nowak, phone 07700 900417"); then by `rank`, then fewest
    /// names, then by key.
    pub(crate) fn neighbours<K: Ord>(
        &self,
        seed: impl Fn(&(String, u32)) -> Option<usize>,
        rank: impl Fn(&(String, u32)) -> K,
    ) -> Vec<(String, u32)> {
        let idf = self.idf();
        let seeds: Vec<(usize, &[usize])> = (self.lines.iter())
            .filter_map(|(key, ids)| seed(key).map(|at| (at, ids.as_slice())))
            .collect();
        let found = (self.lines.iter())
            .filter(|(key, _)| seed(key).is_none())
            .filter_map(|(key, ids)| {
                let s: f64 = (seeds.iter())
                    .map(|(at, names)| {
                        let shared = ids.iter().filter(|i| names.contains(i));
                        shared.map(|&i| idf(i)).sum::<f64>() / (at + 1) as f64
                    })
                    .sum();
                (s > 0.0).then(|| (s, rank(key), ids.len(), key))
            })
            .collect();
        best_first(found)
    }

    /// How rare a node's name is over all the lines: above 0 even for a name every line says, so
    /// one line about one person is found.
    fn idf(&self) -> impl Fn(usize) -> f64 {
        let mut df: HashMap<usize, usize> = HashMap::new();
        for (_, ids) in &self.lines {
            for &id in ids {
                *df.entry(id).or_default() += 1;
            }
        }
        let total = self.lines.len() as f64;
        move |id| (1.0 + total / *df.get(&id).unwrap_or(&1) as f64).ln()
    }
}

/// The keys of (score, rank, names, key), highest score first, then lowest rank, then fewest
/// names, then by key.
fn best_first<K: Ord>(mut found: Vec<(f64, K, usize, &(String, u32))>) -> Vec<(String, u32)> {
    found.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(b.3))
    });
    found.into_iter().map(|(_, _, _, k)| k.clone()).collect()
}

/// Who a query names, as `Graph::said` reads it.
#[derive(Debug)]
pub(crate) struct Said {
    /// The nodes it names.
    pub named: Vec<usize>,
    /// Whether it asks for everything about them, saying nothing but their names and `ASKS_ALL`
    /// words.
    pub all: bool,
    /// Its words that name no one and are no `ASKS` or `ASKS_ALL` word: what to rank their
    /// lines by.
    pub rest: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(lines: &[&str]) -> Graph {
        Graph::of(
            lines
                .iter()
                .enumerate()
                .map(|(i, t)| ("f", i as u32 + 1, *t)),
        )
    }

    fn found(g: &Graph, q: &str) -> Vec<u32> {
        let said = g.said(q);
        g.lines(&said, |_| 0).into_iter().map(|(_, l)| l).collect()
    }

    #[test]
    fn a_role_names_the_lines_that_only_say_the_name() {
        let g = graph(&[
            "My sister Ines lives at 4 Rua das Flores, Porto",
            "Ines was born on 14 March 1991",
            "The bins go out on Tuesday night",
        ]);
        assert_eq!(found(&g, "When is my sister's birthday?"), [2, 1]);
        assert!(!g.said("When is my sister's birthday?").all);
        assert!(g.said("Tell me everything about my sister.").all);
        assert!(g.said("my history with Ines").all);
        assert!(!g.said("everything about the bins").all);
    }

    #[test]
    fn each_role_shape_is_read() {
        let g = graph(&[
            "Our dog Biscuit is a four-year-old beagle",
            "My manager at Calder Works is Priya Raman",
            "Marta Silva in flat 1 is our neighbour and has a spare key",
            "Biscuit's vet is Dr Moreau at Southside Vets",
            "Anna Kowal is my physio",
            "My GP is Dr Hale",
        ]);
        assert_eq!(found(&g, "our dog"), [1, 4]);
        assert_eq!(found(&g, "my manager"), [2]);
        assert_eq!(found(&g, "the neighbour"), [3]);
        assert_eq!(found(&g, "the vet"), [4]);
        assert_eq!(found(&g, "my physio"), [5]);
        assert_eq!(found(&g, "What did my GP say?"), [6]);
    }

    #[test]
    fn any_role_word_is_read_as_capture_words_facts() {
        let g = graph(&[
            "The user's cousin Dev Malhotra lives in Leeds.",
            "Dev is a structural engineer at Arup.",
            "Sol is vegan.",
            "Said: \"my flatmate Sol pays the internet\"",
            "Theo, my brother, works as a pilot",
            "Fiona Walsh is the user's accountant.",
            "My trip to Porto is in June",
            "My best friend Kai Lund runs a bakery",
            "The user's physical therapist is Lucia Brandt",
            "Dr Brandt says no running until April",
        ]);
        assert_eq!(found(&g, "Where does my cousin work?"), [1, 2]);
        assert_eq!(found(&g, "What does my flatmate eat?"), [3, 4]);
        assert_eq!(found(&g, "my brother"), [5]);
        assert_eq!(found(&g, "my accountant"), [6]);
        assert!(found(&g, "a flight to Paris").is_empty());
        assert_eq!(found(&g, "my best friend"), [8]);
        assert_eq!(found(&g, "my physical therapist"), [9, 10]);
    }

    #[test]
    fn common_words_and_sentence_starts_are_no_names() {
        let g = graph(&[
            "Lunch with Will at the pub",
            "Passport expires on 3 May 2027",
            "Called Tom, my phone died",
            "I bought the new Kindle",
            "My sister Élodie lives in Lyon",
        ]);
        assert!(found(&g, "When will my passport expire?").is_empty());
        assert_eq!(found(&g, "What did Will say?"), [1]);
        assert_eq!(found(&g, "what did will say"), [1]);
        assert!(found(&g, "Where is my phone?").is_empty());
        assert_eq!(found(&g, "What did Tom say?"), [3]);
        assert!(found(&g, "Anything new?").is_empty());
        assert_eq!(found(&g, "my sister"), [5]);
    }

    #[test]
    fn a_word_the_lines_write_in_lowercase_is_no_name_in_a_lowercase_query() {
        let g = graph(&[
            "Lunch with Bill at the pub",
            "The electricity bill is due on the 28th",
            "Drinks with Will on Friday",
            "My passport will expire in June",
        ]);
        assert!(found(&g, "when is the electricity bill due").is_empty());
        assert!(found(&g, "when will my passport expire").is_empty());
        assert!(found(&g, "Will my passport expire soon?").is_empty());
        assert_eq!(found(&g, "What did Bill say?"), [1]);
    }

    #[test]
    fn a_role_after_a_name_is_read_only_close_to_it() {
        let g = graph(&[
            "Tom thinks the problem is my router",
            "Tom is coming over on Saturday",
            "The router password is on the sticker",
            "Marta Silva in flat 1 is our neighbour",
        ]);
        assert!(found(&g, "What is wrong with my router?").is_empty());
        assert_eq!(found(&g, "our neighbour"), [4]);
    }

    #[test]
    fn names_join_the_same_whatever_the_order_of_the_lines() {
        let lines = [
            "Coffee with Dan",
            "Dan Ross fixed the gate",
            "Dan Smith owes me 20 pounds",
            "We chose Harbour",
            "Car insurance is with Harbour Mutual",
            "The rent is paid to Harbour Lettings",
        ];
        let mut reversed = lines;
        reversed.reverse();
        for (g, at) in [(graph(&lines), 0), (graph(&reversed), 7)] {
            let line = |n: u32| if at == 0 { n } else { at - n };
            assert_eq!(found(&g, "What did Dan Ross fix?"), [line(2)]);
            assert_eq!(found(&g, "Harbour Lettings"), [line(6)]);
        }
    }

    #[test]
    fn short_names_join_long_ones_but_long_ones_stay_apart() {
        let g = graph(&[
            "Priya signed off my annual leave",
            "My manager at Calder Works is Priya Raman",
            "Car insurance: chose Harbour Mutual",
            "The user's therapist is Dr Imogen Vance",
            "Dr Vance needs 48 hours' notice",
            "The user's sister-in-law Noor owns a bakery",
            "Noor can't stand coriander",
            "The user's aunt Bernadette lives in Swansea",
            "Bern's 75th birthday lunch is on 10 May",
            "The gate was fixed by Dan",
            "My cousins are Daniel Ross and Danielle Ross",
            "The rent is paid to Harbour Lettings",
        ]);
        assert_eq!(found(&g, "my manager"), [1, 2]);
        assert_eq!(found(&g, "Harbour Lettings"), [12]);
        assert_eq!(found(&g, "my therapist"), [4, 5]);
        assert_eq!(found(&g, "my sister-in-law"), [6, 7]);
        assert_eq!(found(&g, "my aunt"), [9, 8]);
        assert_eq!(found(&g, "Dan"), [10]);
    }

    #[test]
    fn a_short_form_whose_longer_first_word_is_two_people_joins_neither_in_any_order() {
        let (ann, smith, jones) = (
            "The dog is walked by Ann on Fridays",
            "Piano lessons are with Anne Smith",
            "The fence was fixed by Anne Jones",
        );
        for lines in [[ann, smith, jones], [smith, jones, ann]] {
            let g = graph(&lines);
            let texts = |q| -> Vec<&str> {
                (found(&g, q).into_iter())
                    .map(|l| lines[l as usize - 1])
                    .collect()
            };
            assert_eq!(texts("Anne Smith"), [smith], "{lines:?}");
            assert_eq!(texts("Anne Jones"), [jones], "{lines:?}");
            assert_eq!(texts("Ann"), [ann], "{lines:?}");
        }
    }

    #[test]
    fn dates_numbers_and_note_prefixes_are_no_names() {
        let g = graph(&[
            "- 08:42Z chat 1716885720000000000-3121: read_file notes/move.txt: Moving day is \
             Saturday 8 June",
            "Dentist: Tuesday 18 June at 10:30",
            "Boiler pressure dropped again. Dinner was late",
        ]);
        assert!(g.nodes.is_empty(), "{:?}", g.nodes);
        let g = graph(&[
            "Edith's 92nd birthday party is on 21 September",
            "- 20:14Z chat 1720555800000000000-7302: remember My sister Ines lives in Porto: \
             my-sister-ines-lives-in-porto",
        ]);
        assert_eq!(found(&g, "Edith"), [1]);
        assert_eq!(found(&g, "my sister"), [2]);
    }
}
