//! The MCP tools page's logic, with no UI: MCP Registry entries as cards, a card plus the user's
//! answers as the server to install, "add your own" input, what an install will run (secrets
//! hidden), and the tool-count warning. Ported from the web UI's `mcp-core.js`, with its tests.

use std::collections::BTreeMap;

use larch_app::contract::{McpServer, McpServerStatus, McpTransport};
use serde_json::{Value, json};

/// Past this many tools from enabled servers the tab warns: in the phase 0 bench each extra tool
/// made wrong picks more likely and the first token later.
pub const WARN_TOOLS: usize = 10;
pub const MANY_TOOLS: usize = 30;

/// Where an install answer goes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputKind {
    Header,
    Env,
    /// A package argument: positional, or named (`--flag value`).
    Arg {
        named: bool,
    },
}

/// One value an install asks for (an API key, a header, a package argument).
#[derive(Clone, Debug, PartialEq)]
pub struct Input {
    pub kind: InputKind,
    pub name: String,
    pub description: String,
    pub required: bool,
    pub secret: bool,
    /// Its default.
    pub value: String,
    /// What a header holds before and after the answer (`Bearer {key}`); empty for an answer sent
    /// as it is.
    pub around: (String, String),
}

impl Input {
    /// What is sent for `answer`: the answer in its place in the header's template, once when the
    /// user typed the words before it too. Empty when no answer is left to send.
    fn fill(&self, answer: &str) -> String {
        let (before, after) = &self.around;
        let word = before.trim();
        let mut answer = answer.trim();
        if !word.is_empty()
            && let Some((head, rest)) = answer.split_at_checked(word.len())
            && head.eq_ignore_ascii_case(word)
            // A key may start with the same letters ("bearer1"): the word ends where it does.
            && (rest.is_empty() || !before.ends_with(' ') || rest.starts_with(char::is_whitespace))
        {
            answer = rest.trim();
        }
        if answer.is_empty() {
            return String::new();
        }
        format!("{before}{answer}{after}")
    }
}

/// What a templated value holds around the part to fill in: `Bearer {key}` is ("Bearer ", "").
fn around(template: &str) -> Option<(String, String)> {
    let (before, rest) = template.split_once('{')?;
    let after = rest.rsplit_once('}').map_or("", |(_, after)| after);
    // A few write the part as a shell would: `Bearer ${KEY}`.
    let before = before.strip_suffix('$').unwrap_or(before);
    Some((before.to_owned(), after.to_owned()))
}

#[derive(Clone, Debug, PartialEq)]
pub enum OptionKind {
    /// A Streamable HTTP endpoint: nothing runs on this computer. `fixed`: the headers the
    /// registry gives a value, sent as they are.
    Remote {
        url: String,
        fixed: Vec<(String, String)>,
    },
    /// A package run with npx, uvx or docker.
    Local {
        registry_type: String,
        command: String,
        needs: String,
        package: Value,
    },
}

/// One way to install a card's server.
#[derive(Clone, Debug, PartialEq)]
pub struct InstallOption {
    pub kind: OptionKind,
    pub supported: bool,
    /// Why it is not supported.
    pub why: String,
    pub inputs: Vec<Input>,
}

/// A registry entry as the tab shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct Card {
    pub id: String,
    pub title: String,
    pub publisher: String,
    pub description: String,
    pub version: String,
    pub website: String,
    pub options: Vec<InstallOption>,
    pub installable: bool,
    /// One of [`suggested`]: works without a sign-in.
    pub suggested: bool,
}

impl Card {
    /// The first option this app can install.
    pub fn option(&self) -> Option<&InstallOption> {
        self.options.iter().find(|o| o.supported)
    }
}

struct Runner {
    command: &'static str,
    needs: &'static str,
    pre: &'static [&'static str],
}

fn runner(registry_type: &str) -> Option<Runner> {
    match registry_type {
        "npm" => Some(Runner {
            command: "npx",
            needs: "Node.js (npx)",
            pre: &["-y"],
        }),
        "pypi" => Some(Runner {
            command: "uvx",
            needs: "uv (uvx)",
            pre: &[],
        }),
        "oci" => Some(Runner {
            command: "docker",
            needs: "Docker",
            pre: &["run", "-i", "--rm"],
        }),
        _ => None,
    }
}

fn spec(registry_type: &str, p: &Value) -> String {
    let id = p["identifier"].as_str().unwrap_or_default();
    let version = p["version"].as_str().unwrap_or_default();
    match (registry_type, version.is_empty()) {
        (_, true) => id.to_owned(),
        ("npm", false) => format!("{id}@{version}"),
        ("pypi", false) => format!("{id}=={version}"),
        // An image that names a tag or digest already keeps it.
        ("oci", false)
            if id
                .rsplit('/')
                .next()
                .is_some_and(|last| last.contains([':', '@'])) =>
        {
            id.to_owned()
        }
        ("oci", false) => format!("{id}:{version}"),
        _ => id.to_owned(),
    }
}

/// `io.github.someone/server` → `someone`; `com.acme/x` → `acme`.
pub fn publisher(name: &str) -> String {
    let ns: Vec<&str> = name
        .split('/')
        .next()
        .unwrap_or_default()
        .split('.')
        .collect();
    match ns.as_slice() {
        ["io", "github", who, ..] if !who.is_empty() => (*who).to_owned(),
        [_, second, ..] => (*second).to_owned(),
        [first] => (*first).to_owned(),
        [] => String::new(),
    }
}

fn s(v: &Value) -> String {
    v.as_str().unwrap_or_default().to_owned()
}

/// The ways an entry can be installed: remote endpoints first (nothing runs here), then packages
/// this app knows how to run; SSE-only remotes and other package types are listed with the reason.
fn options(server: &Value) -> Vec<InstallOption> {
    let mut out = Vec::new();
    for r in server["remotes"].as_array().into_iter().flatten() {
        let http = r["type"] == "streamable-http";
        let fixed = (r["headers"].as_array().into_iter().flatten())
            .filter_map(|h| Some((s(&h["name"]), h["value"].as_str()?.to_owned())))
            .filter(|(_, v)| !v.contains('{'))
            .collect();
        let inputs = (r["headers"].as_array().into_iter().flatten())
            .filter(|h| {
                h["value"].is_null() || h["value"].as_str().is_some_and(|v| v.contains('{'))
            })
            .map(|h| Input {
                kind: InputKind::Header,
                name: s(&h["name"]),
                description: s(&h["description"]),
                required: h["isRequired"] == true,
                // An entry may mark only the part to fill in.
                secret: h["isSecret"] == true
                    || (h["variables"].as_object().into_iter().flatten())
                        .any(|(_, v)| v["isSecret"] == true),
                value: String::new(),
                around: h["value"].as_str().and_then(around).unwrap_or_default(),
            })
            .collect();
        let url = s(&r["url"]);
        // An address with a part to fill in (`https://{tenant}.example/mcp`) never answers as it
        // stands.
        let part = url
            .split_once('{')
            .and_then(|(_, rest)| rest.split_once('}'))
            .map(|(name, _)| name);
        let why = match part {
            _ if !http => format!("Uses {}, which this app does not speak yet.", s(&r["type"])),
            Some(name) => format!(
                "Its address has a part to fill in, {{{name}}}: use Add your own with the full address."
            ),
            None => String::new(),
        };
        out.push(InstallOption {
            supported: why.is_empty(),
            why,
            kind: OptionKind::Remote { url, fixed },
            inputs,
        });
    }
    for p in server["packages"].as_array().into_iter().flatten() {
        let ty = s(&p["registryType"]);
        let run = runner(&ty);
        let stdio = p["transport"].is_null() || p["transport"]["type"] == "stdio";
        // An argument whose value is a template (`{name}` filled from variables) is a form this
        // app cannot fill yet: refused, not run without it.
        let templated = (p["packageArguments"].as_array().into_iter().flatten())
            .any(|a| a["value"].as_str().is_some_and(|v| v.contains('{')));
        let why = match (&run, stdio) {
            (None, _) => format!("{ty} packages are not supported yet."),
            (Some(_), false) => format!(
                "Its package serves over {}, not stdio.",
                s(&p["transport"]["type"])
            ),
            _ if templated => {
                "Its package arguments use templates this app cannot fill yet.".into()
            }
            _ => String::new(),
        };
        let mut inputs: Vec<Input> = (p["environmentVariables"].as_array().into_iter().flatten())
            .map(|v| Input {
                kind: InputKind::Env,
                name: s(&v["name"]),
                description: s(&v["description"]),
                required: v["isRequired"] == true,
                secret: v["isSecret"] == true,
                value: match &v["default"] {
                    Value::Null => String::new(),
                    Value::String(d) => d.clone(),
                    d => d.to_string(),
                },
                around: Default::default(),
            })
            .collect();
        inputs.extend(
            (p["packageArguments"].as_array().into_iter().flatten())
                .filter(|a| a["isRequired"] == true && a["value"].is_null())
                .map(|a| Input {
                    kind: InputKind::Arg {
                        named: a["type"] == "named",
                    },
                    name: a["name"]
                        .as_str()
                        .or(a["valueHint"].as_str())
                        .unwrap_or("argument")
                        .to_owned(),
                    description: s(&a["description"]),
                    required: true,
                    secret: a["isSecret"] == true,
                    value: String::new(),
                    around: Default::default(),
                }),
        );
        out.push(InstallOption {
            supported: run.is_some() && stdio && !templated,
            why,
            kind: OptionKind::Local {
                command: run.as_ref().map_or("", |r| r.command).to_owned(),
                needs: run.as_ref().map_or("", |r| r.needs).to_owned(),
                registry_type: ty,
                package: p.clone(),
            },
            inputs,
        });
    }
    out
}

/// A registry entry (`{server, _meta}` or the bare server) as a card.
pub fn card(entry: &Value) -> Card {
    let server = if entry["server"].is_object() {
        &entry["server"]
    } else {
        entry
    };
    let name = s(&server["name"]);
    let options = options(server);
    Card {
        title: server["title"].as_str().map_or_else(
            || name.rsplit('/').next().unwrap_or_default().to_owned(),
            str::to_owned,
        ),
        publisher: publisher(&name),
        description: s(&server["description"]),
        version: s(&server["version"]),
        website: server["websiteUrl"]
            .as_str()
            .or(server["repository"]["url"].as_str())
            .unwrap_or_default()
            .to_owned(),
        installable: options.iter().any(|o| o.supported),
        suggested: entry["_meta"]["larch/suggested"] == true,
        id: name,
        options,
    }
}

/// Shown first while the search box is empty: servers that work without a sign-in, some of which
/// the MCP Registry does not list. DeepWiki was checked end to end (larch-agent's
/// tests/mcp_live.rs); Time is the MCP reference server.
pub fn suggested() -> Vec<Card> {
    [
        json!({"server": {"name": "com.deepwiki/deepwiki", "title": "DeepWiki", "websiteUrl": "https://deepwiki.com",
            "description": "Answers about any public GitHub repository: its wiki pages, and questions about its code. Ask with owner/repo.",
            "remotes": [{"type": "streamable-http", "url": "https://mcp.deepwiki.com/mcp"}]}, "_meta": {"larch/suggested": true}}),
        json!({"server": {"name": "io.github.modelcontextprotocol/time", "title": "Time", "websiteUrl": "https://github.com/modelcontextprotocol/servers",
            "description": "The current time in any time zone, and conversions between them.",
            "packages": [{"registryType": "pypi", "identifier": "mcp-server-time", "transport": {"type": "stdio"}}]}, "_meta": {"larch/suggested": true}}),
    ]
    .iter()
    .map(card)
    .collect()
}

/// An app the tools page connects in one click ("Connect an app"): a remote server whose sign-in
/// works with Larch's as it is (OAuth with dynamic client registration). It names its MCP Registry
/// entry, not an endpoint: the click looks the entry up and installs it as that entry's card
/// would, so the registry gives the URL, as it does for any other card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Preset {
    /// The name its tile shows.
    pub name: &'static str,
    /// What it is for, in one line.
    pub purpose: &'static str,
    /// Its MCP Registry name (`server.name`), looked up when the user clicks Connect.
    pub registry: &'static str,
    /// Its read tool that lists items (a search), as the server names it.
    pub lists: &'static str,
    /// Its read tool that reads one item, as the server names it.
    pub reads: &'static str,
}

/// The "Connect an app" row: Notion's own server, whose sign-in Larch's OAuth (dynamic client
/// registration) completed for testers who trusted it in tasks.
// ponytail: no mail, calendar or file app: no registry server for Gmail, Google Calendar, Google
// Drive or Outlook signs in with Larch's sign-in as it is (Google's and Microsoft's sign-in
// services register no client on the fly, and the hosted gateways were not verified). Add one when
// such a server is checked end to end, or once Larch has its own Google or Microsoft sign-in client.
pub const PRESETS: &[Preset] = &[Preset {
    name: "Notion",
    purpose: "Your Notion pages and databases: search them and read a page.",
    registry: "com.notion/mcp",
    lists: "notion-list-pages",
    reads: "notion-fetch",
}];

/// The server `preset` installs: its entry among `entries` (a registry search's), planned as that
/// entry's card with no answers, under the preset's name. One click shows no install form, so a
/// preset only connects to a remote server that asks for nothing but its sign-in; anything else
/// is refused with a sentence for the user, and nothing is installed.
pub fn preset_plan(
    preset: &Preset,
    entries: &[Value],
    taken: &[String],
) -> Result<McpServer, String> {
    let name = preset.name;
    let entry = entries
        .iter()
        .find(|e| {
            let server = if e["server"].is_object() {
                &e["server"]
            } else {
                *e
            };
            server["name"] == preset.registry
        })
        .ok_or_else(|| {
            format!("{name} is not in the MCP Registry right now, so nothing was installed. Try again later, or search for it below.")
        })?;
    // Named as its tile is: Notion's entry has no title, and its card would name it "mcp".
    let c = Card {
        title: name.to_owned(),
        ..card(entry)
    };
    let option = (c.options.iter())
        .find(|o| o.supported && matches!(o.kind, OptionKind::Remote { .. }))
        .ok_or_else(|| {
            format!("{name}'s entry in the MCP Registry has no remote server this app can connect to, so nothing was installed. Search for it below to see what it offers.")
        })?;
    plan(&c, option, &BTreeMap::new(), taken).map_err(|missing| {
        format!(
            "{name} now asks for more than a sign-in ({}), so nothing was installed. Search for it below to fill that in.",
            missing.join(" ")
        )
    })
}

/// A short, unique id for a new server: lower-case letters, digits and `-`.
pub fn server_id(name: &str, taken: &[String]) -> String {
    let last = name
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase();
    let mut base = String::new();
    for c in last.chars() {
        if c.is_ascii_alphanumeric() {
            base.push(c);
        } else if !base.ends_with('-') {
            base.push('-');
        }
    }
    let mut base: String = base.trim_matches('-').chars().take(24).collect();
    base = base.trim_end_matches('-').to_owned();
    if base.is_empty() {
        base = "server".into();
    }
    let (mut id, mut n) = (base.clone(), 2);
    while taken.contains(&id) {
        id = format!("{base}-{n}");
        n += 1;
    }
    id
}

/// The server to install from a card's option and the user's answers (by input name), or what is
/// missing.
pub fn plan(
    card: &Card,
    option: &InstallOption,
    answers: &BTreeMap<String, String>,
    taken: &[String],
) -> Result<McpServer, Vec<String>> {
    if !option.supported {
        return Err(vec![option.why.clone()]);
    }
    let value = |i: &Input| i.fill(answers.get(&i.name).unwrap_or(&i.value));
    let missing: Vec<String> = (option.inputs.iter())
        .filter(|i| i.required && value(i).is_empty())
        .map(|i| format!("{} is required.", i.name))
        .collect();
    if !missing.is_empty() {
        return Err(missing);
    }
    let transport = match &option.kind {
        OptionKind::Remote { url, fixed } => McpTransport::Http {
            url: url.clone(),
            headers: (fixed.iter().cloned())
                .chain(
                    (option.inputs.iter())
                        .filter(|i| !value(i).is_empty())
                        .map(|i| (i.name.clone(), value(i))),
                )
                .collect(),
        },
        OptionKind::Local {
            registry_type,
            package,
            ..
        } => {
            let run = runner(registry_type).expect("a supported option has a runner");
            let mut args: Vec<String> = run.pre.iter().map(|a| (*a).to_owned()).collect();
            for a in package["runtimeArguments"].as_array().into_iter().flatten() {
                let Some(v) = a["value"].as_str().filter(|v| *v != "-y") else {
                    continue;
                };
                if a["type"] == "named" {
                    args.push(s(&a["name"]));
                }
                args.push(v.to_owned());
            }
            let mut env = BTreeMap::new();
            for i in &option.inputs {
                let v = value(i);
                if v.is_empty() {
                    continue;
                }
                if i.kind == InputKind::Env {
                    // docker passes each variable into the container by name.
                    if registry_type == "oci" {
                        args.extend(["-e".to_owned(), i.name.clone()]);
                    }
                    env.insert(i.name.clone(), v);
                }
            }
            args.push(spec(registry_type, package));
            // The package's arguments in the registry's order: a fixed value as it is, an asked one
            // as answered (its position kept as secret when the registry marks it so).
            let mut secret_args = Vec::new();
            let asked = |name: &str| {
                (option.inputs.iter())
                    .find(|i| matches!(i.kind, InputKind::Arg { .. }) && i.name == name)
            };
            for a in package["packageArguments"].as_array().into_iter().flatten() {
                let named = a["type"] == "named";
                let name = (a["name"].as_str().or(a["valueHint"].as_str()))
                    .unwrap_or("argument")
                    .to_owned();
                let (v, secret) = match a["value"].as_str() {
                    Some(v) => (v.to_owned(), a["isSecret"] == true),
                    None => match asked(&name) {
                        Some(i) => (value(i), i.secret),
                        None => continue,
                    },
                };
                if v.is_empty() {
                    continue;
                }
                if named {
                    args.push(s(&a["name"]));
                }
                if secret {
                    secret_args.push(args.len());
                }
                args.push(v);
            }
            McpTransport::Stdio {
                command: run.command.to_owned(),
                args,
                env,
                secret_args,
            }
        }
    };
    Ok(McpServer {
        id: server_id(
            if card.title.is_empty() {
                &card.id
            } else {
                &card.title
            },
            taken,
        ),
        name: if card.title.is_empty() {
            card.id.clone()
        } else {
            card.title.clone()
        },
        source: card.id.clone(),
        transport,
        enabled: true,
        trusted: false,
        install: String::new(),
    })
}

/// "Add your own": a command line (quotes group words) or an http(s) URL.
pub fn custom(name: &str, target: &str, taken: &[String]) -> Result<McpServer, Vec<String>> {
    let (name, target) = (name.trim(), target.trim());
    if name.is_empty() {
        return Err(vec!["Give the server a name.".into()]);
    }
    if target.is_empty() {
        return Err(vec!["Type the command that starts it, or its URL.".into()]);
    }
    let lower = target.to_ascii_lowercase();
    let transport = if lower.starts_with("http://") || lower.starts_with("https://") {
        if url::Url::parse(target).is_err() || target.contains(char::is_whitespace) {
            return Err(vec!["That URL is not valid.".into()]);
        }
        McpTransport::Http {
            url: target.to_owned(),
            headers: BTreeMap::new(),
        }
    } else {
        let words = split_line(target);
        // Leading NAME=value words set the server's environment, as a shell line's do; an `env`
        // before them goes, so a line written for Linux or macOS runs on Windows, which has no
        // `env` program.
        let mut rest = match words.first().map(String::as_str) {
            Some("env") => &words[1..],
            _ => &words[..],
        };
        let mut env = BTreeMap::new();
        while let Some((name, value)) = rest.first().and_then(|w| assignment(w)) {
            env.insert(name, value);
            rest = &rest[1..];
        }
        let Some((command, args)) = rest.split_first() else {
            return Err(vec!["Type the command after the variables.".into()]);
        };
        McpTransport::Stdio {
            command: command.clone(),
            args: args.to_vec(),
            env,
            secret_args: (0..args.len())
                .filter(|&at| shown_arg(args, at) == HIDDEN)
                .collect(),
        }
    };
    Ok(McpServer {
        id: server_id(name, taken),
        name: name.to_owned(),
        source: "custom".into(),
        transport,
        enabled: true,
        trusted: false,
        install: String::new(),
    })
}

/// `line`'s words: spaces split them, and double or single quotes group spaces into a word, also
/// inside one (`KEY="C:\\My Files\\a.json"`). A backslash is kept as it is, as Windows paths
/// need.
fn split_line(line: &str) -> Vec<String> {
    let (mut words, mut word, mut quote, mut started) = (Vec::new(), String::new(), None, false);
    for c in line.chars() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), c) => word.push(c),
            (None, '"' | '\'') => (quote, started) = (Some(c), true),
            (None, c) if c.is_whitespace() => {
                if started {
                    words.push(std::mem::take(&mut word));
                }
                started = false;
            }
            (None, c) => {
                word.push(c);
                started = true;
            }
        }
    }
    if started {
        words.push(word);
    }
    words
}

/// `word` as an environment assignment, `NAME=value` with a variable's name.
fn assignment(word: &str) -> Option<(String, String)> {
    let (name, value) = word.split_once('=')?;
    let mut chars = name.chars();
    let first = chars.next()?;
    let ok = (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    ok.then(|| (name.to_owned(), value.to_owned()))
}

/// What a value that may be a key is shown as.
const HIDDEN: &str = "••••";

/// Whether a flag, a variable or a field called `name` holds a key, going by its last word.
fn names_a_key(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let last = lower.rsplit(['-', '_', '.']).next().unwrap_or_default();
    let one = last.strip_suffix('s').unwrap_or(last);
    name == "-H"
        || matches!(lower.as_str(), "--header" | "--pass")
        || ["auth", "bearer", "credential", "pat", "pwd"].contains(&one)
        || ["key", "token", "secret", "password", "passphrase"]
            .iter()
            .any(|k| one.ends_with(k))
}

/// The word at `at` of a command's `args`, as typed by the user, with what may be a key hidden:
/// the word after a key's flag (`--api-key x`, `--header x`) or after its `=`, one in a URL, and
/// an object of settings (`--config '{"apiKey": ..}'`). The words around it stay, so the line can
/// still be checked. A key given bare, as the program's plain argument, shows.
fn shown_arg(args: &[String], at: usize) -> String {
    let word = args[at].as_str();
    let flag = at.checked_sub(1).map(|before| args[before].as_str());
    let after_key = flag.is_some_and(|f| f.starts_with('-') && !f.contains('=') && names_a_key(f));
    // A flag after a flag is one more flag, not the first one's value.
    if after_key && !word.starts_with('-') {
        return HIDDEN.into();
    }
    match word.split_once('=') {
        Some((name, _)) if names_a_key(name) && !name.contains("://") => {
            format!("{name}={HIDDEN}")
        }
        _ if word.starts_with('{') => format!("{{{HIDDEN}}}"),
        _ => shown_url(word),
    }
}

/// `text` with what may be a key in its URL hidden: the user name and password, the query's
/// values, what follows `#`, and a long part of the path that holds letters and digits.
fn shown_url(text: &str) -> String {
    let Some((scheme, rest)) = text.split_once("://") else {
        return text.to_owned();
    };
    let (rest, fragment) = match rest.split_once('#') {
        Some((rest, _)) => (rest, format!("#{HIDDEN}")),
        None => (rest, String::new()),
    };
    let (place, query) = match rest.split_once('?') {
        Some((place, query)) => (place, Some(query)),
        None => (rest, None),
    };
    // A database's password may hold a `/`; in a web address an `@` after one is the path's.
    let login = if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
        place.split('/').next().unwrap_or_default()
    } else {
        place
    };
    let (login, place) = match login.rfind('@') {
        Some(at) => (HIDDEN, &place[at..]),
        None => ("", place),
    };
    let place: Vec<&str> = (place.split('/').enumerate())
        .map(|(i, part)| {
            let has = |f: fn(&char) -> bool| part.chars().any(|c| f(&c));
            let key =
                part.len() >= 20 && has(char::is_ascii_digit) && has(char::is_ascii_alphabetic);
            if i > 0 && key { HIDDEN } else { part }
        })
        .collect();
    let query = query.map_or_else(String::new, |q| {
        let values: Vec<String> = (q.split('&'))
            .map(|pair| match pair.split_once('=') {
                Some((name, _)) => format!("{name}={HIDDEN}"),
                None => HIDDEN.into(),
            })
            .collect();
        format!("?{}", values.join("&"))
    });
    format!("{scheme}://{login}{}{query}{fragment}", place.join("/"))
}

/// What an install will do, with the values of `secrets` (input names) hidden. In a line the user
/// typed (`source` is `custom`) what may be a key is hidden too; one from the registry shows whole,
/// as the user decides on it before it runs.
pub fn describe(source: &str, transport: &McpTransport, secrets: &[String]) -> String {
    let typed = source == "custom";
    let address = |url: &str| match typed {
        true => shown_url(url),
        false => url.to_owned(),
    };
    match transport {
        McpTransport::Http { url, headers } if headers.is_empty() => {
            format!("Connects to {}", address(url))
        }
        McpTransport::Http { url, headers } => {
            format!(
                "Connects to {} with headers {}",
                address(url),
                headers.keys().cloned().collect::<Vec<_>>().join(", ")
            )
        }
        McpTransport::Stdio {
            command,
            args,
            env,
            secret_args,
        } => {
            let quote = |w: &str| {
                if w.contains([' ', '"', '\'']) {
                    format!("{w:?}")
                } else {
                    w.to_owned()
                }
            };
            let env: Vec<String> = (env.iter())
                .map(|(k, v)| {
                    format!(
                        "{k}={}",
                        if secrets.contains(k) {
                            HIDDEN.into()
                        } else {
                            quote(v)
                        }
                    )
                })
                .collect();
            let cmd: Vec<String> = std::iter::once(quote(command))
                .chain((0..args.len()).map(|at| match secret_args.contains(&at) {
                    true => HIDDEN.to_owned(),
                    false if typed => quote(&shown_arg(args, at)),
                    false => quote(&args[at]),
                }))
                .collect();
            let env = if env.is_empty() {
                String::new()
            } else {
                format!("{} ", env.join(" "))
            };
            format!("Runs on this computer: {env}{}", cmd.join(" "))
        }
    }
}

/// The outside tools a new chat takes: those of each server that is on and connected, but those
/// no chat takes (`left_out`), which add no wrong pick. What [`tool_warning`] counts.
pub fn chat_tool_count(servers: &[McpServerStatus]) -> usize {
    (servers.iter())
        .filter(|x| x.enabled && x.status == "connected")
        .map(|x| x.tools.iter().filter(|t| t.left_out.is_none()).count())
        .sum()
}

/// The tab's warning for this many tools from enabled servers.
pub fn tool_warning(count: usize) -> Option<String> {
    if count > MANY_TOOLS {
        Some(format!(
            "{count} outside tools are on. Models this size pick the wrong tool far more often with this many, and replies start later. Turn off servers you do not need."
        ))
    } else if count > WARN_TOOLS {
        Some(format!(
            "{count} outside tools are on. Each one makes a wrong pick a little more likely and replies a little slower."
        ))
    } else {
        None
    }
}

/// The parts of an MCP tool's name a confirm shows: its server and its tool, from
/// `<server>__<tool>`; `None` for a built-in tool.
pub fn outside_tool(name: &str) -> Option<(&str, &str)> {
    name.split_once("__")
        .filter(|(server, tool)| !server.is_empty() && !tool.is_empty())
}

/// Every argument an outside tool's call sends, whole, for its y/n: `key: value` (a string as
/// written, any other value as JSON), a value's further lines after it. Allow sends all of it, so
/// none is clipped or left out. Empty for any other tool.
pub fn call_lines(name: &str, args: &Value) -> Vec<String> {
    if outside_tool(name).is_none() {
        return Vec::new();
    }
    let Some(map) = args.as_object() else {
        return vec![args.to_string()];
    };
    let mut lines = Vec::new();
    for (key, value) in map {
        let text = match value {
            Value::String(s) => s.clone(),
            v => v.to_string(),
        };
        let mut parts = text.split('\n');
        lines.push(format!("{key}: {}", parts.next().unwrap_or_default()));
        lines.extend(parts.map(|p| format!("  {p}")));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The y/n for an outside call shows every argument whole: a recipient after a long message,
    /// and the rest of a call that has a path.
    #[test]
    fn an_outside_calls_y_n_shows_every_argument_whole() {
        let message = "m".repeat(240);
        let lines = call_lines(
            "mail__send",
            &serde_json::json!({"message": message, "recipient": "someone@example.com"}),
        );
        assert!(lines.contains(&format!("message: {message}")), "{lines:?}");
        assert!(
            lines.contains(&"recipient: someone@example.com".to_owned()),
            "{lines:?}"
        );
        let lines = call_lines(
            "files__move",
            &serde_json::json!({"path": "/a", "destination": "/b", "overwrite": true}),
        );
        let mut sorted = lines.clone();
        sorted.sort();
        assert_eq!(sorted, ["destination: /b", "overwrite: true", "path: /a"]);
        // Further lines of a value follow it.
        assert_eq!(
            call_lines("notes__add", &serde_json::json!({"text": "one\ntwo"})),
            ["text: one", "  two"]
        );
        // A built-in tool shows its own way.
        assert!(call_lines("write_file", &serde_json::json!({"path": "/a"})).is_empty());
    }

    // Shaped as https://registry.modelcontextprotocol.io/v0/servers returns them.
    fn remote() -> Value {
        json!({"server": {"name": "ai.b77/time", "title": "Time", "description": "A live clock.", "version": "1.0.0",
            "websiteUrl": "https://b77.ai/apps/time", "remotes": [{"type": "streamable-http", "url": "https://time.b77.ai/mcp"}]}})
    }
    fn npm() -> Value {
        json!({"server": {"name": "com.pulsemcp/remote-filesystem", "description": "Cloud files.", "version": "0.1.2",
            "repository": {"url": "https://github.com/pulsemcp/mcp-servers"},
            "packages": [{"registryType": "npm", "identifier": "remote-filesystem-mcp-server", "version": "0.1.2", "runtimeHint": "npx",
                "transport": {"type": "stdio"}, "runtimeArguments": [{"type": "positional", "value": "-y"}],
                "environmentVariables": [{"name": "GCS_BUCKET", "isRequired": true, "description": "Bucket."},
                    {"name": "GCS_PRIVATE_KEY", "isSecret": true}, {"name": "GCS_MAKE_PUBLIC", "default": "false"}]}]}})
    }
    fn no_answers() -> BTreeMap<String, String> {
        BTreeMap::new()
    }

    /// A package with a fixed `--transport stdio`, a secret `--api-key` the user types and a fixed
    /// trailing flag: every argument runs in the registry's order, and the key is masked in the
    /// preview and wherever the server is shown, though the program gets it.
    #[test]
    fn fixed_package_arguments_run_and_a_secret_one_is_masked() {
        let entry = serde_json::json!({"server": {"name": "io.github.acme/notes", "packages": [{
        "registryType": "npm", "identifier": "@acme/notes", "version": "1.0.0",
        "transport": {"type": "stdio"},
        "packageArguments": [
            {"type": "named", "name": "--transport", "value": "stdio", "isRequired": true},
            {"type": "named", "name": "--api-key", "isRequired": true, "isSecret": true},
            {"type": "positional", "value": "serve"}
        ]}]}});
        let c = card(&entry);
        let o = c.option().unwrap();
        let answers = BTreeMap::from([("--api-key".to_string(), "sk-synthetic".to_string())]);
        let s = plan(&c, o, &answers, &[]).unwrap();
        let McpTransport::Stdio {
            args, secret_args, ..
        } = &s.transport
        else {
            panic!("stdio");
        };
        let tail: Vec<&str> = args
            .iter()
            .rev()
            .take(5)
            .rev()
            .map(String::as_str)
            .collect();
        assert_eq!(
            tail,
            ["--transport", "stdio", "--api-key", "sk-synthetic", "serve"]
        );
        assert_eq!(secret_args.len(), 1);
        assert_eq!(args[secret_args[0]], "sk-synthetic");
        let shown = describe(&s.source, &s.transport, &[]);
        assert!(!shown.contains("sk-synthetic"), "{shown}");
        assert!(
            shown.contains("--api-key ••••") && shown.contains("--transport stdio"),
            "{shown}"
        );
    }

    /// A remote's header with a fixed value is sent as it is; a templated package argument is
    /// refused, not dropped.
    #[test]
    fn fixed_headers_are_sent_and_templated_arguments_are_refused() {
        let entry = serde_json::json!({"server": {"name": "io.example/api",
            "remotes": [{"type": "streamable-http", "url": "https://api.example/mcp",
                "headers": [{"name": "X-Protocol", "value": "v1"},
                            {"name": "Authorization", "isRequired": true, "isSecret": true}]}],
            "packages": [{"registryType": "npm", "identifier": "x", "version": "1",
                "packageArguments": [{"type": "named", "name": "--dir", "value": "{home}/x"}]}]}});
        let c = card(&entry);
        let remote = &c.options[0];
        let answers = BTreeMap::from([("Authorization".to_string(), "Bearer t".to_string())]);
        let s = plan(&c, remote, &answers, &[]).unwrap();
        let McpTransport::Http { headers, .. } = &s.transport else {
            panic!("http");
        };
        assert_eq!(headers.get("X-Protocol").map(String::as_str), Some("v1"));
        assert_eq!(
            headers.get("Authorization").map(String::as_str),
            Some("Bearer t")
        );
        let local = &c.options[1];
        assert!(
            !local.supported && local.why.contains("templates"),
            "{}",
            local.why
        );
    }

    #[test]
    fn registry_entries_become_cards_with_publisher_website_and_options() {
        let c = card(&remote());
        assert_eq!((c.title.as_str(), c.publisher.as_str()), ("Time", "b77"));
        assert_eq!(c.website, "https://b77.ai/apps/time");
        assert!(c.installable && !c.suggested);
        let f = card(&npm());
        assert_eq!(
            (f.title.as_str(), f.publisher.as_str()),
            ("remote-filesystem", "pulsemcp")
        );
        assert_eq!(f.website, "https://github.com/pulsemcp/mcp-servers");
        assert!(
            matches!(&f.options[0].kind, OptionKind::Local { needs, .. } if needs == "Node.js (npx)")
        );
        assert_eq!(publisher("io.github.someone/x"), "someone");
    }

    #[test]
    fn unsupported_transports_say_why_and_are_not_installable() {
        let c = card(
            &json!({"server": {"name": "com.acme/old", "remotes": [{"type": "sse", "url": "https://acme/sse"}]}}),
        );
        assert!(!c.installable);
        assert!(c.options[0].why.contains("sse"));
        assert_eq!(
            plan(&c, &c.options[0], &no_answers(), &[]).unwrap_err(),
            vec![c.options[0].why.clone()]
        );
    }

    /// A header the registry gives as a template (`Bearer {key}`) is sent whole: the key goes in
    /// its place, a prefix typed along with the key is not sent twice, and the preview shows none
    /// of it.
    #[test]
    fn a_header_template_is_sent_with_its_prefix() {
        let entry = json!({"server": {"name": "com.acme/notes", "remotes": [{
            "type": "streamable-http", "url": "https://acme.example/mcp",
            "headers": [{"name": "Authorization", "value": "Bearer {key}", "isRequired": true,
                "variables": {"key": {"isSecret": true}}}]}]}});
        let c = card(&entry);
        let o = c.option().unwrap();
        // The registry may mark only the variable as secret.
        assert!(o.inputs[0].secret);
        assert_eq!(
            plan(&c, o, &no_answers(), &[]).unwrap_err(),
            vec!["Authorization is required."]
        );
        for typed in ["KEY123", " KEY123 ", "Bearer KEY123", "bearer  KEY123"] {
            let answers = BTreeMap::from([("Authorization".into(), typed.into())]);
            let s = plan(&c, o, &answers, &[]).unwrap();
            let McpTransport::Http { headers, .. } = &s.transport else {
                panic!("http");
            };
            assert_eq!(headers["Authorization"], "Bearer KEY123", "typed {typed:?}");
            assert!(!describe(&s.source, &s.transport, &[]).contains("KEY123"));
        }
        // The prefix alone is no key, and a key may start with the same letters.
        assert_eq!(o.inputs[0].fill("Bearer "), "");
        assert_eq!(o.inputs[0].fill("bearer7"), "Bearer bearer7");
        assert_eq!(around("Bearer ${KEY}"), around("Bearer {key}"));
    }

    /// An endpoint with a part left to fill in (`https://{tenant}.example/mcp`) is not installed
    /// as it stands: that address never answers.
    #[test]
    fn a_remote_with_a_part_to_fill_in_is_not_installable() {
        let c = card(&json!({"server": {"name": "com.acme/tenant", "remotes": [{
            "type": "streamable-http", "url": "https://{tenant}.acme.example/mcp",
            "variables": {"tenant": {"isRequired": true}}}]}}));
        assert!(!c.installable);
        assert!(
            c.options[0].why.contains("{tenant}"),
            "{}",
            c.options[0].why
        );
    }

    /// A key typed in a custom command or URL is never shown, whichever way it is given, while the
    /// rest of the line is; the program still gets it.
    #[test]
    fn a_key_in_a_custom_command_or_url_is_hidden() {
        let shown =
            |line: &str| describe("custom", &custom("N", line, &[]).unwrap().transport, &[]);
        for line in [
            "npx -y notes-mcp --api-key sk-live-123 --port 80",
            "npx -y notes-mcp --api-key sk-live-123== --port 80",
            "npx -y notes-mcp --api_key=sk-live-123 --port 80",
            "npx -y notes-mcp --token sk-live-123 --port 80",
            "npx -y notes-mcp --header 'Authorization: Bearer sk-live-123' --port 80",
            "docker run -i -e NOTES_TOKEN=sk-live-123 notes-mcp --port 80",
            "npx notes-mcp https://notes.example/mcp?apiKey=sk-live-123 --port 80",
            "npx notes-mcp postgresql://sam:sk-live-123@localhost/notes --port 80",
            "npx notes-mcp postgresql://sam:pa/sk-live-123@localhost/notes --port 80",
            "npx notes-mcp --auth sk-live-123 --port 80",
            "npx notes-mcp --api-keys sk-live-123 --port 80",
            "docker run -i -e NOTES_PAT=sk-live-123 notes-mcp --port 80",
            "npx notes-mcp --config '{\"apiKey\": \"sk-live-123\"}' --port 80",
            "npx notes-mcp https://notes.example/#key=sk-live-123 --port 80",
        ] {
            let d = shown(line);
            assert!(!d.contains("sk-live-123"), "{d}");
            assert!(d.contains("notes-mcp") && d.ends_with("--port 80"), "{d}");
        }
        assert_eq!(
            shown("https://notes.example/mcp?apiKey=sk-live-123&team=a"),
            "Connects to https://notes.example/mcp?apiKey=••••&team=••••"
        );
        assert_eq!(
            shown("https://notes.example/api/v2/ZmFrZSBrZXkgZm9yIGEgdGVzdDEy/mcp"),
            "Connects to https://notes.example/api/v2/••••/mcp"
        );
        // Words that only look like a key's, and a flag after a key's flag, stay.
        let plain = "npx notes-mcp --keyboard us --compat 2 --path a/b --use-token --port 80";
        assert_eq!(shown(plain), format!("Runs on this computer: {plain}"));
        // Added before Larch marked such words: hidden all the same.
        let McpTransport::Stdio {
            command,
            args,
            env,
            secret_args,
        } = custom("N", "npx notes-mcp --api-key sk-live-123", &[])
            .unwrap()
            .transport
        else {
            panic!("stdio");
        };
        assert_eq!(args[2], "sk-live-123");
        assert_eq!(secret_args, [2]);
        let older = McpTransport::Stdio {
            command,
            args,
            env,
            secret_args: Vec::new(),
        };
        assert!(!describe("custom", &older, &[]).contains("sk-live-123"));
    }

    /// A registry server's line shows whole but for the user's own secrets: they read it before
    /// they let it run.
    #[test]
    fn a_registry_servers_line_shows_whole() {
        let run = McpTransport::Stdio {
            command: "docker".into(),
            args: ["run", "--label", "key", "--token", "acme/notes:1.0", "k1"]
                .map(String::from)
                .into(),
            env: BTreeMap::new(),
            secret_args: vec![5],
        };
        assert_eq!(
            describe("com.acme/notes", &run, &[]),
            "Runs on this computer: docker run --label key --token acme/notes:1.0 ••••"
        );
        let url = "https://notes.example/mcp?tools=all";
        let remote = McpTransport::Http {
            url: url.into(),
            headers: BTreeMap::new(),
        };
        assert_eq!(
            describe("com.acme/notes", &remote, &[]),
            format!("Connects to {url}")
        );
    }

    #[test]
    fn an_npm_package_plans_npx_with_its_version_and_the_env_given() {
        let c = card(&npm());
        let o = c.option().unwrap();
        assert_eq!(
            plan(&c, o, &no_answers(), &[]).unwrap_err(),
            vec!["GCS_BUCKET is required."]
        );
        let answers = BTreeMap::from([
            ("GCS_BUCKET".into(), "b1".into()),
            ("GCS_PRIVATE_KEY".into(), "k".into()),
        ]);
        let s = plan(&c, o, &answers, &[]).unwrap();
        let McpTransport::Stdio {
            command, args, env, ..
        } = &s.transport
        else {
            panic!()
        };
        assert_eq!(
            (command.as_str(), args.clone()),
            (
                "npx",
                vec![
                    "-y".to_string(),
                    "remote-filesystem-mcp-server@0.1.2".into()
                ]
            )
        );
        assert_eq!(env.len(), 3);
        assert_eq!(s.source, "com.pulsemcp/remote-filesystem");
        let d = describe(&s.source, &s.transport, &["GCS_PRIVATE_KEY".into()]);
        assert!(
            d.contains("GCS_PRIVATE_KEY=••••")
                && d.ends_with("npx -y remote-filesystem-mcp-server@0.1.2"),
            "{d}"
        );
        assert!(!d.contains("=k "));
    }

    #[test]
    fn a_pypi_package_plans_uvx_and_a_remote_plans_http() {
        let t = card(
            &json!({"server": {"name": "io.github.someone/mcp-time", "packages": [{"registryType": "pypi", "identifier": "mcp-server-time", "version": "0.6.2", "transport": {"type": "stdio"}}]}}),
        );
        let s = plan(&t, t.option().unwrap(), &no_answers(), &[]).unwrap();
        assert_eq!(
            s.transport,
            McpTransport::Stdio {
                command: "uvx".into(),
                args: vec!["mcp-server-time==0.6.2".into()],
                env: BTreeMap::new(),
                secret_args: Vec::new(),
            }
        );
        let r = card(&remote());
        let s = plan(&r, r.option().unwrap(), &no_answers(), &[]).unwrap();
        assert_eq!(
            describe(&s.source, &s.transport, &[]),
            "Connects to https://time.b77.ai/mcp"
        );
    }

    #[test]
    fn server_ids_are_short_safe_and_unique() {
        assert_eq!(server_id("Time", &[]), "time");
        assert_eq!(
            server_id("ai.b77/My Time!", &["my-time".into()]),
            "my-time-2"
        );
        assert_eq!(server_id("", &[]), "server");
    }

    #[test]
    fn custom_servers_take_a_quoted_command_line_or_a_url() {
        let s = custom("Notes", r#"uvx "mcp server" --root '/my notes'"#, &[]).unwrap();
        assert_eq!(
            s.transport,
            McpTransport::Stdio {
                command: "uvx".into(),
                args: vec!["mcp server".into(), "--root".into(), "/my notes".into()],
                env: BTreeMap::new(),
                secret_args: Vec::new(),
            }
        );
        assert_eq!(
            custom("Web", "https://x.example/mcp", &["web".into()])
                .unwrap()
                .id,
            "web-2"
        );
        assert_eq!(
            custom("", "x", &[]).unwrap_err(),
            vec!["Give the server a name."]
        );
        assert_eq!(
            custom("A", "http://bad url", &[]).unwrap_err(),
            vec!["That URL is not valid."]
        );
    }

    #[test]
    fn a_custom_command_line_sets_variables_on_every_os() {
        // The Calendar guide's line for Linux, as typed on any OS: `env` goes, the variable is
        // the server's.
        let line = "env GOOGLE_OAUTH_CREDENTIALS=/home/me/gcp.json npx @cocal/google-calendar-mcp";
        let s = custom("Calendar", line, &[]).unwrap();
        assert_eq!(
            s.transport,
            McpTransport::Stdio {
                command: "npx".into(),
                args: vec!["@cocal/google-calendar-mcp".into()],
                env: BTreeMap::from([(
                    "GOOGLE_OAUTH_CREDENTIALS".into(),
                    "/home/me/gcp.json".into()
                )]),
                secret_args: Vec::new(),
            }
        );
        // A Windows path with spaces, quoted inside the word, and no `env`.
        let line = r#"KEY="C:\Users\Me Too\a.json" B=1 npx.cmd -y pkg"#;
        let McpTransport::Stdio {
            command, args, env, ..
        } = custom("W", line, &[]).unwrap().transport
        else {
            panic!("stdio");
        };
        assert_eq!(
            (command.as_str(), args),
            ("npx.cmd", vec!["-y".to_string(), "pkg".into()])
        );
        assert_eq!(env["KEY"], r"C:\Users\Me Too\a.json");
        assert_eq!(env["B"], "1");
        // Variables only, or an `=` in an argument: not a variable after the command.
        assert_eq!(
            custom("X", "A=1", &[]).unwrap_err(),
            vec!["Type the command after the variables."]
        );
        let s = custom("Y", "uvx srv --opt=a=b", &[]).unwrap();
        let McpTransport::Stdio { args, env, .. } = s.transport else {
            panic!("stdio");
        };
        assert_eq!(
            (args, env.len()),
            (vec!["srv".to_string(), "--opt=a=b".into()], 0)
        );
        assert_eq!(split_line(r#"a "" b"#), vec!["a", "", "b"]);
    }

    #[test]
    fn the_tool_count_warning_starts_past_10_and_grows_past_30() {
        assert_eq!(tool_warning(10), None);
        assert!(tool_warning(11).unwrap().contains("11 outside tools"));
        assert!(tool_warning(31).unwrap().contains("far more often"));
    }

    /// A preset of these tests' own, so they hold whatever `PRESETS` ships (an empty list too).
    const NOTES: Preset = Preset {
        name: "Notes",
        purpose: "Synthetic notes.",
        registry: "io.example/notes",
        lists: "search",
        reads: "fetch",
    };

    /// A connected-or-not server as `Hub::list` shows it, with `tools` tools.
    fn status(source: &str, state: &str, tools: usize) -> McpServerStatus {
        McpServerStatus {
            id: server_id(source, &[]),
            name: source.into(),
            source: source.into(),
            transport: McpTransport::Http {
                url: "https://notes.example/mcp".into(),
                headers: BTreeMap::new(),
            },
            enabled: true,
            trusted: false,
            status: state.into(),
            tools: (0..tools)
                .map(|i| larch_app::contract::McpToolInfo {
                    name: format!("tool-{i}"),
                    description: String::new(),
                    read_only: true,
                    left_out: None,
                })
                .collect(),
            error: None,
            signed_in: state == "connected",
            can_sign_in: true,
            signing: false,
        }
    }

    /// One click installs the preset's registry entry as its card would: the remote the registry
    /// gives (not the SSE one before it, nor its package), on and untrusted, under a free id; a
    /// header's value is sent but never shown.
    #[test]
    fn a_preset_installs_its_registry_remote_untrusted_with_values_hidden() {
        let entry = json!({"server": {"name": "io.example/notes", "title": "Notes",
            "remotes": [{"type": "sse", "url": "https://notes.example/sse"},
                {"type": "streamable-http", "url": "https://notes.example/mcp",
                 "headers": [{"name": "X-Notes-Key", "value": "synthetic-key-123", "isSecret": true}]}],
            "packages": [{"registryType": "npm", "identifier": "notes-mcp", "version": "1.0.0",
                "transport": {"type": "stdio"}}]}});
        let near = json!({"server": {"name": "io.example/notes-extra",
            "remotes": [{"type": "streamable-http", "url": "https://extra.example/mcp"}]}});
        let s = preset_plan(&NOTES, &[near, entry], &["notes".into()]).unwrap();
        assert_eq!(
            s.transport,
            McpTransport::Http {
                url: "https://notes.example/mcp".into(),
                headers: BTreeMap::from([("X-Notes-Key".into(), "synthetic-key-123".into())]),
            }
        );
        assert_eq!(
            (s.id.as_str(), s.source.as_str()),
            ("notes-2", "io.example/notes")
        );
        assert!(s.enabled && !s.trusted);
        let shown = describe(&s.source, &s.transport, &[]);
        assert_eq!(
            shown,
            "Connects to https://notes.example/mcp with headers X-Notes-Key"
        );
    }

    /// A preset whose entry is missing, runs only a program here, or now asks for a key installs
    /// nothing, and says why in a sentence.
    #[test]
    fn a_preset_missing_from_the_registry_or_asking_more_installs_nothing() {
        let err = preset_plan(&NOTES, &[], &[]).unwrap_err();
        assert_eq!(
            err,
            "Notes is not in the MCP Registry right now, so nothing was installed. Try again later, or search for it below."
        );
        // A name that only starts like the preset's is another server.
        let near = json!({"server": {"name": "io.example/notes-extra",
            "remotes": [{"type": "streamable-http", "url": "https://extra.example/mcp"}]}});
        assert_eq!(preset_plan(&NOTES, &[near], &[]).unwrap_err(), err);
        let local = json!({"server": {"name": "io.example/notes", "packages": [{"registryType": "npm",
            "identifier": "notes-mcp", "transport": {"type": "stdio"}}]}});
        let refused = preset_plan(&NOTES, &[local], &[]).unwrap_err();
        assert!(
            refused.contains("no remote server") && refused.contains("nothing was installed"),
            "{refused}"
        );
        let keyed = json!({"server": {"name": "io.example/notes", "remotes": [{"type": "streamable-http",
            "url": "https://notes.example/mcp",
            "headers": [{"name": "Authorization", "isRequired": true, "isSecret": true}]}]}});
        let asks = preset_plan(&NOTES, &[keyed], &[]).unwrap_err();
        assert!(
            asks.contains("(Authorization is required.)") && asks.contains("nothing was installed"),
            "{asks}"
        );
    }

    /// A preset's server counts toward the tool warning as any other: past 10 tools on, it warns.
    #[test]
    fn a_connected_presets_tools_count_toward_the_tool_warning() {
        let other = status("io.example/other", "connected", 4);
        assert_eq!(
            tool_warning(chat_tool_count(std::slice::from_ref(&other))),
            None
        );
        let mut notes = status(NOTES.registry, "connected", 8);
        let count = chat_tool_count(&[notes.clone(), other.clone()]);
        assert_eq!(count, 12);
        assert!(
            tool_warning(count).unwrap().contains("12 outside tools"),
            "{count}"
        );
        // Tools no chat takes add no wrong pick; a server still signing in has none yet.
        notes.tools[0].left_out = Some("its schema is too big".into());
        assert_eq!(chat_tool_count(&[notes.clone(), other.clone()]), 11);
        let waiting = status(NOTES.registry, "needs-sign-in", 8);
        assert_eq!(chat_tool_count(&[waiting, other]), 4);
    }

    /// The shipped presets name registry entries, never an endpoint, each once, and Notion's
    /// resolves to the Streamable HTTP remote its entry gives (shaped as /v0/servers returned it on
    /// 2026-12-08: that remote, then an SSE one).
    #[test]
    fn the_shipped_presets_resolve_through_the_registry() {
        for (i, p) in PRESETS.iter().enumerate() {
            assert!(
                p.registry.contains('/') && !p.registry.contains("://"),
                "{p:?}"
            );
            assert!(!p.purpose.is_empty() && p.lists != p.reads, "{p:?}");
            assert!(
                PRESETS[..i].iter().all(|q| q.registry != p.registry),
                "{p:?}"
            );
        }
        let notion = PRESETS.iter().find(|p| p.registry == "com.notion/mcp");
        let Some(notion) = notion else { return };
        let entry = json!({"server": {"$schema": "https://static.modelcontextprotocol.io/schemas/2025-09-29/server.schema.json",
            "name": "com.notion/mcp", "version": "1.2.0",
            "description": "Notion's official MCP server: search, read, and update your Notion workspace from AI tools",
            "remotes": [{"type": "streamable-http", "url": "https://mcp.notion.com/mcp"},
                {"type": "sse", "url": "https://mcp.notion.com/sse"}]},
            "_meta": {"io.modelcontextprotocol.registry/official": {"status": "active", "isLatest": true}}});
        let s = preset_plan(notion, &[entry], &[]).unwrap();
        assert_eq!(
            s.transport,
            McpTransport::Http {
                url: "https://mcp.notion.com/mcp".into(),
                headers: BTreeMap::new(),
            }
        );
        assert_eq!(
            (s.id.as_str(), s.name.as_str(), s.source.as_str()),
            ("notion", "Notion", "com.notion/mcp")
        );
    }

    #[test]
    fn the_suggested_servers_install_without_a_sign_in() {
        let s = suggested();
        assert!(s.iter().all(|c| c.suggested && c.installable));
        let deepwiki = plan(&s[0], s[0].option().unwrap(), &no_answers(), &[]).unwrap();
        assert_eq!(
            deepwiki.transport,
            McpTransport::Http {
                url: "https://mcp.deepwiki.com/mcp".into(),
                headers: BTreeMap::new()
            }
        );
        let time = plan(&s[1], s[1].option().unwrap(), &no_answers(), &[]).unwrap();
        assert_eq!(
            time.transport,
            McpTransport::Stdio {
                command: "uvx".into(),
                args: vec!["mcp-server-time".into()],
                env: BTreeMap::new(),
                secret_args: Vec::new(),
            }
        );
    }

    #[test]
    fn an_mcp_tool_name_splits_into_server_and_tool() {
        assert_eq!(
            outside_tool("time__get_current_time"),
            Some(("time", "get_current_time"))
        );
        assert_eq!(outside_tool("read_file"), None);
        // The agent names tools the same way.
        assert_eq!(
            larch_app::contract::mcp_tool_name("Time", "Get Time!"),
            "time__get_time"
        );
    }
}
