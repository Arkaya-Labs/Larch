//! Models from the Hugging Face Hub: a repo's GGUFs, a remote header read with range requests, and
//! resumable, verified downloads into the shared Hugging Face cache (the layout huggingface_hub and
//! llama.cpp read, so a model downloads once for every tool), or into a Larch library the user
//! picks. The Hub is `LARCH_HF_ENDPOINT` (tests point it at a local server), else the one saved in
//! Settings, else `https://huggingface.co`. `HF_TOKEN`, when set, else the token saved in Settings
//! (`<data>/hf-token.json`) while the Hub it was saved for is in use, is sent as a bearer token to
//! that Hub alone: only to its scheme, host and port, never across a redirect, and never over plain
//! http to another computer (an address only `LARCH_HF_ENDPOINT` can name). These commands use
//! only the disk and the network, so they work with no model loaded and after a GPU fault.

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    io::{self, BufReader},
    path::{Component, Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use larch_fetch::{Ranged, agent, agent_unfollowed};
use larch_model::{
    ModelConfig,
    gguf::{Gguf, Value},
};
use serde::Deserialize;

use crate::{
    App, Event, Inner, contract::*, fit, known_types, quant_label, runnable, trunk, unloadable,
};

const TICK: Duration = Duration::from_millis(250);
/// How long a cancelled download gets to end by itself, its files gone, before the window is told
/// it is cancelled anyway: a read on a network gone silent ends only at its minute's timeout.
const CANCEL_WAIT: Duration = Duration::from_secs(2);
const CANCELLED: &str = "The download was cancelled.";
const AUTH: &str = "This model needs a Hugging Face account: accept its license on huggingface.co and add your token in Settings › Advanced.";
/// The file the Hugging Face token saved in Settings is kept in, readable by the user alone.
const TOKEN_FILE: &str = "hf-token.json";

pub(crate) struct Hub {
    /// The Hub in use and the token saved in Settings, changed together under one lock.
    at: Mutex<At>,
    /// Each repo's GGUFs as last listed, with the part sizes and LFS hashes downloads verify.
    trees: Mutex<HashMap<String, Vec<Remote>>>,
    inspected: Mutex<HashMap<(String, String), Arc<Inspected>>>,
    /// Whether each repo projector read so far is one the app loads ([`Hub::loads`]).
    projectors: Mutex<HashMap<(String, String), bool>>,
    /// Bumped by [`Hub::forget`] (a new Hub or token): a listing or header read that started
    /// before it is not cached, since it may be the previous Hub's answer.
    epoch: AtomicU64,
    jobs: Mutex<Vec<Job>>,
    next_id: AtomicU64,
}

/// A remote model as its headers describe it, kept so that asking again reads the Hub no more.
struct Inspected {
    /// Without its `fit`, which changes with what the machine has free.
    model: RemoteModel,
    /// Every part's tensors under the first part's keys, but the tokenizer's (a few MB).
    header: Gguf,
    len: u64,
    one_file: bool,
}

/// The Hub in use: its address, the agents made for it, and the token saved in Settings with the
/// Hub it was saved for. An operation copies it out once ([`Hub::at`]) and builds every URL and
/// request from that copy, so a Hub changed in Settings meanwhile never pairs one Hub's URL with
/// another's agent or token.
#[derive(Clone)]
struct At {
    endpoint: String,
    agent: ureq::Agent,
    /// The agent for the one request whose redirect is read, not followed ([`Hub::pin`]).
    unfollowed: ureq::Agent,
    /// The token saved in Settings and the Hub it was saved for ([`saved_token`]).
    saved: Option<(String, String)>,
}

impl At {
    /// The Hub at `endpoint`, in its parsed spelling with no trailing `/`, as `check_hub` saves a
    /// Hub: `https://HuggingFace.co:443` is `https://huggingface.co`, the Hub a token is saved for.
    fn new(endpoint: String, saved: Option<(String, String)>) -> At {
        let endpoint = url::Url::parse(&endpoint).map_or(endpoint, String::from);
        let endpoint = endpoint.trim_end_matches('/').to_owned();
        At {
            agent: agent(&endpoint),
            unfollowed: agent_unfollowed(&endpoint),
            endpoint,
            saved,
        }
    }

    /// This Hub is plain http to another computer. It is sent no token, saved or `HF_TOKEN`: a
    /// token goes over https, or http to this computer, as `check_hub` saves a Hub, and
    /// `LARCH_HF_ENDPOINT` may name any.
    fn plain(&self) -> bool {
        url::Url::parse(&self.endpoint)
            .is_ok_and(|u| u.scheme() == "http" && !larch_fetch::is_local(&u))
    }

    /// The token sent to this Hub: none when it is [`At::plain`], else `HF_TOKEN` when it is set,
    /// else the one saved in Settings while this is the Hub it was saved for.
    fn token(&self) -> Option<String> {
        if self.plain() {
            return None;
        }
        env_token().or_else(|| {
            let (token, hub) = self.saved.as_ref()?;
            (*hub == self.endpoint).then(|| token.clone())
        })
    }

    /// `url` is on this Hub: the endpoint's scheme, host and port.
    fn holds(&self, url: &str) -> bool {
        let origin = |u: &str| url::Url::parse(u).ok().map(|u| u.origin());
        origin(url).is_some_and(|o| o.is_tuple() && Some(o) == origin(&self.endpoint))
    }

    /// One GET through `agent` (this Hub's, [`At::agent`] or [`At::unfollowed`]), tried again
    /// while the Hub or the network says "later" ([`larch_fetch::get`]). The token goes only with
    /// a URL on this Hub ([`At::holds`]).
    fn get(
        &self,
        agent: &ureq::Agent,
        url: &str,
        headers: &[(&str, &str)],
    ) -> Result<ureq::Response, Box<ureq::Error>> {
        let token = self.token().filter(|_| self.holds(url));
        larch_fetch::get(agent, url, token.as_deref(), headers)
    }

    fn resolve_url(&self, repo: &str, revision: &str, path: &str) -> String {
        let path = encoded(path, b"/");
        format!("{}/{repo}/resolve/{revision}/{path}", self.endpoint)
    }
}

/// `text` percent-encoded for a URL: every byte but the unreserved ones and `keep`.
fn encoded(text: &str, keep: &[u8]) -> String {
    let mut out = String::with_capacity(text.len());
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) || keep.contains(&b) {
            out.push(b as char);
        } else {
            out += &format!("%{b:02X}");
        }
    }
    out
}

#[derive(Clone)]
struct Remote {
    file: HfFile,
    parts: Vec<Part>,
    /// The repo's vision projector for this model, downloaded beside it.
    projector: Option<Part>,
}

impl Remote {
    /// The files a download writes: the parts, then the projector.
    fn files(&self) -> impl Iterator<Item = &Part> {
        self.parts.iter().chain(&self.projector)
    }
}

#[derive(Clone)]
struct Part {
    path: String,
    size: u64,
    /// The LFS oid, hex.
    sha256: Option<String>,
    /// Its name in `<data>/models` when not the repo's (a projector named for its model).
    local: Option<String>,
}

impl Part {
    /// Its file name in `<data>/models`.
    fn name(&self) -> &str {
        match &self.local {
            Some(local) => local,
            None => self.path.rsplit('/').next().unwrap_or_default(),
        }
    }

    /// The Hugging Face cache can hold it: an LFS hash to name its blob, and a path of plain names
    /// (no `..`, root or drive) to file it under in a snapshot. Both come from the Hub.
    fn caches(&self) -> bool {
        self.sha256
            .as_deref()
            .is_some_and(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            && Path::new(&self.path)
                .components()
                .all(|c| matches!(c, Component::Normal(_)))
    }
}

/// Where a download writes.
enum Target {
    /// A Larch library, each file by its name.
    Library(PathBuf),
    /// The Hugging Face cache's folder for the repo ([`repo_dir`]) and the commit its snapshot is
    /// named for ([`Hub::pin`]): each file is a blob named by its hash, linked from
    /// `snapshots/<commit>/<path>`.
    Cache(PathBuf, String),
}

impl Target {
    /// Where the download of `p` writes, and where the model is then listed.
    fn paths(&self, p: &Part) -> (PathBuf, PathBuf) {
        match self {
            Target::Library(dir) => (dir.join(p.name()), dir.join(p.name())),
            Target::Cache(dir, commit) => (
                dir.join("blobs")
                    .join(p.sha256.as_deref().unwrap_or_default()),
                // The Hub's path a part at a time: one `/` joined whole stays in a Windows path.
                (p.path.split('/'))
                    .fold(dir.join("snapshots").join(commit), |at, part| at.join(part)),
            ),
        }
    }
}

/// Where a download is to go, before its thread asks the Hub which commit it fetches.
struct Plan {
    /// The library asked for, or Larch's own.
    library: PathBuf,
    /// The repo's folder in the Hugging Face cache, when the download goes there.
    cache: Option<PathBuf>,
    /// Why a download that would go in the cache goes to the library.
    note: Option<String>,
}

/// Bytes of `p` already at `dest`: whole, or in its partial file.
fn present_at(dest: &Path, p: &Part) -> u64 {
    let len = |path: &Path| fs::metadata(path).map_or(0, |m| m.len());
    match len(dest) {
        whole if whole == p.size => p.size,
        _ => len(&larch_fetch::part_path(dest)).min(p.size),
    }
}

/// Why `what` was not downloaded: it needs `need` bytes and its disk has `free`.
fn no_space(what: &str, need: u64, free: u64) -> String {
    let gb = |b: u64| b as f64 / 1e9;
    format!(
        "{what} needs {:.1} GB of free disk space and this disk has {:.1} GB. Free {:.1} GB more, \
         then try again.",
        gb(need),
        gb(free),
        gb(need.saturating_sub(free)).max(0.1)
    )
}

/// The Hugging Face cache's folder for `repo` (`owner/name`, as [`Hub::list`] checked it).
fn repo_dir(hub: &Path, repo: &str) -> PathBuf {
    hub.join(format!("models--{}", repo.replace('/', "--")))
}

struct Job {
    info: Download,
    stop: Arc<AtomicBool>,
    /// The file names it writes in `<data>/models`.
    names: Vec<String>,
    /// Its thread is done with its files. One told as cancelled may still be waiting on the
    /// network ([`App::cancel_download`]), and deletes what it fetched when it ends.
    over: bool,
}

/// Why a download ended without the model.
enum Stop {
    Cancelled,
    Failed(String),
}

/// `HF_TOKEN`, unless it is unset or empty: huggingface_hub takes an empty one as unset too.
fn env_token() -> Option<String> {
    std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty())
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Hub {
    /// The Hub `LARCH_HF_ENDPOINT` names, else `saved` (settings.json's), else huggingface.co,
    /// with the token saved in `data` ([`saved_token`]).
    pub(crate) fn new(saved: Option<&str>, data: &Path) -> Hub {
        let endpoint = std::env::var("LARCH_HF_ENDPOINT")
            .ok()
            .or_else(|| saved.map(str::to_owned))
            .unwrap_or_else(|| DEFAULT_HUB.into());
        Hub {
            at: Mutex::new(At::new(endpoint, saved_token(data))),
            trees: Mutex::default(),
            inspected: Mutex::default(),
            projectors: Mutex::default(),
            epoch: AtomicU64::new(0),
            jobs: Mutex::default(),
            next_id: AtomicU64::new(1),
        }
    }

    /// The Hub in use, copied out of its lock: an operation takes it once, and a guard held
    /// across a request would make every header read, listing and download start wait for the
    /// one before it.
    fn at(&self) -> At {
        lock(&self.at).clone()
    }

    /// The saved token's hint and the Hub it was saved for, and whether `HF_TOKEN` is set
    /// instead.
    pub(crate) fn token_state(&self) -> (Option<String>, Option<String>, bool) {
        let at = lock(&self.at);
        let (hint, hub) = at
            .saved
            .as_ref()
            .map(|(t, h)| (token_hint(t), h.clone()))
            .unzip();
        (hint, hub, env_token().is_some())
    }

    /// The Hub in use, and whether `LARCH_HF_ENDPOINT` chose it.
    pub(crate) fn endpoint_state(&self) -> (String, bool) {
        let env = std::env::var_os("LARCH_HF_ENDPOINT").is_some();
        (lock(&self.at).endpoint.clone(), env)
    }

    /// Drops what the Hub said before a new Hub or token: listings (a gated repo's files depend
    /// on the token), headers and projector checks. The epoch moves first, so a read that started
    /// earlier and lands after the clear is not cached ([`Hub::keep`]).
    fn forget(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        lock(&self.trees).clear();
        lock(&self.inspected).clear();
        lock(&self.projectors).clear();
    }

    fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// Caches `value` under `key` in `map` if no [`Hub::forget`] came since `epoch`. The check is
    /// made holding `map`'s lock, which `forget` takes after moving the epoch: an insert either
    /// sees the new epoch or lands before the clear.
    fn keep<K: std::hash::Hash + Eq, V>(
        &self,
        map: &Mutex<HashMap<K, V>>,
        epoch: u64,
        key: K,
        value: V,
    ) {
        let mut m = lock(map);
        if self.epoch() == epoch {
            m.insert(key, value);
        }
    }

    /// Every GGUF in `repo`, fetched fresh, smallest first.
    fn list(&self, repo: &str) -> Result<Vec<Remote>, String> {
        self.list_at(repo, "main")
    }

    /// Every GGUF in `repo` at `revision` (`main`, or a commit [`Hub::pin`] checked), fetched
    /// fresh, smallest first; `main`'s is kept for [`Hub::remote`].
    fn list_at(&self, repo: &str, revision: &str) -> Result<Vec<Remote>, String> {
        let epoch = self.epoch();
        let valid = repo.split_once('/').is_some_and(|(owner, name)| {
            [owner, name].iter().all(|s| {
                !s.is_empty()
                    && !s.starts_with('.')
                    && s.chars()
                        .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
            })
        });
        if !valid {
            return Err(format!(
                "{repo} is not a Hugging Face model name (owner/name)."
            ));
        }
        #[derive(Deserialize)]
        struct Entry {
            #[serde(rename = "type")]
            kind: String,
            path: String,
            #[serde(default)]
            size: u64,
            lfs: Option<Lfs>,
        }
        #[derive(Deserialize)]
        struct Lfs {
            oid: String,
            size: u64,
        }
        let hub = self.at();
        let mut url = Some(format!(
            "{}/api/models/{repo}/tree/{revision}?recursive=true",
            hub.endpoint
        ));
        let mut parts = Vec::new();
        while let Some(at) = url.take() {
            let resp = hub.get(&hub.agent, &at, &[]).map_err(|e| match *e {
                // The Hub answers 401 for a repo that does not exist, too.
                ureq::Error::Status(401 | 403, _) if !hub.plain() => format!(
                    "Hugging Face has no model {repo} you can open: check its name, or add your token in Settings › Advanced if it is private or gated."
                ),
                ureq::Error::Status(404, _) => format!("Hugging Face has no such model: {repo}."),
                e => http_error(&hub, Box::new(e), repo),
            })?;
            // A next page is fetched only from this Hub. A link elsewhere fails the listing, which
            // is then not kept: a short one would drop a split model whose later parts are on the
            // next page, and offer a model without a projector listed there.
            url = resp.header("link").and_then(next_link);
            if url.as_deref().is_some_and(|n| !hub.holds(n)) {
                return Err(format!(
                    "Hugging Face sent only part of the file list for {repo}: the rest is at another address, which Larch does not fetch."
                ));
            }
            let page: Vec<Entry> = serde_json::from_reader(resp.into_reader()).map_err(|e| {
                format!("Hugging Face sent an unreadable file list for {repo}: {e}")
            })?;
            parts.extend(page.into_iter().filter(|e| e.kind == "file").map(|e| Part {
                size: e.lfs.as_ref().map_or(e.size, |l| l.size),
                sha256: e.lfs.map(|l| l.oid),
                path: e.path,
                local: None,
            }));
        }
        let mut remotes = group(parts);
        // A projector the app does not load (another kind of vision model, or on a Mac one that does
        // not run there) neither downloads nor says the model reads images.
        for r in &mut remotes {
            if let Some(p) = r.projector.take_if(|p| !self.loads(repo, &p.path)) {
                r.file.size_bytes -= p.size;
                r.file.mmproj = None;
            }
        }
        if revision == "main" {
            self.keep(&self.trees, epoch, repo.into(), remotes.clone());
        }
        Ok(remotes)
    }

    /// Whether the repo's projector at `path` is one the app loads ([`crate::reads_images`], from
    /// its header: one range request, remembered). Unreadable is no, and asked again next listing.
    fn loads(&self, repo: &str, path: &str) -> bool {
        let key = (repo.to_owned(), path.to_owned());
        if let Some(&ok) = lock(&self.projectors).get(&key) {
            return ok;
        }
        let epoch = self.epoch();
        let Ok((g, _)) = self.header(repo, path) else {
            return false;
        };
        let ok = crate::reads_images(&g);
        self.keep(&self.projectors, epoch, key, ok);
        ok
    }

    /// The commit `main` of `repo` is at, from the Hub's own answer to resolving `remote`'s first
    /// file (its `x-repo-commit`, as huggingface_hub reads it: the CDN that answer redirects to
    /// sends none), and `remote` as listed at that commit, so every file comes from that one commit
    /// and checks against its hashes. None when the Hub names no commit, as a mirror may not.
    fn pin(&self, repo: &str, remote: &Remote) -> Result<Option<(String, Remote)>, String> {
        let first = &remote.parts[0].path;
        let what = format!("{repo}/{first}");
        let hub = self.at();
        let mut url = hub.resolve_url(repo, "main", first);
        let mut commit = None;
        // A renamed repo redirects to its new name on the Hub itself (a path), followed here; a
        // redirect to another host is the CDN's.
        for _ in 0..3 {
            let resp = (hub.get(&hub.unfollowed, &url, &[("Range", "bytes=0-0")]))
                .map_err(|e| http_error(&hub, e, &what))?;
            commit = resp.header("x-repo-commit").map(str::to_owned);
            match resp.header("location") {
                Some(to) if commit.is_none() && to.starts_with('/') => {
                    url = format!("{}{to}", hub.endpoint);
                }
                _ => break,
            }
        }
        // It names a folder: a commit hash and nothing else.
        let Some(commit) =
            commit.filter(|c| c.len() == 40 && c.bytes().all(|b| b.is_ascii_hexdigit()))
        else {
            return Ok(None);
        };
        let pinned = (self.list_at(repo, &commit)?.into_iter())
            .find(|r| r.file.file == remote.file.file)
            .ok_or_else(|| {
                lock(&self.trees).remove(repo);
                format!(
                    "{} is no longer in {repo} on Hugging Face: list its files again.",
                    remote.file.file
                )
            })?;
        Ok(Some((commit, pinned)))
    }

    /// `file` of `repo` as last listed, listing the repo if it is not there.
    fn remote(&self, repo: &str, file: &str) -> Result<Remote, String> {
        let find = |list: &[Remote]| list.iter().find(|r| r.file.file == file).cloned();
        let cached = lock(&self.trees).get(repo).and_then(|l| find(l));
        match cached {
            Some(r) => Ok(r),
            None => find(&self.list(repo)?).ok_or_else(|| no_file(repo, file)),
        }
    }

    /// The header of one remote GGUF and the file's size.
    fn header(&self, repo: &str, path: &str) -> Result<(Gguf, u64), String> {
        let hub = self.at();
        let url = hub.resolve_url(repo, "main", path);
        let what = format!("{repo}/{path}");
        let mut r = Ranged::new(
            |range| {
                (hub.get(&hub.agent, &url, &[("Range", &range)]))
                    .map_err(|e| io::Error::other(http_error(&hub, e, &what)))
            },
            "Hugging Face",
            what.clone(),
        )
        .map_err(|e| e.to_string())?;
        let len = r.size();
        let g = Gguf::read(BufReader::new(&mut r), len);
        match (g, r.error().map(str::to_owned)) {
            (Ok(g), _) => Ok((g, len)),
            (Err(_), Some(e)) => Err(e),
            (Err(e), None) => Err(format!("{path} is not a GGUF Larch can read: {e:?}")),
        }
    }
}

/// The `rel="next"` URL of a `Link` header.
fn next_link(link: &str) -> Option<String> {
    link.split(',')
        .find(|l| l.contains("rel=\"next\""))
        .and_then(|l| Some(l.split_once('<')?.1.split_once('>')?.0.to_owned()))
}

fn no_file(repo: &str, file: &str) -> String {
    format!("Hugging Face has no such file: {repo}/{file}.")
}

/// What `e`, from `hub`, means for `what`.
fn http_error(hub: &At, e: Box<ureq::Error>, what: &str) -> String {
    match *e {
        ureq::Error::Status(401 | 403, _) if hub.plain() => format!(
            "{} asks for a token, and Larch sends none over plain http to another computer: set LARCH_HF_ENDPOINT to the Hub's https:// address.",
            hub.endpoint
        ),
        ureq::Error::Status(401 | 403, _) => AUTH.into(),
        ureq::Error::Status(404, _) => format!("Hugging Face has no such file: {what}."),
        ureq::Error::Status(code, _) => format!("Hugging Face answered {code} for {what}."),
        ureq::Error::Transport(t) => format!("Cannot reach Hugging Face: {t}"),
    }
}

/// A mixture-of-experts model, by its GGUF architecture (`qwen35moe`) or its name: "MoE", or an
/// active-parameter word such as `A3B` (`Qwen3.5-35B-A3B`).
pub fn is_moe(name: &str, arch: &str) -> bool {
    arch.ends_with("moe")
        || name.to_lowercase().contains("moe")
        || name.split([' ', '-', '_', '/']).any(|w| {
            w.len() > 2
                && w.starts_with(['A', 'a'])
                && w.ends_with(['B', 'b'])
                && w[1..w.len() - 1]
                    .chars()
                    .all(|c| c.is_ascii_digit() || c == '.')
        })
}

/// larch runs the architecture `arch`: [`ModelConfig::from_gguf`], the one list of them, refuses
/// any other with `UnsupportedArch` before it reads a key.
fn arch_runs(arch: &str) -> bool {
    let g = Gguf {
        kv: [("general.architecture".into(), Value::Str(arch.into()))].into(),
        tensors: Vec::new(),
        data_offset: 0,
    };
    !arch.is_empty()
        && !matches!(
            ModelConfig::from_gguf(&g),
            Err(larch_records::LoadError::UnsupportedArch)
        )
}

/// The GGUFs among a repo's files, a split set as one entry (only when every part is there),
/// smallest first. A vision projector is not one: each model takes the one that matches it
/// ([`pick_projector`](crate::pick_projector); any of the repo's, as a GGUF repo is one model in
/// several quants), named so the app finds it beside the model.
fn group(files: Vec<Part>) -> Vec<Remote> {
    let mut sets: Vec<Vec<Part>> = Vec::new();
    let mut splits: BTreeMap<(String, u32), Vec<(u32, Part)>> = BTreeMap::new();
    let mut projectors = Vec::new();
    for p in files {
        let name = p.name().to_ascii_lowercase();
        if !name.ends_with(".gguf") || p.path.contains('\\') {
            continue;
        }
        if name.contains("mmproj") {
            if larch_fetch::split_part(&p.path).is_none() {
                projectors.push(p);
            }
            continue;
        }
        match larch_fetch::split_part(&p.path) {
            Some((stem, i, n)) => splits.entry((stem.into(), n)).or_default().push((i, p)),
            None => sets.push(vec![p]),
        }
    }
    for ((_, n), mut ps) in splits {
        ps.sort_by_key(|&(i, _)| i);
        if ps.iter().map(|&(i, _)| i).eq(1..=n) {
            sets.push(ps.into_iter().map(|(_, p)| p).collect());
        }
    }
    let mut remotes: Vec<_> = sets
        .into_iter()
        .map(|parts| {
            let projector = projector_for(parts[0].name(), &projectors);
            Remote {
                file: HfFile {
                    file: parts[0].path.clone(),
                    parts: parts.iter().map(|p| p.path.clone()).collect(),
                    size_bytes: parts.iter().chain(&projector).map(|p| p.size).sum(),
                    quant: quant(parts[0].name()),
                    downloaded: false,
                    mmproj: projector.as_ref().map(|p| p.path.clone()),
                },
                parts,
                projector,
            }
        })
        .collect();
    remotes
        .sort_by(|a, b| (a.file.size_bytes, &a.file.file).cmp(&(b.file.size_bytes, &b.file.file)));
    remotes
}

/// The projector of `projectors` for the model file `model` ([`pick_projector`](crate::pick_projector):
/// any of the repo's, f16 first), named to sit beside it: its own name when that already pairs, else
/// `mmproj-<model stem>-f16.gguf` (or no precision when its name has none), which every quant of the
/// model shares and `mmproj_beside` pairs with each.
fn projector_for(model: &str, projectors: &[Part]) -> Option<Part> {
    let pick = crate::pick_projector(model, projectors.iter().map(Part::name), true)?;
    let mut p = projectors.iter().find(|p| p.name() == pick)?.clone();
    if crate::pick_projector(model, [pick], false).is_none() {
        let precision = if quant(pick).is_empty() { "" } else { "-f16" };
        p.local = Some(format!(
            "mmproj-{}{precision}.gguf",
            crate::model_stem(model)
        ));
    }
    Some(p)
}

/// The quant type in a GGUF file name (`model-Q4_K_M.gguf` → `Q4_K_M`), or "".
pub(crate) fn quant(name: &str) -> String {
    let stem = name[..name.len() - ".gguf".len()].to_ascii_uppercase();
    let is_quant = |s: &str| {
        if matches!(s, "F16" | "F32" | "BF16" | "F64" | "MXFP4" | "MXFP4_MOE") {
            return true;
        }
        let Some(rest) = ["IQ", "TQ", "Q"].iter().find_map(|p| s.strip_prefix(p)) else {
            return false;
        };
        let mut groups = rest.split('_');
        groups
            .next()
            .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
            && groups.all(|g| !g.is_empty() && g.bytes().all(|b| b.is_ascii_alphanumeric()))
    };
    // The last `-`/`.` separated token that is a quant, or ends in one after a `_`.
    stem.rsplit(['-', '.'])
        .find_map(|token| {
            let starts = std::iter::once(0).chain(token.match_indices('_').map(|(i, _)| i + 1));
            starts.map(|i| &token[i..]).find(|s| is_quant(s))
        })
        .unwrap_or_default()
        .into()
}

/// Every part is in `dir` with its exact size.
fn downloaded<'a>(dir: &Path, mut parts: impl Iterator<Item = &'a Part>) -> bool {
    parts.all(|p| fs::metadata(dir.join(p.name())).is_ok_and(|m| m.len() == p.size))
}

/// Every file of `remote` is in one snapshot of the repo's cache folder `dir` ([`holds`]),
/// whichever tool downloaded it. Spread over two, a split model is not listed and a projector is
/// not beside its model.
fn cached(dir: &Path, remote: &Remote) -> bool {
    remote.files().all(Part::caches)
        && (fs::read_dir(dir.join("snapshots")).into_iter().flatten())
            .flatten()
            .any(|s| (remote.files()).all(|p| holds(&s.path().join(&p.path), p)))
}

/// The snapshot entry `f` is `p`: its size, and when it is a link (not a copy, where links could
/// not be made) one to the blob named by `p`'s hash, not an older revision's of the same path.
fn holds(f: &Path, p: &Part) -> bool {
    fs::metadata(f).is_ok_and(|m| m.len() == p.size)
        && fs::read_link(f).map_or(true, |t| {
            t.file_name().and_then(|n| n.to_str()) == p.sha256.as_deref()
        })
}

/// The SHA-256 of the file at `path`, unless Cancel comes first: it takes seconds a GB.
fn hash_file(path: &Path, stop: &AtomicBool) -> Result<String, Stop> {
    larch_fetch::sha256_file_progress(path, &mut |_| !stop.load(Ordering::Relaxed))
        .map_err(|e| Stop::Failed(format!("cannot read {}: {e}", path.display())))?
        .ok_or(Stop::Cancelled)
}

/// Holds huggingface_hub's lock on the blob of `p` in the repo's cache folder `dir`
/// (`<cache>/.locks/models--<owner>--<name>/<sha256>.lock`, which its filelock takes too) until the
/// file is dropped. Another download of the blob, by Larch or another tool, is waited for, with
/// Cancel heard meanwhile: two writers would share one partial file.
fn lock_blob(dir: &Path, p: &Part, stop: &AtomicBool) -> Result<fs::File, Stop> {
    let locks = dir
        .with_file_name(".locks")
        .join(dir.file_name().unwrap_or_default());
    let path = locks.join(format!("{}.lock", p.sha256.as_deref().unwrap_or_default()));
    let failed = |e: io::Error| Stop::Failed(format!("cannot lock {}: {e}", path.display()));
    let file = fs::create_dir_all(&locks)
        .and_then(|()| {
            fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(&path)
        })
        .map_err(failed)?;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(fs::TryLockError::WouldBlock) if !stop.load(Ordering::Relaxed) => {
                std::thread::sleep(TICK);
            }
            Err(fs::TryLockError::WouldBlock) => return Err(Stop::Cancelled),
            Err(fs::TryLockError::Error(e)) => return Err(failed(e)),
        }
    }
}

/// A temporary file's name, `<stem>-<pid>-<n>.tmp`: no other download, in this process or another,
/// uses it at the same time (one's `File::create` would truncate the other's, and its rename fail).
fn temp_name(stem: &str) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("{stem}-{}-{n}.tmp", std::process::id())
}

/// Larch can write in the folder `dir`, made if it is not there, as `add_library` checks a folder.
fn writable(dir: &Path) -> io::Result<()> {
    let probe = dir.join(temp_name(".larch-write-check"));
    fs::create_dir_all(dir)
        .and_then(|()| fs::write(&probe, b""))
        .and_then(|()| fs::remove_file(&probe))
}

/// Puts the blob `blob` at `path` in a cache snapshot, `depth` folders below the commit's, as
/// huggingface_hub does: a relative link, or [`place`] where none can be made.
fn link(blob: &Path, path: &Path, depth: usize, new: bool) -> io::Result<()> {
    link_with(blob, path, depth, new, |target, path| {
        #[cfg(unix)]
        return std::os::unix::fs::symlink(target, path);
        #[cfg(windows)]
        return std::os::windows::fs::symlink_file(target, path);
    })
}

/// [`link`] with `symlink` making the link (a test's one fails, as Windows' does without Developer
/// Mode).
fn link_with(
    blob: &Path,
    path: &Path,
    depth: usize,
    new: bool,
    symlink: impl FnOnce(&Path, &Path) -> io::Result<()>,
) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    // A file of the wrong size, or a link to a blob that is gone or another revision's.
    match fs::remove_file(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    // Up from the file's folder past the commit's folder and `snapshots`, to the repo's.
    let mut target: PathBuf = std::iter::repeat_n("..", depth + 2).collect();
    target.push("blobs");
    target.push(blob.file_name().unwrap_or_default());
    if symlink(&target, path).is_ok() {
        return Ok(());
    }
    place(blob, path, new)
}

/// Where the system makes no links (Windows without Developer Mode, the common case there, and
/// some disks), the file itself goes in the snapshot, as huggingface_hub puts it: moved when this
/// download fetched it (`new`), else copied, since another snapshot may link to the blob.
fn place(blob: &Path, path: &Path, new: bool) -> io::Result<()> {
    if new {
        fs::rename(blob, path)
    } else {
        fs::copy(blob, path).map(drop)
    }
}

/// The Hub used when neither `LARCH_HF_ENDPOINT` nor Settings names another.
pub(crate) const DEFAULT_HUB: &str = "https://huggingface.co";

/// The token saved in Settings in `data`, if there is one that reads, and the Hub it was saved
/// for: huggingface.co for one saved before a saved token named its Hub.
fn saved_token(data: &Path) -> Option<(String, String)> {
    let bytes = fs::read(data.join(TOKEN_FILE)).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let token = v["token"].as_str().filter(|t| check_token(t).is_ok())?;
    let hub = v["hub"].as_str().unwrap_or(DEFAULT_HUB);
    Some((token.to_owned(), hub.to_owned()))
}

/// An access token as an Authorization header carries one (RFC 7235's token68): letters, digits
/// and `-._~+/`, then any `=`, 11 to 4096 long. Hugging Face's (`hf_…`) and a mirror's own pass,
/// a JWT among them (JFrog Artifactory's runs past 700); nothing else (a pasted header, a space, a
/// newline) is ever sent as one.
fn check_token(token: &str) -> Result<(), String> {
    let body = token.trim_end_matches('=');
    let ok = (11..=4096).contains(&token.len())
        && !body.is_empty()
        && (body.bytes()).all(|b| b.is_ascii_alphanumeric() || b"-._~+/".contains(&b));
    if !ok {
        return Err(
            "That doesn't look like an access token: paste the token alone, as Hugging Face \
             (hf_…) or your mirror shows it."
                .into(),
        );
    }
    Ok(())
}

/// The end of a token that passed [`check_token`] (ASCII, more than 4 long), enough to tell two
/// apart in Settings and never enough to use.
fn token_hint(token: &str) -> String {
    let lead = if token.starts_with("hf_") { "hf_" } else { "" };
    format!("{lead}…{}", &token[token.len().saturating_sub(4)..])
}

impl App {
    /// Saves `token` as the Hugging Face token for the Hub in use (in `<data>/hf-token.json`,
    /// readable by the user alone, as connector sign-ins are kept), or with `None` deletes the
    /// saved one. Downloads and searches send it to that Hub from now on, and to no other, unless
    /// `HF_TOKEN` is set. A token is refused unsaved while the Hub is [`At::plain`], which is sent
    /// none.
    pub fn set_hf_token(&self, token: Option<&str>) -> Result<(), String> {
        let path = self.inner.data.join(TOKEN_FILE);
        let hub = &self.inner.hub;
        let token = token.map(str::trim);
        if let Some(t) = token {
            check_token(t)?;
        }
        // Held across the file and the memory both, so two saves or removals at once end with the
        // same token on disk and in use, saved for the Hub in use.
        let mut at = lock(&hub.at);
        if token.is_some() && at.plain() {
            return Err(format!(
                "{} is plain http to another computer, and Larch sends no token there: set LARCH_HF_ENDPOINT to the Hub's https:// address.",
                at.endpoint
            ));
        }
        match token {
            Some(t) => {
                let json = serde_json::json!({ "token": t, "hub": at.endpoint }).to_string();
                crate::mcp::write_private(&path, json.as_bytes())?;
                at.saved = Some((t.to_owned(), at.endpoint.clone()));
            }
            None => {
                // With the temporary file a save writes through, should one be left.
                for p in [crate::mcp::private_temp(&path), path] {
                    match fs::remove_file(&p) {
                        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                            return Err(format!("cannot delete {}: {e}", p.display()));
                        }
                        _ => {}
                    }
                }
                at.saved = None;
            }
        }
        drop(at);
        // A listing read with the old token (or none) may hide a gated repo's files.
        hub.forget();
        Ok(())
    }

    /// Points the Hugging Face commands at another Hub (`LARCH_HF_ENDPOINT` sets it at start).
    pub fn set_hf_endpoint(&self, url: &str) {
        let hub = &self.inner.hub;
        let new = At::new(url.into(), None);
        let mut at = lock(&hub.at);
        (at.endpoint, at.agent, at.unfollowed) = (new.endpoint, new.agent, new.unfollowed);
        drop(at);
        hub.forget();
    }

    /// Chat repos with GGUF files matching `query` (all of them when empty), by `sort`:
    /// `downloads`, `likes` or `lastModified`, most first. A chat repo is tagged text-generation,
    /// image-text-to-text (Qwen3.5, Gemma 3: the most downloaded GGUFs) or nothing; the Hub's
    /// pipeline_tag filter takes one tag only, so the others are dropped here. The Hub matches
    /// words of the repo name, so "moe" and "gguf" are not sent: every result is a GGUF repo, and
    /// "moe" keeps the mixture-of-experts repos ([`is_moe`]), most of which (`-A3B`) do not say MoE.
    pub fn hf_search(&self, query: &str, sort: &str, limit: u32) -> Result<Vec<HfModel>, String> {
        if !["downloads", "likes", "lastModified"].contains(&sort) {
            return Err(format!("{sort} is not a way to sort models."));
        }
        let (moe, words): (Vec<&str>, Vec<&str>) = query
            .split_whitespace()
            .filter(|w| !w.eq_ignore_ascii_case("gguf"))
            .partition(|w| w.eq_ignore_ascii_case("moe"));
        let query = words.join(" ");
        let moe = !moe.is_empty();
        let hub = self.inner.hub.at();
        // An MoE search asks for the most the Hub returns, then keeps `limit` of the MoE ones.
        let ask = if moe { 100 } else { limit };
        let mut url = format!(
            "{}/api/models?filter=gguf&sort={sort}&direction=-1&limit={}&expand%5B%5D=downloads&expand%5B%5D=tags&expand%5B%5D=gguf&expand%5B%5D=pipeline_tag",
            hub.endpoint,
            ask.clamp(1, 100)
        );
        if !query.trim().is_empty() {
            url += "&search=";
            url += &encoded(query.trim(), b"");
        }
        #[derive(Deserialize)]
        struct Found {
            id: String,
            #[serde(default)]
            downloads: u64,
            #[serde(default)]
            tags: Vec<String>,
            #[serde(default)]
            gguf: Summary,
            pipeline_tag: Option<String>,
        }
        #[derive(Default, Deserialize)]
        struct Summary {
            #[serde(default)]
            architecture: String,
            total: Option<u64>,
            context_length: Option<u64>,
        }
        let resp = (hub.get(&hub.agent, &url, &[]))
            .map_err(|e| http_error(&hub, e, "the model search"))?;
        let found: Vec<Found> = serde_json::from_reader(resp.into_reader())
            .map_err(|e| format!("Hugging Face sent an unreadable search result: {e}"))?;
        Ok(found
            .into_iter()
            .filter(|f| {
                f.pipeline_tag
                    .as_deref()
                    .is_none_or(|t| ["text-generation", "image-text-to-text"].contains(&t))
                    && (!moe || is_moe(&f.id, &f.gguf.architecture))
            })
            .take(limit as usize)
            .map(|mut f| {
                // The Hub's tags need not name the pipeline: a repo whose pipeline is
                // image-text-to-text says so, which is how the app knows it reads images before
                // listing its files.
                const VISION: &str = "image-text-to-text";
                if f.pipeline_tag.as_deref() == Some(VISION) && !f.tags.iter().any(|t| t == VISION)
                {
                    f.tags.push(VISION.into());
                }
                f
            })
            .map(|f| HfModel {
                repo: f.id,
                downloads: f.downloads,
                tags: f.tags,
                arch_runs: arch_runs(&f.gguf.architecture),
                arch: f.gguf.architecture,
                params: f.gguf.total,
                context_length: f.gguf.context_length,
            })
            .collect())
    }

    /// The GGUFs in `repo`, smallest first.
    pub fn hf_files(&self, repo: &str) -> Result<Vec<HfFile>, String> {
        Ok(self
            .inner
            .hub
            .list(repo)?
            .into_iter()
            .map(|r| HfFile {
                downloaded: self.inner.has(repo, &r),
                ..r.file
            })
            .collect())
    }

    /// What `file` of `repo` holds, from the headers of all its parts (one range request each, for
    /// a few MiB at most). Parts after the first carry only their tensor tables.
    pub fn hf_inspect(&self, repo: &str, file: &str) -> Result<RemoteModel, String> {
        let i = self.inspected(repo, file)?;
        let fit = match self.inner.machine().filter(|_| i.model.supported) {
            Some(m) => {
                let opts = self.inner.load_options(Path::new(file));
                fit::check(&i.header, i.len, i.one_file, &opts, &m)
            }
            None => Fit::Unknown,
        };
        Ok(RemoteModel {
            fit,
            ..i.model.clone()
        })
    }

    fn inspected(&self, repo: &str, file: &str) -> Result<Arc<Inspected>, String> {
        let hub = &self.inner.hub;
        let key = (repo.to_owned(), file.to_owned());
        if let Some(i) = lock(&hub.inspected).get(&key) {
            return Ok(i.clone());
        }
        let epoch = hub.epoch();
        let remote = hub.remote(repo, file)?;
        let heads = remote
            .parts
            .iter()
            .map(|p| hub.header(repo, &p.path))
            .collect::<Result<Vec<_>, _>>()?;
        let g = &heads[0].0;
        let arch = g
            .get("general.architecture")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let u = |k: &str| g.get(&format!("{arch}.{k}")).and_then(Value::as_u64);
        let kv_bytes_per_token = (|| {
            let n_heads = u("attention.head_count")?;
            // A per-layer array is not read here; no estimate rather than a wrong one.
            let kv_heads = match g.get(&format!("{arch}.attention.head_count_kv")) {
                Some(v) => v.as_u64()?,
                None => n_heads,
            };
            let head_dim = u("attention.key_length")
                .or_else(|| Some(u("embedding_length")? / n_heads.max(1)))?;
            // The layers holding KV: a hybrid's attention layers only, without its MTP block.
            // shortcut: Inkling 2's are its 8 full visits; a chat's window ring and convolution
            // state (194 MB a chat on m15) aren't counted, inside the 512 MiB
            // headroom for one chat. Count a slot's state per chat once the engine exposes its
            // size from a header, or if Discover says a model fits that then fails to load.
            let layers =
                ModelConfig::from_gguf(g).map_or(u("block_count"), |c| Some(c.kv_layers.into()));
            [layers?, kv_heads, head_dim]
                .into_iter()
                .try_fold(4u64, u64::checked_mul)
        })();
        let tensors = heads.iter().flat_map(|(g, _)| &g.tensors);
        let trunk = trunk(g);
        let loaded = tensors.clone().filter(|t| trunk(t));
        let hosts = ModelConfig::from_gguf(g)
            .is_ok_and(|c| matches!(larch_model::MoeCfg::from_gguf(g, c.arch), Ok(Some(_))));
        let m = RemoteModel {
            supported: runnable(g) && known_types(loaded.clone()),
            quant: quant_label(g, tensors.clone()),
            // A tensor of a type larch does not know has no size here: such a part counts as its
            // data section (its size after the header), which is its tensors plus alignment padding.
            weights_bytes: heads
                .iter()
                .map(|(g, len)| {
                    if known_types(&g.tensors) {
                        g.tensors.iter().map(|t| t.bytes).sum()
                    } else {
                        len.saturating_sub(g.data_offset)
                    }
                })
                .sum(),
            params: tensors
                .clone()
                .map(|t| t.dims.iter().product::<u64>())
                .fold(0, u64::saturating_add),
            kv_bytes_per_token,
            context_length: u("context_length"),
            // Only a model the engine can split (an MoeCfg arch) keeps its experts in host memory;
            // Inkling 2's must all fit on the device.
            expert_bytes: tensors
                .clone()
                .filter(|t| t.name.ends_with("_exps.weight") && hosts)
                .map(|t| t.bytes)
                .sum(),
            unloadable: unloadable(loaded),
            arch,
            fit: Fit::Unknown,
        };
        let one_file = heads.len() == 1;
        let len = heads.iter().map(|(_, len)| len).sum();
        let mut heads = heads.into_iter().map(|(g, _)| g);
        let mut header = heads.next().ok_or_else(|| no_file(repo, file))?;
        header.kv.retain(|k, _| !k.starts_with("tokenizer."));
        header.tensors.extend(heads.flat_map(|g| g.tensors));
        let i = Arc::new(Inspected {
            model: m,
            header,
            len,
            one_file,
        });
        hub.keep(&hub.inspected, epoch, key, i.clone());
        Ok(i)
    }

    /// Starts downloading `file` of `repo` (every part) into `library`, or with None into the
    /// shared Hugging Face cache; returns its id. Its progress and end arrive as `download:*`
    /// events. A download for the cache goes to Larch's own library instead, and its
    /// `download:done` says why, when there is no cache, Larch cannot write there, the Hub gave a
    /// file no LFS hash, or it names no commit for the download (a mirror).
    pub fn download_model(
        &self,
        repo: &str,
        file: &str,
        library: Option<&str>,
    ) -> Result<String, String> {
        let dir = self.inner.library(library)?;
        let hub = &self.inner.hub;
        let remote = hub.remote(repo, file)?;
        if self.inner.has(repo, &remote) {
            return Err(format!("{file} is already downloaded."));
        }
        // A single file left part-way in the library (the installer's first model, stopped by a
        // dropped connection or sleep) resumes there, not from nothing in the cache. Its bytes are
        // safe to keep whatever revision wrote them: the resume sends If-Range with the validator
        // they came with, and the whole is checked against this listing's hash. A split model is
        // not: its finished parts could be another revision's.
        let begun = remote.parts.len() == 1
            && fs::symlink_metadata(larch_fetch::part_path(&dir.join(remote.parts[0].name())))
                .is_ok_and(|m| m.is_file());
        let cache = (self.inner.hf_cache())
            .filter(|_| library.is_none() && !begun && remote.files().all(Part::caches));
        let plan = match cache.map(|c| writable(&c).map(|()| c.clone()).map_err(|e| (c, e))) {
            Some(Ok(cache)) => Plan {
                library: dir,
                cache: Some(repo_dir(&cache, repo)),
                note: None,
            },
            Some(Err((cache, e))) => Plan {
                library: dir,
                cache: None,
                note: Some(format!(
                    "Larch cannot write to the Hugging Face cache at {} ({e}), so it went to Larch's own library.",
                    cache.display()
                )),
            },
            None => Plan {
                library: dir,
                cache: None,
                note: None,
            },
        };
        let names: Vec<String> = remote.files().map(|p| p.name().into()).collect();
        let mut jobs = lock(&hub.jobs);
        let busy = jobs
            .iter()
            .find(|j| !j.over && j.names.iter().any(|n| names.contains(n)));
        if let Some(j) = busy {
            return Err(match j.info.state.as_str() {
                "running" => format!("{file} is already downloading."),
                _ => format!("{file} is still being cancelled: try again in a minute."),
            });
        }
        // The whole model, beside what the downloads already running still fetch, before a byte:
        // checked a file at a time, a split model's last part would be refused hours in. Running
        // downloads count whatever disk they write to.
        if let Some(free) = larch_fetch::free_space(plan.cache.as_deref().unwrap_or(&plan.library))
        {
            // No commit yet: a file's download path (`.0`) does not name one.
            let to = (plan.cache.clone()).map_or(Target::Library(plan.library.clone()), |c| {
                Target::Cache(c, String::new())
            });
            let missing: u64 = (remote.files())
                .map(|p| p.size - present_at(&to.paths(p).0, p))
                .sum();
            let running: u64 = (jobs.iter())
                .filter(|j| j.info.state == "running")
                .map(|j| j.info.total_bytes.saturating_sub(j.info.received_bytes))
                .sum();
            if missing + running > free {
                return Err(no_space(file, missing + running, free));
            }
        }
        let id = hub.next_id.fetch_add(1, Ordering::Relaxed).to_string();
        let stop = Arc::new(AtomicBool::new(false));
        jobs.push(Job {
            info: Download {
                id: id.clone(),
                repo: repo.into(),
                file: file.into(),
                received_bytes: 0,
                total_bytes: remote.file.size_bytes,
                state: "running".into(),
            },
            stop: stop.clone(),
            names,
            over: false,
        });
        drop(jobs);
        // Before the thread exists, so a window shows the row ahead of an end that comes at once.
        (self.inner.emit)(Event::DownloadProgress(DownloadProgress {
            id: id.clone(),
            repo: repo.into(),
            file: file.into(),
            received_bytes: 0,
            total_bytes: remote.file.size_bytes,
            bytes_per_sec: 0.,
        }));
        let (inner, job_id, owned, name) = (
            self.inner.clone(),
            id.clone(),
            repo.to_owned(),
            file.to_owned(),
        );
        std::thread::Builder::new()
            .name("larch-download".into())
            .spawn(move || {
                let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    inner.download(&job_id, &owned, remote, plan, &stop)
                }));
                // A panic (a bug) ends the job too, or it stays running until a restart: refused as
                // already downloading, its bytes held against other downloads' room. What came
                // down stays in its `.part` file for the next try.
                if run.is_err() {
                    let message =
                        "The download stopped on an internal error. Try again to resume it.";
                    inner.fail(&job_id, &owned, &name, message.into());
                }
            })
            .map_err(|e| {
                // No thread will end the job: end it here, or the row the window already shows
                // reads as downloading for good.
                let message = format!("The download could not start: {e}");
                self.inner.fail(&id, repo, file, message.clone());
                message
            })?;
        Ok(id)
    }

    /// Stops a running download and deletes what it fetched; `download:failed` (cancelled) follows
    /// within [`CANCEL_WAIT`], ahead of the deleting where the network is silent and the
    /// download's thread cannot end yet. A download that already ended is left as it is.
    pub fn cancel_download(&self, id: &str) -> Result<(), String> {
        let info = {
            let jobs = lock(&self.inner.hub.jobs);
            let job = jobs
                .iter()
                .find(|j| j.info.id == id)
                .ok_or("No such download.")?;
            job.stop.store(true, Ordering::Relaxed);
            job.info.clone()
        };
        if info.state != "running" {
            return Ok(());
        }
        let inner = self.inner.clone();
        let told = std::thread::Builder::new()
            .name("larch-cancel".into())
            .spawn(move || {
                let until = Instant::now() + CANCEL_WAIT;
                let running = || {
                    (lock(&inner.hub.jobs).iter())
                        .any(|j| j.info.id == info.id && j.info.state == "running")
                };
                while Instant::now() < until {
                    if !running() {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                let end = DownloadFailed {
                    id: info.id.clone(),
                    repo: info.repo,
                    file: info.file,
                    message: CANCELLED.into(),
                    cancelled: true,
                };
                inner.end(&info.id, "cancelled", Event::DownloadFailed(end), false);
            });
        // The download hears the stop all the same, and tells its end itself.
        if let Err(e) = told {
            eprintln!("larch: a cancelled download is told only once it ends: {e}");
        }
        Ok(())
    }

    /// The downloads of this session, running and ended.
    pub fn list_downloads(&self) -> Result<Vec<Download>, String> {
        Ok(lock(&self.inner.hub.jobs)
            .iter()
            .map(|j| j.info.clone())
            .collect())
    }
}

/// Bytes received and when to say so.
struct Progress {
    received: u64,
    /// Bytes fetched in this run (not resumed ones), for the rate.
    fetched: u64,
    /// Bytes of the files after the one being fetched still to come: a disk that fills up during
    /// it is short of those too.
    after: u64,
    started: Instant,
    last: Instant,
}

impl Inner {
    /// The Hugging Face cache, where downloads go unless the user picks a library: the folder
    /// list_models reads it from.
    pub(crate) fn hf_cache(&self) -> Option<PathBuf> {
        (self.others.lock().unwrap_or_else(PoisonError::into_inner))
            .iter()
            .find(|(app, ..)| app == "Hugging Face")
            .map(|(_, dir, _)| dir.clone())
    }

    /// `remote` of `repo` is whole in a library or in the Hugging Face cache.
    fn has(&self, repo: &str, remote: &Remote) -> bool {
        self.libraries()
            .iter()
            .any(|d| downloaded(d, remote.files()))
            || (self.hf_cache()).is_some_and(|c| cached(&repo_dir(&c, repo), remote))
    }

    /// Ends running download `id` in `state` and sends `event`; one that already ended keeps its
    /// end, and nothing is sent. `over`: its thread is done with its files.
    fn end(&self, id: &str, state: &str, event: Event, over: bool) {
        let mut jobs = lock(&self.hub.jobs);
        let Some(j) = jobs.iter_mut().find(|j| j.info.id == id) else {
            return;
        };
        j.over |= over;
        if j.info.state != "running" {
            return;
        }
        j.info.state = state.into();
        if state == "done" {
            j.info.received_bytes = j.info.total_bytes;
        }
        drop(jobs);
        (self.emit)(event);
    }

    /// Ends download `id` as a failed download ends, with `message` ([`Inner::end`]).
    fn fail(&self, id: &str, repo: &str, file: &str, message: String) {
        let event = Event::DownloadFailed(DownloadFailed {
            id: id.into(),
            repo: repo.into(),
            file: file.into(),
            message,
            cancelled: false,
        });
        self.end(id, "failed", event, true);
    }

    /// Runs one download on its own thread and sends how it ended.
    fn download(&self, id: &str, repo: &str, remote: Remote, plan: Plan, stop: &AtomicBool) {
        let file = remote.file.file.clone();
        let mut note = plan.note;
        let for_cache = plan.cache.is_some();
        // In the cache, every file comes from the one commit the Hub resolves the first one to.
        let pinned = match plan.cache {
            Some(dir) => (self.hub.pin(repo, &remote))
                .map(|pin| pin.map(|(commit, at)| (Target::Cache(dir, commit), at))),
            None => Ok(None),
        };
        let result = pinned.map_err(Stop::Failed).and_then(|pinned| {
            let (to, remote) = pinned.unwrap_or_else(|| {
                if for_cache {
                    note = Some(
                        "Hugging Face named no commit for it, so it went to Larch's own library."
                            .into(),
                    );
                }
                (Target::Library(plan.library), remote)
            });
            let mut fetched = Vec::new();
            let got = self.fetch(id, repo, &remote, &to, stop, &mut fetched);
            if let Err(Stop::Cancelled) = got {
                // A cache blob's partial went in `fetch`, under its lock: past it, another tool
                // may be writing it.
                if let Target::Library(_) = to {
                    for p in remote.files() {
                        let _ = larch_fetch::remove_partial(&to.paths(p).0);
                    }
                }
                // A split model's finished parts too: alone, part 1 is listed and cannot load.
                for f in &fetched {
                    let _ = crate::remove_model_file(f);
                    let _ = larch_fetch::index_remove(&self.data, &f.to_string_lossy());
                }
            }
            got
        });
        let (state, event) = match result {
            Ok(path) => (
                "done",
                Event::DownloadDone(DownloadDone {
                    id: id.into(),
                    repo: repo.into(),
                    file,
                    path: path.to_string_lossy().into(),
                    note,
                }),
            ),
            Err(stop) => {
                let cancelled = matches!(stop, Stop::Cancelled);
                let message = match stop {
                    Stop::Cancelled => CANCELLED.into(),
                    Stop::Failed(m) => m,
                };
                let state = if cancelled { "cancelled" } else { "failed" };
                let event = Event::DownloadFailed(DownloadFailed {
                    id: id.into(),
                    repo: repo.into(),
                    file,
                    message,
                    cancelled,
                });
                (state, event)
            }
        };
        self.end(id, state, event, true);
    }

    /// Refuses a download that would write over another model: a file in the library under one of
    /// `remote`'s names, of another size, that Larch's index does not say came from `repo` (an
    /// older revision, which it replaces) with the size it has now: the user may have put a file of
    /// their own in its place since. A projector gives way to one of its name from any repo, since
    /// the name pairs both with the same model.
    fn keeps_others(&self, repo: &str, remote: &Remote, to: &Target) -> Result<(), Stop> {
        let taken: Vec<_> = (remote.files())
            .filter_map(|p| {
                let dest = to.paths(p).0;
                let has = fs::metadata(&dest).ok()?.len();
                (has != p.size).then_some((p, dest, has))
            })
            .collect();
        if taken.is_empty() {
            return Ok(());
        }
        let index = larch_fetch::index_read(&self.data)
            .map_err(|e| Stop::Failed(format!("cannot read the record of downloads: {e}")))?;
        for (p, dest, has) in taken {
            let projector = remote.projector.as_ref().is_some_and(|q| q.path == p.path);
            let ours = (index.iter()).any(|e| {
                Path::new(&e.file) == dest && e.size == has && (projector || e.repo == repo)
            });
            if !ours {
                return Err(Stop::Failed(format!(
                    "{} already has another model named {}. Move or delete that file, or pick \
                     another folder, then try again.",
                    dest.parent().unwrap_or(&dest).display(),
                    p.name()
                )));
            }
        }
        Ok(())
    }

    /// Fetches every part not yet at `to`, and the projector; returns the first part's path.
    /// `fetched` gets each part this run wrote whole, for a cancel to delete.
    fn fetch(
        &self,
        id: &str,
        repo: &str,
        remote: &Remote,
        to: &Target,
        stop: &AtomicBool,
        fetched: &mut Vec<PathBuf>,
    ) -> Result<PathBuf, Stop> {
        let now = Instant::now();
        let mut progress = Progress {
            received: 0,
            fetched: 0,
            after: 0,
            started: now,
            last: now,
        };
        if let Target::Cache(dir, _) = to {
            // A repo folder with no `snapshots` is one `hf cache scan` calls corrupt.
            fs::create_dir_all(dir.join("blobs"))
                .and_then(|()| fs::create_dir_all(dir.join("snapshots")))
                .map_err(|e| Stop::Failed(format!("cannot write {}: {e}", dir.display())))?;
        } else {
            self.keeps_others(repo, remote, to)?;
        }
        for (i, p) in remote.files().enumerate() {
            let (dest, path) = to.paths(p);
            progress.after = (remote.files().skip(i + 1))
                .map(|q| q.size - present_at(&to.paths(q).0, q))
                .sum();
            if let Target::Cache(dir, commit) = to {
                // Not indexed: the cache is every tool's, and uninstalling Larch leaves it.
                let at = (dir.as_path(), commit.as_str());
                if self.cache_part(id, repo, remote, p, at, (&dest, &path), stop, &mut progress)? {
                    fetched.push(path);
                }
                continue;
            }
            let (hash, revision) = if !fs::metadata(&dest).is_ok_and(|m| m.len() == p.size) {
                let got =
                    self.fetch_part(id, repo, remote, p, &dest, "main", stop, &mut progress)?;
                fetched.push(dest.clone());
                got
            } else {
                let hash = hash_file(&dest, stop)?;
                // A part of the right size is not this listing's until its hash says so.
                if p.sha256
                    .as_deref()
                    .is_some_and(|h| !h.eq_ignore_ascii_case(&hash))
                {
                    return Err(Stop::Failed(format!(
                        "{} is already in {} but does not match {repo} on Hugging Face. Delete it \
                         and try again.",
                        p.name(),
                        dest.parent().unwrap_or(&dest).display()
                    )));
                }
                progress.received += p.size;
                (hash, "main".into())
            };
            larch_fetch::index_add(
                &self.data,
                larch_fetch::IndexEntry {
                    file: dest
                        .to_str()
                        .ok_or_else(|| {
                            Stop::Failed("cannot record a non-Unicode model path".into())
                        })?
                        .into(),
                    repo: repo.into(),
                    revision,
                    sha256: hash,
                    size: p.size,
                    alias: None,
                },
            )
            .map_err(|e| Stop::Failed(format!("cannot record model download: {e}")))?;
        }
        // The window may have been told it is cancelled by now ([`CANCEL_WAIT`]).
        if stop.load(Ordering::Relaxed) {
            return Err(Stop::Cancelled);
        }
        if let Target::Cache(dir, commit) = to {
            // Only once every file is in place, and whole: until then `main` names the commit
            // whose files the tools that resolve it offline still find.
            let refs = dir.join("refs");
            let temp = dir.join(temp_name(".refs-main"));
            fs::create_dir_all(&refs)
                .map_err(|e| e.to_string())
                .and_then(|()| crate::write_synced(&refs.join("main"), &temp, commit.as_bytes()))
                .map_err(|e| Stop::Failed(format!("cannot write {}: {e}", refs.display())))?;
        }
        Ok(to.paths(&remote.parts[0]).1)
    }

    /// Puts `p` at `path` in the snapshot of the repo's cache folder and commit `at`, from its blob
    /// `dest`, under the blob's lock: nothing when the snapshot holds it, a link when the blob is
    /// there and hashes right, else a fetch first. True when this run fetched the blob.
    #[allow(clippy::too_many_arguments)]
    fn cache_part(
        &self,
        id: &str,
        repo: &str,
        remote: &Remote,
        p: &Part,
        (dir, commit): (&Path, &str),
        (dest, path): (&Path, &Path),
        stop: &AtomicBool,
        progress: &mut Progress,
    ) -> Result<bool, Stop> {
        let _held = lock_blob(dir, p, stop)?;
        if holds(path, p) {
            progress.received += p.size;
            return Ok(false);
        }
        // A blob this run did not fetch (another snapshot's, or a download stopped before its
        // link) is hashed before it goes live: its name is the hash it must have.
        let whole = fs::metadata(dest).is_ok_and(|m| m.len() == p.size);
        let good = whole && {
            let hash = hash_file(dest, stop)?;
            p.sha256
                .as_deref()
                .is_some_and(|h| h.eq_ignore_ascii_case(&hash))
        };
        if good {
            progress.received += p.size;
        } else {
            // A damaged blob goes: a fetch would resume past its end.
            if whole {
                fs::remove_file(dest)
                    .map_err(|e| Stop::Failed(format!("cannot replace {}: {e}", dest.display())))?;
            }
            let got = self.fetch_part(id, repo, remote, p, dest, commit, stop, progress);
            // Its partial is this run's only while the lock is held.
            if let Err(Stop::Cancelled) = got {
                let _ = larch_fetch::remove_partial(dest);
            }
            got?;
        }
        link(dest, path, p.path.matches('/').count(), !good)
            .map_err(|e| Stop::Failed(format!("cannot save {}: {e}", path.display())))?;
        Ok(!good)
    }

    /// Fetches one part at revision `at` into `dest`'s partial file, resuming what is there, and
    /// checks its size and hash.
    #[allow(clippy::too_many_arguments)]
    fn fetch_part(
        &self,
        id: &str,
        repo: &str,
        remote: &Remote,
        p: &Part,
        dest: &Path,
        at: &str,
        stop: &AtomicBool,
        progress: &mut Progress,
    ) -> Result<(String, String), Stop> {
        use larch_fetch::DownloadError as E;
        let path = larch_fetch::part_path(dest);
        let what = format!("{repo}/{}", p.path);
        let (received, fetched) = (progress.received, progress.fetched);
        // ponytail: retain the symbolic revision when the server omits x-repo-commit;
        // require an immutable revision when the Hub contract guarantees one.
        let revision = Mutex::new("main".to_owned());
        // Where resolve redirected (the CDN's signed URL): the ranges after the first go there
        // straight, since a Hub round trip per 8 MiB piece would cost about as much as the piece.
        // It takes no token, and one the CDN refuses (it expired) sends the next range via resolve.
        let direct = Mutex::new(None::<String>);
        // Taken once with the URL: a Hub changed in Settings mid-download must not send this part's
        // remaining ranges through an agent or with a token made for another address.
        let hub = self.hub.at();
        let url = hub.resolve_url(repo, at, &p.path);
        let request = |start: u64, end: Option<u64>, etag: Option<&str>| {
            let range = match end {
                Some(end) => format!("bytes={start}-{end}"),
                None => format!("bytes={start}-"),
            };
            let mut headers = vec![("Range", range.as_str())];
            if let Some(etag) = etag {
                headers.push(("If-Range", etag));
            }
            let cdn = lock(&direct).clone();
            if let Some(cdn) = cdn {
                match larch_fetch::get(&hub.agent, &cdn, None, &headers) {
                    Err(e) if matches!(*e, ureq::Error::Status(401 | 403 | 404 | 410, _)) => {
                        *lock(&direct) = None;
                    }
                    r => return r,
                }
            }
            let response = hub.get(&hub.agent, &url, &headers)?;
            if response.get_url() != url {
                *lock(&direct) = Some(response.get_url().to_owned());
            }
            if let Some(commit) = response.header("x-repo-commit") {
                *lock(&revision) = commit.into();
            }
            Ok(response)
        };
        larch_fetch::download_parallel(dest, p.sha256.as_deref(), p.size, request, |have, got| {
            progress.received = received + have;
            progress.fetched = fetched + got;
            if progress.last.elapsed() >= TICK {
                progress.last = Instant::now();
                self.progress(id, repo, remote, progress);
            }
            !stop.load(Ordering::Relaxed)
        }).map(|hash| (hash, revision.into_inner().unwrap_or_else(PoisonError::into_inner))).map_err(|e| {
            // The listing it was checked against may be an older revision's: the next try lists
            // the repo again.
            let moved = match &e {
                E::Range | E::Oversize | E::Short | E::Checksum => true,
                E::Http(e) => matches!(**e, ureq::Error::Status(404, _)),
                _ => false,
            };
            if moved {
                lock(&self.hub.trees).remove(repo);
            }
            match e {
            E::Cancelled => Stop::Cancelled,
            E::Http(e) => Stop::Failed(http_error(&hub, e, &what)),
            E::Write(e) => Stop::Failed(format!("cannot write {}: {e}", path.display())),
            E::Save(e) => Stop::Failed(format!("cannot save {}: {e}", dest.display())),
            E::Read(e) => Stop::Failed(format!("The download of {what} stopped: {e}. Try again to resume it.")),
            E::Short => Stop::Failed(format!("The download of {what} stopped early. Try again to resume it.")),
            // A split model's later parts need the room too.
            E::NoSpace { need, free } => Stop::Failed(format!("{} What came down so far is kept: the next try resumes it.", no_space(&what, need + progress.after, free))),
            E::Range => Stop::Failed(format!("Hugging Face sent the wrong part of {what}.")),
            E::Oversize => Stop::Failed(format!("Hugging Face sent more of {what} than its size; the download was deleted. Try again.")),
            E::Checksum => Stop::Failed(format!("{what} does not match its checksum on Hugging Face; the download was deleted. Try again.")),
            }
        })
    }

    fn progress(&self, id: &str, repo: &str, remote: &Remote, p: &Progress) {
        let total_bytes = remote.file.size_bytes;
        // None once it was told as cancelled: the window has let its row go.
        match (lock(&self.hub.jobs).iter_mut())
            .find(|j| j.info.id == id && j.info.state == "running")
        {
            Some(j) => j.info.received_bytes = p.received,
            None => return,
        }
        (self.emit)(Event::DownloadProgress(DownloadProgress {
            id: id.into(),
            repo: repo.into(),
            file: remote.file.file.clone(),
            received_bytes: p.received,
            total_bytes,
            bytes_per_sec: p.fetched as f64 / p.started.elapsed().as_secs_f64().max(1e-3),
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// After a new Hub or token, nothing the previous one said is kept: the caches are emptied,
    /// and a read that started before the change is not cached when it lands.
    #[test]
    fn a_new_hub_forgets_the_previous_ones_answers() {
        let data = std::env::temp_dir().join(format!("larch-hub-epoch-{}", std::process::id()));
        let hub = Hub::new(None, &data);
        let key = || ("o/r".to_owned(), "mmproj.gguf".to_owned());
        hub.keep(&hub.projectors, hub.epoch(), key(), true);
        let started = hub.epoch();
        hub.forget();
        assert!(lock(&hub.projectors).is_empty());
        hub.keep(&hub.projectors, started, key(), true);
        assert!(
            lock(&hub.projectors).is_empty(),
            "an answer from before is dropped"
        );
        hub.keep(&hub.projectors, hub.epoch(), key(), false);
        assert_eq!(lock(&hub.projectors).get(&key()), Some(&false));
    }

    /// A token is one header value: Hugging Face's or a mirror's own, never a header, a space or
    /// a line break; and it is shown only by its end.
    #[test]
    fn a_token_is_one_header_value() {
        for t in [
            "hf_abcdefghijklmnopWXYZ",
            "cmVmdGtuOjAxOjE3MzQ1Njc4OTA6YWJj",
            "eyJ2ZXIiOiIyIn0.a-b_c~d+e/f==",
        ] {
            assert_eq!(check_token(t), Ok(()), "{t}");
        }
        for t in [
            "hf_short",
            "Bearer hf_abcdefghijkl",
            "hf_abcdefghij\r\nX: y",
            "abcdefghij=k",
            "===========",
            "hf_abcdéfghijkl",
        ] {
            assert!(check_token(t).is_err(), "{t}");
        }
        // A mirror's JWT (JFrog Artifactory's runs past 700 characters) passes, up to 4096.
        let jwt = format!(
            "eyJhbGciOiJSUzI1NiJ9.{}.{}",
            "a".repeat(600),
            "b-_c".repeat(40)
        );
        assert_eq!(check_token(&jwt), Ok(()));
        assert_eq!(check_token(&"a".repeat(4096)), Ok(()));
        assert!(check_token(&"a".repeat(4097)).is_err());
        assert_eq!(token_hint("hf_abcdefghijklmnopWXYZ"), "hf_…WXYZ");
        assert_eq!(token_hint("cmVmdGtuOjAxOjE3MzQ1Njc4OTA6YWJj"), "…YWJj");
    }

    #[test]
    fn cancel_ends_the_check_of_a_finished_file() {
        let file = std::env::temp_dir().join(format!("larch-hash-file-{}", std::process::id()));
        fs::write(&file, "gguf").unwrap();
        let checked = [false, true].map(|stop| hash_file(&file, &AtomicBool::new(stop)));
        fs::remove_file(&file).unwrap();
        let whole = larch::bench::hex(&larch::bench::sha256(b"gguf"));
        assert!(matches!(&checked[0], Ok(sha256) if *sha256 == whole));
        assert!(matches!(checked[1], Err(Stop::Cancelled)));
    }

    #[test]
    fn finished_parts_are_recorded_in_the_model_index() {
        let data = std::env::temp_dir().join(format!("larch-model-index-{}", std::process::id()));
        fs::create_dir(&data).unwrap();
        let app = App::new(data.clone(), larch_kernels::CPU, |_| {}).unwrap();
        let dest = data.join("models").join("model.gguf");
        fs::write(&dest, b"model bytes").unwrap();
        let remote = Remote {
            file: HfFile {
                file: "model.gguf".into(),
                parts: vec!["model.gguf".into()],
                size_bytes: 11,
                quant: String::new(),
                downloaded: false,
                mmproj: None,
            },
            parts: vec![Part {
                path: "model.gguf".into(),
                size: 11,
                sha256: None,
                local: None,
            }],
            projector: None,
        };
        assert!(
            app.inner
                .fetch(
                    "job",
                    "org/model",
                    &remote,
                    &Target::Library(data.join("models")),
                    &AtomicBool::new(false),
                    &mut Vec::new()
                )
                .is_ok()
        );
        // A part already there is not hashed after Cancel: it takes seconds a GB.
        let stopped = &AtomicBool::new(true);
        let models = Target::Library(data.join("models"));
        let got = (app.inner).fetch(
            "job",
            "org/model",
            &remote,
            &models,
            stopped,
            &mut Vec::new(),
        );
        assert!(matches!(got, Err(Stop::Cancelled)));
        assert_eq!(
            larch_fetch::index_read(&data).unwrap(),
            [larch_fetch::IndexEntry {
                file: dest.to_string_lossy().into(),
                repo: "org/model".into(),
                revision: "main".into(),
                sha256: larch_fetch::sha256_file(&dest).unwrap(),
                size: 11,
                alias: None,
            }]
        );
        drop(app);
        fs::remove_dir_all(data).unwrap();
    }

    /// Where no link can be made, as on Windows without Developer Mode, a blob this download
    /// fetched moves into the snapshot and one there before is copied; deleting the snapshot's
    /// copy leaves the blob, which another snapshot may hold.
    #[test]
    fn without_links_the_file_goes_in_the_snapshot() {
        let dir = std::env::temp_dir().join(format!("larch-no-links-{}", std::process::id()));
        let blobs = dir.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        let no_links = |_: &Path, _: &Path| Err(io::Error::other("no links here"));
        let (new, old) = (blobs.join("aa"), blobs.join("bb"));
        fs::write(&new, b"new").unwrap();
        fs::write(&old, b"old").unwrap();
        let snapshot = dir.join("snapshots/c0ffee");
        let (moved, copied) = (snapshot.join("Q4/m.gguf"), snapshot.join("o.gguf"));
        link_with(&new, &moved, 1, true, no_links).unwrap();
        link_with(&old, &copied, 0, false, no_links).unwrap();
        assert_eq!(fs::read(&moved).unwrap(), b"new");
        assert!(!new.exists());
        assert_eq!(fs::read(&copied).unwrap(), b"old");
        assert!(old.exists());
        crate::remove_model_file(&copied).unwrap();
        assert!(!copied.exists() && old.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn quant_from_file_names() {
        for (name, want) in [
            ("model-Q4_K_M.gguf", "Q4_K_M"),
            ("model.Q8_0.gguf", "Q8_0"),
            ("model-f16.gguf", "F16"),
            ("model-bf16-00001-of-00002.gguf", "BF16"),
            ("Model-IQ4_XS.gguf", "IQ4_XS"),
            ("model-UD-Q4_K_XL.gguf", "Q4_K_XL"),
            ("model_q5_k_s.gguf", "Q5_K_S"),
            ("model-7B-instruct.gguf", ""),
        ] {
            assert_eq!(quant(name), want, "{name}");
        }
    }

    #[test]
    fn hub_architectures_larch_runs() {
        assert!(arch_runs("qwen35") && arch_runs("llama"));
        assert!(!arch_runs("dflash") && !arch_runs("clip") && !arch_runs(""));
    }

    /// A token goes only with a URL on the Hub: the endpoint's scheme, host and port.
    #[test]
    fn only_the_hubs_own_urls_are_on_it() {
        let hub = At::new(DEFAULT_HUB.into(), None);
        assert!(hub.holds("https://huggingface.co/api/models?cursor=b"));
        assert!(hub.holds("https://HuggingFace.co:443/api/models"));
        for url in [
            "http://huggingface.co/api/models",
            "https://huggingface.co:8443/api/models",
            "https://cdn.huggingface.co/api/models",
            "https://huggingface.co.example/api/models",
            "https://example.com/?https://huggingface.co",
            "/api/models",
        ] {
            assert!(!hub.holds(url), "{url}");
        }
    }

    /// A token saved before a saved token named its Hub (no `hub` in hf-token.json) is
    /// huggingface.co's: sent there, and to no other Hub.
    #[test]
    fn a_token_saved_without_its_hub_goes_to_huggingface_co() {
        // `HF_TOKEN` is sent in its place, to whichever Hub is in use.
        if env_token().is_some() {
            return;
        }
        let data = std::env::temp_dir().join(format!("larch-hf-legacy-{}", std::process::id()));
        fs::create_dir_all(&data).unwrap();
        let token = "hf_abcdefghijklmnopWXYZ";
        fs::write(data.join(TOKEN_FILE), format!(r#"{{"token":"{token}"}}"#)).unwrap();
        let saved = saved_token(&data);
        assert_eq!(saved, Some((token.into(), DEFAULT_HUB.into())));
        let hf = At::new(DEFAULT_HUB.into(), saved.clone());
        assert_eq!(hf.token().as_deref(), Some(token));
        assert_eq!(
            At::new("https://mirror.example".into(), saved).token(),
            None
        );
        fs::remove_dir_all(data).unwrap();
    }

    /// A Hub is read in its parsed spelling, as `check_hub` saves one: `LARCH_HF_ENDPOINT` set to
    /// another spelling of huggingface.co is huggingface.co, and gets the token saved for it.
    #[test]
    fn a_hub_is_read_in_its_parsed_spelling() {
        let saved = Some(("hf_abcdefghijklmnopWXYZ".to_owned(), DEFAULT_HUB.to_owned()));
        let hf = At::new(DEFAULT_HUB.into(), saved.clone());
        for typed in [
            "https://HuggingFace.co",
            "https://huggingface.co:443",
            "https://huggingface.co/",
        ] {
            let hub = At::new(typed.into(), saved.clone());
            assert_eq!(hub.endpoint, DEFAULT_HUB, "{typed}");
            assert_eq!(hub.token(), hf.token(), "{typed}");
        }
    }

    /// A Hub on plain http to another computer gets no token, saved or `HF_TOKEN`, and its refusal
    /// says why; plain http to this computer (a local mirror) and https still get one.
    #[test]
    fn a_plain_http_hub_elsewhere_gets_no_token() {
        let at = |hub: &str| {
            At::new(
                hub.into(),
                Some(("hf_abcdefghijklmnopWXYZ".into(), hub.into())),
            )
        };
        for hub in ["http://mirror.example", "http://10.0.0.5:8080"] {
            assert_eq!(at(hub).token(), None, "{hub}");
        }
        for hub in [
            "http://localhost:8080",
            "http://127.0.0.1:8080",
            "https://mirror.example",
        ] {
            assert!(at(hub).token().is_some(), "{hub}");
        }
        let refused = || {
            Box::new(ureq::Error::Status(
                401,
                ureq::Response::new(401, "", "").unwrap(),
            ))
        };
        let plain = http_error(&at("http://mirror.example"), refused(), "the model search");
        assert!(
            plain.starts_with(
                "http://mirror.example asks for a token, and Larch sends none over plain http"
            ),
            "{plain}"
        );
        assert_eq!(
            http_error(&at("https://mirror.example"), refused(), "x"),
            AUTH
        );
    }

    #[test]
    fn link_header_next() {
        let link =
            r#"<https://hub/api?cursor=a>; rel="prev", <https://hub/api?cursor=b>; rel="next""#;
        assert_eq!(next_link(link).as_deref(), Some("https://hub/api?cursor=b"));
        assert_eq!(next_link(r#"<https://hub/x>; rel="prev""#), None);
    }
}
