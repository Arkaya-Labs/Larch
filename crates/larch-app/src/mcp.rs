//! The MCP servers the user installed from the app's MCP tools page: kept in `<data>/mcp.json`,
//! their sign-ins in `<data>/mcp-auth.json` (both readable by the user alone: they can hold keys
//! and tokens), connected in the background, and their tools handed to each chat as it opens
//! (`Hub::chat_tools`). A remote server behind OAuth is signed in to with `Hub::sign_in`.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Sender},
    },
    time::Duration,
};

use larch_agent::{
    mcp::{
        client::{self, McpError, RemoteTool, Server, Transport},
        oauth::{self, Auth, Callback, Grant, Registered},
    },
    runtime::driver::{StepTool, StepToolSource},
    tool::{Tool, ToolCtx, ToolError, ToolSpec},
};
use serde::{Deserialize, Serialize};

use crate::contract::{McpChanged, McpSearch, McpServer, McpServerStatus, McpSignIn, McpToolInfo};
use crate::{Emit, Event};

/// The official MCP Registry's server list.
const REGISTRY: &str = "https://registry.modelcontextprotocol.io/v0/servers";
/// Servers one user can install.
const MAX_SERVERS: usize = 32;
const MASK: &str = "••••";
/// How long a sign-in waits for the browser.
const SIGN_IN_WAIT: Duration = Duration::from_secs(300);

#[derive(Clone, Debug, PartialEq)]
enum State {
    Off,
    Connecting,
    Connected,
    NeedsAuth(String),
    Error(String),
}

struct Entry {
    saved: McpServer,
    live: Arc<Server>,
    state: State,
    /// Moved ([`next_attempt`]) by a new sign-in, a sign-out, a cancel or a turn-off: an older
    /// sign-in's result is dropped.
    attempt: u64,
    /// Where a pasted final URL goes while a sign-in waits.
    paste: Option<Sender<String>>,
    /// The scope a call's 403 (`insufficient_scope`) asked for: the next sign-in asks for it.
    step_up: Option<String>,
    /// Its install is in mcp.json, so a grant naming it outlives this session (`grants`).
    persisted: bool,
}

/// `<data>/mcp-auth.json`: each server's sign-in, and the client each authorization server
/// registered (reused while its loopback port is free).
#[derive(Default, Serialize, Deserialize)]
struct AuthFile {
    #[serde(default)]
    grants: BTreeMap<String, Grant>,
    #[serde(default)]
    clients: BTreeMap<String, Registered>,
}

/// A sign-in attempt's number, never given twice: a sign-in begun on a server since removed is
/// not taken for one on the server added again under its id.
fn next_attempt() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// The installed servers and their connections.
pub struct Hub {
    file: PathBuf,
    /// Every install this copy of Larch has listed: one in mcp.json that is not here was added by
    /// another copy running on the same folder, and stays there ([`Hub::save`]).
    listed: Mutex<BTreeSet<String>>,
    auth_file: Arc<(PathBuf, Mutex<AuthFile>)>,
    logs: PathBuf,
    emit: Emit,
    entries: Arc<Mutex<Vec<Entry>>>,
    /// Changes whenever the tools a new chat would get may change; an idle chat opened at another
    /// version reopens (`App::open`).
    version: Arc<AtomicU64>,
}

/// `path`'s JSON, or the default when there is none. One that cannot be read or parsed (a hand
/// edit, a newer version's format) is moved to `<file>.bad`: the next save writes only what
/// loaded and would end every server or sign-in in it.
fn read_saved<T: serde::de::DeserializeOwned + Default>(path: &Path) -> T {
    let got = fs::read(path)
        .map_err(|e| e.kind() == std::io::ErrorKind::NotFound)
        .and_then(|b| serde_json::from_slice(&b).map_err(|_| false));
    match got {
        Ok(v) => v,
        Err(true) => T::default(),
        Err(false) => {
            // A file that cannot be moved cannot be replaced either: the save fails, the file stays.
            let _ = fs::rename(path, path.with_extension("json.bad"));
            T::default()
        }
    }
}

/// Holds `path`'s lock file until it is dropped, so two copies of Larch on one data folder change
/// `path` in turn. Best effort: on a disk without file locks the change goes ahead.
fn hold(path: &Path) -> Option<fs::File> {
    let file = (fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true))
    .open(path.with_extension("lock"))
    .ok()?;
    file.lock().ok()?;
    Some(file)
}

/// Makes `change` to mcp-auth.json as it is on disk now, where another copy of Larch may have
/// saved a sign-in since this one read it, and keeps the result in memory too, saved or not.
fn change_auth(
    (path, held): &(PathBuf, Mutex<AuthFile>),
    change: impl FnOnce(&mut AuthFile),
) -> Result<(), String> {
    let mut f = lock(held);
    let _turn = hold(path);
    if let Some(now) = (fs::read(path).ok()).and_then(|b| serde_json::from_slice(&b).ok()) {
        *f = now;
    }
    change(&mut f);
    let json = serde_json::to_vec_pretty(&*f).map_err(|e| e.to_string())?;
    write_private(path, &json)
}

/// The temporary file [`write_private`] writes `path` through.
pub(crate) fn private_temp(path: &Path) -> PathBuf {
    path.with_extension("json.tmp")
}

/// Writes `json` to `path` readable by the user alone, through a synced temporary file, which a
/// failed write deletes: it may hold a secret.
pub(crate) fn write_private(path: &Path, json: &[u8]) -> Result<(), String> {
    let temp = private_temp(path);
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    (opts.open(&temp))
        .and_then(|mut f| {
            f.write_all(json)?;
            f.sync_all()
        })
        .and_then(|()| fs::rename(&temp, path))
        .map_err(|e| {
            let _ = fs::remove_file(&temp);
            format!("cannot write {}: {e}", path.display())
        })
}

/// A step tool that runs only while its server (id and install) is still on and trusted, so
/// untrusting a server stops a step's calls at once rather than at the next step. Otherwise it
/// runs as its tool.
struct Trusted {
    tool: Box<dyn Tool>,
    entries: std::sync::Weak<Mutex<Vec<Entry>>>,
    id: String,
    install: String,
}

impl Trusted {
    /// Refused once the server is off, untrusted or gone.
    fn check(&self) -> Result<(), ToolError> {
        let entries = self.entries.upgrade();
        let live = entries.as_ref().is_some_and(|entries| {
            (lock(entries).iter()).any(|e| {
                e.saved.id == self.id
                    && e.saved.install == self.install
                    && e.saved.trusted
                    && e.saved.enabled
            })
        });
        if !live {
            return Err(ToolError::Outside(
                "this server is no longer trusted in tasks".into(),
            ));
        }
        Ok(())
    }
}

impl Tool for Trusted {
    fn spec(&self) -> ToolSpec {
        self.tool.spec()
    }

    fn call(&self, args: &serde_json::Value, ctx: &ToolCtx) -> Result<String, ToolError> {
        self.check()?;
        self.tool.call(args, ctx)
    }

    fn call_or_stop(
        &self,
        args: &serde_json::Value,
        ctx: &ToolCtx,
        stop: &AtomicBool,
    ) -> Result<String, ToolError> {
        self.check()?;
        self.tool.call_or_stop(args, ctx, stop)
    }

    fn prepare(
        &self,
        args: &serde_json::Value,
        ctx: &ToolCtx,
    ) -> Result<serde_json::Value, ToolError> {
        self.tool.prepare(args, ctx)
    }

    fn opens<'a>(&self, args: &'a serde_json::Value) -> Option<&'a str> {
        self.tool.opens(args)
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A connection found its sign-in gone or short: the card says so, and a 403 for a scope the token
/// lacks (`insufficient_scope`) keeps that scope for the next sign-in to ask for (step-up).
fn needs_auth(entries: &Mutex<Vec<Entry>>, id: &str, e: &McpError) {
    if let Some(entry) = lock(entries).iter_mut().find(|x| x.saved.id == id) {
        entry.state = State::NeedsAuth(e.to_string());
        if let McpError::NeedsAuth {
            challenge,
            scope_short: true,
        } = e
        {
            entry.step_up = challenge.scope.clone().or(entry.step_up.take());
        }
    }
}

/// The capability a workflow run holds to call a server's read tools: its id and install.
fn capability(s: &McpServer) -> String {
    format!("mcp.{}.{}", s.id, s.install)
}

/// A new install's identity: 128 random bits, so no two installs share one, even two that
/// `Hub::load` names within one tick of a coarse clock.
fn new_install() -> String {
    oauth::random_token(16)
}

/// The user set an Authorization header: their own token, so no sign-in is offered or used.
fn own_auth(t: &Transport) -> bool {
    matches!(t, Transport::Http { headers, .. } if headers.keys().any(|k| k.eq_ignore_ascii_case("authorization")))
}

impl Hub {
    /// Reads `<data>/mcp.json` and `<data>/mcp-auth.json`, and starts connecting every server that
    /// is on.
    pub fn load(data: &Path, emit: Emit) -> Hub {
        let file = data.join("mcp.json");
        let saved: Vec<McpServer> = read_saved(&file);
        let auth_path = data.join("mcp-auth.json");
        let auth: AuthFile = read_saved(&auth_path);
        let hub = Hub {
            entries: Arc::new(Mutex::new(Vec::new())),
            auth_file: Arc::new((auth_path, Mutex::new(auth))),
            file,
            logs: data.join("mcp-logs"),
            listed: Mutex::default(),
            emit,
            version: Arc::new(AtomicU64::new(0)),
        };
        // Saved before installs had an identity: give each one now, so its grants name it.
        let named = saved.iter().any(|s| s.install.is_empty());
        for mut s in saved {
            let persisted = !s.install.is_empty();
            if !persisted {
                s.install = new_install();
            }
            lock(&hub.listed).insert(s.install.clone());
            let live = hub.server(&s);
            lock(&hub.entries).push(Entry {
                state: State::Off,
                saved: s,
                live,
                attempt: next_attempt(),
                paste: None,
                step_up: None,
                persisted,
            });
        }
        if named {
            // Best effort: unsaved, the next load names them again, so `grants` gives them none
            // until a save lands.
            let _ = hub.save(&mut lock(&hub.entries));
        }
        let on: Vec<String> = (lock(&hub.entries).iter())
            .filter(|e| e.saved.enabled)
            .map(|e| e.saved.id.clone())
            .collect();
        for id in on {
            hub.connect_later(&id);
        }
        hub
    }

    /// The version a chat opened at ([`Hub`]'s `version`).
    pub fn version(&self) -> u64 {
        self.version.load(Ordering::Relaxed)
    }

    fn bump(&self) {
        self.version.fetch_add(1, Ordering::Relaxed);
    }

    fn server(&self, s: &McpServer) -> Arc<Server> {
        let _ = fs::create_dir_all(&self.logs);
        let log = Some(self.logs.join(format!("{}.log", s.id)));
        let auth = match &s.transport {
            Transport::Http { .. } if !own_auth(&s.transport) => {
                let grant = lock(&self.auth_file.1).grants.get(&s.id).cloned();
                let (store, id) = (self.auth_file.clone(), s.id.clone());
                // Called by `Auth` as it commits a sign-in, a refresh or a sign-out; its error says
                // the file still holds the old sign-in.
                let save: oauth::SaveGrant = Box::new(move |g: Option<&Grant>| {
                    change_auth(&store, |f| {
                        match g {
                            Some(g) => f.grants.insert(id.clone(), g.clone()),
                            None => f.grants.remove(&id),
                        };
                    })
                });
                Some(Arc::new(Auth::new(grant, save)))
            }
            _ => None,
        };
        let live = Server::with_auth(&s.id, s.transport.clone(), log, auth);
        // A call in a chat that finds the sign-in gone shows on the card. The entries are held
        // weakly: they own this server, so a strong hold would keep both alive past the hub.
        let (entries, emit, version, id, install) = (
            Arc::downgrade(&self.entries),
            self.emit.clone(),
            self.version.clone(),
            s.id.clone(),
            s.install.clone(),
        );
        live.set_on_needs_auth(Arc::new(move |e: &McpError| {
            let Some(entries) = entries.upgrade() else {
                return;
            };
            // A removed server's late answer says nothing of the one added again under its id.
            if !(lock(&entries).iter()).any(|x| x.saved.id == id && x.saved.install == install) {
                return;
            }
            needs_auth(&entries, &id, e);
            version.fetch_add(1, Ordering::Relaxed);
            emit(Event::Mcp(McpChanged { id: id.clone() }));
        }));
        live
    }

    /// The servers, with every env and header value masked.
    pub fn list(&self) -> Vec<McpServerStatus> {
        lock(&self.entries).iter().map(status).collect()
    }

    /// Installs a server, untrusted and under a new install identity; on, it starts connecting.
    pub fn add(&self, mut server: McpServer) -> Result<(), String> {
        check(&server)?;
        // Only `set_trusted` trusts, and no grant saved for an earlier install reaches this one.
        server.trusted = false;
        server.install = new_install();
        {
            let mut entries = lock(&self.entries);
            if entries.iter().any(|e| e.saved.id == server.id) {
                return Err(format!(
                    "a server named '{}' is installed already",
                    server.id
                ));
            }
            if entries.len() >= MAX_SERVERS {
                return Err(format!(
                    "{MAX_SERVERS} servers are installed: remove one first"
                ));
            }
            let live = self.server(&server);
            entries.push(Entry {
                saved: server.clone(),
                live,
                state: State::Off,
                attempt: next_attempt(),
                paste: None,
                step_up: None,
                persisted: false,
            });
            // Unsaved, it is not installed: a retry would find it "installed already".
            if let Err(e) = self.save(&mut entries) {
                entries.pop();
                return Err(e);
            }
        }
        if server.enabled {
            self.connect_later(&server.id);
        }
        Ok(())
    }

    /// Uninstalls a server: its connection closes, its program stops, its sign-in is forgotten.
    pub fn remove(&self, id: &str) -> Result<(), String> {
        let (live, forgotten) = {
            let mut entries = lock(&self.entries);
            let at = (entries.iter().position(|e| e.saved.id == id)).ok_or_else(|| unknown(id))?;
            let e = entries.remove(at);
            // Unsaved, it is still installed and running: it comes back at the next start.
            if let Err(err) = self.save(&mut entries) {
                entries.insert(at, e);
                return Err(err);
            }
            // Before the lock goes and ahead of the close, which may wait: sign-ins are saved by
            // id, and a server added again under this one would take this sign-in, or lose its own.
            let forgotten = e.live.auth().map_or(Ok(()), |a| a.set(None));
            (e.live, forgotten)
        };
        live.close();
        self.bump();
        forgotten.map_err(|e| {
            format!("the server is removed, but its saved sign-in could not be deleted ({e}): it stays in mcp-auth.json until the file can be written")
        })
    }

    /// Trusts a server's read-only labels for workflows, or stops: the next step takes it.
    pub fn set_trusted(&self, id: &str, on: bool) -> Result<(), String> {
        let mut entries = lock(&self.entries);
        let e = (entries.iter_mut().find(|e| e.saved.id == id)).ok_or_else(|| unknown(id))?;
        let was = std::mem::replace(&mut e.saved.trusted, on);
        if let Err(err) = self.save(&mut entries) {
            // Trust that could not be saved is not given; taken back, it is gone for this session
            // even so.
            if let Some(e) = entries.iter_mut().find(|e| e.saved.id == id) {
                e.saved.trusted = was && on;
            }
            return Err(err);
        }
        drop(entries);
        (self.emit)(Event::Mcp(McpChanged { id: id.into() }));
        Ok(())
    }

    /// Turns a server on (it connects) or off (it closes; chats that hold its tools get an error).
    pub fn set_enabled(&self, id: &str, on: bool) -> Result<(), String> {
        let live = {
            let mut entries = lock(&self.entries);
            let at = (entries.iter().position(|e| e.saved.id == id)).ok_or_else(|| unknown(id))?;
            let was = std::mem::replace(&mut entries[at].saved.enabled, on);
            // Unsaved, the switch has not moved: an Off card over a running server would lie.
            if let Err(err) = self.save(&mut entries) {
                entries[at].saved.enabled = was;
                return Err(err);
            }
            let e = &mut entries[at];
            if !on {
                e.state = State::Off;
                e.attempt = next_attempt();
                e.paste = None;
            }
            e.live.clone()
        };
        if on {
            self.connect_later(id);
        } else {
            live.close();
            self.bump();
        }
        Ok(())
    }

    /// Connects now (if it is not) and lists the tools.
    pub fn test(&self, id: &str) -> Result<Vec<McpToolInfo>, String> {
        let live = self.live(id)?;
        self.set_state(id, &live, State::Connecting);
        let got = live.connect();
        // Testing a server that is off leaves it neither running nor able to start again.
        let on =
            (lock(&self.entries).iter()).any(|e| Arc::ptr_eq(&e.live, &live) && e.saved.enabled);
        let state = match &got {
            _ if !on => {
                live.close();
                State::Off
            }
            Ok(_) => State::Connected,
            Err(e @ McpError::NeedsAuth { .. }) => State::NeedsAuth(e.to_string()),
            Err(e) => State::Error(e.to_string()),
        };
        self.set_state(id, &live, state);
        self.bump();
        got.map(|tools| tools.iter().map(|t| info(id, t)).collect())
            .map_err(|e| e.to_string())
    }

    /// Starts a sign-in: finds the server's sign-in service, registers with it if needed, and
    /// returns the page to open in the browser (and its host, shown first). The rest runs on a
    /// thread: the browser's return (or a pasted final URL, `sign_in_finish`), the token, the
    /// connection, `mcp:status`.
    pub fn sign_in(&self, id: &str) -> Result<McpSignIn, String> {
        let (url, live, attempt, step_up) = {
            let mut entries = lock(&self.entries);
            let e = (entries.iter_mut().find(|e| e.saved.id == id)).ok_or_else(|| unknown(id))?;
            let Transport::Http { url, .. } = &e.saved.transport else {
                return Err("only a remote (URL) server signs in; a program on this computer signs in its own way".into());
            };
            if own_auth(&e.saved.transport) {
                return Err("this server uses the Authorization header you set; remove it to sign in instead".into());
            }
            // A sign-out, a cancel or a removal from here on wins: each moves the attempt, or takes
            // the entry, and this sign-in commits only as this attempt. One that waited is over.
            e.attempt = next_attempt();
            e.paste = None;
            (url.clone(), e.live.clone(), e.attempt, e.step_up.clone())
        };
        let auth = live.auth().cloned().ok_or("this server has no sign-in")?;
        let challenge = oauth::probe(&url);
        let (resource, server) = oauth::discover(&url, &challenge).map_err(|e| e.to_string())?;
        // A registered client is reused while its loopback port is free; else register again.
        let cached = lock(&self.auth_file.1).clients.get(&server.issuer).cloned();
        let port = cached
            .as_ref()
            .and_then(|c| url::Url::parse(&c.redirect_uri).ok()?.port());
        let callback =
            Callback::bind(port).map_err(|e| format!("cannot listen for the sign-in: {e}"))?;
        let reused = cached.filter(|c| c.redirect_uri == callback.redirect_uri());
        let client = match reused.clone() {
            Some(c) => c,
            None => {
                let c = oauth::register(&server, &callback.redirect_uri())
                    .map_err(|e| e.to_string())?;
                change_auth(&self.auth_file, |f| {
                    f.clients.insert(server.issuer.clone(), c.clone());
                })?;
                c
            }
        };
        // The scope a call was refused for (step-up) and those the sign-in it replaces has, else the
        // server's challenge, else its metadata.
        let had = (lock(&self.auth_file.1).grants.get(id)).and_then(|g| g.scope.clone());
        let step_up = step_up.map(|new| with_scopes(&new, had.as_deref().unwrap_or_default()));
        let scope = (step_up.or_else(|| challenge.scope.clone()))
            .or_else(|| (!resource.scopes.is_empty()).then(|| resource.scopes.join(" ")));
        let verifier = oauth::random_token(32);
        let state = oauth::random_token(16);
        let page = oauth::authorize_url(
            &server,
            &client,
            &verifier,
            &state,
            scope.as_deref(),
            &resource.resource,
        )
        .map_err(|e| e.to_string())?;
        let host = url::Url::parse(&page)
            .ok()
            .and_then(|u| u.host_str().map(str::to_owned))
            .unwrap_or_default();
        let (tx, pasted) = mpsc::channel();
        {
            let mut entries = lock(&self.entries);
            let e = (entries.iter_mut())
                .find(|e| e.saved.id == id && e.attempt == attempt)
                .ok_or("the sign-in was stopped before the browser opened")?;
            e.paste = Some(tx);
            e.state = State::NeedsAuth(format!("finish signing in at {host} in your browser"));
        }
        (self.emit)(Event::Mcp(McpChanged { id: id.into() }));
        let (entries, emit, version, id, auth_file) = (
            self.entries.clone(),
            self.emit.clone(),
            self.version.clone(),
            id.to_owned(),
            self.auth_file.clone(),
        );
        std::thread::spawn(move || {
            let current = || {
                lock(&entries)
                    .iter()
                    .any(|e| e.saved.id == id && e.attempt == attempt)
            };
            let done =
                (callback.wait(&state, SIGN_IN_WAIT, &pasted, &|| !current())).and_then(|code| {
                    oauth::exchange(&server, &client, &code, &verifier, &resource.resource)
                });
            // A reused registration the sign-in service may have forgotten (a restart, an expired
            // secret): dropped, so the next sign-in registers again rather than fail the same way
            // until mcp-auth.json is edited by hand. After a cancel too: the service's page that
            // says it does not know Larch is what the user cancels at.
            if let (Err(_), Some(c)) = (&done, &reused) {
                // Unsaved, it is gone for this session all the same, and the next sign-in's
                // registration writes the file again.
                let _ = change_auth(&auth_file, |f| {
                    if (f.clients.get(&server.issuer)).is_some_and(|x| x.client_id == c.client_id) {
                        f.clients.remove(&server.issuer);
                    }
                });
            }
            if !current() {
                return; // a newer sign-in, a removal or a turn-off took over
            }
            let grant = done.and_then(|g| {
                Grant {
                    scope: scope.clone(),
                    ..g
                }
                .for_endpoint(&url)
            });
            let state = match grant {
                Ok(grant) => {
                    // Kept only if no sign-out, cancel or newer sign-in came since this one began.
                    // The old sign-in's refresh meanwhile does not count: this one replaces it. A
                    // save that fails still leaves it signed in for this session.
                    let kept = commit_sign_in(&entries, &id, attempt, || {
                        let _ = auth.set(Some(grant));
                    });
                    if !kept {
                        return;
                    }
                    live.reconnect();
                    match live.connect() {
                        Ok(_) => State::Connected,
                        Err(e @ McpError::NeedsAuth { .. }) => State::NeedsAuth(e.to_string()),
                        Err(e) => State::Error(e.to_string()),
                    }
                }
                Err(e) => State::NeedsAuth(e.to_string()),
            };
            if let Some(e) = lock(&entries)
                .iter_mut()
                .find(|e| e.saved.id == id && e.attempt == attempt)
            {
                if state == State::Connected {
                    e.step_up = None;
                }
                e.state = state;
                e.paste = None;
            }
            version.fetch_add(1, Ordering::Relaxed);
            emit(Event::Mcp(McpChanged { id }));
        });
        Ok(McpSignIn { url: page, host })
    }

    /// Finishes a waiting sign-in with the address the browser ended on (when its return could
    /// not reach this computer).
    pub fn sign_in_finish(&self, id: &str, url: &str) -> Result<(), String> {
        // An address that does not parse is refused here, so the sign-in still waits for the
        // right one: in the sign-in it ended the whole wait.
        if url::Url::parse(url.trim()).is_err() {
            return Err(
                "that is not the address the browser ended on: copy all of it, from https://"
                    .into(),
            );
        }
        let entries = lock(&self.entries);
        let e = (entries.iter().find(|e| e.saved.id == id)).ok_or_else(|| unknown(id))?;
        let tx = e
            .paste
            .as_ref()
            .ok_or("no sign-in is waiting for this server: press Sign in first")?;
        tx.send(url.to_owned())
            .map_err(|_| "the sign-in already ended".to_owned())
    }

    /// Forgets the server's sign-in; its next call needs a new one. A sign-in or a refresh under
    /// way is dropped. `Err` when the saved sign-in could not be deleted: it is gone for this
    /// session, but would come back at the next start.
    pub fn sign_out(&self, id: &str) -> Result<(), String> {
        let (live, forgotten) = {
            let mut entries = lock(&self.entries);
            let e = (entries.iter_mut().find(|e| e.saved.id == id)).ok_or_else(|| unknown(id))?;
            // The attempt first: a sign-in waiting for the browser stops before it commits.
            e.attempt = next_attempt();
            e.paste = None;
            e.step_up = None;
            e.state = State::NeedsAuth("signed out".into());
            let forgotten = e.live.auth().map_or(Ok(()), |a| a.set(None));
            (e.live.clone(), forgotten)
        };
        live.reconnect();
        self.bump();
        (self.emit)(Event::Mcp(McpChanged { id: id.into() }));
        forgotten.map_err(|e| {
            format!("signed out for now, but the saved sign-in could not be deleted ({e}): it comes back when Larch restarts, until the file can be written")
        })
    }

    /// Stops a sign-in still waiting for the browser. Unlike [`Hub::sign_out`] the sign-in the
    /// server has stays (a scope step-up that is given up keeps the token that works), and the
    /// card shows the connection as it is now.
    pub fn cancel_sign_in(&self, id: &str) -> Result<(), String> {
        let mut entries = lock(&self.entries);
        let e = (entries.iter_mut().find(|e| e.saved.id == id)).ok_or_else(|| unknown(id))?;
        e.attempt = next_attempt();
        e.paste = None;
        drop(entries);
        self.connect_later(id);
        (self.emit)(Event::Mcp(McpChanged { id: id.into() }));
        Ok(())
    }

    /// The tools a new chat takes: those of every server that is on and connected, but those no
    /// chat can take (`larch_agent::left_out`), which the server's card names instead: every
    /// chat began on a notice of Notion's three.
    pub fn chat_tools(&self) -> Vec<Box<dyn Tool>> {
        let entries = lock(&self.entries);
        (entries.iter())
            .filter(|e| e.saved.enabled && e.state == State::Connected)
            .flat_map(|e| e.live.chat_tools())
            .filter(|t| larch_agent::left_out(&t.spec()).is_none())
            .map(|t| Box::new(t) as Box<dyn Tool>)
            .collect()
    }

    /// The grants a workflow saved now takes: one per server that is on and trusted
    /// (`capability`), so trusting a server later never widens a workflow saved before. None for
    /// an install not yet saved, which the next start would replace.
    pub fn grants(&self) -> Vec<String> {
        (lock(&self.entries).iter())
            .filter(|e| e.saved.enabled && e.saved.trusted && e.persisted)
            .map(|e| capability(&e.saved))
            .collect()
    }

    /// Model steps' tools: each step takes those of every trusted server on and connected as it
    /// starts, and calls the read-only ones its run's grants hold. A server labels its own tools
    /// read-only, so an untrusted one's never run unattended.
    pub fn step_tools(&self) -> StepToolSource {
        let entries = self.entries.clone();
        Arc::new(move || {
            (lock(&entries).iter())
                .filter(|e| e.saved.trusted && e.saved.enabled && e.state == State::Connected)
                .flat_map(|e| {
                    let capability = capability(&e.saved);
                    let (entries, id, install) = (
                        Arc::downgrade(&entries),
                        e.saved.id.clone(),
                        e.saved.install.clone(),
                    );
                    (e.live.chat_tools().into_iter()).map(move |t| StepTool {
                        tool: Arc::new(Trusted {
                            tool: Box::new(t),
                            entries: entries.clone(),
                            id: id.clone(),
                            install: install.clone(),
                        }),
                        capability: capability.clone(),
                    })
                })
                .collect()
        })
    }

    /// The servers as a dashboard source calls them, by id: each one's state and its tools, which
    /// run only while it is still on and trusted, as a step's do. The dashboard checks the state.
    pub(crate) fn dashboard_servers(&self) -> crate::dashboard::ConnectedServers {
        let entries = self.entries.clone();
        Arc::new(move |id: &str| {
            let list = lock(&entries);
            let e = (list.iter().find(|e| e.saved.id == id)).ok_or_else(|| unknown(id))?;
            let tools = (e.live.chat_tools().into_iter())
                .map(|t| {
                    Arc::new(Trusted {
                        tool: Box::new(t),
                        entries: Arc::downgrade(&entries),
                        id: e.saved.id.clone(),
                        install: e.saved.install.clone(),
                    }) as Arc<dyn Tool>
                })
                .collect();
            Ok(crate::dashboard::ConnectedServer {
                name: e.saved.name.clone(),
                registry: e.saved.source.clone(),
                install: e.saved.install.clone(),
                enabled: e.saved.enabled,
                connected: e.state == State::Connected,
                trusted: e.saved.trusted,
                tools,
            })
        })
    }

    fn live(&self, id: &str) -> Result<Arc<Server>, String> {
        (lock(&self.entries).iter().find(|e| e.saved.id == id))
            .map(|e| e.live.clone())
            .ok_or_else(|| unknown(id))
    }

    /// Shows `state` on `live`'s card, unless `live` was removed meanwhile.
    fn set_state(&self, id: &str, live: &Arc<Server>, state: State) {
        if let Some(e) = (lock(&self.entries).iter_mut()).find(|e| Arc::ptr_eq(&e.live, live)) {
            e.state = state;
        }
        (self.emit)(Event::Mcp(McpChanged { id: id.into() }));
    }

    /// Connects on a thread of its own: a program may take a while to start (uvx downloads it
    /// the first time), and the UI waits on nothing.
    fn connect_later(&self, id: &str) {
        let Ok(live) = self.live(id) else { return };
        self.set_state(id, &live, State::Connecting);
        let (entries, emit, version, id) = (
            self.entries.clone(),
            self.emit.clone(),
            self.version.clone(),
            id.to_owned(),
        );
        std::thread::spawn(move || {
            let got = live.connect();
            let mut list = lock(&entries);
            match list.iter_mut().find(|e| Arc::ptr_eq(&e.live, &live)) {
                // Turned off or removed while it connected: the connection goes.
                Some(e) if !e.saved.enabled => {
                    e.state = State::Off;
                    drop(list);
                    live.close();
                }
                Some(e) => {
                    e.state = match got {
                        Ok(_) => State::Connected,
                        Err(err @ McpError::NeedsAuth { .. }) => State::NeedsAuth(err.to_string()),
                        Err(err) => State::Error(err.to_string()),
                    };
                    drop(list);
                }
                None => {
                    drop(list);
                    live.close();
                }
            }
            version.fetch_add(1, Ordering::Relaxed);
            emit(Event::Mcp(McpChanged { id }));
        });
    }

    /// Writes mcp.json: `entries`, then the servers another copy of Larch on this folder added
    /// since, which this one lists at its next start.
    // ponytail: a server the other copy removed comes back with this one's next save; one list
    // shared by every copy needs the file watched, for the day two at once is a common setup.
    fn save(&self, entries: &mut [Entry]) -> Result<(), String> {
        let _turn = hold(&self.file);
        let mut listed = lock(&self.listed);
        listed.extend(entries.iter().map(|e| e.saved.install.clone()));
        let on_disk: Vec<McpServer> = (fs::read(&self.file).ok())
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        let others = (on_disk.iter()).filter(|s| {
            !s.install.is_empty()
                && !listed.contains(&s.install)
                && entries.iter().all(|e| e.saved.id != s.id)
        });
        let saved: Vec<&McpServer> = entries.iter().map(|e| &e.saved).chain(others).collect();
        let json = serde_json::to_vec_pretty(&saved).map_err(|e| e.to_string())?;
        write_private(&self.file, &json)?;
        entries.iter_mut().for_each(|e| e.persisted = true);
        Ok(())
    }
}

/// Runs a finished sign-in's `commit` only while `attempt` is still the entry's, checked and
/// committed under the lock a cancel, removal or turn-off takes to move the attempt: one that came
/// after the sign-in's last check would otherwise still keep its grant.
fn commit_sign_in(
    entries: &Mutex<Vec<Entry>>,
    id: &str,
    attempt: u64,
    commit: impl FnOnce(),
) -> bool {
    let held = lock(entries);
    let ours = (held.iter()).any(|e| e.saved.id == id && e.attempt == attempt);
    if ours {
        commit();
    }
    ours
}

/// The scopes of `new`, then those of `had` it does not name.
fn with_scopes(new: &str, had: &str) -> String {
    let mut all: Vec<&str> = new.split_whitespace().collect();
    for s in had.split_whitespace() {
        if !all.contains(&s) {
            all.push(s);
        }
    }
    all.join(" ")
}

/// A page of the MCP Registry's servers matching `query`: the latest version of each.
pub fn search(query: &str, cursor: Option<&str>) -> Result<McpSearch, String> {
    let mut req = ureq::get(REGISTRY)
        .timeout(Duration::from_secs(20))
        .query("limit", "30");
    if !query.trim().is_empty() {
        req = req.query("search", query.trim());
    }
    if let Some(c) = cursor {
        req = req.query("cursor", c);
    }
    let text = (req.call())
        .map_err(|e| format!("the MCP Registry did not answer: {e}"))?
        .into_string()
        .map_err(|e| format!("the MCP Registry's answer could not be read: {e}"))?;
    let body: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| format!("the MCP Registry's answer is not JSON: {e}"))?;
    let servers = (body["servers"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter())
    .filter(|e| {
        let latest = &e["_meta"]["io.modelcontextprotocol.registry/official"]["isLatest"];
        latest.is_null() || *latest == serde_json::Value::Bool(true)
    })
    .collect();
    Ok(McpSearch {
        servers,
        next_cursor: body["metadata"]["nextCursor"].as_str().map(str::to_owned),
    })
}

fn unknown(id: &str) -> String {
    format!("no MCP server named '{id}' is installed")
}

/// Refuses a server the hub could not run: an id the tools cannot be named after, an empty
/// command, a URL that is not http(s).
fn check(s: &McpServer) -> Result<(), String> {
    let id_ok = !s.id.is_empty()
        && s.id.len() <= 32
        && (s.id.chars()).all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-');
    if !id_ok {
        return Err(format!("'{}' is not a server id: use a-z, 0-9 and -", s.id));
    }
    match &s.transport {
        Transport::Stdio { command, .. } if command.trim().is_empty() => {
            Err("the server has no command to start it".into())
        }
        Transport::Http { url, .. }
            if !(url.starts_with("https://") || url.starts_with("http://")) =>
        {
            Err(format!("'{url}' is not an http(s) URL"))
        }
        _ => Ok(()),
    }
}

fn info(server: &str, t: &RemoteTool) -> McpToolInfo {
    McpToolInfo {
        name: t.name.clone(),
        description: t.description.clone(),
        read_only: t.read_only,
        left_out: larch_agent::left_out(&client::spec(server, t)).map(|why| why.to_string()),
    }
}

/// `url` with its user, password and the values of its query masked: some servers take their key
/// there. One in the path cannot be told from a name, and shows.
fn masked_url(url: &str) -> String {
    let Ok(mut shown) = url::Url::parse(url) else {
        return url.to_owned();
    };
    let user = !shown.username().is_empty() || shown.password().is_some();
    if !user && shown.query().is_none() {
        return url.to_owned();
    }
    let query: Vec<String> = (shown.query_pairs())
        .map(|(k, _)| format!("{k}={MASK}"))
        .collect();
    shown.set_query(None);
    shown.set_fragment(None);
    // Refused only for a URL with no host, which has no user either.
    let _ = shown.set_username("");
    let _ = shown.set_password(None);
    match query.is_empty() {
        true => shown.into(),
        false => format!("{shown}?{}", query.join("&")),
    }
}

fn status(e: &Entry) -> McpServerStatus {
    let mut transport = e.saved.transport.clone();
    match &mut transport {
        Transport::Stdio {
            env,
            args,
            secret_args,
            ..
        } => {
            env.values_mut().for_each(|v| *v = MASK.into());
            for &at in secret_args.iter() {
                if let Some(a) = args.get_mut(at) {
                    *a = MASK.into();
                }
            }
        }
        Transport::Http { headers, url } => {
            headers.values_mut().for_each(|v| *v = MASK.into());
            *url = masked_url(url);
        }
    }
    let (state, error) = match &e.state {
        _ if !e.saved.enabled => ("off", None),
        State::Off => ("off", None),
        State::Connecting => ("connecting", None),
        State::Connected => ("connected", None),
        State::NeedsAuth(m) => ("needs-sign-in", Some(m.clone())),
        State::Error(m) => ("error", Some(m.clone())),
    };
    let (signed_in, can_sign_in) = match (&e.saved.transport, e.live.auth()) {
        (Transport::Http { url, .. }, Some(a)) => (a.signed_in_for(url), true),
        _ => (false, false),
    };
    McpServerStatus {
        id: e.saved.id.clone(),
        name: e.saved.name.clone(),
        source: e.saved.source.clone(),
        transport,
        enabled: e.saved.enabled,
        trusted: e.saved.trusted,
        status: state.into(),
        tools: match state {
            "connected" => (e.live.tools().iter())
                .map(|t| info(&e.saved.id, t))
                .collect(),
            _ => Vec::new(),
        },
        error,
        signed_in,
        can_sign_in,
        signing: e.paste.is_some(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    /// A fresh folder under the system's temp folder, as the crate's other tests make them.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("larch-mcp-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn hub(dir: &Path) -> (Hub, Arc<Mutex<Vec<String>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s = seen.clone();
        let emit: Emit = Arc::new(move |e: Event| s.lock().unwrap().push(e.name()));
        (Hub::load(dir, emit), seen)
    }

    fn stdio(id: &str, command: &str, enabled: bool) -> McpServer {
        McpServer {
            id: id.into(),
            name: id.into(),
            source: "custom".into(),
            transport: Transport::Stdio {
                command: command.into(),
                args: vec![],
                env: BTreeMap::from([("API_KEY".to_string(), "secret".to_string())]),
                secret_args: Vec::new(),
            },
            enabled,
            trusted: false,
            install: String::new(),
        }
    }

    #[test]
    fn an_unreadable_mcp_json_is_kept_aside_not_saved_over() {
        let dir = scratch("unreadable");
        let theirs = r#"[{"id":"a","transport":{"type":"sse"}}]"#;
        fs::write(dir.join("mcp.json"), theirs).unwrap();
        let (h, _) = hub(&dir);
        h.add(stdio("b", "x", false)).unwrap();
        assert_eq!(
            fs::read_to_string(dir.join("mcp.json.bad")).unwrap(),
            theirs
        );
    }

    #[test]
    fn a_switch_that_could_not_be_saved_does_not_move() {
        let dir = scratch("unsaved");
        let (h, _) = hub(&dir);
        h.add(stdio("a", "/nonexistent/server", true)).unwrap();
        fs::remove_file(dir.join("mcp.json")).unwrap();
        fs::create_dir(dir.join("mcp.json")).unwrap();
        assert!(h.set_enabled("a", false).is_err());
        assert!(h.list()[0].enabled);
        assert!(h.remove("a").is_err());
        assert_eq!(h.list().len(), 1);
    }

    #[test]
    fn servers_persist_masked_and_owner_only() {
        let dir = scratch("persist");
        let (h, _) = hub(&dir);
        h.add(stdio("notes", "/nonexistent/server", false)).unwrap();
        assert!(
            h.add(stdio("notes", "x", false))
                .unwrap_err()
                .contains("installed already")
        );
        assert!(
            h.add(stdio("Bad Id", "x", false))
                .unwrap_err()
                .contains("not a server id")
        );
        let listed = h.list();
        assert_eq!(listed[0].status, "off");
        assert!(!listed[0].can_sign_in);
        match &listed[0].transport {
            Transport::Stdio { env, .. } => assert_eq!(env["API_KEY"], MASK),
            t => panic!("{t:?}"),
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(dir.join("mcp.json"))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        let (again, _) = hub(&dir);
        assert_eq!(again.list().len(), 1);
        assert!(
            fs::read_to_string(dir.join("mcp.json"))
                .unwrap()
                .contains("secret")
        );
        again.remove("notes").unwrap();
        assert!(again.list().is_empty());
        assert!(again.remove("notes").unwrap_err().contains("no MCP server"));
    }

    /// A stdio server with one read-only tool, `search`, answering "found".
    fn notes_server(dir: &Path) -> McpServer {
        let script = dir.join("notes.py");
        fs::write(
            &script,
            r#"import json, sys
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m:
        continue
    r = {}
    if m["method"] == "initialize":
        r = {"protocolVersion": m["params"]["protocolVersion"], "capabilities": {"tools": {}}, "serverInfo": {"name": "notes", "version": "1"}}
    elif m["method"] == "tools/list":
        r = {"tools": [{"name": "search", "description": "Search the notes.", "inputSchema": {"type": "object", "properties": {}}, "annotations": {"readOnlyHint": True, "openWorldHint": False}}]}
    elif m["method"] == "tools/call":
        r = {"content": [{"type": "text", "text": "found"}]}
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": r}), flush=True)
"#,
        )
        .unwrap();
        // Windows' Python has no python3 outside the Store's aliases.
        let python = if cfg!(windows) { "python" } else { "python3" };
        let mut s = stdio("notes", python, true);
        if let Transport::Stdio { args, .. } = &mut s.transport {
            args.push(script.display().to_string());
        }
        s
    }

    fn connected(h: &Hub, id: &str) {
        for _ in 0..500 {
            if h.list()
                .iter()
                .any(|s| s.id == id && s.status == "connected")
            {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        panic!("{:?}", h.list());
    }

    /// A dashboard source sees a server's state and its tools, which run only while it stays on
    /// and trusted.
    #[test]
    fn the_dashboard_sees_a_servers_state_and_calls_it_only_while_trusted() {
        let dir = scratch("dashboard");
        let (h, _) = hub(&dir);
        h.add(notes_server(&dir)).unwrap();
        connected(&h, "notes");
        let servers = h.dashboard_servers();
        let Err(e) = servers("other") else {
            panic!("no server has the id other")
        };
        assert!(e.contains("no MCP server"), "{e}");
        let s = servers("notes").unwrap();
        assert!(s.enabled && s.connected && !s.trusted);
        assert_eq!((&*s.name, &*s.registry), ("notes", "custom"));
        let saved = fs::read_to_string(dir.join("mcp.json")).unwrap();
        assert!(
            !s.install.is_empty() && saved.contains(&s.install),
            "{saved}"
        );
        let [tool] = &s.tools[..] else {
            panic!("{} tools", s.tools.len())
        };
        assert_eq!(tool.spec().name, "notes__search");
        assert_eq!(tool.spec().permission, larch_agent::tool::Permission::Read);
        let ctx = ToolCtx {
            allowed: Vec::new(),
            data_dir: dir.clone(),
            source: String::new(),
        };
        let args = serde_json::json!({});
        assert!(
            tool.call(&args, &ctx)
                .unwrap_err()
                .to_string()
                .contains("no longer trusted")
        );
        h.set_trusted("notes", true).unwrap();
        assert!(servers("notes").unwrap().trusted);
        assert_eq!(tool.call(&args, &ctx).unwrap(), "found");
        h.set_trusted("notes", false).unwrap();
        assert!(tool.call(&args, &ctx).is_err());
        h.set_enabled("notes", false).unwrap();
        let s = servers("notes").unwrap();
        assert!(!s.enabled && !s.connected);
    }

    /// A workflow is granted a server only while it is on and trusted, under that install's own
    /// identity; its steps call the server's read tools only while it stays on and trusted.
    #[test]
    fn a_workflow_reaches_a_server_only_while_it_is_on_and_trusted() {
        let dir = scratch("grants");
        let (h, _) = hub(&dir);
        let mut asked_trust = notes_server(&dir);
        // A caller cannot install a server trusted: only `set_trusted` trusts.
        asked_trust.trusted = true;
        h.add(asked_trust).unwrap();
        h.add(stdio("mail", "/nonexistent/server", false)).unwrap();
        connected(&h, "notes");
        assert!(h.list().iter().all(|s| !s.trusted));
        assert!(h.grants().is_empty());
        assert!((h.step_tools())().is_empty());

        h.set_trusted("notes", true).unwrap();
        let [grant] = &h.grants()[..] else {
            panic!("{:?}", h.grants())
        };
        assert!(grant.starts_with("mcp.notes."), "{grant}");
        let tools = (h.step_tools())();
        let [step] = &tools[..] else {
            panic!("{} tools", tools.len())
        };
        assert_eq!(&step.capability, grant);
        let ctx = ToolCtx {
            allowed: Vec::new(),
            data_dir: dir.clone(),
            source: "workflow".into(),
        };
        assert!(
            step.tool
                .call(&serde_json::json!({}), &ctx)
                .unwrap()
                .contains("found")
        );

        // Untrusted, a step that holds the tool can no longer call it, and the next gets none.
        h.set_trusted("notes", false).unwrap();
        assert!(step.tool.call(&serde_json::json!({}), &ctx).is_err());
        assert!((h.step_tools())().is_empty());
        h.set_trusted("notes", true).unwrap();
        h.set_enabled("notes", false).unwrap();
        assert!((h.step_tools())().is_empty() && h.grants().is_empty());

        // Trust is saved with the server, and the install keeps its identity.
        drop(h);
        let (h, _) = hub(&dir);
        assert!(h.list().iter().find(|s| s.id == "notes").unwrap().trusted);
        h.set_enabled("notes", true).unwrap();
        assert_eq!(h.grants(), std::slice::from_ref(grant));

        // Removed and installed again under the same id, it is another install: an earlier
        // workflow's grant does not reach it.
        h.remove("notes").unwrap();
        h.add(notes_server(&dir)).unwrap();
        h.set_trusted("notes", true).unwrap();
        let again = h.grants();
        assert!(again.len() == 1 && &again[0] != grant, "{again:?}");
    }

    /// A step tool runs as the server's tool itself, its argument fixes (`prepare`) included:
    /// the step's effect prepares through the wrapper.
    #[test]
    fn a_trusted_tool_prepares_arguments_as_its_tool_does() {
        struct Fixes;
        impl Tool for Fixes {
            fn spec(&self) -> ToolSpec {
                unreachable!("only prepare is asked")
            }
            fn call(&self, _: &serde_json::Value, _: &ToolCtx) -> Result<String, ToolError> {
                unreachable!("only prepare is asked")
            }
            fn prepare(
                &self,
                _: &serde_json::Value,
                _: &ToolCtx,
            ) -> Result<serde_json::Value, ToolError> {
                Ok(serde_json::json!({"repo": "owner/repo"}))
            }
        }
        let trusted = Trusted {
            tool: Box::new(Fixes),
            entries: std::sync::Weak::new(),
            id: "notes".into(),
            install: "one".into(),
        };
        let ctx = ToolCtx {
            allowed: Vec::new(),
            data_dir: scratch("prepare"),
            source: "workflow".into(),
        };
        let args = serde_json::json!({"repo": "repo"});
        assert_eq!(
            trusted.prepare(&args, &ctx).unwrap(),
            Fixes.prepare(&args, &ctx).unwrap()
        );
    }

    /// Old saves named at one load get installs of their own, and two servers saved under one
    /// install are still told apart: untrusting one stops its step's tool, not the other's.
    #[test]
    fn servers_saved_under_one_install_are_told_apart() {
        let dir = scratch("one-install");
        let mut notes = notes_server(&dir);
        notes.trusted = true;
        notes.install = "same".into();
        let other = McpServer {
            id: "other".into(),
            ..notes.clone()
        };
        let old = [
            stdio("old-a", "/nonexistent/server", false),
            stdio("old-b", "/nonexistent/server", false),
        ];
        let saved = [notes, other, old[0].clone(), old[1].clone()];
        fs::write(dir.join("mcp.json"), serde_json::to_vec(&saved).unwrap()).unwrap();
        let (h, _) = hub(&dir);
        let installs: Vec<String> = (lock(&h.entries).iter())
            .map(|e| e.saved.install.clone())
            .collect();
        assert!(
            !installs[2].is_empty() && installs[2] != installs[3],
            "{installs:?}"
        );
        connected(&h, "notes");
        connected(&h, "other");
        let tools = (h.step_tools())();
        let held = |id: &str| {
            let at = (tools.iter()).position(|t| t.capability == format!("mcp.{id}.same"));
            tools[at.unwrap_or_else(|| panic!("no {id} tool"))]
                .tool
                .clone()
        };
        let (notes, other) = (held("notes"), held("other"));
        let ctx = ToolCtx {
            allowed: Vec::new(),
            data_dir: dir.clone(),
            source: "workflow".into(),
        };
        h.set_trusted("notes", false).unwrap();
        assert!(notes.call(&serde_json::json!({}), &ctx).is_err());
        assert!(
            (other.call(&serde_json::json!({}), &ctx).unwrap()).contains("found"),
            "the other server stays trusted"
        );
    }

    /// An install named at load whose save failed gets no grant: the next start names it again,
    /// so a grant for this one would reach nothing. Once a save lands, it does.
    #[test]
    fn an_install_that_could_not_be_saved_gets_no_grant() {
        let dir = scratch("unsaved-install");
        let mut mail = stdio("mail", "/nonexistent/server", true);
        mail.trusted = true;
        fs::write(dir.join("mcp.json"), serde_json::to_vec(&[mail]).unwrap()).unwrap();
        // mcp.json cannot be replaced: a folder stands where its temporary file goes.
        fs::create_dir(dir.join("mcp.json.tmp")).unwrap();
        let (h, _) = hub(&dir);
        assert!(h.grants().is_empty(), "{:?}", h.grants());
        fs::remove_dir(dir.join("mcp.json.tmp")).unwrap();
        h.set_trusted("mail", true).unwrap();
        assert_eq!(h.grants().len(), 1);
    }

    #[test]
    fn a_server_that_cannot_start_shows_its_error_and_gives_no_tools() {
        let dir = scratch("broken");
        let (h, seen) = hub(&dir);
        h.add(stdio("broken", "/nonexistent/server", false))
            .unwrap();
        let v0 = h.version();
        h.set_enabled("broken", true).unwrap();
        for _ in 0..100 {
            if h.list()[0].status == "error" {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let s = &h.list()[0];
        assert_eq!(s.status, "error");
        assert!(s.error.as_deref().unwrap().contains("would not start"));
        assert!(h.chat_tools().is_empty());
        assert!(h.test("broken").is_err());
        assert!(h.version() > v0);
        assert!(seen.lock().unwrap().iter().all(|n| n == "mcp:status"));
        assert!(h.sign_in("broken").unwrap_err().contains("only a remote"));
        h.set_enabled("broken", false).unwrap();
        assert_eq!(h.list()[0].status, "off");
    }

    /// A pasted text that is no address is refused before it reaches a sign-in, which it ended; a
    /// card says whether a sign-in waits, so its panel closes once none does.
    #[test]
    fn a_paste_that_is_no_address_is_refused_and_no_sign_in_waits() {
        let dir = scratch("paste");
        let (h, _) = hub(&dir);
        h.add(remote("notes")).unwrap();
        assert!(!h.list()[0].signing);
        let e = h
            .sign_in_finish("notes", "app.example/cb?code=1")
            .unwrap_err();
        assert!(e.contains("copy all of it"), "{e}");
        let e = h
            .sign_in_finish("notes", "https://app.example/cb?code=1")
            .unwrap_err();
        assert!(e.contains("press Sign in first"), "{e}");
    }

    #[test]
    fn a_server_with_its_own_authorization_header_never_signs_in() {
        let dir = scratch("ownauth");
        let (h, _) = hub(&dir);
        let s = McpServer {
            id: "keyed".into(),
            name: "keyed".into(),
            source: "custom".into(),
            transport: Transport::Http {
                url: "http://127.0.0.1:9/mcp".into(),
                headers: BTreeMap::from([("authorization".to_string(), "Bearer mine".to_string())]),
            },
            enabled: false,
            trusted: false,
            install: String::new(),
        };
        h.add(s).unwrap();
        assert!(!h.list()[0].can_sign_in);
        assert!(
            h.sign_in("keyed")
                .unwrap_err()
                .contains("Authorization header")
        );
    }

    fn remote(id: &str) -> McpServer {
        McpServer {
            id: id.into(),
            name: id.into(),
            source: "custom".into(),
            transport: Transport::Http {
                url: "http://127.0.0.1:9/mcp".into(),
                headers: BTreeMap::new(),
            },
            enabled: false,
            trusted: false,
            install: String::new(),
        }
    }

    fn signed_in(h: &Hub, id: &str) {
        let grant = Grant {
            client: Registered {
                client_id: "c".into(),
                client_secret: None,
                auth_method: "none".into(),
                redirect_uri: "http://127.0.0.1:1/cb".into(),
            },
            token_endpoint: "http://127.0.0.1:9/token".into(),
            resource: "http://127.0.0.1:9/mcp".into(),
            access_token: "AT".into(),
            refresh_token: None,
            expires_at: None,
            scope: None,
            endpoint: None,
        };
        lock(&h.auth_file.1).grants.insert(id.into(), grant);
    }

    /// A sign-out whose saved sign-in cannot be deleted says so, instead of returning as if done:
    /// the next start would read it back.
    #[test]
    fn a_sign_out_that_cannot_delete_the_saved_sign_in_says_so() {
        let dir = scratch("signout-fail");
        let (h, _) = hub(&dir);
        signed_in(&h, "svc");
        h.add(remote("svc")).unwrap();
        // mcp-auth.json cannot be replaced: a folder stands in its place.
        let _ = fs::remove_file(dir.join("mcp-auth.json"));
        fs::create_dir_all(dir.join("mcp-auth.json")).unwrap();
        let e = h.sign_out("svc").unwrap_err();
        assert!(e.contains("could not be deleted"), "{e}");
        // Gone for this session all the same.
        let live = h.live("svc").unwrap();
        assert!(!live.auth().unwrap().signed_in_for("http://127.0.0.1:9/mcp"));
        // Removing it says so too.
        assert!(
            h.remove("svc")
                .unwrap_err()
                .contains("could not be deleted")
        );
    }

    /// The hub's servers do not keep the hub's entries alive: dropping the hub drops them, so each
    /// connection's teardown runs (its program stops).
    #[test]
    fn dropping_the_hub_drops_its_servers() {
        let dir = scratch("drop");
        let (h, _) = hub(&dir);
        h.add(remote("svc")).unwrap();
        h.add(stdio("local", "true", false)).unwrap();
        let weak: Vec<_> = lock(&h.entries)
            .iter()
            .map(|e| Arc::downgrade(&e.live))
            .collect();
        drop(h);
        assert!(weak.iter().all(|w| w.upgrade().is_none()));
    }

    /// A call refused for a scope the token lacks (403 insufficient_scope) keeps that scope for
    /// the next sign-in, which asks for it.
    #[test]
    fn a_403_for_a_missing_scope_is_asked_for_at_the_next_sign_in() {
        let dir = scratch("stepup");
        let (h, _) = hub(&dir);
        h.add(remote("svc")).unwrap();
        needs_auth(
            &h.entries,
            "svc",
            &McpError::NeedsAuth {
                challenge: oauth::Challenge {
                    scope: Some("mcp admin".into()),
                    ..oauth::Challenge::default()
                },
                scope_short: true,
            },
        );
        assert_eq!(lock(&h.entries)[0].step_up.as_deref(), Some("mcp admin"));
    }

    /// A secret package argument is masked in the server's status, as env values are.
    #[test]
    fn a_secret_argument_is_masked_in_the_status() {
        let dir = scratch("secret-arg");
        let (h, _) = hub(&dir);
        let mut s = stdio("keyed", "npx", false);
        if let Transport::Stdio {
            args, secret_args, ..
        } = &mut s.transport
        {
            *args = vec!["pkg".into(), "--api-key".into(), "sk-synthetic".into()];
            *secret_args = vec![2];
        }
        h.add(s).unwrap();
        let Transport::Stdio { args, .. } = &h.list()[0].transport else {
            panic!("stdio");
        };
        assert_eq!(args, &["pkg", "--api-key", MASK]);
    }

    #[test]
    fn a_cancelled_sign_in_never_commits_after_the_cancel_returns() {
        let dir = scratch("cancel-commit");
        let (h, _) = hub(&dir);
        h.add(remote("r")).unwrap();
        let attempt = |h: &Hub| {
            let entries = lock(&h.entries);
            entries.iter().find(|e| e.saved.id == "r").unwrap().attempt
        };
        // Cancelled after the sign-in's last check of its attempt: the grant is never set.
        let began = attempt(&h);
        h.cancel_sign_in("r").unwrap();
        assert!(!commit_sign_in(&h.entries, "r", began, || unreachable!()));
        // A cancel while the grant commits waits for it: nothing commits after it returns.
        let began = attempt(&h);
        let (inside, committing) = mpsc::channel();
        let (go, wait) = mpsc::channel::<()>();
        let entries = &h.entries;
        std::thread::scope(|s| {
            let commit = s.spawn(move || {
                commit_sign_in(entries, "r", began, || {
                    inside.send(()).unwrap();
                    wait.recv().unwrap();
                })
            });
            committing.recv().unwrap();
            let cancel = s.spawn(|| h.cancel_sign_in("r"));
            std::thread::sleep(Duration::from_millis(100));
            let waited = !cancel.is_finished();
            // The commit ends before anything is asserted, so a failure fails rather than hangs.
            go.send(()).unwrap();
            assert!(commit.join().unwrap());
            cancel.join().unwrap().unwrap();
            assert!(waited, "the cancel waits for the commit under way");
        });
        assert!(!commit_sign_in(&h.entries, "r", began, || unreachable!()));
    }

    #[test]
    fn asking_for_one_more_scope_keeps_those_given() {
        assert_eq!(with_scopes("write", "read list"), "write read list");
        assert_eq!(with_scopes("read write", " read"), "read write");
        assert_eq!(with_scopes("write", ""), "write");
    }

    /// Waits for `done`, at most `secs` seconds; whether it came.
    fn within(secs: u64, done: impl Fn() -> bool) -> bool {
        let end = std::time::Instant::now() + Duration::from_secs(secs);
        while !done() {
            if std::time::Instant::now() > end {
                return false;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        true
    }

    /// A server that never answers its start, for `secs` seconds.
    fn silent(id: &str, secs: u32) -> McpServer {
        let mut s = stdio(id, "python3", true);
        if let Transport::Stdio { args, .. } = &mut s.transport {
            *args = vec!["-c".into(), format!("import time; time.sleep({secs})")];
        }
        s
    }

    /// A remote server and its sign-in service on 127.0.0.1. Registering takes `slow`, and while
    /// `down` is set every page is missing.
    struct Service {
        base: String,
        down: Arc<AtomicBool>,
    }

    impl Service {
        fn start(slow: Duration) -> Service {
            use std::io::{BufRead, BufReader, Read};
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let service = Service {
                base: base.clone(),
                down: Arc::default(),
            };
            let down = service.down.clone();
            std::thread::spawn(move || {
                for mut s in listener.incoming().flatten() {
                    let mut r = BufReader::new(s.try_clone().unwrap());
                    let mut first = String::new();
                    let _ = r.read_line(&mut first);
                    let mut len = 0;
                    loop {
                        let mut line = String::new();
                        if r.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                            break;
                        }
                        let line = line.to_ascii_lowercase();
                        if let Some(v) = line.strip_prefix("content-length:") {
                            len = v.trim().parse().unwrap();
                        }
                    }
                    let _ = r.read_exact(&mut vec![0; len]);
                    let path = first.split_whitespace().nth(1).unwrap_or_default();
                    let (status, body) = match path {
                        _ if down.load(Ordering::Relaxed) => ("404 Not Found", "{}".into()),
                        "/.well-known/oauth-protected-resource/mcp" => (
                            "200 OK",
                            format!(r#"{{"resource":"{base}/mcp","authorization_servers":["{base}"]}}"#),
                        ),
                        "/.well-known/oauth-authorization-server" => (
                            "200 OK",
                            format!(
                                r#"{{"issuer":"{base}","authorization_endpoint":"{base}/authorize","token_endpoint":"{base}/token","registration_endpoint":"{base}/register","code_challenge_methods_supported":["S256"]}}"#
                            ),
                        ),
                        "/register" => {
                            std::thread::sleep(slow);
                            ("201 Created", r#"{"client_id":"new-client"}"#.into())
                        }
                        "/token" => (
                            "200 OK",
                            r#"{"access_token":"AT-new","refresh_token":"RT-new","token_type":"Bearer","expires_in":3600}"#
                                .into(),
                        ),
                        _ => ("401 Unauthorized", "{}".into()),
                    };
                    let _ = write!(
                        s,
                        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                }
            });
            service
        }

        /// The service's server as the user installs it.
        fn server(&self, id: &str, enabled: bool) -> McpServer {
            let mut s = remote(id);
            s.enabled = enabled;
            s.transport = Transport::Http {
                url: format!("{}/mcp", self.base),
                headers: BTreeMap::new(),
            };
            s
        }

        fn client(&self, id: &str, redirect_uri: String) -> Registered {
            Registered {
                client_id: id.into(),
                client_secret: None,
                auth_method: "none".into(),
                redirect_uri,
            }
        }
    }

    /// The page's `redirect_uri` with a code, as the browser calls it once the user agrees.
    fn agree(page: &str) {
        let page = url::Url::parse(page).unwrap();
        let q: BTreeMap<String, String> = page.query_pairs().into_owned().collect();
        let back = format!("{}?code=c&state={}", q["redirect_uri"], q["state"]);
        ureq::get(&back).call().unwrap();
    }

    /// What a removed server's connection brings late is not shown on the one added again under
    /// its id.
    #[test]
    fn a_removed_servers_late_result_leaves_its_replacement_alone() {
        let dir = scratch("late-result");
        let (h, _) = hub(&dir);
        h.add(silent("notes", 2)).unwrap();
        std::thread::sleep(Duration::from_millis(200));
        std::thread::scope(|s| {
            s.spawn(|| h.remove("notes"));
            assert!(within(5, || h.list().is_empty()));
            h.add(notes_server(&dir)).unwrap();
            connected(&h, "notes");
        });
        // The first one's end is in by now, or comes within the moment.
        std::thread::sleep(Duration::from_millis(500));
        let s = &h.list()[0];
        assert_eq!((&*s.status, s.error.as_deref()), ("connected", None));
        assert_eq!(h.chat_tools().len(), 1);
    }

    /// Removing a server forgets its sign-in before the id is free: one added again under it
    /// neither takes that sign-in nor loses its own to a late delete.
    #[test]
    fn a_slow_removal_keeps_its_replacements_sign_in() {
        // Accepts, and says nothing for 2 s: the removal's close waits for it.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for c in listener.incoming() {
                std::thread::spawn(move || {
                    let _open = c;
                    std::thread::sleep(Duration::from_secs(2));
                });
            }
        });
        let dir = scratch("slow-removal");
        let (h, _) = hub(&dir);
        let mut s = remote("svc");
        s.enabled = true;
        s.transport = Transport::Http {
            url: format!("http://{addr}/mcp"),
            headers: BTreeMap::new(),
        };
        h.add(s).unwrap();
        std::thread::sleep(Duration::from_millis(200));
        let saved = || fs::read_to_string(dir.join("mcp-auth.json")).unwrap_or_default();
        std::thread::scope(|sc| {
            sc.spawn(|| h.remove("svc"));
            assert!(within(5, || h.list().is_empty()));
            h.add(remote("svc")).unwrap();
            let grant = Grant {
                client: Service {
                    base: String::new(),
                    down: Arc::default(),
                }
                .client("c", String::new()),
                token_endpoint: "https://as.example/token".into(),
                resource: "https://svc.example/mcp".into(),
                endpoint: None,
                access_token: "AT".into(),
                refresh_token: None,
                expires_at: None,
                scope: None,
            };
            let live = h.live("svc").unwrap();
            live.auth().unwrap().set(Some(grant)).unwrap();
            assert!(saved().contains("\"AT\""));
        });
        assert!(saved().contains("\"AT\""), "its sign-in is gone");
    }

    /// Stop reaches a call through the trust check: the Dashboard's Stop and a step's.
    #[test]
    fn a_stop_reaches_a_trusted_servers_call() {
        let dir = scratch("trusted-stop");
        let s = notes_server(&dir);
        let script = dir.join("notes.py");
        let code = fs::read_to_string(&script).unwrap();
        let slow = code.replace(
            "        r = {\"content\"",
            "        import time; time.sleep(5)\n        r = {\"content\"",
        );
        assert_ne!(code, slow);
        fs::write(&script, slow).unwrap();
        let (h, _) = hub(&dir);
        h.add(s).unwrap();
        connected(&h, "notes");
        h.set_trusted("notes", true).unwrap();
        let tool = (h.dashboard_servers())("notes").unwrap().tools[0].clone();
        let ctx = ToolCtx {
            allowed: Vec::new(),
            data_dir: dir.clone(),
            source: String::new(),
        };
        let stop = AtomicBool::new(false);
        let began = std::time::Instant::now();
        std::thread::scope(|sc| {
            sc.spawn(|| {
                std::thread::sleep(Duration::from_millis(200));
                stop.store(true, Ordering::Relaxed);
            });
            assert!(
                tool.call_or_stop(&serde_json::json!({}), &ctx, &stop)
                    .is_err()
            );
        });
        assert!(
            began.elapsed() < Duration::from_secs(3),
            "{:?}",
            began.elapsed()
        );
    }

    /// A sign-in stopped while it still asks the service for its page waits for no browser: the
    /// card does not say one does.
    #[test]
    fn a_sign_in_stopped_as_it_starts_does_not_wait() {
        let service = Service::start(Duration::from_millis(600));
        let dir = scratch("stopped-sign-in");
        let (h, _) = hub(&dir);
        h.add(service.server("svc", true)).unwrap();
        let got = std::thread::scope(|sc| {
            let signing = sc.spawn(|| h.sign_in("svc"));
            std::thread::sleep(Duration::from_millis(300));
            h.set_enabled("svc", false).unwrap();
            signing.join().unwrap()
        });
        assert!(got.is_err(), "{got:?}");
        let s = &h.list()[0];
        assert!(!s.signing && s.status == "off", "{s:?}");
    }

    /// A second Sign in ends the first one's wait, also when the second cannot start.
    #[test]
    fn a_second_sign_in_that_fails_leaves_none_waiting() {
        let service = Service::start(Duration::ZERO);
        let dir = scratch("second-sign-in");
        let (h, _) = hub(&dir);
        h.add(service.server("svc", false)).unwrap();
        h.sign_in("svc").unwrap();
        assert!(h.list()[0].signing);
        service.down.store(true, Ordering::Relaxed);
        assert!(h.sign_in("svc").is_err());
        assert!(!h.list()[0].signing);
    }

    /// The old token's refresh while the browser is open does not drop the sign-in under way,
    /// which the browser has told the user is done.
    #[test]
    fn a_refresh_during_a_sign_in_does_not_drop_it() {
        let service = Service::start(Duration::ZERO);
        let dir = scratch("refresh-sign-in");
        let (h, _) = hub(&dir);
        let old = Grant {
            client: service.client("c", "http://127.0.0.1:1/callback".into()),
            token_endpoint: format!("{}/token", service.base),
            resource: format!("{}/mcp", service.base),
            endpoint: None,
            access_token: "AT-old".into(),
            refresh_token: Some("RT-old".into()),
            expires_at: None,
            scope: Some("read".into()),
        };
        lock(&h.auth_file.1).grants.insert("svc".into(), old);
        h.add(service.server("svc", false)).unwrap();
        lock(&h.entries)[0].step_up = Some("write".into());
        let page = h.sign_in("svc").unwrap().url;
        // The scope a call was short of is asked for with those the old sign-in has.
        assert!(page.contains("scope=write+read"), "{page}");
        let auth = h.live("svc").unwrap().auth().unwrap().clone();
        auth.refresh_after("AT-old").unwrap();
        agree(&page);
        assert!(within(10, || !h.list()[0].signing), "{:?}", h.list()[0]);
        let saved = fs::read_to_string(dir.join("mcp-auth.json")).unwrap();
        assert!(
            saved.contains("write read"),
            "the new sign-in is kept: {saved}"
        );
    }

    /// A registration the service has forgotten shows as its own error page, where the user
    /// cancels: the next sign-in registers again.
    #[test]
    fn a_cancelled_sign_in_drops_the_registration_it_reused() {
        let service = Service::start(Duration::ZERO);
        let dir = scratch("forgotten-client");
        let (h, _) = hub(&dir);
        h.add(service.server("svc", false)).unwrap();
        let port = Callback::bind(None).unwrap().port();
        let known = service.client("forgotten", format!("http://127.0.0.1:{port}/callback"));
        (lock(&h.auth_file.1).clients).insert(service.base.clone(), known);
        let page = h.sign_in("svc").unwrap().url;
        assert!(page.contains("client_id=forgotten"), "{page}");
        h.cancel_sign_in("svc").unwrap();
        assert!(within(5, || lock(&h.auth_file.1).clients.is_empty()));
        let page = h.sign_in("svc").unwrap().url;
        assert!(page.contains("client_id=new-client"), "{page}");
    }

    /// Showing the tools of a server that is off, and failing, leaves it off: no later call
    /// starts its program.
    #[test]
    fn a_failed_test_of_a_server_that_is_off_leaves_it_off() {
        let dir = scratch("off-test");
        let (h, _) = hub(&dir);
        h.add(stdio("off", "/nonexistent/server", false)).unwrap();
        assert!(h.test("off").is_err());
        let live = h.live("off").unwrap();
        let e = live.call("t", &serde_json::json!({})).unwrap_err();
        assert!(e.to_string().contains("turned off"), "{e}");
    }

    /// Trust that could not be saved is not given.
    #[test]
    fn trust_that_could_not_be_saved_is_not_given() {
        let dir = scratch("unsaved-trust");
        let (h, _) = hub(&dir);
        h.add(stdio("a", "/nonexistent/server", false)).unwrap();
        fs::remove_file(dir.join("mcp.json")).unwrap();
        fs::create_dir(dir.join("mcp.json")).unwrap();
        assert!(h.set_trusted("a", true).is_err());
        assert!(!h.list()[0].trusted);
    }

    /// Two copies of Larch on one data folder keep each other's servers and sign-ins, and a
    /// server one of them removes goes.
    #[test]
    fn two_copies_on_one_folder_keep_each_others_servers() {
        let dir = scratch("two-copies");
        let ids = || -> Vec<String> {
            let (h, _) = hub(&dir);
            h.list().into_iter().map(|s| s.id).collect()
        };
        let (one, _) = hub(&dir);
        one.add(stdio("old", "x", false)).unwrap();
        let (two, _) = hub(&dir);
        one.add(remote("first")).unwrap();
        two.add(remote("second")).unwrap();
        assert_eq!(ids(), ["old", "second", "first"]);
        let save = |h: &Hub, id: &str| {
            change_auth(&h.auth_file, |f| {
                let c = Service::start(Duration::ZERO).client(id, String::new());
                f.clients.insert(id.into(), c);
            })
        };
        save(&one, "a").unwrap();
        save(&two, "b").unwrap();
        let saved = fs::read_to_string(dir.join("mcp-auth.json")).unwrap();
        assert!(
            saved.contains("\"a\"") && saved.contains("\"b\""),
            "{saved}"
        );
        two.remove("old").unwrap();
        assert_eq!(ids(), ["second", "first"]);
    }

    /// A key in a server's address stays out of its card.
    #[test]
    fn a_key_in_a_url_is_masked_in_the_status() {
        for (url, shown) in [
            ("https://a.example/mcp", "https://a.example/mcp"),
            ("https://a.example", "https://a.example"),
            (
                "https://a.example/mcp?key=SECRET&x=1",
                "https://a.example/mcp?key=••••&x=••••",
            ),
            ("https://me:SECRET@a.example/mcp", "https://a.example/mcp"),
        ] {
            assert_eq!(masked_url(url), shown);
        }
    }
}
