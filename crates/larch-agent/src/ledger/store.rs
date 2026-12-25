//! The ledger's store, in `<data>/dashboard/`: `entries.jsonl`, one `Entry` per line, and
//! `sources.json`, what was read from each source (`SourceRecord`). Both are readable by the user
//! alone, and each is written whole to a synced temporary file and renamed over the old one, so
//! a crash leaves the old file or the new one, never part of one.
//!
//! A refresh (`Store::refresh`) is one operation: a source whose text's SHA-256 is unchanged is
//! skipped, a new or changed one (or one whose last read failed) is read and its entries replace
//! the old ones, and a source no longer there loses its entries. A read that fails keeps the
//! entries of the last good one, and says why (`SourceRecord::failed`) until a read succeeds. Both files are staged first,
//! then renamed, entries first. A crash between the two renames leaves `sources.json` behind
//! `entries.jsonl`; opening the store then finds each source whose entries disagree with its
//! record (`Store::torn`), hides those entries, and reads the source again at the next refresh.
//!
//! A line that does not read is reported with its number (`StoreError::Corrupt`) and the files
//! are left as they are: nothing is dropped to get past it.

use std::{
    collections::{HashMap, HashSet},
    fmt, fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

use super::{
    Dropped, Entry, EntryId, ID_HEX, Kind, Origin, Source, Summary, Unread, extract::CHECKS,
    summary::summarize_months,
};

/// The store's folder in the data folder.
pub const DIR: &str = "dashboard";
/// The entries' file in `DIR`.
pub const ENTRIES: &str = "entries.jsonl";
/// The sources' file in `DIR`.
pub const SOURCES: &str = "sources.json";

/// Why a source shows nothing although it was read: its entries and its record disagreed when
/// the store opened.
pub const TORN: &str = "a write was interrupted; this source is read again at the next refresh";

/// What the store knows of one source, as `sources.json` keeps it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceRecord {
    /// The source.
    pub origin: Origin,
    /// The SHA-256 of the text last read, lower-case hex: the store reads the source again only
    /// when it changes, or after a failed read.
    pub sha256: String,
    /// When it was read.
    pub read_at: DateTime<Utc>,
    /// The entries it gave, which `entries.jsonl` holds.
    pub entries: usize,
    /// What its reader found and did not keep, and why.
    #[serde(default)]
    pub dropped: Vec<Dropped>,
    /// Why it could not be read, when it could not; it then has no entries.
    pub error: Option<String>,
    /// Why the last read of it failed after one that did not: its entries are still those of
    /// `sha256`'s text, and the next refresh reads it again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed: Option<String>,
    /// What read it (`Store::read_by`: the model's name), when that was told: a source that gave
    /// nothing is read again once another reader is in use.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reader: Option<String>,
    /// The version of the checks its entries passed (`extract::CHECKS`): a source read under an
    /// older one is read again, as entries it wrongly let through would stand for as long as the
    /// text did not change. 0 for a record from before records named it.
    #[serde(default)]
    pub checks: u32,
}

/// A source as a refresh finds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seen {
    /// The source.
    pub origin: Origin,
    /// The SHA-256 of its text now, lower-case hex; none when its text cannot be had now (a
    /// server that does not answer), which keeps what was last read from it.
    pub sha256: Option<String>,
}

/// What a reader made of one source's text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Read {
    /// The entries, each from this source's text and line (`EntryId::of`), one per id.
    pub entries: Vec<Entry>,
    /// What it found and did not keep, and why.
    pub dropped: Vec<Dropped>,
}

/// What a refresh did, by source.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Refreshed {
    /// Read, and their entries replaced.
    pub read: usize,
    /// Read, and failed: they keep the entries of their last good read, if any, and the next
    /// refresh tries again.
    pub failed: usize,
    /// Kept as they were: unchanged, or their text could not be had.
    pub skipped: usize,
    /// No longer there: their entries are gone.
    pub removed: usize,
}

/// Why the store could not open or refresh.
#[derive(Debug)]
pub enum StoreError {
    /// A file could not be read or written.
    Io {
        /// The file or folder.
        file: PathBuf,
        /// What failed.
        error: io::Error,
    },
    /// A line of a file does not read. The file is left as it is.
    Corrupt {
        /// The file.
        file: PathBuf,
        /// The line, counted from 1.
        line: usize,
        /// What is wrong with it.
        reason: String,
    },
    /// The reader gave another number of results than the sources it was given.
    Replies {
        /// Sources it was given.
        asked: usize,
        /// Results it gave.
        got: usize,
    },
    /// What the refresh was given for a source does not fit it.
    Invalid {
        /// The source.
        origin: Origin,
        /// What does not fit.
        reason: String,
    },
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { file, error } => write!(f, "{}: {error}", file.display()),
            Self::Corrupt { file, line, reason } => {
                write!(f, "{} line {line}: {reason}", file.display())
            }
            Self::Replies { asked, got } => {
                write!(f, "the reader gave {got} results for {asked} sources")
            }
            Self::Invalid { origin, reason } => write!(f, "{origin:?}: {reason}"),
        }
    }
}

impl std::error::Error for StoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { error, .. } => Some(error),
            _ => None,
        }
    }
}

/// The ledger's entries and sources, as on disk.
#[derive(Debug)]
pub struct Store {
    /// `<data>/dashboard`.
    dir: PathBuf,
    /// The entries of the sources whose records they agree with, in record order.
    entries: Vec<Entry>,
    /// What was read from each source.
    sources: Vec<SourceRecord>,
    /// Sources whose entries disagreed with their record when the store opened.
    torn: Vec<Origin>,
    /// Each source's place in `sources`: a refresh asks `stale` once a document.
    at: HashMap<Origin, usize>,
    /// What reads the sources now (`read_by`).
    reader: Option<String>,
}

impl Store {
    /// The store in `data_dir`'s `dashboard` folder, empty when it has no files yet. Opening
    /// writes nothing.
    pub fn open(data_dir: &Path) -> Result<Store, StoreError> {
        let dir = data_dir.join(DIR);
        let sources = read_sources(&dir.join(SOURCES))?;
        let entries = read_entries(&dir.join(ENTRIES))?;
        let (entries, torn) = reconcile(entries, &sources);
        Ok(Store {
            dir,
            entries,
            at: places(&sources),
            sources,
            torn,
            reader: None,
        })
    }

    /// Names what reads the sources from here on (the loaded model). Records it reads carry the
    /// name, and a source it did not read itself that gave nothing (no entry, nothing dropped) is `stale`:
    /// a weaker model's empty answer does not stand once a different one is loaded.
    pub fn read_by(&mut self, reader: Option<String>) {
        self.reader = reader;
    }

    /// The entries, of every source but those `torn` names.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// What was read from each source.
    pub fn sources(&self) -> &[SourceRecord] {
        &self.sources
    }

    /// Sources whose entries disagreed with their record when the store opened, as after a crash
    /// between the two renames of a refresh: their entries are hidden, and the next refresh that
    /// sees them reads them again.
    pub fn torn(&self) -> &[Origin] {
        &self.torn
    }

    /// The sources of `seen` that a refresh reads, with the SHA-256 of their text: those with a
    /// text not read yet, changed, last read with an error or a failure, `torn`, read under
    /// older checks (`SourceRecord::checks`), or found empty by another reader (`read_by`).
    pub fn stale(&self, seen: &[Seen]) -> Vec<(Origin, String)> {
        (seen.iter())
            .filter_map(|s| {
                let sha256 = s.sha256.as_ref()?;
                let record = self.at.get(&s.origin).map(|&i| &self.sources[i]);
                let fresh = record.is_some_and(|r| {
                    &r.sha256 == sha256
                        && r.error.is_none()
                        && r.failed.is_none()
                        && r.checks >= CHECKS
                        && !self.torn.contains(&s.origin)
                        && !self.empty_from_another(r)
                });
                (!fresh).then(|| (s.origin.clone(), sha256.clone()))
            })
            .collect()
    }

    /// Whether `r` holds nothing at all and was not read by the reader in use: by another, or by
    /// one not recorded (a store from before records named their reader), which is then read
    /// once more and carries the reader's name from there on.
    fn empty_from_another(&self, r: &SourceRecord) -> bool {
        let empty = r.entries == 0 && r.dropped.is_empty();
        empty && self.reader.is_some() && r.reader != self.reader
    }

    /// Brings the store to the sources in `seen`, as one write of both files: `read` gets every
    /// stale source (`stale`), all at once and only when there is one, and gives one result per
    /// source in their order: what it read, or why it could not. A source kept as it was is
    /// skipped; one no longer in `seen` is removed. Nothing is written when nothing changes, and
    /// nothing at all when `read` gives a result that does not fit its source: another number of
    /// results, or an entry, a dropped line or an id that is not that source's.
    pub fn refresh(
        &mut self,
        seen: &[Seen],
        now: DateTime<Utc>,
        read: impl FnOnce(&[(Origin, String)]) -> Vec<Result<Read, String>>,
    ) -> Result<Refreshed, StoreError> {
        let mut present = HashSet::new();
        for s in seen {
            if !present.insert(&s.origin) {
                return Err(StoreError::Invalid {
                    origin: s.origin.clone(),
                    reason: "the refresh names it twice".into(),
                });
            }
        }
        let stale = self.stale(seen);
        let results = match stale.is_empty() {
            true => Vec::new(),
            false => read(&stale),
        };
        if results.len() != stale.len() {
            return Err(StoreError::Replies {
                asked: stale.len(),
                got: results.len(),
            });
        }
        for ((origin, sha256), result) in stale.iter().zip(&results) {
            if let Ok(r) = result {
                fits(origin, sha256, r)?;
            }
        }
        let mut fresh: HashMap<Origin, (String, Result<Read, String>)> = (stale.into_iter())
            .zip(results)
            .map(|((origin, sha256), r)| (origin, (sha256, r)))
            .collect();
        // Each source's entries, found once: a scan of every entry for each source kept took time
        // in the square of a mail archive's size.
        let mut own: HashMap<&Origin, Vec<&Entry>> = HashMap::new();
        for e in &self.entries {
            own.entry(&e.source.origin).or_default().push(e);
        }
        let mut next = Next {
            reader: self.reader.clone(),
            ..Next::default()
        };
        for record in &self.sources {
            let old = own.get(&record.origin).map_or(&[][..], Vec::as_slice);
            if !present.contains(&record.origin) {
                next.done.removed += 1;
            } else if let Some((sha256, result)) = fresh.remove(&record.origin) {
                match result {
                    // A failure keeps the last good read's entries: a page that timed out or a
                    // reply that did not come leaves the month as it was.
                    Err(why) if record.error.is_none() => next.keep_failed(record, old, why),
                    result => next.read(record.origin.clone(), sha256, result, now),
                }
            } else {
                next.keep(record, old);
            }
        }
        // New sources, in the order the refresh saw them.
        for s in seen {
            if let Some((sha256, result)) = fresh.remove(&s.origin) {
                next.read(s.origin.clone(), sha256, result, now);
            }
        }
        let Next {
            sources,
            entries,
            done,
            ..
        } = next;
        if done.read + done.failed + done.removed == 0 {
            return Ok(done);
        }
        save(&self.dir, &entries, &sources)?;
        let (entries, torn) = reconcile(entries, &sources);
        self.at = places(&sources);
        (self.entries, self.sources, self.torn) = (entries, sources, torn);
        Ok(done)
    }

    /// The summary of `month` as of `today` (`summarize`), with the sources' part of its
    /// coverage: those read, those that failed or are `torn` and why, and what their readers
    /// dropped.
    pub fn summary(&self, month: NaiveDate, today: NaiveDate) -> Summary {
        self.summaries(&[month], today).remove(0)
    }

    /// `summary` of each of `months`, the entries grouped once (`summarize_months`).
    pub fn summaries(&self, months: &[NaiveDate], today: NaiveDate) -> Vec<Summary> {
        let mut summaries = summarize_months(&self.entries, months, today);
        for summary in &mut summaries {
            self.cover(summary);
        }
        summaries
    }

    /// Adds the sources' part of `summary`'s coverage.
    fn cover(&self, summary: &mut Summary) {
        let coverage = &mut summary.coverage;
        let whole = |r: &&SourceRecord| {
            r.error.is_none() && r.failed.is_none() && !self.torn.contains(&r.origin)
        };
        coverage.read = self.sources.iter().filter(whole).count();
        let failed = (self.sources.iter()).filter_map(|r| {
            let reason = match (&r.error, &r.failed) {
                (Some(e), _) => e.clone(),
                (None, Some(why)) => format!("{why}; what it gave before stays"),
                (None, None) => return None,
            };
            Some(Unread {
                origin: r.origin.clone(),
                reason,
            })
        });
        let torn = self.torn.iter().map(|origin| Unread {
            origin: origin.clone(),
            reason: TORN.into(),
        });
        coverage.failed = failed.chain(torn).collect();
        let dropped = self.sources.iter().filter(whole).flat_map(|r| &r.dropped);
        let summed = std::mem::take(&mut coverage.dropped);
        coverage.dropped = dropped.cloned().chain(summed).collect();
    }
}

/// The store in `data_dir` holding `entries` alone, each source read now with the entries it
/// gave, ids made again from their lines (`EntryId::of`): for a bench or a test that starts from
/// entries, not documents.
pub fn with_entries(data_dir: &Path, entries: &[Entry]) -> Result<Store, StoreError> {
    let mut by_source: Vec<(Seen, Vec<Entry>)> = Vec::new();
    for e in entries {
        let e = Entry {
            id: EntryId::of(&e.source, e.kind),
            ..e.clone()
        };
        match by_source
            .iter_mut()
            .find(|(s, _)| s.origin == e.source.origin)
        {
            Some((_, own)) => own.push(e),
            None => {
                let seen = Seen {
                    origin: e.source.origin.clone(),
                    sha256: Some(e.source.sha256.clone()),
                };
                by_source.push((seen, vec![e]));
            }
        }
    }
    let seen: Vec<Seen> = by_source.iter().map(|(s, _)| s.clone()).collect();
    let mut store = Store::open(data_dir)?;
    store.refresh(&seen, Utc::now(), |stale| {
        (stale.iter())
            .map(|(origin, _)| {
                let own = by_source.iter().find(|(s, _)| s.origin == *origin);
                Ok(Read {
                    entries: own.map(|(_, e)| e.clone()).unwrap_or_default(),
                    dropped: Vec::new(),
                })
            })
            .collect()
    })?;
    Ok(store)
}

/// The store a refresh is making, and what it did so far.
#[derive(Default)]
struct Next {
    /// The new records, in order.
    sources: Vec<SourceRecord>,
    /// Their entries, in the records' order.
    entries: Vec<Entry>,
    /// What the refresh did.
    done: Refreshed,
    /// What reads the sources (`Store::read_by`).
    reader: Option<String>,
}

impl Next {
    /// Takes what reading `origin`'s text `sha256` gave at `now`: its entries, or its error and
    /// none.
    fn read(
        &mut self,
        origin: Origin,
        sha256: String,
        result: Result<Read, String>,
        now: DateTime<Utc>,
    ) {
        let (read, error) = match result {
            Ok(read) => {
                self.done.read += 1;
                (read, None)
            }
            Err(e) => {
                self.done.failed += 1;
                (Read::default(), Some(e))
            }
        };
        self.sources.push(SourceRecord {
            origin,
            sha256,
            read_at: now,
            entries: read.entries.len(),
            dropped: read.dropped,
            error,
            failed: None,
            reader: self.reader.clone(),
            checks: CHECKS,
        });
        self.entries.extend(read.entries);
    }

    /// Keeps `record` and its entries, `own`, as after a good read, with why reading it again
    /// failed.
    fn keep_failed(&mut self, record: &SourceRecord, own: &[&Entry], why: String) {
        self.keep(record, own);
        self.done.skipped -= 1;
        self.done.failed += 1;
        if let Some(r) = self.sources.last_mut() {
            r.failed = Some(why);
        }
    }

    /// Keeps `record` and its entries, `own`, as they are.
    fn keep(&mut self, record: &SourceRecord, own: &[&Entry]) {
        self.done.skipped += 1;
        self.sources.push(record.clone());
        self.entries.extend(own.iter().map(|&e| e.clone()));
    }
}

/// Each record's place in `sources`, by its source.
fn places(sources: &[SourceRecord]) -> HashMap<Origin, usize> {
    (sources.iter().enumerate())
        .map(|(i, r)| (r.origin.clone(), i))
        .collect()
}

/// Whether what a reader gave for the source `origin` with text `sha256` fits it: every entry of
/// its text, with its own id (`EntryId::of`) and no id twice, and every dropped line its own.
fn fits(origin: &Origin, sha256: &str, read: &Read) -> Result<(), StoreError> {
    let invalid = |reason: String| StoreError::Invalid {
        origin: origin.clone(),
        reason,
    };
    let mut ids = HashSet::new();
    for e in &read.entries {
        let id = e.id.as_str();
        if e.source.origin != *origin || e.source.sha256 != sha256 {
            return Err(invalid(format!("entry {id} is from another source's text")));
        }
        if e.id != EntryId::of(&e.source, e.kind) {
            return Err(invalid(format!(
                "entry {id} is not its line's and kind's id"
            )));
        }
        if !ids.insert(&e.id) {
            return Err(invalid(format!("two entries have the id {id}")));
        }
    }
    match read.dropped.iter().any(|d| d.origin != *origin) {
        true => Err(invalid("a dropped line is from another source".into())),
        false => Ok(()),
    }
}

/// `entries` without those of the sources whose records they disagree with, and those sources:
/// a record whose entries number other than its `entries`, or carry another text's SHA-256 (or
/// any, for a record with an error), and entries with no record at all. Records first, in their
/// order, then the unrecorded sources in the entries' order.
fn reconcile(entries: Vec<Entry>, sources: &[SourceRecord]) -> (Vec<Entry>, Vec<Origin>) {
    let records: HashMap<&Origin, &SourceRecord> = sources.iter().map(|r| (&r.origin, r)).collect();
    let mut count: HashMap<&Origin, usize> = HashMap::new();
    let mut wrong: HashSet<&Origin> = HashSet::new();
    let mut unrecorded: Vec<&Origin> = Vec::new();
    for e in &entries {
        let origin = &e.source.origin;
        *count.entry(origin).or_default() += 1;
        match records.get(origin) {
            None if !unrecorded.contains(&origin) => unrecorded.push(origin),
            None => {}
            Some(r) if r.sha256 != e.source.sha256 || r.error.is_some() => {
                wrong.insert(origin);
            }
            Some(_) => {}
        }
    }
    let disagree = (sources.iter()).filter(|r| {
        wrong.contains(&r.origin) || count.get(&r.origin).copied().unwrap_or(0) != r.entries
    });
    let torn: Vec<Origin> = (disagree.map(|r| &r.origin))
        .chain(unrecorded)
        .cloned()
        .collect();
    let kept = (entries.into_iter())
        .filter(|e| !torn.contains(&e.source.origin))
        .collect();
    (kept, torn)
}

/// The entries in `file`, none when it does not exist. A line that is no entry, or whose id is
/// not its source line's and kind's, is `StoreError::Corrupt`; one an earlier build named
/// (`preview_id`) reads with its id of now.
fn read_entries(file: &Path) -> Result<Vec<Entry>, StoreError> {
    let Some(bytes) = read_file(file)? else {
        return Ok(Vec::new());
    };
    let corrupt = |line: usize, reason: String| StoreError::Corrupt {
        file: file.to_owned(),
        line,
        reason,
    };
    let mut lines: Vec<&[u8]> = bytes.split(|&b| b == b'\n').collect();
    // The line break after the last entry ends no line.
    if lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    let mut entries = Vec::with_capacity(lines.len());
    for (i, line) in lines.into_iter().enumerate() {
        let mut entry: Entry =
            serde_json::from_slice(line).map_err(|e| corrupt(i + 1, e.to_string()))?;
        let id = EntryId::of(&entry.source, entry.kind);
        if entry.id != id && entry.id != preview_id(&entry.source, entry.kind) {
            return Err(corrupt(
                i + 1,
                "the id is not its source line's and kind's".into(),
            ));
        }
        entry.id = id;
        entries.push(entry);
    }
    Ok(entries)
}

/// The id builds before the origin was part of it gave the entry of `kind` on `source`'s line:
/// of its text's SHA-256, line and kind alone. The next write of the store gives the id of now.
fn preview_id(source: &Source, kind: Kind) -> EntryId {
    let key = format!("{}:{}:{}", source.sha256, source.line, kind.id_name());
    let hash = larch::bench::hex(&larch::bench::sha256(key.as_bytes()));
    EntryId(hash[..ID_HEX].to_owned())
}

/// The records in `file`, none when it does not exist. The file holds a JSON list with one
/// record on each line after the first, so a record that names a source twice is reported at its
/// line.
fn read_sources(file: &Path) -> Result<Vec<SourceRecord>, StoreError> {
    let Some(bytes) = read_file(file)? else {
        return Ok(Vec::new());
    };
    let corrupt = |line: usize, reason: String| StoreError::Corrupt {
        file: file.to_owned(),
        line,
        reason,
    };
    let records: Vec<SourceRecord> =
        serde_json::from_slice(&bytes).map_err(|e| corrupt(e.line(), e.to_string()))?;
    let mut seen = HashSet::new();
    for (i, r) in records.iter().enumerate() {
        if !seen.insert(&r.origin) {
            return Err(corrupt(i + 2, "a second record of one source".into()));
        }
    }
    Ok(records)
}

/// The bytes of `file`, or none when it does not exist.
fn read_file(file: &Path) -> Result<Option<Vec<u8>>, StoreError> {
    match fs::read(file) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(StoreError::Io {
            file: file.to_owned(),
            error,
        }),
    }
}

/// `entries` as `entries.jsonl` holds them.
fn entries_text(entries: &[Entry]) -> serde_json::Result<String> {
    let mut text = String::new();
    for e in entries {
        text.push_str(&serde_json::to_string(e)?);
        text.push('\n');
    }
    Ok(text)
}

/// `sources` as `sources.json` holds them: a JSON list, one record a line.
fn sources_text(sources: &[SourceRecord]) -> serde_json::Result<String> {
    let lines: Vec<String> = (sources.iter())
        .map(serde_json::to_string)
        .collect::<Result<_, _>>()?;
    Ok(match lines.is_empty() {
        true => "[]\n".into(),
        false => format!("[\n{}\n]\n", lines.join(",\n")),
    })
}

/// Writes both files into `dir` (made if need be, the user's alone): both staged and synced,
/// then the entries renamed into place, then the sources, then the folder synced.
fn save(dir: &Path, entries: &[Entry], sources: &[SourceRecord]) -> Result<(), StoreError> {
    private_dir(dir).map_err(at(dir))?;
    let (entries_file, sources_file) = (dir.join(ENTRIES), dir.join(SOURCES));
    let entries = entries_text(entries).map_err(|e| at(&entries_file)(e.into()))?;
    let sources = sources_text(sources).map_err(|e| at(&sources_file)(e.into()))?;
    let staged_entries = stage(&entries_file, entries.as_bytes()).map_err(at(&entries_file))?;
    let staged_sources = stage(&sources_file, sources.as_bytes()).map_err(at(&sources_file))?;
    staged_entries.commit().map_err(at(&entries_file))?;
    staged_sources.commit().map_err(at(&sources_file))?;
    sync_dir(dir).map_err(at(dir))
}

/// `error` on `file`, as `StoreError::Io`.
fn at(file: &Path) -> impl FnOnce(io::Error) -> StoreError + '_ {
    move |error| StoreError::Io {
        file: file.to_owned(),
        error,
    }
}

/// Makes `dir`, and the folders above it that are missing, readable by the user alone; a new
/// folder's entry in its parent is synced.
fn private_dir(dir: &Path) -> io::Result<()> {
    if dir.is_dir() {
        return Ok(());
    }
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(dir)?;
    match dir.parent() {
        Some(parent) => sync_dir(parent),
        None => Ok(()),
    }
}

/// A file's new text in a synced temporary file beside it, not yet in place. Dropped before
/// `commit`, as when the process dies, it leaves the file as it was.
struct Staged {
    /// The temporary file.
    tmp: NamedTempFile,
    /// The file it replaces.
    path: PathBuf,
}

/// `bytes` staged to replace `path`, in a temporary file the user alone may read.
// ponytail: owner-only by mode on macOS and Linux; on Windows the file takes the data folder's
// inherited ACL, which is the user's profile's. Set an owner-only ACL in larch-sys if the data
// folder can live outside the profile
fn stage(path: &Path, bytes: &[u8]) -> io::Result<Staged> {
    let dir = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
    let mut builder = tempfile::Builder::new();
    builder.prefix(".").suffix(".tmp");
    #[cfg(unix)]
    builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o600));
    let mut tmp = builder.tempfile_in(dir)?;
    tmp.write_all(bytes)?;
    tmp.as_file().sync_all()?;
    Ok(Staged {
        tmp,
        path: path.to_owned(),
    })
}

impl Staged {
    /// Renames the staged file over the one it replaces.
    fn commit(self) -> io::Result<()> {
        self.tmp.persist(&self.path).map(drop).map_err(|e| e.error)
    }
}

/// Makes a rename or a new file in `dir` durable. Windows has no folder flush through std, and
/// NTFS journals the rename itself, so there it does nothing.
fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    fs::File::open(dir)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}

#[cfg(test)]
mod tests;
