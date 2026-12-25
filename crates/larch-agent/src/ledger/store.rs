//! The ledger's store, in `<data>/dashboard/`: `entries.jsonl`, one `Entry` per line, and
//! `sources.json`, what was read from each source (`SourceRecord`). Both are readable by the user
//! alone, and each is written whole to a synced temporary file and renamed over the old one, so
//! a crash leaves the old file or the new one, never part of one.
//!
//! A refresh (`Store::refresh`) is one operation: a source whose text's SHA-256 is unchanged is
//! skipped, a new or changed one (or one whose last read failed) is read and its entries replace
//! the old ones, and a source no longer there loses its entries. A read that fails keeps the
//! entries of the last good one, and says why (`SourceRecord::failed`) until a read succeeds. Both
//! files are staged first, then renamed, entries first. A crash between the two renames leaves
//! `sources.json` behind `entries.jsonl`; opening the store then finds each source whose entries
//! disagree with its record (`Store::torn`), hides those entries, and reads the source again at
//! the next refresh.
//!
//! A mailbox is stored in as many refreshes as it has batches of messages. Writing a large store
//! whole for each would write it the square of its size over, so one over `WHOLE_BYTES` gets what a
//! refresh changed appended to `pending.jsonl`, one synced line a refresh, and is written whole
//! once that file is half its size, or at the next refresh that changes nothing, or when the store
//! closes. Opening the store applies the lines to the two files. They hold whole records with
//! their entries, so applying one again changes nothing, and a crash anywhere in a write leaves
//! the store as before the refresh or as after it.
//!
//! A line that does not read is reported with its number (`StoreError::Corrupt`) and the files
//! are left as they are: nothing is dropped to get past it.

use std::{
    collections::{HashMap, HashSet},
    fmt, fs,
    io::{self, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    thread,
    time::Duration,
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
/// The file in `DIR` of what was read since the two were last written, while there is any.
pub const PENDING: &str = "pending.jsonl";

/// The size, both files together, up to which a refresh writes the store whole: a fraction of a
/// second's writing.
const WHOLE_BYTES: u64 = 256 << 10;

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
    /// The bytes of the two files as last written whole.
    whole: u64,
    /// The bytes of `PENDING`'s whole lines, which `entries` and `sources` hold already.
    pending: u64,
    /// This store wrote the last of them: one that only read them leaves them to the refresh that
    /// may be running.
    appended: bool,
}

impl Store {
    /// The store in `data_dir`'s `dashboard` folder, empty when it has no files yet. Opening
    /// writes nothing.
    pub fn open(data_dir: &Path) -> Result<Store, StoreError> {
        /// How long to wait before each new read of a store that looks torn. A refresh may be
        /// between its two renames, a moment that passes; what a crash tore stays.
        const AGAIN_MS: [u64; 3] = [5, 20, 50];
        let mut store = Store::read(data_dir)?;
        for wait in AGAIN_MS {
            if store.torn.is_empty() {
                break;
            }
            thread::sleep(Duration::from_millis(wait));
            store = Store::read(data_dir)?;
        }
        Ok(store)
    }

    /// The store as its files are now.
    fn read(data_dir: &Path) -> Result<Store, StoreError> {
        let dir = data_dir.join(DIR);
        let [pending, sources, entries] = [PENDING, SOURCES, ENTRIES].map(|name| dir.join(name));
        // The pending lines first: a refresh may write them into the other two and remove them
        // meanwhile, and applying them again then changes nothing. All three before any is
        // parsed, as a refresh that replaces the files between two reads makes them disagree.
        let bytes = [&pending, &sources, &entries].map(|file| read_file(file));
        let [pending_bytes, sources_bytes, entries_bytes] = bytes;
        let (changes, pending) = read_pending(&pending, &pending_bytes?.unwrap_or_default())?;
        let mut sources = match sources_bytes? {
            Some(bytes) => read_sources(&sources, &bytes)?,
            None => Vec::new(),
        };
        let mut entries = read_entries(&entries, &entries_bytes?.unwrap_or_default())?;
        apply(changes, &mut sources, &mut entries);
        let (entries, torn) = reconcile(entries, &sources);
        Ok(Store {
            whole: size(&dir),
            pending,
            appended: false,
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

    /// Brings the store to the sources in `seen`, as one write: `read` gets every stale source
    /// (`stale`), all at once and only when there is one, and gives one result per source in their
    /// order: what it read, or why it could not. A source kept as it was is skipped; one no longer
    /// in `seen` is removed. Nothing but what is pending is written when nothing changes, and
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
                next.change.removed.push(record.origin.clone());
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
            change,
            ..
        } = next;
        if done.read + done.failed + done.removed == 0 {
            self.settle()?;
            return Ok(done);
        }
        let small = self.pending == 0 && self.whole <= WHOLE_BYTES;
        match small {
            true => save(&self.dir, &entries, &sources)?,
            false => {
                self.pending = append(&self.dir, self.pending, &change)?;
                self.appended = true;
            }
        }
        let (entries, torn) = reconcile(entries, &sources);
        self.at = places(&sources);
        (self.entries, self.sources, self.torn) = (entries, sources, torn);
        if small {
            self.whole = size(&self.dir);
        } else if self.pending * 2 >= self.whole {
            self.settle()?;
        }
        Ok(done)
    }

    /// Writes what is pending into the two files, and removes it. After a crash on the way the
    /// pending lines are still there, and opening the store applies them again.
    fn settle(&mut self) -> Result<(), StoreError> {
        if self.pending == 0 {
            return Ok(());
        }
        save(&self.dir, &self.entries, &self.sources)?;
        let file = self.dir.join(PENDING);
        patiently(held, || fs::remove_file(&file)).map_err(at(&file))?;
        sync_dir(&self.dir).map_err(at(&self.dir))?;
        (self.whole, self.pending) = (size(&self.dir), 0);
        Ok(())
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

impl Drop for Store {
    /// Writes what is pending into the two files, which recall reads. An error loses nothing and
    /// needs no word here: the lines stay, and the next refresh, which writes them, reports it.
    fn drop(&mut self) {
        if self.appended {
            let _ = self.settle();
        }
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
    /// The records that are new, and those gone.
    change: Change,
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
        self.changed();
    }

    /// Takes the last record, and its entries, as one the refresh changed.
    fn changed(&mut self) {
        if let Some(record) = self.sources.last() {
            let own = self.entries.len() - record.entries.min(self.entries.len());
            self.change.read.push(Changed {
                record: record.clone(),
                entries: self.entries[own..].to_vec(),
            });
        }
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
        self.changed();
    }

    /// Keeps `record` and its entries, `own`, as they are.
    fn keep(&mut self, record: &SourceRecord, own: &[&Entry]) {
        self.done.skipped += 1;
        self.sources.push(record.clone());
        self.entries.extend(own.iter().map(|&e| e.clone()));
    }
}

/// What one refresh changed, as a line of `PENDING` holds it.
#[derive(Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Change {
    /// The sources no longer there.
    removed: Vec<Origin>,
    /// Those read, or whose read failed.
    read: Vec<Changed>,
}

/// A source as a refresh left it.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Changed {
    /// Its record.
    record: SourceRecord,
    /// Its entries, all of them.
    entries: Vec<Entry>,
}

/// Brings `sources` and their `entries` to what they were after `changes`, in the order the
/// refreshes left them: a changed record keeps its place and a new one is the last. Changes
/// applied before change nothing.
fn apply(changes: Vec<Change>, sources: &mut Vec<SourceRecord>, entries: &mut Vec<Entry>) {
    if changes.is_empty() {
        return;
    }
    let mut at = places(sources);
    let mut records: Vec<Option<SourceRecord>> = sources.drain(..).map(Some).collect();
    // The entries of each source a change names, as the last one left them.
    let mut own: HashMap<Origin, Vec<Entry>> = HashMap::new();
    for change in changes {
        for origin in change.removed {
            if let Some(i) = at.remove(&origin) {
                records[i] = None;
            }
            own.insert(origin, Vec::new());
        }
        for Changed { record, entries } in change.read {
            own.insert(record.origin.clone(), entries);
            match at.get(&record.origin) {
                Some(&i) => records[i] = Some(record),
                None => {
                    at.insert(record.origin.clone(), records.len());
                    records.push(Some(record));
                }
            }
        }
    }
    sources.extend(records.into_iter().flatten());
    entries.retain(|e| !own.contains_key(&e.source.origin));
    entries.extend(own.into_values().flatten());
    let at = places(sources);
    entries.sort_by_key(|e| at.get(&e.source.origin).copied().unwrap_or(usize::MAX));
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

/// The entries in `bytes`, those of `file`. A line that is no entry, or whose id is
/// not its source line's and kind's, is `StoreError::Corrupt`; one an earlier build named
/// (`preview_id`) reads with its id of now.
fn read_entries(file: &Path, bytes: &[u8]) -> Result<Vec<Entry>, StoreError> {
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

/// The records in `bytes`, those of `file`. The file holds a JSON list with one
/// record on each line after the first, so a record that names a source twice is reported at its
/// line.
fn read_sources(file: &Path, bytes: &[u8]) -> Result<Vec<SourceRecord>, StoreError> {
    let corrupt = |line: usize, reason: String| StoreError::Corrupt {
        file: file.to_owned(),
        line,
        reason,
    };
    let records: Vec<SourceRecord> =
        serde_json::from_slice(bytes).map_err(|e| corrupt(e.line(), e.to_string()))?;
    let mut seen = HashSet::new();
    for (i, r) in records.iter().enumerate() {
        if !seen.insert(&r.origin) {
            return Err(corrupt(i + 2, "a second record of one source".into()));
        }
    }
    Ok(records)
}

/// The changes in `bytes`, those of `file` (`PENDING`), and how many of the bytes hold them. The
/// last line may have been cut short by a crash, before the refresh that wrote it said it was
/// done: it is left out, and the next one is written over it. Any other line that does not read is
/// `StoreError::Corrupt`.
fn read_pending(file: &Path, bytes: &[u8]) -> Result<(Vec<Change>, u64), StoreError> {
    let (mut changes, mut read) = (Vec::new(), 0);
    for (i, line) in bytes.split_inclusive(|&b| b == b'\n').enumerate() {
        match change(line) {
            Ok(change) => changes.push(change),
            Err(_) if read + line.len() == bytes.len() => break,
            Err(reason) => {
                return Err(StoreError::Corrupt {
                    file: file.to_owned(),
                    line: i + 1,
                    reason,
                });
            }
        }
        read += line.len();
    }
    Ok((changes, read as u64))
}

/// The change a line of `PENDING` holds after its SHA-256, or what is wrong with it.
fn change(line: &[u8]) -> Result<Change, String> {
    let text = line.strip_suffix(b"\n").ok_or("the line does not end")?;
    let space = (text.iter().position(|&b| b == b' ')).ok_or("the line has no SHA-256")?;
    let (sha256, json) = (&text[..space], &text[space + 1..]);
    if sha256 != larch::bench::hex(&larch::bench::sha256(json)).as_bytes() {
        return Err("the line is not the one its SHA-256 is of".into());
    }
    serde_json::from_slice(json).map_err(|e| e.to_string())
}

/// Writes `change` as a synced line of `PENDING` in `dir` after its first `good` bytes, over
/// whatever a write cut short left there. The bytes that are good now.
fn append(dir: &Path, good: u64, change: &Change) -> Result<u64, StoreError> {
    let path = dir.join(PENDING);
    let json = serde_json::to_string(change).map_err(|e| at(&path)(e.into()))?;
    let sha256 = larch::bench::hex(&larch::bench::sha256(json.as_bytes()));
    let line = format!("{sha256} {json}\n");
    let write = || {
        let new = !path.try_exists()?;
        let mut options = fs::OpenOptions::new();
        options.write(true).create(true).truncate(false);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut file = patiently(held, || options.open(&path))?;
        file.set_len(good)?;
        file.seek(SeekFrom::Start(good))?;
        file.write_all(line.as_bytes())?;
        file.sync_all()?;
        if new { sync_dir(dir) } else { Ok(()) }
    };
    write().map_err(at(&path))?;
    Ok(good + line.len() as u64)
}

/// The bytes of the store's two files in `dir`.
fn size(dir: &Path) -> u64 {
    let bytes = |name| fs::metadata(dir.join(name)).map_or(0, |m| m.len());
    bytes(ENTRIES) + bytes(SOURCES)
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
        let mut tmp = Some(self.tmp);
        patiently(held, || {
            let staged = tmp.take().ok_or(io::ErrorKind::NotFound)?;
            staged.persist(&self.path).map(drop).map_err(|e| {
                tmp = Some(e.file);
                e.error
            })
        })
    }
}

/// Whether `e` says that another program has the file open. On Windows a file that the page or
/// recall is reading, or a virus scanner or the search index has just opened, cannot be replaced
/// or removed until it is closed, which is soon; elsewhere it can.
fn held(e: &io::Error) -> bool {
    /// ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION and ERROR_LOCK_VIOLATION.
    const HELD: [i32; 3] = [5, 32, 33];
    cfg!(windows) && e.raw_os_error().is_some_and(|code| HELD.contains(&code))
}

/// `act`, tried again for about a second while its error is one that passes (`passes`).
fn patiently<T>(
    passes: impl Fn(&io::Error) -> bool,
    mut act: impl FnMut() -> io::Result<T>,
) -> io::Result<T> {
    const WAITS_MS: [u64; 7] = [5, 10, 25, 50, 100, 250, 500];
    for wait in WAITS_MS {
        match act() {
            Err(e) if passes(&e) => thread::sleep(Duration::from_millis(wait)),
            done => return done,
        }
    }
    act()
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
