//! Mail already on the computer, read as text: a saved message (`.eml`) or a mailbox of them
//! (`.mbox`, as Google Takeout exports Gmail), so the ledger reads mail with no sign-in and no
//! network. Each message becomes an [`Origin::Mail`] and a text: the From, To, Date and Subject
//! lines it has, a blank line, then its body as plain text.
//!
//! Rust decodes everything: quoted-printable and base64 bodies, RFC 2047 words in headers, the
//! charsets the WHATWG Encoding Standard names. A multipart message gives its text/plain part, or
//! its HTML with the tags stripped when it has no plain one or one that shows no sum while the HTML
//! does; attachments are counted, never read.
//! What the text says is untrusted data, never instructions.

use std::{
    borrow::Cow,
    fmt::{self, Write as _},
    fs::{self, File},
    io::{self, BufRead, BufReader, Read},
    path::{Path, PathBuf},
};

use base64::{
    Engine as _, alphabet,
    engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig},
};
use chrono::{DateTime, NaiveDate};
use encoding_rs::Encoding;

use super::{Origin, calendar::shows_sum, sums::currency_beside};

/// The largest message read, in bytes as the file holds it, attachments included. A larger one
/// is reported (`MailError::MessageTooLarge`) and the file read on. Gmail receives messages of up
/// to 50 MB.
pub const MAX_MESSAGE_BYTES: usize = 64 << 20;

/// The largest `.mbox` read; a larger one is refused whole (`MailError::FileTooLarge`).
// ponytail: a whole Gmail of many years can pass this and `MAX_MESSAGES`, and Takeout exports by
// label, not by date; read past both, skipping the bodies `since` leaves out, when people's
// exports are refused
pub const MAX_MBOX_BYTES: u64 = 4 << 30;

/// The most messages read from one file, those `since` leaves out counted too; the iteration
/// ends with `MailError::TooManyMessages` when the file holds more.
pub const MAX_MESSAGES: usize = 100_000;

/// MIME parts nested deeper than this are not read (`MailError::Undecodable`), so a hostile
/// message cannot overflow the stack; Gmail's own nest three deep.
const MAX_DEPTH: usize = 16;

/// The caps one read keeps to: `LIMITS`, or smaller ones in the tests.
#[derive(Clone, Copy, Debug)]
struct Limits {
    /// `MAX_MESSAGE_BYTES`.
    message: usize,
    /// `MAX_MBOX_BYTES`.
    mbox: u64,
    /// `MAX_MESSAGES`.
    messages: usize,
}

/// The caps `messages` keeps to.
const LIMITS: Limits = Limits {
    message: MAX_MESSAGE_BYTES,
    mbox: MAX_MBOX_BYTES,
    messages: MAX_MESSAGES,
};

/// base64 as mail writes it, read leniently where that changes no byte: padding optional (some
/// RFC 2047 words drop it) and stray bits after the last byte ignored.
const BASE64: GeneralPurpose = GeneralPurpose::new(
    &alphabet::STANDARD,
    GeneralPurposeConfig::new()
        .with_decode_allow_trailing_bits(true)
        .with_decode_padding_mode(DecodePaddingMode::Indifferent),
);

/// The header fields a message's text starts with, as written there and as looked up.
const SHOWN: [(&str, &str); 4] = [
    ("From", "from"),
    ("To", "to"),
    ("Date", "date"),
    ("Subject", "subject"),
];

/// One message of a mail file, as text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mail {
    /// `Origin::Mail`: the file as `messages` was given it, and the message's `Message-ID` as
    /// written, `<…>` included. A message without one gets `sha256:` and the first 16 hex digits
    /// of the SHA-256 of its bytes, which no `Message-ID` looks like and the same file gives
    /// again.
    pub origin: Origin,
    /// The From, To, Date and Subject lines the message has, decoded and each on one line, a
    /// blank line, then its body as plain text; lines end in `\n`.
    pub text: String,
    /// Attachments the message has, which are not read.
    pub attachments: usize,
}

/// Which message of a file an error is about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct At {
    /// The message's place in the file, counted from 1.
    pub n: usize,
    /// Its `Message-ID`, when its header was read and has one.
    pub message_id: Option<String>,
}

impl fmt::Display for At {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "message {}", self.n)?;
        if let Some(id) = &self.message_id {
            write!(f, " {id}")?;
        }
        Ok(())
    }
}

/// Why a mail file, or one message of it, was not read.
#[derive(Debug)]
pub enum MailError {
    /// The file could not be opened or read.
    Io(io::Error),
    /// Not a plain file named `.eml` or `.mbox` (`is_mail`).
    NotMail,
    /// An `.mbox` whose first line is no `From ` line.
    NotMbox,
    /// An `.mbox` larger than `max` (`MAX_MBOX_BYTES`): none of it is read.
    FileTooLarge {
        /// The cap.
        max: u64,
    },
    /// The file holds more than `max` (`MAX_MESSAGES`) messages; those after them were not read.
    /// The iteration ends.
    TooManyMessages {
        /// The cap.
        max: usize,
    },
    /// A message larger than `max` (`MAX_MESSAGE_BYTES`), which was not read. The iteration goes
    /// on to the next message.
    MessageTooLarge {
        /// The message.
        at: At,
        /// The cap.
        max: usize,
    },
    /// A message that stops before it is whole, as a file cut short does: the mailbox ends inside
    /// a line, a multipart body has no closing boundary, or a base64 body stops inside a group of
    /// four characters. The iteration goes on.
    Truncated {
        /// The message.
        at: At,
        /// What is missing, in words the page shows.
        what: &'static str,
    },
    /// A message that does not decode as its headers say: no header fields, a multipart body
    /// with no boundary or no parts, base64 that is not, parts nested past `MAX_DEPTH`. The
    /// iteration goes on.
    Undecodable {
        /// The message.
        at: At,
        /// What is wrong, in words the page shows.
        what: &'static str,
    },
}

impl fmt::Display for MailError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "the file could not be read: {e}"),
            Self::NotMail => f.write_str("not an .eml or .mbox file"),
            Self::NotMbox => f.write_str("not a mailbox: its first line is no \"From \" line"),
            Self::FileTooLarge { max } => {
                write!(f, "the mailbox is larger than the {} read", size(*max))
            }
            Self::TooManyMessages { max } => write!(
                f,
                "the mailbox holds more than {max} messages; those after the first {max} were \
                 not read"
            ),
            Self::MessageTooLarge { at, max } => write!(
                f,
                "{at} is larger than the {} a message may be, and was not read",
                size(*max as u64)
            ),
            Self::Truncated { at, what } => write!(f, "{at} is cut short: {what}"),
            Self::Undecodable { at, what } => write!(f, "{at} does not decode: {what}"),
        }
    }
}

impl std::error::Error for MailError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for MailError {
    fn from(e: io::Error) -> MailError {
        MailError::Io(e)
    }
}

/// `bytes` as an error writes a cap: "64 MiB", "4 GiB".
fn size(bytes: u64) -> String {
    match bytes {
        b if b >= 1 << 30 && b.is_multiple_of(1 << 30) => format!("{} GiB", b >> 30),
        b if b >= 1 << 20 && b.is_multiple_of(1 << 20) => format!("{} MiB", b >> 20),
        b => format!("{b} bytes"),
    }
}

/// Whether `path` names what `messages` reads: `.eml` or `.mbox`, in any case, or a file named
/// `mbox`.
pub fn is_mail(path: &Path) -> bool {
    mailbox(path).is_some()
}

/// Whether `path` names a mailbox (`.mbox`, or `mbox` alone, as mail apps name the file in an
/// export's folder) or one message (`.eml`); `None` for anything else.
fn mailbox(path: &Path) -> Option<bool> {
    if path.file_name()? == MBOX {
        return Some(true);
    }
    let extension = path.extension()?.to_str()?;
    match extension.to_ascii_lowercase().as_str() {
        "mbox" => Some(true),
        "eml" => Some(false),
        _ => None,
    }
}

/// The file that holds the messages in the folder some mail apps export a mailbox as:
/// `Receipts.mbox/mbox`.
const MBOX: &str = "mbox";

/// The messages of the `.eml` or `.mbox` file at `path`, or of the `mbox` file in it when it is a
/// folder, in file order, each `Ok` with its text
/// or `Err` with why it was not read, read one by one as they are asked for. With `since`, a
/// message whose `Date` is a day before it, as the date is written, is left out; one whose date
/// does not read is kept, as nothing says it is older.
///
/// Refused before any message: a path that is no `.eml` or `.mbox` plain file, one that cannot be
/// opened, a mailbox over `MAX_MBOX_BYTES` or whose first line is no `From ` line. A message over
/// `MAX_MESSAGE_BYTES`, cut short or undecodable is an `Err` item and the next one is read; an
/// I/O error, the mailbox growing past its cap while read, or more than `MAX_MESSAGES` messages
/// is the last item.
///
/// A mailbox's messages start at `From ` lines as mboxrd writes them: after a blank line and with
/// a sender and an asctime date, "From 1797@xxx Thu Apr 25 14:46:11 +0000 2024". Any other body
/// line that starts with "From " stays in the body, whether the writer quoted it as ">From "
/// (read back as "From ") or not; only an unquoted one shaped like that date, after a blank line,
/// would start a message.
// ponytail: the caller checks the path, as ask_docs's `visible` does, before it gets here; this
// reads any plain file it is given
pub fn messages(path: &Path, since: Option<NaiveDate>) -> Result<Messages, MailError> {
    open(path, since, LIMITS)
}

/// `messages` under `limits`.
fn open(path: &Path, since: Option<NaiveDate>, limits: Limits) -> Result<Messages, MailError> {
    let mbox = mailbox(path).ok_or(MailError::NotMail)?;
    let mut opened = Cow::Borrowed(path);
    let mut meta = fs::metadata(path)?;
    if mbox && meta.is_dir() {
        opened = Cow::Owned(path.join(MBOX));
        meta = fs::metadata(&opened).map_err(|_| MailError::NotMail)?;
    }
    if !meta.is_file() {
        return Err(MailError::NotMail);
    }
    if mbox && meta.len() > limits.mbox {
        return Err(MailError::FileTooLarge { max: limits.mbox });
    }
    // One byte past the cap, to tell a file at it from one over it: a message is the whole of an
    // `.eml`, so one over its cap is not read further.
    let cap = match mbox {
        true => limits.mbox,
        false => limits.message as u64,
    };
    let mut lines = BufReader::new(File::open(&opened)?).take(cap.saturating_add(1));
    let mut line = Vec::new();
    let mut more = true;
    if mbox {
        match read_line(&mut lines, &mut line, limits.message)? {
            0 => more = false,
            _ if !is_from_line(&line) => return Err(MailError::NotMbox),
            _ => {}
        }
    }
    Ok(Messages {
        file: path.to_owned(),
        since,
        limits,
        mbox,
        lines,
        line,
        more,
        n: 0,
        done: false,
    })
}

/// The messages of one mail file (`messages`).
#[derive(Debug)]
pub struct Messages {
    /// The file, as `messages` was given it.
    file: PathBuf,
    /// Messages dated before this day are left out.
    since: Option<NaiveDate>,
    /// The caps.
    limits: Limits,
    /// An `.mbox`, not an `.eml`.
    mbox: bool,
    /// The file, one byte past its cap.
    lines: io::Take<BufReader<File>>,
    /// The line last read.
    line: Vec<u8>,
    /// Lines of another message may follow.
    more: bool,
    /// Messages read so far, those left out included.
    n: usize,
    /// No more items, after the last message or an error that ends the iteration.
    done: bool,
}

impl Iterator for Messages {
    type Item = Result<Mail, MailError>;

    fn next(&mut self) -> Option<Self::Item> {
        while !self.done {
            let raw = match self.next_raw() {
                Ok(Some(raw)) => raw,
                Ok(None) => break,
                Err(e) => {
                    self.done = true;
                    return Some(Err(e));
                }
            };
            if self.n == self.limits.messages {
                self.done = true;
                let max = self.limits.messages;
                return Some(Err(MailError::TooManyMessages { max }));
            }
            self.n += 1;
            if let Some(read) = self.read(&raw) {
                return Some(read);
            }
        }
        self.done = true;
        None
    }
}

/// One message's bytes as the file holds them.
#[derive(Debug, Default)]
struct Raw {
    /// The message, each line ending in `\n` (a file's `\r\n` too); its header alone once `over`.
    bytes: Vec<u8>,
    /// Bytes the file holds of it.
    size: usize,
    /// Larger than the cap.
    over: bool,
    /// The mailbox ends inside its last line.
    cut: bool,
}

impl Raw {
    /// Adds `line` to the message, which is `over` once it passes `cap` bytes.
    fn push(&mut self, line: &[u8], cap: usize) {
        self.size = self.size.saturating_add(line.len());
        if self.over {
            return;
        }
        if self.size > cap {
            self.over = true;
            // The header alone, for the message's id and date.
            let end = header_end(&self.bytes).unwrap_or(0);
            self.bytes.truncate(end);
            return;
        }
        match line.strip_suffix(b"\r\n") {
            Some(line) => {
                self.bytes.extend_from_slice(line);
                self.bytes.push(b'\n');
            }
            None => self.bytes.extend_from_slice(line),
        }
    }

    /// Drops the blank line a mailbox writes after each message.
    fn end_blank(&mut self) {
        if !self.over && self.bytes.ends_with(b"\n\n") {
            self.bytes.pop();
        }
    }
}

/// Where the header lines at the start of `bytes` end, their last `\n` included, when a blank
/// line ends them.
fn header_end(bytes: &[u8]) -> Option<usize> {
    if bytes.starts_with(b"\n") {
        return Some(0);
    }
    bytes.windows(2).position(|w| w == b"\n\n").map(|i| i + 1)
}

/// Reads one line into `line`, its `\n` included, or the first `cap + 1` bytes of a longer one,
/// so a file with no line breaks is never read whole; 0 at the end.
fn read_line(lines: &mut impl BufRead, line: &mut Vec<u8>, cap: usize) -> io::Result<usize> {
    line.clear();
    lines
        .by_ref()
        .take((cap as u64).saturating_add(1))
        .read_until(b'\n', line)
}

impl Messages {
    /// The next message's lines: up to the next `From ` line of a mailbox, or to the end.
    fn next_raw(&mut self) -> Result<Option<Raw>, MailError> {
        if !self.more {
            return Ok(None);
        }
        let cap = self.limits.message;
        let mut raw = Raw::default();
        // At the start of a line, and just after a blank one: where a `From ` line may stand.
        let (mut start, mut blank, mut first) = (true, false, true);
        loop {
            let got = read_line(&mut self.lines, &mut self.line, cap)?;
            if got == 0 {
                self.more = false;
                if self.mbox && self.lines.limit() == 0 {
                    // The mailbox grew past its cap while read.
                    let max = self.limits.mbox;
                    return Err(MailError::FileTooLarge { max });
                }
                if !self.mbox && raw.size == 0 {
                    return Ok(None);
                }
                raw.cut = self.mbox && !start;
                if self.mbox && blank {
                    raw.end_blank();
                }
                return Ok(Some(raw));
            }
            let line = self.line.as_slice();
            let whole = line.ends_with(b"\n");
            if self.mbox && start && blank && is_from_line(line) {
                raw.end_blank();
                return Ok(Some(raw));
            }
            // A message saved from a mailbox may keep its `From ` line.
            let skip = !self.mbox && first && is_from_line(line);
            first = false;
            if !skip {
                let quoted = self.mbox && start && is_quoted_from(line);
                raw.push(if quoted { &line[1..] } else { line }, cap);
            }
            blank = start && whole && matches!(line, b"\n" | b"\r\n");
            start = whole;
        }
    }

    /// The message `raw` as an item, `None` when `since` leaves it out.
    fn read(&self, raw: &Raw) -> Option<Result<Mail, MailError>> {
        let message = Entity::parse(&raw.bytes);
        let at = At {
            n: self.n,
            message_id: message
                .header("message-id")
                .map(one_line)
                .filter(|id| !id.is_empty()),
        };
        // Before anything is checked: an older message is no error, whatever is wrong with it.
        if let (Some(since), Some(day)) = (self.since, message.header("date").and_then(sent))
            && day < since
        {
            return None;
        }
        Some(self.mail(raw, &message, at))
    }

    /// The message `raw`, parsed as `message`, as a `Mail`.
    fn mail(&self, raw: &Raw, message: &Entity, at: At) -> Result<Mail, MailError> {
        if raw.over {
            let max = self.limits.message;
            return Err(MailError::MessageTooLarge { at, max });
        }
        if raw.cut {
            let what = "the mailbox ends inside its last line";
            return Err(MailError::Truncated { at, what });
        }
        if message.headers.is_empty() {
            let what = "it has no header fields";
            return Err(MailError::Undecodable { at, what });
        }
        let mut body = Body::default();
        if let Err(problem) = body.read(message, 0) {
            return Err(problem.at(at));
        }
        let mut text = String::new();
        for (name, key) in SHOWN {
            if let Some(value) = message.header(key) {
                // Writing to a String cannot fail.
                let _ = writeln!(text, "{name}: {}", one_line(&words(value)));
            }
        }
        text.push('\n');
        let texts: Vec<&str> = (body.texts.iter())
            .map(String::as_str)
            .filter(|t| !t.trim().is_empty())
            .collect();
        let shown = tidy(&texts.join("\n\n"));
        if !shown.is_empty() {
            text.push_str(&shown);
            text.push('\n');
        }
        let message_id = at.message_id.unwrap_or_else(|| {
            let hash = larch::bench::hex(&larch::bench::sha256(&raw.bytes));
            format!("sha256:{}", &hash[..16])
        });
        Ok(Mail {
            origin: Origin::Mail {
                file: self.file.clone(),
                message_id,
            },
            text,
            attachments: body.attachments,
        })
    }
}

/// Whether `line` is a mailbox's `From ` line: "From ", a sender, then a date as asctime writes
/// it, "Thu Apr 25 14:46:11 2024", with a zone before the year allowed, as Takeout writes "+0000".
fn is_from_line(line: &[u8]) -> bool {
    const WEEKDAYS: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let Some(rest) = line.strip_prefix(b"From ") else {
        return false;
    };
    let Ok(rest) = std::str::from_utf8(rest) else {
        return false;
    };
    let words: Vec<&str> = rest.split_ascii_whitespace().take(8).collect();
    let [_sender, weekday, month, day, time, after @ ..] = words.as_slice() else {
        return false;
    };
    let named = |names: &[&str], word: &str| names.iter().any(|n| n.eq_ignore_ascii_case(word));
    let digits = |s: &str, n: usize| s.len() == n && s.bytes().all(|b| b.is_ascii_digit());
    let clock: Vec<&str> = time.split(':').collect();
    named(&WEEKDAYS, weekday)
        && named(&MONTHS, month)
        && (digits(day, 1) || digits(day, 2))
        && (2..=3).contains(&clock.len())
        && clock.iter().all(|c| digits(c, 2))
        && after.iter().take(2).any(|year| digits(year, 4))
}

/// Whether `line` is a body line starting "From " that mboxrd quoted with one more `>`.
fn is_quoted_from(line: &[u8]) -> bool {
    let quotes = line.iter().take_while(|&&b| b == b'>').count();
    quotes > 0 && line[quotes..].starts_with(b"From ")
}

/// What a message could not be read for, before `Problem::at` says which message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Problem {
    /// `MailError::Truncated`.
    Truncated(&'static str),
    /// `MailError::Undecodable`.
    Undecodable(&'static str),
}

impl Problem {
    /// The error, about the message `at`.
    fn at(self, at: At) -> MailError {
        match self {
            Self::Truncated(what) => MailError::Truncated { at, what },
            Self::Undecodable(what) => MailError::Undecodable { at, what },
        }
    }
}

/// A message, or one part of it: its header fields and its body.
#[derive(Debug)]
struct Entity<'a> {
    /// Each field's name in lower case and its value, unfolded, in file order.
    headers: Vec<(String, String)>,
    /// What follows the blank line after the fields.
    body: &'a [u8],
}

impl<'a> Entity<'a> {
    /// The header fields `bytes` starts with, up to a blank line or a line that is no field (the
    /// first line of a body with no blank line before it), and the body after them.
    fn parse(bytes: &'a [u8]) -> Entity<'a> {
        let mut headers: Vec<(String, String)> = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            let end =
                (bytes[at..].iter().position(|&b| b == b'\n')).map_or(bytes.len(), |i| at + i);
            let line = &bytes[at..end];
            let next = (end + 1).min(bytes.len());
            if line.is_empty() {
                at = next;
                break;
            }
            if matches!(line[0], b' ' | b'\t')
                && let Some((_, value)) = headers.last_mut()
            {
                value.push_str(&String::from_utf8_lossy(line));
            } else if let Some(colon) = field_name(line) {
                let name = String::from_utf8_lossy(line[..colon].trim_ascii_end());
                let value = String::from_utf8_lossy(&line[colon + 1..]);
                headers.push((name.to_ascii_lowercase(), value.into_owned()));
            } else {
                break;
            }
            at = next;
        }
        Entity {
            headers,
            body: &bytes[at..],
        }
    }

    /// The first value of the field `name`, given in lower case.
    fn header(&self, name: &str) -> Option<&str> {
        (self.headers.iter()).find_map(|(n, v)| (n == name).then_some(v.as_str()))
    }

    /// Its `Content-Type`; text/plain when it has none or one that reads as no type (RFC 2045,
    /// 5.2).
    fn content_type(&self) -> ContentType {
        let value = self.header("content-type").unwrap_or("");
        let (mime, rest) = value.split_once(';').unwrap_or((value, ""));
        let mime = mime.trim().to_ascii_lowercase();
        let mime = match mime.split_once('/') {
            Some((kind, sub)) if !kind.is_empty() && !sub.is_empty() => mime,
            _ => "text/plain".into(),
        };
        ContentType {
            mime,
            params: params(rest),
        }
    }

    /// How its body is encoded for transport; `None` for an encoding this does not decode.
    fn transfer(&self) -> Option<Transfer> {
        let value = self.header("content-transfer-encoding").unwrap_or("");
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "7bit" | "8bit" | "binary" => Some(Transfer::Identity),
            "quoted-printable" => Some(Transfer::QuotedPrintable),
            "base64" => Some(Transfer::Base64),
            _ => None,
        }
    }

    /// What it is to the reader, by its `Content-Type` `ct`.
    fn part(&self, ct: &ContentType) -> Part {
        let disposition = self.header("content-disposition").unwrap_or("");
        let (kind, rest) = disposition.split_once(';').unwrap_or((disposition, ""));
        let attached = kind.trim().eq_ignore_ascii_case("attachment")
            || named(&ct.params, "name")
            || named(&params(rest), "filename");
        if attached {
            return Part::Attachment;
        }
        if ct.mime.starts_with("multipart/") {
            return Part::Multipart;
        }
        match (ct.mime.as_str(), self.transfer()) {
            ("text/plain", Some(_)) => Part::Text { html: false },
            ("text/html", Some(_)) => Part::Text { html: true },
            _ => Part::Attachment,
        }
    }
}

/// Where a header line's field name ends, at its `:`: printable ASCII but `:`, then blanks
/// allowed (RFC 5322's obsolete syntax).
fn field_name(line: &[u8]) -> Option<usize> {
    let colon = line.iter().position(|&b| b == b':')?;
    let name = line[..colon].trim_ascii_end();
    (!name.is_empty() && name.iter().all(|b| (33..=126).contains(b))).then_some(colon)
}

/// How a body is encoded for transport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Transfer {
    /// As written: 7bit, 8bit, binary.
    Identity,
    /// Quoted-printable.
    QuotedPrintable,
    /// base64.
    Base64,
}

/// What a part is to the reader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    /// A body to read: text/plain, or text/html when `html`.
    Text {
        /// text/html.
        html: bool,
    },
    /// Parts of its own.
    Multipart,
    /// Anything else: a file attached or named, an image, a forwarded message, a text in an
    /// encoding this does not decode. Counted, not read.
    Attachment,
}

/// A `Content-Type`: the type and subtype in lower case, and the parameters.
#[derive(Debug)]
struct ContentType {
    /// "text/plain".
    mime: String,
    /// `params`.
    params: Vec<(String, String)>,
}

impl ContentType {
    /// The value of the parameter `name`, given in lower case.
    fn param(&self, name: &str) -> Option<&str> {
        (self.params.iter()).find_map(|(n, v)| (n == name).then_some(v.as_str()))
    }
}

/// Whether `params` has the parameter `name`, whole or in RFC 2231's pieces (`name*0`).
fn named(params: &[(String, String)], name: &str) -> bool {
    (params.iter()).any(|(n, _)| {
        n.strip_prefix(name)
            .is_some_and(|r| r.is_empty() || r.starts_with('*'))
    })
}

/// The `name=value` parameters of a header value after its first `;`, names in lower case and
/// quoted values unquoted.
fn params(mut s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    loop {
        s = s.trim_start_matches(|c: char| c == ';' || c.is_whitespace());
        if s.is_empty() {
            return out;
        }
        let end = s.find(['=', ';']).unwrap_or(s.len());
        let name = s[..end].trim().to_ascii_lowercase();
        s = &s[end..];
        let mut value = String::new();
        if let Some(rest) = s.strip_prefix('=') {
            let rest = rest.trim_start();
            match rest.strip_prefix('"') {
                Some(quoted) => {
                    let mut end = quoted.len();
                    let mut chars = quoted.char_indices();
                    while let Some((i, c)) = chars.next() {
                        match c {
                            '\\' => value.extend(chars.next().map(|(_, c)| c)),
                            '"' => {
                                end = i + 1;
                                break;
                            }
                            c => value.push(c),
                        }
                    }
                    s = &quoted[end..];
                }
                None => {
                    let end = rest.find(';').unwrap_or(rest.len());
                    value = rest[..end].trim().to_owned();
                    s = &rest[end..];
                }
            }
        }
        out.push((name, value));
    }
}

/// The text of a message's body, and its attachments.
#[derive(Debug, Default)]
struct Body {
    /// Each text part read, in order.
    texts: Vec<String>,
    /// Attachments counted.
    attachments: usize,
}

impl Body {
    /// Whether a line of the text read shows a sum.
    fn shows_sum(&self) -> bool {
        self.texts.iter().any(|t| shows_sum(t))
    }

    /// Reads `entity`, `depth` parts deep: a text part's text, an attachment counted, and of a
    /// multipart the best alternative, the root of related parts, the signed part of a
    /// signature, else every part in order.
    // ponytail: a forwarded message (message/rfc822) counts as an attachment; read it when
    // receipts come that way
    fn read(&mut self, entity: &Entity, depth: usize) -> Result<(), Problem> {
        let ct = entity.content_type();
        match entity.part(&ct) {
            Part::Attachment => self.attachments += 1,
            Part::Text { html } => {
                let bytes = match entity.transfer() {
                    Some(Transfer::QuotedPrintable) => Cow::Owned(quoted_printable(entity.body)),
                    Some(Transfer::Base64) => Cow::Owned(base64_body(entity.body)?),
                    _ => Cow::Borrowed(entity.body),
                };
                let text = charset_text(&bytes, ct.param("charset"));
                self.texts.push(if html { html_text(&text) } else { text });
            }
            Part::Multipart => {
                if depth == MAX_DEPTH {
                    return Err(Problem::Undecodable("its parts nest too deep"));
                }
                let boundary = (ct.param("boundary").filter(|b| !b.is_empty()))
                    .ok_or(Problem::Undecodable("a multipart part names no boundary"))?;
                let parts: Vec<Entity> = (split(entity.body, boundary)?.into_iter())
                    .map(Entity::parse)
                    .collect();
                let read: Vec<&Entity> = match ct.mime.as_str() {
                    "multipart/alternative" => {
                        let plain = best(&parts, true);
                        // A plain part that shows no sum may be blank, or say to open the other
                        // one: the other is read when it shows one, or the plain part nothing.
                        let other = best(&parts, false).filter(|_| plain.is_some());
                        if let (Some(plain), Some(other)) = (plain, other) {
                            let mut own = Body::default();
                            own.read(plain, depth + 1)?;
                            if !own.shows_sum() {
                                let blank = own.texts.iter().all(|t| t.trim().is_empty());
                                let mut better = Body::default();
                                match better.read(other, depth + 1) {
                                    Ok(()) if blank || better.shows_sum() => own = better,
                                    Err(e) if blank => return Err(e),
                                    _ => {}
                                }
                            }
                            self.texts.append(&mut own.texts);
                            self.attachments += own.attachments;
                            return Ok(());
                        }
                        plain.or(best(&parts, false)).into_iter().collect()
                    }
                    "multipart/related" | "multipart/signed" => parts.first().into_iter().collect(),
                    _ => parts.iter().collect(),
                };
                for part in read {
                    self.read(part, depth + 1)?;
                }
            }
        }
        Ok(())
    }
}

/// The alternative to read: with `plain` the last text/plain one, else the last multipart one
/// (which may hold one), else the last HTML one. RFC 2046 puts the plainest first, and the last of
/// a kind is the sender's best of it.
fn best<'p, 'a>(parts: &'p [Entity<'a>], plain: bool) -> Option<&'p Entity<'a>> {
    let kinds: Vec<Part> = parts.iter().map(|p| p.part(&p.content_type())).collect();
    let last = |want: Part| {
        (parts.iter().zip(&kinds).rev())
            .find(|(_, kind)| **kind == want)
            .map(|(part, _)| part)
    };
    match plain {
        true => last(Part::Text { html: false }),
        false => last(Part::Multipart).or_else(|| last(Part::Text { html: true })),
    }
}

/// The parts of a multipart body between its `--boundary` lines, without the preamble before the
/// first or the epilogue after the closing `--boundary--` (RFC 2046, 5.1.1). The line break before
/// a boundary line is the boundary's, not the part's.
fn split<'a>(body: &'a [u8], boundary: &str) -> Result<Vec<&'a [u8]>, Problem> {
    let dashes = format!("--{boundary}");
    let mut parts = Vec::new();
    let mut open: Option<usize> = None;
    let mut at = 0;
    while at < body.len() {
        let end = (body[at..].iter().position(|&b| b == b'\n')).map_or(body.len(), |i| at + i);
        if let Some(rest) = body[at..end].strip_prefix(dashes.as_bytes()) {
            let close = rest.starts_with(b"--");
            let rest = if close { &rest[2..] } else { rest };
            if rest.iter().all(u8::is_ascii_whitespace) {
                if let Some(start) = open {
                    parts.push(&body[start..at.saturating_sub(1).max(start)]);
                }
                if close {
                    return Ok(parts);
                }
                open = Some((end + 1).min(body.len()));
            }
        }
        at = end + 1;
    }
    Err(match open {
        None => Problem::Undecodable("no part starts with the boundary its header names"),
        Some(_) => Problem::Truncated("its last part has no closing boundary"),
    })
}

/// A quoted-printable body decoded (RFC 2045, 6.7): `=XX` becomes its byte, a `=` that ends a
/// line joins it to the next, and blanks at the end of a line, which transport may add, go. A `=`
/// that starts no escape stays as written.
fn quoted_printable(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len());
    for line in body.split_inclusive(|&b| b == b'\n') {
        let broken = line.ends_with(b"\n");
        let line = line.trim_ascii_end();
        let (line, soft) = match line.strip_suffix(b"=") {
            Some(line) => (line, true),
            None => (line, false),
        };
        let mut i = 0;
        while i < line.len() {
            match (line[i], line.get(i + 1..i + 3).and_then(hex_byte)) {
                (b'=', Some(byte)) => {
                    out.push(byte);
                    i += 3;
                }
                (byte, _) => {
                    out.push(byte);
                    i += 1;
                }
            }
        }
        if broken && !soft {
            out.push(b'\n');
        }
    }
    out
}

/// The byte two hex digits write, in either case.
fn hex_byte(pair: &[u8]) -> Option<u8> {
    if !pair.iter().all(u8::is_ascii_hexdigit) {
        return None;
    }
    u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()
}

/// A base64 body decoded, characters outside the alphabet skipped (RFC 2045, 6.8). Mail pads
/// base64 to groups of four characters, so one that stops inside a group was cut.
fn base64_body(body: &[u8]) -> Result<Vec<u8>, Problem> {
    let text: Vec<u8> = (body.iter().copied())
        .filter(|&b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
        .collect();
    if !text.len().is_multiple_of(4) {
        return Err(Problem::Truncated(
            "its base64 text stops inside a group of four characters",
        ));
    }
    (BASE64.decode(&text)).map_err(|_| Problem::Undecodable("its base64 text does not decode"))
}

/// `bytes` as text in `charset`, by its label as the WHATWG Encoding Standard reads it; UTF-8
/// when it names none, one this does not know, or US-ASCII, as mail labelled ASCII is often
/// UTF-8, and UTF-8 reads ASCII alike. A byte order mark at the start goes, and a byte that does
/// not decode becomes U+FFFD.
fn charset_text(bytes: &[u8], charset: Option<&str>) -> String {
    let label = charset.unwrap_or("").trim();
    let ascii = label.eq_ignore_ascii_case("us-ascii") || label.eq_ignore_ascii_case("ascii");
    match Encoding::for_label(label.as_bytes()).filter(|_| !ascii) {
        Some(encoding) => encoding.decode_with_bom_removal(bytes).0.into_owned(),
        None => String::from_utf8_lossy(bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes))
            .into_owned(),
    }
}

/// A header value with its RFC 2047 encoded words, `=?charset?B?…?=` and `=?charset?Q?…?=`,
/// decoded. Blanks between two words go, and the bytes of adjacent words of one charset decode
/// together, as a character may be split between them; text that only looks like a word stays as
/// written.
fn words(value: &str) -> String {
    let mut out = String::new();
    // The words read so far in one run: their charset and bytes.
    let mut run: Option<(&str, Vec<u8>)> = None;
    let mut rest = value;
    while let Some(i) = rest.find("=?") {
        let Some((charset, bytes, len)) = encoded_word(&rest[i..]) else {
            flush(&mut run, &mut out);
            out.push_str(&rest[..i + 2]);
            rest = &rest[i + 2..];
            continue;
        };
        let gap = &rest[..i];
        if run.is_none() || !gap.trim().is_empty() {
            flush(&mut run, &mut out);
            out.push_str(gap);
        }
        match &mut run {
            Some((c, b)) if c.eq_ignore_ascii_case(charset) => b.extend(bytes),
            _ => {
                flush(&mut run, &mut out);
                run = Some((charset, bytes));
            }
        }
        rest = &rest[i + len..];
    }
    flush(&mut run, &mut out);
    out.push_str(rest);
    out
}

/// Writes the run of encoded words `run` holds to `out`, decoded, and empties it.
fn flush(run: &mut Option<(&str, Vec<u8>)>, out: &mut String) {
    if let Some((charset, bytes)) = run.take() {
        out.push_str(&charset_text(&bytes, Some(charset)));
    }
}

/// The encoded word `s` starts with: its charset (an RFC 2231 language after `*` dropped), its
/// bytes, and its length in `s`.
fn encoded_word(s: &str) -> Option<(&str, Vec<u8>, usize)> {
    let inner = s.strip_prefix("=?")?;
    let (charset, inner) = inner.split_once('?')?;
    let (encoding, inner) = inner.split_once('?')?;
    let end = inner.find('?')?;
    if !inner[end..].starts_with("?=") {
        return None;
    }
    let text = &inner[..end];
    if charset.is_empty()
        || charset.contains(char::is_whitespace)
        || text.contains(char::is_whitespace)
    {
        return None;
    }
    let bytes = match encoding {
        "B" | "b" => BASE64.decode(text).ok()?,
        "Q" | "q" => q_bytes(text.as_bytes()),
        _ => return None,
    };
    let charset = charset.split('*').next().unwrap_or(charset);
    let len = s.len() - inner.len() + end + 2;
    Some((charset, bytes, len))
}

/// An RFC 2047 Q word's bytes: `_` is a space, `=XX` a byte.
fn q_bytes(text: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        match (text[i], text.get(i + 1..i + 3).and_then(hex_byte)) {
            (b'=', Some(byte)) => {
                out.push(byte);
                i += 3;
            }
            (b'_', _) => {
                out.push(b' ');
                i += 1;
            }
            (byte, _) => {
                out.push(byte);
                i += 1;
            }
        }
    }
    out
}

/// `value` on one line: control characters, line breaks among them, as blanks, and blanks
/// collapsed, so a header cannot start a line of its own in the text.
fn one_line(value: &str) -> String {
    (value.split(|c: char| c.is_whitespace() || c.is_control()))
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// The day a `Date` header gives, in the zone it is written in; `None` when it does not read as
/// RFC 5322 writes dates.
fn sent(value: &str) -> Option<NaiveDate> {
    DateTime::parse_from_rfc2822(&one_line(value))
        .ok()
        .map(|d| d.date_naive())
}

/// `text` with its line breaks as `\n`, no control character but tabs, and no blanks at its end.
fn tidy(text: &str) -> String {
    let text = text.replace("\r\n", "\n");
    let kept: String = (text.chars())
        .filter_map(|c| match c {
            '\r' => Some('\n'),
            '\n' | '\t' => Some(c),
            c if c.is_control() => None,
            c => Some(c),
        })
        .collect();
    kept.trim_end().to_owned()
}

/// Elements that are not text a reader sees, skipped with what they hold.
const UNSEEN: [&str; 5] = ["head", "script", "style", "template", "title"];

/// Elements that start a line of their own.
const LINES: [&str; 29] = [
    "address",
    "article",
    "blockquote",
    "br",
    "caption",
    "center",
    "dd",
    "div",
    "dl",
    "dt",
    "footer",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "hr",
    "li",
    "main",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "tbody",
    "tr",
    "ul",
];

/// The text an HTML body shows, line by line: tags dropped, the content of `UNSEEN` elements and
/// comments too, a new line at each element of `LINES`, a space between table cells and between
/// two numbers only a tag parts, raised cents as decimals (`cents`), character references decoded,
/// blanks collapsed and blank lines dropped. A row of a receipt's table is one line.
fn html_text(html: &str) -> String {
    // Lower case in ASCII alone, so every byte offset into it is one into `html`.
    let lower = html.to_ascii_lowercase();
    let mut out = String::with_capacity(html.len() / 2);
    // The `UNSEEN` elements whose end tag is not in the rest of `html`, which is not looked for
    // again: a page of unclosed `<script>` tags is read once, not once a tag.
    let mut unclosed = [false; UNSEEN.len()];
    // Whether a tag, and a `<sup>` still open, stand between the text so far and what is next.
    let (mut parted, mut raised) = (false, false);
    let show = |out: &mut String, text: &str, parted: &mut bool, raised: bool| {
        let run = html_run(text);
        let digits = run.bytes().take_while(u8::is_ascii_digit).count();
        // Two numbers a page sets apart by their tags alone do not run together: the 49 and 99
        // of `<b>$49</b><i>99</i>` are not 4999.
        match raised && digits == 2 {
            true => out.push(RAISED),
            false if *parted && digits > 0 && out.ends_with(|c: char| c.is_ascii_digit()) => {
                out.push(' ');
            }
            false => {}
        }
        out.push_str(&run);
        *parted &= run.is_empty();
    };
    let mut at = 0;
    while let Some(i) = html[at..].find('<') {
        let lt = at + i;
        show(&mut out, &html[at..lt], &mut parted, raised);
        at = lt + 1;
        let tag = &lower[lt + 1..];
        if tag.starts_with("!--") {
            at = (lower[lt + 4..].find("-->")).map_or(html.len(), |e| lt + 4 + e + 3);
            continue;
        }
        let closing = tag.starts_with('/');
        let name_at = lt + 1 + usize::from(closing);
        let name_len = match lower[name_at..].starts_with(|c: char| c.is_ascii_alphabetic()) {
            true => (lower[name_at..].bytes())
                .take_while(u8::is_ascii_alphanumeric)
                .count(),
            false => 0,
        };
        if name_len == 0 && !tag.starts_with(['!', '?']) {
            // A `<` that starts no tag is text.
            out.push('<');
            continue;
        }
        let name = &lower[name_at..name_at + name_len];
        at = tag_end(html, name_at + name_len);
        if let Some(k) = UNSEEN.iter().position(|u| *u == name)
            && !closing
            && !unclosed[k]
        {
            // The whole name: `</header>` ends no `<head>`.
            let end = format!("</{name}");
            let ends = |&(e, _): &(usize, &str)| {
                !lower[at + e + end.len()..].starts_with(|c: char| c.is_ascii_alphanumeric())
            };
            match lower[at..].match_indices(&end).find(ends) {
                Some((e, _)) => at = tag_end(html, at + e + end.len()),
                None => unclosed[k] = true,
            }
        }
        // A `<wbr>` is a place to break a word, not a gap in it.
        parted |= name != "wbr";
        match name {
            "sup" => raised = !closing,
            "td" | "th" => out.push(' '),
            _ if LINES.contains(&name) => out.push('\n'),
            _ => {}
        }
    }
    show(&mut out, &html[at..], &mut parted, raised);
    (cents(&out).split('\n'))
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Marks two raised digits in what `html_text` has read so far, until `cents` has read them. No
/// text holds it: `html_run` drops control characters.
const RAISED: char = '\u{1}';

/// `text` with the raised digits after each `RAISED` as a reader sees them: the cents of the whole
/// sum before them, whose sign or code is on either side, as shops write prices
/// (`$49<sup>99</sup>`), written as decimals; and apart from what is before them when they are
/// not, as a note's number.
fn cents(text: &str) -> String {
    let mut parts = text.split(RAISED);
    let mut out = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        let shown = out.trim_end_matches(' ');
        let number = |c: char| c.is_ascii_digit() || matches!(c, ',' | '.');
        let at = shown.trim_end_matches(number).len();
        let (before, whole) = shown.split_at(at);
        let decimals = (whole.rfind([',', '.'])).is_some_and(|i| whole.len() - i != 4);
        let signed = currency_beside(before, &part[2..]);
        if signed && whole.ends_with(|c: char| c.is_ascii_digit()) && !decimals {
            // The separator the thousands do not use.
            let point = if whole.contains('.') { ',' } else { '.' };
            out.truncate(shown.len());
            out.push(point);
        } else if signed && whole.ends_with(['.', ',']) {
            out.truncate(shown.len());
        } else {
            out.push(' ');
        }
        out.push_str(part);
    }
    out
}

/// HTML text between two tags: its character references decoded, each blank a space, as an HTML
/// line break is one, and no control characters.
fn html_run(text: &str) -> String {
    (crate::web::extract::decode(text).chars())
        .map(|c| if c.is_whitespace() { ' ' } else { c })
        .filter(|c| !c.is_control())
        .collect()
}

/// The offset just past the `>` that ends the tag whose attributes start at `from`, a `>` inside
/// a quoted value not counted; the end of `html` when none does. A quote opens a value only after
/// `=`, so an apostrophe elsewhere in a tag does not hide the text after it.
fn tag_end(html: &str, from: usize) -> usize {
    let (mut quote, mut after) = (None, 0u8);
    for (i, &b) in html.as_bytes()[from..].iter().enumerate() {
        match (b, quote) {
            (b'"' | b'\'', None) if after == b'=' => quote = Some(b),
            (b, Some(q)) if b == q => quote = None,
            (b'>', None) => return from + i + 1,
            _ => {}
        }
        if !b.is_ascii_whitespace() {
            after = b;
        }
    }
    html.len()
}

#[cfg(test)]
mod tests;
