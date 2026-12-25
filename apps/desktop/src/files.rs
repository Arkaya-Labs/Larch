//! The files of a chat, shown beside it: which ones it has (what the agent wrote and what the user
//! attached) and one of them, read for the panel. A file is read only when it is opened, off the
//! UI thread, and one is held at a time; its lines are drawn as they scroll into view. A small text file can be
//! edited in place and saved, and an edit the app quits under is kept in the data folder; nothing
//! else here writes. Lines selected in a file, or a box drawn on a picture, can be added to the
//! next message.
// ponytail: no syntax colours and no file watcher. An open file is read again when a write_file
// ends or the window comes forward; colours need a highlighter, which the app does not carry yet.

use std::cell::Cell;
use std::io::{Read, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::SystemTime;

use gpui::{
    AnyElement, App, AppContext, Bounds, ClipboardItem, Context, Div, Entity, Focusable,
    FontWeight, InteractiveElement, IntoElement, ListHorizontalSizingBehavior, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, ObjectFit, ParentElement, Pixels, Point,
    PromptLevel, SharedString, Stateful, StatefulInteractiveElement, Styled, StyledImage,
    Subscription, UniformListScrollHandle, Window, canvas, div, img, prelude::FluentBuilder, px,
    uniform_list,
};
use larch_agent::folio::{self, Doc};

use crate::images;
use crate::input::{Submitted, TextInput};
use crate::logic;
use crate::pages::home_short;
use crate::select::{self, Key};
use crate::theme::{Theme, fade};
use crate::ui::*;

/// The most of a text file the panel reads and shows.
pub const MAX_TEXT: usize = 2 << 20;
/// The most characters of one line that are drawn: gpui shapes a line whole on the UI thread, which
/// takes seconds on a line of a megabyte (a minified JSON file). The line itself is kept whole.
const MAX_LINE: usize = 10_000;
/// A Markdown file this long or longer shows as its source: `ui::markdown` lays a text out whole
/// on every frame.
const MAX_MARKDOWN: usize = 64 << 10;
/// The file panel's width, and the room (the window less the sidebar) it needs beside a chat;
/// with less it lies over the chat.
const WIDTH: f32 = 480.;
pub const ROOM: f32 = 960.;
/// A line of the file, in the design's pixels.
const LINE: f32 = 20.;

/// A file of a chat: its full path, and whether the agent wrote it (else the user attached it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatFile {
    pub path: String,
    pub wrote: bool,
}

/// The file a write_file step wrote: its call ended well and names a full path, as every call
/// the user was asked about does (`larch_agent`'s `prepare_write`).
pub fn written(s: &Step) -> Option<&str> {
    let path = s.args.get("path")?.as_str()?;
    (s.name == "write_file" && s.st == StepState::Ok && Path::new(path).is_absolute())
        .then_some(path)
}

/// The file a saved chat's tool message says write_file wrote ("wrote 12 bytes to /a/b.py"),
/// since a saved chat keeps a call's result and not its arguments.
pub fn saved_write(content: &str) -> Option<&str> {
    let (n, path) = content.strip_prefix("wrote ")?.split_once(" bytes to ")?;
    let path = path.strip_suffix('\n').unwrap_or(path);
    (!n.is_empty()
        && n.bytes().all(|b| b.is_ascii_digit())
        && !path.contains('\n')
        && Path::new(path).is_absolute())
    .then_some(path)
}

/// The files written in `steps`, each once, in the order first written.
pub fn written_in(steps: &[Step]) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    for p in steps.iter().filter_map(written) {
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// A chat's files: what the agent wrote, in the order first written, then what the user attached
/// and the agent did not write over.
pub fn chat_files(items: &[Item], attached: &[String]) -> Vec<ChatFile> {
    let mut out: Vec<ChatFile> = Vec::new();
    let steps = items.iter().filter_map(|it| match it {
        Item::Steps(s) => Some(s),
        _ => None,
    });
    for path in steps.flat_map(|s| s.iter().filter_map(written)) {
        if !out.iter().any(|f| f.path == path) {
            out.push(ChatFile {
                path: path.to_owned(),
                wrote: true,
            });
        }
    }
    for path in attached {
        if !out.iter().any(|f| f.path == *path) {
            out.push(ChatFile {
                path: path.clone(),
                wrote: false,
            });
        }
    }
    out
}

/// What the panel shows of a file.
#[derive(Clone)]
pub enum Body {
    /// Its lines, and the index of the widest (the list is as wide as that one).
    Text {
        lines: Arc<Vec<SharedString>>,
        widest: usize,
    },
    /// A short Markdown file, drawn as a reply is.
    Markdown(String),
    Image(Arc<gpui::Image>),
    /// Why it is not shown.
    No(String),
}

/// A file read for the panel.
#[derive(Clone)]
pub struct Shown {
    pub path: String,
    /// The file's size on disk and when it last changed, as read.
    pub bytes: u64,
    pub modified: Option<SystemTime>,
    /// Only the first `MAX_TEXT` bytes are shown.
    pub cut: bool,
    /// The text is what Larch read from a document (a PDF's pages), not the file's own bytes.
    pub extracted: bool,
    /// A picture's width and height in its own pixels.
    pub dims: Option<(u32, u32)>,
    pub body: Body,
}

impl Shown {
    /// Whether the file on disk is no longer the one read.
    fn stale(&self) -> bool {
        let now = std::fs::metadata(&self.path).ok();
        now.as_ref().map(|m| m.len()) != Some(self.bytes)
            || now.and_then(|m| m.modified().ok()) != self.modified
    }

    /// The text as the panel shows it, for Copy; None for an image or a file not shown. It is
    /// what is shown and not the file's bytes: lines are joined with a line feed whatever ended
    /// them, there is no final line end, bytes that are not UTF-8 read as `U+FFFD`, and a file
    /// past `MAX_TEXT` gives its shown start. Joined when Copy is clicked, never per frame.
    fn text(&self) -> Option<String> {
        match &self.body {
            Body::Text { lines, .. } => Some(lines.join("\n")),
            Body::Markdown(t) => Some(t.clone()),
            Body::Image(_) | Body::No(_) => None,
        }
    }
}

/// `text` as the panel's lines, and the index of the widest by characters.
pub fn lines_of(text: &str) -> (Vec<SharedString>, usize) {
    let lines: Vec<SharedString> = text
        .strip_suffix('\n')
        .unwrap_or(text)
        .split('\n')
        .map(|l| SharedString::from(l.strip_suffix('\r').unwrap_or(l).to_owned()))
        .collect();
    let widest = (lines.iter().enumerate())
        .max_by_key(|(_, l)| l.chars().count())
        .map_or(0, |(i, _)| i);
    (lines, widest)
}

/// The part of line `l` that is drawn: its first `MAX_LINE` characters.
fn drawn(l: &str) -> &str {
    l.char_indices().nth(MAX_LINE).map_or(l, |(i, _)| &l[..i])
}

/// A selection's end `at` (a line and a byte in what is drawn of it) as a place in the line
/// itself: the end of a line drawn cut is the end of the whole line, so Copy and a quote take the
/// rest too.
fn in_line(lines: &[SharedString], at: (usize, usize)) -> (usize, usize) {
    match lines.get(at.0) {
        Some(l) if at.1 >= drawn(l).len() => (at.0, l.len().max(at.1)),
        _ => at,
    }
}

fn is_svg(p: &Path) -> bool {
    (p.extension().and_then(|e| e.to_str())).is_some_and(|e| e.eq_ignore_ascii_case("svg"))
}

fn is_markdown(p: &Path) -> bool {
    (p.extension().and_then(|e| e.to_str()))
        .is_some_and(|e| e.eq_ignore_ascii_case("md") || e.eq_ignore_ascii_case("markdown"))
}

/// Reads `path` for the panel. Never fails: what cannot be shown says why (`Body::No`).
pub fn read(path: &str) -> Shown {
    let p = Path::new(path);
    let meta = std::fs::metadata(p);
    let mut shown = Shown {
        path: path.to_owned(),
        bytes: meta.as_ref().map_or(0, |m| m.len()),
        modified: meta.as_ref().ok().and_then(|m| m.modified().ok()),
        cut: false,
        extracted: false,
        dims: None,
        body: Body::No(String::new()),
    };
    shown.body = match meta {
        Err(e) => Body::No(format!("Cannot read this file: {e}")),
        Ok(m) if m.is_dir() => Body::No("This is a folder.".into()),
        Ok(m) if !m.is_file() => Body::No(NOT_A_FILE.into()),
        Ok(_) if is_svg(p) => svg(p),
        Ok(_) if images::image_path(p) => picture(p),
        Ok(_) => match bounded(p, MAX_TEXT) {
            Err(e) => Body::No(unread(e)),
            Ok((bytes, cut)) => {
                shown.cut = cut;
                text_body(p, bytes, cut)
            }
        },
    };
    if let Body::Image(i) = &shown.body {
        // The header alone: the picture is decoded when it is drawn.
        shown.dims = image::ImageReader::new(std::io::Cursor::new(&i.bytes))
            .with_guessed_format()
            .ok()
            .and_then(|r| r.into_dimensions().ok());
    }
    shown
}

/// What the panel says of a pipe, a device or a socket, which it never opens to read.
const NOT_A_FILE: &str = "This is not an ordinary file, so it is not opened.";

/// The first `most` bytes of the regular file at `p`, and whether it has more. Never more than
/// `most` + 1 bytes are read, however the file grows meanwhile, and only a regular file is read:
/// a pipe or a device (or a link to one) would hold the reading thread for good. Checked before
/// the open, which itself waits on a pipe, and again on the opened file, which may be another
/// than the one checked.
// ponytail: a file swapped for a pipe between the check and the open still blocks that one read;
// closing that needs a non-blocking open (O_NONBLOCK), which std does not offer across platforms.
pub fn bounded(p: &Path, most: usize) -> std::io::Result<(Vec<u8>, bool)> {
    let special = || std::io::Error::new(std::io::ErrorKind::InvalidInput, NOT_A_FILE);
    if !std::fs::metadata(p)?.is_file() {
        return Err(special());
    }
    let file = std::fs::File::open(p)?;
    if !file.metadata()?.is_file() {
        return Err(special());
    }
    let mut bytes = Vec::new();
    file.take(most as u64 + 1).read_to_end(&mut bytes)?;
    let cut = bytes.len() > most;
    bytes.truncate(most);
    Ok((bytes, cut))
}

/// Why `p` could not be read, as the panel says it.
fn unread(e: std::io::Error) -> String {
    if e.kind() == std::io::ErrorKind::InvalidInput && e.to_string() == NOT_A_FILE {
        NOT_A_FILE.into()
    } else {
        format!("Cannot read this file: {e}")
    }
}

/// What `text_body` says of a file that is not text; `Ecl::open_file` then asks the core for the
/// text it read from the document, if it is one of the chat's.
const NOT_TEXT: &str = "This file is not text, so it cannot be shown here.";

fn text_body(p: &Path, mut bytes: Vec<u8>, cut: bool) -> Body {
    // A PDF need not hold a zero byte early on, and its bytes are never what to read.
    if bytes.starts_with(b"%PDF-") || bytes[..bytes.len().min(8192)].contains(&0) {
        return Body::No(NOT_TEXT.into());
    }
    // A cut may fall inside a line, or inside a character: the last whole line ends the view.
    if cut && let Some(end) = bytes.iter().rposition(|b| *b == b'\n') {
        bytes.truncate(end);
    }
    let text = String::from_utf8_lossy(&bytes).into_owned();
    if is_markdown(p) && !cut && text.len() < MAX_MARKDOWN {
        return Body::Markdown(text);
    }
    let (lines, widest) = lines_of(&text);
    Body::Text {
        lines: Arc::new(lines),
        widest,
    }
}

/// The files of the chat that the core would name `name` as documents: an attached file goes by
/// its own name, and one in an attached folder by its path from there, after the folder's own
/// name when more than that folder is attached (`ask_docs::documents`).
fn files_named(attached: &[String], name: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for a in attached.iter().map(Path::new) {
        let own = a.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !a.is_dir() {
            out.extend((own == name).then(|| a.to_owned()));
            continue;
        }
        let under = name.strip_prefix(own).and_then(|n| n.strip_prefix('/'));
        for rel in [Some(name), under].into_iter().flatten() {
            let file = a.join(rel.split('/').collect::<PathBuf>());
            out.extend(file.is_file().then_some(file));
        }
    }
    // A folder and a file in it, both attached, name one file.
    out.sort();
    out.dedup();
    out
}

/// The document of the chat that is the file at `path`; None when that is not certain, so that
/// one file's text never shows as another's. A `Doc` has no path, only a name, so exactly one
/// must have the file's name and that name must fit no other file. The core also keeps the name
/// a document was first read by, whatever is attached now, so the bytes must be the same too.
fn document<'a>(docs: &'a [Doc], attached: &[String], path: &str) -> Option<&'a Doc> {
    let path = Path::new(path);
    let mut named = (docs.iter()).filter_map(|d| {
        let files = files_named(attached, &d.name);
        files.iter().any(|f| f == path).then_some((d, files.len()))
    });
    let (doc, 1) = named.next()? else {
        return None;
    };
    // Listed twice, by a folder and by itself, it is one document still.
    let one = named.all(|(d, _)| d.index == doc.index);
    (one && folio::sha(path).is_ok_and(|s| s == doc.sha256)).then_some(doc)
}

fn picture(p: &Path) -> Body {
    let read = bounded(p, images::MAX_BYTES)
        .map_err(unread)
        .and_then(|(bytes, cut)| match cut {
            true => Err("That image is larger than 32 MB.".into()),
            false => images::readable(bytes),
        })
        .and_then(|(bytes, format)| {
            if bytes.len() > images::MAX_BYTES {
                return Err("That image is larger than 32 MB.".into());
            }
            images::whole(format, bytes)
        });
    match read {
        Ok(i) => Body::Image(i),
        Err(e) => Body::No(e),
    }
}

/// The longer side of a drawn SVG, in pixels: sharp in the panel on a 2x screen.
const SVG_SIDE: f32 = 1600.;

/// An SVG drawn as a picture. Larger than `MAX_TEXT` it is not read.
fn svg(p: &Path) -> Body {
    let drawn = bounded(p, MAX_TEXT).map_err(unread).and_then(|(b, cut)| {
        if cut {
            return Err("This drawing is larger than 2 MB, so it is not shown here.".into());
        }
        draw_svg(&b).map_err(|e| format!("This drawing cannot be shown: {e}"))
    });
    match drawn {
        Ok(png) => Body::Image(Arc::new(gpui::Image::from_bytes(
            gpui::ImageFormat::Png,
            png,
        ))),
        Err(e) => Body::No(e),
    }
}

/// `data`, an SVG, drawn as a PNG with its longer side `SVG_SIDE` at most. Drawn here and not by
/// gpui's `img`, which swaps a drawing's red and blue (0.2.2 skips the swap its other formats
/// get) and draws it at its own size, soft when the panel is larger. A file the drawing names
/// is not read: only what the SVG itself holds is drawn.
// ponytail: pictures inside a drawing do not show (resvg's raster-images is off, as in gpui).
fn draw_svg(data: &[u8]) -> Result<Vec<u8>, String> {
    use resvg::{tiny_skia, usvg};
    // The system's fonts, for a drawing's words; read once, on the first drawing opened.
    static FONTS: std::sync::OnceLock<Arc<usvg::fontdb::Database>> = std::sync::OnceLock::new();
    let fonts = FONTS.get_or_init(|| {
        let mut db = usvg::fontdb::Database::new();
        db.load_system_fonts();
        Arc::new(db)
    });
    let mut options = usvg::Options {
        fontdb: fonts.clone(),
        ..Default::default()
    };
    options.image_href_resolver.resolve_string = Box::new(|_, _| None);
    let tree = usvg::Tree::from_data(data, &options).map_err(|e| e.to_string())?;
    let size = tree.size();
    // At most four times its own size: an icon stays an icon.
    let scale = (SVG_SIDE / size.width().max(size.height())).min(4.);
    let (w, h) = (size.width() * scale, size.height() * scale);
    let mut pixmap = tiny_skia::Pixmap::new(w.ceil() as u32, h.ceil() as u32)
        .ok_or("it has no size".to_owned())?;
    resvg::render(
        &tree,
        tiny_skia::Transform::from_scale(scale, scale),
        &mut pixmap.as_mut(),
    );
    let rgba: Vec<u8> = (pixmap.pixels().iter())
        .flat_map(|p| {
            let c = p.demultiply();
            [c.red(), c.green(), c.blue(), c.alpha()]
        })
        .collect();
    let image = image::RgbaImage::from_raw(pixmap.width(), pixmap.height(), rgba)
        .ok_or("it has no size".to_owned())?;
    let mut png = Vec::new();
    image
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| e.to_string())?;
    Ok(png)
}

/// The text of `lines` between two ends of a selection, each a line and a byte in it: what Copy
/// takes from an open file, whichever of its lines are on screen.
pub fn picked(lines: &[SharedString], from: (usize, usize), to: (usize, usize)) -> String {
    let cut = |n: usize, at: usize| {
        let l = lines.get(n).map_or("", |l| l.as_ref());
        let mut at = at.min(l.len());
        while !l.is_char_boundary(at) {
            at -= 1;
        }
        (l, at)
    };
    let (first, a) = cut(from.0, from.1);
    let (last, b) = cut(to.0, to.1);
    if from.0 == to.0 {
        return first[a..b.max(a)].to_owned();
    }
    let mut out = first[a..].to_owned();
    for l in lines.iter().take(to.0).skip(from.0 + 1) {
        out.push('\n');
        out.push_str(l);
    }
    out.push('\n');
    out.push_str(&last[..b]);
    out
}

/// Bytes as "812 B", "3.4 KB" or "1.2 MB".
pub fn size(b: u64) -> String {
    match b {
        0..1024 => format!("{b} B"),
        1024..1_048_576 => format!("{:.1} KB", b as f64 / 1024.),
        _ => format!("{:.1} MB", b as f64 / 1_048_576.),
    }
}

/// `name` in `n` characters at most: a longer one keeps its start and its end (the extension)
/// around an ellipsis. gpui's own cut draws no ellipsis, so a name is fitted before it is drawn.
pub fn middle(name: &str, n: usize) -> String {
    let len = name.chars().count();
    if len <= n {
        return name.to_owned();
    }
    let end = (n / 3).min(8);
    let start: String = name.chars().take(n - 1 - end).collect();
    let end: String = name.chars().skip(len - end).collect();
    format!("{start}…{end}")
}

/// `path` in `n` characters at most: a longer one keeps its end, from a whole folder's name where
/// one fits, after an ellipsis.
pub fn tail(path: &str, n: usize) -> String {
    let len = path.chars().count();
    if len <= n {
        return path.to_owned();
    }
    let kept: String = path.chars().skip(len - (n - 1)).collect();
    let whole = kept.find(['/', '\\']).map_or(&*kept, |i| &kept[i..]);
    format!("…{whole}")
}

/// A file's extension for its badge: lower case, at most four letters ("py", "json"), or "file".
fn badge(path: &str) -> String {
    let ext = Path::new(path).extension().and_then(|e| e.to_str());
    match ext {
        Some(e) if !e.is_empty() && e.len() <= 4 => e.to_ascii_lowercase(),
        _ => "file".into(),
    }
}

/// The folder `path` is in, with the home folder written `~`.
fn folder(path: &str) -> String {
    let parent = Path::new(path).parent().and_then(|p| p.to_str());
    home_short(parent.unwrap_or(""))
}

/// The largest file the panel edits. The editor is the app's text field, which lays its whole
/// text out on every frame: a 238 KB file of 3,800 lines took 1.3 s of CPU to open and 50 ms a
/// key (release build, software renderer), so the limit is a quarter of that. Past it a file is
/// for a code editor, and the panel still shows it. Revisit if the field learns to lay out only
/// the rows in view.
pub const MAX_EDIT: u64 = 64 << 10;

/// The file being edited in the panel.
pub struct Edit {
    /// Which edit this is. A save or a reload that ends late is taken only by the edit that
    /// began it, not by a later one of the same path.
    id: u64,
    path: String,
    /// The file's lines end in CR LF, which a save puts back; the editor holds LF alone.
    crlf: bool,
    /// The text as loaded or last saved: the editor's text differs while there are changes.
    was: String,
    saving: bool,
    /// The file changed on disk under the edit; the panel asks which to keep.
    conflict: bool,
}

impl Edit {
    /// `text`, of the editor, as the file holds it: with the line endings it was loaded with.
    fn on_disk(&self, text: &str) -> String {
        if self.crlf {
            text.replace('\n', "\r\n")
        } else {
            text.to_owned()
        }
    }

    /// Takes the file as just read again (`load_edit`) in place of what was typed, and gives the
    /// editor's new text. A file that can no longer be loaded changes nothing: what was typed
    /// stays, still unsaved, with the choice still asked.
    fn reload(&mut self, loaded: Result<(String, bool), String>) -> Result<String, String> {
        let (text, crlf) = loaded?;
        (self.was, self.crlf, self.conflict) = (text.clone(), crlf, false);
        Ok(text)
    }
}

/// `text` with its lines ending in LF, and whether they ended in CR LF. A text that mixes the two,
/// or has a CR alone, is refused: a save could not put its endings back as they were.
pub fn endings(text: String) -> Result<(String, bool), String> {
    let (lf, crlf) = (text.matches('\n').count(), text.matches("\r\n").count());
    if text.matches('\r').count() != crlf || (crlf != 0 && crlf != lf) {
        return Err("This file mixes line endings, so it cannot be edited here.".into());
    }
    Ok(if crlf == 0 {
        (text, false)
    } else {
        (text.replace("\r\n", "\n"), true)
    })
}

/// Reads `path` whole for the editor: exact UTF-8 text of at most `MAX_EDIT` bytes, so a save
/// writes back nothing the file did not hold.
pub fn load_edit(path: &str) -> Result<(String, bool), String> {
    // Bounded, and of a regular file only, as every read here is.
    let (bytes, cut) = bounded(Path::new(path), MAX_EDIT as usize).map_err(unread)?;
    if cut {
        return Err("This file is too large to edit here.".into());
    }
    let text = (String::from_utf8(bytes).ok().filter(|t| !t.contains('\0')))
        .ok_or("This file is not plain UTF-8 text, so it cannot be edited here.")?;
    endings(text)
}

/// The folder in the data folder that keeps the edits a quit left unsaved.
const UNSAVED: &str = "unsaved";

/// Writes `text`, an edit of the file at `path` that was never saved, to a file of its own in
/// the data folder. The user's file is not touched: they never said to save. Theirs alone to
/// read, as it may hold what the file's own permissions kept from others.
fn keep_unsaved(data: &Path, path: &str, text: &str) -> std::io::Result<()> {
    let dir = data.join(UNSAVED);
    std::fs::create_dir_all(&dir)?;
    // The name's end, with the extension: a long name after the date may be longer than allowed.
    let name = logic::base_name(path);
    let skip = name.chars().count().saturating_sub(50);
    let name: String = name.chars().skip(skip).collect();
    let at = chrono::Local::now().format("%Y-%m-%d-%H%M%S%3f");
    let mut options = std::fs::File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(dir.join(format!("{at}-{name}")))?;
    file.write_all(text.as_bytes())?;
    // The computer may be shutting down.
    file.sync_all()
}

/// The newest edit that a quit left unsaved (`keep_unsaved`). Every start tells of it until the
/// user moves or deletes the file, since a toast is easily missed.
pub fn unsaved_edit(data: &Path) -> Option<PathBuf> {
    let files = std::fs::read_dir(data.join(UNSAVED)).ok()?.flatten();
    // By its date, which leaves out what a file manager puts in a folder it shows.
    let dated = |name: &str| name.starts_with(|c: char| c.is_ascii_digit());
    (files.filter(|f| dated(&f.file_name().to_string_lossy())))
        .map(|f| f.path())
        .max()
}

/// Whether a quit has something to ask first (`Ecl::asks_to_end`): the window then comes forward
/// and asks, and quits on a yes. For a Quit that reached no window, as with it minimised.
pub fn quit_asks(cx: &mut App) -> bool {
    let windows = cx.windows().into_iter();
    windows.filter_map(|w| w.downcast::<Ecl>()).any(|w| {
        let asks = w.update(cx, |s, w, cx| {
            let asks = s.asks_to_end(cx);
            if asks {
                w.activate_window();
                s.ask_to_end("Quit", w, cx, |_, cx| cx.quit());
            }
            asks
        });
        asks.unwrap_or(false)
    })
}

/// The editor's colours: light ink and a gold caret on the night sky, as the lines are shown.
pub fn editor_theme(th: &Theme) -> Theme {
    Theme {
        ink: th.code_ink,
        ink3: fade(th.code_ink, 0.5).into(),
        accent: th.gold,
        ..*th
    }
}

/// The most parts of files one message carries, and the most text in one of them.
pub const MAX_QUOTES: usize = 8;
pub const MAX_QUOTE: usize = 16_000;

/// What opens a quote in a message's text, with the version of its form. Typed text that begins
/// with it is marked as the user's own before it is sent (`own_text`), so only what `Quote::sent`
/// wrote reads back as a quote.
const QUOTE: &str = "[larch-quote 1] ";

/// A part of a file the user picked in the panel to go with their next message.
///
/// `text` is the part as the panel showed it, which is what the user picked: of a text file, the
/// file's own characters, with each line's ending as one LF, the file's last line ending left
/// out, and bytes that are not UTF-8 shown as U+FFFD; of a laid-out Markdown page or a
/// document, the words as laid out, not the source. Within that it is exact: blank lines and
/// spaces at either end are kept.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Quote {
    pub path: String,
    /// The first and last line picked, counted from 1; None for text picked from a laid-out page.
    pub lines: Option<(usize, usize)>,
    pub text: String,
}

impl Quote {
    /// The quote in a few words, fitted to the chip that shows it: `totals.py · lines 13–20`.
    pub fn label(&self) -> String {
        let name = middle(logic::base_name(&self.path), 28);
        match self.lines {
            Some((a, b)) if a == b => format!("{name} · line {a}"),
            Some((a, b)) => format!("{name} · lines {a}–{b}"),
            None => name,
        }
    }

    /// The quote as the message carries it, ahead of what the user typed: `QUOTE`, then on the
    /// same line a JSON object with the file's full path, the lines and the text's length in
    /// bytes, then the text in a fence longer than any run of backticks in it. The path is a JSON
    /// string, so no name (one with a newline, or that ends like a line number) reads as
    /// anything else; the length, not the fence, says where the text ends.
    pub fn sent(&self) -> String {
        let longest = (self.text.split(|c| c != '`').map(str::len).max()).unwrap_or(0);
        let fence = "`".repeat(longest.max(2) + 1);
        // Written out, so the order of its parts is this one whatever serde_json is built with.
        let path = serde_json::Value::from(self.path.as_str());
        let lines = match self.lines {
            Some((a, b)) => format!("[{a},{b}]"),
            None => "null".into(),
        };
        format!(
            "{QUOTE}{{\"path\":{path},\"lines\":{lines},\"bytes\":{}}}\n{fence}\n{}\n{fence}\n\n",
            self.text.len(),
            self.text
        )
    }

    /// The quote at the start of `text`, exactly as `sent` wrote it, and what follows it. Anything
    /// else is not a quote: a path that is not full, a length past `MAX_QUOTE` or past the text,
    /// lines that are not a range, or a fence that does not close right after the text.
    fn leading(text: &str) -> Option<(Quote, &str)> {
        let (head, rest) = text.strip_prefix(QUOTE)?.split_once('\n')?;
        let head: serde_json::Value = serde_json::from_str(head).ok()?;
        let path = head.get("path")?.as_str()?;
        let bytes = usize::try_from(head.get("bytes")?.as_u64()?).ok()?;
        let lines = match head.get("lines")? {
            serde_json::Value::Null => None,
            pair => {
                let n = |i| usize::try_from(pair.get(i)?.as_u64()?).ok();
                let (a, b) = (n(0)?, n(1)?);
                if pair.as_array()?.len() != 2 || a == 0 || b < a {
                    return None;
                }
                Some((a, b))
            }
        };
        let (fence, rest) = rest.split_once('\n')?;
        if !Path::new(path).is_absolute()
            || bytes > MAX_QUOTE
            || fence.len() < 3
            || fence.bytes().any(|b| b != b'`')
        {
            return None;
        }
        let quoted = rest.get(..bytes)?;
        let after = rest[bytes..].strip_prefix('\n')?.strip_prefix(fence)?;
        // A blank line parts the quote from what follows; a message saved with its end trimmed
        // may end at the fence.
        let after = match after {
            "" | "\n" => "",
            more => more.strip_prefix("\n\n")?,
        };
        let quote = Quote {
            path: path.to_owned(),
            lines,
            text: quoted.to_owned(),
        };
        Some((quote, after))
    }

    /// What picking from line `a.0`, byte `a.1`, to line `b.0`, byte `b.1`, of a text file's
    /// `lines` takes: the lines it names, counted from 1, and their text, exact. A selection
    /// that stops at a line's start takes neither that line nor the line ending before it.
    pub fn of_lines(
        lines: &[SharedString],
        a: (usize, usize),
        b: (usize, usize),
    ) -> ((usize, usize), String) {
        let b = match b {
            (n, 0) if n > a.0 => (n - 1, lines.get(n - 1).map_or(0, |l| l.len())),
            b => b,
        };
        ((a.0 + 1, b.0 + 1), picked(lines, a, b))
    }
}

/// What a message's quotes add ahead of its text.
pub fn quotes_text(quotes: &[Quote]) -> String {
    quotes.iter().map(Quote::sent).collect()
}

/// What the user typed, as a message carries it: text that itself begins as a quote does (pasted
/// from a chat, say) gets a backslash in front, so it reads back as their text and never as a
/// part of a file. `split_quotes` takes the backslash off again.
pub fn own_text(typed: &str) -> std::borrow::Cow<'_, str> {
    if typed.trim_start_matches('\\').starts_with(QUOTE) {
        format!("\\{typed}").into()
    } else {
        typed.into()
    }
}

/// A message as it was sent, split into the quotes it leads with and what the user typed
/// (`own_text` undone). A message from before quotes, or with none, is all the user's text.
pub fn split_quotes(mut text: &str) -> (Vec<Quote>, &str) {
    let mut quotes = Vec::new();
    while let Some((q, rest)) = Quote::leading(text) {
        quotes.push(q);
        text = rest;
    }
    if text.trim_start_matches('\\').starts_with(QUOTE) {
        text = text.strip_prefix('\\').unwrap_or(text);
    }
    (quotes, text)
}

/// `added` after `quotes`, each once, in the order they were picked. Nothing is dropped:
/// `MAX_QUOTES` limits what the user adds to one draft (`add_quote`), not what a refused send
/// gives back to it.
pub fn merge_quotes(mut quotes: Vec<Quote>, added: Vec<Quote>) -> Vec<Quote> {
    for q in added {
        if !quotes.contains(&q) {
            quotes.push(q);
        }
    }
    quotes
}

/// A sent quote's own text, under its chip in the message: what the message carried, to read or
/// copy, apart from opening the file as it is now, which may no longer hold it.
pub fn quoted(th: &Theme, i: usize, q: &Quote, cx: &mut Context<Ecl>) -> Stateful<Div> {
    let (text, path) = (q.text.clone(), q.path.clone());
    let link = |id: &'static str, label: &'static str| {
        div()
            .id((id, i))
            .flex_none()
            .cursor_pointer()
            .text_size(u(12.))
            .font_weight(FontWeight::SEMIBOLD)
            .text_color(th.accent)
            .child(label)
    };
    let card = div()
        .debug_selector(|| "quoted".into())
        .flex_basis(u(620.))
        .min_w_0()
        .flex()
        .flex_col()
        .rounded(u(12.))
        .border_1()
        .border_color(th.line)
        .bg(th.card)
        .overflow_hidden()
        .child(
            div()
                .flex()
                .items_center()
                .gap(u(14.))
                .px(u(12.))
                .py(u(7.))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_size(u(12.))
                        .text_color(th.ink2)
                        .child(format!("As sent · {}", q.label())),
                )
                .child(
                    link("quoted-copy", "Copy").on_click(cx.listener(move |s, _, _, cx| {
                        cx.write_to_clipboard(ClipboardItem::new_string(text.clone()));
                        s.say("Copied");
                        cx.notify();
                    })),
                )
                .child(
                    link("quoted-file", "Open current file")
                        .on_click(cx.listener(move |s, _, _, cx| s.open_file(path.clone(), cx))),
                ),
        )
        .child(
            div()
                .id(("quoted-text", i))
                .max_h(u(220.))
                .overflow_y_scroll()
                .overflow_x_hidden()
                .px(u(12.))
                .py(u(9.))
                .bg(th.code_bg)
                .text_color(th.code_ink)
                .font_family("JetBrains Mono")
                .text_size(u(12.))
                .line_height(u(18.))
                .child(q.text.clone()),
        );
    // At most 620 wide by shrinking from that basis, as the chat's column does (`chat_page`): the
    // message was measured too short under `w_full().max_w(..)`.
    div()
        .id(("quoted", i))
        .w_full()
        .flex()
        .justify_end()
        .child(card)
}

/// Left, top, width and height.
pub type Rect = (f32, f32, f32, f32);

/// Where the picture's part of the panel was last drawn, and its padding; set as it is drawn.
type Drawn = Rc<Cell<Option<(Bounds<Pixels>, Pixels)>>>;

/// What a press on a button in the panel runs.
type Press = Box<dyn Fn(&MouseDownEvent, &mut Window, &mut App)>;

/// Where a picture of `dims` pixels is drawn in a box `room` wide and high: whole, centred, and
/// no larger than its own size. Left, top, width and height, in the box's units.
pub fn fit(dims: (u32, u32), room: (f32, f32)) -> Rect {
    let (w, h) = (dims.0.max(1) as f32, dims.1.max(1) as f32);
    let scale = (room.0 / w).min(room.1 / h).clamp(0., 1.);
    let (w, h) = (w * scale, h * scale);
    ((room.0 - w) / 2., (room.1 - h) / 2., w, h)
}

/// The pixels of a picture of `dims` that a box drawn from `a` to `b` covers, each a point as
/// fractions of the picture's width and height: left, top, width, height. None when the box is
/// under a pixel either way.
pub fn region(dims: (u32, u32), a: (f32, f32), b: (f32, f32)) -> Option<(u32, u32, u32, u32)> {
    let side = |a: f32, b: f32, n: u32| {
        let (lo, hi) = (a.min(b).clamp(0., 1.), a.max(b).clamp(0., 1.));
        let (lo, hi) = (
            (lo * n as f32).floor() as u32,
            (hi * n as f32).ceil() as u32,
        );
        (lo.min(n), hi.min(n).saturating_sub(lo.min(n)))
    };
    let ((x, w), (y, h)) = (side(a.0, b.0, dims.0), side(a.1, b.1, dims.1));
    (w > 0 && h > 0).then_some((x, y, w, h))
}

/// The part `at` (left, top, width, height) of the picture in `bytes`, as a PNG.
pub fn crop(bytes: &[u8], at: (u32, u32, u32, u32)) -> Result<Vec<u8>, String> {
    let whole =
        image::load_from_memory(bytes).map_err(|e| format!("Cannot read the image: {e}"))?;
    let part = whole.crop_imm(at.0, at.1, at.2, at.3);
    let mut png = Vec::new();
    part.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| format!("Cannot cut the image: {e}"))?;
    Ok(png)
}

/// The file open beside the chat, kept on `Ecl` (`file`).
#[derive(Default)]
pub struct Panel {
    /// The path the panel is on; None when no file is open.
    pub want: Option<String>,
    /// That file as last read; of another path, or None, while the read runs.
    pub shown: Option<Shown>,
    scroll: UniformListScrollHandle,
    /// The edit of that file, while it is being edited.
    pub edit: Option<Edit>,
    /// Edits begun so far, the newest's `Edit::id`.
    edits: u64,
    /// The field the edit is typed in, made the first time a file is edited.
    pub editor: Option<Entity<TextInput>>,
    _enter: Option<Subscription>,
    /// What places the picture and turns a mouse point into a place on it.
    at: Drawn,
    /// The box drawn on the picture, corner to corner, each as fractions of its width and height.
    boxed: Option<((f32, f32), (f32, f32))>,
    boxing: bool,
    /// The number of the newest read begun; only that read's result is taken (`takes`).
    reads: u64,
    /// The file and the chat of that read while it runs: a second one of the same waits for it,
    /// since on a drive that does not answer each would hold another worker thread for good.
    reading: Option<(String, Option<String>)>,
    /// A read was asked for meanwhile, so the file is read once more when this one ends.
    again: bool,
}

impl Panel {
    /// Whether read number `read`, begun for `path` beside `chat`, is still the one wanted when it
    /// ends: the newest begun, for the file the panel is on, in the chat that is open now. An
    /// older read ending late would put back what a newer one replaced, and one begun in another
    /// chat would show that chat's text of the document.
    fn takes(&self, read: u64, path: &str, chat: &Option<String>, open: &Option<String>) -> bool {
        read == self.reads && self.want.as_deref() == Some(path) && chat == open
    }
}

impl Ecl {
    /// Opens `path` in the panel beside the chat, reading it off the UI thread.
    pub fn open_file(&mut self, path: String, cx: &mut Context<Self>) {
        if self.file.want.as_deref() != Some(&path) {
            if self.file_unsaved(cx) {
                return;
            }
            self.file.edit = None;
            (self.file.boxed, self.file.boxing) = (None, false);
            self.file.scroll = UniformListScrollHandle::new();
        }
        if self.sel.holds(select::FILE) {
            self.sel.clear();
        }
        self.file.want = Some(path.clone());
        self.read_file(path, false, cx);
        cx.notify();
    }

    /// Closes the panel's file, unless it has changes that are not saved or a save still
    /// running: those stay, and a toast says so.
    pub fn close_file(&mut self, cx: &mut Context<Self>) {
        if self.file_unsaved(cx) {
            return;
        }
        if self.sel.holds(select::FILE) {
            self.sel.clear();
        }
        // The count goes on, so a read begun before the close is not taken after it.
        self.file = Panel {
            reads: self.file.reads + 1,
            edits: self.file.edits,
            ..Panel::default()
        };
    }

    /// Reads the open file again if it changed on disk: a write_file ended, or the window came
    /// forward after another program may have saved it.
    pub fn refresh_file(&mut self, cx: &mut Context<Self>) {
        if let Some(path) = self.file.want.clone() {
            self.read_file(path, true, cx);
        }
    }

    fn read_file(&mut self, path: String, if_stale: bool, cx: &mut Context<Self>) {
        let was = (self.file.shown.clone()).filter(|s| if_stale && s.path == path);
        let (core, chat) = (self.core.clone(), self.open.clone());
        let this_file = Some((path.clone(), chat.clone()));
        if self.file.reading == this_file {
            self.file.again = true;
            return;
        }
        (self.file.reading, self.file.again) = (this_file, false);
        self.file.reads += 1;
        let (number, of, beside) = (self.file.reads, path.clone(), chat.clone());
        let task = cx.background_spawn(async move {
            if was.is_some_and(|s| !s.stale()) {
                return None;
            }
            let mut shown = read(&path);
            // A PDF or another document of the chat: the text its questions read.
            if matches!(&shown.body, Body::No(why) if why == NOT_TEXT)
                && let (Some(core), Some(chat)) = (core, chat)
                && let (Ok(attached), Ok(docs)) = (core.attachments(&chat), core.documents(&chat))
                && let Some(d) = document(&docs, &attached, &path)
            {
                let (lines, widest) = lines_of(&d.text);
                // The document's whole text, however little of the file itself was read.
                (shown.extracted, shown.cut) = (true, false);
                shown.body = Body::Text {
                    lines: Arc::new(lines),
                    widest,
                };
            }
            Some(shown)
        });
        cx.spawn(async move |this, cx| {
            let shown = task.await;
            this.update(cx, |s, cx| {
                // Another file, chat or read may have come while this one was read.
                let ours = s.file.takes(number, &of, &beside, &s.open);
                if ours {
                    s.file.reading = None;
                }
                if let (true, Some(shown)) = (ours, shown) {
                    // A selection was in the lines this replaces.
                    if s.sel.holds(select::FILE) {
                        s.sel.clear();
                    }
                    // So was a box on the picture.
                    (s.file.boxed, s.file.boxing) = (None, false);
                    s.file.shown = Some(shown);
                    cx.notify();
                }
                if ours && s.file.again {
                    s.read_file(of, false, cx);
                }
            })
            .ok();
        })
        .detach();
    }

    /// Whether the file being edited has changes that are not saved.
    pub fn file_dirty(&self, cx: &App) -> bool {
        match (&self.file.edit, &self.file.editor) {
            (Some(e), Some(i)) => i.read(cx).text != e.was,
            _ => false,
        }
    }

    /// Whether an edit holds the panel to its file and chat: changes that are not saved, or a
    /// save still running, which must end before the edit can.
    pub fn file_held(&self, cx: &App) -> bool {
        self.file_dirty(cx) || self.file.edit.as_ref().is_some_and(|e| e.saving)
    }

    /// Keeps an edit that is not saved as the app quits (`keep_unsaved`): macOS's Dock > Quit, a
    /// log out or a restart ends the app without a question it could ask. After a yes to "Quit
    /// without saving?" there is no edit left to keep.
    pub fn keep_edit(&self, cx: &App) {
        let (Some(e), Some(i)) = (&self.file.edit, &self.file.editor) else {
            return;
        };
        // The demo saves nothing.
        if self.core.is_none() || !self.file_dirty(cx) {
            return;
        }
        let text = e.on_disk(&i.read(cx).text);
        if let Err(why) = keep_unsaved(&self.data, &e.path, &text) {
            eprintln!("cannot keep the unsaved edit of {}: {why}", e.path);
        }
    }

    /// `file_held`, saying so in a toast: what keeps the panel, and the chat it is beside, from
    /// leaving an unsaved edit.
    pub fn file_unsaved(&mut self, cx: &mut Context<Self>) -> bool {
        let held = self.file_held(cx);
        if let (true, Some(e)) = (held, &self.file.edit) {
            let name = middle(logic::base_name(&e.path), 28);
            self.say(if e.saving {
                format!("{name} is still being saved.")
            } else {
                format!("{name} has changes that are not saved. Save or discard them first.")
            });
            cx.notify();
        }
        held
    }

    /// Whether the open file can be edited: text shown whole, as the file holds it, and small.
    fn file_editable(&self) -> bool {
        (self.file.shown.as_ref()).is_some_and(|s| {
            Some(&s.path) == self.file.want.as_ref()
                && matches!(s.body, Body::Text { .. } | Body::Markdown(_))
                && !s.cut
                && !s.extracted
                && s.bytes <= MAX_EDIT
        })
    }

    /// Starts editing the open file: reads it again, whole and exact, into the editor.
    pub fn edit_file(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.file.edit.is_none() {
            self.load_editor(None, window, cx);
        }
    }

    /// Loads the file again in place of the edit, when it changed on disk. The edit is replaced
    /// only once the file has loaded: one that is gone, too large or no longer text leaves what
    /// was typed in the editor, unsaved, and says why. Changes that are not saved are replaced
    /// only after the user says so.
    pub fn reload_file(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(e) = &self.file.edit else { return };
        let id = e.id;
        if e.saving {
            self.file_unsaved(cx);
        } else if self.file_dirty(cx) {
            let answer = self.ask_drop("Reload", window, cx);
            cx.spawn_in(window, async move |this, cx| {
                if answer.await == Ok(0) {
                    // Loaded over the edit asked about alone, and not one a save has taken up.
                    this.update_in(cx, |s, w, cx| s.load_editor(Some(id), w, cx))
                        .ok();
                }
            })
            .detach();
        } else {
            self.load_editor(Some(id), window, cx);
        }
    }

    /// Asks whether to drop the edit's changes, with `verb` on the button that does (answer 0).
    fn ask_drop(
        &self,
        verb: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> futures::channel::oneshot::Receiver<usize> {
        let path = self.file.edit.as_ref().map_or("", |e| &e.path);
        // Short, so the line fits the narrow prompt gpui draws itself off macOS.
        let name = middle(logic::base_name(path), 20);
        window.prompt(
            PromptLevel::Warning,
            &format!("{verb} without saving?"),
            Some(&format!("{name} is not saved.")),
            &[verb, "Keep editing"],
            cx,
        )
    }

    /// Reads the panel's file for the editor off the UI thread: to begin an edit, or over edit
    /// `over` (`Edit::reload`).
    fn load_editor(&mut self, over: Option<u64>, window: &mut Window, cx: &mut Context<Self>) {
        let Some(path) = self.file.want.clone() else {
            return;
        };
        let editor = match &self.file.editor {
            Some(e) => e.clone(),
            None => {
                let th = editor_theme(&Theme::light(self.prefs.light));
                let e = cx.new(|cx| {
                    let mut i = TextInput::new(cx, "", true, 1, th);
                    i.fill = true;
                    i
                });
                // Enter is a new line here, not a send.
                self.file._enter = Some(cx.subscribe_in(
                    &e,
                    window,
                    |_, input, _: &Submitted, w, cx| {
                        input.update(cx, |i, cx| {
                            gpui::EntityInputHandler::replace_text_in_range(i, None, "\n", w, cx)
                        })
                    },
                ));
                self.file.editor = Some(e.clone());
                e
            }
        };
        let read = path.clone();
        let task = cx.background_spawn(async move { load_edit(&read) });
        cx.spawn_in(window, async move |this, cx| {
            let loaded = task.await;
            this.update_in(cx, |s, w, cx| {
                // Another file may have been opened, or an edit begun, ended or put to a save,
                // while this one was read.
                let now = s.file.edit.as_ref();
                if s.file.want.as_deref() != Some(&path)
                    || now.map(|e| e.id) != over
                    || now.is_some_and(|e| e.saving)
                {
                    return;
                }
                let text = match (&mut s.file.edit, loaded) {
                    (Some(e), loaded) => e.reload(loaded),
                    (edit @ None, Ok((text, crlf))) => {
                        s.file.edits += 1;
                        *edit = Some(Edit {
                            id: s.file.edits,
                            path,
                            crlf,
                            was: text.clone(),
                            saving: false,
                            conflict: false,
                        });
                        Ok(text)
                    }
                    (None, Err(e)) => Err(e),
                };
                match text {
                    Ok(text) => {
                        editor.update(cx, |i, cx| i.set_text_at_start(&text, cx));
                        w.focus(&editor.focus_handle(cx));
                        if s.sel.holds(select::FILE) {
                            s.sel.clear();
                        }
                    }
                    Err(e) => s.say(e),
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// Saves the edit over its file. Unless `force`, the file is replaced only while it still
    /// holds what the edit was loaded from or last saved as (`larch_app::App::save_file`);
    /// otherwise it is left alone and the panel asks which to keep.
    pub fn save_file(&mut self, force: bool, cx: &mut Context<Self>) {
        let (Some(e), Some(i)) = (&mut self.file.edit, &self.file.editor) else {
            return;
        };
        let text = i.read(cx).text.clone();
        if e.saving || (text == e.was && !force) {
            return;
        }
        e.saving = true;
        let (id, path, out) = (e.id, e.path.clone(), e.on_disk(&text));
        let was = (!force).then(|| e.on_disk(&e.was));
        self.try_call(
            cx,
            move |core| core.save_file(&path, &out, was.as_deref()),
            move |s, wrote, cx| {
                let Some(e) = s.file.edit.as_mut().filter(|e| e.id == id) else {
                    return;
                };
                e.saving = false;
                if wrote {
                    (e.was, e.conflict) = (text, false);
                    s.say("Saved");
                    s.refresh_file(cx);
                } else {
                    e.conflict = true;
                }
            },
            move |s, e, _| {
                if let Some(edit) = s.file.edit.as_mut().filter(|e| e.id == id) {
                    edit.saving = false;
                }
                s.say(e)
            },
        );
        cx.notify();
    }

    /// Leaves the editor. Changes that are not saved are dropped only after the user says so.
    pub fn discard_file(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        // The file may have changed under the edit (a reload, a refused save): show it as it is.
        // Read whatever its size and time say: a change of the same length within the clock's
        // tick keeps both.
        self.ask_unsaved("Discard", window, cx, |s, _, cx| {
            if let Some(path) = s.file.want.clone() {
                s.read_file(path, false, cx);
            }
            cx.notify()
        });
    }

    /// Ends the edit and runs `then`: at once when nothing is unsaved; otherwise only after the
    /// user agrees to drop the changes, with `verb` on the button that does. While a save runs
    /// neither happens and a toast says so: the save's end decides what there is to lose.
    pub fn ask_unsaved(
        &mut self,
        verb: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
        then: impl FnOnce(&mut Self, &mut Window, &mut Context<Self>) + 'static,
    ) {
        let id = match &self.file.edit {
            Some(e) if e.saving => {
                self.file_unsaved(cx);
                return;
            }
            Some(e) if self.file_dirty(cx) => e.id,
            _ => {
                self.file.edit = None;
                return then(self, window, cx);
            }
        };
        let answer = self.ask_drop(verb, window, cx);
        cx.spawn_in(window, async move |this, cx| {
            if answer.await == Ok(0) {
                this.update_in(cx, |s, w, cx| {
                    // The edit asked about, and not one a save has since taken up.
                    if s.file
                        .edit
                        .as_ref()
                        .is_some_and(|e| e.id == id && !e.saving)
                    {
                        s.file.edit = None;
                        then(s, w, cx)
                    }
                })
                .ok();
            }
        })
        .detach();
    }

    /// What the selection in the open file would add to the next message; None with nothing
    /// selected there, and while the file is being edited.
    pub fn file_quote(&self) -> Option<Quote> {
        let shown = self.file.shown.as_ref()?;
        if self.file.edit.is_some() || Some(&shown.path) != self.file.want.as_ref() {
            return None;
        }
        let ((a, i), (b, j)) = self.sel.span(select::FILE)?;
        let (lines, text) = match &shown.body {
            Body::Text { lines, .. } => {
                let (a, b) = (in_line(lines, (a.2, i)), in_line(lines, (b.2, j)));
                let (range, text) = Quote::of_lines(lines, a, b);
                // A document's text has no lines of its own to name.
                ((!shown.extracted).then_some(range), text)
            }
            Body::Markdown(_) => (None, self.sel.copied()?),
            Body::Image(_) | Body::No(_) => return None,
        };
        (!text.trim().is_empty()).then(|| Quote {
            path: shown.path.clone(),
            lines,
            text,
        })
    }

    /// Adds the selection in the open file to the next message.
    pub fn add_quote(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(q) = self.file_quote() else {
            return;
        };
        if q.text.len() > MAX_QUOTE {
            self.say("That is too much to add at once. Select less, or attach the whole file.");
        } else if self.quotes.len() >= MAX_QUOTES && !self.quotes.contains(&q) {
            self.say(format!(
                "A message can carry at most {MAX_QUOTES} parts of files."
            ));
        } else {
            if !self.quotes.contains(&q) {
                self.quotes.push(q);
            }
            self.sel.clear();
            window.focus(&self.composer.focus_handle(cx));
        }
        cx.notify();
    }

    /// The parts of files that go with the next message, above the composer's text: each opens
    /// its file on a click and has a button that takes it off the message.
    pub fn quote_chips(&self, th: &Theme, cx: &mut Context<Self>) -> Option<Div> {
        if self.quotes.is_empty() {
            return None;
        }
        let th2 = *th;
        let rows = self.quotes.iter().enumerate().map(|(n, q)| {
            let (open, gone) = (q.path.clone(), q.clone());
            div()
                .flex()
                .items_center()
                .gap(u(8.))
                .pl(u(12.))
                .pr(u(6.))
                .py(u(5.))
                .rounded(u(10.))
                .border_1()
                .border_color(th.line)
                .bg(th.sunk)
                .text_size(u(13.))
                .child(icon("page", 13., th.ink2))
                .child(
                    div()
                        .id(SharedString::from(format!("quote-{n}")))
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .cursor_pointer()
                        .hover(move |s| s.text_color(th2.accent))
                        .child(q.label())
                        .on_click(cx.listener(move |s, _, _, cx| {
                            cx.stop_propagation();
                            s.open_file(open.clone(), cx)
                        })),
                )
                .child(
                    div()
                        .id(SharedString::from(format!("quote-rm-{n}")))
                        .flex_none()
                        .size(u(24.))
                        .rounded_full()
                        .flex()
                        .items_center()
                        .justify_center()
                        .cursor_pointer()
                        .hover(move |s| s.bg(th2.card))
                        .child(icon("x", 11., th.ink2))
                        .on_click(cx.listener(move |s, _, _, cx| {
                            cx.stop_propagation();
                            s.quotes.retain(|q| *q != gone);
                            cx.notify()
                        })),
                )
        });
        Some(
            div()
                .flex()
                .flex_col()
                .gap(u(6.))
                .child(
                    div()
                        .text_size(u(10.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(th.eyebrow)
                        .child("GOES WITH YOUR NEXT MESSAGE"),
                )
                .children(rows),
        )
    }

    /// Where the open picture is drawn: its part of the panel's corner in the window, and the
    /// picture's left, top, width and height from that corner. None until that part was drawn.
    fn file_drawn(&self) -> Option<(Point<Pixels>, Rect)> {
        let dims = self.file.shown.as_ref()?.dims?;
        let (b, pad) = self.file.at.get()?;
        let pad = f32::from(pad);
        let room = |side: Pixels| (f32::from(side) - 2. * pad).max(0.);
        let (x, y, w, h) = fit(dims, (room(b.size.width), room(b.size.height)));
        Some((b.origin, (x + pad, y + pad, w, h)))
    }

    /// The window point `p` as a place on the open picture: fractions of its width and height,
    /// kept inside it.
    fn file_point(&self, p: Point<Pixels>) -> Option<(f32, f32)> {
        let (o, (x, y, w, h)) = self.file_drawn()?;
        let at = |p: Pixels, o: Pixels, from: f32, len: f32| {
            ((f32::from(p - o) - from) / len.max(1.)).clamp(0., 1.)
        };
        Some((at(p.x, o.x, x, w), at(p.y, o.y, y, h)))
    }

    /// The pixels of the open picture under the box drawn on it.
    fn file_region(&self) -> Option<(u32, u32, u32, u32)> {
        let (a, b) = self.file.boxed?;
        region(self.file.shown.as_ref()?.dims?, a, b)
    }

    /// Adds the boxed part of the open picture to the next message, as an image of its own.
    pub fn add_region(&mut self, cx: &mut Context<Self>) {
        let (Some(at), Some(shown)) = (self.file_region(), &self.file.shown) else {
            return;
        };
        let Body::Image(image) = &shown.body else {
            return;
        };
        let (image, boxed, reads) = (image.clone(), self.file.boxed, self.file.reads);
        // The box goes once its part is with the message. A refusal (a model that cannot see
        // images, too many images, a picture that does not decode) leaves it for another try,
        // and a box drawn since, or on a file read again since, is not this one.
        self.add_image_then(
            move || crop(&image.bytes, at),
            move |s| {
                if s.file.boxed == boxed && s.file.reads == reads {
                    s.file.boxed = None;
                }
            },
            cx,
        );
        cx.notify();
    }

    /// The open picture, placed by hand so a box can be drawn on it: a drag draws one, a click
    /// clears it.
    fn file_picture(
        &self,
        th: &Theme,
        image: Arc<gpui::Image>,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let at = self.file.at.clone();
        let drawn = self.file_drawn().map(|(_, d)| d);
        let boxed = self.file.boxed.zip(drawn).map(|((a, b), (x, y, w, h))| {
            let (l, t) = (a.0.min(b.0), a.1.min(b.1));
            div()
                .absolute()
                .left(px(x + l * w))
                .top(px(y + t * h))
                .w(px((a.0 - b.0).abs() * w))
                .h(px((a.1 - b.1).abs() * h))
                .border_2()
                .border_color(th.gold)
                .bg(fade(th.gold, 0.18))
        });
        div()
            .id("file-picture")
            .relative()
            .flex_1()
            .min_h_0()
            .overflow_hidden()
            .bg(th.sunk)
            .cursor_crosshair()
            .child(
                canvas(
                    move |b, w, _| {
                        let now = Some((b, u(20.).to_pixels(w.rem_size())));
                        if at.get() != now {
                            at.set(now);
                            // The picture is placed from these bounds, so draw again with them.
                            w.request_animation_frame();
                        }
                    },
                    |_, _, _, _| {},
                )
                .absolute()
                .size_full(),
            )
            .when_some(drawn, |d, (x, y, w, h)| {
                d.child(
                    img(image)
                        .absolute()
                        .left(px(x))
                        .top(px(y))
                        .w(px(w))
                        .h(px(h))
                        .object_fit(ObjectFit::Fill),
                )
            })
            .children(boxed)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|s, e: &MouseDownEvent, _, cx| {
                    if let Some(p) = s.file_point(e.position) {
                        (s.file.boxed, s.file.boxing) = (Some((p, p)), true);
                        cx.notify();
                    }
                }),
            )
            .on_mouse_move(cx.listener(|s, e: &MouseMoveEvent, _, cx| {
                if s.file.boxing
                    && e.pressed_button == Some(MouseButton::Left)
                    && let (Some(p), Some((a, _))) = (s.file_point(e.position), s.file.boxed)
                {
                    s.file.boxed = Some((a, p));
                    cx.notify();
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|s, _: &MouseUpEvent, _, cx| s.file_boxed(cx)),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|s, _: &MouseUpEvent, _, cx| s.file_boxed(cx)),
            )
            .into_any_element()
    }

    /// The drag on the picture ended: a box too small to mean one (a click) is none.
    fn file_boxed(&mut self, cx: &mut Context<Self>) {
        if !std::mem::take(&mut self.file.boxing) {
            return;
        }
        let small = (self.file.boxed.zip(self.file_drawn())).is_none_or(|((a, b), (_, d))| {
            (a.0 - b.0).abs() * d.2 < 6. || (a.1 - b.1).abs() * d.3 < 6.
        });
        if small || self.file_region().is_none() {
            self.file.boxed = None;
        }
        cx.notify();
    }

    /// What Copy takes when the selection is in the open file's lines: read from the file as
    /// held, since only the lines on screen are drawn.
    pub fn file_copied(&self) -> Option<String> {
        let ((a, i), (b, j)) = self.sel.span(select::FILE)?;
        match &self.file.shown.as_ref()?.body {
            Body::Text { lines, .. } => {
                let (a, b) = (in_line(lines, (a.2, i)), in_line(lines, (b.2, j)));
                Some(picked(lines, a, b))
            }
            _ => None,
        }
    }

    /// Whether the file panel lies over the chat: a file is open and there is no room beside.
    pub fn file_over(&self) -> bool {
        self.file.want.is_some() && self.room < ROOM
    }

    /// A file of the chat as a card that opens it beside the chat.
    pub fn file_card(
        &self,
        th: &Theme,
        id: String,
        path: &str,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let on = self.file.want.as_deref() == Some(path);
        let (th2, to) = (*th, path.to_owned());
        div()
            .id(gpui::ElementId::Name(id.into()))
            .max_w(u(420.))
            .flex()
            .items_center()
            .gap(u(12.))
            .px(u(12.))
            .py(u(9.))
            .rounded(u(12.))
            .border_1()
            .border_color(if on { th.accent } else { th.line })
            .bg(if on { th.cur } else { th.card })
            .cursor_pointer()
            .hover(move |s| s.border_color(th2.accent))
            .on_click(cx.listener(move |s, _, _, cx| s.open_file(to.clone(), cx)))
            .child(
                div()
                    .flex_none()
                    .size(u(34.))
                    .rounded(u(8.))
                    .bg(th.code_bg)
                    .text_color(th.code_ink)
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(mono(badge(path)).text_size(u(11.))),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .truncate()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(middle(logic::base_name(path), 26)),
                    )
                    .child(
                        div()
                            .truncate()
                            .text_size(u(12.))
                            .text_color(th.ink2)
                            .child(tail(&folder(path), 32)),
                    ),
            )
            .child(
                div()
                    .flex_none()
                    .text_size(u(12.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(th.accent)
                    .child(if on { "Open beside" } else { "Open" }),
            )
    }

    /// The panel beside the chat with the open file; None when no file is open.
    pub fn file_panel(&self, th: &Theme, cx: &mut Context<Self>) -> Option<Stateful<Div>> {
        let path = self.file.want.clone()?;
        let shown = self.file.shown.as_ref().filter(|s| s.path == path);
        let th2 = *th;
        let edit = self.file.edit.as_ref().zip(self.file.editor.as_ref());
        let dirty = self.file_dirty(cx);
        let copy = edit.is_none()
            && shown.is_some_and(|s| matches!(s.body, Body::Text { .. } | Body::Markdown(_)));
        let reveal = path.clone();
        let pill = |id: &'static str, label: &'static str| {
            div()
                .id(id)
                .flex_none()
                .px(u(12.))
                .py(u(5.))
                .rounded_full()
                .border_1()
                .border_color(th2.line)
                .text_size(u(13.))
                .cursor_pointer()
                .child(label)
        };
        let quiet = |id, label| pill(id, label).hover(move |s| s.bg(th2.card));
        let head = div()
            .flex_none()
            .h(u(52.))
            .flex()
            .items_center()
            .gap(u(8.))
            .pl(u(16.))
            .pr(u(10.))
            .border_b_1()
            .border_color(th.line)
            // The dot of an edit that is not saved.
            .when(dirty, |d| {
                d.child(div().flex_none().size(u(8.)).rounded_full().bg(th.gold))
            })
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(middle(logic::base_name(&path), 18)),
            )
            .when(copy, |d| {
                // The text is joined on the click, not on every frame.
                d.child(
                    quiet("file-copy", "Copy").on_click(cx.listener(|s, _, _, cx| {
                        let shown = s.file.shown.as_ref();
                        let text = shown
                            .filter(|f| Some(&f.path) == s.file.want.as_ref())
                            .and_then(Shown::text);
                        if let Some(text) = text {
                            cx.write_to_clipboard(ClipboardItem::new_string(text))
                        }
                    })),
                )
            })
            .when(edit.is_none() && self.file_editable(), |d| {
                d.child(
                    quiet("file-edit", "Edit")
                        .on_click(cx.listener(|s, _, w, cx| s.edit_file(w, cx))),
                )
            })
            .when(edit.is_none(), |d| {
                d.child(
                    quiet("file-reveal", "Show in folder")
                        .on_click(move |_, _, cx| cx.reveal_path(Path::new(&reveal))),
                )
            })
            .when(edit.is_some() && !dirty, |d| {
                d.child(
                    quiet("file-done", "Done")
                        .on_click(cx.listener(|s, _, w, cx| s.discard_file(w, cx))),
                )
            })
            .when(dirty, |d| {
                d.child(
                    quiet("file-discard", "Discard")
                        .on_click(cx.listener(|s, _, w, cx| s.discard_file(w, cx))),
                )
                .child(
                    pill("file-save", "Save")
                        .bg(th.accent)
                        .border_color(th.accent)
                        .text_color(th.on_accent)
                        .font_weight(FontWeight::SEMIBOLD)
                        .hover(move |s| s.bg(fade(th2.accent, 0.85)))
                        .on_click(cx.listener(|s, _, _, cx| s.save_file(false, cx))),
                )
            })
            .child(
                div()
                    .id("file-x")
                    .flex_none()
                    .size(u(30.))
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded(u(8.))
                    .cursor_pointer()
                    .hover(move |s| s.bg(th2.card))
                    .child(icon("x", 12., th.ink))
                    .on_click(cx.listener(|s, _, _, cx| {
                        s.close_file(cx);
                        cx.notify()
                    })),
            );
        let under = div()
            .flex_none()
            .h(u(34.))
            .flex()
            .items_center()
            .justify_between()
            .gap(u(10.))
            .px(u(16.))
            .border_b_1()
            .border_color(th.line)
            .text_size(u(12.))
            .text_color(th.ink2)
            .child(
                mono_box()
                    .min_w_0()
                    .truncate()
                    .text_size(u(11.5))
                    .child(tail(&home_short(&path), 48)),
            )
            .child(
                div()
                    .flex_none()
                    .font_weight(FontWeight::SEMIBOLD)
                    .when(dirty, |d| d.text_color(th.ink))
                    .child(match edit {
                        None => "Read only",
                        Some((e, _)) if e.saving => "Saving…",
                        Some(_) if dirty => "Editing · not saved",
                        Some(_) => "Editing",
                    }),
            );
        // The file changed on disk under the edit: the user picks which text stays.
        let conflict = edit.filter(|(e, _)| e.conflict).map(|_| {
            div()
                .flex_none()
                .flex()
                .items_center()
                .gap(u(8.))
                .pl(u(16.))
                .pr(u(10.))
                .py(u(7.))
                .border_b_1()
                .border_color(th.line)
                .bg(fade(th.gold, 0.16))
                .text_size(u(12.5))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .child("This file changed on disk since you opened it."),
                )
                .child(
                    quiet("file-reload", "Reload")
                        .on_click(cx.listener(|s, _, w, cx| s.reload_file(w, cx))),
                )
                .child(
                    quiet("file-mine", "Save mine")
                        .on_click(cx.listener(|s, _, _, cx| s.save_file(true, cx))),
                )
        });
        let (body, left, right) = match (edit, shown) {
            (Some((_, editor)), _) => {
                let text = &editor.read(cx).text;
                let lines = text.strip_suffix('\n').unwrap_or(text).split('\n').count();
                (
                    div()
                        .flex_1()
                        .min_h_0()
                        .bg(th.code_bg)
                        .font_family("JetBrains Mono")
                        .text_size(u(12.))
                        .line_height(u(LINE))
                        .px(u(16.))
                        .py(u(10.))
                        .child(editor.clone())
                        .into_any_element(),
                    format!(
                        "{} line{} · {}",
                        crate::tasks::thousands(lines as u64),
                        if lines == 1 { "" } else { "s" },
                        size(text.len() as u64)
                    ),
                    if cfg!(target_os = "macos") {
                        "Cmd+S saves"
                    } else {
                        "Ctrl+S saves"
                    },
                )
            }
            (None, None) => (self.file_note(th, "Reading…"), String::new(), ""),
            (None, Some(s)) => {
                let long = matches!(&s.body, Body::Text { lines, widest }
                    if (lines.get(*widest)).is_some_and(|l| drawn(l).len() < l.len()));
                let right = match (s.cut, long, s.extracted) {
                    (true, true, _) => "The first 2 MB is shown, long lines cut",
                    (true, ..) => "The first 2 MB is shown",
                    (_, true, _) => "Long lines are cut here. Copy takes them whole.",
                    (.., true) => "The text Larch read from this file",
                    _ => "",
                };
                match &s.body {
                    Body::Text { lines, widest } => (
                        self.file_lines(th, lines.clone(), *widest, cx),
                        format!(
                            "{} line{} · {}",
                            crate::tasks::thousands(lines.len() as u64),
                            if lines.len() == 1 { "" } else { "s" },
                            size(s.bytes)
                        ),
                        right,
                    ),
                    Body::Markdown(text) => (
                        selects(
                            div()
                                .id("file-page")
                                .flex_1()
                                .min_h_0()
                                .overflow_y_scroll()
                                .bg(th.app)
                                .p(u(20.))
                                .child(markdown(th, &self.sel, select::FILE, text)),
                            cx,
                        )
                        .into_any_element(),
                        size(s.bytes),
                        right,
                    ),
                    Body::Image(i) => (
                        self.file_picture(th, i.clone(), cx),
                        format!("Image · {}", size(s.bytes)),
                        "Drag a box to add a part",
                    ),
                    Body::No(why) => (self.file_note(th, why), size(s.bytes), right),
                }
            }
        };
        // What is picked in the file, offered to the next message: lines of text, or a box on a
        // picture. It floats over the foot of the file.
        let offer = |id: &'static str, label: &'static str, add: Press| {
            div()
                .absolute()
                .bottom(u(14.))
                .left_0()
                .right_0()
                .flex()
                .justify_center()
                .child(
                    div()
                        .id(id)
                        .occlude()
                        .flex()
                        .items_center()
                        .gap(u(7.))
                        .px(u(14.))
                        .py(u(7.))
                        .rounded_full()
                        .bg(th2.ink)
                        .text_color(th2.app)
                        .text_size(u(13.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .shadow(shadow(&th2))
                        .cursor_pointer()
                        .hover(move |s| s.bg(th2.accent))
                        .child(icon("plus", 12., th2.app))
                        .child(label)
                        // On the press, ahead of the file under it, which would take it as the
                        // start of a new selection or box.
                        .on_mouse_down(MouseButton::Left, add),
                )
        };
        let add = if self.file_quote().is_some() {
            Some(offer(
                "file-add",
                "Add to next message",
                Box::new(cx.listener(|s, _, w, cx| {
                    cx.stop_propagation();
                    s.add_quote(w, cx)
                })),
            ))
        } else if !self.file.boxing && self.file_region().is_some() {
            Some(offer(
                "file-add-region",
                "Add region to next message",
                Box::new(cx.listener(|s, _, _, cx| {
                    cx.stop_propagation();
                    s.add_region(cx)
                })),
            ))
        } else {
            None
        };
        let foot = div()
            .flex_none()
            .h(u(32.))
            .flex()
            .items_center()
            .justify_between()
            .gap(u(10.))
            .px(u(16.))
            .border_t_1()
            .border_color(th.line)
            .text_size(u(12.))
            .text_color(th.ink2)
            .child(left)
            .child(right);
        let panel = div()
            .id("file-panel")
            .h_full()
            .flex()
            .flex_col()
            .bg(th.side)
            .border_l_1()
            .border_color(th.line)
            // Over a narrow chat, it takes the clicks the chat under it would.
            .occlude()
            .child(head)
            .child(under)
            .children(conflict)
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .child(body)
                    .children(add),
            )
            .child(foot);
        Some(if self.file_over() {
            (panel.absolute().top_0().right_0().w(u(WIDTH)).max_w_full()).shadow(shadow(th))
        } else {
            panel.flex_none().w(u(WIDTH))
        })
    }

    /// The panel's body when there is no file to draw: one line saying why.
    fn file_note(&self, th: &Theme, text: &str) -> AnyElement {
        div()
            .flex_1()
            .min_h_0()
            .p(u(24.))
            .flex()
            .items_center()
            .justify_center()
            .text_size(u(13.5))
            .text_color(th.ink2)
            .child(self.sel.styled((select::FILE, 0, 0), text.to_owned()))
            .into_any_element()
    }

    /// The file's numbered lines on the night sky, as code blocks are. Only the lines in view are
    /// laid out; each registers for selection as the list draws it.
    fn file_lines(
        &self,
        th: &Theme,
        lines: Arc<Vec<SharedString>>,
        widest: usize,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let th2 = *th;
        // The gutter fits the last line's number: JetBrains Mono is 0.6 em wide at 12 px.
        let gutter = 7.2 * lines.len().to_string().len() as f32 + 30.;
        let count = lines.len();
        let rows = cx.processor(move |s: &mut Ecl, range: Range<usize>, _, _| {
            range
                .map(|n| {
                    let key: Key = (select::FILE, 0, n);
                    let line = match drawn(&lines[n]) {
                        l if l.len() < lines[n].len() => l.to_owned().into(),
                        _ => lines[n].clone(),
                    };
                    let more = line.len() < lines[n].len();
                    div()
                        .h(u(LINE))
                        .flex()
                        .whitespace_nowrap()
                        .child(
                            div()
                                .flex_none()
                                .w(u(gutter))
                                .pr(u(14.))
                                .flex()
                                .justify_end()
                                .text_color(fade(th2.code_ink, 0.55))
                                .child((n + 1).to_string()),
                        )
                        // An empty line still takes a click and a drag across it.
                        .child(
                            s.sel
                                .styled(key, if line.is_empty() { " ".into() } else { line }),
                        )
                        .when(more, |d| {
                            d.child(
                                div()
                                    .flex_none()
                                    .text_color(th2.gold)
                                    .child(" … line cut here"),
                            )
                        })
                        .child(div().flex_none().w(u(16.)))
                })
                .collect::<Vec<_>>()
        });
        selects(
            div()
                .id("file-lines")
                .flex_1()
                .min_h_0()
                .bg(th.code_bg)
                .text_color(th.code_ink)
                .font_family("JetBrains Mono")
                .text_size(u(12.))
                .line_height(u(LINE))
                .py(u(10.))
                .child(
                    uniform_list("file-rows", count, rows)
                        .size_full()
                        .with_width_from_item(Some(widest))
                        .with_horizontal_sizing_behavior(
                            ListHorizontalSizingBehavior::Unconstrained,
                        )
                        .track_scroll(self.file.scroll.clone()),
                ),
            cx,
        )
        .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn step(name: &str, path: &str, st: StepState) -> Step {
        Step {
            name: name.into(),
            args: json!({ "path": path }),
            now: String::new(),
            done: String::new(),
            sum: String::new(),
            st,
            count: 1,
        }
    }

    /// A full path whatever the OS: `/a` is not absolute on Windows.
    fn full(name: &str) -> String {
        std::env::temp_dir().join(name).display().to_string()
    }

    #[test]
    fn a_chats_files_are_what_was_written_then_what_was_attached() {
        let (py, csv, no) = (full("totals.py"), full("receipts.csv"), full("no.py"));
        let items = vec![
            Item::Steps(vec![
                step("write_file", &py, StepState::Ok),
                step("read_file", &csv, StepState::Ok),
                // Declined, failed and still running writes made no file to show.
                step("write_file", &no, StepState::No),
                step("write_file", &no, StepState::Fail),
                step("write_file", &no, StepState::Run),
                // A path the user was never asked about is not opened.
                step("write_file", "notes.md", StepState::Ok),
            ]),
            Item::Steps(vec![step("write_file", &py, StepState::Ok)]),
        ];
        let files = chat_files(&items, &[csv.clone(), py.clone()]);
        let want = [(py, true), (csv, false)].map(|(path, wrote)| ChatFile { path, wrote });
        assert_eq!(files, want);
    }

    #[test]
    fn a_saved_write_names_its_file() {
        let p = full("a b.py");
        assert_eq!(saved_write(&format!("wrote 12 bytes to {p}")), Some(&*p));
        assert_eq!(saved_write(&format!("wrote 12 bytes to {p}\n")), Some(&*p));
        for no in [
            "wrote 12 bytes to notes.md".to_owned(),
            format!("wrote some bytes to {p}"),
            format!("wrote 12 bytes to {p}\nand more"),
            format!("read 12 bytes of {p}"),
        ] {
            assert_eq!(saved_write(&no), None, "{no}");
        }
    }

    #[test]
    fn text_splits_into_lines_and_names_the_widest() {
        let (lines, widest) = lines_of("a\r\n\nlonger\n");
        assert_eq!(lines, ["a", "", "longer"].map(SharedString::from));
        assert_eq!(widest, 2);
        assert_eq!(lines_of("").0.len(), 1);
    }

    /// Only the start of a very long line is drawn; Copy and a quote still take all of it.
    #[test]
    fn a_very_long_line_is_drawn_cut_and_copied_whole() {
        let long = "é".repeat(MAX_LINE + 500);
        let (lines, widest) = lines_of(&format!("short\n{long}\nlast\n"));
        assert_eq!(widest, 1);
        assert_eq!(drawn(&lines[0]), "short");
        assert_eq!(drawn(&lines[1]).chars().count(), MAX_LINE);
        let end = drawn(&lines[1]).len();
        // Selected to where the drawn part ends, the line is taken to its own end.
        let at = |at| in_line(&lines, at);
        assert_eq!(picked(&lines, at((1, 0)), at((1, end))), long);
        assert_eq!(Quote::of_lines(&lines, at((1, 0)), at((1, end))).1, long);
        assert_eq!(
            picked(&lines, at((0, 2)), at((1, end))),
            format!("ort\n{long}")
        );
        // Short of that it is what was selected, and other lines are as they were.
        assert_eq!(picked(&lines, at((1, 2)), at((1, 6))), "éé");
        assert_eq!([at((0, 5)), at((2, 1))], [(0, 5), (2, 1)]);
    }

    /// The same in the window: the panel lays out the start alone, and the line selected there is
    /// copied whole.
    #[gpui::test]
    fn the_panel_draws_the_start_of_a_very_long_line(cx: &mut gpui::TestAppContext) {
        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        let file = std::env::temp_dir().join(format!("larch-long-{}.json", std::process::id()));
        let long = "x".repeat(MAX_LINE * 3);
        std::fs::write(&file, &long).unwrap();
        app.update_in(cx, |s, _, cx| {
            s.open_chat("moe".into(), cx);
            s.open_file(file.to_str().unwrap().into(), cx);
        });
        cx.run_until_parked();
        app.update_in(cx, |s, _, _| {
            let line = s.sel.layout((select::FILE, 0, 0)).expect("the line shows");
            assert_eq!(line.len(), MAX_LINE);
            let at = line.bounds().origin + gpui::point(px(2.), px(2.));
            // A triple click takes the line.
            assert!(s.sel.down(at, 3, false));
            assert_eq!(s.file_copied().map(|t| t.len()), Some(long.len()));
        });
        std::fs::remove_file(&file).unwrap();
    }

    #[test]
    fn copy_takes_the_selected_lines_from_the_file() {
        let lines = ["first", "", "thïrd", "last"].map(SharedString::from);
        assert_eq!(picked(&lines, (0, 1), (0, 4)), "irs");
        assert_eq!(picked(&lines, (0, 2), (2, 3)), "rst\n\nth");
        // A drawn empty line is one space wide, and a byte inside a character rounds down.
        assert_eq!(picked(&lines, (1, 1), (2, 4)), "\nthï");
        assert_eq!(picked(&lines, (2, 3), (3, 99)), "ïrd\nlast");
    }

    #[test]
    fn a_file_reads_as_text_a_cut_text_or_a_reason() {
        let dir = std::env::temp_dir().join(format!("larch-files-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let at = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            std::fs::write(&p, bytes).unwrap();
            p.display().to_string()
        };
        let s = read(&at("a.py", b"x = 1\ny = 2\n"));
        assert!(matches!(&s.body, Body::Text { lines, .. } if lines.len() == 2));
        assert!(!s.cut && !s.stale() && s.bytes == 12);
        assert!(matches!(
            read(&at("a.md", b"# Hi\n")).body,
            Body::Markdown(_)
        ));
        assert!(matches!(&read(&at("a.bin", b"\x7fELF\0\0")).body, Body::No(w) if w == NOT_TEXT));
        assert!(matches!(read(&dir.display().to_string()).body, Body::No(_)));
        assert!(matches!(
            read(&full("larch-no-such-file")).body,
            Body::No(_)
        ));
        // Past the limit, whole lines up to it, and the cut is said.
        let long = "0123456789\n".repeat(MAX_TEXT / 11 + 10);
        let path = at("long.txt", long.as_bytes());
        let s = read(&path);
        assert!(s.cut && s.bytes == long.len() as u64);
        assert!(matches!(&s.body, Body::Text { lines, .. }
            if lines.len() == MAX_TEXT / 11 && lines.iter().all(|l| l == "0123456789")));
        // A later save is seen.
        std::fs::write(&path, b"short\n").unwrap();
        assert!(s.stale());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// An attached document's text shows in the panel under each name the core gives it, and never
    /// for another file.
    #[test]
    fn a_document_is_shown_only_for_its_own_file() {
        let dir = std::env::temp_dir().join(format!("larch-file-doc-{}", std::process::id()));
        let at = |rel: &str| dir.join(rel).display().to_string();
        for (rel, text) in [
            ("a/r.pdf", "one"),
            ("b/r.pdf", "two"),
            ("b/sub/r.pdf", "three"),
        ] {
            std::fs::create_dir_all(dir.join(rel).parent().unwrap()).unwrap();
            std::fs::write(dir.join(rel), text).unwrap();
        }
        let doc = |index: usize, name: &str, rel: &str| {
            let sha = folio::sha(&dir.join(rel)).unwrap();
            folio::source::doc(
                index,
                name,
                &sha,
                folio::Rep::Text,
                format!("text of {rel}"),
            )
        };
        let shown = |docs: &[Doc], attached: &[&str], rel: &str| {
            let attached: Vec<String> = attached.iter().map(|a| at(a)).collect();
            document(docs, &attached, &at(rel)).map(|d| d.text.clone())
        };
        let text = |rel: &str| Some(format!("text of {rel}\n"));

        // One file; a folder alone; and a folder beside another attachment, by its own name.
        let own = [doc(0, "r.pdf", "a/r.pdf")];
        assert_eq!(shown(&own, &["a/r.pdf"], "a/r.pdf"), text("a/r.pdf"));
        let sub = [doc(0, "sub/r.pdf", "b/sub/r.pdf")];
        assert_eq!(shown(&sub, &["b/"], "b/sub/r.pdf"), text("b/sub/r.pdf"));
        let both = [
            doc(0, "r.pdf", "a/r.pdf"),
            doc(1, "b/sub/r.pdf", "b/sub/r.pdf"),
        ];
        assert_eq!(
            shown(&both, &["a/r.pdf", "b/"], "b/sub/r.pdf"),
            text("b/sub/r.pdf")
        );
        // The folder and the file in it, which the core lists as one document twice.
        let twice = [both[1].clone(), both[1].clone()];
        assert_eq!(
            shown(&twice, &["b/", "b/sub/r.pdf"], "b/sub/r.pdf"),
            text("b/sub/r.pdf")
        );

        // Two attached files of one name: neither shows, whichever the documents are.
        let pair = [doc(0, "r.pdf", "a/r.pdf"), doc(1, "r.pdf", "b/r.pdf")];
        for docs in [&pair[..], &pair[..1], &pair[1..]] {
            assert_eq!(shown(docs, &["a/r.pdf", "b/r.pdf"], "a/r.pdf"), None);
            assert_eq!(shown(docs, &["a/r.pdf", "b/r.pdf"], "b/r.pdf"), None);
        }
        // The core kept the name `sub/r.pdf` was first attached by: its text is not `b/r.pdf`'s.
        let kept = [doc(0, "r.pdf", "b/sub/r.pdf")];
        assert_eq!(shown(&kept, &["b/"], "b/r.pdf"), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A PDF attached to a chat opens in the panel as the text the core read from it, not as its
    /// bytes, though its first 8 KB hold no zero byte; and as the whole of it, though the file is
    /// larger than the panel reads.
    #[gpui::test]
    fn an_attached_pdf_shows_its_text(cx: &mut gpui::TestAppContext) {
        let dir = std::env::temp_dir().join(format!("larch-file-pdf-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("papers")).unwrap();
        let file = dir.join("papers/report.pdf");
        std::fs::write(&file, one_page_pdf("Rent is five dollars")).unwrap();
        let path = std::fs::canonicalize(&file).unwrap().display().to_string();
        let device = larch_app::default_device().unwrap();
        let core = Arc::new(larch_app::App::new(dir.join("data"), device, |_| {}).unwrap());
        let chat = core.new_chat(None).unwrap();
        core.attach(&chat, &path).unwrap();

        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        app.update_in(cx, |s, _, cx| {
            (s.core, s.data) = (Some(core), dir.join("data"));
            s.open = Some(chat);
            s.open_file(path, cx);
        });
        cx.run_until_parked();
        app.update_in(cx, |s, _, _| {
            let shown = s.file.shown.as_ref().expect("the file was read");
            assert!(shown.extracted && !shown.cut);
            assert!(shown.bytes > MAX_TEXT as u64);
            assert_eq!(shown.text().unwrap().trim(), "Rent is five dollars");
        });
        // The core may still hold a file of its own open, which Windows does not delete.
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A PDF of one page with `line` on it, larger than `MAX_TEXT`.
    fn one_page_pdf(line: &str) -> Vec<u8> {
        let stream = format!("BT /F1 12 Tf 72 720 Td ({line}) Tj ET");
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
            "<< /Type /Pages /Kids [4 0 R] /Count 1 >>".to_owned(),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_owned(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
             /Resources << /Font << /F1 3 0 R >> >> >>"
                .to_owned(),
            format!(
                "<< /Length {} >>\nstream\n{stream}\nendstream",
                stream.len()
            ),
        ];
        let mut out = String::from("%PDF-1.4\n");
        let mut table = String::from("0000000000 65535 f \n");
        for (i, o) in objects.iter().enumerate() {
            table += &format!("{:010} 00000 n \n", out.len());
            out += &format!("{} 0 obj\n{o}\nendobj\n", i + 1);
        }
        out += &format!("%{}\n", "x".repeat(MAX_TEXT));
        let xref = out.len();
        out += &format!(
            "xref\n0 6\n{table}trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        );
        out.into_bytes()
    }

    #[test]
    fn a_drawing_keeps_its_colours_and_its_shape() {
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100"><rect width="200" height="100" fill="#ff8000"/></svg>"##;
        let png = draw_svg(svg).unwrap();
        let drawn = image::load_from_memory(&png).unwrap().to_rgba8();
        // Four times its own size at most, and red still red.
        assert_eq!(drawn.dimensions(), (800, 400));
        assert_eq!(drawn.get_pixel(400, 200).0, [255, 128, 0, 255]);
        assert!(draw_svg(b"not a drawing").is_err());
    }

    #[test]
    fn long_names_and_paths_are_fitted_before_they_are_drawn() {
        assert_eq!(middle("totals.py", 26), "totals.py");
        let long = middle("receipts-for-the-whole-of-2026-final.csv", 26);
        assert_eq!(long, "receipts-for-the-…inal.csv");
        assert_eq!(long.chars().count(), 26);
        assert_eq!(tail("~/Receipts", 32), "~/Receipts");
        let path = tail("~/Documents/Household/Receipts/2026/totals.py", 32);
        assert_eq!(path, "…/Receipts/2026/totals.py");
        // No folder's name fits: the end as it is, and never past the limit.
        assert_eq!(
            tail("a-very-long-name-with-no-folder.txt", 12),
            "…-folder.txt"
        );
        assert_eq!(
            middle("ünïcödé-nämé-thät-ïs-löng.md", 12).chars().count(),
            12
        );
    }

    /// The editor takes exact, small UTF-8 text with one kind of line ending, and says which.
    #[test]
    fn a_file_loads_to_edit_only_when_a_save_can_put_it_back() {
        assert_eq!(endings("a\nb\n".into()), Ok(("a\nb\n".into(), false)));
        assert_eq!(endings("a\r\nb\r\n".into()), Ok(("a\nb\n".into(), true)));
        assert_eq!(endings("no end".into()), Ok(("no end".into(), false)));
        for mixed in ["a\r\nb\n", "a\rb", "a\r\rb\n"] {
            assert!(endings(mixed.into()).is_err(), "{mixed:?}");
        }

        let dir = std::env::temp_dir().join(format!("larch-file-edit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let at = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            std::fs::write(&p, bytes).unwrap();
            p.to_str().unwrap().to_owned()
        };
        let p = at("dos.txt", "é\r\nb\r\n".as_bytes());
        assert_eq!(load_edit(&p), Ok(("é\nb\n".into(), true)));
        // Bytes a lossy read would change, a NUL and a file past the limit are all refused.
        assert!(load_edit(&at("latin1.txt", b"caf\xe9\n")).is_err());
        assert!(load_edit(&at("nul.txt", b"a\0b")).is_err());
        assert!(load_edit(&at("big.txt", &vec![b'a'; MAX_EDIT as usize + 1])).is_err());
        assert!(load_edit(&at("fits.txt", &vec![b'a'; MAX_EDIT as usize])).is_ok());
        assert!(load_edit(dir.join("none.txt").to_str().unwrap()).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A quote reads back from the message that carried it, whatever its text and its file's
    /// name hold, and nothing else in a message reads as one.
    #[test]
    fn a_quote_goes_out_ahead_of_the_message_and_reads_back_from_it() {
        let at = |path: &str, lines, text: &str| Quote {
            path: path.into(),
            lines,
            text: text.into(),
        };
        let quote = |lines, text: &str| at("/home/me/Receipts/totals.py", lines, text);
        let one = quote(Some((13, 20)), "def totals(rows):\n    return rows");
        assert_eq!(
            one.sent(),
            "[larch-quote 1] {\"path\":\"/home/me/Receipts/totals.py\",\"lines\":[13,20],\"bytes\":33}\n```\ndef totals(rows):\n    return rows\n```\n\n"
        );
        assert_eq!(one.label(), "totals.py · lines 13–20");
        assert_eq!(quote(Some((4, 4)), "x").label(), "totals.py · line 4");
        // Backticks, a fence of its own, blank lines at either end, text that is not ASCII, text
        // that is itself a quote, and names with a newline, a quote mark or the look of a line
        // number all survive the trip, exact.
        let all = [
            one.clone(),
            quote(Some((4, 4)), "a `b` c"),
            quote(None, "```rust\nlet x = 1;\n```\n\n````\nmore"),
            quote(Some((1, 3)), "\n\n  é — 日本語\n\n"),
            quote(None, &one.sent()),
            at("/w/odd\nname \"q\", line 4", Some((2, 2)), "x"),
            at("/w/notes, lines 3-9", None, "y"),
            at("/w/日本.txt:\n```", Some((7, 9)), "z"),
        ];
        for typed in [
            "Why is this slow?",
            "",
            "From /w/a.py, lines 1-2:\n```\nx\n```\n\nand then",
        ] {
            let sent = quotes_text(&all) + &own_text(typed);
            assert_eq!(split_quotes(&sent), (all.to_vec(), typed), "{typed:?}");
        }
        // A message saved with its end trimmed still shows its quote.
        let trimmed = quotes_text(&all[..1]);
        assert_eq!(split_quotes(trimmed.trim_end()), (all[..1].to_vec(), ""));

        // What the user typed or pasted is their text, with or without quotes ahead of it: a
        // whole quote copied from a chat, with backslashes of their own in front, and messages
        // saved before quotes were sent this way.
        let pasted = one.sent() + "see above";
        for typed in [
            pasted.clone(),
            format!("\\{pasted}"),
            format!("\\\\{pasted}"),
            "\\ not a quote".into(),
            "From /home/me/a.py, lines 1-2:\n```\nx\n```\n\nwhy?".into(),
            "From notes.md:\n```\nx\n```".into(),
        ] {
            let own = own_text(&typed);
            assert_eq!(split_quotes(&own), (vec![], typed.as_str()));
            let sent = quotes_text(&all[..2]) + &own;
            assert_eq!(split_quotes(&sent), (all[..2].to_vec(), typed.as_str()));
        }

        // Only the exact form is a quote. Each of these is shown whole, as text.
        let head = |h: &str| format!("[larch-quote 1] {h}\n```\nabc\n```\n\n");
        let good = head(r#"{"bytes":3,"lines":[1,2],"path":"/w/a.py"}"#);
        assert_eq!(split_quotes(&good).0, [at("/w/a.py", Some((1, 2)), "abc")]);
        let long = "a".repeat(MAX_QUOTE + 1);
        for bad in [
            // No full path, so nothing a click could open.
            head(r#"{"bytes":3,"lines":[1,2],"path":"a.py"}"#),
            head(r#"{"bytes":3,"lines":[1,2],"path":"../../etc/passwd"}"#),
            head(r#"{"bytes":3,"lines":[1,2],"path":""}"#),
            head(r#"{"bytes":3,"lines":[1,2]}"#),
            // A length that is not the text's, or lines that are not a range.
            head(r#"{"bytes":2,"lines":[1,2],"path":"/w/a.py"}"#),
            head(r#"{"bytes":4,"lines":[1,2],"path":"/w/a.py"}"#),
            head(r#"{"bytes":999,"lines":[1,2],"path":"/w/a.py"}"#),
            head(r#"{"bytes":-3,"lines":[1,2],"path":"/w/a.py"}"#),
            head(r#"{"bytes":3,"lines":[0,2],"path":"/w/a.py"}"#),
            head(r#"{"bytes":3,"lines":[2,1],"path":"/w/a.py"}"#),
            head(r#"{"bytes":3,"lines":[1,2,3],"path":"/w/a.py"}"#),
            head(r#"{"bytes":3,"lines":"1-2","path":"/w/a.py"}"#),
            head(r#"{"bytes":3,"path":"/w/a.py"}"#),
            head("not json"),
            // Another version, no fence, a fence that does not close, text run on after it.
            good.replacen("quote 1", "quote 2", 1),
            good.replacen("```\nabc", "abc", 1),
            good.replacen("abc\n```", "abc\n``", 1),
            good.trim_end().to_owned() + "more",
            good.trim_end().to_owned() + "\nmore",
            // More than one quote may hold.
            format!(
                "[larch-quote 1] {{\"bytes\":{},\"lines\":null,\"path\":\"/w/a.py\"}}\n```\n{long}\n```\n\n",
                long.len()
            ),
            // A length that ends inside a character.
            "[larch-quote 1] {\"bytes\":1,\"lines\":null,\"path\":\"/w/a.py\"}\n```\né\n```\n\n"
                .into(),
        ] {
            assert_eq!(split_quotes(&bad), (vec![], bad.as_str()));
        }
    }

    /// A pick from a text file is its characters, exact: blank lines and spaces at its ends
    /// stay, and its lines are the ones it names.
    #[test]
    fn a_pick_from_a_file_is_its_text_exact() {
        let (lines, _) = lines_of("ab\r\n\r\n  é — 日本語  \n\nlast\n");
        assert_eq!(lines.len(), 5);
        let of = |a, b| Quote::of_lines(&lines, a, b);
        assert_eq!(of((0, 0), (4, 4)).1, "ab\n\n  é — 日本語  \n\nlast");
        // Blank lines at either end are part of the pick, and counted.
        assert_eq!(of((1, 0), (3, 0)), ((2, 3), "\n  é — 日本語  ".into()));
        assert_eq!(of((1, 0), (4, 0)), ((2, 4), "\n  é — 日本語  \n".into()));
        // Stopping at a line's start takes neither that line nor the ending before it.
        assert_eq!(of((0, 0), (1, 0)), ((1, 1), "ab".into()));
        assert_eq!(of((2, 2), (2, 5)), ((3, 3), "é ".into()));
        // An end inside a character falls back to its start, never splitting it.
        assert_eq!(of((2, 2), (2, 3)).1, "");
        let q = Quote {
            path: "/w/a.txt".into(),
            lines: Some((2, 4)),
            text: of((1, 0), (4, 0)).1,
        };
        assert_eq!(split_quotes(&q.sent()), (vec![q.clone()], ""));
    }

    /// A refused send's parts of files come back ahead of those picked since, each once, and
    /// none is dropped for the limit on adding them.
    #[test]
    fn quotes_given_back_join_those_picked_since() {
        let q = |n: usize| Quote {
            path: format!("/w/{n}.py"),
            lines: Some((n + 1, n + 1)),
            text: "x".into(),
        };
        let sent: Vec<Quote> = (0..MAX_QUOTES).map(q).collect();
        let since: Vec<Quote> = (MAX_QUOTES - 2..MAX_QUOTES + 3).map(q).collect();
        let both = merge_quotes(sent.clone(), since);
        assert_eq!(both, (0..MAX_QUOTES + 3).map(q).collect::<Vec<_>>());
        assert_eq!(merge_quotes(sent.clone(), vec![]), sent);
        assert_eq!(merge_quotes(vec![], sent.clone()), sent);
        // All of them still read back from the message that carries them.
        assert_eq!(split_quotes(&quotes_text(&both)).0, both);
    }

    /// A box on a picture becomes the pixels under it, and the cut is those pixels.
    #[test]
    fn a_box_on_a_picture_cuts_the_pixels_under_it() {
        // Drawn whole and centred, never larger than itself.
        assert_eq!(fit((800, 400), (400., 400.)), (0., 100., 400., 200.));
        assert_eq!(fit((100, 50), (400., 400.)), (150., 175., 100., 50.));
        assert_eq!(fit((100, 50), (0., 0.)).2, 0.);
        // Either corner first; past the edge is the edge; a box with no area is none.
        assert_eq!(
            region((200, 100), (0.25, 0.5), (0.75, 1.)),
            Some((50, 50, 100, 50))
        );
        assert_eq!(
            region((200, 100), (0.75, 1.), (0.25, 0.5)),
            Some((50, 50, 100, 50))
        );
        assert_eq!(
            region((200, 100), (-1., -1.), (2., 2.)),
            Some((0, 0, 200, 100))
        );
        assert_eq!(region((200, 100), (0.5, 0.2), (0.5, 0.8)), None);

        let mut picture = image::RgbaImage::from_pixel(4, 2, image::Rgba([255, 0, 0, 255]));
        picture.put_pixel(3, 1, image::Rgba([0, 0, 255, 255]));
        let mut png = Vec::new();
        image::DynamicImage::from(picture)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let cut = image::load_from_memory(&crop(&png, (2, 1, 2, 1)).unwrap()).unwrap();
        assert_eq!((cut.width(), cut.height()), (2, 1));
        assert_eq!(cut.to_rgba8().get_pixel(1, 0).0, [0, 0, 255, 255]);
        assert!(crop(b"not a picture", (0, 0, 1, 1)).is_err());
    }

    /// Done shows the file as it is on disk, not as it was read before the edit: a reload or a
    /// refused save leaves the read-only text behind the file.
    #[gpui::test]
    fn done_shows_the_file_as_it_is_on_disk(cx: &mut gpui::TestAppContext) {
        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        let file = std::env::temp_dir().join(format!("larch-done-{}.txt", std::process::id()));
        std::fs::write(&file, "ours\n").unwrap();
        let path = file.to_str().unwrap().to_owned();
        app.update_in(cx, |s, _, cx| s.open_file(path.clone(), cx));
        cx.run_until_parked();
        // A change of the same length that keeps the file's time: its size and time do not show it.
        let time = std::fs::metadata(&file).unwrap().modified().unwrap();
        std::fs::write(&file, "hers\n").unwrap();
        let handle = std::fs::File::options().write(true).open(&file).unwrap();
        handle.set_modified(time).unwrap();
        drop(handle);
        app.update_in(cx, |s, w, cx| {
            s.file.edit = Some(Edit {
                id: 1,
                path: path.clone(),
                crlf: false,
                was: "hers\n".into(),
                saving: false,
                conflict: false,
            });
            s.discard_file(w, cx);
        });
        cx.run_until_parked();
        app.update_in(cx, |s, _, _| {
            let shown = s.file.shown.as_ref().and_then(Shown::text);
            assert_eq!(shown.as_deref(), Some("hers"));
        });
        std::fs::remove_file(&file).unwrap();
    }

    /// An edit that is not saved, or still being saved, keeps the panel on its file and the
    /// app on its chat: another chat, Home, a new chat, another page, another file and closing
    /// the panel all leave everything as it was, and all work again once the edit has ended.
    #[gpui::test]
    fn an_unsaved_edit_keeps_its_file_and_its_chat(cx: &mut gpui::TestAppContext) {
        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        let path = "/w/notes.txt";
        app.update_in(cx, |s, w, cx| {
            s.open_chat("moe".into(), cx);
            assert_eq!((s.page, s.open.as_deref()), (Page::Chat, Some("moe")));
            s.composer.update(cx, |i, cx| i.set_text("half typed", cx));
            s.open_file(path.into(), cx);
            let th = editor_theme(&Theme::light(s.prefs.light));
            let editor = cx.new(|cx| TextInput::new(cx, "", true, 1, th));
            editor.update(cx, |i, cx| i.set_text("typed, not saved", cx));
            s.file.editor = Some(editor);
            s.file.edit = Some(Edit {
                id: 7,
                path: path.into(),
                crlf: false,
                was: "as loaded".into(),
                saving: false,
                conflict: false,
            });
            let _ = w;
        });
        type Move = fn(&mut Ecl, &mut Window, &mut Context<Ecl>);
        let moves: [(&str, Move); 7] = [
            ("another chat", |s, _, cx| s.open_chat("report".into(), cx)),
            ("Home", |s, _, cx| s.go(Page::Home, cx)),
            ("Settings", |s, _, cx| s.go(Page::Settings, cx)),
            ("a new chat", |s, w, cx| s.new_chat(w, cx)),
            ("another file", |s, _, cx| {
                s.open_file("/w/other.txt".into(), cx)
            }),
            ("closing the panel", |s, _, cx| s.close_file(cx)),
            ("the tour", |s, _, cx| crate::tour::start(s, cx)),
        ];
        let held = |s: &Ecl, cx: &App| {
            (
                (s.page, s.open.clone(), s.file.want.clone()),
                s.file.edit.as_ref().map(|e| (e.id, e.was.clone())),
                s.file.editor.as_ref().map(|i| i.read(cx).text.clone()),
                s.composer.read(cx).text.clone(),
                s.tour.is_some(),
            )
        };
        let before = app.update_in(cx, |s, _, cx| held(s, cx));
        assert_eq!(
            before.0,
            (Page::Chat, Some("moe".into()), Some(path.into()))
        );
        assert_eq!(before.2.as_deref(), Some("typed, not saved"));
        for saving in [false, true] {
            for (name, go) in moves {
                app.update_in(cx, |s, w, cx| {
                    s.file.edit.as_mut().unwrap().saving = saving;
                    s.toast = None;
                    go(s, w, cx);
                    s.file.edit.as_mut().unwrap().saving = false;
                    assert_eq!(held(s, cx), before, "{name}, saving: {saving}");
                    assert!(s.toast.is_some(), "{name} says why");
                });
            }
        }
        // A clean edit under a save is held too, and nothing asks to drop it meanwhile.
        app.update_in(cx, |s, w, cx| {
            let editor = s.file.editor.clone().unwrap();
            editor.update(cx, |i, cx| i.set_text("as loaded", cx));
            assert!(!s.file_dirty(cx) && !s.file_held(cx));
            s.file.edit.as_mut().unwrap().saving = true;
            assert!(s.file_held(cx));
            s.discard_file(w, cx);
            s.reload_file(w, cx);
            s.go(Page::Home, cx);
            assert_eq!(s.file.edit.as_ref().map(|e| e.id), Some(7));
            assert_eq!(s.page, Page::Chat);
            // The save over, the edit ends and the chat can be left.
            s.file.edit.as_mut().unwrap().saving = false;
            s.discard_file(w, cx);
            assert!(s.file.edit.is_none());
            s.open_chat("report".into(), cx);
            assert_eq!((s.page, s.open.as_deref()), (Page::Chat, Some("report")));
            assert!(s.file.want.is_none());
            // What was typed for the chat left waits there.
            assert_eq!(s.composer.read(cx).text, "");
            s.open_chat("moe".into(), cx);
            assert_eq!(s.composer.read(cx).text, "half typed");
        });
    }

    /// Reload takes the file's new text only once it has loaded: a file since deleted, or no
    /// longer text, leaves the edit as it was, its changes still unsaved and the choice still
    /// asked.
    #[test]
    fn a_reload_that_fails_keeps_the_edit() {
        let dir = std::env::temp_dir().join(format!("larch-file-reload-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("notes.txt");
        let path = p.to_str().unwrap().to_owned();
        let kept = |e: &Edit| (e.was.clone(), e.crlf, e.conflict);
        let mut edit = Edit {
            id: 1,
            path: path.clone(),
            crlf: true,
            was: "as loaded\n".into(),
            saving: false,
            conflict: true,
        };
        // What a save compares the file with: the bytes it was loaded from.
        assert_eq!(edit.on_disk(&edit.was), "as loaded\r\n");

        std::fs::write(&p, b"caf\xe9\n").unwrap();
        assert!(edit.reload(load_edit(&path)).is_err());
        assert_eq!(kept(&edit), ("as loaded\n".into(), true, true));
        std::fs::remove_file(&p).unwrap();
        assert!(edit.reload(load_edit(&path)).is_err());
        assert_eq!(kept(&edit), ("as loaded\n".into(), true, true));

        std::fs::write(&p, "theirs\n").unwrap();
        assert_eq!(edit.reload(load_edit(&path)), Ok("theirs\n".into()));
        assert_eq!(kept(&edit), ("theirs\n".into(), false, false));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The window with the file at `path` open and being edited: `typed` in the editor, over
    /// `was`, and changed on disk since.
    fn editing<'a>(
        cx: &'a mut gpui::TestAppContext,
        path: &str,
        was: &str,
        typed: &str,
    ) -> (Entity<Ecl>, &'a mut gpui::VisualTestContext) {
        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        app.update_in(cx, |s, _, cx| {
            s.open_file(path.into(), cx);
            let th = editor_theme(&Theme::light(s.prefs.light));
            let editor = cx.new(|cx| TextInput::new(cx, "", true, 1, th));
            editor.update(cx, |i, cx| i.set_text(typed, cx));
            s.file.editor = Some(editor);
            s.file.edit = Some(Edit {
                id: 1,
                path: path.into(),
                crlf: false,
                was: was.into(),
                saving: false,
                conflict: true,
            });
        });
        cx.run_until_parked();
        (app, cx)
    }

    /// A quit that no window took still asks about an unsaved edit, and one with nothing unsaved
    /// goes on.
    #[gpui::test]
    fn a_quit_with_no_window_in_front_asks_too(cx: &mut gpui::TestAppContext) {
        let (app, cx) = editing(cx, &full("notes.txt"), "as loaded", "mine");
        assert!(cx.cx.update(quit_asks));
        let asked = cx.pending_prompt().map(|(question, _)| question);
        assert_eq!(asked.as_deref(), Some("Quit without saving?"));
        cx.simulate_prompt_answer("Keep editing");
        cx.run_until_parked();
        assert!(app.update_in(cx, |s, _, cx| s.file_dirty(cx)));

        app.update_in(cx, |s, _, _| s.file.edit = None);
        assert!(!cx.cx.update(quit_asks) && !cx.has_pending_prompt());
    }

    /// "Restart Larch", on the screen shown once the GPU has stopped, asks about an unsaved edit.
    #[gpui::test]
    fn a_restart_after_a_failure_asks_too(cx: &mut gpui::TestAppContext) {
        let (app, cx) = editing(cx, &full("notes.txt"), "as loaded", "mine");
        app.update(cx, |s, cx| {
            s.failed = Some("The GPU does not answer.".into());
            cx.notify();
        });
        cx.run_until_parked();
        let button = cx.debug_bounds("restart").expect("it is drawn");
        cx.simulate_click(button.center(), Default::default());
        let asked = cx.pending_prompt().map(|(question, _)| question);
        assert_eq!(asked.as_deref(), Some("Restart without saving?"));
        cx.simulate_prompt_answer("Keep editing");
        cx.run_until_parked();
        assert!(app.update_in(cx, |s, _, cx| s.file_dirty(cx)));
    }

    /// An app ended without a question keeps an unsaved edit in a file of its own, and the next
    /// starts tell of it. The file being edited is left alone.
    #[gpui::test]
    fn an_edit_a_quit_leaves_unsaved_is_kept(cx: &mut gpui::TestAppContext) {
        let dir = std::env::temp_dir().join(format!("larch-file-keep-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (file, data) = (dir.join("notes.txt"), dir.join("data"));
        std::fs::write(&file, "as loaded\r\n").unwrap();
        let device = larch_app::default_device().unwrap();
        let core = Arc::new(larch_app::App::new(data.clone(), device, |_| {}).unwrap());
        let (app, cx) = editing(cx, file.to_str().unwrap(), "as loaded\n", "mine\n");
        app.update_in(cx, |s, _, _| {
            (s.core, s.data) = (Some(core), data.clone());
            s.file.edit.as_mut().unwrap().crlf = true;
        });
        assert_eq!(unsaved_edit(&data), None);
        // What a platform calls as the app ends, a question or not.
        cx.cx.update(|cx| cx.shutdown());

        let kept = unsaved_edit(&data).expect("the edit was kept");
        assert!(kept.starts_with(data.join(UNSAVED)));
        assert!(kept.to_str().unwrap().ends_with("-notes.txt"));
        assert_eq!(std::fs::read(&kept).unwrap(), b"mine\r\n");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&kept).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        assert_eq!(std::fs::read(&file).unwrap(), b"as loaded\r\n");
        // Told of again until the user is done with it, and then no more.
        assert_eq!(unsaved_edit(&data).as_ref(), Some(&kept));
        std::fs::remove_file(&kept).unwrap();
        std::fs::write(data.join(UNSAVED).join(".DS_Store"), "").unwrap();
        assert_eq!(unsaved_edit(&data), None);

        // The longest name a file can have still gets a file.
        keep_unsaved(&data, &format!("/w/{}.txt", "é".repeat(120)), "x").unwrap();
        let long = unsaved_edit(&data).unwrap();
        assert_eq!(long.extension().and_then(|e| e.to_str()), Some("txt"));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Reload asks before it replaces what was typed, and a file that can no longer be read
    /// leaves it even after a yes.
    #[gpui::test]
    fn reload_asks_before_it_drops_what_was_typed(cx: &mut gpui::TestAppContext) {
        let file = std::env::temp_dir().join(format!("larch-reload-{}.txt", std::process::id()));
        std::fs::write(&file, "theirs\n").unwrap();
        let (app, cx) = editing(cx, file.to_str().unwrap(), "as loaded\n", "mine\n");
        let text = |s: &Ecl, cx: &App| s.file.editor.as_ref().unwrap().read(cx).text.clone();
        let reload = |cx: &mut gpui::VisualTestContext, answer: &str| {
            app.update_in(cx, |s, w, cx| s.reload_file(w, cx));
            cx.run_until_parked();
            assert!(cx.has_pending_prompt(), "asks first");
            cx.simulate_prompt_answer(answer);
            cx.run_until_parked();
            app.update_in(cx, |s, _, cx| (text(s, cx), s.file_dirty(cx)))
        };
        assert_eq!(reload(cx, "Keep editing"), ("mine\n".into(), true));
        std::fs::rename(&file, file.with_extension("gone")).unwrap();
        assert_eq!(reload(cx, "Reload"), ("mine\n".into(), true));
        std::fs::rename(file.with_extension("gone"), &file).unwrap();
        assert_eq!(reload(cx, "Reload"), ("theirs\n".into(), false));
        // With nothing typed there is nothing to ask.
        std::fs::write(&file, "later\n").unwrap();
        app.update_in(cx, |s, w, cx| s.reload_file(w, cx));
        cx.run_until_parked();
        assert!(!cx.has_pending_prompt());
        assert_eq!(app.update_in(cx, |s, _, cx| text(s, cx)), "later\n");
        std::fs::remove_file(&file).unwrap();
    }

    /// Undo in the editor back to the text as loaded leaves nothing to save, and Redo is a change
    /// again. A file loaded over the edit starts afresh: Undo does not bring the old text back.
    #[gpui::test]
    fn undo_in_the_editor_keeps_unsaved_right(cx: &mut gpui::TestAppContext) {
        let file = std::env::temp_dir().join(format!("larch-undo-{}.txt", std::process::id()));
        std::fs::write(&file, "as loaded\n").unwrap();
        cx.update(|cx| cx.bind_keys(crate::input::bindings()));
        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        app.update_in(cx, |s, _, cx| {
            s.open_chat("moe".into(), cx);
            s.open_file(file.to_str().unwrap().into(), cx);
        });
        cx.run_until_parked();
        app.update_in(cx, |s, w, cx| s.edit_file(w, cx));
        cx.run_until_parked();
        let m = if cfg!(target_os = "macos") {
            "cmd"
        } else {
            "ctrl"
        };
        let mut after = |keys: &str| {
            cx.simulate_keystrokes(&keys.replace('M', m));
            app.update_in(cx, |s, _, cx| {
                let text = s.file.editor.as_ref().unwrap().read(cx).text.clone();
                (text, s.file_dirty(cx))
            })
        };
        assert_eq!(after("M-a x"), ("x".into(), true));
        assert_eq!(after("M-z"), ("as loaded\n".into(), false));
        assert_eq!(after("M-shift-z"), ("x".into(), true));
        assert_eq!(after("M-z"), ("as loaded\n".into(), false));
        std::fs::write(&file, "theirs\n").unwrap();
        app.update_in(cx, |s, w, cx| s.reload_file(w, cx));
        cx.run_until_parked();
        for keys in ["M-z", "M-shift-z"] {
            cx.simulate_keystrokes(&keys.replace('M', m));
            app.update_in(cx, |s, _, cx| {
                let text = &s.file.editor.as_ref().unwrap().read(cx).text;
                assert_eq!(text, "theirs\n");
                assert!(!s.file_dirty(cx));
            });
        }
        std::fs::remove_file(&file).unwrap();
    }

    /// Coming back to the window while the file is still being read starts no second read beside
    /// the first: one more follows it, for what may have changed meanwhile.
    #[gpui::test]
    fn a_file_still_being_read_is_not_read_beside_itself(cx: &mut gpui::TestAppContext) {
        let (_events, rx) = futures::channel::mpsc::unbounded();
        let (app, cx) = cx.add_window_view(|w, cx| Ecl::new(Ok(None), false, false, rx, w, cx));
        let file = std::env::temp_dir().join(format!("larch-again-{}.txt", std::process::id()));
        std::fs::write(&file, "ours\n").unwrap();
        let path = file.to_str().unwrap().to_owned();
        app.update_in(cx, |s, _, cx| {
            let before = s.file.reads;
            s.open_file(path.clone(), cx);
            for _ in 0..5 {
                s.refresh_file(cx);
            }
            s.open_file(path.clone(), cx);
            assert_eq!(s.file.reads, before + 1);
        });
        cx.run_until_parked();
        app.update_in(cx, |s, _, cx| {
            assert_eq!(s.file.reads, 2, "one read more, after the first");
            assert!(s.file.reading.is_none() && s.file.shown.is_some());
            // Another file does not wait for this one, and a read that has ended holds nothing.
            s.refresh_file(cx);
            s.open_file(full("larch-no-such-file"), cx);
            assert_eq!(s.file.reads, 4);
        });
        std::fs::remove_file(&file).unwrap();
    }

    /// Only the newest read, for the file and chat now open, is taken when it ends.
    #[test]
    fn a_read_that_ends_late_is_not_taken() {
        let (a, chat) = ("/w/a.py", Some("one".to_owned()));
        let mut panel = Panel {
            want: Some(a.into()),
            reads: 2,
            ..Panel::default()
        };
        assert!(panel.takes(2, a, &chat, &chat));
        // An older read of the same file ending after a newer one began.
        assert!(!panel.takes(1, a, &chat, &chat));
        // The same path beside another chat, whose text of the document differs.
        assert!(!panel.takes(2, a, &chat, &Some("two".into())));
        assert!(!panel.takes(2, a, &chat, &None));
        // Another file opened meanwhile, or none.
        panel.want = Some("/w/b.py".into());
        assert!(!panel.takes(2, a, &chat, &chat));
        panel.want = None;
        assert!(!panel.takes(2, a, &chat, &chat));
    }

    /// A read stops at its limit however large the file, and never opens what is not a file.
    #[test]
    fn only_a_regular_file_is_read_and_only_to_the_limit() {
        let dir = std::env::temp_dir().join(format!("larch-file-bounded-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("grows.svg");
        std::fs::write(&file, vec![b'a'; 10]).unwrap();
        assert_eq!(bounded(&file, 10).unwrap(), (vec![b'a'; 10], false));
        // Grown past the limit since its size was looked at: cut, not read whole.
        std::fs::write(&file, vec![b'a'; 4096]).unwrap();
        assert_eq!(bounded(&file, 10).unwrap(), (vec![b'a'; 10], true));
        assert!(bounded(&dir, 10).is_err());
        assert!(bounded(&dir.join("none"), 10).is_err());
        #[cfg(unix)]
        {
            // A pipe with no writer would hold an open for good; a link to it is no better.
            let pipe = dir.join("pipe");
            let made = std::process::Command::new("mkfifo").arg(&pipe).status();
            assert!(made.is_ok_and(|s| s.success()), "mkfifo");
            let link = dir.join("link.svg");
            std::os::unix::fs::symlink(&pipe, &link).unwrap();
            for p in [&pipe, &link] {
                assert_eq!(bounded(p, 10).unwrap_err().to_string(), NOT_A_FILE);
                let shown = read(p.to_str().unwrap());
                assert!(matches!(&shown.body, Body::No(why) if why == NOT_A_FILE));
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Copy gives the text as shown, which is not always the file's bytes.
    #[test]
    fn copy_takes_the_text_as_it_is_shown() {
        let dir = std::env::temp_dir().join(format!("larch-file-copy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let copied = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            std::fs::write(&p, bytes).unwrap();
            read(p.to_str().unwrap()).text()
        };
        // Line ends become line feeds and the last one goes; a blank last line stays.
        assert_eq!(copied("dos.txt", b"a\r\nb\r\n").as_deref(), Some("a\nb"));
        assert_eq!(copied("unix.txt", b"a\nb\n\n").as_deref(), Some("a\nb\n"));
        assert_eq!(copied("bare.txt", b"a\nb").as_deref(), Some("a\nb"));
        // Bytes that are not UTF-8 are copied as the mark they are shown as.
        assert_eq!(
            copied("latin1.txt", b"caf\xe9\n").as_deref(),
            Some("caf\u{fffd}")
        );
        // A file past the limit gives what is shown of it: whole lines of its start.
        let long = "line\n".repeat(MAX_TEXT / 5 + 10);
        let cut = copied("long.txt", long.as_bytes()).unwrap();
        assert!(cut.len() < MAX_TEXT && cut.ends_with("line") && long.starts_with(&cut));
        assert_eq!(copied("picture.png", b"\x89PNG\r\n\x1a\n"), None);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sizes_read_in_their_unit() {
        assert_eq!(size(812), "812 B");
        assert_eq!(size(3482), "3.4 KB");
        assert_eq!(size(1_258_291), "1.2 MB");
    }
}
