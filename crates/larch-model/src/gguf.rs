//! GGUF v2/v3: the header, metadata and tensor table. Every length, count, offset and dims product is
//! checked against the file size before use, so a hostile file is an error, never a panic (row R9), and
//! memory stays within about 32 bytes (one `Value`) per byte of header.
// ponytail: typed arrays (`Vec<u8>`, `Vec<String>`, ...) would bring that to about 1x; it changes the
// `Value` API the tokenizer reads.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::time::SystemTime;

use larch_kernels::DType;
use larch_records::LoadError;

/// `LoadError::BadGguf` codes.
pub mod code {
    pub const MAGIC: u16 = 1;
    pub const VERSION: u16 = 2;
    pub const TRUNCATED: u16 = 3;
    pub const VALUE_TYPE: u16 = 4;
    pub const UTF8: u16 = 5;
    pub const TENSOR: u16 = 6;
    pub const ALIGNMENT: u16 = 7;
    /// A model key missing or out of range (offset 0), or a key given twice (the second's end).
    pub const KEY: u16 = 8;
    /// A tensor the model needs is missing (offset 0).
    pub const MISSING_TENSOR: u16 = 9;
    /// A file that does not fit the model it is loaded with: a projector of another width (offset 0).
    pub const MISMATCH: u16 = 10;
    /// A split model's part that is not its first, or parts that disagree (offset 0).
    pub const SPLIT: u16 = 11;
}

/// A metadata value, one variant per GGUF value type.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    /// Any non-negative integer.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v.into()),
            Value::U16(v) => Some(v.into()),
            Value::U32(v) => Some(v.into()),
            Value::U64(v) => Some(v),
            Value::I8(v) => u64::try_from(v).ok(),
            Value::I16(v) => u64::try_from(v).ok(),
            Value::I32(v) => u64::try_from(v).ok(),
            Value::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// Any float or non-negative integer, as f32.
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Value::F32(v) => Some(v),
            Value::F64(v) => Some(v as f32),
            _ => self.as_u64().map(|v| v as f32),
        }
    }

    /// The string of a `Str`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    /// The items of an `Arr`.
    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(a) => Some(a),
            _ => None,
        }
    }
}

/// One entry of the tensor table.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub ggml_type: u32,
    /// GGML order: `dims[0]` is the contiguous one (columns).
    pub dims: Vec<u64>,
    /// From the start of the data section.
    pub offset: u64,
    pub bytes: u64,
}

impl TensorInfo {
    /// Row-major larch shape: GGML's dims reversed.
    pub fn shape(&self) -> Vec<i64> {
        self.dims.iter().rev().map(|&d| d as i64).collect()
    }
}

/// A parsed GGUF header: metadata and tensor table, without the data section.
#[derive(Debug)]
pub struct Gguf {
    pub kv: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    /// Byte offset of the data section in the file.
    pub data_offset: u64,
}

/// GGML type id ↔ larch dtype, for the types the ops take (architecture 6.1).
const GGML_TYPES: [(u32, DType); 14] = [
    (0, DType::F32),
    (1, DType::F16),
    (2, DType::Q4_0),
    (6, DType::Q5_0),
    (8, DType::Q8_0),
    (10, DType::Q2K),
    (11, DType::Q3K),
    (12, DType::Q4K),
    (13, DType::Q5K),
    (14, DType::Q6K),
    (20, DType::IQ4NL),
    (21, DType::IQ3S),
    (23, DType::IQ4XS),
    (40, DType::Nvfp4),
];

/// GGML's bf16 type id: no op takes it, but a loader converts the tensors [`loads_bf16`] names.
pub const BF16: u32 = 30;
/// GGML's NVFP4 type id ([`DType::Nvfp4`]): only Inkling's loader applies its `.scale` tensors.
pub const NVFP4: u32 = 40;

/// Whether a loader reads tensor `name` in bf16: Qwen 4's indexer projections and head mix, as
/// side copies (an MTP block's bf16 routers are its drafter's, outside the trunk).
pub fn loads_bf16(name: &str) -> bool {
    name.contains(".indexer.") || name.starts_with("output_hc_")
}

/// The larch dtype of a GGML type id, or `UnsupportedQuant`.
pub fn dtype(ggml_type: u32) -> Result<DType, LoadError> {
    GGML_TYPES
        .iter()
        .find(|e| e.0 == ggml_type)
        .map(|e| e.1)
        .ok_or(LoadError::UnsupportedQuant(ggml_type))
}

/// The GGML type id of a dtype (the inverse of [`dtype`]).
pub fn ggml_type(t: DType) -> Option<u32> {
    GGML_TYPES.iter().find(|e| e.1 == t).map(|e| e.0)
}

struct Reader<R> {
    r: R,
    at: u64,
    len: u64,
}

impl<R: Read> Reader<R> {
    fn bad(&self, c: u16) -> LoadError {
        LoadError::BadGguf(c, self.at)
    }

    fn take(&mut self, n: u64) -> Result<Vec<u8>, LoadError> {
        if n > self.len - self.at {
            return Err(self.bad(code::TRUNCATED));
        }
        let mut v = vec![0; n as usize]; // n <= the file size
        self.r
            .read_exact(&mut v)
            .map_err(|_| self.bad(code::TRUNCATED))?;
        self.at += n;
        Ok(v)
    }

    fn arr<const N: usize>(&mut self) -> Result<[u8; N], LoadError> {
        if N as u64 > self.len - self.at {
            return Err(self.bad(code::TRUNCATED));
        }
        let mut a = [0; N];
        self.r
            .read_exact(&mut a)
            .map_err(|_| self.bad(code::TRUNCATED))?;
        self.at += N as u64;
        Ok(a)
    }

    fn u32(&mut self) -> Result<u32, LoadError> {
        Ok(u32::from_le_bytes(self.arr()?))
    }

    fn u64(&mut self) -> Result<u64, LoadError> {
        Ok(u64::from_le_bytes(self.arr()?))
    }

    /// A count of items each at least `min` bytes long, so it cannot exceed what is left.
    fn count(&mut self, min: u64) -> Result<u64, LoadError> {
        let n = self.u64()?;
        if n.saturating_mul(min) > self.len - self.at {
            return Err(self.bad(code::TRUNCATED));
        }
        Ok(n)
    }

    fn string(&mut self) -> Result<String, LoadError> {
        let n = self.count(1)?;
        let at = self.at;
        String::from_utf8(self.take(n)?).map_err(|_| LoadError::BadGguf(code::UTF8, at))
    }

    fn value(&mut self, ty: u32) -> Result<Value, LoadError> {
        Ok(match ty {
            0 => Value::U8(self.arr::<1>()?[0]),
            1 => Value::I8(self.arr::<1>()?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.arr()?)),
            3 => Value::I16(i16::from_le_bytes(self.arr()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(self.arr()?)),
            6 => Value::F32(f32::from_le_bytes(self.arr()?)),
            7 => Value::Bool(self.arr::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let elem = self.u32()?;
                if elem == 9 {
                    return Err(self.bad(code::VALUE_TYPE)); // nested arrays: no model uses them
                }
                let n = self.count(1)?;
                (0..n)
                    .map(|_| self.value(elem))
                    .collect::<Result<_, _>>()
                    .map(Value::Arr)?
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.arr()?)),
            12 => Value::F64(f64::from_le_bytes(self.arr()?)),
            _ => return Err(self.bad(code::VALUE_TYPE)),
        })
    }
}

impl Gguf {
    /// Parses the header and tables of a whole GGUF file held in `b`.
    pub fn parse(b: &[u8]) -> Result<Gguf, LoadError> {
        Gguf::read(b, b.len() as u64)
    }

    /// Parses the header and tables from `r`, the start of a GGUF file of `len` bytes; reads up to the
    /// end of the tensor table, not the data section.
    pub fn read(r: impl Read, len: u64) -> Result<Gguf, LoadError> {
        let mut r = Reader { r, at: 0, len };
        if r.take(4)? != b"GGUF" {
            return Err(LoadError::BadGguf(code::MAGIC, 0));
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err(LoadError::BadGguf(code::VERSION, 4));
        }
        let n_tensors = r.count(8)?;
        let n_kv = r.count(8)?;
        let mut kv = BTreeMap::new();
        for _ in 0..n_kv {
            let key = r.string()?;
            let ty = r.u32()?;
            if kv.insert(key, r.value(ty)?).is_some() {
                return Err(r.bad(code::KEY));
            }
        }
        let mut tensors = Vec::new();
        for _ in 0..n_tensors {
            let bad = LoadError::BadGguf(code::TENSOR, r.at);
            let name = r.string()?;
            let n_dims = r.u32()?;
            if !(1..=4).contains(&n_dims) {
                return Err(bad);
            }
            let dims = (0..n_dims)
                .map(|_| r.u64())
                .collect::<Result<Vec<_>, _>>()?;
            let ggml_type = r.u32()?;
            let offset = r.u64()?;
            let elems = dims
                .iter()
                .try_fold(1u64, |n, &d| n.checked_mul(d))
                .ok_or(bad)?;
            let bytes = match dtype(ggml_type) {
                Ok(t) if dims[0].is_multiple_of(t.block()) => (elems / t.block())
                    .checked_mul(t.block_bytes())
                    .ok_or(bad)?,
                Ok(_) => return Err(bad),
                // bf16, which only a loader's float side copies read (`loads_bf16`).
                Err(_) if ggml_type == BF16 => elems.checked_mul(2).ok_or(bad)?,
                Err(_) => 0, // unknown types are rejected when the model asks for the tensor
            };
            tensors.push(TensorInfo {
                name,
                ggml_type,
                dims,
                offset,
                bytes,
            });
        }
        let align = match kv.get("general.alignment") {
            None => 32,
            Some(v) => v
                .as_u64()
                .filter(|a| a.is_power_of_two())
                .ok_or(LoadError::BadGguf(code::ALIGNMENT, r.at))?,
        };
        let data_offset = r.at.next_multiple_of(align);
        for t in &tensors {
            let start = data_offset.checked_add(t.offset);
            let fits = t.offset.is_multiple_of(align)
                && start
                    .and_then(|s| s.checked_add(t.bytes))
                    .is_some_and(|e| e <= len);
            if !fits {
                return Err(LoadError::BadGguf(code::TENSOR, start.unwrap_or(u64::MAX)));
            }
        }
        one_of_each_name(&tensors)?;
        Ok(Gguf {
            kv,
            tensors,
            data_offset,
        })
    }

    /// The metadata value under `key`.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.kv.get(key)
    }

    /// The tensor named `name`.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

/// Refuses two tensors of one name, as llama.cpp does: a lookup would take one of them with no word
/// of the other.
fn one_of_each_name(tensors: &[TensorInfo]) -> Result<(), LoadError> {
    let mut seen = HashSet::with_capacity(tensors.len());
    match tensors.iter().find(|t| !seen.insert(t.name.as_str())) {
        Some(t) => Err(LoadError::BadGguf(code::TENSOR, t.offset)),
        None => Ok(()),
    }
}

/// A model's GGUF: one file, or the parts of a split one (`<stem>-00001-of-0000n.gguf` on, as
/// llama.cpp's gguf-split writes them) read as one file: the first part whole, then each later
/// part's data section at the next 4096-byte boundary of the data section, zeros between. Its
/// [`Gguf`] lists every part's tensors at those offsets, so a loader reads a split model as a
/// whole one; only a map needs the part itself ([`ModelFile::file`], [`ModelFile::part`]).
#[derive(Debug)]
pub struct ModelFile {
    parts: Vec<Part>,
    at: u64,
}

/// A part's file, its modified time as it was opened (None where the platform keeps none), and where
/// its bytes `data..len` sit in the joined file: from `start` on.
#[derive(Debug)]
struct Part {
    file: File,
    modified: Option<SystemTime>,
    start: u64,
    data: u64,
    len: u64,
}

impl Part {
    fn end(&self) -> u64 {
        self.start + self.len.saturating_sub(self.data)
    }

    /// Fails once the file is not the one opened: written to in place, which its length and modified
    /// time tell. (A file renamed over its path leaves this handle the old one.)
    fn unchanged(&self) -> io::Result<()> {
        let now = self.file.metadata()?;
        match (now.len(), now.modified().ok()) == (self.len, self.modified) {
            true => Ok(()),
            false => Err(io::Error::other(
                "the model file changed after it was loaded",
            )),
        }
    }
}

impl ModelFile {
    /// Opens the model at `path` and reads its header: a split model's from every part, which must
    /// be its first part's path. Each part's header is checked as [`Gguf::read`] checks a file's.
    pub fn open(path: &Path) -> Result<(ModelFile, Gguf), LoadError> {
        let open = |p: &Path| -> Result<Part, LoadError> {
            let file = File::open(p).map_err(|_| LoadError::Io)?;
            let meta = file.metadata().map_err(|_| LoadError::Io)?;
            Ok(Part {
                file,
                modified: meta.modified().ok(),
                start: 0,
                data: 0,
                len: meta.len(),
            })
        };
        let first = open(path)?;
        let mut g = Gguf::read(BufReader::new(&first.file), first.len)?;
        let mut parts = vec![first];
        let bad = LoadError::BadGguf(code::SPLIT, 0);
        let key = |g: &Gguf, k: &str| g.get(k).map(|v| v.as_u64().ok_or(bad));
        let n = key(&g, "split.count").transpose()?.unwrap_or(1);
        if n > 1 {
            let suffix = format!("-{:05}-of-{n:05}.gguf", 1);
            let name = path.file_name().and_then(|n| n.to_str());
            let stem = name.and_then(|n| n.strip_suffix(&suffix)).ok_or(bad)?;
            if key(&g, "split.no").transpose()? != Some(0) {
                return Err(bad);
            }
            for i in 1..n {
                let part =
                    open(&path.with_file_name(format!("{stem}-{:05}-of-{n:05}.gguf", i + 1)))?;
                let h = Gguf::read(BufReader::new(&part.file), part.len)?;
                let agree = key(&h, "split.no").transpose()? == Some(i)
                    && key(&h, "split.count").transpose()? == Some(n);
                if !agree {
                    return Err(bad);
                }
                // The data section's offset of this part's data: page-aligned, so every tensor stays
                // as aligned as in its part. Sums of the parts' lengths, which cannot overflow.
                let end = parts.last().map_or(0, Part::end);
                let off = end.saturating_sub(g.data_offset).next_multiple_of(4096);
                let start = g.data_offset + off;
                g.tensors.extend(h.tensors.into_iter().map(|t| TensorInfo {
                    offset: off + t.offset,
                    ..t
                }));
                parts.push(Part {
                    start,
                    data: h.data_offset,
                    ..part
                });
            }
            if key(&g, "split.tensors.count").transpose()? != Some(g.tensors.len() as u64) {
                return Err(bad);
            }
            one_of_each_name(&g.tensors)?;
        }
        Ok((ModelFile { parts, at: 0 }, g))
    }

    /// The joined file's length.
    pub fn len(&self) -> u64 {
        self.parts.last().map_or(0, Part::end)
    }

    /// Whether the joined file is empty (never, once opened).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The file itself, when the model is one file: what a map of the whole model needs.
    pub fn file(&self) -> Option<&File> {
        match &self.parts[..] {
            [p] => Some(&p.file),
            _ => None,
        }
    }

    /// The part file holding the joined file's byte `at` and that byte's offset in it.
    pub fn part(&self, at: u64) -> Option<(&File, u64)> {
        let p = self
            .parts
            .iter()
            .find(|p| (p.start..p.end()).contains(&at))?;
        Some((&p.file, p.data + (at - p.start)))
    }

    /// Fills `buf` from byte `at` of the joined file.
    pub fn read_exact_at(&self, mut at: u64, mut buf: &mut [u8]) -> Result<(), LoadError> {
        while !buf.is_empty() {
            match self.read_at(at, buf) {
                Ok(0) | Err(_) => return Err(LoadError::Io),
                Ok(n) => (at, buf) = (at + n as u64, &mut buf[n..]),
            }
        }
        Ok(())
    }

    /// Fills `buf` from byte `at` of the joined file without a cursor, so threads may read the same
    /// `ModelFile` at once. The bytes lie in one part, as a tensor's do; `UnexpectedEof` otherwise. It
    /// fails on a part written to since this opened it, whose bytes may be another model's: one fstat
    /// a read, after it, as a write changes the time before the bytes.
    pub fn read_exact_at_shared(&self, at: u64, buf: &mut [u8]) -> io::Result<()> {
        let end = at.checked_add(buf.len() as u64);
        let p = (self.parts.iter())
            .find(|p| p.start <= at && end.is_some_and(|e| e <= p.end()))
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        read_exact_at(&p.file, p.data + (at - p.start), buf)?;
        p.unchanged()
    }

    /// Whether `other` opened these files as they were opened here: a second open for reads beside
    /// a load's own must not find another model at the path.
    pub(crate) fn same_as(&self, other: &ModelFile) -> bool {
        let of = |p: &Part| (p.len, p.modified);
        (self.parts.iter().map(of)).eq(other.parts.iter().map(of))
    }

    /// Reads of every part skip the page cache from now on, where the platform can (macOS's
    /// `F_NOCACHE`; elsewhere nothing changes): for a reader of bytes it keeps in memory of its own.
    /// The setting holds for this `ModelFile`'s open files, which no other `ModelFile` shares.
    pub fn skip_page_cache(&self) -> io::Result<()> {
        #[cfg(target_os = "macos")]
        for p in &self.parts {
            larch_sys::no_page_cache(&p.file)?;
        }
        Ok(())
    }

    /// Reads into `buf` from byte `at` of the joined file, up to the end of the part (or the zeros
    /// before the next) that holds it; 0 at the end.
    fn read_at(&self, at: u64, buf: &mut [u8]) -> io::Result<usize> {
        let Some(i) = self.parts.iter().position(|p| at < p.end()) else {
            return Ok(0);
        };
        let p = &self.parts[i];
        if at < p.start {
            let n = buf.len().min((p.start - at) as usize);
            buf[..n].fill(0);
            return Ok(n);
        }
        let n = buf.len().min((p.end() - at) as usize);
        let mut f = &p.file;
        f.seek(SeekFrom::Start(p.data + (at - p.start)))?;
        f.read(&mut buf[..n])
    }
}

/// Reads, for each of `ids` in order, the `row` bytes at `at + id * row` of `file` into `out`, with
/// up to [`ROW_READERS`] positional reads at once. A prompt's rows of a table far larger than memory
/// (Qwen 4's 11.5 GB n-gram table) are mostly not in the page cache, so each read waits on the disk:
/// about 80 us on a 24 GB M5, where one at a time took 0.63 s of a 512-token prefill's 1.40 s.
// ponytail: Windows serializes reads on one synchronous handle, so its rows still read one at a time;
// open a handle per reader if Windows prefill shows it.
pub fn read_rows(file: &File, at: u64, row: u64, ids: &[u64], out: &mut [u8]) -> io::Result<()> {
    let len = usize::try_from(row).map_err(|_| io::ErrorKind::InvalidInput)?;
    if len == 0 || out.len() != ids.len() * len {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let read = |ids: &[u64], out: &mut [u8]| {
        ids.iter()
            .zip(out.chunks_exact_mut(len))
            .try_for_each(|(&id, dst)| {
                let from = id
                    .checked_mul(row)
                    .and_then(|o| o.checked_add(at))
                    .ok_or(io::ErrorKind::InvalidInput)?;
                read_exact_at(file, from, dst)
            })
    };
    // A reader per few rows: a decode step's 16 rows take 4, a prefill's thousands all of them.
    let readers = (ids.len() / 4).clamp(1, ROW_READERS);
    if readers == 1 {
        return read(ids, out);
    }
    let per = ids.len().div_ceil(readers);
    std::thread::scope(|sc| {
        let jobs: Vec<_> = (ids.chunks(per).zip(out.chunks_mut(per * len)))
            .map(|(ids, out)| sc.spawn(move || read(ids, out)))
            .collect();
        jobs.into_iter()
            .try_for_each(|j| j.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
    })
}

/// The most positional reads [`read_rows`] has in flight: an SSD serves a queue that deep far
/// faster than one read at a time, and the readers mostly wait on it, not on a core.
pub(crate) const ROW_READERS: usize = 32;

/// Fills `buf` from byte `at` of `file` without moving a cursor another reader shares.
pub(crate) fn read_exact_at(file: &File, at: u64, buf: &mut [u8]) -> io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_exact_at(file, buf, at)
    }
    #[cfg(windows)]
    {
        let (mut at, mut buf) = (at, buf);
        while !buf.is_empty() {
            match std::os::windows::fs::FileExt::seek_read(file, buf, at)? {
                0 => return Err(io::ErrorKind::UnexpectedEof.into()),
                n => (at, buf) = (at + n as u64, &mut buf[n..]),
            }
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, at, buf);
        Err(io::ErrorKind::Unsupported.into())
    }
}

/// Writes all of `buf` at byte `at` of `file` without moving a cursor another thread shares.
pub(crate) fn write_all_at(file: &File, at: u64, buf: &[u8]) -> io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::write_all_at(file, buf, at)
    }
    #[cfg(windows)]
    {
        let (mut at, mut buf) = (at, buf);
        while !buf.is_empty() {
            match std::os::windows::fs::FileExt::seek_write(file, buf, at)? {
                0 => return Err(io::ErrorKind::WriteZero.into()),
                n => (at, buf) = (at + n as u64, &buf[n..]),
            }
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, at, buf);
        Err(io::ErrorKind::Unsupported.into())
    }
}

impl Read for ModelFile {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.read_at(self.at, buf)?;
        self.at += n as u64;
        Ok(n)
    }
}

impl Seek for ModelFile {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let at = match to {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::End(d) => self.len().checked_add_signed(d),
            SeekFrom::Current(d) => self.at.checked_add_signed(d),
        };
        self.at = at.ok_or(io::ErrorKind::InvalidInput)?;
        Ok(self.at)
    }
}

/// Writes a GGUF v3 file: metadata, then each tensor as `(name, GGML dims, type, bytes)`.
pub fn write(
    kv: &[(impl AsRef<str>, Value)],
    tensors: &[(impl AsRef<str>, Vec<u64>, u32, Vec<u8>)],
) -> Vec<u8> {
    let table: Vec<(&str, Vec<u64>, u32, u64)> = tensors
        .iter()
        .map(|(n, d, t, data)| (n.as_ref(), d.clone(), *t, data.len() as u64))
        .collect();
    let mut o = header(kv, &table);
    for (_, _, _, data) in tensors {
        o.extend(data);
        o.resize(o.len().next_multiple_of(32), 0);
    }
    o
}

/// A GGUF v3 file up to its data section: metadata, then each tensor as `(name, GGML dims, type,
/// byte length)`, whose data follows in the order given, each at the next multiple of 32 (the
/// default `general.alignment`).
pub fn header(
    kv: &[(impl AsRef<str>, Value)],
    tensors: &[(impl AsRef<str>, Vec<u64>, u32, u64)],
) -> Vec<u8> {
    fn string(o: &mut Vec<u8>, s: &str) {
        o.extend((s.len() as u64).to_le_bytes());
        o.extend(s.as_bytes());
    }
    fn value(o: &mut Vec<u8>, v: &Value) {
        match v {
            Value::U8(x) => o.push(*x),
            Value::I8(x) => o.push(*x as u8),
            Value::U16(x) => o.extend(x.to_le_bytes()),
            Value::I16(x) => o.extend(x.to_le_bytes()),
            Value::U32(x) => o.extend(x.to_le_bytes()),
            Value::I32(x) => o.extend(x.to_le_bytes()),
            Value::F32(x) => o.extend(x.to_le_bytes()),
            Value::Bool(x) => o.push(u8::from(*x)),
            Value::Str(s) => string(o, s),
            Value::Arr(a) => {
                o.extend(a.first().map_or(4, ty).to_le_bytes());
                o.extend((a.len() as u64).to_le_bytes());
                a.iter().for_each(|x| value(o, x));
            }
            Value::U64(x) => o.extend(x.to_le_bytes()),
            Value::I64(x) => o.extend(x.to_le_bytes()),
            Value::F64(x) => o.extend(x.to_le_bytes()),
        }
    }
    fn ty(v: &Value) -> u32 {
        match v {
            Value::U8(_) => 0,
            Value::I8(_) => 1,
            Value::U16(_) => 2,
            Value::I16(_) => 3,
            Value::U32(_) => 4,
            Value::I32(_) => 5,
            Value::F32(_) => 6,
            Value::Bool(_) => 7,
            Value::Str(_) => 8,
            Value::Arr(_) => 9,
            Value::U64(_) => 10,
            Value::I64(_) => 11,
            Value::F64(_) => 12,
        }
    }
    let mut o = b"GGUF".to_vec();
    o.extend(3u32.to_le_bytes());
    o.extend((tensors.len() as u64).to_le_bytes());
    o.extend((kv.len() as u64).to_le_bytes());
    for (k, v) in kv {
        string(&mut o, k.as_ref());
        o.extend(ty(v).to_le_bytes());
        value(&mut o, v);
    }
    let mut off = 0u64;
    for (name, dims, t, len) in tensors {
        string(&mut o, name.as_ref());
        o.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|d| o.extend(d.to_le_bytes()));
        o.extend(t.to_le_bytes());
        o.extend(off.to_le_bytes());
        off = (off + len).next_multiple_of(32);
    }
    o.resize(o.len().next_multiple_of(32), 0);
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    /// read_rows gathers each id's row in order, on one reader and on many, and fails, not reads
    /// short, past the file's end.
    #[test]
    fn rows_read_in_order() {
        let (at, row, n) = (100u64, 72u64, 4096u64);
        let file: Vec<u8> = (0..at + row * n).map(|i| (i * 7 + i / 251) as u8).collect();
        let path = std::env::temp_dir().join(format!("larch-rows-{}", std::process::id()));
        std::fs::write(&path, &file).unwrap();
        let f = File::open(&path).unwrap();
        for count in [1usize, 3, 16, 1000] {
            let ids: Vec<u64> = (0..count as u64).map(|i| (i * 2654435761) % n).collect();
            let mut out = vec![0u8; count * row as usize];
            read_rows(&f, at, row, &ids, &mut out).unwrap();
            for (&id, got) in ids.iter().zip(out.chunks_exact(row as usize)) {
                let from = (at + id * row) as usize;
                assert_eq!(
                    got,
                    &file[from..from + row as usize],
                    "{count} rows, id {id}"
                );
            }
        }
        let mut out = vec![0u8; 20 * row as usize];
        let mut ids = vec![0u64; 20];
        ids[17] = n;
        assert!(
            read_rows(&f, at, row, &ids, &mut out).is_err(),
            "past the end"
        );
        assert!(
            read_rows(&f, at, row, &ids[..2], &mut out).is_err(),
            "out's length"
        );
        std::fs::remove_file(&path).unwrap();
    }

    /// A read fails once its part was written to in place, though the length is as it was, and goes
    /// on in the other part; a second open tells the two files apart.
    #[test]
    fn a_part_written_in_place_fails_its_reads() {
        let dir = std::env::temp_dir().join(format!("larch-changed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = |i: usize| dir.join(format!("m-{i:05}-of-00002.gguf"));
        let parts = crate::tiny::split(&crate::tiny::gguf(crate::Arch::Llama, 1), 2);
        let hour = std::time::Duration::from_secs(3600);
        for (i, b) in parts.iter().enumerate() {
            std::fs::write(file(i + 1), b).unwrap();
            // Written long before the load: file times may be only milliseconds fine.
            let f = File::options().write(true).open(file(i + 1)).unwrap();
            f.set_modified(SystemTime::now() - hour).unwrap();
        }
        let (f, g) = ModelFile::open(&file(1)).unwrap();
        let (first, last) = (&g.tensors[0], g.tensors.last().unwrap());
        let read = |t: &TensorInfo| {
            let mut b = vec![0; t.bytes as usize];
            f.read_exact_at_shared(g.data_offset + t.offset, &mut b)
        };
        assert!(read(first).is_ok() && read(last).is_ok());
        assert!(ModelFile::open(&file(1)).unwrap().0.same_as(&f));
        std::fs::write(file(2), &parts[1]).unwrap();
        assert!(read(first).is_ok() && read(last).is_err());
        assert!(!ModelFile::open(&file(1)).unwrap().0.same_as(&f));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
