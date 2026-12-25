//! GGUF (v2/v3) reader: header, metadata and tensor directory, with the tensor data memory-mapped.
//!
//! Spec: ggml `docs/gguf.md`. Little-endian only. Tensor dims are stored innermost first (ne[0] = row length).
//! Sizes of unknown tensor types come from the gap to the next tensor's offset (as `tools/gguf_inventory.py`).

use crate::ggml::GgmlType;
use memmap2::Mmap;
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Format(String),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io: {e}"),
            Error::Format(s) => write!(f, "gguf: {s}"),
        }
    }
}
impl std::error::Error for Error {}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(untagged)]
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
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64,
            Value::U16(v) => v as u64,
            Value::U32(v) => v as u64,
            Value::U64(v) => v,
            Value::I8(v) if v >= 0 => v as u64,
            Value::I16(v) if v >= 0 => v as u64,
            Value::I32(v) if v >= 0 => v as u64,
            Value::I64(v) if v >= 0 => v as u64,
            _ => return None,
        })
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => self.as_u64().map(|v| v as f64),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the row length (contiguous).
    pub dims: Vec<u64>,
    pub type_id: u32,
    /// Offset relative to the start of the data section.
    pub offset: u64,
    /// Byte size: from the type table when known, else the gap to the next tensor (or end of file).
    pub size: u64,
    pub size_from_table: bool,
}

impl TensorInfo {
    pub fn ggml_type(&self) -> Option<GgmlType> {
        GgmlType::from_id(self.type_id)
    }
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
    pub fn type_name(&self) -> String {
        self.ggml_type()
            .map(|t| t.name().to_string())
            .unwrap_or_else(|| format!("type{}", self.type_id))
    }
}

pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    pub data_offset: u64,
    pub file_size: u64,
    mmap: Mmap,
}

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.p.checked_add(n).filter(|&e| e <= self.b.len());
        match end {
            Some(e) => {
                let s = &self.b[self.p..e];
                self.p = e;
                Ok(s)
            }
            None => Err(Error::Format(format!(
                "truncated header at byte {} (need {n})",
                self.p
            ))),
        }
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().unwrap())
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.arr()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > (1 << 30) {
            return Err(Error::Format(format!(
                "string length {n} at byte {}",
                self.p
            )));
        }
        let s = self.take(n as usize)?;
        Ok(String::from_utf8_lossy(s).into_owned())
    }
    fn value(&mut self, ty: u32, depth: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            9 => {
                if depth > 4 {
                    return Err(Error::Format("nested arrays deeper than 4".into()));
                }
                let et = self.u32()?;
                let n = self.u64()?;
                if n > (1 << 28) {
                    return Err(Error::Format(format!("array length {n}")));
                }
                let mut v = Vec::with_capacity(n.min(1 << 20) as usize);
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::Array(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            t => return Err(Error::Format(format!("unknown metadata value type {t}"))),
        })
    }
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let f = File::open(&path)?;
        // SAFETY: read-only map of a weight file; we never write it, and treat concurrent modification as unsupported.
        let mmap = unsafe { Mmap::map(&f)? };
        let file_size = mmap.len() as u64;
        let mut c = Cursor { b: &mmap, p: 0 };
        if c.take(4)? != b"GGUF" {
            return Err(Error::Format(format!(
                "{}: not a GGUF file (bad magic)",
                path.display()
            )));
        }
        let version = c.u32()?;
        if !(2..=3).contains(&version) {
            return Err(Error::Format(format!("unsupported GGUF version {version}")));
        }
        let n_tensors = c.u64()?;
        let n_kv = c.u64()?;
        let mut metadata = BTreeMap::new();
        for _ in 0..n_kv {
            let k = c.string()?;
            let ty = c.u32()?;
            let v = c.value(ty, 0)?;
            metadata.insert(k, v);
        }
        let mut tensors = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = c.string()?;
            let nd = c.u32()?;
            if nd > 8 {
                return Err(Error::Format(format!("{name}: {nd} dims")));
            }
            let dims = (0..nd).map(|_| c.u64()).collect::<Result<Vec<_>>>()?;
            let type_id = c.u32()?;
            let offset = c.u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                type_id,
                offset,
                size: 0,
                size_from_table: false,
            });
        }
        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(Error::Format(format!("alignment {alignment}")));
        }
        let data_offset = (c.p as u64).div_ceil(alignment) * alignment;
        // sizes: table where the type is known, else the gap to the next offset
        let mut order: Vec<usize> = (0..tensors.len()).collect();
        order.sort_by_key(|&i| tensors[i].offset);
        let data_len = file_size.saturating_sub(data_offset);
        for (k, &i) in order.iter().enumerate() {
            let next = order
                .get(k + 1)
                .map(|&j| tensors[j].offset)
                .unwrap_or(data_len);
            let gap = next.saturating_sub(tensors[i].offset);
            let t = &mut tensors[i];
            match t.ggml_type().and_then(|g| g.bytes_for(t.n_elements())) {
                Some(sz) => {
                    t.size = sz;
                    t.size_from_table = true;
                    if sz > gap {
                        return Err(Error::Format(format!(
                            "{}: {} bytes but only {gap} before the next tensor",
                            t.name, sz
                        )));
                    }
                }
                None => t.size = gap,
            }
            if t.offset + t.size > data_len {
                return Err(Error::Format(format!(
                    "{}: runs past the end of the file",
                    t.name
                )));
            }
        }
        Ok(GgufFile {
            path,
            version,
            metadata,
            tensors,
            alignment,
            data_offset,
            file_size,
            mmap,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// The tensor's raw bytes (memory-mapped; pages are read on first touch).
    pub fn tensor_data(&self, t: &TensorInfo) -> &[u8] {
        let s = (self.data_offset + t.offset) as usize;
        &self.mmap[s..s + t.size as usize]
    }

    /// Drop `part` of this file's mapping from RAM (the page cache too): for a loader that has made its own copy and needs the memory. False: not this file's.
    /// The data stays valid; touching it reads the disk again.
    pub fn forget(&self, part: &[u8]) -> bool {
        let (base, at) = (self.mmap.as_ptr() as usize, part.as_ptr() as usize);
        if at < base || at + part.len() > base + self.mmap.len() {
            return false;
        }
        // whole pages only
        let (a, b) = ((at - base).next_multiple_of(4096), (at - base + part.len()) / 4096 * 4096);
        #[cfg(target_os = "linux")]
        if let (true, Ok(f)) = (a < b, File::open(&self.path)) {
            use std::os::fd::AsRawFd;
            extern "C" {
                fn madvise(p: *mut std::ffi::c_void, n: usize, advice: i32) -> i32;
                fn posix_fadvise(fd: i32, off: i64, n: i64, advice: i32) -> i32;
            }
            // SAFETY: whole pages inside a read-only file mapping; MADV_DONTNEED (4) only unmaps them. POSIX_FADV_DONTNEED = 4.
            unsafe {
                madvise((base + a) as *mut _, b - a, 4);
                posix_fadvise(f.as_raw_fd(), a as i64, (b - a) as i64, 4);
            }
        }
        true
    }
    pub fn meta_str(&self, k: &str) -> Option<&str> {
        self.metadata.get(k).and_then(|v| v.as_str())
    }
    pub fn meta_u64(&self, k: &str) -> Option<u64> {
        self.metadata.get(k).and_then(|v| v.as_u64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn s(b: &mut Vec<u8>, x: &str) {
        b.extend((x.len() as u64).to_le_bytes());
        b.extend(x.as_bytes());
    }

    /// A two-tensor GGUF v3 written by hand: F32 [4, 2] and Q8_0 [32, 1].
    #[test]
    fn roundtrip_synthetic() {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(2u64.to_le_bytes()); // tensors
        b.extend(2u64.to_le_bytes()); // kv
        s(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "qwen4exp");
        s(&mut b, "general.alignment");
        b.extend(4u32.to_le_bytes());
        b.extend(32u32.to_le_bytes());
        s(&mut b, "a.f32");
        b.extend(2u32.to_le_bytes());
        b.extend(4u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        s(&mut b, "b.q8");
        b.extend(1u32.to_le_bytes());
        b.extend(32u64.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(32u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        let data_at = b.len();
        for i in 0..8 {
            b.extend((i as f32).to_le_bytes());
        }
        b.extend([7u8; 34]);
        let p = std::env::temp_dir().join(format!("wm-core-test-{}.gguf", std::process::id()));
        std::fs::File::create(&p).unwrap().write_all(&b).unwrap();
        let g = GgufFile::open(&p).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!(g.data_offset as usize, data_at);
        assert_eq!(g.meta_str("general.architecture"), Some("qwen4exp"));
        let a = g.tensor("a.f32").unwrap();
        assert_eq!((a.size, a.n_elements()), (32, 8));
        let d = g.tensor_data(a);
        assert_eq!(f32::from_le_bytes(d[28..32].try_into().unwrap()), 7.0);
        let q = g.tensor("b.q8").unwrap();
        assert_eq!(q.size, 34);
        assert!(g.tensor_data(q).iter().all(|&x| x == 7));
    }

    #[test]
    fn rejects_bad_magic() {
        let p = std::env::temp_dir().join(format!("wm-core-bad-{}.gguf", std::process::id()));
        std::fs::write(&p, b"NOPE0000000000000000000000").unwrap();
        assert!(GgufFile::open(&p).is_err());
        std::fs::remove_file(&p).ok();
    }
}
