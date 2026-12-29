//! V1 (vision): the model adapter for pictures in `strata-wm --serve`.
//!
//! Upstream's GGUF engine (`engine/src/program/generate.cpp` at the pin 3f72fa2, the `--vision` / `GENI` path) is followed
//! exactly; the picture reader is upstream's `strata-vision` (terminal/tools/vision, the own Qwen tower) driven by the
//! Python server, which writes one embeddings file per request:
//!
//!   GENI <max_new> [key=value ...] <embeddings file> <id,id,...>
//!
//! The file is one or more SVE1 records in prompt order: int32 'SVE1', n, nx, ny, n_embd, then n x n_embd f32 (rows
//! already projected to the model width by the mmproj merger). Each picture's rows go to its run of n <|image_pad|>
//! tokens. Everything model-specific sits here:
//!   * the pad id (GGUF `qwen4exp.ple.image_token_id`, else 248056) - it stays the cell's token id, so the PLE n-gram
//!     hash reads it for picture cells, as upstream;
//!   * the positions: interleaved M-RoPE (rope sections 11/11/10, pair i -> stream i % 3), mtmd's layout: a picture
//!     at text position p takes t = p, h = p + y, w = p + x for row j = y * nx + x, and the text after it continues
//!     at p + max(nx, ny); cells past the prompt continue from there;
//!   * the cell keys the prefix reuse compares: a picture is its grid plus the server's key (`img_keys=`, the
//!     normalised picture bytes' hash) or, without keys, its rows' hash.
use std::io::Read;
use wm_core::gguf::GgufFile;
use wm_engine::ImgRows;

pub const D: usize = 2048;
const SVE1: i32 = 0x3145_5653;

/// The model's picture pad token: GGUF metadata when present (upstream's name), else Qwen4's.
pub fn image_pad(files: &[GgufFile]) -> u32 {
    files
        .iter()
        .find_map(|f| f.metadata.get("qwen4exp.ple.image_token_id").and_then(|v| v.as_u64()))
        .map_or(248056, |v| v as u32)
}

pub struct Picture {
    pub n: usize,
    pub nx: usize,
    pub ny: usize,
    pub rows: Vec<f32>,
}

/// The pictures of one embeddings file, in prompt order (upstream's checks and messages).
pub fn read_sve(path: &str, width: usize) -> Result<Vec<Picture>, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("cannot open {path}: {e}"))?;
    let mut out = vec![];
    loop {
        let mut hb = [0u8; 20];
        let mut got = 0;
        while got < 20 {
            let k = f.read(&mut hb[got..]).map_err(|e| format!("{path}: {e}"))?;
            if k == 0 {
                break;
            }
            got += k;
        }
        if got == 0 {
            break;
        }
        let h: Vec<i32> = hb.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if got != 20 || h[0] != SVE1 || h[1] < 1 || h[2] < 1 || h[3] < 1 || h[2] as i64 * h[3] as i64 != h[1] as i64 || h[4] != width as i32 {
            return Err(format!("bad embeddings file (expected strata-vision records of width {width})"));
        }
        let n = h[1] as usize;
        let mut b = vec![0u8; n * width * 4];
        f.read_exact(&mut b).map_err(|_| "short embeddings file".to_string())?;
        let rows = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        out.push(Picture { n, nx: h[2] as usize, ny: h[3] as usize, rows });
    }
    Ok(out)
}

fn fnv1a(bytes: &[u8], mut h: u64) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}
const FNV0: u64 = 0xcbf2_9ce4_8422_2325;

/// How a model's prompt holds a picture: `pad` marks the places that take a row of `width` values; `rows_end`: (the token behind each grid row, the one behind the last).
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub pad: u32,
    pub width: usize,
    pub rows_end: Option<(u32, u32)>,
}

impl Layout {
    /// NemoChonk: [IMG] places, [IMG_BREAK] behind each row, [IMG_END] behind the last (mistral_common), 3072 values.
    pub const NEMO: Layout = Layout { pad: 10, width: 3072, rows_end: Some((12, 13)) };

    pub fn qwen(files: &[GgufFile]) -> Layout {
        Layout { pad: image_pad(files), width: D, rows_end: None }
    }
}

/// A picture's span in a prompt: cells [start, start + len) and its key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub len: usize,
    pub key: u64,
}

/// A request's pictures placed in its prompt.
pub struct Placed {
    pub rows: ImgRows,
    pub spans: Vec<Span>,
    /// (t, h, w) of cells 0 .. cells
    pub table: Vec<i32>,
}

/// Places `pics` on the pad runs of `ids` (upstream generate.cpp, GENI): rows, spans and the position table of
/// `cells` cells (the state's capacity: decode reads it past the prompt).
pub fn place(ids: &[u32], layout: Layout, pics: Vec<Picture>, keys: &[u64], cells: usize) -> Result<Placed, String> {
    let Layout { pad, width, rows_end } = layout;
    let n = ids.len();
    if n > cells {
        return Err(format!("prompt ({n} tokens) exceeds position table ({cells})"));
    }
    let mut table = vec![0i32; cells * 3];
    let mut put = |c: usize, t: usize, h: usize, w: usize| {
        table[c * 3] = t as i32;
        table[c * 3 + 1] = h as i32;
        table[c * 3 + 2] = w as i32;
    };
    let mut rows = ImgRows { d: width, ..ImgRows::default() };
    let mut spans = vec![];
    let npics = pics.len();
    let (mut p, mut i, mut k) = (0usize, 0usize, 0usize);
    while i < n {
        if ids[i] != pad {
            put(i, p, p, p);
            p += 1;
            i += 1;
            continue;
        }
        let Some(im) = pics.get(k) else { return Err("the prompt has more images than the embeddings file".into()) };
        k += 1;
        // NemoChonk's grid rows are each followed by a token of their own (kept as text); elsewhere the pads are one run
        let len = if rows_end.is_some() { im.n + im.ny } else { im.n };
        let fits = i + len <= n
            && (0..len).all(|j| match rows_end {
                Some((brk, end)) if j % (im.nx + 1) == im.nx => ids[i + j] == if j + 1 == len { end } else { brk },
                _ => ids[i + j] == pad,
            });
        if !fits {
            return Err(format!("image {k} has {} rows but fewer <|image_pad|> tokens", im.n));
        }
        // what the prefix reuse compares: the grid and the server's key (else the rows)
        let grid = [im.n as u64, im.nx as u64, im.ny as u64];
        let mut h = fnv1a(&grid.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), FNV0);
        h = if keys.len() == npics {
            fnv1a(&keys[k - 1].to_le_bytes(), h)
        } else {
            fnv1a(&im.rows.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), h)
        };
        spans.push(Span { start: i, len, key: h });
        let base = rows.rows.len() / width;
        rows.rows.extend_from_slice(&im.rows);
        if rows_end.is_some() {
            // positions are the cells themselves
            for j in 0..len {
                put(i + j, p + j, p + j, p + j);
                if j % (im.nx + 1) != im.nx {
                    rows.cells.insert(i + j, base + j - j / (im.nx + 1));
                }
            }
            p += len;
        } else {
            for j in 0..im.n {
                let (y, x) = (j / im.nx, j % im.nx);
                put(i + j, p, p + y, p + x);
                rows.cells.insert(i + j, base + j);
            }
            p += im.nx.max(im.ny);
        }
        i += len;
    }
    if k != npics {
        return Err("the embeddings file has more images than the prompt".into());
    }
    if n > 0 && ids[n - 1] == pad {
        return Err("the prompt cannot end in an image".into());
    }
    for c in n..cells {
        let q = p + (c - n);
        put(c, q, q, q);
    }
    Ok(Placed { rows, spans, table })
}

/// The longest prefix two prompts share as cells: `common` equal token ids, cut before the first picture that is
/// not the same picture (same start, length and key) in both.
pub fn common_cells(common: usize, a: &[Span], b: &[Span]) -> usize {
    let mut c = common;
    for s in a.iter().chain(b) {
        if s.start < c && !(a.contains(s) && b.contains(s)) {
            c = s.start;
        }
    }
    c
}

/// Spans still inside a state cut back to `len` cells (a span the cut crosses keeps its shorter length, so it never
/// matches a whole picture again).
pub fn truncate(spans: &mut Vec<Span>, len: usize) {
    spans.retain(|s| s.start < len);
    for s in spans.iter_mut() {
        s.len = s.len.min(len - s.start);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pic(nx: usize, ny: usize, v: f32) -> Picture {
        Picture { n: nx * ny, nx, ny, rows: vec![v; nx * ny * D] }
    }

    fn lay(pad: u32) -> Layout {
        Layout { pad, width: D, rows_end: None }
    }

    #[test]
    fn nemo_rows_end_in_tokens_of_their_own() {
        let l = Layout::NEMO;
        // text, a picture of 3 x 2, text
        let ids = [5, 10, 10, 10, 12, 10, 10, 10, 13, 6];
        let pic = Picture { n: 6, nx: 3, ny: 2, rows: (0..6).flat_map(|r| vec![r as f32; l.width]).collect() };
        let pl = place(&ids, l, vec![pic], &[3], 16).unwrap();
        assert_eq!(pl.spans, vec![Span { start: 1, len: 8, key: pl.spans[0].key }]);
        let row = |c: usize| pl.rows.row(c).map(|r| r[0]);
        assert_eq!((0..10).map(row).collect::<Vec<_>>(), [None, Some(0.), Some(1.), Some(2.), None, Some(3.), Some(4.), Some(5.), None, None]);
        assert_eq!(pl.table[9 * 3], 9);
        for bad in [[5, 10, 10, 10, 13, 10, 10, 10, 13, 6], [5, 10, 10, 10, 12, 10, 10, 10, 12, 6], [5, 10, 10, 10, 10, 10, 10, 12, 13, 6]] {
            let pic = Picture { n: 6, nx: 3, ny: 2, rows: vec![0.; 6 * l.width] };
            assert!(place(&bad, l, vec![pic], &[3], 16).is_err());
        }
    }

    #[test]
    fn positions_follow_mtmd() {
        const P: u32 = 9;
        // text a b, picture 3x2, text c d
        let ids = [1, 2, P, P, P, P, P, P, 3, 4];
        let pl = place(&ids, lay(P), vec![pic(3, 2, 0.5)], &[], 16).unwrap();
        let at = |c: usize| (pl.table[c * 3], pl.table[c * 3 + 1], pl.table[c * 3 + 2]);
        assert_eq!(at(0), (0, 0, 0));
        assert_eq!(at(1), (1, 1, 1));
        assert_eq!(at(2), (2, 2, 2)); // row 0: y 0 x 0
        assert_eq!(at(4), (2, 2, 4)); // y 0 x 2
        assert_eq!(at(5), (2, 3, 2)); // y 1 x 0
        assert_eq!(at(7), (2, 3, 4)); // y 1 x 2
        assert_eq!(at(8), (5, 5, 5)); // p = 2 + max(3, 2)
        assert_eq!(at(9), (6, 6, 6));
        assert_eq!(at(10), (7, 7, 7)); // decode continues
        assert_eq!(pl.spans, vec![Span { start: 2, len: 6, key: pl.spans[0].key }]);
        assert!(pl.rows.row(2).is_some() && pl.rows.row(8).is_none() && pl.rows.row(1).is_none());
    }

    #[test]
    fn errors_match_upstream() {
        const P: u32 = 9;
        assert!(place(&[1, P, P, 2], lay(P), vec![pic(3, 1, 0.)], &[], 8).err().unwrap().contains("fewer <|image_pad|>"));
        assert!(place(&[1, P, 2], lay(P), vec![], &[], 8).err().unwrap().contains("more images than the embeddings"));
        assert!(place(&[1, 2], lay(P), vec![pic(1, 1, 0.)], &[], 8).err().unwrap().contains("more images than the prompt"));
        assert!(place(&[1, P], lay(P), vec![pic(1, 1, 0.)], &[], 8).err().unwrap().contains("cannot end in an image"));
    }

    #[test]
    fn keys_decide_reuse() {
        const P: u32 = 9;
        let ids = [1, P, P, 2, 3];
        let a = place(&ids, lay(P), vec![pic(2, 1, 0.5)], &[7], 8).unwrap().spans;
        let b = place(&ids, lay(P), vec![pic(2, 1, 0.9)], &[7], 8).unwrap().spans; // same key, other bits: same picture
        let c = place(&ids, lay(P), vec![pic(2, 1, 0.5)], &[8], 8).unwrap().spans; // another picture
        assert_eq!(common_cells(5, &a, &b), 5);
        assert_eq!(common_cells(5, &a, &c), 1);
        assert_eq!(common_cells(5, &a, &[]), 1); // text-only request against a state that read a picture
        let mut t = a.clone();
        truncate(&mut t, 2);
        assert_eq!(common_cells(5, &t, &a), 1);
        // without keys the rows decide
        let d = place(&ids, lay(P), vec![pic(2, 1, 0.5)], &[], 8).unwrap().spans;
        let e = place(&ids, lay(P), vec![pic(2, 1, 0.6)], &[], 8).unwrap().spans;
        assert_eq!(common_cells(5, &d, &e), 1);
    }

    #[test]
    fn reads_sve_records() {
        let dir = std::env::temp_dir().join(format!("wm-sve-{}", std::process::id()));
        let mut b = vec![];
        for (n, nx, ny, v) in [(2, 2, 1, 1.0f32), (1, 1, 1, 2.0)] {
            for x in [SVE1, n, nx, ny, D as i32] {
                b.extend_from_slice(&x.to_le_bytes());
            }
            for _ in 0..n as usize * D {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(&dir, &b).unwrap();
        let p = read_sve(dir.to_str().unwrap(), D).unwrap();
        assert_eq!((p.len(), p[0].n, p[0].nx, p[1].rows[0]), (2, 2, 2, 2.0));
        std::fs::write(&dir, &b[..b.len() - 4]).unwrap();
        assert!(read_sve(dir.to_str().unwrap(), D).err().unwrap().contains("short"));
        let _ = std::fs::remove_file(&dir);
    }
}
