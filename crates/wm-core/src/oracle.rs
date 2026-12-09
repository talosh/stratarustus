//! Oracle dumps written by the reference engine (`bench/oracle/dump.sh`), and their comparison.
//!
//! The native q4lite path (Q6/Q8 packs) needs `--spec` and the token graph, so generate mode's `--dump-layers` and
//! `--dump-logits` write nothing there. The dumps come from the verifier instead (upstream `core/verify.cpp`):
//! - `taps.bin` (`STRATA_TAP_FILE`, `STRATA_TAP_LAYERS`): header i32 ['STAP', 1, n_embd, n_taps], i32 layer ids[n_taps];
//!   then per verified row: i32 position, i32 input token, n_taps x n_embd f32 (each tapped layer's output).
//! - `logits.bin` (`STRATA_LOGITS_DUMP`): per verify window: i32 ['LOGS', T, n_vocab, record], i64 pos0, T x n_vocab f32.
//!
//! Speculative windows are rolled back and re-verified, so a position can appear more than once. The last record
//! for a position is the one the engine kept.

use std::collections::BTreeMap;
use std::path::Path;

fn i32_at(b: &[u8], o: usize) -> Result<i32, String> {
    b.get(o..o + 4)
        .map(|x| i32::from_le_bytes(x.try_into().unwrap()))
        .ok_or_else(|| format!("truncated at {o}"))
}

pub struct Taps {
    pub n_embd: usize,
    pub layers: Vec<i32>,
    /// position -> (input token, n_taps x n_embd) of the last record for that position
    pub rows: BTreeMap<i64, (i32, Vec<f32>)>,
    pub records: usize,
}

impl Taps {
    pub fn read(p: &Path) -> Result<Self, String> {
        let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
        if i32_at(&b, 0)? != 0x50415453 || i32_at(&b, 4)? != 1 {
            return Err(format!("{}: not a STAP v1 file", p.display()));
        }
        let n_embd = i32_at(&b, 8)? as usize;
        let nt = i32_at(&b, 12)? as usize;
        let layers = (0..nt)
            .map(|i| i32_at(&b, 16 + 4 * i))
            .collect::<Result<Vec<_>, _>>()?;
        let mut o = 16 + 4 * nt;
        let per = nt * n_embd * 4;
        let mut rows = BTreeMap::new();
        let mut records = 0;
        while o < b.len() {
            if o + 8 + per > b.len() {
                return Err(format!("{}: truncated record at {o}", p.display()));
            }
            let pos = i32_at(&b, o)? as i64;
            let tok = i32_at(&b, o + 4)?;
            rows.insert(pos, (tok, floats(&b[o + 8..o + 8 + per])));
            o += 8 + per;
            records += 1;
        }
        Ok(Taps {
            n_embd,
            layers,
            rows,
            records,
        })
    }
    pub fn layer<'a>(&self, row: &'a [f32], i: usize) -> &'a [f32] {
        &row[i * self.n_embd..(i + 1) * self.n_embd]
    }
}

pub struct Logits {
    pub n_vocab: usize,
    /// position -> logits row (last record wins)
    pub rows: BTreeMap<i64, Vec<f32>>,
    pub windows: usize,
}

impl Logits {
    pub fn read(p: &Path) -> Result<Self, String> {
        let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let mut o = 0;
        let mut rows = BTreeMap::new();
        let mut n_vocab = 0;
        let mut windows = 0;
        while o < b.len() {
            if i32_at(&b, o)? != 0x53474F4C {
                return Err(format!("{}: bad LOGS magic at {o}", p.display()));
            }
            let t = i32_at(&b, o + 4)? as usize;
            n_vocab = i32_at(&b, o + 8)? as usize;
            let pos0 = i64::from_le_bytes(
                b.get(o + 16..o + 24)
                    .ok_or("truncated")?
                    .try_into()
                    .unwrap(),
            );
            let body = t * n_vocab * 4;
            let d = b
                .get(o + 24..o + 24 + body)
                .ok_or_else(|| format!("{}: truncated window at {o}", p.display()))?;
            for k in 0..t {
                rows.insert(
                    pos0 + k as i64,
                    floats(&d[k * n_vocab * 4..(k + 1) * n_vocab * 4]),
                );
            }
            o += 24 + body;
            windows += 1;
        }
        Ok(Logits {
            n_vocab,
            rows,
            windows,
        })
    }
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct Diff {
    pub max_abs: f64,
    /// ||a - b|| / ||a||
    pub rel_l2: f64,
    pub cosine: f64,
    pub bit_identical: bool,
    pub non_finite: usize,
}

pub fn diff(a: &[f32], b: &[f32]) -> Diff {
    assert_eq!(a.len(), b.len());
    let (mut d2, mut a2, mut b2, mut ab, mut mx, mut nf) = (0f64, 0f64, 0f64, 0f64, 0f64, 0usize);
    let mut same = true;
    for (&x, &y) in a.iter().zip(b) {
        if !x.is_finite() || !y.is_finite() {
            nf += 1;
            same &= x.to_bits() == y.to_bits();
            continue;
        }
        same &= x.to_bits() == y.to_bits();
        let (x, y) = (x as f64, y as f64);
        let d = x - y;
        d2 += d * d;
        a2 += x * x;
        b2 += y * y;
        ab += x * y;
        mx = mx.max(d.abs());
    }
    Diff {
        max_abs: mx,
        rel_l2: if a2 > 0.0 {
            (d2 / a2).sqrt()
        } else {
            d2.sqrt()
        },
        cosine: if a2 > 0.0 && b2 > 0.0 {
            ab / (a2.sqrt() * b2.sqrt())
        } else {
            1.0
        },
        bit_identical: same,
        non_finite: nf,
    }
}

pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn diff_basics() {
        let a = [1.0f32, 2.0, 3.0];
        let d = diff(&a, &a);
        assert!(d.bit_identical && d.max_abs == 0.0 && (d.cosine - 1.0).abs() < 1e-12);
        let d = diff(&a, &[1.0, 2.0, 3.5]);
        assert!(!d.bit_identical && (d.max_abs - 0.5).abs() < 1e-12);
        assert_eq!(argmax(&[0.0, 5.0, 1.0]), 1);
    }
}
