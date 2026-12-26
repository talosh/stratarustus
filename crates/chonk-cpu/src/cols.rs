//! W2 of an expert stored by column. The activation in front of W2 is a squared ReLU: every inner value that is not positive is exactly zero and its column
//! contributes nothing, so with this layout those columns are never read from RAM.
//!
//! Layout ([`BYTES`], for MXFP4, 768 rows x 4096 columns): codes `[4096 columns][24 tiles][16 bytes]`, a tile being 32 rows (low nibbles rows 0-15, high nibbles
//! rows 16-31), then exponents `[128 groups of 32 columns][768 rows]`. The size equals the row layout's.
//! Within a group the activations share one scale (abs-max / 32767, as in the row kernels); a row's sum over the group is exact integer arithmetic.
use std::arch::x86_64::*;

pub const ROWS: usize = 768;
pub const COLS: usize = 4096;
pub const COL: usize = ROWS / 2;
pub const GROUPS: usize = COLS / 32;
const TILES: usize = ROWS / 32;
pub const BYTES: usize = COLS * COL + GROUPS * ROWS;

/// From the pack's row layout: codes `[768][2048]` (block of 32: byte j = weight j low, 16 + j high), exponents `[768][128]`.
pub fn pack(codes: &[u8], exps: &[u8], out: &mut [u8]) {
    assert!(codes.len() == ROWS * COLS / 2 && exps.len() == ROWS * GROUPS && out.len() == BYTES);
    let (oc, oe) = out.split_at_mut(COLS * COL);
    oc.fill(0);
    for r in 0..ROWS {
        for g in 0..GROUPS {
            oe[g * ROWS + r] = exps[r * GROUPS + g];
            for j in 0..16 {
                let b = codes[r * COLS / 2 + g * 16 + j];
                for (c, n) in [(j, b & 15), (16 + j, b >> 4)] {
                    oc[(g * 32 + c) * COL + r / 32 * 16 + r % 16] |= if r % 32 < 16 { n } else { n << 4 };
                }
            }
        }
    }
}

#[repr(C, align(16))]
struct Al<T>(T);

/// Columns asked for ahead of the group being read: they are scattered, so the hardware prefetcher does not find them (2 to 13 measured: 4 to 8 alike).
const AHEAD: usize = 6;
/// Asks for a column's lines; `NEAR`: they are read soon, else they wait in the L2.
///
/// # Safety
/// As [`Plan::add`].
#[inline(always)]
pub unsafe fn fetch<const NEAR: bool>(w: *const u8, c: usize) {
    for l in 0..COL / 64 {
        let p = w.add(c * COL + 64 * l).cast();
        if NEAR { _mm_prefetch::<_MM_HINT_NTA>(p) } else { _mm_prefetch::<_MM_HINT_T1>(p) }
    }
}
/// Asks for the exponents of group `g`.
///
/// # Safety
/// As [`Plan::add`].
#[inline(always)]
pub unsafe fn scales<const NEAR: bool>(w: *const u8, g: usize) {
    for l in 0..ROWS / 64 {
        let p = w.add(COLS * COL + g * ROWS + 64 * l).cast();
        if NEAR { _mm_prefetch::<_MM_HINT_NTA>(p) } else { _mm_prefetch::<_MM_HINT_T1>(p) }
    }
}
/// The columns of some groups in a row whose inner value is not zero. They are read a group at a time, the next ones asked for ahead across groups.
pub struct Plan {
    from: usize,
    to: usize,
    /// where each group's columns start in `line`
    at: [u16; GROUPS + 1],
    line: [u16; COLS + 1],
    asked: usize,
}
impl Plan {
    pub fn new() -> Self {
        Plan { from: 0, to: 0, at: [0; GROUPS + 1], line: [0; COLS + 1], asked: 0 }
    }
    /// Empty, to be filled from group `g` on.
    pub fn start(&mut self, g: usize) {
        (self.from, self.to, self.at[0], self.asked) = (g, g, 0, 0);
    }
    /// The next group's columns, a bit each.
    #[inline(always)]
    pub fn push(&mut self, mut mask: u32) {
        let (k, base) = (self.to - self.from, (self.to * 32) as u16);
        let mut n = self.at[k] as usize;
        while mask != 0 {
            self.line[n] = base + mask.trailing_zeros() as u16;
            n += 1;
            mask &= mask - 1;
        }
        self.at[k + 1] = n as u16;
        self.to += 1;
    }
    /// The groups `g0..g1` of `a`.
    pub fn find(&mut self, a: &[f32; COLS], g0: usize, g1: usize) {
        self.start(g0);
        for g in g0..g1 {
            self.push(active(&a[g * 32..][..32]));
        }
    }
    /// Columns in all.
    pub fn columns(&self) -> usize {
        self.at[self.to - self.from] as usize
    }
    /// `y += weight W2[:, group g] a[group g]`; `a` holds all 4096 inner values, this group's as planned.
    ///
    /// # Safety
    /// `w` holds [`BYTES`] bytes and is 16-byte aligned; `g` is one of the plan's groups.
    pub unsafe fn add(&mut self, w: *const u8, a: &[f32; COLS], g: usize, weight: f32, y: &mut [f32; ROWS]) {
        debug_assert!(g >= self.from && g < self.to);
        let k = g - self.from;
        let (l0, l1, all) = (self.at[k] as usize, self.at[k + 1] as usize, self.columns());
        if self.asked <= l0 {
            // the first group, or one behind a gap
            self.asked = l0;
            scales::<true>(w, g);
        }
        let n = l1 - l0;
        if n == 0 {
            if g + 1 < self.to {
                scales::<true>(w, g + 1);
            }
            return;
        }
        // a core has ten requests at most on their way, so what is asked for goes between the arithmetic: columns up to AHEAD behind this group's, and the next group's exponents
        let (from, until) = (self.asked, all.min(l1 + AHEAD).max(self.asked));
        let first = from.max(l1.min(from + n)).min(until);
        self.asked = until;
        for i in from..first {
            fetch::<true>(w, self.line[i] as usize);
        }
        let (mut at, lines) = (0, (until - first) * (COL / 64));
        let more = if g + 1 < self.to { ROWS / 64 } else { 0 };
        let mut idx = [0usize; 34];
        let mut top = 0f32;
        for i in 0..n {
            idx[i] = self.line[l0 + i] as usize;
            top = top.max(a[idx[i]].abs());
        }
        let inv = 32767.0 / top;
        // pairs of columns: both int16 activations in every 32-bit lane
        let mut pa = Al([0i32; 16]);
        for i in 0..n {
            let q = _mm_cvtss_si32(_mm_set_ss(a[idx[i]] * inv));
            pa.0[i / 2] |= if i % 2 == 0 { q & 0xffff } else { q << 16 };
        }
        if n % 2 == 1 {
            idx[n] = idx[n - 1]; // its activation half is 0
        }
        let lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
        let m15 = _mm_set1_epi8(15);
        let scale = _mm_set1_ps(top * (1.0 / 32767.0) * 0.5 * weight);
        let ex = w.add(COLS * COL + g * ROWS);
        for t in 0..TILES {
            let due = (lines + more) * (t + 1) / TILES;
            while at < due {
                let p = if at < more { w.add(COLS * COL + (g + 1) * ROWS + 64 * at) } else { let l = at - more; w.add(self.line[first + l / (COL / 64)] as usize * COL + l % (COL / 64) * 64) };
                _mm_prefetch::<_MM_HINT_NTA>(p.cast());
                at += 1;
            }
            let mut acc = [_mm_setzero_si128(); 8];
            for p in 0..n.div_ceil(2) {
                let c = [*idx.get_unchecked(2 * p), *idx.get_unchecked(2 * p + 1)];
                let x = _mm_shuffle_epi32::<0>(_mm_cvtsi32_si128(*pa.0.get_unchecked(p)));
                let u = _mm_load_si128(w.add(c[0] * COL + 16 * t).cast());
                let v = _mm_load_si128(w.add(c[1] * COL + 16 * t).cast());
                let mut half = |u: __m128i, v: __m128i, k: usize| {
                    let (u, v) = (_mm_shuffle_epi8(lut, _mm_and_si128(u, m15)), _mm_shuffle_epi8(lut, _mm_and_si128(v, m15)));
                    let (l, h) = (_mm_unpacklo_epi8(u, v), _mm_unpackhi_epi8(u, v));
                    for (i, w) in [_mm_cvtepi8_epi16(l), _mm_cvtepi8_epi16(_mm_srli_si128::<8>(l)), _mm_cvtepi8_epi16(h), _mm_cvtepi8_epi16(_mm_srli_si128::<8>(h))].into_iter().enumerate() {
                        acc[k + i] = _mm_add_epi32(acc[k + i], _mm_madd_epi16(w, x));
                    }
                };
                half(u, v, 0);
                half(_mm_srli_epi16::<4>(u), _mm_srli_epi16::<4>(v), 4);
            }
            for (i, s) in acc.into_iter().enumerate() {
                let r = 32 * t + 4 * i;
                let e = _mm_slli_epi32::<23>(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(ex.add(r).cast::<i32>().read_unaligned())));
                let o = y.as_mut_ptr().add(r);
                _mm_storeu_ps(o, _mm_add_ps(_mm_loadu_ps(o), _mm_mul_ps(_mm_cvtepi32_ps(s), _mm_mul_ps(_mm_castsi128_ps(e), scale))));
            }
        }
    }
}
/// Which of 32 values are not zero.
#[inline(always)]
pub fn active(a: &[f32]) -> u32 {
    assert!(a.len() == 32);
    // SAFETY: SSE2, 32 values
    let half = |p: *const f32| unsafe {
        let m = |i: usize| _mm_castps_si128(_mm_cmpneq_ps(_mm_loadu_ps(p.add(4 * i)), _mm_setzero_ps()));
        _mm_movemask_epi8(_mm_packs_epi16(_mm_packs_epi32(m(0), m(1)), _mm_packs_epi32(m(2), m(3)))) as u32
    };
    half(a.as_ptr()) | half(a[16..].as_ptr()) << 16
}
/// `y += W2[:, groups g0..g1] a[g0 * 32 .. g1 * 32]`; `a` holds all 4096 inner values. Returns the number of columns read.
///
/// # Safety
/// As [`Plan::add`].
pub unsafe fn add_groups(w: *const u8, a: &[f32; COLS], g0: usize, g1: usize, y: &mut [f32; ROWS]) -> usize {
    let mut p = Plan::new();
    p.find(a, g0, g1);
    (g0..g1).for_each(|g| p.add(w, a, g, 1.0, y));
    p.columns()
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Buf(Vec<u8>, usize);
    impl Buf {
        fn new(n: usize) -> Buf {
            let v = vec![0u8; n + 64];
            let o = v.as_ptr().align_offset(64);
            Buf(v, o)
        }
        fn s(&mut self, n: usize) -> &mut [u8] {
            &mut self.0[self.1..self.1 + n]
        }
    }
    fn rnd(s: &mut u64) -> u32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*s >> 33) as u32
    }
    /// Against plain f64 sums, for densities from empty to full, whole and cut into group ranges.
    #[test]
    fn columns_match_the_plain_sum() {
        let mut s = 7;
        let codes: Vec<u8> = (0..ROWS * COLS / 2).map(|_| rnd(&mut s) as u8).collect();
        let exps: Vec<u8> = (0..ROWS * GROUPS).map(|_| 118 + (rnd(&mut s) % 6) as u8).collect();
        let mut b = Buf::new(BYTES);
        pack(&codes, &exps, b.s(BYTES));
        let mag = [0f64, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for keep in [0, 1, 10, 50, 100] {
            let mut a = [0f32; COLS];
            a.iter_mut().for_each(|a| if rnd(&mut s) % 100 < keep { *a = (rnd(&mut s) % 1000) as f32 * 0.01 + 0.001 });
            let mut y = [0f32; ROWS];
            let n: usize = [(0, 5), (5, 64), (64, 128)].iter().map(|&(g0, g1)| unsafe { add_groups(b.s(BYTES).as_ptr(), &a, g0, g1, &mut y) }).sum();
            assert_eq!(n, a.iter().filter(|&&v| v != 0.0).count());
            let (mut d, mut q) = (0f64, 0f64);
            for r in 0..ROWS {
                let mut w = 0f64;
                for c in 0..COLS {
                    let byte = codes[r * COLS / 2 + c / 32 * 16 + c % 16];
                    let v = if c % 32 < 16 { byte & 15 } else { byte >> 4 };
                    let m = mag[(v & 7) as usize] * if v & 8 != 0 { -1.0 } else { 1.0 };
                    w += m * 2f64.powi(exps[r * GROUPS + c / 32] as i32 - 127) * a[c] as f64;
                }
                d += (w - y[r] as f64).powi(2);
                q += w * w;
            }
            let e = if q > 0.0 { (d / q).sqrt() } else { d };
            println!("keep {keep} %: {n} columns, relative L2 {e:.2e}");
            assert!(e < 5e-5, "{e}");
        }
    }
}
