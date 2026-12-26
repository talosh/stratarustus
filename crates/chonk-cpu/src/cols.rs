//! W2 of an expert stored by column. The activation in front of W2 is a squared ReLU: every inner value that is not positive is exactly zero and its column
//! contributes nothing, so with this layout those columns are never read from RAM.
//!
//! Layout ([`BYTES`], for MXFP4, 768 rows x 4096 columns): codes `[4096 columns][24 tiles][16 bytes]`, a tile being 32 rows (low nibbles rows 0-15, high nibbles
//! rows 16-31), then the exponents of either half of the columns ([`crate::exps`]).
//! Within a group the activations share one scale (abs-max / 32767, as in the row kernels); a row's sum over the group is exact integer arithmetic.
use crate::exps::{self, FF, INFO, LIST, STEP};
use std::arch::x86_64::*;

pub const ROWS: usize = 768;
pub const COLS: usize = 4096;
pub const COL: usize = ROWS / 2;
pub const GROUPS: usize = COLS / 32;
const TILES: usize = ROWS / 32;
pub const BYTES: usize = COLS * COL + COLS / FF * INFO;
/// Groups that share an [`exps`] table.
const HALF: usize = FF / 32;

/// From the pack's row layout: codes `[768][2048]` (block of 32: byte j = weight j low, 16 + j high), exponents `[768][128]`.
pub fn pack(codes: &[u8], ex: &[u8], out: &mut [u8]) -> Result<(), String> {
    assert!(codes.len() == ROWS * COLS / 2 && ex.len() == ROWS * GROUPS && out.len() == BYTES);
    let (oc, oe) = out.split_at_mut(COLS * COL);
    for (h, o) in oe.chunks_exact_mut(INFO).enumerate() {
        exps::cols(|r, g| Some(ex[r * GROUPS + h * HALF + g]), o)?;
    }
    oc.fill(0);
    for r in 0..ROWS {
        for g in 0..GROUPS {
            for j in 0..16 {
                let b = codes[r * COLS / 2 + g * 16 + j];
                for (c, n) in [(j, b & 15), (16 + j, b >> 4)] {
                    oc[(g * 32 + c) * COL + r / 32 * 16 + r % 16] |= if r % 32 < 16 { n } else { n << 4 };
                }
            }
        }
    }
    Ok(())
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
#[inline(always)]
unsafe fn ask<const NEAR: bool>(p: *const u8, lines: usize) {
    for l in 0..lines {
        let p = p.add(64 * l).cast();
        if NEAR { _mm_prefetch::<_MM_HINT_T0>(p) } else { _mm_prefetch::<_MM_HINT_T1>(p) }
    }
}
/// Where the exponents of group `g`'s half are, and where its own are in there.
#[inline(always)]
unsafe fn table(w: *const u8, g: usize) -> (*const u8, *const u8) {
    let t = w.add(COLS * COL + g / HALF * INFO);
    (t, t.add(ROWS + g % HALF * STEP))
}
/// Asks for the exponents of group `g`.
///
/// # Safety
/// As [`Plan::add`].
#[inline(always)]
pub unsafe fn scales<const NEAR: bool>(w: *const u8, g: usize) {
    ask::<NEAR>(table(w, g).1, STEP / 64);
}
/// Asks for what the exponents of group `g` and of the others in its half have in common.
///
/// # Safety
/// As [`Plan::add`].
#[inline(always)]
pub unsafe fn tops<const NEAR: bool>(w: *const u8, g: usize) {
    let t = table(w, g).0;
    ask::<NEAR>(t, ROWS / 64);
    ask::<NEAR>(t.add(LIST), 1);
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
    /// The next groups from f16 values times 64, as the cards leave inner values (none is negative): into `a` those of groups that have any that is not zero.
    ///
    /// # Safety
    /// `h` holds as many values as `a`, whole groups.
    pub unsafe fn spread(&mut self, h: *const u16, a: &mut [f32]) {
        assert!(a.len() % 32 == 0 && self.to + a.len() / 32 <= GROUPS);
        let (zero, scale) = (_mm_setzero_si128(), _mm_castsi128_ps(_mm_set1_epi32((106 + 127) << 23)));
        for (g, a) in a.chunks_exact_mut(32).enumerate() {
            let v: [__m128i; 4] = std::array::from_fn(|i| _mm_loadu_si128(h.add(32 * g + 8 * i).cast()));
            let some = |a: __m128i, b: __m128i| _mm_movemask_epi8(_mm_packs_epi16(_mm_cmpgt_epi16(a, zero), _mm_cmpgt_epi16(b, zero))) as u32;
            let mask = some(v[0], v[1]) | some(v[2], v[3]) << 16;
            if mask != 0 {
                for (i, v) in v.into_iter().enumerate() {
                    // the bits of an f16 as those of a float 2^112 times smaller
                    let f = |w: __m128i| _mm_mul_ps(_mm_castsi128_ps(_mm_slli_epi32::<13>(w)), scale);
                    _mm_storeu_ps(a.as_mut_ptr().add(8 * i), f(_mm_unpacklo_epi16(v, zero)));
                    _mm_storeu_ps(a.as_mut_ptr().add(8 * i + 4), f(_mm_unpackhi_epi16(v, zero)));
                }
            }
            self.push(mask);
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
            tops::<true>(w, g);
            scales::<true>(w, g);
        }
        if g + 1 < self.to && (g + 1) % HALF == 0 {
            tops::<true>(w, g + 1);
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
        let (more, next) = if g + 1 < self.to { (STEP / 64, table(w, g + 1).1) } else { (0, w) };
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
        let (top_e, step) = table(w, g);
        // a few groups of a few experts have blocks whose distance does not fit in two bits
        let odd = (top_e.add(LIST).cast::<u64>().read_unaligned() >> (g % HALF) & 1 == 1).then(|| exps::group(std::slice::from_raw_parts(top_e, INFO), g % HALF));
        let zero = _mm_setzero_si128();
        // bits of the four distances in a byte
        let (one, two) = (_mm_set1_epi32(0x40100401), _mm_set1_epi32(0x80200802u32 as i32));
        for t in 0..TILES {
            let due = (lines + more) * (t + 1) / TILES;
            while at < due {
                let p = if at < more { next.add(64 * at) } else { let l = at - more; w.add(self.line[first + l / (COL / 64)] as usize * COL + l % (COL / 64) * 64) };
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
            // the exponents of rows 0-15 and 16-31: the row's largest less its distance
            let e: [__m128i; 2] = match &odd {
                None => {
                    let d = _mm_loadl_epi64(step.add(8 * t).cast());
                    [(0, _mm_setr_epi8(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6)), (1, _mm_setr_epi8(1, 1, 1, 1, 3, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7))].map(|(h, m)| {
                        let d = _mm_shuffle_epi8(d, m);
                        let is = |b: __m128i| _mm_cmpeq_epi8(_mm_and_si128(d, b), b);
                        let w = is(two);
                        _mm_add_epi8(_mm_add_epi8(_mm_loadu_si128(top_e.add(32 * t + 16 * h).cast()), is(one)), _mm_add_epi8(w, w))
                    })
                }
                Some(e) => [0, 16].map(|h| _mm_loadu_si128(e.as_ptr().add(32 * t + h).cast())),
            };
            for h in 0..2 {
                // e << 7 in 16 bits is the upper half of the float 2^(e - 127)
                let (l, u) = (_mm_srli_epi16::<1>(_mm_unpacklo_epi8(zero, e[h])), _mm_srli_epi16::<1>(_mm_unpackhi_epi8(zero, e[h])));
                for (i, e) in [_mm_unpacklo_epi16(zero, l), _mm_unpackhi_epi16(zero, l), _mm_unpacklo_epi16(zero, u), _mm_unpackhi_epi16(zero, u)].into_iter().enumerate() {
                    let o = y.as_mut_ptr().add(32 * t + 16 * h + 4 * i);
                    _mm_storeu_ps(o, _mm_add_ps(_mm_loadu_ps(o), _mm_mul_ps(_mm_cvtepi32_ps(acc[4 * h + i]), _mm_mul_ps(_mm_castsi128_ps(e), scale))));
                }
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
        let exps: Vec<u8> = (0..ROWS).flat_map(|r| (0..GROUPS).map(move |g| (r, g))).map(|(r, g)| 118 + (r % 7) as u8 - if (r * GROUPS + g) % 997 == 5 { 6 } else { rnd(&mut s) as u8 % 4 }).collect();
        let mut b = Buf::new(BYTES);
        pack(&codes, &exps, b.s(BYTES)).unwrap();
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
    /// Values from the cards: every f16 from zero to the largest comes out exactly, and the plan has the columns that are not zero.
    #[test]
    fn values_as_the_cards_leave_them() {
        let mut p = Plan::new();
        for from in (0..0x7c00u32).step_by(COLS / 2) {
            let h: Vec<u16> = (0..COLS as u32 / 2).map(|i| if i / 32 % 3 == 1 || i % 5 == 0 { 0 } else { (from + i).min(0x7bff) as u16 }).collect();
            let mut a = [-1f32; COLS];
            p.start(0);
            let (a0, a1) = a.split_at_mut(COLS / 2);
            unsafe {
                p.spread(h.as_ptr(), a0);
                p.spread(h.as_ptr(), a1);
            }
            let some: Vec<u16> = (0..COLS as u16).filter(|&c| h[c as usize % (COLS / 2)] != 0).collect();
            assert!(p.columns() == some.len() && p.line[..some.len()] == some);
            for &c in &some {
                let v = h[c as usize % (COLS / 2)] as u32;
                let want = if v < 0x400 { v as f32 / 16_777_216.0 } else { f32::from_bits((v << 13) + (112 << 23)) } / 64.0;
                assert_eq!(a[c as usize], want, "{v:#x}");
            }
        }
    }
}
