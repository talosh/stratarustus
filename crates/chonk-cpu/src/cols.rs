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

/// `y += W2[:, groups g0..g1] a[g0 * 32 .. g1 * 32]`; `a` holds all 4096 inner values. Returns the number of columns read.
///
/// # Safety
/// `w` holds [`BYTES`] bytes and is 16-byte aligned.
pub unsafe fn add_groups(w: *const u8, a: &[f32; COLS], g0: usize, g1: usize, y: &mut [f32; ROWS]) -> usize {
    debug_assert!(g0 <= g1 && g1 <= GROUPS);
    // not cleared: 20 KB a call, and calls may be for two groups
    let mut idx = std::mem::MaybeUninit::<[[u8; 34]; GROUPS]>::uninit();
    let idx = &mut *idx.as_mut_ptr();
    let mut cnt = [0u8; GROUPS];
    let exps = w.add(COLS * COL);
    for g in g0..g1 {
        let mut n = 0;
        for b in 0..8 {
            let v = _mm_loadu_ps(a.as_ptr().add(g * 32 + 4 * b));
            let mut m = _mm_movemask_ps(_mm_cmpneq_ps(v, _mm_setzero_ps())) as u32;
            while m != 0 {
                *idx.get_unchecked_mut(g).get_unchecked_mut(n) = (4 * b) as u8 + m.trailing_zeros() as u8;
                n += 1;
                m &= m - 1;
            }
        }
        cnt[g] = n as u8;
    }
    // the columns are scattered, so the hardware prefetcher does not find them: ask for the ones AHEAD columns away
    const AHEAD: usize = 10;
    let mut line = std::mem::MaybeUninit::<[u32; COLS + AHEAD + 2]>::uninit();
    let line = &mut *line.as_mut_ptr();
    let mut total = 0;
    for g in g0..g1 {
        for i in 0..cnt[g] as usize {
            line[total] = (g * 32 + idx[g][i] as usize) as u32;
            total += 1;
        }
    }
    let fetch = |c: usize| {
        for l in 0..COL / 64 {
            _mm_prefetch::<_MM_HINT_NTA>(w.add(c * COL + 64 * l).cast());
        }
    };
    // a group's exponents, 12 lines, are asked for one group ahead
    let scales = |g: usize| {
        for l in 0..ROWS / 64 {
            _mm_prefetch::<_MM_HINT_NTA>(exps.add(g * ROWS + 64 * l).cast());
        }
    };
    scales(g0);
    for &c in &line[..AHEAD.min(total)] {
        fetch(c as usize);
    }
    let lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let m15 = _mm_set1_epi8(15);
    let mut at = 0;
    for g in g0..g1 {
        let n = cnt[g] as usize;
        if g + 1 < g1 && cnt[g + 1] > 0 {
            scales(g + 1);
        }
        if n == 0 {
            continue;
        }
        let mut top = 0f32;
        for i in 0..n {
            top = top.max(a[g * 32 + idx[g][i] as usize].abs());
        }
        let inv = 32767.0 / top;
        // pairs of columns: both int16 activations in every 32-bit lane
        let mut pa = Al([0i32; 16]);
        for i in 0..n {
            let q = _mm_cvtss_si32(_mm_set_ss(a[g * 32 + idx[g][i] as usize] * inv));
            pa.0[i / 2] |= if i % 2 == 0 { q & 0xffff } else { q << 16 };
        }
        if n % 2 == 1 {
            idx[g][n] = idx[g][n - 1]; // its activation half is 0
        }
        for i in 0..n {
            if at + i + AHEAD < total {
                fetch(line[at + i + AHEAD] as usize);
            }
        }
        at += n;
        let base = w.add(g * 32 * COL);
        let scale = _mm_set1_ps(top * (1.0 / 32767.0) * 0.5);
        let ex = exps.add(g * ROWS);
        for t in 0..TILES {
            let mut acc = [_mm_setzero_si128(); 8];
            for p in 0..n.div_ceil(2) {
                let c = [*idx.get_unchecked(g).get_unchecked(2 * p) as usize, *idx.get_unchecked(g).get_unchecked(2 * p + 1) as usize];
                let x = _mm_shuffle_epi32::<0>(_mm_cvtsi32_si128(*pa.0.get_unchecked(p)));
                let u = _mm_load_si128(base.add(c[0] * COL + 16 * t).cast());
                let v = _mm_load_si128(base.add(c[1] * COL + 16 * t).cast());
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
    total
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
