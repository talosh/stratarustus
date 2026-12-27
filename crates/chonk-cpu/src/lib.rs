//! Row kernels for NemoChonk's routed experts on CPUs without AVX (built with `target-cpu=westmere`).
//!
//! `out[m][i] = dot(row r0 + i, x[m])` for the weight formats MXFP4, S3_K and S2_E8P. The weights are small integers times a block scale. The activations are
//! quantised to int16 with one scale per block (32 or 64 values, abs-max / 32767), so a block's dot product is exact integer arithmetic (`pmaddwd`, 8 weights
//! per instruction instead of the 4 of `mulps`). The rounding of the activations is about 2^-16 of the block's largest value; the model's own BF16 activations
//! carry 2^-9 of each value. The activations are stored in the order in which each format's decoder produces its weights, which saves the interleaving shuffles.
pub mod cols;
pub mod exps;

use std::arch::x86_64::*;

/// Weight format codes of the pack runtime (`ncx_cpu_expert_impl.hpp`).
pub const S3: i32 = 3;
pub const E8P: i32 = 7;
pub const MX: i32 = 9;

const MAX_K: usize = 4096;
const MAX_M: usize = 8;

/// Int16 activations of one right-hand side, permuted for one format, and the scale of each block.
#[repr(C, align(64))]
struct Act {
    q: [i16; MAX_K],
    s: [f32; MAX_K / 32],
}

/// E8P decode table: 8 magnitude bytes per index.
#[repr(C)]
pub struct Mags([[u8; 8]; 256]);

#[repr(C, align(64))]
struct Own([[u8; 8]; 256]);

trait Fmt: Copy {
    /// Weights per block (one weight scale, one activation scale).
    const W: usize;
    /// What the integer weights are multiplied by, folded into the activation scale.
    const UNIT: f32;
    /// Position `p` of the decoded block holds element `PERM(p)`.
    fn perm(p: usize) -> usize;
    /// What the blocks of a row share.
    type Row;
    unsafe fn row(self, row: usize) -> Self::Row;
    /// Integer sum over one block for every right-hand side, and the block's weight scale.
    unsafe fn block<const M: usize>(self, of: &Self::Row, row: usize, b: usize, x: &[*const i16; M], sum: &mut [__m128i; M]) -> f32;
    /// Address of the row's first weight byte (for the prefetch).
    unsafe fn addr(self, row: usize, b: usize) -> *const u8;
}

#[inline(always)]
unsafe fn load(p: *const u8) -> __m128i {
    _mm_loadu_si128(p.cast())
}
/// Adds the products of 16 weight bytes (as `w * 256`) with 16 activations.
#[inline(always)]
unsafe fn madd_hi<const M: usize>(w: __m128i, x: &[*const i16; M], at: usize, sum: &mut [__m128i; M]) {
    let z = _mm_setzero_si128();
    let (lo, hi) = (_mm_unpacklo_epi8(z, w), _mm_unpackhi_epi8(z, w));
    for m in 0..M {
        let p = x[m].add(at).cast::<__m128i>();
        let a = _mm_add_epi32(_mm_madd_epi16(lo, _mm_load_si128(p)), _mm_madd_epi16(hi, _mm_load_si128(p.add(1))));
        sum[m] = _mm_add_epi32(sum[m], a);
    }
}

/// Upstream's repacked order: low nibbles hold a block's even weights, high ones the odd.
#[derive(Clone, Copy)]
struct FMx {
    w: *const u8,
    ws: usize,
    sc: *const u8,
    ss: usize,
}
impl Fmt for FMx {
    const W: usize = 32;
    const UNIT: f32 = 0.5 / 256.0;
    #[inline(always)]
    fn perm(p: usize) -> usize {
        2 * (p % 16) + p / 16
    }
    #[inline(always)]
    unsafe fn addr(self, row: usize, b: usize) -> *const u8 {
        self.w.add(row * self.ws + 16 * b)
    }
    type Row = *const u8;
    #[inline(always)]
    unsafe fn row(self, row: usize) -> *const u8 {
        self.sc.add(row * self.ss)
    }
    #[inline(always)]
    unsafe fn block<const M: usize>(self, of: &*const u8, row: usize, b: usize, x: &[*const i16; M], sum: &mut [__m128i; M]) -> f32 {
        mx_block(self.addr(row, b), b, x, sum);
        f32::from_bits((*of.add(b) as u32) << 23) // 2^(e - 127); e = 0 is a zero block
    }
}
#[inline(always)]
unsafe fn mx_block<const M: usize>(p: *const u8, b: usize, x: &[*const i16; M], sum: &mut [__m128i; M]) {
    let lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let m = _mm_set1_epi8(15);
    let raw = load(p);
    madd_hi(_mm_shuffle_epi8(lut, _mm_and_si128(raw, m)), x, 32 * b, sum);
    madd_hi(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(raw), m)), x, 32 * b + 16, sum);
}

/// W1 of an expert as the engine keeps it: 4096 rows of 384 bytes in ggml's order, then for each half of them the exponents as `exps` has them.
#[derive(Clone, Copy)]
struct FW1(*const u8);
#[repr(C, align(16))]
struct Scales([f32; cols::ROWS / 32]);
impl Fmt for FW1 {
    const W: usize = 32;
    const UNIT: f32 = 0.5 / 256.0;
    #[inline(always)]
    fn perm(p: usize) -> usize {
        p
    }
    #[inline(always)]
    unsafe fn addr(self, row: usize, b: usize) -> *const u8 {
        self.0.add(row * cols::COL + 16 * b)
    }
    type Row = Scales;
    #[inline(always)]
    unsafe fn row(self, row: usize) -> Scales {
        let p = self.0.add(cols::COLS * cols::COL + row / exps::FF * exps::INFO + row % exps::FF * 8);
        let top = _mm_set1_epi32(*p as i32);
        let mut s = Scales([0.0; cols::ROWS / 32]);
        for i in 0..cols::ROWS / 128 {
            let d = _mm_load_si128(exps::STEPS.0.as_ptr().add(*p.add(1 + i) as usize).cast());
            _mm_store_si128(s.0.as_mut_ptr().add(4 * i).cast(), _mm_slli_epi32::<23>(_mm_sub_epi32(top, d)));
        }
        s
    }
    #[inline(always)]
    unsafe fn block<const M: usize>(self, of: &Scales, row: usize, b: usize, x: &[*const i16; M], sum: &mut [__m128i; M]) -> f32 {
        mx_block(self.addr(row, b), b, x, sum);
        *of.0.get_unchecked(b)
    }
}

#[inline(always)]
fn half(b: [u8; 2]) -> f32 {
    let h = u16::from_le_bytes(b) as u32;
    let (e, m) = ((h >> 10) & 31, h & 0x3ff);
    let v = if e == 0 { m as f32 * (1.0 / 16_777_216.0) } else { f32::from_bits(((e + 112) << 23) | (m << 13)) };
    if h & 0x8000 != 0 { -v } else { v }
}
/// Scale of 64-weight block `b & 3` of a 256-weight superblock.
#[inline(always)]
unsafe fn sb_scale(sb: *const u8, j: usize) -> f32 {
    half([*sb, *sb.add(1)]) * (*sb.add(2 + j) as f32 * (1.0 / 255.0))
}

#[derive(Clone, Copy)]
struct FS3 {
    w: *const u8,
    ws: usize,
}
impl Fmt for FS3 {
    const W: usize = 64;
    const UNIT: f32 = 0.5 / 256.0;
    #[inline(always)]
    fn perm(p: usize) -> usize {
        4 * (p % 16) + p / 16
    }
    #[inline(always)]
    unsafe fn addr(self, row: usize, b: usize) -> *const u8 {
        self.w.add(row * self.ws + (b >> 2) * 102)
    }
    type Row = ();
    #[inline(always)]
    unsafe fn row(self, _: usize) {}
    #[inline(always)]
    unsafe fn block<const M: usize>(self, _: &(), row: usize, b: usize, x: &[*const i16; M], sum: &mut [__m128i; M]) -> f32 {
        let (sb, j) = (self.addr(row, b), b & 3);
        // element 4i + k: bits 2k, 2k+1 of lo[i], and bit k of nibble i of hi as the third bit. Value 2q - 7.
        let lut = _mm_setr_epi8(-7, -5, -3, -1, 1, 3, 5, 7, -7, -5, -3, -1, 1, 3, 5, 7);
        let (m3, m4, nm) = (_mm_set1_epi8(3), _mm_set1_epi8(4), _mm_set1_epi8(15));
        let lo = load(sb.add(6 + 16 * j));
        let h8 = _mm_loadl_epi64(sb.add(70 + 8 * j).cast());
        let h = _mm_unpacklo_epi8(_mm_and_si128(h8, nm), _mm_and_si128(_mm_srli_epi16::<4>(h8), nm));
        let q = |l: __m128i, h: __m128i| _mm_shuffle_epi8(lut, _mm_or_si128(_mm_and_si128(l, m3), _mm_and_si128(h, m4)));
        let at = 64 * b;
        madd_hi(q(lo, _mm_slli_epi16::<2>(h)), x, at, sum);
        madd_hi(q(_mm_srli_epi16::<2>(lo), _mm_add_epi8(h, h)), x, at + 16, sum);
        madd_hi(q(_mm_srli_epi16::<4>(lo), h), x, at + 32, sum);
        madd_hi(q(_mm_srli_epi16::<6>(lo), _mm_srli_epi16::<1>(h)), x, at + 48, sum);
        sb_scale(sb, j)
    }
}

#[derive(Clone, Copy)]
struct FE8 {
    w: *const u8,
    ws: usize,
    mags: *const [u8; 8],
}
impl Fmt for FE8 {
    const W: usize = 64;
    const UNIT: f32 = 1.0 / 256.0;
    #[inline(always)]
    fn perm(p: usize) -> usize {
        p
    }
    #[inline(always)]
    unsafe fn addr(self, row: usize, b: usize) -> *const u8 {
        self.w.add(row * self.ws + (b >> 2) * 70)
    }
    type Row = ();
    #[inline(always)]
    unsafe fn row(self, _: usize) {}
    #[inline(always)]
    unsafe fn block<const M: usize>(self, _: &(), row: usize, b: usize, x: &[*const i16; M], sum: &mut [__m128i; M]) -> f32 {
        let (sb, j) = (self.addr(row, b), b & 3);
        let bits = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
        for g in 0..4 {
            // two groups of 8 weights: index byte, sign byte, index byte, sign byte
            let v = sb.add(6 + 16 * j + 4 * g).cast::<u32>().read_unaligned();
            let mag = _mm_castpd_si128(_mm_loadh_pd(
                _mm_castsi128_pd(_mm_loadl_epi64(self.mags.add((v & 255) as usize).cast())),
                self.mags.add((v >> 16 & 255) as usize).cast(),
            ));
            let sg = _mm_shuffle_epi8(_mm_cvtsi32_si128(v as i32), _mm_setr_epi8(1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3));
            let neg = _mm_cmpeq_epi8(_mm_and_si128(sg, bits), bits);
            madd_hi(_mm_sub_epi8(_mm_xor_si128(mag, neg), neg), x, 64 * b + 16 * g, sum);
        }
        sb_scale(sb, j)
    }
}

/// Quantises `k` floats into `a`, block by block, in the decode order of `F`.
#[inline(always)]
unsafe fn quantise<F: Fmt>(x: *const f32, k: usize, a: &mut Act) {
    let abs = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
    let mut nat = Aligned([0i16; 64]);
    for b in 0..k / F::W {
        let xb = x.add(b * F::W);
        let mut mx = _mm_setzero_ps();
        for i in (0..F::W).step_by(4) {
            mx = _mm_max_ps(mx, _mm_and_ps(_mm_loadu_ps(xb.add(i)), abs));
        }
        mx = _mm_max_ps(mx, _mm_movehl_ps(mx, mx));
        let top = _mm_cvtss_f32(_mm_max_ss(mx, _mm_shuffle_ps::<1>(mx, mx)));
        let q = a.q.as_mut_ptr().add(b * F::W);
        if !(top > 1e-30) {
            std::ptr::write_bytes(q, 0, F::W);
            a.s[b] = 0.0;
            continue;
        }
        a.s[b] = top * (1.0 / 32767.0) * F::UNIT;
        let inv = _mm_set1_ps(32767.0 / top);
        let cv = |i: usize| _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(xb.add(i)), inv));
        for i in (0..F::W).step_by(8) {
            _mm_store_si128(nat.0.as_mut_ptr().add(i).cast(), _mm_packs_epi32(cv(i), cv(i + 4)));
        }
        for p in 0..F::W {
            *q.add(p) = *nat.0.as_ptr().add(F::perm(p));
        }
    }
}
#[repr(C, align(16))]
struct Aligned([i16; 64]);

#[inline(always)]
unsafe fn hsum(v: __m128) -> f32 {
    let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps::<1>(v, v)))
}

#[inline(never)]
unsafe fn rows_m<F: Fmt, const M: usize>(f: F, k: usize, r0: usize, n: usize, a: &[Act], out: &[*mut f32], gap: usize) {
    let nb = k / F::W;
    // the columns are cut so that the activations in use stay in L1; the sum of a row is carried in `out`
    let cb = if M <= 2 { nb } else { 6144 / M / 256 * 256 / F::W };
    let mut rr = 0;
    while rr < n {
        let re = (rr + 16).min(n);
        let mut b0 = 0;
        while b0 < nb {
            let b1 = (b0 + cb).min(nb);
            for i in rr..re {
                let mut acc = [_mm_setzero_ps(); M];
                // what is read after this range starts `gap` bytes behind its end
                let next = PREFETCH + if (n - i) * (f.addr(1, 0) as usize - f.addr(0, 0) as usize) <= PREFETCH { gap } else { 0 };
                let x: [*const i16; M] = std::array::from_fn(|m| a.get_unchecked(m).q.as_ptr());
                let of = f.row(r0 + i);
                for b in b0..b1 {
                    let mut sum = [_mm_setzero_si128(); M];
                    let s = f.block::<M>(&of, r0 + i, b, &x, &mut sum);
                    if PREFETCH > 0 {
                        _mm_prefetch::<_MM_HINT_NTA>(f.addr(r0 + i, b).wrapping_add(next).cast());
                    }
                    for m in 0..M {
                        let sm = _mm_set1_ps(s * *a.get_unchecked(m).s.get_unchecked(b));
                        acc[m] = _mm_add_ps(acc[m], _mm_mul_ps(_mm_cvtepi32_ps(sum[m]), sm));
                    }
                }
                for m in 0..M {
                    let o = out.get_unchecked(m).add(i);
                    *o = if b0 > 0 { *o } else { 0.0 } + hsum(acc[m]);
                }
            }
            b0 = b1;
        }
        rr = re;
    }
}
const PREFETCH: usize = 768;

#[inline(always)]
unsafe fn rows<F: Fmt>(f: F, k: usize, r0: usize, n: usize, xs: &[*const f32], out: &[*mut f32]) {
    let mut a = std::mem::MaybeUninit::<[Act; MAX_M]>::uninit();
    let a = &mut *a.as_mut_ptr();
    for (m, &x) in xs.iter().enumerate() {
        quantise::<F>(x, k, &mut a[m]);
    }
    let mut m = 0;
    while m < xs.len() {
        let left = xs.len() - m;
        let (a, o) = (&a[m..], &out[m..]);
        m += match left {
            1 => { rows_m::<F, 1>(f, k, r0, n, a, o, 0); 1 }
            2 => { rows_m::<F, 2>(f, k, r0, n, a, o, 0); 2 }
            3 => { rows_m::<F, 3>(f, k, r0, n, a, o, 0); 3 }
            _ => { rows_m::<F, 4>(f, k, r0, n, a, o, 0); 4 }
        };
    }
}

/// Pack layout: a `[rows, k]` matrix in `code` at `base`. Returns 0 when it does not handle the call (the caller falls back).
///
/// # Safety
/// `base` holds the whole matrix, `xs` / `outs` hold `m` pointers to `k` floats / `n` floats, `mags` is the pack's `[256][8]` E8P table (values up to 15).
#[no_mangle]
pub unsafe extern "C" fn chonk_rows(code: i32, mags: *const Mags, base: *const u8, rows_: i32, k: i32, r0: i32, n: i32, xs: *const *const f32, m: i32, outs: *const *mut f32) -> i32 {
    let (k, r0, n, m) = (k as usize, r0 as usize, n as usize, m as usize);
    if m == 0 || m > MAX_M || k > MAX_K || k % 256 != 0 {
        return 0;
    }
    let (xs, outs) = (std::slice::from_raw_parts(xs, m), std::slice::from_raw_parts(outs, m));
    match code {
        MX => rows(FMx { w: base, ws: k / 2, sc: base.add(rows_ as usize * (k / 2)), ss: k / 32 }, k, r0, n, xs, outs),
        S3 => rows(FS3 { w: base, ws: k / 256 * 102 }, k, r0, n, xs, outs),
        E8P => {
            // Read from the pool's shared copy, 12 threads were 7x slower (NC7): each lookup missed the core's own caches.
            let own = Own((*mags).0);
            rows(FE8 { w: base, ws: k / 256 * 70, mags: own.0.as_ptr() }, k, r0, n, xs, outs)
        }
        _ => return 0,
    }
    1
}

/// MXFP4 rows with separate weight and scale pointers (the GGUF runtime): `n` rows starting at `w` / `sc`.
///
/// # Safety
/// As [`chonk_rows`]; rows are `k / 2` weight bytes and `k / 32` scale bytes apart.
#[no_mangle]
pub unsafe extern "C" fn chonk_mx_rows(w: *const u8, sc: *const u8, k: i32, n: i32, xs: *const *const f32, m: i32, outs: *const *mut f32) -> i32 {
    let (k, n, m) = (k as usize, n as usize, m as usize);
    if m == 0 || m > MAX_M || k > MAX_K || k % 256 != 0 {
        return 0;
    }
    rows(FMx { w, ws: k / 2, sc, ss: k / 32 }, k, 0, n, std::slice::from_raw_parts(xs, m), std::slice::from_raw_parts(outs, m));
    1
}
/// `out[i] = row i . x` for the first rows of an expert's W1 as the engine keeps it ([`exps`]).
///
/// # Safety
/// `w` holds the expert's W1.
pub unsafe fn mx_rows(w: *const u8, x: &[f32], out: &mut [f32]) {
    assert!(x.len() == cols::ROWS && out.len() <= cols::COLS);
    mx_rows_dealt(w, (0, cols::COLS, cols::COLS, out.len()), &[x.as_ptr()], &[out.as_mut_ptr()]);
}
/// The same for up to 8 right-hand sides, whose weights are read once: rows `first .. first + piece`, then those `stride` further on, and so on before `end`. Several threads
/// that take turns with small pieces go through the matrix together, which RAM serves faster than a stretch for each. Outputs are indexed by row.
///
/// # Safety
/// `w` holds the expert's W1, every `xs` 768 values and every `outs` `end`.
pub unsafe fn mx_rows_dealt(w: *const u8, rows: (usize, usize, usize, usize), xs: &[*const f32], outs: &[*mut f32]) {
    mx_rows_told(w, rows, xs, outs, || ())
}
/// The same; calls `tell` after every piece.
///
/// # Safety
/// As for `mx_rows_dealt`.
pub unsafe fn mx_rows_told(w: *const u8, (first, piece, stride, end): (usize, usize, usize, usize), xs: &[*const f32], outs: &[*mut f32], mut tell: impl FnMut()) {
    assert!((1..=MAX_M).contains(&xs.len()) && xs.len() == outs.len() && piece > 0 && stride >= piece && end <= cols::COLS);
    let (f, k) = (FW1(w), cols::ROWS);
    let mut a = std::mem::MaybeUninit::<[Act; MAX_M]>::uninit();
    let a = &mut *a.as_mut_ptr();
    for (m, &x) in xs.iter().enumerate() {
        quantise::<FW1>(x, k, &mut a[m]);
    }
    for r in (first..end).step_by(stride) {
        let (n, gap) = (piece.min(end - r), (stride - piece) * cols::COL);
        let mut m = 0;
        while m < xs.len() {
            let o: [*mut f32; 4] = std::array::from_fn(|i| outs.get(m + i).map_or(std::ptr::null_mut(), |o| o.add(r)));
            match xs.len() - m {
                1 => rows_m::<_, 1>(f, k, r, n, &a[m..], &o, gap),
                2 => rows_m::<_, 2>(f, k, r, n, &a[m..], &o, gap),
                3 => rows_m::<_, 3>(f, k, r, n, &a[m..], &o, gap),
                _ => rows_m::<_, 4>(f, k, r, n, &a[m..], &o, gap),
            }
            m += 4;
        }
        tell();
    }
}
