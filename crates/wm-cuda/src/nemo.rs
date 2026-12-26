//! NemoChonk kernels (kernels/nemo.cu, docs/NEMOCHONK.md): thin wrappers over device pointers. Layouts and meaning are described at each kernel.
use super::{ck, cur_stream, Result};
use std::ffi::c_void;
use std::os::raw::c_int;

mod sys {
    use super::*;
    extern "C" {
        pub fn nemo_read(h: *const f32, w: *const f32, norm: *const f32, y: *mut f32, t: c_int, eps: f32, s: *mut c_void) -> c_int;
        pub fn nemo_write(h: *mut f32, u: *const f32, v: *const f32, keep: *const f32, wr: *const f32, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_sum(a: *const f32, b: *const f32, y: *mut f32, n: c_int, round: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_rms_row(x: *const f32, at: *const i32, w: *const f32, y: *mut f32, n: c_int, eps: f32, s: *mut c_void) -> c_int;
        pub fn nemo_rms(x: *const f32, w: *const f32, y: *mut f32, n: c_int, t: c_int, eps: f32, s: *mut c_void) -> c_int;
        pub fn nemo_layer_norm(x: *const f32, ldx: c_int, w: *const f32, b: *const f32, y: *mut f32, n: c_int, t: c_int, eps: f32, s: *mut c_void) -> c_int;
        pub fn nemo_relu2(x: *mut f32, n: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_matvec(w: *const u32, sc: *const u8, x: *const f32, y: *mut f32, rows: c_int, k: c_int, t: c_int, round: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_has_tc() -> c_int;
        pub fn nemo_matvec8w(w: *const u32, sc: *const u8, x: *const f32, y: *mut f32, rows: c_int, k: c_int, t: c_int, base: u32, round: c_int, tmp: *mut u32, s: *mut c_void) -> c_int;
        pub fn nemo_matvec8(w: *const u32, sc: *const u8, x: *const f32, y: *mut f32, rows: c_int, k: c_int, t: c_int, base: u32, round: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_fetch(dst: *mut f32, host: *const f32, n: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_head(w: *const u32, lo: usize, sc: *const u8, x: *const f32, y: *mut f32, wide: *mut f32, most: *mut i32, rows: c_int, t: c_int, base: u32, top: c_int, tmp: *mut u32, s: *mut c_void) -> c_int;
        pub fn nemo_unpack8(w: *const u32, sc: *const u8, o: *mut u32, rows: c_int, k: c_int, base: u32, wex: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_unpack(w: *const u32, sc: *const u8, o: *mut u32, rows: c_int, k: c_int, top: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_rows(x: *const f32, ld: c_int, xh: *mut u32, ex: *mut i32, k: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_mm(w: *const u32, xh: *const u32, ex: *const i32, y: *mut f32, ldy: c_int, rows: c_int, k: c_int, t: c_int, wex: c_int, round: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_lat(x: *const f32, h: *mut u32, ex: *mut i32, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_chunk_experts(
            pool: *const u8, items: *const Item, uses: *const i32, base: c_int, lat: *const u32, ex: *const i32, a: *mut u32, out: *mut f32, ff: c_int, n: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_place(out: *mut f32, uses: *const i32, v: *const f32, n: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_mix(out: *const f32, w: *const f32, y: *mut f32, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_gdp(
            u: *mut f32, ld: c_int, conv: *const f32, cbank: *mut f32, alpha: *const f32, beta: *const f32, a: *const f32, dt: *const f32, sbank: *mut f32, step: *const i32, gate: *const f32,
            norm: *const f32, o: *mut f32, nh: c_int, t: c_int, eps: f32, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_pull(dst: *mut i32, host: *const i32, n: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_gdp_chunk(
            u: *mut f32, ld: c_int, conv: *const f32, cbank: *mut f32, alpha: *const f32, beta: *const f32, a: *const f32, dt: *const f32, sbank: *mut f32, step: *const i32, gate: *const f32,
            norm: *const f32, aux: *mut f32, o: *mut f32, nh: c_int, t: c_int, eps: f32, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_put(x: *const f32, ld: c_int, cache: *mut u16, pos: *const i32, width: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_embed(tok: *const i32, table: *const u16, y: *mut f32, copies: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_xadd(r: *mut f32, part: *const f32, tx: *mut f32, rx: *mut f32, late: *mut i32, u: *const f32, first: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_best(y: *const f32, n: c_int, card: c_int, common: c_int, half: c_int, part: *mut f32, tx: *mut f32, rx: *mut f32, late: *mut i32, tok: *mut i32, out: *mut i32, prob: *mut f32, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_select_tc(q: *const f32, w: *const f32, keys: *const u16, score: *mut f32, sel: *mut i32, pos: *const i32, bound: c_int, t: c_int, k: c_int, tmp: *mut u32, s: *mut c_void) -> c_int;
        pub fn nemo_select(q: *const f32, w: *const f32, keys: *const u16, score: *mut f32, stride: c_int, sel: *mut i32, pos: *const i32, bound: c_int, t: c_int, k: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_attn(
            q: *const f32, keys: *const u16, vals: *const u16, sel: *const i32, a: *mut f32, stride: c_int, part: *mut f32, parts: c_int, o: *mut f32, nh: c_int, pos: *const i32, bound: c_int, t: c_int,
            k: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_route(logits: *const f32, bias: *const f32, ids: *mut i32, w: *mut f32, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_experts(
            pool: *const u8, slot: *const i32, w: *const f32, x: *const f32, a: *mut f32, part: *mut f32, y: *mut f32, ff: c_int, t: c_int, step: *const i32, host: *mut u32, card: c_int,
            call: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_lookup(
            ids: *const i32, w: *const f32, lat: *const f32, step: *const i32, table: *const i32, slot: *mut i32, t: c_int, tell: c_int, ids_h: *mut i32, w_h: *mut f32, lat_h: *mut f32,
            flag: *mut i32, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_gather(
            ye: *const f32, tx: *mut f32, rx: *mut f32, late: *mut i32, slot: *const i32, step: *const i32, ready: *const i32, miss: *const f32, norm: *const f32, y: *mut f32, t: c_int, eps: f32,
            s: *mut c_void,
        ) -> c_int;
        pub fn nemo_xwrite(h: *mut f32, part: *const f32, tx: *mut f32, rx: *mut f32, late: *mut i32, u: *const f32, keep: *const f32, wr: *const f32, t: c_int, s: *mut c_void) -> c_int;
    }
}

#[derive(Clone, Copy)]
enum Form {
    /// 12 bits a weight (kernels/nemo.cu, `mv_k`), with the largest group scale
    Twelve(u8),
    /// 8 bits a weight, lossy (kernels/nemo_chunk.cu, `mv8_k`), with the scales' base
    Eight(u32),
}
/// A matrix on a card.
pub struct Mat {
    w: super::DeviceBuffer<u32>,
    sc: super::DeviceBuffer<u8>,
    pub rows: usize,
    pub k: usize,
    form: Form,
    /// the same bytes in page-locked memory, for the other card
    host: std::sync::OnceLock<(super::PinnedHost<u32>, super::PinnedHost<u8>)>,
}
impl Mat {
    /// [rows][k] BF16 bits to the current card.
    pub fn new(w: &[u16], k: usize) -> Result<Mat> {
        let (a, sc) = pack(w, k);
        Ok(Mat { w: super::DeviceBuffer::from_slice(&a)?, sc: super::DeviceBuffer::from_slice(&sc)?, rows: w.len() / k, k, form: Form::Twelve(sc.iter().copied().max().unwrap_or(0)), host: Default::default() })
    }
    /// The same in 8 bits a weight, which is lossy and needs tensor cores; `k` a multiple of 256.
    pub fn new8(w: &[u16], k: usize) -> Result<Mat> {
        let (a, sc, base) = pack8(w, k);
        Ok(Mat { w: super::DeviceBuffer::from_slice(&a)?, sc: super::DeviceBuffer::from_slice(&sc)?, rows: w.len() / k, k, form: Form::Eight(base), host: Default::default() })
    }
}
/// The output layer: rows of 3072, read in two passes where the card has tensor cores (kernels/nemo_chunk.cu, `mv4_k`).
pub enum Head {
    Plain(Mat),
    /// upper plane, then lower plane; the scales; their base
    Planes(super::DeviceBuffer<u32>, super::DeviceBuffer<u8>, u32),
}
impl Head {
    pub fn planes(w: &[u16]) -> Result<Head> {
        let (a, sc, base) = pack8(w, 3072);
        let mut p = vec![0u32; a.len()];
        let (hi, lo) = p.split_at_mut(a.len() / 2);
        for ((a, h), l) in a.chunks_exact(2).zip(hi).zip(lo) {
            *h = a[0] & 0xf0f0_f0f0 | a[1] >> 4 & 0x0f0f_0f0f;
            *l = (a[0] & 0x0f0f_0f0f) << 4 | a[1] & 0x0f0f_0f0f;
        }
        Ok(Head::Planes(super::DeviceBuffer::from_slice(&p)?, super::DeviceBuffer::from_slice(&sc)?, base))
    }
    /// The first `rows` logits of `t` rows of `x`: all exact with `top` 0; else the `top` largest of each row are, the others to about 0.2 and below those.
    ///
    /// # Safety
    /// As for `matvec`; `wide` as large as `y`, `most` for `MOST` values, `tmp` as for `matvec_wide`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(&self, x: *const f32, y: *mut f32, wide: *mut f32, most: *mut i32, rows: usize, t: c_int, top: usize, tmp: *mut u32) -> Result<()> {
        match self {
            Head::Plain(m) => matvec_wide(m, x, y, rows, t, false, tmp),
            Head::Planes(w, sc, base) => ck(sys::nemo_head(w.as_ptr(), w.len() / 2, sc.as_ptr(), x, y, wide, most, rows as c_int, t, *base, top as c_int, tmp, cur_stream())),
        }
    }
}
/// Values `Head::run` needs behind `most`.
pub const MOST: usize = 8 + 8 * 4096;
/// The `k` largest of each of `rows` rows of `n`, largest first, ties by lower index; a row with a NaN sets its `flag`.
///
/// # Safety
/// `val`, `idx`: rows * k values the device can write (page-locked RAM too); `flag`: `rows`, `ws`: `topk_ws_len(rows)` ints in VRAM.
#[allow(clippy::too_many_arguments)]
pub unsafe fn topk(x: *const f32, n: usize, k: usize, rows: usize, val: *mut f32, idx: *mut i32, flag: *mut i32, ws: *mut i32) -> Result<()> {
    ck(super::sys::wm_topk_rows(x, n as c_int, k as c_int, rows as c_int, val, idx, flag, ws, cur_stream()))
}
/// BF16 rows of `k` to groups of 32: twelve words each, and the biased exponent of the group's scale.
pub fn pack(w: &[u16], k: usize) -> (Vec<u32>, Vec<u8>) {
    assert!(k % 32 == 0 && w.len() % k == 0);
    let groups = w.len() / 32;
    let (mut a, mut sc) = (vec![0u32; groups * 12], vec![0u8; groups]);
    let n = std::thread::available_parallelism().map_or(8, |v| v.get() / 2).max(1);
    let rows = (w.len() / k).div_ceil(n).max(1);
    std::thread::scope(|t| {
        for ((w, a), sc) in w.chunks(rows * k).zip(a.chunks_mut(rows * k / 32 * 12)).zip(sc.chunks_mut(rows * k / 32)) {
            t.spawn(move || {
                for (i, (o, sc)) in a.chunks_exact_mut(12).zip(sc).enumerate() {
                    let (row, g) = (&w[i / (k / 32) * k..][..k], i % (k / 32));
                    let (g0, lane) = (g / 32 * 32, g % 32);
                    let n = (k / 32 - g0).min(32);
                    let h: [u32; 32] = std::array::from_fn(|j| row[32 * g0 + 4 * (j / 4 * n + lane) + j % 4] as u32);
                    // the largest exponent gets code 15; scales below 2^-126 do not exist, such a group is as good as zero
                    let base = h.iter().map(|h| h >> 7 & 255).max().unwrap() as i32 - 15;
                    let scale = (base - 112 + 127).max(0);
                    *sc = scale as u8;
                    let f = h.map(|h| {
                        let e = (h >> 7 & 255) as i32 - base;
                        (h & 0x8000) << 16 | if e < 0 { 0 } else { (e as u32) << 23 | (h & 127) << 16 }
                    });
                    for (i, o) in o.iter_mut().enumerate() {
                        *o = f[2 * i] | f[2 * i + 1] >> 16;
                    }
                    for j in 0..8 {
                        let (f, sh, o) = (f[24 + j], 16 * (j % 2), &mut o[j / 2 * 3..][..3]);
                        let (e, m, s) = (f >> 23 & 15, f >> 16 & 127, f >> 31);
                        o[0] |= e << 27 >> sh;
                        o[1] |= (s << 3 | m >> 4) << 27 >> sh;
                        o[2] |= (m & 15) << 27 >> sh;
                    }
                }
            });
        }
    });
    (a, sc)
}
/// BF16 rows of `k` to int8 with a scale per 32 (layout: kernels/nemo_chunk.cu, `mv8_k`): words, scale codes, their base. Of the scale that just holds the largest
/// weight and the three steps below it, which clip, a group gets the one with the smallest squared error.
pub fn pack8(w: &[u16], k: usize) -> (Vec<u32>, Vec<u8>, u32) {
    assert!(k % 256 == 0 && w.len() % k == 0);
    let (gs, bands) = (k / 32, (w.len() / k).div_ceil(16));
    let top = w.iter().map(|h| h & 0x7fff).max().unwrap_or(0);
    let base = ((f32::from_bits((top as u32) << 16) / 127.0).to_bits() >> 23).saturating_sub(30).max(1) << 23;
    let (mut a, mut sc) = (vec![0x8080_8080u32; bands * gs * 128], vec![0u8; bands * gs * 16]);
    let n = std::thread::available_parallelism().map_or(8, |v| v.get() / 2).max(1);
    let part = bands.div_ceil(n).max(1);
    std::thread::scope(|t| {
        for ((w, a), sc) in w.chunks(part * 16 * k).zip(a.chunks_mut(part * gs * 128)).zip(sc.chunks_mut(part * gs * 16)) {
            t.spawn(move || {
                for (i, x) in w.chunks_exact(32).enumerate() {
                    let (row, g) = (i / gs, i % gs);
                    let (band, r) = (row / 16, row % 16);
                    let x: [f32; 32] = std::array::from_fn(|i| f32::from_bits((x[i] as u32) << 16));
                    let top = x.iter().fold(0f32, |m, v| m.max(v.abs()));
                    if top == 0.0 {
                        continue;
                    }
                    let most = ((top / 127.0).to_bits().saturating_sub(base) + 0xfffff >> 20).min(255);
                    let mut best = (f32::INFINITY, 0, [0i32; 32]);
                    for code in most.saturating_sub(3)..=most {
                        let s = f32::from_bits((code << 20) + base);
                        // adding and taking away 1.5 x 2^23 rounds to the nearest integer, ties to even
                        let q = x.map(|v| ((v / s).clamp(-127.0, 127.0) + 12582912.0) - 12582912.0);
                        let d = x.iter().zip(&q).map(|(x, q)| (x - q * s) * (x - q * s)).sum::<f32>();
                        if d < best.0 {
                            best = (d, code, q.map(|q| q as i32));
                        }
                    }
                    sc[((band * 8 + r % 8) * gs + g) * 2 + r / 8] = best.1 as u8;
                    for (i, q) in best.2.iter().enumerate() {
                        let (o, sh) = (&mut a[((band * gs + g) * 32 + r % 8 * 4 + i % 8 / 2) * 4 + i / 8], 8 * (i % 2 * 2 + r / 8));
                        *o = *o & !(255 << sh) | ((q + 128) as u32) << sh;
                    }
                }
            });
        }
    });
    (a, sc, base)
}
/// The weights that `pack8` kept.
pub fn unpack8(a: &[u32], sc: &[u8], base: u32, rows: usize, k: usize) -> Vec<f32> {
    let gs = k / 32;
    let at = |r: usize, c: usize| {
        let (band, g, i) = (r / 16, c / 32, c % 32);
        let s = f32::from_bits(((sc[((band * 8 + r % 8) * gs + g) * 2 + r % 16 / 8] as u32) << 20) + base);
        let b = a[((band * gs + g) * 32 + r % 8 * 4 + i % 8 / 2) * 4 + i / 8] >> (8 * (i % 2 * 2 + r % 16 / 8)) & 255;
        (b as i32 - 128) as f32 * s
    };
    (0..rows * k).map(|i| at(i / k, i % k)).collect()
}
/// `t` rows of `x` through the first `rows` rows of `m`: y [t][rows], rounded to BF16 when `round`.
/// # Safety
/// `x` and `y` are device memory of the matrix's card, large enough, and like the matrix alive until the stream has run it.
/// As `matvec`, for windows of many rows: `tmp` holds [`wide_words`]`(t)` words, 16-byte aligned. The same bits whichever kernel runs (NM50).
///
/// # Safety
/// As for `matvec`; `tmp` is this product's alone until it has run.
pub unsafe fn matvec_wide(m: &Mat, x: *const f32, y: *mut f32, rows: usize, t: c_int, round: bool, tmp: *mut u32) -> Result<()> {
    // `bench/nemochonk/wide_bench.cu`: from five rows on always; before, reading the rows from VRAM has to make up for a launch
    let wide = t > if m.k > 3072 || rows * m.k > 5 << 20 { 3 } else { 4 } || t == 3 && rows * m.k > 20 << 20;
    match m.form {
        Form::Eight(base) if wide => {
            assert!(rows <= m.rows);
            ck(sys::nemo_matvec8w(m.w.as_ptr(), m.sc.as_ptr(), x, y, rows as c_int, m.k as c_int, t, base, round as c_int, tmp, cur_stream()))
        }
        _ => matvec(m, x, y, rows, t, round),
    }
}
/// For matrices of up to 6144 columns.
pub const fn wide_words(t: usize) -> usize {
    t.next_multiple_of(8) * (6144 / 2 + 6144 / 16)
}
pub unsafe fn matvec(m: &Mat, x: *const f32, y: *mut f32, rows: usize, t: c_int, round: bool) -> Result<()> {
    assert!(rows <= m.rows);
    ck(match m.form {
        Form::Twelve(_) => sys::nemo_matvec(m.w.as_ptr(), m.sc.as_ptr(), x, y, rows as c_int, m.k as c_int, t, round as c_int, cur_stream()),
        Form::Eight(base) => sys::nemo_matvec8(m.w.as_ptr(), m.sc.as_ptr(), x, y, rows as c_int, m.k as c_int, t, base, round as c_int, cur_stream()),
    })
}

/// An expert with up to 32 of the rows that chose it: the places of its W1 and W2 in the pool, its part of the list of uses.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub up: i32,
    pub down: i32,
    pub first: i32,
    pub n: i32,
}
/// Whether the current card has the tensor cores `mm` needs.
/// Largest size of an index key `select_tc` can take.
pub const SELECT_KEYS: f32 = 32.0;
pub const fn select_words(t: usize) -> usize {
    t.next_power_of_two() * 264
}
pub fn has_tc() -> bool {
    unsafe { sys::nemo_has_tc() != 0 }
}
/// A matrix unpacked for `mm` in borrowed device memory (`Mat::dense_words`).
#[derive(Clone, Copy)]
pub struct Dense {
    w: *const u32,
    rows: usize,
    pub k: usize,
    wex: i32,
}
impl Mat {
    pub fn dense_words(&self) -> usize {
        self.rows.next_multiple_of(16) * self.k / 2
    }
    /// # Safety
    /// `to`: `dense_words()` words of this card, left alone while the result is in use.
    pub unsafe fn unpack(&self, to: *mut u32) -> Result<Dense> {
        self.unpack_from(self.w.as_ptr(), self.sc.as_ptr(), to)
    }
    /// Keeps a copy in page-locked memory, from where the other card can unpack it too. The matrix's card is the current one.
    pub fn share(&self) -> Result<()> {
        if self.host.get().is_none() {
            let h = (super::PinnedHost::new(self.w.len())?, super::PinnedHost::new(self.sc.len())?);
            super::copy_d2h_async(&h.0, 0, &self.w, self.w.len())?;
            super::copy_d2h_async(&h.1, 0, &self.sc, self.sc.len())?;
            super::stream_synchronize()?;
            let _ = self.host.set(h);
        }
        Ok(())
    }
    /// `unpack` on the other card, after `share`.
    ///
    /// # Safety
    /// As for `unpack`.
    pub unsafe fn unpack_shared(&self, to: *mut u32) -> Result<Dense> {
        let (w, sc) = self.host.get().expect("a shared matrix");
        self.unpack_from(w.as_slice().as_ptr(), sc.as_slice().as_ptr(), to)
    }
    unsafe fn unpack_from(&self, w: *const u32, sc: *const u8, to: *mut u32) -> Result<Dense> {
        let (rows, k) = (self.rows as c_int, self.k as c_int);
        let wex = match self.form {
            Form::Twelve(top) => {
                ck(sys::nemo_unpack(w, sc, to, rows, k, top as c_int, cur_stream()))?;
                top as i32 - 127 - 14
            }
            Form::Eight(base) => {
                // the scales end at 2^(e + 1), 127 of the largest at 2^(e + 8), which becomes 2^15
                let wex = (base >> 23) as i32 + 31 - 127 - 7;
                ck(sys::nemo_unpack8(w, sc, to, rows, k, base, wex, cur_stream()))?;
                wex
            }
        };
        Ok(Dense { w: to, rows: self.rows, k: self.k, wex })
    }
}
/// `t` rows of `x`, `ld` apart, through a dense matrix: y [t][ldy]. `xh`: t (to the next 8) x k / 2 words, `ex`: as many ints of scratch.
/// # Safety
/// As for `matvec`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn mm(m: Dense, x: *const f32, ld: usize, xh: *mut u32, ex: *mut i32, y: *mut f32, ldy: usize, t: usize, round: bool) -> Result<()> {
    ck(sys::nemo_rows(x, ld as c_int, xh, ex, m.k as c_int, t as c_int, cur_stream()))?;
    mul(m, xh, ex, y, ldy, t, round)
}
/// `n` values (a multiple of 4) from page-locked host memory on stream `s`, beside what the card computes meanwhile.
/// # Safety
/// As for `matvec`; the events around it keep both places alive and unshared.
pub unsafe fn fetch(dst: *mut f32, host: *const f32, n: usize, s: *mut c_void) -> Result<()> {
    ck(sys::nemo_fetch(dst, host, n as c_int, s))
}
/// Rows for `mul`: xh [t to a multiple of 8][k / 2], ex as many.
/// # Safety
/// As for `matvec`.
pub unsafe fn rows(x: *const f32, ld: usize, xh: *mut u32, ex: *mut i32, k: usize, t: usize) -> Result<()> {
    ck(sys::nemo_rows(x, ld as c_int, xh, ex, k as c_int, t as c_int, cur_stream()))
}
/// `mm` for rows that are in `xh` already.
/// # Safety
/// As for `matvec`.
pub unsafe fn mul(m: Dense, xh: *const u32, ex: *const i32, y: *mut f32, ldy: usize, t: usize, round: bool) -> Result<()> {
    ck(sys::nemo_mm(m.w, xh, ex, y, ldy as c_int, m.rows as c_int, m.k as c_int, t as c_int, m.wex, round as c_int, cur_stream()))
}

pub const LATENT: usize = 768;
pub const INTER: usize = 4096;
/// Bytes of a slot that holds `ff` of an expert's 4096 inner rows: 4-bit codes and one exponent per 32 weights, for both matrices.
pub const fn slot_bytes(ff: usize) -> usize {
    2 * (ff * (LATENT / 2 + LATENT / 32))
}
/// Words of a record of 32 inner values; records of an expert.
pub const RECORD: usize = 20;
pub const RECORDS: usize = INTER / 32;
/// The tag of call `call` (< 32) in window `seq`.
pub const fn tag(seq: i32, call: usize) -> u16 {
    (seq as u32).wrapping_mul(32).wrapping_add(call as u32) as u16
}
/// The 32 inner values of a record that `experts` writes under `tag`, once they are there; what was read is emptied. None: they did not come within seconds.
/// Records that are not read must be emptied (all words !0) before the cards write there again.
///
/// # Safety
/// `rec` holds [`RECORD`] words, 16-byte aligned; nothing else reads or, after its packets, writes them meanwhile.
pub unsafe fn inner(rec: *mut u32, tag: u16, out: &mut [f32]) -> Option<()> {
    use std::arch::x86_64::*;
    let packet = |p: usize| -> Option<[u16; 8]> {
        let at = rec.add(4 * p).cast::<__m128i>();
        let none = _mm_set1_epi32(-1);
        let mut n = 0u32;
        loop {
            let q = _mm_load_si128(std::hint::black_box(at));
            let v: [u16; 8] = std::mem::transmute(q);
            let empty = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(q, none)));
            // all 32 values active: the mask looks empty and stays so
            if v[if p == 0 { 2 } else { 0 }] == tag && (empty == 0 || p == 0 && empty == 1 && n > 100_000) {
                _mm_store_si128(at, none);
                return Some(v);
            }
            std::hint::spin_loop();
            n += 1;
            if n > 1 << 28 {
                return None;
            }
        }
    };
    out[..32].fill(0.0);
    let mut v = packet(0)?;
    let mut mask = v[0] as u32 | (v[1] as u32) << 16;
    let (mut p, mut i) = (0, 3);
    while mask != 0 {
        if i == 8 {
            p += 1;
            (v, i) = (packet(p)?, 1);
        }
        out[mask.trailing_zeros() as usize] = f32::from_bits((v[i] as u32) << 16);
        mask &= mask - 1;
        i += 1;
    }
    Some(())
}
/// What the cards read of an expert whose W1 and W2 are in these places of the pool (in units of half a slot; -1: not in VRAM).
pub const fn both(up: i32, down: i32) -> i32 {
    if up < 0 { -1 } else if down < 0 { up | !0xffff } else { up | down << 16 }
}
/// What `lookup` writes behind the slots, for `experts`: per job the up to four jobs of its expert that run at once, a byte each, or -1 (`groups` in nemo.cu).
pub fn groups(slot: &[i32]) -> Vec<i32> {
    (0..slot.len()).map(|i| {
        let same = |j: &usize| slot[*j] & 0xffff == slot[i] & 0xffff;
        if slot[i] & 0xffff == 0xffff || (0..i).filter(same).count() % 4 != 0 {
            return -1;
        }
        (i..slot.len()).filter(same).take(4).enumerate().fold(!0u32, |v, (n, j)| v & !(255 << (8 * n)) | (j as u32) << (8 * n)) as i32
    }).collect()
}
/// The part of an expert with inner rows `r0 .. r0 + ff`, from ggml's MXFP4 rows (17-byte blocks: exponent, 16 code bytes) to the slot layout of `nemo_experts`.
pub fn pack_expert(w1: &[u8], w2: &[u8], r0: usize, ff: usize, out: &mut [u8]) {
    assert!(w1.len() == INTER * LATENT / 32 * 17 && w2.len() == w1.len() && out.len() == slot_bytes(ff) && r0 % 32 == 0 && ff % 32 == 0);
    let (o1, o2) = out.split_at_mut(slot_bytes(ff) / 2);
    let split = |src: &mut dyn Iterator<Item = &[u8]>, o: &mut [u8]| {
        let (codes, exps) = o.split_at_mut(o.len() / 17 * 16);
        for ((b, c), e) in src.zip(codes.chunks_exact_mut(16)).zip(exps) {
            *e = b[0];
            c.copy_from_slice(&b[1..]);
        }
    };
    let row1 = LATENT / 32 * 17;
    split(&mut w1[r0 * row1..(r0 + ff) * row1].chunks_exact(17), o1);
    // W2 by columns
    let (codes, exps) = o2.split_at_mut(ff * LATENT / 2);
    codes.fill(0);
    for (r, row) in w2.chunks_exact(INTER / 32 * 17).enumerate() {
        for (g, b) in row[r0 / 32 * 17..(r0 + ff) / 32 * 17].chunks_exact(17).enumerate() {
            exps[g * LATENT + r] = b[0];
            for j in 0..32 {
                let v = b[1 + j % 16] >> (4 * (j / 16)) & 15;
                codes[(g * 32 + j) * (LATENT / 2) + r / 32 * 16 + r % 16] |= v << (4 * (r % 32 / 16));
            }
        }
    }
}

macro_rules! wrap {
    ($($(#[$m:meta])* $name:ident = $sys:ident($($a:ident: $t:ty),*);)*) => {$(
        $(#[$m])*
        /// # Safety
        /// Every pointer is device memory of the current card, large enough for the kernel's layout, and alive until the stream has run it.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn $name($($a: $t),*) -> Result<()> {
            ck(sys::$sys($($a,)* cur_stream()))
        }
    )*};
}
wrap! {
    /// Weighted sum of the streams, normalised.
    read = nemo_read(h: *const f32, w: *const f32, norm: *const f32, y: *mut f32, t: c_int, eps: f32);
    /// Adds `u` (and `v` unless null) to the streams.
    write = nemo_write(h: *mut f32, u: *const f32, v: *const f32, keep: *const f32, wr: *const f32, t: c_int);
    /// y = a + b, rounded to BF16 when `round`.
    sum = nemo_sum(a: *const f32, b: *const f32, y: *mut f32, n: c_int, round: c_int);
    rms_row = nemo_rms_row(x: *const f32, at: *const i32, w: *const f32, y: *mut f32, n: c_int, eps: f32);
    rms = nemo_rms(x: *const f32, w: *const f32, y: *mut f32, n: c_int, t: c_int, eps: f32);
    /// Rows of `x` lie `ldx` apart.
    layer_norm = nemo_layer_norm(x: *const f32, ldx: c_int, w: *const f32, b: *const f32, y: *mut f32, n: c_int, t: c_int, eps: f32);
    relu2 = nemo_relu2(x: *mut f32, n: c_int);
    /// The experts' input for `chunk_experts`: h [t][384], ex [t].
    lat = nemo_lat(x: *const f32, h: *mut u32, ex: *mut i32, t: c_int);
    /// `n` items; `uses`: row * 10 + place in its routing; `a`: the items' uses x ff / 2 words, uses[base] has its first row; out [t * 10][768].
    chunk_experts = nemo_chunk_experts(pool: *const u8, items: *const Item, uses: *const i32, base: c_int, lat: *const u32, ex: *const i32, a: *mut u32, out: *mut f32, ff: c_int, n: c_int);
    /// Outputs of uses that the host has computed: out [uses[i]][768] = v [i][768], `v` page-locked host memory; null: zero.
    place = nemo_place(out: *mut f32, uses: *const i32, v: *const f32, n: c_int);
    /// Each row's experts, weighted and summed.
    mix = nemo_mix(out: *const f32, w: *const f32, y: *mut f32, t: c_int);
    /// Convolution, recurrence and output norm for the card's `nh` heads. u, alpha, beta and gate are parts of the same rows of `ld` values. The banks hold the states
    /// after each row of the last window; this one starts from row `step[2]`'s.
    gdp = nemo_gdp(u: *mut f32, ld: c_int, conv: *const f32, cbank: *mut f32, alpha: *const f32, beta: *const f32, a: *const f32, dt: *const f32, sbank: *mut f32, step: *const i32,
                   gate: *const f32, norm: *const f32, o: *mut f32, nh: c_int, t: c_int, eps: f32);
    /// `n` words from page-locked host memory without the copy engine, whose queue may be full of experts.
    pull = nemo_pull(dst: *mut i32, host: *const i32, n: c_int);
    /// `gdp` for many rows: only the state after the last one is kept, as row 0 of the banks. aux [t][nh][12] is scratch, rows of `u` start at multiples of 16 bytes, `u` is overwritten.
    gdp_chunk = nemo_gdp_chunk(u: *mut f32, ld: c_int, conv: *const f32, cbank: *mut f32, alpha: *const f32, beta: *const f32, a: *const f32, dt: *const f32, sbank: *mut f32, step: *const i32,
                   gate: *const f32, norm: *const f32, aux: *mut f32, o: *mut f32, nh: c_int, t: c_int, eps: f32);
    /// `t` rows of `width` values, `ld` apart, to `cache[*pos]..`
    put = nemo_put(x: *const f32, ld: c_int, cache: *mut u16, pos: *const i32, width: c_int, t: c_int);
    /// Embeddings of `tok` from the host's BF16 table, each `copies` times.
    embed = nemo_embed(tok: *const i32, table: *const u16, y: *mut f32, copies: c_int, t: c_int);
    /// The drafter's residual: r (0 when `first`) + both cards' addends (+ `u` unless null).
    xadd = nemo_xadd(r: *mut f32, part: *const f32, tx: *mut f32, rx: *mut f32, late: *mut i32, u: *const f32, first: c_int, t: c_int);
    /// Each row's best token over the first `n` of both cards' `half` logits (tokens: see the kernel), to `tok` and, with its probability, to `out` and
    /// `prob` (host memory); either may be null.
    best = nemo_best(y: *const f32, n: c_int, card: c_int, common: c_int, half: c_int, part: *mut f32, tx: *mut f32, rx: *mut f32, late: *mut i32, tok: *mut i32, out: *mut i32, prob: *mut f32, t: c_int);
    /// The same on the tensor cores, for keys below `SELECT_KEYS`: `score` t x (bound rounded up to 4), `tmp` `select_words(t)`.
    select_tc = nemo_select_tc(q: *const f32, w: *const f32, keys: *const u16, score: *mut f32, sel: *mut i32, pos: *const i32, bound: c_int, t: c_int, k: c_int, tmp: *mut u32);
    select = nemo_select(q: *const f32, w: *const f32, keys: *const u16, score: *mut f32, stride: c_int, sel: *mut i32, pos: *const i32, bound: c_int, t: c_int, k: c_int);
    attn = nemo_attn(q: *const f32, keys: *const u16, vals: *const u16, sel: *const i32, a: *mut f32, stride: c_int, part: *mut f32, parts: c_int, o: *mut f32, nh: c_int, pos: *const i32, bound: c_int, t: c_int, k: c_int);
    route = nemo_route(logits: *const f32, bias: *const f32, ids: *mut i32, w: *mut f32, t: c_int);
    /// Slots of the routed experts from the host's table; card 0 tells the host (`step` = position, token number).
    lookup = nemo_lookup(ids: *const i32, w: *const f32, lat: *const f32, step: *const i32, table: *const i32, slot: *mut i32, t: c_int, tell: c_int, ids_h: *mut i32, w_h: *mut f32, lat_h: *mut f32, flag: *mut i32);
    /// Both cards' experts and the CPU's, normalised. `tx` / `rx`: the other card's and this card's exchange slot (XEMPTY = -1 bits when nothing is there).
    gather = nemo_gather(ye: *const f32, tx: *mut f32, rx: *mut f32, late: *mut i32, slot: *const i32, step: *const i32, ready: *const i32, miss: *const f32, norm: *const f32, y: *mut f32, t: c_int, eps: f32);
    /// The two cards' addends, summed, rounded and (plus `u` unless null) added to the streams.
    xwrite = nemo_xwrite(h: *mut f32, part: *const f32, tx: *mut f32, rx: *mut f32, late: *mut i32, u: *const f32, keep: *const f32, wr: *const f32, t: c_int);
    /// Ten experts a row (at most 4 rows) from the pool, weighted and summed (`part`: [t][10][8][768]). `slot`: see `both`; negative: left out (its share is zero), and if
    /// its W1 is there the inner values go to `host` ([jobs][`RECORDS`][`RECORD`] page-locked words, see [`inner`]). Null: nothing of that.
    experts = nemo_experts(pool: *const u8, slot: *const i32, w: *const f32, x: *const f32, a: *mut f32, part: *mut f32, y: *mut f32, ff: c_int, t: c_int, step: *const i32, host: *mut u32, card: c_int, call: c_int);
}
