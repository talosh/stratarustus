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
        pub fn nemo_rms(x: *const f32, w: *const f32, y: *mut f32, n: c_int, t: c_int, eps: f32, s: *mut c_void) -> c_int;
        pub fn nemo_layer_norm(x: *const f32, ldx: c_int, w: *const f32, b: *const f32, y: *mut f32, n: c_int, t: c_int, eps: f32, s: *mut c_void) -> c_int;
        pub fn nemo_relu2(x: *mut f32, n: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_matvec(w: *const u32, sc: *const u8, x: *const f32, y: *mut f32, rows: c_int, k: c_int, t: c_int, round: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_has_tc() -> c_int;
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
        pub fn nemo_select(q: *const f32, w: *const f32, keys: *const u16, score: *mut f32, stride: c_int, sel: *mut i32, pos: *const i32, bound: c_int, t: c_int, k: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_attn(
            q: *const f32, keys: *const u16, vals: *const u16, sel: *const i32, a: *mut f32, stride: c_int, part: *mut f32, parts: c_int, o: *mut f32, nh: c_int, pos: *const i32, bound: c_int, t: c_int,
            k: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_route(logits: *const f32, bias: *const f32, ids: *mut i32, w: *mut f32, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_experts(
            pool: *const u8, slot_bytes: usize, slot: *const i32, w: *const f32, x: *const f32, a: *mut f32, part: *mut f32, y: *mut f32, ff: c_int, t: c_int, s: *mut c_void,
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

/// A matrix on a card, 12 bits a weight (layout: kernels/nemo.cu, `mv_k`).
pub struct Mat {
    w: super::DeviceBuffer<u32>,
    sc: super::DeviceBuffer<u8>,
    pub rows: usize,
    pub k: usize,
    /// the largest group scale
    top: u8,
}
impl Mat {
    /// [rows][k] BF16 bits to the current card.
    pub fn new(w: &[u16], k: usize) -> Result<Mat> {
        let (a, sc) = pack(w, k);
        Ok(Mat { w: super::DeviceBuffer::from_slice(&a)?, sc: super::DeviceBuffer::from_slice(&sc)?, rows: w.len() / k, k, top: sc.iter().copied().max().unwrap_or(0) })
    }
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
/// `t` rows of `x` through the first `rows` rows of `m`: y [t][rows], rounded to BF16 when `round`.
/// # Safety
/// `x` and `y` are device memory of the matrix's card, large enough, and like the matrix alive until the stream has run it.
pub unsafe fn matvec(m: &Mat, x: *const f32, y: *mut f32, rows: usize, t: c_int, round: bool) -> Result<()> {
    assert!(rows <= m.rows);
    ck(sys::nemo_matvec(m.w.as_ptr(), m.sc.as_ptr(), x, y, rows as c_int, m.k as c_int, t, round as c_int, cur_stream()))
}

/// An expert with up to 32 of the rows that chose it: its place in the pool in bytes, its part of the list of uses.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub at: usize,
    pub first: i32,
    pub n: i32,
}
/// Whether the current card has the tensor cores `mm` needs.
pub fn has_tc() -> bool {
    unsafe { sys::nemo_has_tc() != 0 }
}
/// A matrix unpacked for `mm` in borrowed device memory (`Mat::dense_words`).
#[derive(Clone, Copy)]
pub struct Dense {
    w: *const u32,
    rows: usize,
    k: usize,
    wex: i32,
}
impl Mat {
    pub fn dense_words(&self) -> usize {
        self.rows.next_multiple_of(16) * self.k / 2
    }
    /// # Safety
    /// `to`: `dense_words()` words of this card, left alone while the result is in use.
    pub unsafe fn unpack(&self, to: *mut u32) -> Result<Dense> {
        ck(sys::nemo_unpack(self.w.as_ptr(), self.sc.as_ptr(), to, self.rows as c_int, self.k as c_int, self.top as c_int, cur_stream()))?;
        Ok(Dense { w: to, rows: self.rows, k: self.k, wex: self.top as i32 - 127 - 14 })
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
    select = nemo_select(q: *const f32, w: *const f32, keys: *const u16, score: *mut f32, stride: c_int, sel: *mut i32, pos: *const i32, bound: c_int, t: c_int, k: c_int);
    attn = nemo_attn(q: *const f32, keys: *const u16, vals: *const u16, sel: *const i32, a: *mut f32, stride: c_int, part: *mut f32, parts: c_int, o: *mut f32, nh: c_int, pos: *const i32, bound: c_int, t: c_int, k: c_int);
    route = nemo_route(logits: *const f32, bias: *const f32, ids: *mut i32, w: *mut f32, t: c_int);
    /// Slots of the routed experts from the host's table; card 0 tells the host (`step` = position, token number).
    lookup = nemo_lookup(ids: *const i32, w: *const f32, lat: *const f32, step: *const i32, table: *const i32, slot: *mut i32, t: c_int, tell: c_int, ids_h: *mut i32, w_h: *mut f32, lat_h: *mut f32, flag: *mut i32);
    /// Both cards' experts and the CPU's, normalised. `tx` / `rx`: the other card's and this card's exchange slot (XEMPTY = -1 bits when nothing is there).
    gather = nemo_gather(ye: *const f32, tx: *mut f32, rx: *mut f32, late: *mut i32, slot: *const i32, step: *const i32, ready: *const i32, miss: *const f32, norm: *const f32, y: *mut f32, t: c_int, eps: f32);
    /// The two cards' addends, summed, rounded and (plus `u` unless null) added to the streams.
    xwrite = nemo_xwrite(h: *mut f32, part: *const f32, tx: *mut f32, rx: *mut f32, late: *mut i32, u: *const f32, keep: *const f32, wr: *const f32, t: c_int);
    /// Ten experts a row (at most 4 rows) from the slot pool, weighted and summed (`part`: [t][10][8][768]); slot < 0: left out (its share is zero).
    experts = nemo_experts(pool: *const u8, slot_bytes: usize, slot: *const i32, w: *const f32, x: *const f32, a: *mut f32, part: *mut f32, y: *mut f32, ff: c_int, t: c_int);
}
