//! NemoChonk kernels (kernels/nemo.cu, docs/NEMOCHONK.md): thin wrappers over device pointers. Layouts and meaning are described at each kernel.
use super::{ck, cur_stream, Result};
use std::ffi::c_void;
use std::os::raw::c_int;

mod sys {
    use super::*;
    extern "C" {
        pub fn nemo_read(h: *const f32, w: *const f32, norm: *const f32, y: *mut f32, p: *mut u32, t: c_int, eps: f32, s: *mut c_void) -> c_int;
        pub fn nemo_write(h: *mut f32, u: *const f32, v: *const f32, keep: *const f32, wr: *const f32, t: c_int, round: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_sum(a: *const f32, b: *const f32, y: *mut f32, n: c_int, round: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_rms_row(x: *const f32, at: *const i32, w: *const f32, y: *mut f32, n: c_int, eps: f32, s: *mut c_void) -> c_int;
        pub fn nemo_rms(x: *const f32, w: *const f32, y: *mut f32, p: *mut u32, n: c_int, t: c_int, eps: f32, s: *mut c_void) -> c_int;
        pub fn nemo_layer_norm(x: *const f32, ldx: c_int, w: *const f32, b: *const f32, y: *mut f32, p: *mut u32, n: c_int, t: c_int, eps: f32, s: *mut c_void) -> c_int;
        pub fn nemo_relu2(x: *mut f32, p: *mut u32, k: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_matvec(w: *const u32, sc: *const u8, x: *const f32, y: *mut f32, rows: c_int, k: c_int, t: c_int, round: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_has_tc() -> c_int;
        pub fn nemo_chunks() -> c_int;
        pub fn nemo_soft() -> c_int;
        pub fn nemo_trial() -> c_int;
        pub fn nemo_narrow(set: c_int) -> c_int;
        pub fn nemo_pack8(x: *const f32, p: *mut u32, k: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_mulx(w: *const u32, sc: *const u8, base: u32, p: *mut u32, k: c_int, t: c_int, h: *mut f32, own: *mut f32, tx: *mut f32, rx: *const f32, late: *mut c_int, mark: c_int, u: *const f32,
                         keep: *const f32, wr: *const f32, next: *const Next, n: c_int, eps: f32, gate: *const c_int, step: *const c_int, call: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_mul8(
            w: *const u32, sc: *const u8, y: *mut f32, rows: c_int, base: u32, round: c_int, w2: *const u32, sc2: *const u8, y2: *mut f32, rows2: c_int, base2: u32, round2: c_int, p: *const u32,
            k: c_int, t: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_fetch(dst: *mut f32, host: *const f32, n: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_head_copy(w: *mut u32, lo: usize, sc: *mut u8, names: *mut i32, at: *const i32, n: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_head(w: *const u32, lo: usize, sc: *const u8, x: *const f32, y: *mut f32, wide: *mut f32, most: *mut i32, rows: c_int, t: c_int, base: u32, top: c_int, within: *const f32, tmp: *mut u32, s: *mut c_void) -> c_int;
        pub fn nemo_unpack8(w: *const u32, sc: *const u8, o: *mut u32, rows: c_int, k: c_int, base: u32, wex: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_unpack(w: *const u32, sc: *const u8, o: *mut u32, rows: c_int, k: c_int, top: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_rows(x: *const f32, ld: c_int, xh: *mut u32, ex: *mut i32, k: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_mm(fix: *mut u32, w: *const u32, sc: *const u8, base: u32, xh: *const u32, ex: *const i32, y: *mut f32, ldy: c_int, rows: c_int, k: c_int, t: c_int, wex: c_int, round: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_pick_words(bound: c_int, t: c_int, quick: c_int) -> usize;
        pub fn nemo_pick(q: *const f32, w: *const f32, keys: *const u16, sel: *mut i32, pos: *const i32, bound: c_int, t: c_int, most: c_int, tmp: *mut u32, words: usize, s: *mut c_void) -> c_int;
        pub fn nemo_lat(x: *const f32, h: *mut u32, ex: *mut i32, one: *mut f32, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_chunk_experts(
            pool: *const u8, items: *const Item, uses: *const i32, base: c_int, lat: *const u32, ex: *const i32, one: *const f32, a: *mut u32, out: *mut f32, ff: c_int, n: c_int, n64: c_int,
            late: *mut i32, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_chunk_inner(pool: *const u8, items: *const Item, uses: *const i32, base: c_int, lat: *const u32, ex: *const i32, a: *mut u32, n: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_place(out: *mut f32, uses: *const i32, v: *const f32, n: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_move(pool: *mut u8, pairs: *const i32, n: c_int, ff: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_mix(out: *const f32, w: *const f32, h: *mut u32, ex: *mut i32, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_sums(a: *const u32, ax: *const i32, b: *const u32, bx: *const i32, norm: *const f32, xh: *mut u32, ex: *mut i32, t: c_int, eps: f32, s: *mut c_void) -> c_int;
        pub fn nemo_hand(lat: *const u32, ex: *const i32, uses: *const i32, host: *mut f32, n: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_gdp(
            u: *mut f32, ld: c_int, conv: *const f32, cbank: *mut f32, alpha: *const f32, beta: *const f32, a: *const f32, dt: *const f32, sbank: *mut f32, step: *const i32, gate: *const f32,
            norm: *const f32, o: *mut f32, p: *mut u32, nh: c_int, first: c_int, t: c_int, eps: f32, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_pull(dst: *mut i32, host: *const i32, n: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_gdp_chunk(
            u: *mut f32, ld: c_int, conv: *const f32, cbank: *mut f32, alpha: *const f32, beta: *const f32, a: *const f32, dt: *const f32, sbank: *mut f32, step: *const i32, gate: *const f32,
            norm: *const f32, aux: *mut f32, o: *mut f32, nh: c_int, t: c_int, eps: f32, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_gdp_tc(
            u: *mut f32, ld: c_int, conv: *const f32, cbank: *mut f32, alpha: *const f32, beta: *const f32, a: *const f32, dt: *const f32, sbank: *mut f32, step: *const i32, gate: *const f32,
            norm: *const f32, tmp: *mut f32, o: *mut f32, nh: c_int, t: c_int, eps: f32, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_mul16(
            fix0: *mut u32, fix1: *mut u32, sc0: *const u8, base0: u32, sc1: *const u8, base1: u32,
            w0: *const u32, x0: *const u32, ex0: *const i32, sx0: c_int, wex0: c_int, w1: *const u32, x1: *const u32, ex1: *const i32, sx1: c_int, wex1: c_int, y: *mut u32, sy: c_int, rows: c_int, k: c_int, t: c_int,
            square: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_turn(
            h: *mut f32, a: *const u32, b: *const u32, keep: *const f32, wr: *const f32, w0: *const f32, n0: *const f32, o0: *mut u32, e0: *mut i32, w1: *const f32, n1: *const f32, o1: *mut u32, e1: *mut i32, t: c_int,
            eps: f32, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_both(a: *const u32, ax: *const i32, b: *const u32, bx: *const i32, o: *mut u32, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_rms16(x: *const f32, packed: c_int, norm: *const f32, o: *mut u32, ex: *mut i32, t: c_int, eps: f32, s: *mut c_void) -> c_int;
        pub fn nemo_ln_rows(x: *const u32, ex: *const i32, w: *const f32, b: *const f32, o: *mut u32, oex: *mut i32, t: c_int, eps: f32, s: *mut c_void) -> c_int;
        pub fn wm_ballast(stop: *const c_int, mine: c_int, m: *const c_void, bytes: u32, sms: c_int, cycles: c_int, most: i64, sink: *mut c_void, count: *mut c_int, here: *mut c_int, s: *mut c_void) -> c_int;
        pub fn nemo_put(x: *const f32, ld: c_int, cache: *mut u16, pos: *const i32, width: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_enter(u: *const f32, ld: c_int, keys: *mut u16, vals: *mut u16, ik: *mut u16, kw: *const f32, kb: *const f32, x: *const f32, qw: *const f32, qb: *const f32, iw: *const u16, y: *mut f32,
                          p: *mut u32, hw: *mut f32, pos: *const i32, first: c_int, t: c_int, choose: c_int, eps: f32, s: *mut c_void) -> c_int;
        pub fn nemo_embed(tok: *const i32, table: *const u16, y: *mut f32, copies: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_xadd(r: *mut f32, part: *const f32, tx: *mut f32, rx: *const f32, late: *mut i32, marks: *const i32, u: *const f32, first: c_int, t: c_int, gate: *const i32, step: *const i32, call: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_open(gate: *mut i32, step: *const i32, call: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_best(y: *const f32, n: c_int, tokens: *const i32, names: *const i32, extra: c_int, part: *mut f32, tx: *mut f32, rx: *mut f32, late: *mut i32, tok: *mut i32, out: *mut i32, prob: *mut f32, list: *mut f32, tag: *const i32, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_select_tc(q: *const f32, w: *const f32, keys: *const u16, score: *mut f32, sel: *mut i32, pos: *const i32, bound: c_int, t: c_int, k: c_int, tmp: *mut u32, more: *mut u32, s: *mut c_void) -> c_int;
        pub fn nemo_select(q: *const f32, w: *const f32, keys: *const u16, score: *mut f32, stride: c_int, sel: *mut i32, pos: *const i32, bound: c_int, t: c_int, k: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_attn(
            q: *const f32, keys: *const u16, vals: *const u16, sel: *const i32, a: *mut f32, stride: c_int, part: *mut f32, parts: c_int, o: *mut f32, p: *mut u32, nh: c_int, pos: *const i32, bound: c_int, first: c_int, t: c_int,
            k: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_attn_run(
            q: *const f32, keys: *const u16, vals: *const u16, sel: *const i32, list: *mut u32, nu: *mut i32, o: *mut u32, oex: *mut i32, pos: c_int, t: c_int, k: c_int, ke: c_int, ve: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_attn_rows(q: *const f32, keys: *const u16, vals: *const u16, sel: *const i32, o: *mut u32, oex: *mut i32, pos: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_attn_tc(
            q: *const f32, keys: *const u16, vals: *const u16, sel: *const i32, part: *mut f32, parts: c_int, o: *mut f32, p: *mut u32, nh: c_int, pos: *const i32, bound: c_int, first: c_int, t: c_int, k: c_int, ke: c_int,
            ve: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_route(logits: *const f32, bias: *const f32, ids: *mut i32, w: *mut f32, t: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_experts(pool: *const u8, slot: *const i32, x: *const f32, a: *mut f32, part: *mut f32, ff: c_int, t: c_int, step: *const i32, host: *mut u32, card: c_int, call: c_int, late: *mut i32, s: *mut c_void) -> c_int;
        pub fn nemo_weigh(part: *const f32, slot: *const i32, w: *const f32, y: *mut f32, t: c_int, tx: *mut f32, mark: c_int, marks: *const i32, s: *mut c_void) -> c_int;
        pub fn nemo_routes(
            logits: *const f32, bias: *const f32, w: *mut f32, t: c_int, lat: *const f32, step: *const i32, table: *const i32, slot: *mut i32, told: *mut u64, lat_h: *mut f32, flag: *mut i32,
            s: *mut c_void,
        ) -> c_int;
        pub fn nemo_patch(table: *mut i32, at: *const i32, v: *const i32, n: c_int, s: *mut c_void) -> c_int;
        pub fn nemo_ahead(
            pool: *const u8, slot: *const i32, x: *const f32, a: *mut f32, ff: c_int, t: c_int, step: *const i32, host: *mut u32, card: c_int, call: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn nemo_gather(
            ye: *const f32, tx: *mut f32, rx: *const f32, late: *mut i32, mark: c_int, marks: *const i32, slot: *const i32, step: *const i32, ready: *const i32, miss: *const f32, norm: *const f32, y: *mut f32, p: *mut u32, t: c_int, eps: f32,
            s: *mut c_void,
        ) -> c_int;
        pub fn nemo_xwrite(h: *mut f32, part: *const f32, tx: *mut f32, rx: *const f32, late: *mut i32, mark: c_int, u: *const f32, keep: *const f32, wr: *const f32, next: *const super::Next, n: c_int, t: c_int, eps: f32, gate: *const i32, step: *const i32, call: c_int, s: *mut c_void) -> c_int;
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
        let (mut a, sc, base) = pack8(w, k);
        if soft() {
            // signed, and a row's two bytes side by side (kernels/soft8.cuh)
            a.iter_mut().for_each(|w| { let v = *w ^ 0x8080_8080; *w = v & 0xff00_00ff | v >> 8 & 0xff00 | (v & 0xff00) << 8 });
        }
        Ok(Mat { w: super::DeviceBuffer::from_slice(&a)?, sc: super::DeviceBuffer::from_slice(&sc)?, rows: w.len() / k, k, form: Form::Eight(base), host: Default::default() })
    }
}
/// The output layer: rows of 3072, read in two passes where the card has tensor cores (kernels/nemo_chunk.cu, `mv4_k`).
pub enum Head {
    Plain(Mat),
    /// upper plane, then lower plane; the scales; their base; the tokens of the extra rows in front
    Planes(super::DeviceBuffer<u32>, super::DeviceBuffer<u8>, u32, super::DeviceBuffer<i32>),
}
impl Head {
    /// With `extra` rows (a multiple of 32) in front of `w`, all zero until `copy` fills them.
    pub fn planes(w: &[u16], extra: usize) -> Result<Head> {
        assert!(extra % 32 == 0);
        let (a, sc, base) = pack8(w, 3072);
        let front = extra * 3072 / 8;
        let mut p = vec![0x8888_8888u32; a.len() + 2 * front];
        let (hi, lo) = p.split_at_mut(a.len() / 2 + front);
        lo[..front].fill(0);
        for ((a, h), l) in a.chunks_exact(2).zip(&mut hi[front..]).zip(&mut lo[front..]) {
            *h = a[0] & 0xf0f0_f0f0 | a[1] >> 4 & 0x0f0f_0f0f;
            *l = (a[0] & 0x0f0f_0f0f) << 4 | a[1] & 0x0f0f_0f0f;
        }
        let sc = [vec![0; extra * 96], sc].concat();
        Ok(Head::Planes(super::DeviceBuffer::from_slice(&p)?, super::DeviceBuffer::from_slice(&sc)?, base, super::DeviceBuffer::from_slice(&vec![0; extra])?))
    }
    /// The rows in front of the matrix.
    pub fn extra(&self) -> usize {
        match self {
            Head::Plain(_) => 0,
            Head::Planes(_, _, _, names) => names.len(),
        }
    }
    pub fn names(&self) -> *const i32 {
        match self {
            Head::Plain(_) => std::ptr::null(),
            Head::Planes(_, _, _, names) => names.as_ptr(),
        }
    }
    /// For each of `n` triples (from, to, token): extra row `to` becomes a copy of row `from`, both counted from the first extra one; asynchronous.
    ///
    /// # Safety
    /// `at`: 3 `n` values the device can read, unchanged until the kernel ran; no two triples with the same `to`, rows inside the matrix.
    pub unsafe fn copy(&self, at: *const i32, n: usize) -> Result<()> {
        match self {
            Head::Plain(_) => Ok(()),
            Head::Planes(w, sc, _, names) => ck(sys::nemo_head_copy(w.as_ptr() as *mut u32, w.len() / 2, sc.as_ptr() as *mut u8, names.as_ptr() as *mut i32, at, n as c_int, cur_stream())),
        }
    }
    /// The logits of `rows` rows from row `from` on (a multiple of 32; the extra rows count) for `t` rows of `x`: all exact with `top` 0; else the `top` largest of each row are, the others to about 0.2 and below those.
    /// `within` (may be null; needs `top` > 1): a value in VRAM; of the `top` largest only those that far below the largest have to be exact, and all others stay below them.
    ///
    /// # Safety
    /// As for `matvec`; `wide` as large as `y`, `most` for `MOST` values, `tmp` as for `matvec`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(&self, x: *const f32, y: *mut f32, wide: *mut f32, most: *mut i32, from: usize, rows: usize, t: c_int, top: usize, within: *const f32, tmp: *mut u32) -> Result<()> {
        match self {
            Head::Plain(m) => {
                assert!(from == 0);
                matvec(m, x, y, rows, t, false, tmp)
            }
            Head::Planes(w, sc, base, _) => ck(sys::nemo_head(w.as_ptr().add(from * 3072 / 8), w.len() / 2, sc.as_ptr().add(from * 96), x, y, wide, most, rows as c_int, t, *base, top as c_int, within, tmp, cur_stream())),
        }
    }
}
/// Runs of the logits that `best` looks at (`BP` in kernels/nemo.cu).
pub const RUNS: usize = 64;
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
/// Values a word of an exchange between the cards holds (`kernels/xpack.cuh`).
pub const PACKED: usize = 2;
/// For matrices of up to 6144 columns.
pub const fn wide_words(t: usize) -> usize {
    t.next_multiple_of(8) * (6144 / 2 + 6144 / 16)
}
/// What a product multiplies, t rows of k values: `x` for 12-bit matrices, `p` for 8-bit ones: the same packed ([`wide_words`]`(t)` words, 16-byte aligned; `kernels/in8.cuh`). The
/// kernels that make such rows write either or both. Null: not there.
#[derive(Clone, Copy)]
pub struct In {
    pub x: *mut f32,
    pub p: *mut u32,
}
/// y [t][rows] = m x, rounded to BF16 when `round`.
///
/// # Safety
/// Live buffers of the current device of the sizes above; `t` <= 16 for 8-bit matrices.
pub unsafe fn product(m: &Mat, i: In, y: *mut f32, rows: usize, t: c_int, round: bool) -> Result<()> {
    assert!(rows <= m.rows);
    let (w, sc, rows, k) = (m.w.as_ptr(), m.sc.as_ptr(), rows as c_int, m.k as c_int);
    match m.form {
        Form::Twelve(_) => {
            assert!(!i.x.is_null(), "a 12-bit matrix needs plain inputs");
            ck(sys::nemo_matvec(w, sc, i.x, y, rows, k, t, round as c_int, cur_stream()))
        }
        Form::Eight(base) => {
            assert!(!i.p.is_null(), "an 8-bit matrix needs packed inputs");
            ck(sys::nemo_mul8(w, sc, y, rows, base, round as c_int, std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), 0, 0, 0, i.p, k, t, cur_stream()))
        }
    }
}
/// `product` of an 8-bit matrix with 3072 rows and `xwrite` of its results in one launch (NM106); `own`: as `tx`, in this card's memory. Up to 8 rows.
///
/// # Safety
/// As for `product` and `xwrite`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn product_xwrite(m: &Mat, i: In, own: *mut f32, h: *mut f32, tx: *mut f32, rx: *const f32, late: *mut c_int, mark: c_int, u: *const f32, keep: *const f32, wr: *const f32, next: &[Next], t: c_int, eps: f32,
                             gate: *const c_int, step: *const c_int, call: c_int) -> Result<()> {
    let Form::Eight(base) = m.form else { panic!("an 8-bit matrix") };
    assert!(m.rows == 3072 && !i.p.is_null());
    ck(sys::nemo_mulx(m.w.as_ptr(), m.sc.as_ptr(), base, i.p, m.k as c_int, t, h, own, tx, rx, late, mark, u, keep, wr, next.as_ptr(), next.len() as c_int, eps, gate, step, call, cur_stream()))
}
/// Two products of the same inputs, 8-bit ones in one launch.
///
/// # Safety
/// As for `product`.
pub unsafe fn products(a: (&Mat, *mut f32, bool), b: (&Mat, *mut f32, bool), i: In, t: c_int) -> Result<()> {
    if let (Form::Eight(u), Form::Eight(v)) = (a.0.form, b.0.form) {
        assert!(!i.p.is_null() && a.0.k == b.0.k);
        let r = |m: &Mat| (m.w.as_ptr(), m.sc.as_ptr(), m.rows as c_int);
        let ((w, sc, rows), (w2, sc2, rows2)) = (r(a.0), r(b.0));
        return ck(sys::nemo_mul8(w, sc, a.1, rows, u, a.2 as c_int, w2, sc2, b.1, rows2, v, b.2 as c_int, i.p, a.0.k as c_int, t, cur_stream()));
    }
    product(a.0, i, a.1, a.0.rows, t, a.2)?;
    product(b.0, i, b.1, b.0.rows, t, b.2)
}
/// `x` [t][k] packed, for whoever does not get it so from the kernel that makes it.
///
/// # Safety
/// As for `product`.
pub unsafe fn inputs(x: *const f32, p: *mut u32, k: usize, t: c_int) -> Result<()> {
    ck(sys::nemo_pack8(x, p, k as c_int, t, cur_stream()))
}
/// `product` of plain rows whatever the matrix; `tmp`: [`wide_words`]`(t)` words, this product's alone until it has run.
///
/// # Safety
/// As for `product`.
pub unsafe fn matvec(m: &Mat, x: *const f32, y: *mut f32, rows: usize, t: c_int, round: bool, tmp: *mut u32) -> Result<()> {
    if m.eight() {
        inputs(x, tmp, m.k, t)?;
    }
    product(m, In { x: x as *mut f32, p: tmp }, y, rows, t, round)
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
/// Largest size of an index key `select_tc` can take.
pub const SELECT_KEYS: f32 = 32.0;
pub const fn select_words(t: usize) -> usize {
    // tiles of two rows, 512 words each, and 4 words a row
    if t < 2 { 528 } else { t.next_power_of_two() * 264 }
}
/// The most positions `pick` can choose from.
pub const PICK_BOUND: usize = 262144;
/// Words of `tmp` that `pick` needs; `quick`: for the faster way without tensor cores (UR5K-66), a part of them by positions (usize::MAX: there is none).
pub fn pick_words(bound: usize, t: usize, quick: bool) -> usize {
    // SAFETY: only computes
    unsafe { sys::nemo_pick_words(bound as c_int, t as c_int, quick as c_int) }
}
/// Words of `more` for `select_tc`.
pub const fn list_words(t: usize) -> usize {
    t * (2 * 6144 + 3)
}
/// Words of `tmp` for `gdp_tc`: a group's matrices by head, and three rows of its inputs before every 64.
pub const fn gdp_tmp(t: usize, nh: usize) -> usize {
    nh * (t.div_ceil(8) * 1120 + t.div_ceil(64) * 3 * 704)
}
/// Tests only (kernels/ballast.cu): makes a card measure like a smaller one while a `Weight` is held. Needs CUDA_MODULE_LOADING=EAGER: loading a kernel waits for those that run.
/// So do freeing memory and copies without a stream, which must not happen meanwhile.
pub struct Ballast {
    /// the run that is to end; the one all of whose blocks run
    stop: super::PinnedHost<i32>,
    m: super::DeviceBuffer<u32>,
    stream: *mut c_void,
    sms: i32,
    cycles: i32,
    runs: std::sync::atomic::AtomicI32,
}
// SAFETY: the stream is only launched on, the buffers only read by the kernel
unsafe impl Send for Ballast {}
unsafe impl Sync for Ballast {}
/// Ends the kernel when dropped.
pub struct Weight<'a>(&'a Ballast, i32);
impl Ballast {
    /// For the current card, what WM_BALLAST=SMS:GBPS says to take away; 24:224 leaves an RTX 5000 of an RTX 6000.
    pub fn wanted() -> Result<Option<Ballast>> {
        let Ok(v) = std::env::var("WM_BALLAST") else { return Ok(None) };
        let (sms, gbps) = v.split_once(':').and_then(|(a, b)| Some((a.parse::<i32>().ok()?, b.parse::<f64>().ok()?))).expect("WM_BALLAST=SMS:GBPS");
        let mut stop = super::PinnedHost::new(2)?;
        stop.as_mut_slice().fill(0);
        let mut m = super::DeviceBuffer::new((64 << 20) / 4 + 1025)?;
        m.zero_async()?;
        super::stream_synchronize()?;
        // 16 bytes a thread each time; at about 1.8 GHz
        let cycles = (sms as f64 * 16384.0 / gbps * 1.8) as i32;
        Ok(Some(Ballast { stop, m, stream: super::stream_new()?, sms, cycles, runs: Default::default() }))
    }
    /// For at most `ms`, since much of what makes and ends graphs waits for every kernel. The card is the current one.
    pub fn hold(&self, ms: i64) -> Result<Weight<'_>> {
        let (mine, m, stop) = (self.runs.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1, self.m.as_ptr(), self.stop.as_slice().as_ptr());
        // SAFETY: `self` outlives the kernel: `Weight` ends it, `drop` waits
        ck(unsafe { sys::wm_ballast(stop, mine, m.cast(), 64 << 20, self.sms, self.cycles, ms * 1_800_000, m.add((64 << 20) / 4) as *mut c_void, m.add((64 << 20) / 4 + 1024) as *mut c_int, stop.add(1) as *mut c_int, self.stream) })?;
        Ok(Weight(self, mine))
    }
}
impl Weight<'_> {
    /// Until it has all its SMs. Work that starts sooner can keep it from getting them, and then whatever comes behind both waits (NM114).
    pub fn settle(&self) {
        let t0 = std::time::Instant::now();
        // SAFETY: the kernel writes it once per run
        while unsafe { self.0.stop.as_slice().as_ptr().add(1).read_volatile() } < self.1 {
            std::hint::spin_loop();
            assert!(t0.elapsed().as_secs() < 5, "the ballast does not get its SMs");
        }
    }
}
impl Drop for Weight<'_> {
    fn drop(&mut self) {
        // SAFETY: the kernel reads it as volatile and ends soon after
        unsafe { (self.0.stop.as_slice().as_ptr() as *mut i32).write_volatile(self.1) };
    }
}
impl Drop for Ballast {
    fn drop(&mut self) {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}
/// Whether the current card has tensor cores.
pub fn has_tc() -> bool {
    unsafe { sys::nemo_has_tc() != 0 }
}
/// Whether prompts can go through the current card in chunks: with tensor cores, or without them by ordinary products (kernels/soft.cuh, UR5K-49).
pub fn chunks() -> bool {
    unsafe { sys::nemo_chunks() != 0 }
}
/// Whether the current card multiplies without tensor cores (`WM_NEMO_SOFT=1`: any card). 8-bit matrices are then read as they are (kernels/soft8.cuh, UR5K-50).
pub fn soft() -> bool {
    unsafe { sys::nemo_soft() != 0 }
}
/// Which products of prompt chunks take inputs of 8 bits (`WM_NEMO_BYTES`, UR5K-64; without tensor cores only): 1 those with the main matrices, 2 the experts' first. `set`: a test's choice.
pub fn narrow(set: Option<i32>) -> i32 {
    unsafe { sys::nemo_narrow(set.unwrap_or(-1)) }
}
/// Words of a use's inner values in what `chunk_experts` works in: without tensor cores there is a head behind them (kernels/soft4.cuh).
pub fn inner_words() -> usize {
    if soft() { 1040 } else { 1024 }
}
/// Tests: which of two ways to take now (`WM_TRIAL=FILE`, nemo_chunk.cu); 0 in service.
pub fn trial() -> i32 {
    unsafe { sys::nemo_trial() }
}
/// A matrix unpacked for `mm` in borrowed device memory (`Mat::dense_words`).
#[derive(Clone, Copy)]
pub struct Dense {
    w: *const u32,
    /// of an 8-bit matrix that stays as it is, with the scales' base; else null
    sc: *const u8,
    base: u32,
    /// then where its products put their inputs (`fixed_words`)
    fix: *mut u32,
    rows: usize,
    pub k: usize,
    wex: i32,
}
/// Scratch for the inputs of a product of `t` rows of `k` with an 8-bit matrix on a card without tensor cores.
pub const fn fixed_words(k: usize, t: usize) -> usize {
    t.next_multiple_of(8) * (k / 2 + k / 32)
}
impl Mat {
    /// Words `unpack` needs.
    pub fn dense_words(&self) -> usize {
        if self.eight() && soft() { 0 } else { self.rows.next_multiple_of(16) * self.k / 2 }
    }
    /// Words `unpack_shared` needs.
    pub fn shared_words(&self) -> usize {
        if self.eight() && soft() { self.w.len() + self.sc.len().div_ceil(16) * 4 } else { self.dense_words() }
    }
    /// 8 bits a weight: products need packed inputs.
    pub fn eight(&self) -> bool {
        matches!(self.form, Form::Eight(_))
    }
    /// # Safety
    /// `to`: `dense_words()` words of this card, left alone while the result is in use. `fix`: null, or for 8-bit matrices without tensor cores `fixed_words` of the largest product, which
    /// matrices whose products follow each other on one stream may share, but not the two of one `mul16`.
    pub unsafe fn unpack(&self, to: *mut u32, fix: *mut u32) -> Result<Dense> {
        self.unpack_from(self.w.as_ptr(), self.sc.as_ptr(), to, fix)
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
    pub unsafe fn unpack_shared(&self, to: *mut u32, fix: *mut u32) -> Result<Dense> {
        let (w, sc) = self.host.get().expect("a shared matrix");
        if let (Form::Eight(base), true) = (self.form, soft()) {
            let (n, behind) = (self.w.len(), to.add(self.w.len()));
            assert!(n % 4 == 0 && sc.as_slice().len() % 16 == 0);
            fetch(to.cast(), w.as_slice().as_ptr().cast(), n, cur_stream())?;
            fetch(behind.cast(), sc.as_slice().as_ptr().cast(), sc.as_slice().len() / 4, cur_stream())?;
            return Ok(Dense { w: to, sc: behind.cast(), base, fix, rows: self.rows, k: self.k, wex: 0 });
        }
        self.unpack_from(w.as_slice().as_ptr(), sc.as_slice().as_ptr(), to, fix)
    }
    unsafe fn unpack_from(&self, w: *const u32, sc: *const u8, to: *mut u32, fix: *mut u32) -> Result<Dense> {
        let (rows, k) = (self.rows as c_int, self.k as c_int);
        let wex = match self.form {
            Form::Twelve(top) => {
                ck(sys::nemo_unpack(w, sc, to, rows, k, top as c_int, cur_stream()))?;
                top as i32 - 127 - 14
            }
            Form::Eight(base) if soft() => return Ok(Dense { w, sc, base, fix, rows: self.rows, k: self.k, wex: 0 }),
            Form::Eight(base) => {
                // the scales end at 2^(e + 1), 127 of the largest at 2^(e + 8), which becomes 2^15
                let wex = (base >> 23) as i32 + 31 - 127 - 7;
                ck(sys::nemo_unpack8(w, sc, to, rows, k, base, wex, cur_stream()))?;
                wex
            }
        };
        Ok(Dense { w: to, sc: std::ptr::null(), base: 0, fix: std::ptr::null_mut(), rows: self.rows, k: self.k, wex })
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
/// The inputs (`lat`) of the experts' uses `uses[0 .. n]` into page-locked host memory, 768 floats each, on stream `s`. `uses` is page-locked too.
/// # Safety
/// As for `fetch`.
pub unsafe fn hand(lat: *const u32, ex: *const i32, uses: *const i32, host: *mut f32, n: usize, s: *mut c_void) -> Result<()> {
    ck(sys::nemo_hand(lat, ex, uses, host, n as c_int, s))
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
    ck(sys::nemo_mm(m.fix, m.w, m.sc, m.base, xh, ex, y, ldy as c_int, m.rows as c_int, m.k as c_int, t as c_int, m.wex, round as c_int, cur_stream()))
}
/// Rows of 16-bit values in the order `mul` takes them, f16 with an exponent each (null: all times 64); made by `rows`, `turn` and `mul16`.
#[derive(Clone, Copy)]
pub struct Rows {
    pub x: *mut u32,
    pub ex: *mut i32,
}
/// A matrix, or both cards' halves of one, by its rows. The results have 16 bits in the order the next product takes: BF16 values (for `turn`), or with `square` what the
/// feed-forward layers make of them, as `Rows` without exponents. Halves in the same order on both cards give the same bits.
/// # Safety
/// As for `mul`; `y`: `t` rounded up to a multiple of 8 rows.
pub unsafe fn mul16(m: &[(Dense, Rows)], y: *mut u32, t: usize, square: bool) -> Result<()> {
    let (a, x) = m[0];
    let (b, z) = m.get(1).map_or((None, Rows { x: std::ptr::null_mut(), ex: std::ptr::null_mut() }), |m| (Some(m.0), m.1));
    debug_assert!(b.is_none_or(|b| (b.rows, b.k) == (a.rows, a.k)));
    let step = (a.k / 32) as c_int;
    ck(sys::nemo_mul16(a.fix, b.map_or(std::ptr::null_mut(), |b| b.fix), a.sc, a.base, b.map_or(std::ptr::null(), |b| b.sc), b.map_or(0, |b| b.base), a.w, x.x, x.ex, step, a.wex, b.map_or(std::ptr::null(), |b| b.w), z.x, z.ex, step, b.map_or(0, |b| b.wex), y, (a.rows / 32) as c_int, a.rows as c_int, a.k as c_int, t as c_int, square as c_int, cur_stream()))
}
/// What reads the streams next: its weights, its norm's, where its rows go.
#[derive(Clone, Copy)]
pub struct Look {
    pub read: *const f32,
    pub norm: *const f32,
    pub to: Rows,
}
/// The pass between two phases: the streams `h` take what the last one gave (`terms`: rows of BF16 values from `mul16` or `both`; keep, write: their weights), and leave the next readers' rows.
/// `terms` may lie where the rows go.
/// # Safety
/// As for `matvec`.
pub unsafe fn turn(h: *mut f32, terms: &[*const u32], keep: *const f32, write: *const f32, looks: &[Look], t: usize, eps: f32) -> Result<()> {
    let term = |i: usize| terms.get(i).copied().unwrap_or(std::ptr::null());
    let none = Look { read: std::ptr::null(), norm: std::ptr::null(), to: Rows { x: std::ptr::null_mut(), ex: std::ptr::null_mut() } };
    let look = |i: usize| looks.get(i).copied().unwrap_or(none);
    if terms.is_empty() && looks.is_empty() {
        return Ok(());
    }
    let (a, b) = (look(0), look(1));
    ck(sys::nemo_turn(h, term(0), term(1), keep, write, a.read, a.norm, a.to.x, a.to.ex, b.read, b.norm, b.to.x, b.to.ex, t as c_int, eps, cur_stream()))
}
/// BF16 of the sum of both cards' addends, the same bits on both.
/// # Safety
/// As for `matvec`.
pub unsafe fn add_rows(a: Rows, b: Rows, o: *mut u32, t: usize) -> Result<()> {
    ck(sys::nemo_both(a.x, a.ex, b.x, b.ex, o, t as c_int, cur_stream()))
}
/// Rows of 3072 values, normalised: f32, or BF16 values as `mul16` leaves them.
/// # Safety
/// As for `matvec`.
pub unsafe fn rms16(x: *const f32, packed: bool, norm: *const f32, to: Rows, t: usize, eps: f32) -> Result<()> {
    ck(sys::nemo_rms16(x, packed as c_int, norm, to.x, to.ex, t as c_int, eps, cur_stream()))
}
/// Layer norm of rows of 3072 values.
/// # Safety
/// As for `matvec`.
pub unsafe fn ln_rows(x: Rows, w: *const f32, b: *const f32, to: Rows, t: usize, eps: f32) -> Result<()> {
    ck(sys::nemo_ln_rows(x.x, x.ex, w, b, to.x, to.ex, t as c_int, eps, cur_stream()))
}

pub const LATENT: usize = 768;
pub const INTER: usize = 4096;
/// Bytes of a slot that holds `ff` of an expert's 4096 inner rows: 4-bit codes and their exponents (kernels/ex2.cuh), for both matrices.
pub const fn slot_bytes(ff: usize) -> usize {
    2 * (ff * (LATENT / 2 + 8) + LATENT)
}
/// Words of a record of 32 inner values; records of an expert.
pub const RECORD: usize = 20;
pub const RECORDS: usize = INTER / 32;
/// The tag of call `call` (< 64) in window `seq`.
pub const fn tag(seq: i32, call: usize) -> u16 {
    (seq as u32).wrapping_mul(64).wrapping_add(call as u32) as u16
}
/// Whether the first values of a record written under `tag` are there.
///
/// # Safety
/// As [`inner`].
#[inline(always)]
pub unsafe fn here(rec: *const u32, tag: u16) -> bool {
    rec.cast::<u16>().add(2).read_volatile() == tag
}
/// What kernels write to `late`, a word in page-locked host memory, when a slot they compute with holds no expert: its list of far blocks is longer than there is room for (UR5K-40).
pub const NO_EXPERT: i32 = 3;
/// The 32 inner values of a record that `experts` writes under `tag`, once they are there, and which are not zero; what was read is emptied. None: they did not come within seconds.
/// Records that are not read must be emptied (all words !0) before the cards write there again.
///
/// # Safety
/// `rec` holds [`RECORD`] words, 16-byte aligned; nothing else reads or, after its packets, writes them meanwhile.
pub unsafe fn inner(rec: *mut u32, tag: u16, out: &mut [f32]) -> Option<u32> {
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
    let all = v[0] as u32 | (v[1] as u32) << 16;
    let mut mask = all;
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
    Some(all)
}
/// What the cards read of an expert whose W1 and W2 are in these places of the pool (in units of half a slot; -1: not in VRAM).
pub const fn both(up: i32, down: i32) -> i32 {
    if up < 0 { -1 } else if down < 0 { up | !0xffff } else { up | down << 16 }
}
/// Expert and weight out of a word that `routes` wrote for the host, if it belongs to window `number`.
pub fn told(v: u64, number: i32) -> Option<(usize, f32)> {
    ((v >> 41) as u32 == number as u32 & 0x7f_ffff).then(|| ((v >> 32 & 511) as usize, f32::from_bits(v as u32)))
}
/// What `routes` writes behind the slots, for `experts`: the up to four jobs of an expert that run at once, a byte each, first of experts whose W2 is not in VRAM; then -1s.
pub fn groups(slot: &[i32]) -> Vec<i32> {
    let mut v: Vec<(usize, i32)> = (0..slot.len()).map(|i| {
        let same = |j: &usize| slot[*j] & 0xffff == slot[i] & 0xffff;
        if slot[i] & 0xffff == 0xffff || (0..i).filter(same).count() % 4 != 0 {
            return (2, -1);
        }
        ((slot[i] >= 0) as usize, (i..slot.len()).filter(same).take(4).enumerate().fold(!0u32, |v, (n, j)| v & !(255 << (8 * n)) | (j as u32) << (8 * n)) as i32)
    }).collect();
    v.sort_by_key(|v| v.0);
    v.iter().map(|v| v.1).collect()
}
/// The part of an expert with inner rows `r0 .. r0 + ff`, from ggml's MXFP4 rows (17-byte blocks: exponent, 16 code bytes) to the slot layout of `nemo_experts`.
pub fn pack_expert(w1: &[u8], w2: &[u8], r0: usize, ff: usize, out: &mut [u8]) {
    assert!(w1.len() == INTER * LATENT / 32 * 17 && w2.len() == w1.len() && out.len() == slot_bytes(ff) && r0 % 32 == 0 && ff % 32 == 0);
    let (o1, o2) = out.split_at_mut(slot_bytes(ff) / 2);
    assert!(ff <= 2048);
    let (row1, row2) = (LATENT / 32 * 17, INTER / 32 * 17);
    let (codes, info) = o1.split_at_mut(ff * LATENT / 2);
    info.fill(0);
    for (r, row) in w1[r0 * row1..(r0 + ff) * row1].chunks_exact(row1).enumerate() {
        let top = row.iter().step_by(17).copied().max().unwrap();
        let mut w = top as u64;
        for (g, b) in row.chunks_exact(17).enumerate() {
            codes[r * LATENT / 2 + 16 * g..][..16].copy_from_slice(&b[1..]);
            assert!(top - b[0] < 4, "row {r}: two bits do not hold {}", top - b[0]);
            w |= ((top - b[0]) as u64) << (8 + 2 * g);
        }
        info[8 * r..][..8].copy_from_slice(&w.to_le_bytes());
    }
    // W2 by columns
    let (codes, info) = o2.split_at_mut(ff * LATENT / 2);
    codes.fill(0);
    info.fill(0);
    let list = LATENT + 6 * ff;
    let (mut some, mut n) = (0u64, 0usize);
    for (r, row) in w2.chunks_exact(row2).enumerate() {
        let row = &row[r0 / 32 * 17..(r0 + ff) / 32 * 17];
        info[r] = row.iter().step_by(17).copied().max().unwrap();
        for (g, b) in row.chunks_exact(17).enumerate() {
            let d = info[r] - b[0];
            // two bytes a lane: rows 4 k .. 4 k + 3 of a tile of 32, then those 16 further on
            info[LATENT + g * 192 + r / 32 * 8 + r % 16 / 4 * 2 + r / 16 % 2] |= d.min(3) << (2 * (r % 4));
            if d > 3 {
                info[list + 16 + 4 * n..][..4].copy_from_slice(&(r as u32 | (g as u32) << 10 | (d as u32) << 16).to_le_bytes());
                (some, n) = (some | 1 << g, n + 1);
            }
            for j in 0..32 {
                let v = b[1 + j % 16] >> (4 * (j / 16)) & 15;
                codes[(g * 32 + j) * (LATENT / 2) + r / 32 * 16 + r % 16] |= v << (4 * (r % 32 / 16));
            }
        }
    }
    info[list..][..8].copy_from_slice(&some.to_le_bytes());
    info[list + 8..][..4].copy_from_slice(&(n as u32).to_le_bytes());
}

/// A product's input that `xwrite` makes: weights of the streams, norm, and where it goes, as for `read`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Next {
    pub w: *const f32,
    pub norm: *const f32,
    pub y: *mut f32,
    pub p: *mut u32,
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
    read = nemo_read(h: *const f32, w: *const f32, norm: *const f32, y: *mut f32, p: *mut u32, t: c_int, eps: f32);
    /// Adds `u` (and `v` unless null; their sum rounded to BF16 when `round`) to the streams, of which `keep` stays (null: all).
    write = nemo_write(h: *mut f32, u: *const f32, v: *const f32, keep: *const f32, wr: *const f32, t: c_int, round: c_int);
    /// y = a + b, rounded to BF16 when `round`.
    sum = nemo_sum(a: *const f32, b: *const f32, y: *mut f32, n: c_int, round: c_int);
    rms_row = nemo_rms_row(x: *const f32, at: *const i32, w: *const f32, y: *mut f32, n: c_int, eps: f32);
    rms = nemo_rms(x: *const f32, w: *const f32, y: *mut f32, p: *mut u32, n: c_int, t: c_int, eps: f32);
    /// Rows of `x` lie `ldx` apart.
    layer_norm = nemo_layer_norm(x: *const f32, ldx: c_int, w: *const f32, b: *const f32, y: *mut f32, p: *mut u32, n: c_int, t: c_int, eps: f32);
    relu2 = nemo_relu2(x: *mut f32, p: *mut u32, k: c_int, t: c_int);
    /// The experts' input for `chunk_experts`: h [t][384], ex [t], one [t].
    lat = nemo_lat(x: *const f32, h: *mut u32, ex: *mut i32, one: *mut f32, t: c_int);
    /// `n` items of up to 32 uses, behind them `n64` with the same uses by up to 64 (0: none; they pay from about 60 % full on, NM92); `uses`: row * 10 + place in its routing;
    /// `a`: the items' uses x ff / 2 words, uses[base] has its first row; out [t * 10][768]. `late`: see `NO_EXPERT`.
    chunk_experts = nemo_chunk_experts(pool: *const u8, items: *const Item, uses: *const i32, base: c_int, lat: *const u32, ex: *const i32, one: *const f32, a: *mut u32, out: *mut f32, ff: c_int, n: c_int, n64: c_int, late: *mut i32);
    /// The first half of `chunk_experts`, for uses whose W2 the host multiplies (NM95): a [use - base][2048], a card's half of the inner values as f16 times 64. Tensor cores only.
    chunk_inner = nemo_chunk_inner(pool: *const u8, items: *const Item, uses: *const i32, base: c_int, lat: *const u32, ex: *const i32, a: *mut u32, n: c_int);
    /// Outputs of uses that the host has computed: out [uses[i]][768] = v [i][768], `v` page-locked host memory; null: zero.
    place = nemo_place(out: *mut f32, uses: *const i32, v: *const f32, n: c_int);
    /// Copies half slots of `ff` inner rows inside the pool: `n` pairs (from, to) in page-locked host memory; no half may be in there twice.
    shift = nemo_move(pool: *mut u8, pairs: *const i32, n: c_int, ff: c_int);
    /// Each row's experts, weighted and summed, in f16: h [t][384], ex [t].
    mix = nemo_mix(out: *const f32, w: *const f32, h: *mut u32, ex: *mut i32, t: c_int);
    /// Two cards' `mix`, added and normalised, as rows for `mul` with k = 768.
    sums = nemo_sums(a: *const u32, ax: *const i32, b: *const u32, bx: *const i32, norm: *const f32, xh: *mut u32, ex: *mut i32, t: c_int, eps: f32);
    /// Convolution, recurrence and output norm for the card's `nh` heads. u, alpha, beta and gate are parts of the same rows of `ld` values. The banks hold the states
    /// after each row of the last window; this one starts from row `step[2]`'s. `o` is scratch when the result goes to `p`.
    /// `first` here and below: the output row of `o`, `y` and `p` that the first input row makes; with `p` at most 8 rows in all then.
    gdp = nemo_gdp(u: *mut f32, ld: c_int, conv: *const f32, cbank: *mut f32, alpha: *const f32, beta: *const f32, a: *const f32, dt: *const f32, sbank: *mut f32, step: *const i32,
                   gate: *const f32, norm: *const f32, o: *mut f32, p: *mut u32, nh: c_int, first: c_int, t: c_int, eps: f32);
    /// `n` words from page-locked host memory without the copy engine, whose queue may be full of experts.
    pull = nemo_pull(dst: *mut i32, host: *const i32, n: c_int);
    /// `gdp` for many rows: only the state after the last one is kept, as row 0 of the banks. aux [t][nh][12] is scratch, rows of `u` start at multiples of 16 bytes, `u` is overwritten.
    gdp_chunk = nemo_gdp_chunk(u: *mut f32, ld: c_int, conv: *const f32, cbank: *mut f32, alpha: *const f32, beta: *const f32, a: *const f32, dt: *const f32, sbank: *mut f32, step: *const i32,
                   gate: *const f32, norm: *const f32, aux: *mut f32, o: *mut f32, nh: c_int, t: c_int, eps: f32);
    /// The same on the tensor cores, eight tokens at a time (NM85): `u` has room for whole eights of rows, tmp: `gdp_tmp`.
    gdp_tc = nemo_gdp_tc(u: *mut f32, ld: c_int, conv: *const f32, cbank: *mut f32, alpha: *const f32, beta: *const f32, a: *const f32, dt: *const f32, sbank: *mut f32, step: *const i32,
                   gate: *const f32, norm: *const f32, tmp: *mut f32, o: *mut f32, nh: c_int, t: c_int, eps: f32);
    /// `t` rows of `width` values, `ld` apart, to `cache[*pos]..`
    put = nemo_put(x: *const f32, ld: c_int, cache: *mut u16, pos: *const i32, width: c_int, t: c_int);
    /// The rows' own keys, values and indexer keys (u: 256, 256 and 128 values, rows `ld` apart; the last normalised with `kw`, `kb`) into the caches at `*pos`; with `choose` != 0 also what
    /// the choice of the keys starts from: `x` [t][3072] normalised with `qw`, `qb` to `y` and `p` (see [`In`]), and the indexer's head weights hw [t][4] = iw x, `iw` [3072][4] in BF16.
    enter = nemo_enter(u: *const f32, ld: c_int, keys: *mut u16, vals: *mut u16, ik: *mut u16, kw: *const f32, kb: *const f32, x: *const f32, qw: *const f32, qb: *const f32, iw: *const u16, y: *mut f32,
                       p: *mut u32, hw: *mut f32, pos: *const i32, first: c_int, t: c_int, choose: c_int, eps: f32);
    /// Embeddings of `tok` from the host's BF16 table, each `copies` times.
    embed = nemo_embed(tok: *const i32, table: *const u16, y: *mut f32, copies: c_int, t: c_int);
    /// The drafter's residual: r (0 when `first`) + both cards' addends (+ `u` unless null). The exchange as in `gather`.
    xadd = nemo_xadd(r: *mut f32, part: *const f32, tx: *mut f32, rx: *const f32, late: *mut i32, marks: *const i32, u: *const f32, first: c_int, t: c_int, gate: *const i32, step: *const i32, call: c_int);
    /// What the stream has made so far may be used by an `xwrite` or `xadd` of another one that names the same gate, step and call as this.
    open = nemo_open(gate: *mut i32, step: *const i32, call: c_int);
    /// Each row's best token over the first `n` of both cards' `half` logits (tokens: see the kernel), to `tok` and, with its probability, to `out` and
    /// `prob` (host memory); either may be null. `list`: null, or for one row 16 bytes in host memory for each of the [`RUNS`] runs of this card's logits: its best one, the best of
    /// another thread, their places in 16 bits each, `*tag`.
    best = nemo_best(y: *const f32, n: c_int, tokens: *const i32, names: *const i32, extra: c_int, part: *mut f32, tx: *mut f32, rx: *mut f32, late: *mut i32, tok: *mut i32, out: *mut i32, prob: *mut f32, list: *mut f32, tag: *const i32, t: c_int);
    /// The same on the tensor cores, for keys below `SELECT_KEYS`: `score` t x (bound rounded up to 4), `tmp` `select_words(t)`; `more`: null, or `list_words(t)` for the choice from
    /// lists (NM79; the same keys).
    select_tc = nemo_select_tc(q: *const f32, w: *const f32, keys: *const u16, score: *mut f32, sel: *mut i32, pos: *const i32, bound: c_int, t: c_int, k: c_int, tmp: *mut u32, more: *mut u32);
    /// The same keys as from `select_tc`, for up to thousands of rows at once and without keeping scores (NM93): 2,048 of at most `PICK_BOUND` positions, `bound` > 2,048.
    /// `tmp`: at least `pick_words`, `words` of them; `most`: 0, or in tests a limit for the lists, which sends rows to the slow way.
    pick = nemo_pick(q: *const f32, w: *const f32, keys: *const u16, sel: *mut i32, pos: *const i32, bound: c_int, t: c_int, most: c_int, tmp: *mut u32, words: usize);
    select = nemo_select(q: *const f32, w: *const f32, keys: *const u16, score: *mut f32, stride: c_int, sel: *mut i32, pos: *const i32, bound: c_int, t: c_int, k: c_int);
    attn = nemo_attn(q: *const f32, keys: *const u16, vals: *const u16, sel: *const i32, a: *mut f32, stride: c_int, part: *mut f32, parts: c_int, o: *mut f32, p: *mut u32, nh: c_int, pos: *const i32, bound: c_int, first: c_int, t: c_int, k: c_int);
    /// The same on the tensor cores (NM78), for |keys| < 65504 / 2^`ke` and |values| < 65504 / 2^`ve`; `part`: [t][nh][parts][258], a part for every 128 keys of a row.
    attn_tc = nemo_attn_tc(q: *const f32, keys: *const u16, vals: *const u16, sel: *const i32, part: *mut f32, parts: c_int, o: *mut f32, p: *mut u32, nh: c_int, pos: *const i32, bound: c_int, first: c_int, t: c_int, k: c_int, ke: c_int, ve: c_int);
    /// Attention of a run of rows from position `pos` on, 8 heads each, over the keys they chose, on the tensor cores (NM89); limits as for `attn_tc`. `sel` [t][k]: a row's choice, for rows that see
    /// more than `k` positions (the others take all, theirs are not read). `o`, `oex`: rows of 2,048 values as `rows` leaves them. Working memory, t rounded up to 8: `list` [t][k], `nu` [t / 4].
    attn_run = nemo_attn_run(q: *const f32, keys: *const u16, vals: *const u16, sel: *const i32, list: *mut u32, nu: *mut i32, o: *mut u32, oex: *mut i32, pos: c_int, t: c_int, k: c_int, ke: c_int, ve: c_int);
    /// The same for all 16 heads of each row, on cards without tensor cores: `q` [t][16][256]; `o`, `oex`: the lower 8 heads of all rows, t rounded up to 8, then the upper ones.
    attn_rows = nemo_attn_rows(q: *const f32, keys: *const u16, vals: *const u16, sel: *const i32, o: *mut u32, oex: *mut i32, pos: c_int, t: c_int);
    route = nemo_route(logits: *const f32, bias: *const f32, ids: *mut i32, w: *mut f32, t: c_int);
    /// A window's routing (t <= 16) and what goes on from there (`Follow` in kernels/nemo.cu). `slot`: the routed experts' entries of the layer's `table`, then W1's jobs ([`groups`]);
    /// `step`: position, window's number. With `told` the host is, see [`told`]; `flag`: the window's number once the inputs `lat_h` of rows with an expert of its own are there.
    routes = nemo_routes(logits: *const f32, bias: *const f32, w: *mut f32, t: c_int, lat: *const f32, step: *const i32, table: *const i32, slot: *mut i32, told: *mut u64, lat_h: *mut f32,
                         flag: *mut i32);
    /// table[at[i]] = v[i]; `at` and `v` may change at once.
    patch = nemo_patch(table: *mut i32, at: *const i32, v: *const i32, n: c_int);
    /// Part of `experts` that may run on another stream, before it or beside it, but after `routes`: the inner values the host waits for.
    ahead = nemo_ahead(pool: *const u8, slot: *const i32, x: *const f32, a: *mut f32, ff: c_int, t: c_int, step: *const i32, host: *mut u32, card: c_int, call: c_int);
    /// Both cards' experts and the CPU's, normalised. `tx` / `rx`: the other card's and this card's exchange place, `PACKED` of the values' words (`kernels/xpack.cuh`). A place's
    /// `mark`s are 0 and 1 in turn, its memory starts with every bit set; with `marks` each row has its own, that bit of the word on the card.
    gather = nemo_gather(ye: *const f32, tx: *mut f32, rx: *const f32, late: *mut i32, mark: c_int, marks: *const i32, slot: *const i32, step: *const i32, ready: *const i32, miss: *const f32, norm: *const f32, y: *mut f32, p: *mut u32, t: c_int, eps: f32);
    /// The two cards' addends, summed, rounded and (plus `u` unless null) added to the streams; then what `read` would make of those for each of the `n` <= 2 of `next`.
    xwrite = nemo_xwrite(h: *mut f32, part: *const f32, tx: *mut f32, rx: *const f32, late: *mut i32, mark: c_int, u: *const f32, keep: *const f32, wr: *const f32, next: *const Next, n: c_int, t: c_int, eps: f32, gate: *const i32, step: *const i32, call: c_int);
    /// Ten experts a row (at most 16 rows) from the pool, `part`: [t][10][8][768]. `slot`: see `both`; negative: left out (its share is zero), and if its W1 is there the inner
    /// values go to `host` ([jobs][`RECORDS`][`RECORD`] page-locked words, see [`inner`]). Null: nothing of that. `late`: see `NO_EXPERT`.
    experts = nemo_experts(pool: *const u8, slot: *const i32, x: *const f32, a: *mut f32, part: *mut f32, ff: c_int, t: c_int, step: *const i32, host: *mut u32, card: c_int, call: c_int, late: *mut i32);
    /// What `experts` left in `part`, weighted and summed. With `tx` the sum also goes to the other card, and `gather` is called without.
    weigh = nemo_weigh(part: *const f32, slot: *const i32, w: *const f32, y: *mut f32, t: c_int, tx: *mut f32, mark: c_int, marks: *const i32);
}
