//! CUDA encoder: Q8_0 weights resident in one device arena, activations as int8 planes (x2 / int8)
//! or f32, all scratch sized once for `max_tokens` rows. Dropping it releases the device context.
use crate::model::{Mat, MatData, Model, Pooling};
use std::ffi::{c_void, CStr};
use std::os::raw::{c_char, c_int};

type Stream = *mut c_void;

#[link(name = "cudart")]
extern "C" {
    fn cudaSetDevice(d: c_int) -> c_int;
    fn cudaFree(p: *mut c_void) -> c_int;
    fn cudaMalloc(p: *mut *mut c_void, n: usize) -> c_int;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, n: usize, kind: c_int) -> c_int;
    fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, n: usize, kind: c_int, s: Stream) -> c_int;
    fn cudaStreamCreate(s: *mut Stream) -> c_int;
    fn cudaStreamCreateWithFlags(s: *mut Stream, flags: u32) -> c_int;
    fn cudaStreamDestroy(s: Stream) -> c_int;
    fn cudaStreamSynchronize(s: Stream) -> c_int;
    fn cudaDeviceReset() -> c_int;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    fn cudaDeviceSetLimit(limit: c_int, v: usize) -> c_int;
    fn cudaGetErrorString(e: c_int) -> *const c_char;
    fn cudaHostAlloc(p: *mut *mut c_void, n: usize, flags: u32) -> c_int;
    fn cudaFreeHost(p: *mut c_void) -> c_int;
}

extern "C" {
    fn emb_gemm_x2(x1: *const i8, x2: *const i8, xd: *const f32, wq: *const c_void, wd: *const c_void, bias: *const f32, y: *mut f32, y1: *mut i8, y2: *mut i8, yd: *mut f32, t: c_int, n: c_int, k: c_int, planes: c_int, act: c_int, wfmt: c_int, s: Stream) -> c_int;
    fn emb_gemm_f32(x: *const f32, wq: *const c_void, wd: *const c_void, wh: *const c_void, bias: *const f32, y: *mut f32, t: c_int, n: c_int, k: c_int, wtype: c_int, act: c_int, s: Stream) -> c_int;
    fn emb_ln(x: *mut f32, y: *const f32, g: *const f32, b: *const f32, t: c_int, h: c_int, eps: f32, q1: *mut i8, q2: *mut i8, qd: *mut f32, planes: c_int, s: Stream) -> c_int;
    fn emb_attention(qkv: *const f32, out: *mut f32, q1: *mut i8, q2: *mut i8, qd: *mut f32, planes: c_int, ss: *const c_int, sl: *const c_int, nseq: c_int, max_len: c_int, heads: c_int, d: c_int, h: c_int, s: Stream) -> c_int;
    fn emb_pool(x: *const f32, ss: *const c_int, sl: *const c_int, nseq: c_int, h: c_int, mode: c_int, normalize: c_int, out: *mut f32, s: Stream) -> c_int;
}

const H2D: c_int = 1;
const D2H: c_int = 2;
const LIMIT_STACK: c_int = 0;
const LIMIT_PRINTF: c_int = 1;
const LIMIT_HEAP: c_int = 2;

fn ck(e: c_int, what: &str) -> Result<(), String> {
    if e == 0 {
        Ok(())
    } else {
        let msg = unsafe { CStr::from_ptr(cudaGetErrorString(e)) }.to_string_lossy();
        Err(format!("{what}: CUDA error {e} ({msg})"))
    }
}

/// Activation precision of the GEMM inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    /// two int8 planes per 32-block (~16-bit), the engine's x2 (E091 / E107)
    X2,
    /// one int8 plane per 32-block (Q8_0 activations, as llama.cpp's CPU path)
    Int8,
    /// f32 activations, weights dequantised in the GEMM (exact reference)
    F32,
}

impl Act {
    pub fn parse(s: &str) -> Option<Act> {
        match s {
            "x2" => Some(Act::X2),
            "int8" => Some(Act::Int8),
            "f32" => Some(Act::F32),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Act::X2 => "x2",
            Act::Int8 => "int8",
            Act::F32 => "f32",
        }
    }
    fn planes(self) -> c_int {
        match self {
            Act::X2 => 2,
            _ => 1,
        }
    }
}

/// Device weight format of the matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    /// Q8_0 as stored in the GGUF (F16 files are requantised to Q8_0 for the int8 paths)
    Q8,
    /// 4-bit per weight + f16 scale per 32 (Q4_0 rounding), requantised at load: about half the VRAM
    /// of Q8_0; x2 / int8 activations only (opt-in)
    Q4,
}

impl Weights {
    pub fn parse(s: &str) -> Option<Weights> {
        match s {
            "q8" | "q8_0" => Some(Weights::Q8),
            "q4" | "q4_0" => Some(Weights::Q4),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Weights::Q8 => "q8",
            Weights::Q4 => "q4",
        }
    }
}

/// Q4_0-style 4-bit blocks from a matrix: per 32 values one f16 scale and 16 bytes, packed so that
/// the u16 at word w holds values 4w..4w+3 as nibbles (value + 8), low nibble first.
fn quant_q4(m: &Mat) -> (Vec<u8>, Vec<u16>) {
    let mut qs = Vec::with_capacity(m.rows * m.cols / 2);
    let mut ds = Vec::with_capacity(m.rows * m.cols / 32);
    let mut row = vec![0f32; m.cols];
    for r in 0..m.rows {
        m.row_f32(r, &mut row);
        for b in row.chunks_exact(32) {
            // ggml quantize_row_q4_0_ref: d = (signed value of largest magnitude) / -8
            let mx = b.iter().fold(0f32, |a, &v| if v.abs() > a.abs() { v } else { a });
            let d = mx / -8.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            ds.push(f32_to_f16(d));
            for w in 0..8 {
                let mut u = 0u16;
                for j in 0..4 {
                    let q = ((b[4 * w + j] * id + 8.5) as i32).clamp(0, 15) as u16;
                    u |= q << (4 * j);
                }
                qs.extend(u.to_le_bytes());
            }
        }
    }
    (qs, ds)
}

struct DMat {
    q: *mut c_void, // Q8_0 qs or F16 values
    d: *mut c_void, // Q8_0 f16 scales (null for F16)
    rows: usize,
    cols: usize,
    wtype: c_int,
    wfmt: c_int,
}

struct DLayer {
    qkv: DMat,
    qkv_b: *mut f32,
    o: DMat,
    o_b: *mut f32,
    ln1: (*mut f32, *mut f32),
    up: DMat,
    up_b: *mut f32,
    down: DMat,
    down_b: *mut f32,
    ln2: (*mut f32, *mut f32),
}

/// Plane buffers of one activation: q1, q2 [rows, k] int8 and scales [rows, k / 32].
#[derive(Clone, Copy)]
struct Planes {
    q1: *mut i8,
    q2: *mut i8,
    d: *mut f32,
}

pub struct Gpu {
    pub device: i32,
    pub act: Act,
    pub weights: Weights,
    pub max_tokens: usize,
    pub max_seqs: usize,
    /// bytes in the arena (weights + scratch)
    pub arena_bytes: usize,
    pub weight_bytes: usize,
    arena: *mut c_void,
    stream: Stream,
    layers: Vec<DLayer>,
    emb_ln: (*mut f32, *mut f32),
    // scratch
    x: *mut f32,
    big: *mut c_void, // qkv f32 [T, 3H]; f32 mode: also the FFN [T, F]; x2: FFN planes alias it
    pa: Planes,       // planes of x / attention output, [T, H]
    pf: Planes,       // planes of the FFN activation, [T, F] (aliases `big`)
    att: *mut f32,    // f32 mode only: attention output [T, H]
    tmp: *mut f32,
    seq: *mut c_int, // [2 * max_seqs]: starts then lengths
    out: *mut f32,   // [max_seqs, H]
    host_in: *mut f32, // pinned staging of the embedded rows
    hp: crate::model::Hparams,
    /// hosted inside another CUDA program (the engine): its context is shared, so no device limits are changed,
    /// nothing resets the device, and only our own allocations are freed
    shared: bool,
}

/// Frees what a failed load allocated (shared mode cannot reset the device).
struct Raw {
    arena: *mut c_void,
    stream: Stream,
    host: *mut c_void,
    live: bool,
}
impl Drop for Raw {
    fn drop(&mut self) {
        if self.live {
            unsafe {
                if !self.host.is_null() {
                    cudaFreeHost(self.host);
                }
                if !self.arena.is_null() {
                    cudaFree(self.arena);
                }
                if !self.stream.is_null() {
                    cudaStreamDestroy(self.stream);
                }
            }
        }
    }
}

unsafe impl Send for Gpu {}

struct Carve {
    off: usize,
}
impl Carve {
    fn take(&mut self, n: usize) -> usize {
        let o = self.off;
        self.off += n.div_ceil(256) * 256;
        o
    }
}

fn requant_q8(m: &Mat) -> (Vec<i8>, Vec<u16>) {
    // F16 -> Q8_0 for the int8 paths (same rounding as ggml's quantize_row_q8_0_ref)
    let mut qs = Vec::with_capacity(m.rows * m.cols);
    let mut ds = Vec::with_capacity(m.rows * m.cols / 32);
    let mut row = vec![0f32; m.cols];
    for r in 0..m.rows {
        m.row_f32(r, &mut row);
        for b in row.chunks_exact(32) {
            let amax = b.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            ds.push(f32_to_f16(d));
            qs.extend(b.iter().map(|&v| (v * id).round() as i8));
        }
    }
    (qs, ds)
}

pub fn f32_to_f16(f: f32) -> u16 {
    // round to nearest even; finite inputs of weight scale range only
    let b = f.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7f_ffff;
    if e <= 0 {
        if e < -10 {
            return s;
        }
        let m = m | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1 << (shift - 1);
        let r = m + half - 1 + ((m >> shift) & 1);
        return s | (r >> shift) as u16;
    }
    if e >= 31 {
        return s | 0x7c00;
    }
    let r = m + 0xfff + ((m >> 13) & 1);
    let (e, r) = if r & 0x80_0000 != 0 { (e + 1, 0) } else { (e, r) };
    if e >= 31 {
        return s | 0x7c00;
    }
    s | ((e as u16) << 10) | (r >> 13) as u16
}

impl Gpu {
    /// Free and total memory of `device`, creating its context (which itself costs memory).
    pub fn mem_info(device: i32) -> Result<(usize, usize), String> {
        unsafe {
            ck(cudaSetDevice(device), "cudaSetDevice")?;
            let (mut f, mut t) = (0usize, 0usize);
            ck(cudaMemGetInfo(&mut f, &mut t), "cudaMemGetInfo")?;
            Ok((f, t))
        }
    }

    /// Arena bytes for a model / mode / batch (weights + scratch).
    pub fn plan_bytes(m: &Model, act: Act, wf: Weights, max_tokens: usize, max_seqs: usize) -> usize {
        let mut c = Carve { off: 0 };
        Self::carve(m, act, wf, max_tokens, max_seqs, &mut c, &mut |_| {});
        c.off
    }

    fn carve(m: &Model, act: Act, wf: Weights, t: usize, ns: usize, c: &mut Carve, sink: &mut dyn FnMut(usize)) {
        let (h, f) = (m.hp.hidden, m.hp.ffn);
        let q8 = act != Act::F32;
        for l in &m.layers {
            for w in [&l.qkv, &l.o, &l.up, &l.down] {
                let n = w.rows * w.cols;
                if wf == Weights::Q4 {
                    sink(c.take(n / 2));
                    sink(c.take(n / 32 * 2));
                } else if q8 || w.kind() == 0 {
                    sink(c.take(n));
                    sink(c.take(n / 32 * 2));
                } else {
                    sink(c.take(n * 2));
                }
            }
            for v in [3 * h, h, h, h, f, h, h, h] {
                sink(c.take(4 * v));
            }
        }
        sink(c.take(4 * h));
        sink(c.take(4 * h));
        // scratch
        sink(c.take(4 * t * h)); // x
        let planes = if act == Act::X2 { 2 } else { 1 };
        let big = if act == Act::F32 { (3 * h).max(f) } else { 3 * h };
        sink(c.take((4 * t * big).max(t * (planes * f + f / 8)))); // big (qkv; FFN planes alias it)
        sink(c.take(t * h)); // pa.q1
        sink(c.take(if planes == 2 { t * h } else { 0 })); // pa.q2
        sink(c.take(4 * t * h / 32)); // pa.d
        sink(c.take(if act == Act::F32 { 4 * t * h } else { 0 })); // att
        sink(c.take(4 * t * h)); // tmp
        sink(c.take(4 * 2 * ns)); // seq
        sink(c.take(4 * ns * h)); // out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(m: &Model, device: i32, act: Act, wf: Weights, max_tokens: usize, max_seqs: usize, min_free: usize, shared: bool) -> Result<Gpu, String> {
        // standalone: any failure after the context exists resets the device, so a failed load holds no VRAM
        Self::new_inner(m, device, act, wf, max_tokens, max_seqs, min_free, shared).inspect_err(|_| unsafe {
            if !shared {
                cudaDeviceReset();
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(m: &Model, device: i32, act: Act, wf: Weights, max_tokens: usize, max_seqs: usize, min_free: usize, shared: bool) -> Result<Gpu, String> {
        if !matches!(m.hp.hidden, 384 | 512 | 768 | 1024) {
            return Err(format!("hidden size {} is not supported by the GPU kernels (384, 512, 768, 1024)", m.hp.hidden));
        }
        if wf == Weights::Q4 && act == Act::F32 {
            return Err("4-bit weights need x2 or int8 activations".into());
        }
        let hp = m.hp.clone();
        let (h, f) = (hp.hidden, hp.ffn);
        unsafe {
            ck(cudaSetDevice(device), "cudaSetDevice")?;
        }
        if !shared {
            unsafe {
            // trim the context's fixed reservations (the engine does the same, V6): no device printf or
            // malloc and no per-thread stack. Every kernel here has a 0-byte stack frame (ptxas -v); the
            // driver reserves stack x resident threads, so 1 KiB cost 72 MiB on a 72-SM card (E002 of embed).
            ck(cudaDeviceSetLimit(LIMIT_STACK, 0), "stack limit")?;
            ck(cudaDeviceSetLimit(LIMIT_PRINTF, 0), "printf limit")?;
            ck(cudaDeviceSetLimit(LIMIT_HEAP, 0), "heap limit")?;
            }
        }
        let bytes = Self::plan_bytes(m, act, wf, max_tokens, max_seqs);
        let (free, _) = Self::mem_info(device)?;
        if free < bytes + min_free {
            return Err(format!(
                "GPU {device}: {} MiB free, need {} MiB + {} MiB reserve",
                free >> 20,
                bytes.div_ceil(1 << 20),
                min_free >> 20
            ));
        }
        let mut arena = std::ptr::null_mut();
        let mut stream = std::ptr::null_mut();
        let mut host_in = std::ptr::null_mut();
        let mut raw = Raw { arena: std::ptr::null_mut(), stream: std::ptr::null_mut(), host: std::ptr::null_mut(), live: true };
        unsafe {
            ck(cudaMalloc(&mut arena, bytes), "cudaMalloc arena")?;
            raw.arena = arena;
            // shared: a non-blocking stream, so the host program's legacy-stream work never waits on ours
            ck(if shared { cudaStreamCreateWithFlags(&mut stream, 1) } else { cudaStreamCreate(&mut stream) }, "cudaStreamCreate")?;
            raw.stream = stream;
            ck(cudaHostAlloc(&mut host_in, 4 * max_tokens * h, 0), "cudaHostAlloc")?;
            raw.host = host_in;
        }
        let base = arena as usize;
        let mut offs = Vec::new();
        Self::carve(m, act, wf, max_tokens, max_seqs, &mut Carve { off: 0 }, &mut |o| offs.push(o));
        let mut it = offs.into_iter().map(|o| base + o);
        let mut nx = || it.next().unwrap() as *mut c_void;
        let up = |p: *mut c_void, src: *const c_void, n: usize| unsafe { ck(cudaMemcpy(p, src, n, H2D), "weight upload") };
        let q8 = act != Act::F32;
        let mut weight_bytes = 0usize;
        let dmat = |w: &Mat, nx: &mut dyn FnMut() -> *mut c_void, wb: &mut usize| -> Result<DMat, String> {
            let n = w.rows * w.cols;
            let mk = |q, d, wtype| DMat { q, d, rows: w.rows, cols: w.cols, wtype, wfmt: (wf == Weights::Q4) as c_int };
            if wf == Weights::Q4 {
                let (qs, d) = quant_q4(w);
                let (pq, pd) = (nx(), nx());
                up(pq, qs.as_ptr() as _, n / 2)?;
                up(pd, d.as_ptr() as _, n / 16)?;
                *wb += n / 2 + n / 16;
                return Ok(mk(pq, pd, 0));
            }
            match (&w.data, q8) {
                (MatData::Q8 { qs, d }, _) => {
                    let (pq, pd) = (nx(), nx());
                    up(pq, qs.as_ptr() as _, n)?;
                    up(pd, d.as_ptr() as _, n / 16)?;
                    *wb += n + n / 16;
                    Ok(mk(pq, pd, 0))
                }
                (MatData::F16(_), true) => {
                    let (qs, d) = requant_q8(w);
                    let (pq, pd) = (nx(), nx());
                    up(pq, qs.as_ptr() as _, n)?;
                    up(pd, d.as_ptr() as _, n / 16)?;
                    *wb += n + n / 16;
                    Ok(mk(pq, pd, 0))
                }
                (MatData::F16(hv), false) => {
                    let p = nx();
                    up(p, hv.as_ptr() as _, n * 2)?;
                    *wb += 2 * n;
                    Ok(mk(p, std::ptr::null_mut(), 1))
                }
            }
        };
        let vec = |v: &[f32], nx: &mut dyn FnMut() -> *mut c_void, wb: &mut usize| -> Result<*mut f32, String> {
            let p = nx();
            up(p, v.as_ptr() as _, 4 * v.len())?;
            *wb += 4 * v.len();
            Ok(p as *mut f32)
        };
        let mut layers = Vec::new();
        for l in &m.layers {
            let qkv = dmat(&l.qkv, &mut nx, &mut weight_bytes)?;
            let o = dmat(&l.o, &mut nx, &mut weight_bytes)?;
            let upm = dmat(&l.up, &mut nx, &mut weight_bytes)?;
            let down = dmat(&l.down, &mut nx, &mut weight_bytes)?;
            layers.push(DLayer {
                qkv,
                o,
                up: upm,
                down,
                qkv_b: vec(&l.qkv_b, &mut nx, &mut weight_bytes)?,
                o_b: vec(&l.o_b, &mut nx, &mut weight_bytes)?,
                ln1: (vec(&l.ln1_g, &mut nx, &mut weight_bytes)?, vec(&l.ln1_b, &mut nx, &mut weight_bytes)?),
                up_b: vec(&l.up_b, &mut nx, &mut weight_bytes)?,
                down_b: vec(&l.down_b, &mut nx, &mut weight_bytes)?,
                ln2: (vec(&l.ln2_g, &mut nx, &mut weight_bytes)?, vec(&l.ln2_b, &mut nx, &mut weight_bytes)?),
            });
        }
        let emb_ln = (vec(&m.emb_ln_g, &mut nx, &mut weight_bytes)?, vec(&m.emb_ln_b, &mut nx, &mut weight_bytes)?);
        let x = nx() as *mut f32;
        let big = nx();
        let pa = Planes { q1: nx() as _, q2: nx() as _, d: nx() as _ };
        let att = nx() as *mut f32;
        let tmp = nx() as *mut f32;
        let seq = nx() as *mut c_int;
        let out = nx() as *mut f32;
        // FFN planes live in `big` (the qkv buffer is dead by then)
        let pf = Planes {
            q1: big as *mut i8,
            q2: (big as usize + max_tokens * f) as *mut i8, // only written with two planes
            d: (big as usize + act.planes() as usize * max_tokens * f) as *mut f32,
        };
        raw.live = false;
        Ok(Gpu {
            shared,
            device,
            act,
            weights: wf,
            max_tokens,
            max_seqs,
            arena_bytes: bytes,
            weight_bytes,
            arena,
            stream,
            layers,
            emb_ln,
            x,
            big,
            pa,
            pf,
            att,
            tmp,
            seq,
            out,
            host_in: host_in as *mut f32,
            hp,
        })
    }

    /// Embed sequences (ids with [CLS]/[SEP]); total ids <= max_tokens, count <= max_seqs.
    pub fn embed(&mut self, m: &Model, seqs: &[Vec<u32>], normalize: bool) -> Result<Vec<Vec<f32>>, String> {
        let hp = &self.hp;
        let (h, eps) = (hp.hidden, hp.eps);
        let t: usize = seqs.iter().map(|s| s.len()).sum();
        let ns = seqs.len();
        if t > self.max_tokens || ns > self.max_seqs || seqs.iter().any(|s| s.is_empty() || s.len() > hp.ctx) {
            return Err(format!("batch of {ns} sequences / {t} tokens exceeds the plan"));
        }
        // host: word + position + type rows straight into pinned memory
        let hin = unsafe { std::slice::from_raw_parts_mut(self.host_in, t * h) };
        let mut meta = vec![0 as c_int; 2 * ns];
        let mut r = 0;
        for (i, s) in seqs.iter().enumerate() {
            m.embed_rows(s, &mut hin[r * h..(r + s.len()) * h]);
            meta[i] = r as c_int;
            meta[ns + i] = s.len() as c_int;
            r += s.len();
        }
        let max_len = seqs.iter().map(|s| s.len()).max().unwrap_or(0) as c_int;
        let (st, ti, hi) = (self.stream, t as c_int, h as c_int);
        let (ss, sl) = (self.seq, unsafe { self.seq.add(ns) });
        let planes = self.act.planes();
        let pa = self.pa;
        let pf = self.pf;
        let qkv = self.big as *mut f32;
        let mut outv = vec![0f32; ns * h];
        unsafe {
            ck(cudaMemcpyAsync(self.x as _, hin.as_ptr() as _, 4 * t * h, H2D, st), "upload rows")?;
            ck(cudaMemcpyAsync(self.seq as _, meta.as_ptr() as _, 4 * 2 * ns, H2D, st), "upload seqs")?;
            let x2 = self.act != Act::F32;
            let (lq1, lq2, lqd) = if x2 { (pa.q1, pa.q2, pa.d) } else { (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()) };
            ck(emb_ln(self.x, std::ptr::null(), self.emb_ln.0, self.emb_ln.1, ti, hi, eps, lq1, lq2, lqd, planes, st), "ln")?;
            for l in &self.layers {
                if x2 {
                    let g = |w: &DMat, xin: Planes, b: *const f32, y: *mut f32, yp: Option<Planes>, act: c_int| {
                        let (y1, y2, yd) = yp.map(|p| (p.q1, p.q2, p.d)).unwrap_or((std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()));
                        ck(emb_gemm_x2(xin.q1, xin.q2, xin.d, w.q, w.d, b, y, y1, y2, yd, ti, w.rows as c_int, w.cols as c_int, planes, act, w.wfmt, st), "gemm")
                    };
                    g(&l.qkv, pa, l.qkv_b, qkv, None, 0)?;
                    ck(emb_attention(qkv, std::ptr::null_mut(), pa.q1, pa.q2, pa.d, planes, ss, sl, ns as c_int, max_len, hp.heads as c_int, hp.head_dim() as c_int, hi, st), "attention")?;
                    g(&l.o, pa, l.o_b, self.tmp, None, 0)?;
                    ck(emb_ln(self.x, self.tmp, l.ln1.0, l.ln1.1, ti, hi, eps, pa.q1, pa.q2, pa.d, planes, st), "ln1")?;
                    g(&l.up, pa, l.up_b, std::ptr::null_mut(), Some(pf), 1)?;
                    g(&l.down, pf, l.down_b, self.tmp, None, 0)?;
                    ck(emb_ln(self.x, self.tmp, l.ln2.0, l.ln2.1, ti, hi, eps, pa.q1, pa.q2, pa.d, planes, st), "ln2")?;
                } else {
                    let g = |w: &DMat, xin: *const f32, b: *const f32, y: *mut f32, act: c_int| {
                        ck(emb_gemm_f32(xin, w.q, w.d, w.q, b, y, ti, w.rows as c_int, w.cols as c_int, w.wtype, act, st), "gemm")
                    };
                    let nul: *mut i8 = std::ptr::null_mut();
                    let nulf: *mut f32 = std::ptr::null_mut();
                    g(&l.qkv, self.x, l.qkv_b, qkv, 0)?;
                    ck(emb_attention(qkv, self.att, nul, nul, nulf, 1, ss, sl, ns as c_int, max_len, hp.heads as c_int, hp.head_dim() as c_int, hi, st), "attention")?;
                    g(&l.o, self.att, l.o_b, self.tmp, 0)?;
                    ck(emb_ln(self.x, self.tmp, l.ln1.0, l.ln1.1, ti, hi, eps, nul, nul, nulf, 1, st), "ln1")?;
                    g(&l.up, self.x, l.up_b, qkv, 1)?;
                    g(&l.down, qkv, l.down_b, self.tmp, 0)?;
                    ck(emb_ln(self.x, self.tmp, l.ln2.0, l.ln2.1, ti, hi, eps, nul, nul, nulf, 1, st), "ln2")?;
                }
            }
            let mode = if hp.pooling == Pooling::Cls { 0 } else { 1 };
            ck(emb_pool(self.x, ss, sl, ns as c_int, hi, mode, normalize as c_int, self.out, st), "pool")?;
            ck(cudaMemcpyAsync(outv.as_mut_ptr() as _, self.out as _, 4 * ns * h, D2H, st), "download")?;
            ck(cudaStreamSynchronize(st), "sync")?;
        }
        Ok(outv.chunks_exact(h).map(|c| c.to_vec()).collect())
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            cudaStreamSynchronize(self.stream);
            cudaFreeHost(self.host_in as _);
            cudaFree(self.arena);
            cudaStreamDestroy(self.stream);
            // standalone: destroy the primary context, so the process then holds no device memory at all
            if !self.shared {
                cudaDeviceReset();
            }
        }
    }
}
