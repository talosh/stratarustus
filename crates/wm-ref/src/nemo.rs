//! CPU reference forward pass of NemoChonk (`nemochonk`, Mistral 5 NemoChonk Nano 95B-A7B) on the GGUF, one token at a time.
//!
//! The oracle for the GPU path, as `lib.rs` is for Qwen4: written for clarity, checked layer by layer against upstream's engine
//! (`--dump-taps`). The mathematics follows upstream `engine/src/nemochonk/{nc_engine.cu,nc_kernels.cu}` at 64056e7d7 (MIT, THIRD_PARTY_NOTICES.md); activations
//! are rounded to BF16 where upstream (and the checkpoint's own code) stores them as BF16.
//!
//! 40 blocks over three residual streams (f32). A block reads a weighted sum of the streams, normalises it, and adds its result to each stream:
//! - mixer: GDP (32 blocks: gated linear recurrence, 24 heads, state 64 x 128 each, three Householder-like updates per token) or DSA (8 blocks: 16 query heads
//!   on one key / value head, no positions, over the 2048 best positions by a small indexer once there are more than that);
//! - feed-forward: none, dense, or MoE (28 blocks: 512 experts in a 768-wide latent space, 10 per token, plus a shared expert). The router and the experts read the
//!   streams as they are *before* the block's mixer, so experts can run beside the mixer.
use std::thread;
use wm_core::gguf::{GgufFile, TensorInfo};
use wm_cpu::dequant::{dequant_row, row_bytes, BF16, F32};

pub const DIM: usize = 3072;
pub const STREAMS: usize = 3;
pub const VOCAB: usize = 262144;
pub const HEADS: usize = 24;
pub const DK: usize = 128;
pub const DV: usize = 64;
pub const HH: usize = 3;
pub const LATENT: usize = 768;
pub const INTER: usize = 4096;
pub const EXPERTS: usize = 512;
pub const TOP: usize = 10;
pub const AHEADS: usize = 16;
pub const AD: usize = 256;
pub const IHEADS: usize = 4;
pub const ID: usize = 128;
pub const DSA_TOPK: usize = 2048;
const CONV: usize = HEADS * (DK + HH * DK + HH * DV);
const EPS: f32 = 1e-5;
const DSA_EPS: f32 = 1e-6;
const CLAMP: f32 = 16.0;
const ROUTED_SCALE: f32 = 3.16;
const MXFP4: u32 = 39;

type R<T> = Result<T, String>;

/// Round to BF16 (nearest, ties to even), kept as f32.
#[inline(always)]
pub fn bf(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
fn softplus(x: f32) -> f32 {
    if x > 0.0 { x + (-x).exp().ln_1p() } else { x.exp().ln_1p() }
}
/// Squared ReLU with a soft ceiling: (16 tanh(x / 16))^2 for x > 0. `inner`: round before squaring too (the experts).
pub fn relu2(x: f32, inner: bool) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let c = CLAMP * (x / CLAMP).tanh();
    let c = if inner { bf(c) } else { c };
    bf(c * c)
}

#[derive(Clone, Copy)]
struct Mat<'a> {
    data: &'a [u8],
    ty: u32,
    k: usize,
    rows: usize,
}
fn threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("WM_REF_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(12))
}
/// `f(first index, slice)` over `out` cut into one piece per thread.
fn par(out: &mut [f32], f: impl Fn(usize, &mut [f32]) + Sync) {
    let n = out.len().div_ceil(threads()).max(1);
    thread::scope(|s| {
        for (i, c) in out.chunks_mut(n).enumerate() {
            let f = &f;
            s.spawn(move || f(i * n, c));
        }
    });
}
/// Eight running sums keep the rounding error of long rows small.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for i in 0..8 {
            s[i] += x[i] * y[i];
        }
    }
    let tail: f32 = a.chunks_exact(8).remainder().iter().zip(b.chunks_exact(8).remainder()).map(|(x, y)| x * y).sum();
    s.iter().sum::<f32>() + tail
}
fn dot_bf16(w: &[u8], x: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    for (a, y) in w.chunks_exact(16).zip(x.chunks_exact(8)) {
        for i in 0..8 {
            s[i] += f32::from_bits((u16::from_le_bytes([a[2 * i], a[2 * i + 1]]) as u32) << 16) * y[i];
        }
    }
    let n = x.len() / 8 * 8;
    let tail: f32 = (n..x.len()).map(|i| f32::from_bits((u16::from_le_bytes([w[2 * i], w[2 * i + 1]]) as u32) << 16) * x[i]).sum();
    s.iter().sum::<f32>() + tail
}
/// ggml's MXFP4 block: an exponent byte, then 16 bytes whose low nibbles are weights 0..16 and high nibbles 16..32.
fn dot_mxfp4(w: &[u8], x: &[f32]) -> f32 {
    const V: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
    let mut sum = 0f32;
    for (b, y) in w.chunks_exact(17).zip(x.chunks_exact(32)) {
        let mut s = [0f32; 4];
        for j in 0..16 {
            s[j % 4] += V[(b[1 + j] & 15) as usize] * y[j] + V[(b[1 + j] >> 4) as usize] * y[16 + j];
        }
        sum += (s[0] + s[1] + s[2] + s[3]) * f32::from_bits((b[0] as u32) << 23);
    }
    sum
}
impl Mat<'_> {
    fn row_bytes(&self) -> usize {
        if self.ty == MXFP4 { self.k / 32 * 17 } else { row_bytes(self.ty, self.k) }
    }
    fn row_dot(&self, r: usize, x: &[f32], tmp: &mut Vec<f32>) -> f32 {
        let rb = self.row_bytes();
        let w = &self.data[r * rb..(r + 1) * rb];
        match self.ty {
            BF16 => dot_bf16(w, x),
            MXFP4 => dot_mxfp4(w, x),
            t => {
                tmp.resize(self.k, 0.0);
                dequant_row(t, w, tmp);
                dot(tmp, x)
            }
        }
    }
    /// w x, not rounded.
    fn mul(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.k);
        let mut out = vec![0f32; self.rows];
        par(&mut out, |r0, c| {
            let mut tmp = vec![];
            c.iter_mut().enumerate().for_each(|(i, o)| *o = self.row_dot(r0 + i, x, &mut tmp));
        });
        out
    }
    /// w x, rounded to BF16.
    fn mul_bf(&self, x: &[f32]) -> Vec<f32> {
        let mut v = self.mul(x);
        v.iter_mut().for_each(|v| *v = bf(*v));
        v
    }
    fn sub(&self, i: usize, rows: usize) -> Self {
        let n = rows * self.row_bytes();
        Mat { data: &self.data[i * n..(i + 1) * n], rows, ..*self }
    }
}
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x.len() as f64;
    let inv = (1.0 / (ms + eps as f64).sqrt()) as f32;
    x.iter().zip(w).map(|(v, w)| bf(v * inv * w)).collect()
}
pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
    let inv = (1.0 / (var + DSA_EPS as f64).sqrt()) as f32;
    x.iter().zip(w.iter().zip(b)).map(|(v, (w, b))| bf((v - mean as f32) * inv * w + b)).collect()
}

struct Conn {
    read: Vec<f32>,
    write: Vec<f32>,
    keep: Vec<f32>,
}
struct Gdp<'a> {
    q: Mat<'a>,
    k: Mat<'a>,
    v: Mat<'a>,
    gate: Mat<'a>,
    alpha: Mat<'a>,
    beta: Mat<'a>,
    out: Mat<'a>,
    conv: Vec<f32>,
    a: Vec<f32>,
    dt: Vec<f32>,
    norm: Vec<f32>,
}
struct Dsa<'a> {
    q: Mat<'a>,
    k: Mat<'a>,
    v: Mat<'a>,
    out: Mat<'a>,
    ik: Mat<'a>,
    iw: Mat<'a>,
    iq: Mat<'a>,
    kn: [Vec<f32>; 2],
    qn: [Vec<f32>; 2],
}
enum Mixer<'a> {
    Gdp(Box<Gdp<'a>>),
    Dsa(Box<Dsa<'a>>),
}
struct Moe<'a> {
    read: Vec<f32>,
    pre: Vec<f32>,
    gate: Mat<'a>,
    bias: Vec<f32>,
    down: Mat<'a>,
    norm: Vec<f32>,
    up: Mat<'a>,
    w1: Mat<'a>,
    w2: Mat<'a>,
}
struct Ffn<'a> {
    conn: Conn,
    norm: Vec<f32>,
    /// the dense layer, or the MoE's shared expert
    up: Mat<'a>,
    down: Mat<'a>,
    moe: Option<Moe<'a>>,
}
struct Block<'a> {
    conn: Conn,
    norm: Vec<f32>,
    mixer: Mixer<'a>,
    ffn: Option<Ffn<'a>>,
}
pub struct Nemo<'a> {
    emb: Mat<'a>,
    head: Mat<'a>,
    head_read: Vec<f32>,
    head_norm: Vec<f32>,
    blocks: Vec<Block<'a>>,
}

enum Cache {
    Gdp { conv: Vec<f32>, s: Vec<f32> },
    Dsa { k: Vec<f32>, v: Vec<f32>, ik: Vec<f32> },
}
/// Everything a conversation holds: per GDP block 24 x 64 x 128 f32 and three past convolution inputs; per DSA block 640 values a token.
pub struct State {
    cache: Vec<Cache>,
    pub pos: usize,
}
/// What one token did, for the comparison with other engines.
#[derive(Default)]
pub struct Taps {
    /// the three streams after each block
    pub streams: Vec<Vec<f32>>,
    pub hidden: Vec<f32>,
    /// per MoE block, the experts in router order with their weights
    pub routed: Vec<Vec<(usize, f32)>>,
}

struct Src<'a>(&'a [GgufFile]);
impl<'a> Src<'a> {
    fn find(&self, n: &str) -> Option<(&'a GgufFile, &'a TensorInfo)> {
        self.0.iter().find_map(|f| f.tensor(n).map(|t| (f, t)))
    }
    fn mat(&self, n: &str, k: usize, rows: usize) -> R<Mat<'a>> {
        let (f, t) = self.find(n).ok_or(format!("no tensor {n}"))?;
        if t.dims[0] as usize != k || t.n_elements() as usize != k * rows {
            return Err(format!("{n}: {:?}, expected {k} x {rows}", t.dims));
        }
        Ok(Mat { data: f.tensor_data(t), ty: t.type_id, k, rows })
    }
    fn vec(&self, n: &str, len: usize) -> R<Vec<f32>> {
        let m = self.mat(n, self.find(n).ok_or(format!("no tensor {n}"))?.1.dims[0] as usize, 0).or_else(|_| {
            let (f, t) = self.find(n).unwrap();
            Ok::<_, String>(Mat { data: f.tensor_data(t), ty: t.type_id, k: t.n_elements() as usize, rows: 1 })
        })?;
        if m.k != len || !matches!(m.ty, F32 | BF16) {
            return Err(format!("{n}: {} values of type {}, expected {len}", m.k, m.ty));
        }
        let mut v = vec![0f32; len];
        dequant_row(m.ty, m.data, &mut v);
        Ok(v)
    }
    /// A vector upstream holds as BF16.
    fn vec_bf(&self, n: &str, len: usize) -> R<Vec<f32>> {
        Ok(self.vec(n, len)?.into_iter().map(bf).collect())
    }
    fn conn(&self, b: usize, kind: &str) -> R<Conn> {
        let mix = self.vec(&format!("blk.{b}.hc_{kind}_mix.weight"), STREAMS * STREAMS)?;
        if (0..9).any(|i| i % 4 != 0 && mix[i] != 0.0) {
            return Err(format!("blk.{b}.hc_{kind}_mix: not diagonal"));
        }
        Ok(Conn { read: self.vec(&format!("blk.{b}.hc_{kind}_read.weight"), STREAMS)?, write: self.vec(&format!("blk.{b}.hc_{kind}_write.weight"), STREAMS)?, keep: vec![mix[0], mix[4], mix[8]] })
    }
}

/// The streams' weighted sum (rounded), normalised.
pub fn read(streams: &[f32], w: &[f32], norm: &[f32]) -> Vec<f32> {
    let x: Vec<f32> = (0..DIM).map(|i| bf(streams[i].mul_add(w[0], streams[DIM + i].mul_add(w[1], streams[2 * DIM + i] * w[2])))).collect();
    rms_norm(&x, norm, EPS)
}
fn write(streams: &mut [f32], c: &Conn, u: impl Fn(usize) -> f32) {
    for r in 0..STREAMS {
        for i in 0..DIM {
            let s = &mut streams[r * DIM + i];
            *s = s.mul_add(c.keep[r], c.write[r] * u(i));
        }
    }
}

impl<'a> Nemo<'a> {
    pub fn load(files: &'a [GgufFile]) -> R<Self> {
        let s = Src(files);
        if files.iter().find_map(|f| f.meta_str("general.architecture")) != Some("nemochonk") {
            return Err("not a nemochonk GGUF".into());
        }
        // upstream limits the recurrence's log decay from below when the file says so; this model's file does not, so it is not implemented
        if files.iter().any(|f| f.metadata.contains_key("nemochonk.ssm.decay_lower_bound")) {
            return Err("nemochonk.ssm.decay_lower_bound is not supported".into());
        }
        let mut blocks = vec![];
        for b in 0..40 {
            let n = |t: &str| format!("blk.{b}.{t}");
            let m = |t: &str, k, rows| s.mat(&n(&format!("{t}.weight")), k, rows);
            let mixer = if s.find(&n("ssm_a.weight")).is_some() {
                Mixer::Gdp(Box::new(Gdp {
                    q: m("attn_q", DIM, HEADS * DK)?,
                    k: m("attn_k", DIM, HEADS * HH * DK)?,
                    v: m("attn_v", DIM, HEADS * HH * DV)?,
                    gate: m("attn_gate", DIM, HEADS * DV)?,
                    alpha: m("ssm_alpha", DIM, HEADS)?,
                    beta: m("ssm_beta", DIM, HEADS * HH)?,
                    out: m("attn_output", HEADS * DV, DIM)?,
                    conv: s.vec_bf(&n("ssm_conv1d.weight"), 4 * CONV)?,
                    a: s.vec(&n("ssm_a.weight"), HEADS)?,
                    dt: s.vec(&n("ssm_dt.bias"), HEADS)?,
                    norm: s.vec_bf(&n("ssm_norm.weight"), HEADS * DV)?,
                }))
            } else {
                Mixer::Dsa(Box::new(Dsa {
                    q: m("attn_q", DIM, AHEADS * AD)?,
                    k: m("attn_k", DIM, AD)?,
                    v: m("attn_v", DIM, AD)?,
                    out: m("attn_output", AHEADS * AD, DIM)?,
                    ik: m("indexer.attn_k", DIM, ID)?,
                    iw: m("indexer.proj", DIM, IHEADS)?,
                    iq: m("indexer.attn_q_b", DIM, IHEADS * ID)?,
                    kn: [s.vec_bf(&n("indexer.k_norm.weight"), ID)?, s.vec_bf(&n("indexer.k_norm.bias"), ID)?],
                    qn: [s.vec_bf(&n("indexer.q_norm.weight"), DIM)?, s.vec_bf(&n("indexer.q_norm.bias"), DIM)?],
                }))
            };
            let moe = s.find(&n("ffn_gate_inp.weight")).is_some();
            let ffn = if moe || s.find(&n("ffn_up.weight")).is_some() {
                let (up, down, inter) = if moe { ("ffn_up_shexp", "ffn_down_shexp", INTER) } else { ("ffn_up", "ffn_down", 12288) };
                Some(Ffn {
                    conn: s.conn(b, "ffn")?,
                    norm: s.vec_bf(&n("ffn_norm.weight"), DIM)?,
                    up: m(up, DIM, inter)?,
                    down: m(down, inter, DIM)?,
                    moe: if moe {
                        Some(Moe {
                            read: s.vec(&n("hc_moe_read.weight"), STREAMS)?,
                            pre: s.vec_bf(&n("ffn_pre_exp_norm.weight"), DIM)?,
                            gate: m("ffn_gate_inp", DIM, EXPERTS)?,
                            bias: s.vec(&n("exp_probs_b.bias"), EXPERTS)?,
                            down: m("ffn_latent_down", DIM, LATENT)?,
                            norm: s.vec_bf(&n("ffn_routed_norm.weight"), LATENT)?,
                            up: m("ffn_latent_up", LATENT, DIM)?,
                            w1: m("ffn_up_exps", LATENT, INTER * EXPERTS)?,
                            w2: m("ffn_down_exps", INTER, LATENT * EXPERTS)?,
                        })
                    } else {
                        None
                    },
                })
            } else {
                None
            };
            blocks.push(Block { conn: s.conn(b, "attn")?, norm: s.vec_bf(&n("attn_norm.weight"), DIM)?, mixer, ffn });
        }
        Ok(Nemo { emb: s.mat("token_embd.weight", DIM, VOCAB)?, head: s.mat("output.weight", DIM, VOCAB)?, head_read: s.vec("hc_head_read.weight", STREAMS)?, head_norm: s.vec_bf("output_norm.weight", DIM)?, blocks })
    }
    /// One letter per block: `G`DP or `D`SA, then `e`xperts, `d`ense or `-`.
    pub fn layout(&self) -> String {
        self.blocks.iter().map(|b| format!("{}{} ", if matches!(b.mixer, Mixer::Gdp(_)) { 'G' } else { 'D' }, b.ffn.as_ref().map_or('-', |f| if f.moe.is_some() { 'e' } else { 'd' }))).collect()
    }
    pub fn new_state(&self) -> State {
        let c = |b: &Block| match b.mixer {
            Mixer::Gdp(_) => Cache::Gdp { conv: vec![0.0; 3 * CONV], s: vec![0.0; HEADS * DV * DK] },
            Mixer::Dsa(_) => Cache::Dsa { k: vec![], v: vec![], ik: vec![] },
        };
        State { cache: self.blocks.iter().map(c).collect(), pos: 0 }
    }
    /// Feed one token; its logits when `head`.
    pub fn forward(&self, st: &mut State, token: u32, head: bool, mut taps: Option<&mut Taps>) -> Vec<f32> {
        let mut e = vec![0f32; DIM];
        let rb = self.emb.row_bytes();
        dequant_row(self.emb.ty, &self.emb.data[token as usize * rb..][..rb], &mut e);
        let mut streams: Vec<f32> = (0..STREAMS).flat_map(|_| e.iter().map(|&v| bf(v))).collect();
        for (b, c) in self.blocks.iter().zip(&mut st.cache) {
            let routed = b.ffn.as_ref().and_then(|f| f.moe.as_ref()).map(|m| m.forward(&streams, taps.as_deref_mut()));
            let x = read(&streams, &b.conn.read, &b.norm);
            let y = match (&b.mixer, c) {
                (Mixer::Gdp(g), Cache::Gdp { conv, s }) => g.forward(&x, conv, s),
                (Mixer::Dsa(d), Cache::Dsa { k, v, ik }) => d.forward(&x, k, v, ik),
                _ => unreachable!(),
            };
            write(&mut streams, &b.conn, |i| y[i]);
            if let Some(f) = &b.ffn {
                let mut h = f.up.mul_bf(&read(&streams, &f.conn.read, &f.norm));
                h.iter_mut().for_each(|v| *v = relu2(*v, false));
                let y = f.down.mul_bf(&h);
                match &routed {
                    Some(r) => write(&mut streams, &f.conn, |i| r[i] + y[i]),
                    None => write(&mut streams, &f.conn, |i| y[i]),
                }
            }
            if let Some(t) = taps.as_deref_mut() {
                t.streams.push(streams.clone());
            }
        }
        st.pos += 1;
        let h = read(&streams, &self.head_read, &self.head_norm);
        let l = if head { self.head.mul(&h) } else { vec![] };
        if let Some(t) = taps {
            t.hidden = h;
        }
        l
    }
}

impl Gdp<'_> {
    fn forward(&self, x: &[f32], conv: &mut [f32], s: &mut [f32]) -> Vec<f32> {
        let mut u = self.q.mul_bf(x);
        u.extend(self.k.mul_bf(x));
        u.extend(self.v.mul_bf(x));
        let (gate, alpha, beta) = (self.gate.mul_bf(x), self.alpha.mul_bf(x), self.beta.mul_bf(x));
        self.out.mul_bf(&gdp_core(&GdpConst { conv: &self.conv, a: &self.a, dt: &self.dt, norm: &self.norm }, u, &gate, &alpha, &beta, conv, s))
    }
}
/// The recurrence's constants: convolution [channel][4], per head the (negative) decay rate and its offset, output norm [head][64].
pub struct GdpConst<'a> {
    pub conv: &'a [f32],
    pub a: &'a [f32],
    pub dt: &'a [f32],
    pub norm: &'a [f32],
}
/// The GDP mixer between its projections. u: q [24][128], k [3][24][128], v [3][24][64]; conv: per channel the last three inputs, oldest first; s [24][64][128].
pub fn gdp_core(c: &GdpConst, mut u: Vec<f32>, gate: &[f32], alpha: &[f32], beta: &[f32], conv: &mut [f32], s: &mut [f32]) -> Vec<f32> {
        for (i, u) in u.iter_mut().enumerate() {
            let (w, p) = (&c.conv[4 * i..4 * i + 4], &mut conv[3 * i..3 * i + 3]);
            let y = p[0].mul_add(w[0], p[1].mul_add(w[1], p[2].mul_add(w[2], *u * w[3])));
            (p[0], p[1], p[2]) = (p[1], p[2], *u);
            *u = bf(silu(y));
        }
        let (q, kv) = u.split_at(HEADS * DK);
        let (k, v) = kv.split_at(HEADS * HH * DK);
        let mut o = vec![0f32; HEADS * DV];
        let unit = |v: &[f32]| 1.0 / (dot(v, v) + 1e-6).sqrt();
        thread::scope(|sc| {
            for (h, (s, o)) in s.chunks_mut(DV * DK).zip(o.chunks_mut(DV)).enumerate() {
                sc.spawn(move || {
                    // decay, then three updates that move the state's answer to key k towards v, then the answer to q
                    let keep = (c.a[h] * softplus(alpha[h] + c.dt[h])).exp();
                    s.iter_mut().for_each(|v| *v *= keep);
                    for j in 0..HH {
                        let at = j * HEADS + h;
                        let k = &k[at * DK..][..DK];
                        let n = unit(k);
                        let k: Vec<f32> = k.iter().map(|v| v * n).collect();
                        let b = sigmoid(beta[at]);
                        for (r, row) in s.chunks_mut(DK).enumerate() {
                            let d = (v[at * DV + r] - dot(row, &k)) * b;
                            row.iter_mut().zip(&k).for_each(|(s, k)| *s = d.mul_add(*k, *s));
                        }
                    }
                    let q = &q[h * DK..][..DK];
                    let n = unit(q) / (DK as f32).sqrt();
                    let q: Vec<f32> = q.iter().map(|v| v * n).collect();
                    s.chunks(DK).zip(o).for_each(|(row, o)| *o = bf(dot(row, &q)));
                });
            }
        });
        (0..HEADS)
            .flat_map(|h| {
                let g: Vec<f32> = (0..DV).map(|i| o[h * DV + i] * silu(gate[h * DV + i])).collect();
                rms_norm(&g, &c.norm[h * DV..][..DV], EPS)
            })
            .collect()
}

impl Dsa<'_> {
    fn forward(&self, x: &[f32], kc: &mut Vec<f32>, vc: &mut Vec<f32>, ikc: &mut Vec<f32>) -> Vec<f32> {
        let q = self.q.mul_bf(x);
        kc.extend(self.k.mul_bf(x));
        vc.extend(self.v.mul_bf(x));
        ikc.extend(layer_norm(&self.ik.mul_bf(x), &self.kn[0], &self.kn[1]));
        let seen = if kc.len() / AD > DSA_TOPK { select(&self.iq.mul_bf(&layer_norm(x, &self.qn[0], &self.qn[1])), &self.iw.mul_bf(x), ikc) } else { (0..kc.len() / AD).collect() };
        self.out.mul_bf(&attend(&q, kc, vc, &seen))
    }
}
/// The indexer: the `DSA_TOPK` positions with the largest sum_h w[h] max(0, q[h] . key), ascending; ties go to the earlier one.
pub fn select(iq: &[f32], iw: &[f32], ikc: &[f32]) -> Vec<usize> {
    let n = ikc.len() / ID;
    let w: Vec<f32> = iw.iter().map(|v| v / ((ID * IHEADS) as f32).sqrt()).collect();
            let mut score = vec![0f32; n];
            par(&mut score, |p0, c| {
                for (i, o) in c.iter_mut().enumerate() {
                    let key = &ikc[(p0 + i) * ID..][..ID];
                    *o = (0..IHEADS).fold(0.0, |s, h| s + w[h] * dot(&iq[h * ID..][..ID], key).max(0.0));
                }
            });
            let mut seen: Vec<usize> = (0..n).collect();
            seen.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
            seen.truncate(DSA_TOPK);
            seen.sort_unstable();
    seen
}
/// Softmax attention of the 16 query heads over the positions `seen` of the one key / value head.
pub fn attend(q: &[f32], kc: &[f32], vc: &[f32], seen: &[usize]) -> Vec<f32> {
        let mut o = vec![0f32; AHEADS * AD];
        thread::scope(|sc| {
            for (q, o) in q.chunks(AD).zip(o.chunks_mut(AD)) {
                sc.spawn(move || {
                    let a: Vec<f32> = seen.iter().map(|&p| dot(q, &kc[p * AD..][..AD]) / (AD as f32).sqrt()).collect();
                    let top = a.iter().fold(f32::MIN, |m, v| m.max(*v));
                    let mut sum = 0f64;
                    let mut acc = [0f64; AD];
                    for (a, &p) in a.iter().zip(seen) {
                        let e = ((a - top) as f64).exp();
                        sum += e;
                        acc.iter_mut().zip(&vc[p * AD..][..AD]).for_each(|(o, v)| *o += e * *v as f64);
                    }
                    o.iter_mut().zip(acc).for_each(|(o, a)| *o = bf((a / sum) as f32));
                });
            }
        });
        o
}

impl Moe<'_> {
    fn forward(&self, streams: &[f32], taps: Option<&mut Taps>) -> Vec<f32> {
        let x = read(streams, &self.read, &self.pre);
        let picks = route(&self.gate.mul(&x), &self.bias);
        let lat = self.down.mul_bf(&x);
        let mut y = vec![0f32; LATENT];
        for &(e, w) in &picks {
            let mut h = self.w1.sub(e, INTER).mul(&lat);
            h.iter_mut().for_each(|v| *v = relu2(*v, true));
            y.iter_mut().zip(self.w2.sub(e, LATENT).mul(&h)).for_each(|(y, v)| *y += v * w);
        }
        if let Some(t) = taps {
            t.routed.push(picks);
        }
        self.up.mul_bf(&rms_norm(&y, &self.norm, EPS))
    }
}

/// The ten experts with the largest sigmoid(logit) + bias (ties: the lower id) and their weights: sigmoid, scaled to a sum of 3.16.
pub fn route(logits: &[f32], bias: &[f32]) -> Vec<(usize, f32)> {
    let p: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
    let mut order: Vec<usize> = (0..EXPERTS).collect();
    order.sort_by(|&a, &b| (p[b] + bias[b]).total_cmp(&(p[a] + bias[a])).then(a.cmp(&b)));
    order.truncate(TOP);
    let sum: f32 = order.iter().map(|&e| p[e]).sum();
    order.into_iter().map(|e| (e, p[e] * (ROUTED_SCALE / sum))).collect()
}
/// One expert (ggml MXFP4 rows): W2 relu2(W1 x), not yet weighted.
pub fn expert(w1: &[u8], w2: &[u8], x: &[f32]) -> Vec<f32> {
    let mut h = Mat { data: w1, ty: MXFP4, k: LATENT, rows: INTER }.mul(x);
    h.iter_mut().for_each(|v| *v = relu2(*v, true));
    Mat { data: w2, ty: MXFP4, k: INTER, rows: LATENT }.mul(&h)
}
/// w x for a BF16 matrix, not rounded.
pub fn matvec_bf16(w: &[u8], x: &[f32], rows: usize) -> Vec<f32> {
    Mat { data: w, ty: BF16, k: x.len(), rows }.mul(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(bf(1.0), 1.0);
        assert_eq!(bf(f32::from_bits(0x3f80_8000)).to_bits(), 0x3f80_0000); // a tie goes to the even mantissa
        assert_eq!(bf(f32::from_bits(0x3f81_8000)).to_bits(), 0x3f82_0000);
        assert_eq!(bf(f32::from_bits(0xbf80_8001)).to_bits(), 0xbf81_0000);
    }
    #[test]
    fn mxfp4_block() {
        // exponent 128 = 2^1; weight 0 = 1.5 (code 3), weight 16 = -6 (code 15), the rest 0
        let mut b = [0u8; 17];
        (b[0], b[1]) = (128, 0xf3);
        let mut x = [0f32; 32];
        (x[0], x[16]) = (1.0, 10.0);
        assert_eq!(dot_mxfp4(&b, &x), 2.0 * (1.5 - 60.0));
    }
    #[test]
    fn activation_has_a_ceiling() {
        assert_eq!(relu2(-1.0, false), 0.0);
        assert!((relu2(0.5, false) - 0.25).abs() < 1e-3);
        assert_eq!(relu2(1e4, false), 256.0);
    }
}
