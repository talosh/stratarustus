//! wm-ref: a plain CPU reference forward pass of Qwen4 (`qwen4exp`) on the GGUF, one token at a time.
//!
//! Purpose (docs/M3_PLAN.md): check our reading of the model (docs/QWEN4_MATH.md) end to end against the reference
//! engine's oracle dumps before any GPU orchestration. Then it is the L1 reference for every engine path. It is
//! written for clarity, not speed: f32 activations, f64 dot products, weights dequantised row by row (scalar
//! `wm_cpu::dequant`), row-parallel matvecs on std threads.
//!
//! QSA attention with the indexer (A3, `indexer_select`): dense while a query sees ≤ 2048 + 3 tokens (the indexer then
//! selects every visible token, QWEN4_MATH.md), sparse over the indexer's 512 groups + tail beyond. Text positions only
//! (M-RoPE reduces to plain partial RoPE).
use std::thread;
use wm_core::gguf::{GgufFile, Value};
use wm_cpu::dequant::{dequant_row, row_bytes};

pub mod mtp;

pub const D: usize = 2048;
pub const HC: usize = 4;
pub const H: usize = HC * D;
const EPS: f32 = 1e-6;

// ---------------------------------------------------------------------------------------------------------------
// tensors and matvec

/// A 2D view [rows][k] of a GGUF tensor (or one expert of a 3D one).
#[derive(Clone, Copy)]
pub struct Mat<'a> {
    pub data: &'a [u8],
    pub ty: u32,
    pub k: usize,
    pub rows: usize,
}

impl<'a> Mat<'a> {
    fn row(&self, r: usize) -> &'a [u8] {
        let rb = row_bytes(self.ty, self.k);
        &self.data[r * rb..(r + 1) * rb]
    }
    /// Expert e of a 3D tensor [k, rows, n_exp] stored as `self` with rows = rows * n_exp.
    fn expert(&self, e: usize, rows: usize) -> Mat<'a> {
        let rb = row_bytes(self.ty, self.k);
        Mat { data: &self.data[e * rows * rb..(e + 1) * rows * rb], ty: self.ty, k: self.k, rows }
    }
    /// Row r dequantised.
    pub fn row_f32(&self, r: usize) -> Vec<f32> {
        let mut v = vec![0f32; self.k];
        dequant_row(self.ty, self.row(r), &mut v);
        v
    }
}

fn threads() -> usize {
    std::env::var("WM_REF_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| thread::available_parallelism().map(|n| n.get()).unwrap_or(4))
}

/// Accuracy study (`WM_REF_QACT`, comma list of op classes or `all`; off by default): before a matvec on quantised
/// weights, round x as the engines' DP4A paths do (int8 per 32-element block, d = amax / 127, round to nearest), to
/// separate activation quantisation from other differences. Classes: gr gdn attn exp shexp ple head.
fn qact_on(class: &str) -> bool {
    static V: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let v = V.get_or_init(|| std::env::var("WM_REF_QACT").unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(String::from).collect());
    v.iter().any(|c| c == "all" || c == class)
}
fn qmode() -> u8 {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("WM_REF_QMODE").as_deref() {
        Ok("bf16") => 1,
        Ok("f16") => 2,
        Ok("x2a") => 3,
        Ok("x2f") => 4,
        Ok("x2s") => 5,
        _ => 0,
    })
}
pub fn matvec_c(w: &Mat, x: &[f32], class: &str) -> Vec<f32> {
    // WM_REF_QMODE: int8 (default; the DP4A rounding), bf16 / f16 (round each activation to that type: the
    // sensitivity curve), any weight type
    let mode = qmode();
    if (mode == 1 || mode == 2) && qact_on(class) {
        // round to nearest even on the mantissa: bf16 keeps 7 bits, f16 10 (mantissa only, f16's range not emulated)
        let drop = if mode == 1 { 16 } else { 13 };
        let q: Vec<f32> = x
            .iter()
            .map(|&v| {
                let b = v.to_bits();
                let r = ((b >> drop) & 1) + (1u32 << (drop - 1)) - 1;
                f32::from_bits(b.wrapping_add(r) & !((1u32 << drop) - 1))
            })
            .collect();
        return matvec(w, &q);
    }
    if w.ty != wm_cpu::dequant::F32 && w.ty != wm_cpu::dequant::BF16 && w.ty != wm_cpu::dequant::F16 && qact_on(class) && x.len() % 32 == 0 && mode >= 3 {
        // PP-3d: two int8 planes as the engines' x2 (adaptive plane-2 scale, E091) or x2f (fixed d1 / 256, clamped)
        if mode == 5 {
            return matvec(w, &x2s_round(x));
        }
        let (qa, qf) = (x2_round(x, false), x2_round(x, true));
        if std::env::var("WM_REF_QSTAT").as_deref() == Ok("1") {
            qstat(class, x, &qa, &qf);
        }
        return matvec(w, if mode == 3 { &qa } else { &qf });
    }
    if w.ty != wm_cpu::dequant::F32 && w.ty != wm_cpu::dequant::BF16 && w.ty != wm_cpu::dequant::F16 && qact_on(class) && x.len() % 32 == 0 {
        let mut q = x.to_vec();
        for b in q.chunks_mut(32) {
            let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            b.iter_mut().for_each(|v| *v = (*v * id).round() * d);
        }
        return matvec(w, &q);
    }
    matvec(w, x)
}

/// PP-3d: x rounded to two int8 planes per 32-block, as the GPU quantisers do (f32 arithmetic, round half to even).
pub fn x2_round(x: &[f32], fixed: bool) -> Vec<f32> {
    let mut out = x.to_vec();
    for b in out.chunks_mut(32) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut r = [0f32; 32];
        let mut q1 = [0f32; 32];
        for j in 0..32 {
            q1[j] = (b[j] * id).round_ties_even();
            r[j] = b[j] - q1[j] * d;
        }
        let (d2, i2) = if fixed {
            (d * (1.0 / 256.0), id * 256.0)
        } else {
            let am = r.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d2 = am / 127.0;
            (d2, if d2 != 0.0 { 1.0 / d2 } else { 0.0 })
        };
        for j in 0..32 {
            let mut q2 = (r[j] * i2).round_ties_even();
            if fixed {
                q2 = q2.clamp(-128.0, 127.0);
            }
            b[j] = q1[j] * d + q2 * d2;
        }
    }
    out
}
/// PP-3d `x2s`: plane-2 scale d1 / 2^(8 + s), s in 0..7 the largest shift whose levels stay within +-127 (power-of-two
/// adaptive: integer combine (s1 << (8 + s)) + s2 still possible; at most 2x coarser than the adaptive scale).
pub fn x2s_round(x: &[f32]) -> Vec<f32> {
    let mut out = x.to_vec();
    for b in out.chunks_mut(32) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut r = [0f32; 32];
        let mut q1 = [0f32; 32];
        for j in 0..32 {
            q1[j] = (b[j] * id).round_ties_even();
            r[j] = b[j] - q1[j] * d;
        }
        let ar = r.iter().fold(0f32, |m, v| m.max(v.abs()));
        let mut sh = 0;
        while sh < 7 && (ar * id * (1u32 << (9 + sh)) as f32).round_ties_even() <= 127.0 {
            sh += 1;
        }
        let f = (1u32 << (8 + sh)) as f32;
        let (d2, i2) = (d / f, id * f);
        for j in 0..32 {
            let q2 = (r[j] * i2).round_ties_even().clamp(-128.0, 127.0);
            b[j] = q1[j] * d + q2 * d2;
        }
    }
    out
}
/// PP-3d (`WM_REF_QSTAT=1`): per op class, the error energy of adaptive vs fixed x2 on the same activations, relative
/// to the signal, and the share of blocks whose residual range is far below half a step (2 amax_r / d1 < 1/4, < 1/16).
fn qstat(class: &str, x: &[f32], qa: &[f32], qf: &[f32]) {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static S: std::sync::OnceLock<Mutex<HashMap<String, [f64; 7]>>> = std::sync::OnceLock::new();
    let m = S.get_or_init(|| Mutex::new(HashMap::new()));
    let (mut ea, mut ef, mut sx, mut nb, mut lo4, mut lo16) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    for ((b, a), f) in x.chunks(32).zip(qa.chunks(32)).zip(qf.chunks(32)) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let ar = b.iter().fold(0f32, |m, &v| m.max((v - (v * id).round_ties_even() * d).abs()));
        nb += 1.0;
        if d > 0.0 {
            let ratio = 2.0 * ar / d;
            lo4 += (ratio < 0.25) as u8 as f64;
            lo16 += (ratio < 1.0 / 16.0) as u8 as f64;
        }
        for j in 0..32 {
            sx += (b[j] as f64).powi(2);
            ea += ((a[j] - b[j]) as f64).powi(2);
            ef += ((f[j] - b[j]) as f64).powi(2);
        }
    }
    let mut g = m.lock().unwrap();
    let e = g.entry(class.to_string()).or_insert([0.0; 7]);
    for (k, v) in [ea, ef, sx, nb, lo4, lo16, 1.0].iter().enumerate() {
        e[k] += v;
    }
    if (e[6] as u64).is_power_of_two() || e[6] as u64 % 4096 == 0 {
        eprintln!(
            "[qstat] {class:6} calls {:7} rel err adaptive {:.3e} fixed {:.3e} (fixed/adaptive {:.2}x) blocks {:.0} residual<1/4 step {:.2}% <1/16 {:.3}%",
            e[6], (e[0] / e[2]).sqrt(), (e[1] / e[2]).sqrt(), (e[1] / e[0]).sqrt(), e[3], 100.0 * e[4] / e[3], 100.0 * e[5] / e[3]
        );
    }
}

/// y = W x, f64 accumulation per row.
pub fn matvec(w: &Mat, x: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), w.k);
    let mut y = vec![0f32; w.rows];
    let work = w.rows * w.k;
    let nt = if work < (1 << 20) { 1 } else { threads().min(w.rows) };
    let chunk = w.rows.div_ceil(nt);
    thread::scope(|s| {
        for (ci, out) in y.chunks_mut(chunk).enumerate() {
            s.spawn(move || {
                let mut buf = vec![0f32; w.k];
                for (i, o) in out.iter_mut().enumerate() {
                    dequant_row(w.ty, w.row(ci * chunk + i), &mut buf);
                    *o = buf.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32;
                }
            });
        }
    });
    y
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}
fn silu(v: f32) -> f32 {
    v * sigmoid(v)
}
fn softplus(v: f32) -> f32 {
    if v > 20.0 { v } else { v.exp().ln_1p() }
}

/// RMS-normalise `x` in groups of `g`, times gamma (GGUF norms store gamma = 1 + w, QWEN4_MATH.md).
fn rms_grouped(x: &[f32], gamma: &[f32], g: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (gi, (xs, os)) in x.chunks(g).zip(out.chunks_mut(g)).enumerate() {
        let ms = xs.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / g as f64;
        let r = (1.0 / (ms + EPS as f64).sqrt()) as f32;
        for i in 0..g {
            os[i] = xs[i] * r * gamma[(gi * g + i) % gamma.len()];
        }
    }
    out
}

fn l2norm(x: &mut [f32]) {
    let s = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>();
    let r = (1.0 / (s + 1e-6).sqrt()) as f32;
    x.iter_mut().for_each(|v| *v *= r);
}

// ---------------------------------------------------------------------------------------------------------------
// weights

pub struct GatedResidual<'a> {
    pub norm: Vec<f32>,
    pub down: Mat<'a>,
    pub up: Mat<'a>,
    pub inject: Option<Mat<'a>>,
}

enum Mixer<'a> {
    Gdn {
        qkv: Mat<'a>,
        z: Mat<'a>,
        beta: Mat<'a>,
        alpha: Mat<'a>,
        conv: Vec<f32>, // [8192][4]
        a: Vec<f32>,    // -exp(A_log), [32]
        dt_bias: Vec<f32>,
        norm: Vec<f32>, // [128], plain w * x̂ (not folded)
        out: Mat<'a>,
    },
    Attn {
        q: Mat<'a>, // 16 heads x [q 256 | gate 256]
        k: Mat<'a>,
        v: Mat<'a>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        out: Mat<'a>,
        idx: Indexer<'a>,
    },
}

/// QSA indexer weights of one attention layer (GGUF `blk.N.indexer.*`; HF `self_attn.indexer`).
pub struct Indexer<'a> {
    pub q: Mat<'a>, // [4 heads x 128] rows (HF index_qk_proj, q part)
    pub k: Mat<'a>, // [128] rows (k part)
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

struct Ple<'a> {
    key: Mat<'a>,
    value: Mat<'a>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>, // [8192][4], dilation = ngram_size
    table: Mat<'a>, // per_layer_token_embd: [n_rows][128] Q8_0
    /// P022: heads (bits of the mask) whose rows are read from another file's copy of the table
    alt: Option<(Mat<'a>, u64)>,
    multipliers: Vec<i64>,
    head_sizes: Vec<i64>,
    head_offsets: Vec<i64>,
    heads_per_ngram: usize,
    ngram: usize,
    eos: i64,
}

struct Layer<'a> {
    attn_hc: GatedResidual<'a>,
    ffn_hc: GatedResidual<'a>,
    mixer: Mixer<'a>,
    router: Mat<'a>,
    gate_exps: Mat<'a>,
    up_exps: Mat<'a>,
    down_exps: Mat<'a>,
    shexp_gate_inp: Vec<f32>,
    shexp_gate: Mat<'a>,
    shexp_up: Mat<'a>,
    shexp_down: Mat<'a>,
    ple: Option<Ple<'a>>,
}

pub struct Model<'a> {
    layers: Vec<Layer<'a>>,
    embd: Mat<'a>,
    out_hc: GatedResidual<'a>,
    head: Mat<'a>,
    n_expert: usize,
    n_used: usize,
    ff: usize,
    rope_dims: usize,
    rope_base: f32,
    pub n_vocab: usize,
}

fn find<'a>(files: &'a [GgufFile], name: &str) -> Result<(&'a GgufFile, &'a wm_core::gguf::TensorInfo), String> {
    files
        .iter()
        .find_map(|f| f.tensor(name).map(|t| (f, t)))
        .ok_or_else(|| format!("missing tensor {name}"))
}
fn mat<'a>(files: &'a [GgufFile], name: &str) -> Result<Mat<'a>, String> {
    let (f, t) = find(files, name)?;
    let k = t.dims[0] as usize;
    let rows = t.dims[1..].iter().product::<u64>() as usize;
    Ok(Mat { data: f.tensor_data(t), ty: t.type_id, k, rows })
}
fn vecf<'a>(files: &'a [GgufFile], name: &str) -> Result<Vec<f32>, String> {
    let m = mat(files, name)?;
    let n = m.k * m.rows;
    let mut v = vec![0f32; n];
    dequant_row(m.ty, m.data, &mut v);
    Ok(v)
}
fn meta<'a>(files: &'a [GgufFile], k: &str) -> Result<&'a Value, String> {
    files.iter().find_map(|f| f.metadata.get(k)).ok_or_else(|| format!("missing metadata {k}"))
}
fn meta_u(files: &[GgufFile], k: &str) -> Result<usize, String> {
    meta(files, k)?.as_u64().map(|v| v as usize).ok_or_else(|| format!("{k}: not an integer"))
}
fn meta_ints(files: &[GgufFile], k: &str) -> Result<Vec<i64>, String> {
    match meta(files, k)? {
        Value::Array(a) => a.iter().map(|v| v.as_u64().map(|x| x as i64).ok_or_else(|| format!("{k}: not ints"))).collect(),
        _ => Err(format!("{k}: not an array")),
    }
}

fn gr<'a>(files: &'a [GgufFile], p: &str, inject: bool) -> Result<GatedResidual<'a>, String> {
    Ok(GatedResidual {
        norm: vecf(files, &format!("{p}_norm.weight"))?,
        down: mat(files, &format!("{p}_down.weight"))?,
        up: mat(files, &format!("{p}_up.weight"))?,
        inject: if inject { Some(mat(files, &format!("{p}_inject.weight"))?) } else { None },
    })
}

impl<'a> Model<'a> {
    /// `files`: the trunk GGUF plus the PLE shard (any order).
    pub fn load(files: &'a [GgufFile]) -> Result<Self, String> {
        let n_layer = meta_u(files, "qwen4exp.block_count")?;
        let recurrent = match meta(files, "qwen4exp.attention.recurrent_layers")? {
            Value::Array(a) => a.iter().map(|v| matches!(v, Value::Bool(true))).collect::<Vec<_>>(),
            _ => return Err("recurrent_layers".into()),
        };
        let ple_layers = meta_ints(files, "qwen4exp.ple.layers")?;
        let mut layers = vec![];
        for l in 0..n_layer {
            let b = |s: &str| format!("blk.{l}.{s}");
            let mixer = if recurrent[l] {
                Mixer::Gdn {
                    qkv: mat(files, &b("attn_qkv.weight"))?,
                    z: mat(files, &b("attn_gate.weight"))?,
                    beta: mat(files, &b("ssm_beta.weight"))?,
                    alpha: mat(files, &b("ssm_alpha.weight"))?,
                    conv: vecf(files, &b("ssm_conv1d.weight"))?,
                    a: vecf(files, &b("ssm_a"))?,
                    dt_bias: vecf(files, &b("ssm_dt.bias"))?,
                    norm: vecf(files, &b("ssm_norm.weight"))?,
                    out: mat(files, &b("ssm_out.weight"))?,
                }
            } else {
                Mixer::Attn {
                    q: mat(files, &b("attn_q.weight"))?,
                    k: mat(files, &b("attn_k.weight"))?,
                    v: mat(files, &b("attn_v.weight"))?,
                    q_norm: vecf(files, &b("attn_q_norm.weight"))?,
                    k_norm: vecf(files, &b("attn_k_norm.weight"))?,
                    out: mat(files, &b("attn_output.weight"))?,
                    idx: Indexer {
                        q: mat(files, &b("indexer.q_proj.weight"))?,
                        k: mat(files, &b("indexer.k_proj.weight"))?,
                        q_norm: vecf(files, &b("indexer.q_norm.weight"))?,
                        k_norm: vecf(files, &b("indexer.k_norm.weight"))?,
                    },
                }
            };
            let ple = if ple_layers.contains(&(l as i64)) {
                Some(Ple {
                    key: mat(files, &b("ple_key.weight"))?,
                    value: mat(files, &b("ple_value.weight"))?,
                    norm_key: vecf(files, &b("ple_norm_key.weight"))?,
                    norm_query: vecf(files, &b("ple_norm_query.weight"))?,
                    norm_conv: vecf(files, &b("ple_norm_conv.weight"))?,
                    conv: vecf(files, &b("ple_conv1d.weight"))?,
                    table: mat(files, "per_layer_token_embd.weight")?,
                    alt: ple_alt(&mat(files, "per_layer_token_embd.weight")?)?,
                    multipliers: meta_ints(files, "qwen4exp.ple.layer_multipliers")?,
                    head_sizes: meta_ints(files, "qwen4exp.ple.head_vocab_sizes")?,
                    head_offsets: meta_ints(files, "qwen4exp.ple.head_offsets")?,
                    heads_per_ngram: meta_u(files, "qwen4exp.ple.heads_per_ngram")?,
                    ngram: meta_u(files, "qwen4exp.ple.ngram_size")?,
                    eos: meta_u(files, "qwen4exp.ple.eos_token_id")? as i64,
                })
            } else {
                None
            };
            layers.push(Layer {
                attn_hc: gr(files, &b("hc_attn"), true)?,
                ffn_hc: gr(files, &b("hc_ffn"), true)?,
                mixer,
                router: mat(files, &b("ffn_gate_inp.weight"))?,
                gate_exps: mat(files, &b("ffn_gate_exps.weight"))?,
                up_exps: mat(files, &b("ffn_up_exps.weight"))?,
                down_exps: mat(files, &b("ffn_down_exps.weight"))?,
                shexp_gate_inp: vecf(files, &b("ffn_gate_inp_shexp.weight"))?,
                shexp_gate: mat(files, &b("ffn_gate_shexp.weight"))?,
                shexp_up: mat(files, &b("ffn_up_shexp.weight"))?,
                shexp_down: mat(files, &b("ffn_down_shexp.weight"))?,
                ple,
            });
        }
        let head = mat(files, "output.weight")?;
        Ok(Model {
            layers,
            embd: mat(files, "token_embd.weight")?,
            out_hc: gr(files, "output_hc", false)?,
            n_vocab: head.rows,
            head,
            n_expert: meta_u(files, "qwen4exp.expert_count")?,
            n_used: meta_u(files, "qwen4exp.expert_used_count")?,
            ff: meta_u(files, "qwen4exp.expert_feed_forward_length")?,
            rope_dims: meta_u(files, "qwen4exp.rope.dimension_count")?,
            rope_base: match meta(files, "qwen4exp.rope.freq_base")? {
                Value::F32(v) => *v,
                v => v.as_f64().ok_or("rope.freq_base")? as f32,
            },
        })
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }
    pub fn has_ple(&self, layer: usize) -> bool {
        self.layers[layer].ple.is_some()
    }
    pub fn n_expert(&self) -> usize {
        self.n_expert
    }
    pub fn n_used(&self) -> usize {
        self.n_used
    }
    pub fn embedding(&self, token: u32) -> Vec<f32> {
        self.embd.row_f32(token as usize)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// state

enum MixState {
    Gdn(GdnState),
    Attn(KvCache),
}

pub struct State {
    mix: Vec<MixState>,
    tokens: Vec<i64>,
    ple_conv: Vec<Vec<f32>>, // last (kernel - 1) * dilation inputs of the PLE conv
    pub pos: usize,
}
impl State {
    /// The tokens pushed so far (position order).
    pub fn tokens(&self) -> &[i64] {
        &self.tokens
    }
}

impl State {
    /// Record the current token (for the PLE n-gram history) without running the forward.
    pub fn push_token(&mut self, token: u32) {
        self.tokens.push(token as i64);
    }
    /// Forget tokens after the first n (verify-window rollback, E057).
    pub fn truncate_tokens(&mut self, n: usize) {
        self.tokens.truncate(n);
    }
    pub fn n_tokens(&self) -> usize {
        self.tokens.len()
    }
    pub fn new(m: &Model) -> Self {
        State {
            mix: m
                .layers
                .iter()
                .map(|l| match l.mixer {
                    Mixer::Gdn { .. } => MixState::Gdn(GdnState::new()),
                    Mixer::Attn { .. } => MixState::Attn(KvCache::default()),
                })
                .collect(),
            tokens: vec![],
            ple_conv: vec![],
            pos: 0,
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// blocks

/// GatedResidual (QWEN4_MATH.md): (x [D], inj [HC] if the block has an inject projection).
pub fn gated_residual(g: &GatedResidual, h: &[f32]) -> (Vec<f32>, Option<Vec<f32>>) {
    let n = rms_grouped(h, &g.norm, D);
    let t: Vec<f32> = matvec_c(&g.down, &n, "gr").iter().map(|&v| silu(v / HC as f32)).collect();
    let gate: Vec<f32> = matvec_c(&g.up, &t, "gr").iter().map(|&v| sigmoid(v)).collect();
    let mut x = vec![0f32; D];
    for d in 0..D {
        let mut acc = 0f64;
        for s in 0..HC {
            acc += gate[s * D + d] as f64 * n[s * D + d] as f64;
        }
        x[d] = (acc / HC as f64) as f32;
    }
    let inj = g.inject.as_ref().map(|w| matvec_c(w, &n, "gr").iter().map(|&v| 2.0 * sigmoid(v / HC as f32)).collect());
    (x, inj)
}

/// GDN state of one layer: the last 3 qkv inputs of the conv and the delta-rule state [32 v heads][128 k][128 v].
pub struct GdnState {
    pub conv: Vec<Vec<f32>>,
    pub s: Vec<f32>,
}
impl GdnState {
    pub fn new() -> Self {
        GdnState { conv: vec![vec![0f32; H]; 3], s: vec![0f32; 32 * 128 * 128] }
    }
}
impl Default for GdnState {
    fn default() -> Self {
        Self::new()
    }
}

/// The GDN step between the input projections and the output projection (QWEN4_MATH.md): conv + SiLU, q/k l2norm,
/// gated delta rule, gated RMSNorm. `raw` = W_qkv x [8192], `zv` [4096], `bv`, `av` [32]. Returns o [4096].
#[allow(clippy::too_many_arguments)]
pub fn gdn_core(conv: &[f32], a: &[f32], dt_bias: &[f32], norm: &[f32], raw: &[f32], zv: &[f32], bv: &[f32], av: &[f32], st: &mut GdnState) -> Vec<f32> {
    let (nk, nv, dk, dv) = (16usize, 32usize, 128usize, 128usize);
    let cs = &mut st.conv;
    let s = &mut st.s;
    // causal depthwise conv, kernel 4: window [cs[0], cs[1], cs[2], raw], tap j weights x[t - 3 + j]
    let mut c = vec![0f32; H];
    for ch in 0..H {
        let w = &conv[ch * 4..ch * 4 + 4];
        let v = w[0] * cs[0][ch] + w[1] * cs[1][ch] + w[2] * cs[2][ch] + w[3] * raw[ch];
        c[ch] = silu(v);
    }
    cs.remove(0);
    cs.push(raw.to_vec());
    let (qs, rest) = c.split_at_mut(nk * dk);
    let (ks, vs) = rest.split_at_mut(nk * dk);
    let qscale = 1.0 / (dk as f32).sqrt();
    for hq in 0..nk {
        l2norm(&mut qs[hq * dk..(hq + 1) * dk]);
        qs[hq * dk..(hq + 1) * dk].iter_mut().for_each(|v| *v *= qscale);
        l2norm(&mut ks[hq * dk..(hq + 1) * dk]);
    }
    let mut o = vec![0f32; nv * dv];
    for j in 0..nv {
        let kh = j % nk; // V heads are tiled on the GGUF (QWEN4_MATH.md GDN head mapping)
        let (q, k, v) = (&qs[kh * dk..(kh + 1) * dk], &ks[kh * dk..(kh + 1) * dk], &vs[j * dv..(j + 1) * dv]);
        let b = sigmoid(bv[j]);
        let g = a[j] * softplus(av[j] + dt_bias[j]);
        let decay = g.exp();
        let sj = &mut s[j * dk * dv..(j + 1) * dk * dv];
        sj.iter_mut().for_each(|e| *e *= decay);
        let mut kv = vec![0f64; dv];
        for kk in 0..dk {
            for vv in 0..dv {
                kv[vv] += sj[kk * dv + vv] as f64 * k[kk] as f64;
            }
        }
        let delta: Vec<f32> = (0..dv).map(|vv| (v[vv] - kv[vv] as f32) * b).collect();
        for kk in 0..dk {
            for vv in 0..dv {
                sj[kk * dv + vv] += k[kk] * delta[vv];
            }
        }
        let oj = &mut o[j * dv..(j + 1) * dv];
        for vv in 0..dv {
            let mut acc = 0f64;
            for kk in 0..dk {
                acc += sj[kk * dv + vv] as f64 * q[kk] as f64;
            }
            oj[vv] = acc as f32;
        }
        // gated RMSNorm: w * x̂ * sigmoid(z) (output_gate_type sigmoid, QWEN4_MATH.md)
        let ms = oj.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / dv as f64;
        let r = (1.0 / (ms + EPS as f64).sqrt()) as f32;
        for vv in 0..dv {
            oj[vv] = oj[vv] * r * norm[vv] * sigmoid(zv[j * dv + vv]);
        }
    }
    o
}

fn gdn(m: &Mixer, st: &mut MixState, x: &[f32]) -> Vec<f32> {
    let (Mixer::Gdn { qkv, z, beta, alpha, conv, a, dt_bias, norm, out }, MixState::Gdn(gs)) = (m, st) else {
        unreachable!()
    };
    let o = gdn_core(conv, a, dt_bias, norm, &matvec_c(qkv, x, "gdn"), &matvec_c(z, x, "gdn"), &matvec_c(beta, x, "gdn"), &matvec_c(alpha, x, "gdn"), gs);
    matvec_c(out, &o, "gdn")
}

fn rope(x: &mut [f32], pos: usize, dims: usize, base: f32) {
    let half = dims / 2;
    for i in 0..half {
        let freq = (base as f64).powf(-2.0 * i as f64 / dims as f64);
        let ang = pos as f64 * freq;
        let (s, c) = (ang.sin() as f32, ang.cos() as f32);
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = b * c + a * s;
    }
}

/// QSA constants (HF config: indexer_budget 2048, indexer_compress_ratio 4, indexer_head_dim 128, indexer_n_heads 4).
pub const QSA_BUDGET: usize = 2048;
pub const QSA_GROUP: usize = 4;
pub const QSA_HD: usize = 128;
pub const QSA_HEADS: usize = 4;
/// A query that sees at most this many tokens attends to all of them (512 complete groups + a 3-token tail).
pub const QSA_DENSE_MAX: usize = QSA_BUDGET + QSA_GROUP - 1;

/// KV cache of one attention layer: [pos][2 kv heads][256] for K (normed, roped) and V; plus the QSA indexer's raw
/// keys [pos][128] (W_k x, before the norm) and compressed keys [group][128] (mean of 4 raw keys, k norm, RoPE at the
/// group's first position), one per complete group.
#[derive(Default, Clone)]
pub struct KvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub idx_raw: Vec<f32>,
    pub idx_comp: Vec<f32>,
}

impl KvCache {
    /// Forget positions >= n (rollback); compressed groups that are no longer complete go too.
    pub fn truncate(&mut self, n: usize) {
        let per = 2 * 256; // kv heads x head dim
        self.k.truncate(n * per);
        self.v.truncate(n * per);
        self.idx_raw.truncate(n * QSA_HD);
        self.idx_comp.truncate(n / QSA_GROUP * QSA_HD);
    }
}

/// Indexer step for the token at `pos` (HF `Qwen4MoeTextQSAIndexer.forward` + `select_compression_indices`, one query):
/// `qv` = W_iq x [4 x 128], `kv_raw` = W_ik x [128]. Appends the raw key; when `pos` completes a group, appends its
/// compressed key. Returns the selected token positions, ascending (top 512 complete groups by score, ties to the lower
/// group, expanded to 4 tokens each, then the open tail up to `pos`), or `None` when every visible token is selected.
pub fn indexer_select(w: &Indexer, qv: &[f32], kv_raw: &[f32], pos: usize, rope_dims: usize, rope_base: f32, c: &mut KvCache) -> Option<Vec<usize>> {
    let (g, hd) = (QSA_GROUP, QSA_HD);
    assert_eq!(c.idx_raw.len(), pos * hd, "indexer raw-key cache length must equal pos");
    c.idx_raw.extend_from_slice(kv_raw);
    if (pos + 1) % g == 0 {
        let g0 = pos + 1 - g;
        let mut mean = vec![0f32; hd];
        for (d, m) in mean.iter_mut().enumerate() {
            // HF: keys.float().mean(dim=2)
            *m = ((0..g).map(|j| c.idx_raw[(g0 + j) * hd + d] as f64).sum::<f64>() / g as f64) as f32;
        }
        let mut k = rms_grouped(&mean, &w.k_norm, hd);
        rope(&mut k, g0, rope_dims, rope_base);
        assert_eq!(c.idx_comp.len(), g0 / g * hd);
        c.idx_comp.extend_from_slice(&k);
    }
    let n_ctx = pos + 1;
    let complete = n_ctx / g;
    if n_ctx <= QSA_DENSE_MAX {
        return None;
    }
    let scores = indexer_scores(w, qv, pos, rope_dims, rope_base, &c.idx_comp[..complete * hd]);
    let groups = top_groups(&scores, QSA_BUDGET / g);
    let mut sel: Vec<usize> = groups.iter().flat_map(|&j| (j * g)..(j * g + g)).collect();
    sel.extend(complete * g..n_ctx);
    Some(sel)
}

/// Indexer scores of the query at `pos` over the compressed keys `comp` [groups][128]: q per head RMSNorm + RoPE at
/// `pos`, then sum_h relu(q_h . k_g) / sqrt(128), f64.
pub fn indexer_scores(w: &Indexer, qv: &[f32], pos: usize, rope_dims: usize, rope_base: f32, comp: &[f32]) -> Vec<f64> {
    let hd = QSA_HD;
    let mut q = vec![0f32; QSA_HEADS * hd];
    for h in 0..QSA_HEADS {
        let mut n = rms_grouped(&qv[h * hd..(h + 1) * hd], &w.q_norm, hd);
        rope(&mut n, pos, rope_dims, rope_base);
        q[h * hd..(h + 1) * hd].copy_from_slice(&n);
    }
    let scale = 1.0 / (hd as f64).sqrt();
    comp.chunks(hd)
        .map(|kj| {
            (0..QSA_HEADS)
                .map(|h| q[h * hd..(h + 1) * hd].iter().zip(kj).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>().max(0.0))
                .sum::<f64>()
                * scale
        })
        .collect()
}

/// The `k` highest scores (ties to the lower index), returned in ascending index order.
pub fn top_groups(scores: &[f64], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b)));
    order.truncate(k);
    order.sort_unstable();
    order
}

/// Attention for one token between the projections and attn_output (QWEN4_MATH.md): `qg` = W_q x [16 x (q 256 | gate 256)],
/// `kk`, `vv` = W_k x, W_v x [2 x 256]. q/k RMSNorm (gamma folded), partial RoPE (first `rope_dims`), append to the cache,
/// causal softmax attention over every visible token, times sigmoid(gate). Returns [4096]. Exact model math while the
/// query sees ≤ `QSA_DENSE_MAX` tokens; `attn_core_sel` takes the indexer's selection beyond.
#[allow(clippy::too_many_arguments)]
pub fn attn_core(q_norm: &[f32], k_norm: &[f32], qg: &[f32], kk: &[f32], vv: &[f32], pos: usize, rope_dims: usize, rope_base: f32, kv: &mut KvCache) -> Vec<f32> {
    assert!(pos < QSA_DENSE_MAX, "dense attention is the model's math only up to {QSA_DENSE_MAX} tokens (use attn_core_sel)");
    attn_core_sel(q_norm, k_norm, qg, kk, vv, pos, rope_dims, rope_base, kv, None)
}

/// `attn_core` over the token positions `sel` (ascending, from `indexer_select`), or all of 0..=pos when `None`.
#[allow(clippy::too_many_arguments)]
pub fn attn_core_sel(q_norm: &[f32], k_norm: &[f32], qg: &[f32], kk: &[f32], vv: &[f32], pos: usize, rope_dims: usize, rope_base: f32, kv: &mut KvCache, sel: Option<&[usize]>) -> Vec<f32> {
    let (nh, nkv, hd) = (16usize, 2usize, 256usize);
    assert_eq!(kv.k.len(), pos * nkv * hd, "KV cache length must equal pos");
    let mut kk = kk.to_vec();
    let mut qs = vec![0f32; nh * hd];
    let mut gate = vec![0f32; nh * hd];
    for h in 0..nh {
        qs[h * hd..(h + 1) * hd].copy_from_slice(&qg[h * 2 * hd..h * 2 * hd + hd]);
        gate[h * hd..(h + 1) * hd].copy_from_slice(&qg[h * 2 * hd + hd..(h + 1) * 2 * hd]);
        let n = rms_grouped(&qs[h * hd..(h + 1) * hd], q_norm, hd);
        qs[h * hd..(h + 1) * hd].copy_from_slice(&n);
        rope(&mut qs[h * hd..(h + 1) * hd], pos, rope_dims, rope_base);
    }
    for h in 0..nkv {
        let n = rms_grouped(&kk[h * hd..(h + 1) * hd], k_norm, hd);
        kk[h * hd..(h + 1) * hd].copy_from_slice(&n);
        rope(&mut kk[h * hd..(h + 1) * hd], pos, rope_dims, rope_base);
    }
    let (kc, vc) = (&mut kv.k, &mut kv.v);
    kc.extend_from_slice(&kk);
    vc.extend_from_slice(vv);
    let all: Vec<usize>;
    let ps: &[usize] = match sel {
        Some(s) => s,
        None => {
            all = (0..=pos).collect();
            &all
        }
    };
    let scale = 1.0 / (hd as f64).sqrt();
    let mut o = vec![0f32; nh * hd];
    for h in 0..nh {
        let g = h / (nh / nkv);
        let qh = &qs[h * hd..(h + 1) * hd];
        let sc: Vec<f64> = ps
            .iter()
            .map(|&p| {
                let kp = &kc[(p * nkv + g) * hd..(p * nkv + g + 1) * hd];
                qh.iter().zip(kp).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() * scale
            })
            .collect();
        let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = sc.iter().map(|&s| (s - mx).exp()).collect();
        let z: f64 = e.iter().sum();
        for d in 0..hd {
            let mut acc = 0f64;
            for (i, &p) in ps.iter().enumerate() {
                acc += e[i] * vc[(p * nkv + g) * hd + d] as f64;
            }
            o[h * hd + d] = (acc / z) as f32 * sigmoid(gate[h * hd + d]);
        }
    }
    o
}

/// Per-layer indexer selections of the last `forward` (layer index, selected positions); empty while dense.
pub type Selections = Vec<(usize, Vec<usize>)>;

fn attn(m: &Model, mx: &Mixer, st: &mut MixState, x: &[f32], pos: usize, sel_out: Option<&mut Vec<usize>>) -> Vec<f32> {
    let (Mixer::Attn { q, k, v, q_norm, k_norm, out, idx }, MixState::Attn(kv)) = (mx, st) else {
        unreachable!()
    };
    let sel = indexer_select(idx, &matvec_c(&idx.q, x, "idx"), &matvec_c(&idx.k, x, "idx"), pos, m.rope_dims, m.rope_base, kv);
    let o = attn_core_sel(q_norm, k_norm, &matvec_c(q, x, "attn"), &matvec_c(k, x, "attn"), &matvec_c(v, x, "attn"), pos, m.rope_dims, m.rope_base, kv, sel.as_deref());
    if let (Some(out), Some(s)) = (sel_out, sel) {
        *out = s;
    }
    matvec_c(out, &o, "attn")
}

fn moe(m: &Model, l: &Layer, x: &[f32]) -> (Vec<f32>, Vec<(usize, f32)>) {
    let chosen = route(&matvec(&l.router, x), m.n_used);
    let mut y = vec![0f64; D];
    for &(ei, w) in &chosen {
        let g = matvec_c(&l.gate_exps.expert(ei, m.ff), x, "exp");
        let u = matvec_c(&l.up_exps.expert(ei, m.ff), x, "exp");
        let a: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
        let d = matvec_c(&l.down_exps.expert(ei, D), &a, "exp");
        for i in 0..D {
            y[i] += w as f64 * d[i] as f64;
        }
    }
    let sg = sigmoid(l.shexp_gate_inp.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32);
    let g = matvec_c(&l.shexp_gate, x, "shexp");
    let u = matvec_c(&l.shexp_up, x, "shexp");
    let a: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
    let d = matvec_c(&l.shexp_down, &a, "shexp");
    (y.iter().zip(&d).map(|(&r, &s)| r as f32 + sg * s).collect(), chosen)
}

/// Heads named as "3", "8-15" or "0,4,12-15", as a bit mask.
fn head_mask(s: &str) -> Result<u64, String> {
    let bad = || format!("WM_PLE_ALT_HEADS={s}: heads are given as 3, 8-15 or 0,4,12-15 (0 to 63)");
    let mut m = 0u64;
    for part in s.split(',') {
        let (a, b) = part.split_once('-').unwrap_or((part, part));
        let (a, b): (u32, u32) = (a.trim().parse().map_err(|_| bad())?, b.trim().parse().map_err(|_| bad())?);
        if a > b || b > 63 {
            return Err(bad());
        }
        (a..=b).for_each(|h| m |= 1 << h);
    }
    Ok(m)
}

/// P022 (lossy, opt-in): `WM_PLE_ALT=<PLE shard of another quantisation>` with `WM_PLE_ALT_HEADS=<heads>` reads those
/// heads' rows from that file. Rows sampled from both files must agree, so a table with another layout is refused.
fn ple_alt(table: &Mat<'_>) -> Result<Option<(Mat<'static>, u64)>, String> {
    let (path, heads) = match (std::env::var("WM_PLE_ALT"), std::env::var("WM_PLE_ALT_HEADS")) {
        (Ok(p), Ok(h)) if !p.is_empty() && !h.is_empty() => (p, h),
        _ => return Ok(None),
    };
    static FILE: std::sync::OnceLock<Result<Vec<GgufFile>, String>> = std::sync::OnceLock::new();
    let files = FILE.get_or_init(|| GgufFile::open(&path).map(|f| vec![f]).map_err(|e| format!("{path}: {e}"))).as_ref().map_err(|e| e.clone())?;
    let alt = mat(files, "per_layer_token_embd.weight")?;
    if (alt.k, alt.rows) != (table.k, table.rows) {
        return Err(format!("{path}: PLE table is {} x {}, the model's is {} x {}", alt.rows, alt.k, table.rows, table.k));
    }
    let (mut err, mut norm) = (0f64, 0f64);
    let n = 256.min(table.rows);
    for i in 0..n {
        let r = i * (table.rows / n);
        for (a, b) in table.row_f32(r).into_iter().zip(alt.row_f32(r)) {
            err += (a as f64 - b as f64).powi(2);
            norm += (a as f64).powi(2);
        }
    }
    let rel = (err / norm.max(1e-300)).sqrt();
    if !(rel < 0.3) {
        return Err(format!("{path}: rows differ from the model's PLE table by {:.0}% (rms): not the same table", rel * 100.0));
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    let mask = head_mask(&heads)?;
    SAID.call_once(|| eprintln!("ple: heads {heads} from {path} (type {}), {:.2}% rms from the model's rows; lossy", alt.ty, rel * 100.0));
    Ok(Some((alt, mask)))
}

impl<'a> Ple<'a> {
    /// The table that head `h`'s rows are read from.
    fn head_table(&self, h: usize) -> &Mat<'a> {
        match &self.alt {
            Some((t, mask)) if mask >> h & 1 == 1 => t,
            _ => &self.table,
        }
    }
}

/// The PLE n-gram ids of the token at `p` (QWEN4_MATH.md, HF `Qwen4ExpTextNGramEmbedding`): table rows, head order.
fn ple_ids(p: &Ple, tokens: &[i64], pos: usize) -> Vec<usize> {
    // shift k: the token k back in the same EOS-delimited segment, else EOS
    let shifted = |k: usize| -> i64 {
        if pos < k {
            return p.eos;
        }
        if (pos - k..pos).any(|i| tokens[i] == p.eos) {
            return p.eos;
        }
        tokens[pos - k]
    };
    let mut ids = vec![];
    for n in 2..=p.ngram {
        let mut mixed = shifted(0).wrapping_mul(p.multipliers[0]);
        for k in 1..n {
            mixed ^= shifted(k).wrapping_mul(p.multipliers[k]);
        }
        for hh in 0..p.heads_per_ngram {
            let h = (n - 2) * p.heads_per_ngram + hh;
            ids.push((mixed.rem_euclid(p.head_sizes[h]) + p.head_offsets[h]) as usize);
        }
    }
    ids
}

fn ple(p: &Ple, st: &mut State, h: &[f32]) -> Vec<f32> {
    let pos = st.pos;
    let ids = ple_ids(p, &st.tokens, pos);
    let dh = p.table.k;
    let mut emb = Vec::with_capacity(ids.len() * dh);
    for (hd, &r) in ids.iter().enumerate() {
        emb.extend(p.head_table(hd).row_f32(r));
    }
    let key = rms_grouped(&matvec_c(&p.key, &emb, "ple"), &p.norm_key, D);
    let value = matvec_c(&p.value, &emb, "ple");
    let query = rms_grouped(h, &p.norm_query, D);
    let mut gv = vec![0f32; H];
    for s in 0..HC {
        let dot = key[s * D..(s + 1) * D].iter().zip(&query[s * D..(s + 1) * D]).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>()
            / (D as f64).sqrt();
        let g = (dot.abs().max(1e-6).sqrt() * dot.signum()) as f32;
        let sg = sigmoid(g);
        for d in 0..D {
            gv[s * D + d] = sg * value[d];
        }
    }
    let gvn = rms_grouped(&gv, &p.norm_conv, D);
    // depthwise causal conv, kernel 4, dilation = ngram: tap j weights x[t - (3 - j) * dil]; state = last 9 inputs
    let (kern, dil) = (4usize, p.ngram);
    let need = (kern - 1) * dil;
    let mut out = gv.clone();
    for ch in 0..H {
        let mut acc = 0f32;
        for j in 0..kern {
            let back = (kern - 1 - j) * dil;
            let xv = if back == 0 {
                gvn[ch]
            } else if back <= st.ple_conv.len() {
                st.ple_conv[st.ple_conv.len() - back][ch]
            } else {
                0.0
            };
            acc += p.conv[ch * kern + j] * xv;
        }
        out[ch] += silu(acc);
    }
    st.ple_conv.push(gvn);
    if st.ple_conv.len() > need {
        st.ple_conv.remove(0);
    }
    out
}

/// The PLE addition for layer `layer` at the current position, if that layer has a PLE block (for engines that keep
/// PLE on the host). Call `State::push_token` for the current token first; `st.pos` is the token's position.
pub fn ple_add(m: &Model, layer: usize, st: &mut State, h: &[f32]) -> Option<Vec<f32>> {
    m.layers[layer].ple.as_ref().map(|p| ple(p, st, h))
}

/// E103: fault in the PLE table rows that tokens `new` (appended after `hist`, the tokens so far) will read, from
/// `nth` threads. The n-gram rows are hashed: new text reads rows never touched before, each a random 4 KiB page of
/// the mmapped table (21.8 GB); serial faults cost ~2 ms per token. Touches the first and last byte of each row.
pub fn ple_prefetch(m: &Model, hist: &[i64], new: &[u32], nth: usize) {
    let Some(p) = m.layers.iter().find_map(|l| l.ple.as_ref()) else { return };
    let mut toks = hist.to_vec();
    let from = toks.len();
    toks.extend(new.iter().map(|&t| t as i64));
    let toks = &toks;
    std::thread::scope(|sc| {
        for i in 0..nth.max(1) {
            sc.spawn(move || {
                let mut acc = 0u8;
                for pos in (from + i..toks.len()).step_by(nth.max(1)) {
                    for (h, r) in ple_ids(p, toks, pos).into_iter().enumerate() {
                        let row = p.head_table(h).row(r);
                        // SAFETY: in-bounds reads of the mapped table; volatile so the loads are not elided
                        acc ^= unsafe { std::ptr::read_volatile(row.as_ptr()) ^ std::ptr::read_volatile(row.as_ptr().add(row.len() - 1)) };
                    }
                }
                std::hint::black_box(acc);
            });
        }
    });
}

/// P021: read the whole PLE table through its mapping, so that it is in the page cache for the prompts that follow
/// (reclaimable: a host without the room for it gets slower, not out of memory). Each head's rows are read from the file
/// that serves them (P022), `nth` threads to a head. Returns the bytes read, 0 without a table.
pub fn ple_load_all(m: &Model, nth: usize) -> usize {
    let Some(p) = m.layers.iter().find_map(|l| l.ple.as_ref()) else { return 0 };
    let mut total = 0;
    for (h, (&off, &size)) in p.head_offsets.iter().zip(&p.head_sizes).enumerate() {
        let t = p.head_table(h);
        let rb = row_bytes(t.ty, t.k);
        let data = &t.data[off as usize * rb..(off + size) as usize * rb];
        let per = data.len().div_ceil(nth.max(1)).max(1);
        std::thread::scope(|sc| {
            for part in data.chunks(per) {
                sc.spawn(move || {
                    let mut acc = 0u8;
                    for b in part.iter().step_by(4096).chain(part.last()) {
                        // SAFETY: a reference into the mapped table; volatile so the loads are not elided
                        acc ^= unsafe { std::ptr::read_volatile(b) };
                    }
                    std::hint::black_box(acc);
                });
            }
        });
        total += data.len();
    }
    total
}

/// The token's concatenated PLE n-gram embedding [16 x 128] for layer `layer` at `st.pos` (the table rows), so an
/// engine can run the rest of the PLE block on the device. Call `State::push_token` first.
pub fn ple_embedding(m: &Model, layer: usize, st: &State) -> Option<Vec<f32>> {
    let p = m.layers[layer].ple.as_ref()?;
    let ids = ple_ids(p, &st.tokens, st.pos);
    let mut emb = Vec::with_capacity(ids.len() * p.table.k);
    for (h, &r) in ids.iter().enumerate() {
        emb.extend(p.head_table(h).row_f32(r));
    }
    Some(emb)
}

/// E103: `ple_embedding` for positions pos0 .. pos0 + n (tokens pushed through pos0 + n - 1) into out [n][16 x 128]
/// (rows left as they are when the model has no PLE), gathered from `nth` threads (cold table rows are page faults).
pub fn ple_embeddings(m: &Model, tokens: &[i64], pos0: usize, out: &mut [f32], nth: usize) {
    let Some(p) = m.layers.iter().find_map(|l| l.ple.as_ref()) else { return };
    let w = (p.ngram - 1) * p.heads_per_ngram * p.table.k;
    let n = out.len() / w;
    assert!(pos0 + n <= tokens.len());
    let per = n.div_ceil(nth.max(1)).max(1);
    std::thread::scope(|sc| {
        for (i, part) in out.chunks_mut(per * w).enumerate() {
            sc.spawn(move || {
                for (j, row) in part.chunks_exact_mut(w).enumerate() {
                    let pos = pos0 + i * per + j;
                    for (h, r) in ple_ids(p, tokens, pos).into_iter().enumerate() {
                        let t = p.head_table(h);
                        dequant_row(t.ty, t.row(r), &mut row[h * t.k..(h + 1) * t.k]);
                    }
                }
            });
        }
    });
}

/// Router: softmax over the expert logits, top-k, renormalised (QWEN4_MATH.md MoE). Ties go to the lower index.
pub fn route(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mx = logits.iter().cloned().fold(f32::MIN, f32::max);
    let e: Vec<f64> = logits.iter().map(|&v| ((v - mx) as f64).exp()).collect();
    let z: f64 = e.iter().sum();
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| e[b].partial_cmp(&e[a]).unwrap().then(a.cmp(&b)));
    let top = &idx[..k];
    let tz: f64 = top.iter().map(|&i| e[i] / z).sum();
    top.iter().map(|&i| (i, (e[i] / z / tz) as f32)).collect()
}

/// What one token's forward produced.
pub struct Step {
    /// Per layer: the mean of the 4 streams after the layer (the oracle's tap point).
    pub taps: Vec<Vec<f32>>,
    pub logits: Vec<f32>,
    /// Per layer: the chosen experts and their weights.
    pub routing: Vec<Vec<(usize, f32)>>,
    /// Indexer selections (layer, token positions) of the layers past the dense limit.
    pub selections: Selections,
}

/// Run one token at position `st.pos` and advance the state.
pub fn forward(m: &Model, st: &mut State, token: u32) -> Step {
    st.tokens.push(token as i64);
    let e = m.embd.row_f32(token as usize);
    let mut h = vec![0f32; H];
    for s in 0..HC {
        h[s * D..(s + 1) * D].copy_from_slice(&e);
    }
    let mut taps = vec![];
    let mut routing = vec![];
    let mut selections = vec![];
    for (li, l) in m.layers.iter().enumerate() {
        if let Some(p) = &l.ple {
            let add = ple(p, st, &h);
            h.iter_mut().zip(&add).for_each(|(a, b)| *a += b);
        }
        let (x, inj) = gated_residual(&l.attn_hc, &h);
        let o = match l.mixer {
            Mixer::Gdn { .. } => gdn(&l.mixer, &mut st.mix[li], &x),
            Mixer::Attn { .. } => {
                let mut sel = vec![];
                let o = attn(m, &l.mixer, &mut st.mix[li], &x, st.pos, Some(&mut sel));
                if !sel.is_empty() {
                    selections.push((li, sel));
                }
                o
            }
        };
        let inj = inj.unwrap();
        for s in 0..HC {
            for d in 0..D {
                h[s * D + d] += o[d] * inj[s];
            }
        }
        let (x, inj) = gated_residual(&l.ffn_hc, &h);
        let (o, chosen) = moe(m, l, &x);
        let inj = inj.unwrap();
        for s in 0..HC {
            for d in 0..D {
                h[s * D + d] += o[d] * inj[s];
            }
        }
        taps.push((0..D).map(|d| (0..HC).map(|s| h[s * D + d]).sum::<f32>() / HC as f32).collect());
        routing.push(chosen);
    }
    let (x, _) = gated_residual(&m.out_hc, &h);
    let logits = matvec_c(&m.head, &x, "head");
    st.pos += 1;
    Step { taps, logits, routing, selections }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_groups_ties_go_to_lower_index() {
        let s = [1.0, 3.0, 2.0, 3.0, 0.5, 2.0];
        assert_eq!(top_groups(&s, 3), vec![1, 2, 3]);
        assert_eq!(top_groups(&s, 1), vec![1]);
        assert_eq!(top_groups(&s, 10), vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn rope_rotates_pairs() {
        let mut x = vec![1.0f32, 0.0, 0.0, 0.0];
        rope(&mut x, 0, 4, 1e4);
        assert_eq!(x, vec![1.0, 0.0, 0.0, 0.0]);
        let mut x = vec![1.0f32, 0.0, 0.0, 0.0];
        rope(&mut x, 1, 4, 1e4); // i = 0: angle 1 rad on (x[0], x[2])
        assert!((x[0] - 1f32.cos()).abs() < 1e-6 && (x[2] - 1f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn ple_shift_respects_eos_segments() {
        let p = Ple {
            key: Mat { data: &[], ty: 0, k: 0, rows: 0 },
            value: Mat { data: &[], ty: 0, k: 0, rows: 0 },
            norm_key: vec![],
            norm_query: vec![],
            norm_conv: vec![],
            conv: vec![],
            table: Mat { data: &[], ty: 0, k: 0, rows: 0 },
            alt: None,
            multipliers: vec![3, 5, 7],
            head_sizes: vec![1_000_003; 2],
            head_offsets: vec![0, 1_000_003],
            heads_per_ngram: 1,
            ngram: 3,
            eos: 9,
        };
        // tokens: 1 2 9 4 -> at pos 3 the 2-gram is (4, eos) since the previous token is EOS; at pos 1 (2, 1)
        let t = vec![1i64, 2, 9, 4];
        assert_eq!(ple_ids(&p, &t, 3)[0] as i64, ((4 * 3) ^ (9 * 5)) % 1_000_003);
        assert_eq!(ple_ids(&p, &t, 1)[0] as i64, ((2 * 3) ^ (1 * 5)) % 1_000_003);
        // 3-gram at pos 2 (the EOS itself): previous two tokens 2, 1 are in its segment
        assert_eq!(ple_ids(&p, &t, 2)[1] as i64 - 1_000_003, ((9 * 3) ^ (2 * 5) ^ (1 * 7)) % 1_000_003);
    }
}

#[cfg(test)]
mod ple_alt_tests {
    #[test]
    fn head_masks() {
        use super::head_mask;
        assert_eq!(head_mask("0-15").unwrap(), 0xffff);
        assert_eq!(head_mask("8-15").unwrap(), 0xff00);
        assert_eq!(head_mask("3").unwrap(), 8);
        assert_eq!(head_mask("0,4,12-15").unwrap(), 0xf011);
        assert!(["", "x", "5-3", "64"].iter().all(|s| head_mask(s).is_err()));
    }
}
