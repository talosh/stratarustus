//! BERT-family encoder weights from a GGUF (llama.cpp `bert` architecture: bge-*, all-MiniLM-*, e5-*).
use crate::tokenizer::Tokenizer;
use std::path::Path;
use wm_core::gguf::GgufFile;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pooling {
    Cls,
    Mean,
}

#[derive(Clone, Debug)]
pub struct Hparams {
    pub n_layer: usize,
    pub hidden: usize,
    pub ffn: usize,
    pub heads: usize,
    pub ctx: usize,
    pub eps: f32,
    pub pooling: Pooling,
}

impl Hparams {
    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }
}

/// A weight matrix of `rows` outputs, each `cols` long (GGUF dims [cols, rows]).
pub enum MatData {
    /// Q8_0: int8 quants row-major, one f16 scale per 32 (as stored in the file).
    Q8 { qs: Vec<i8>, d: Vec<u16> },
    F16(Vec<u16>),
}

pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: MatData,
}

impl Mat {
    pub fn kind(&self) -> i32 {
        match self.data {
            MatData::Q8 { .. } => 0,
            MatData::F16(_) => 1,
        }
    }
    /// Dequantised row `r` into `out` (len `cols`).
    pub fn row_f32(&self, r: usize, out: &mut [f32]) {
        let c = self.cols;
        match &self.data {
            MatData::Q8 { qs, d } => {
                let q = &qs[r * c..(r + 1) * c];
                let s = &d[r * c / 32..(r + 1) * c / 32];
                for (b, chunk) in q.chunks_exact(32).enumerate() {
                    let sc = f16_to_f32(s[b]);
                    for (o, &v) in out[b * 32..(b + 1) * 32].iter_mut().zip(chunk) {
                        *o = v as f32 * sc;
                    }
                }
            }
            MatData::F16(h) => {
                for (o, &v) in out.iter_mut().zip(&h[r * c..(r + 1) * c]) {
                    *o = f16_to_f32(v);
                }
            }
        }
    }
    pub fn device_bytes(&self) -> usize {
        match &self.data {
            MatData::Q8 { qs, d } => qs.len() + d.len() * 2,
            MatData::F16(h) => h.len() * 2,
        }
    }
    /// Stack matrices with the same `cols` (and type) into one (rows concatenated).
    fn stack(ms: Vec<Mat>) -> Mat {
        let cols = ms[0].cols;
        let rows = ms.iter().map(|m| m.rows).sum();
        let data = match &ms[0].data {
            MatData::Q8 { .. } => {
                let (mut qs, mut d) = (Vec::new(), Vec::new());
                for m in ms {
                    match m.data {
                        MatData::Q8 { qs: a, d: b } => {
                            qs.extend(a);
                            d.extend(b);
                        }
                        _ => unreachable!(),
                    }
                }
                MatData::Q8 { qs, d }
            }
            MatData::F16(_) => MatData::F16(
                ms.into_iter()
                    .flat_map(|m| match m.data {
                        MatData::F16(h) => h,
                        _ => unreachable!(),
                    })
                    .collect(),
            ),
        };
        Mat { rows, cols, data }
    }
}

pub struct Layer {
    /// Q, K, V stacked: rows [0,H) = Q, [H,2H) = K, [2H,3H) = V.
    pub qkv: Mat,
    pub qkv_b: Vec<f32>,
    pub o: Mat,
    pub o_b: Vec<f32>,
    pub ln1_g: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub up: Mat,
    pub up_b: Vec<f32>,
    pub down: Mat,
    pub down_b: Vec<f32>,
    pub ln2_g: Vec<f32>,
    pub ln2_b: Vec<f32>,
}

pub struct Model {
    pub name: String,
    pub hp: Hparams,
    pub tok: Tokenizer,
    /// Host-resident embedding tables (never uploaded: only the gathered rows go to the GPU).
    pub tok_embd: Mat,
    pub pos_embd: Vec<f32>,
    pub type0: Vec<f32>,
    pub emb_ln_g: Vec<f32>,
    pub emb_ln_b: Vec<f32>,
    pub layers: Vec<Layer>,
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal: renormalise
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | (e2 << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

type R<T> = Result<T, String>;

fn meta_f(g: &GgufFile, k: &str) -> Option<f64> {
    g.metadata.get(k).and_then(|v| v.as_f64())
}

fn vec_f32(g: &GgufFile, name: &str, n: usize) -> R<Vec<f32>> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
    if t.n_elements() as usize != n {
        return Err(format!("{name}: {} elements, expected {n}", t.n_elements()));
    }
    let b = g.tensor_data(t);
    Ok(match t.type_id {
        0 => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        1 => b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        ty => return Err(format!("{name}: type {ty} not supported for a vector")),
    })
}

fn mat(g: &GgufFile, name: &str, cols: usize, rows: usize) -> R<Mat> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
    if t.dims != [cols as u64, rows as u64] {
        return Err(format!("{name}: dims {:?}, expected [{cols}, {rows}]", t.dims));
    }
    let b = g.tensor_data(t);
    let data = match t.type_id {
        8 => {
            if cols % 32 != 0 {
                return Err(format!("{name}: Q8_0 row length {cols} not a multiple of 32"));
            }
            let nb = rows * cols / 32;
            let mut qs = Vec::with_capacity(rows * cols);
            let mut d = Vec::with_capacity(nb);
            for blk in b.chunks_exact(34) {
                d.push(u16::from_le_bytes([blk[0], blk[1]]));
                qs.extend(blk[2..].iter().map(|&x| x as i8));
            }
            MatData::Q8 { qs, d }
        }
        1 => MatData::F16(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()),
        0 => {
            // f32 matrices are stored as f16 on the device: refuse rather than silently round
            return Err(format!("{name}: f32 matrices are not supported (use a Q8_0 or F16 GGUF)"));
        }
        ty => return Err(format!("{name}: ggml type {ty} not supported (Q8_0, F16)")),
    };
    Ok(Mat { rows, cols, data })
}

impl Model {
    pub fn load(path: &Path, pooling_override: Option<Pooling>) -> R<Model> {
        let g = GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let arch = g.meta_str("general.architecture").unwrap_or("");
        if arch != "bert" {
            return Err(format!("architecture '{arch}' not supported (bert only)"));
        }
        let u = |k: &str| g.meta_u64(&format!("bert.{k}")).map(|v| v as usize).ok_or(format!("missing bert.{k}"));
        let hp = Hparams {
            n_layer: u("block_count")?,
            hidden: u("embedding_length")?,
            ffn: u("feed_forward_length")?,
            heads: u("attention.head_count")?,
            ctx: u("context_length")?,
            eps: meta_f(&g, "bert.attention.layer_norm_epsilon").unwrap_or(1e-12) as f32,
            pooling: match pooling_override {
                Some(p) => p,
                None => match g.meta_u64("bert.pooling_type") {
                    Some(1) => Pooling::Mean,
                    Some(2) | None => Pooling::Cls,
                    Some(p) => return Err(format!("pooling_type {p} not supported (1 mean, 2 cls)")),
                },
            },
        };
        if g.metadata.get("bert.attention.causal").map(|v| v == &wm_core::gguf::Value::Bool(true)) == Some(true) {
            return Err("causal BERT not supported".into());
        }
        let hd = hp.head_dim();
        if hp.hidden % hp.heads != 0 || !(hd == 32 || hd == 64) {
            return Err(format!("head dim {hd} not supported (32 or 64)"));
        }
        let tokens: Vec<String> = match g.metadata.get("tokenizer.ggml.tokens") {
            Some(wm_core::gguf::Value::Array(a)) => a.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect(),
            _ => return Err("missing tokenizer.ggml.tokens".into()),
        };
        if g.meta_str("tokenizer.ggml.model") != Some("bert") {
            return Err("tokenizer model is not bert (WordPiece)".into());
        }
        let id = |k: &str, d: u32| g.meta_u64(k).map(|v| v as u32).unwrap_or(d);
        let tok = Tokenizer::new(
            &tokens,
            id("tokenizer.ggml.cls_token_id", id("tokenizer.ggml.bos_token_id", 101)),
            id("tokenizer.ggml.seperator_token_id", id("tokenizer.ggml.eos_token_id", 102)),
            id("tokenizer.ggml.unknown_token_id", 100),
        );
        let (h, f) = (hp.hidden, hp.ffn);
        let tok_embd = mat(&g, "token_embd.weight", h, tokens.len())?;
        let pos_embd = vec_f32(&g, "position_embd.weight", h * hp.ctx)?;
        let types = g.tensor("token_types.weight").ok_or("missing token_types.weight")?;
        let n_types = types.n_elements() as usize / h;
        let type0 = vec_f32(&g, "token_types.weight", h * n_types)?[..h].to_vec();
        let mut layers = Vec::with_capacity(hp.n_layer);
        for l in 0..hp.n_layer {
            let n = |s: &str| format!("blk.{l}.{s}");
            let qkv = Mat::stack(vec![
                mat(&g, &n("attn_q.weight"), h, h)?,
                mat(&g, &n("attn_k.weight"), h, h)?,
                mat(&g, &n("attn_v.weight"), h, h)?,
            ]);
            let mut qkv_b = vec_f32(&g, &n("attn_q.bias"), h)?;
            qkv_b.extend(vec_f32(&g, &n("attn_k.bias"), h)?);
            qkv_b.extend(vec_f32(&g, &n("attn_v.bias"), h)?);
            let layer = Layer {
                qkv,
                qkv_b,
                o: mat(&g, &n("attn_output.weight"), h, h)?,
                o_b: vec_f32(&g, &n("attn_output.bias"), h)?,
                ln1_g: vec_f32(&g, &n("attn_output_norm.weight"), h)?,
                ln1_b: vec_f32(&g, &n("attn_output_norm.bias"), h)?,
                up: mat(&g, &n("ffn_up.weight"), h, f)?,
                up_b: vec_f32(&g, &n("ffn_up.bias"), f)?,
                down: mat(&g, &n("ffn_down.weight"), f, h)?,
                down_b: vec_f32(&g, &n("ffn_down.bias"), h)?,
                ln2_g: vec_f32(&g, &n("layer_output_norm.weight"), h)?,
                ln2_b: vec_f32(&g, &n("layer_output_norm.bias"), h)?,
            };
            if [&layer.qkv, &layer.o, &layer.up, &layer.down].iter().any(|m| m.kind() != layer.qkv.kind()) {
                return Err(format!("blk.{l}: mixed matrix types"));
            }
            layers.push(layer);
        }
        Ok(Model {
            name: g.meta_str("general.name").unwrap_or("bert").to_string(),
            emb_ln_g: vec_f32(&g, "token_embd_norm.weight", h)?,
            emb_ln_b: vec_f32(&g, "token_embd_norm.bias", h)?,
            hp,
            tok,
            tok_embd,
            pos_embd,
            type0,
            layers,
        })
    }

    /// Word + position + token-type embedding of one sequence, before the embedding LayerNorm.
    /// `out` is `ids.len() * hidden` long.
    pub fn embed_rows(&self, ids: &[u32], out: &mut [f32]) {
        let h = self.hp.hidden;
        for (p, (&id, row)) in ids.iter().zip(out.chunks_exact_mut(h)).enumerate() {
            self.tok_embd.row_f32(id as usize, row);
            let pe = &self.pos_embd[p * h..(p + 1) * h];
            for ((o, &a), &b) in row.iter_mut().zip(pe).zip(&self.type0) {
                *o += a + b;
            }
        }
    }

    /// Bytes the GPU holds for the layer weights (matrices + vectors).
    pub fn device_weight_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                [&l.qkv, &l.o, &l.up, &l.down].iter().map(|m| m.device_bytes()).sum::<usize>()
                    + 4 * (l.qkv_b.len() + l.o_b.len() + l.up_b.len() + l.down_b.len() + 4 * l.ln1_g.len())
            })
            .sum::<usize>()
            + 8 * self.hp.hidden
    }
}
