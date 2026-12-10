//! CPU reference of the Qwen4 MTP draft block (E077), from the `mtp-rt` runtime files (upstream `core/mtp.cpp`
//! format: `dense.txt` / `dense.bin`, `experts.txt` / `experts.bin`, `draft_vocab.bin`). Used to measure draft
//! acceptance offline before any GPU port. Drafts only steer exact verification, so this block need not match
//! upstream bit for bit: acceptance is the measure.
//!
//! One step at MTP cache index `pos`, from the trunk's final residual streams R_p [4][2048] (before the output
//! mixer) and the embedding of the next token x_{p+1}:
//!   e = fc_emb(rms(emb) * w_e);  R[s] = fc_hidden(rms(R_p) * w_h)[s] + e   (one RMS over all 8192)
//!   attention block: x, inj = GR_attn(R); R += o_proj(attn(x)) * inj   (16 q / 2 kv heads, own KV cache)
//!   MoE block: x, inj = GR_mlp(R); R += (sum_k w_k expert_k(x) + sigmoid(g . x) shared(x)) * inj
//!   head: x = GR_mix(R) (no inject); logits = head(x)
//! The new R and the draft token feed the next chained step.

use super::*;
use std::collections::HashMap;

pub struct MtpWeights {
    dense: Vec<u8>,
    experts: Vec<u8>,
    meta: HashMap<String, (u32, usize, usize, usize, usize)>, // type, rows, cols, offset, bytes
    blob: usize,
    n_expert: usize,
    ff: usize,
    /// draft vocabulary subset (token ids), empty if absent
    pub dvocab: Vec<u32>,
    /// E077 variants: add 1 to the pre-fc norm weights; RoPE at pos + rope_shift
    pub norm_plus1: bool,
    pub rope_shift: usize,
}

fn ty_of(s: &str) -> Result<u32, String> {
    Ok(match s {
        "f32" => wm_cpu::dequant::F32,
        "bf16" => wm_cpu::dequant::BF16,
        "q8_0" => wm_cpu::dequant::Q8_0,
        _ => return Err(format!("mtp: unsupported type {s}")),
    })
}

impl MtpWeights {
    pub fn load(dir: &str) -> Result<Self, String> {
        let rd = |f: &str| std::fs::read(format!("{dir}/{f}")).map_err(|e| format!("{dir}/{f}: {e}"));
        let txt = String::from_utf8(rd("dense.txt")?).map_err(|e| e.to_string())?;
        let mut meta = HashMap::new();
        for l in txt.lines().filter(|l| !l.trim().is_empty()) {
            let f: Vec<&str> = l.split_whitespace().collect();
            let p = |i: usize| f[i].parse::<usize>().map_err(|e| format!("dense.txt: {l}: {e}"));
            meta.insert(f[0].to_string(), (ty_of(f[1])?, p(2)?, p(3)?, p(4)?, p(5)?));
        }
        let et = String::from_utf8(rd("experts.txt")?).map_err(|e| e.to_string())?;
        let kv: HashMap<&str, &str> = et.lines().filter_map(|l| l.split_once(' ')).collect();
        let g = |k: &str| kv.get(k).ok_or(format!("experts.txt: no {k}"))?.trim().parse::<usize>().map_err(|e| e.to_string());
        if kv.get("format").map(|s| s.trim()) != Some("native") || g("gu_type")? != 8 || g("d_type")? != 8 {
            return Err("mtp: experts.txt: only native Q8_0 experts supported".into());
        }
        let dv = rd("draft_vocab.bin").unwrap_or_default();
        Ok(MtpWeights {
            dense: rd("dense.bin")?,
            experts: rd("experts.bin")?,
            meta,
            blob: g("blob_bytes")?,
            n_expert: g("n_expert")?,
            ff: g("n_ff")?,
            dvocab: dv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            norm_plus1: false,
            rope_shift: 0,
        })
    }
    /// A dense tensor: (ggml type, rows, cols, bytes).
    pub fn tensor(&self, name: &str) -> Result<(u32, usize, usize, &[u8]), String> {
        let &(ty, rows, cols, off, bytes) = self.meta.get(name).ok_or(format!("mtp: no tensor {name}"))?;
        Ok((ty, rows, cols, &self.dense[off..off + bytes]))
    }
    /// The expert blobs: (bytes, blob bytes, n_expert, n_ff).
    pub fn experts(&self) -> (&[u8], usize, usize, usize) {
        (&self.experts, self.blob, self.n_expert, self.ff)
    }
    fn mat(&self, name: &str) -> Mat<'_> {
        let &(ty, rows, cols, off, bytes) = self.meta.get(name).unwrap_or_else(|| panic!("mtp: no tensor {name}"));
        Mat { data: &self.dense[off..off + bytes], ty, k: cols, rows }
    }
    fn vecf(&self, name: &str) -> Vec<f32> {
        let m = self.mat(name);
        let mut v = vec![0f32; m.rows * m.k];
        dequant_row(m.ty, m.data, &mut v);
        v
    }
    fn gr(&self, p: &str, inject: bool) -> GatedResidual<'_> {
        GatedResidual {
            norm: self.vecf(&format!("{p}.hc_norm.weight")),
            down: self.mat(&format!("{p}.input_mix_weight_down.weight")),
            up: self.mat(&format!("{p}.input_mix_weight_up.weight")),
            inject: inject.then(|| self.mat(&format!("{p}.block_inject_weight.weight"))),
        }
    }
    /// Expert e's (gate [ff][2048], up [ff][2048], down [2048][ff]), Q8_0.
    fn expert(&self, e: usize) -> (Mat<'_>, Mat<'_>, Mat<'_>) {
        let b = &self.experts[e * self.blob..(e + 1) * self.blob];
        let gu = row_bytes(wm_cpu::dequant::Q8_0, D) * self.ff;
        let q8 = wm_cpu::dequant::Q8_0;
        (
            Mat { data: &b[..gu], ty: q8, k: D, rows: self.ff },
            Mat { data: &b[gu..2 * gu], ty: q8, k: D, rows: self.ff },
            Mat { data: &b[2 * gu..2 * gu + row_bytes(q8, self.ff) * D], ty: q8, k: self.ff, rows: D },
        )
    }
}

/// One MTP step (see the module docs). Appends this step's K / V to `kv` (whose length must be `pos` entries).
/// Returns (the new residual streams [8192], logits over the full vocabulary).
pub fn mtp_step(m: &Model, w: &MtpWeights, kv: &mut KvCache, r_in: &[f32], token: u32, pos: usize) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(r_in.len(), H);
    let plus = |mut v: Vec<f32>| {
        if w.norm_plus1 {
            v.iter_mut().for_each(|x| *x += 1.0);
        }
        v
    };
    let emb = m.embedding(token);
    let en = rms_grouped(&emb, &plus(w.vecf("pre_fc_norm_embedding.weight")), D);
    let e2 = matvec(&w.mat("fc_embedding.weight"), &en);
    let hn = rms_grouped(r_in, &plus(w.vecf("pre_fc_norm_hidden.weight")), H);
    let fh = w.mat("fc_hidden.weight");
    let mut r = vec![0f32; H];
    for s in 0..HC {
        let h2 = matvec(&fh, &hn[s * D..(s + 1) * D]);
        for d in 0..D {
            r[s * D + d] = h2[d] + e2[d];
        }
    }
    // attention block
    let (x, inj) = gated_residual(&w.gr("attn_hyper_connection", true), &r);
    let inj = inj.unwrap();
    let o = attn_core_at(
        &w.vecf("self_attn.q_norm.weight"),
        &w.vecf("self_attn.k_norm.weight"),
        &matvec(&w.mat("self_attn.q_proj.weight"), &x),
        &matvec(&w.mat("self_attn.k_proj.weight"), &x),
        &matvec(&w.mat("self_attn.v_proj.weight"), &x),
        pos,
        pos + w.rope_shift,
        m.rope_dims,
        m.rope_base,
        kv,
    );
    let o = matvec(&w.mat("self_attn.o_proj.weight"), &o);
    for s in 0..HC {
        for d in 0..D {
            r[s * D + d] += o[d] * inj[s];
        }
    }
    // MoE block
    let (x, inj) = gated_residual(&w.gr("mlp_hyper_connection", true), &r);
    let inj = inj.unwrap();
    let chosen = route(&matvec(&w.mat("mlp.gate.weight"), &x), m.n_used);
    let mut y = vec![0f64; D];
    for &(ei, wt) in &chosen {
        assert!(ei < w.n_expert);
        let (gm, um, dm) = w.expert(ei);
        let g = matvec(&gm, &x);
        let u = matvec(&um, &x);
        let a: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
        let dv = matvec(&dm, &a);
        for i in 0..D {
            y[i] += wt as f64 * dv[i] as f64;
        }
    }
    let sgw = w.vecf("mlp.shared_expert_gate.weight");
    let sg = sigmoid(sgw.iter().zip(&x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32);
    let g = matvec(&w.mat("mlp.shared_expert.gate_proj.weight"), &x);
    let u = matvec(&w.mat("mlp.shared_expert.up_proj.weight"), &x);
    let a: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
    let sd = matvec(&w.mat("mlp.shared_expert.down_proj.weight"), &a);
    for s in 0..HC {
        for d in 0..D {
            r[s * D + d] += (y[d] as f32 + sg * sd[d]) * inj[s];
        }
    }
    // head
    let (xo, _) = gated_residual(&w.gr("hyper_connection_mixer", false), &r);
    let logits = matvec(&m.head, &xo);
    (r, logits)
}

/// `attn_core` with the cache index `pos` and the RoPE position `rope_pos` separate (E077 variant search).
#[allow(clippy::too_many_arguments)]
fn attn_core_at(q_norm: &[f32], k_norm: &[f32], qg: &[f32], kk: &[f32], vv: &[f32], pos: usize, rope_pos: usize, rope_dims: usize, rope_base: f32, kv: &mut KvCache) -> Vec<f32> {
    let (nh, nkv, hd) = (16usize, 2usize, 256usize);
    assert_eq!(kv.k.len(), pos * nkv * hd, "MTP KV cache length must equal pos");
    let mut kk = kk.to_vec();
    let mut qs = vec![0f32; nh * hd];
    let mut gate = vec![0f32; nh * hd];
    for h in 0..nh {
        qs[h * hd..(h + 1) * hd].copy_from_slice(&qg[h * 2 * hd..h * 2 * hd + hd]);
        gate[h * hd..(h + 1) * hd].copy_from_slice(&qg[h * 2 * hd + hd..(h + 1) * 2 * hd]);
        let n = rms_grouped(&qs[h * hd..(h + 1) * hd], q_norm, hd);
        qs[h * hd..(h + 1) * hd].copy_from_slice(&n);
        rope(&mut qs[h * hd..(h + 1) * hd], rope_pos, rope_dims, rope_base);
    }
    for h in 0..nkv {
        let n = rms_grouped(&kk[h * hd..(h + 1) * hd], k_norm, hd);
        kk[h * hd..(h + 1) * hd].copy_from_slice(&n);
        rope(&mut kk[h * hd..(h + 1) * hd], rope_pos, rope_dims, rope_base);
    }
    kv.k.extend_from_slice(&kk);
    kv.v.extend_from_slice(vv);
    let n_ctx = pos + 1;
    let scale = 1.0 / (hd as f64).sqrt();
    let mut o = vec![0f32; nh * hd];
    for h in 0..nh {
        let g = h / (nh / nkv);
        let qh = &qs[h * hd..(h + 1) * hd];
        let sc: Vec<f64> = (0..n_ctx)
            .map(|p| {
                let kp = &kv.k[(p * nkv + g) * hd..(p * nkv + g + 1) * hd];
                qh.iter().zip(kp).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() * scale
            })
            .collect();
        let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = sc.iter().map(|&s| (s - mx).exp()).collect();
        let z: f64 = e.iter().sum();
        for d in 0..hd {
            let mut acc = 0f64;
            for p in 0..n_ctx {
                acc += e[p] * kv.v[(p * nkv + g) * hd + d] as f64;
            }
            o[h * hd + d] = (acc / z) as f32 * sigmoid(gate[h * hd + d]);
        }
    }
    o
}
