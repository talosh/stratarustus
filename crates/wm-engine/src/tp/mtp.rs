//! E078: the MTP drafter on the GPU (opt-in, `WM_MTP=<mtp-rt dir>`; CPU reference: `wm_ref::mtp`). It runs on
//! card 0 from the trunk's final residual streams (card 0 holds the full h after every exchange) and proposes
//! tokens for exact verify windows: a draft is only kept when the trunk's own greedy choice equals it, so the
//! drafter never changes the output, only the speed.
//!
//! Cache index = the trunk position p of the h row; the step at p reads (h_p, x_{p+1}) and its head predicts
//! x_{p+2}. Chained drafts feed the step's own residual back with the draft token at p + 1, p + 2, ...; those
//! speculative cache entries are rewritten by the true rows later (attention at q reads entries 0..=q only).

use super::*;

pub(crate) struct Mtp {
    fc_emb: DevMat,
    fc_hidden: DevMat,
    w_en: DeviceBuffer<f32>,
    w_hn: DeviceBuffer<f32>,
    attn_gr: Gr,
    mlp_gr: Gr,
    mix_gr: Gr,
    q: DevMat,
    k: DevMat,
    v: DevMat,
    o: DevMat,
    q_norm: DeviceBuffer<f32>,
    k_norm: DeviceBuffer<f32>,
    router: DevMat,
    sh_inp: DevMat,
    sh_gate: DevMat,
    sh_up: DevMat,
    sh_down: DevMat,
    experts: DeviceBuffer<u8>,
    blob: usize,
    ff: usize,
    n_exp: usize,
    n_used: usize,
    head: DevMat,
    dvocab: Vec<u32>,
    pub bytes: usize,
}

pub(crate) struct MtpState {
    sc: Scratch,
    kv: cu::AttnDevState,
    hin: DeviceBuffer<f32>,
    hn: DeviceBuffer<f32>,
    h2: DeviceBuffer<f32>,
    en: DeviceBuffer<f32>,
    e2: DeviceBuffer<f32>,
    qx8: Qx,
}

/// Where a step's input residual comes from.
#[derive(Clone, Copy)]
pub(crate) enum Src {
    /// the single-token scratch (after `forward` / `forward_greedy`)
    Single,
    /// row i of the last verify / prefill window
    Win(usize),
    /// the previous MTP step's own residual (chained drafts)
    Chain,
}

impl Mtp {
    pub(crate) fn load(files: &[GgufFile], dir: &str, dev: i32, reference: &wm_ref::Model) -> R<Self> {
        let w = wm_ref::mtp::MtpWeights::load(dir)?;
        cu::set_device(dev).map_err(e)?;
        let planes = std::env::var("WM_Q8_PLANES").as_deref() == Ok("1");
        let gr_planes = std::env::var("WM_GR_PLANES").as_deref() != Ok("0");
        let mut bytes = 0usize;
        let mut dm = |n: &str| -> R<DevMat> {
            let (ty, rows, cols, b) = w.tensor(n)?;
            let m = if ty == dequant::Q8_0 && planes {
                DevMat::Q8Planes(cu::Q8Planes::from_gguf(b).map_err(e)?, rows, cols)
            } else {
                DevMat::from_raw(b, ty, rows, cols)?
            };
            bytes += m.bytes();
            Ok(m)
        };
        let f32v = |n: &str| -> R<Vec<f32>> {
            let (ty, rows, cols, b) = w.tensor(n)?;
            let mut v = vec![0f32; rows * cols];
            dequant_row(ty, b, &mut v);
            Ok(v)
        };
        let dev_f = |n: &str| -> R<DeviceBuffer<f32>> { DeviceBuffer::from_slice(&f32v(n)?).map_err(e) };
        // hyper-connection projections are bf16 here; the GR kernels take Q8_0 (planes or native): requantise
        let q8 = |n: &str| -> R<Vec<u8>> {
            let (_, rows, cols, _) = w.tensor(n)?;
            let v = f32v(n)?;
            let mut out = vec![];
            for r in 0..rows {
                wm_cpu::q8_0::quantize_row(&v[r * cols..(r + 1) * cols], &mut out);
            }
            Ok(out)
        };
        let gr = |p: &str, inject: bool| -> R<Gr> {
            let pk = |b: Vec<u8>| if gr_planes { cu::q8_planes_pack(&b) } else { b };
            Ok(Gr {
                norm: dev_f(&format!("{p}.hc_norm.weight"))?,
                down: DeviceBuffer::from_slice(&pk(q8(&format!("{p}.input_mix_weight_down.weight"))?)).map_err(e)?,
                up: DeviceBuffer::from_slice(&pk(q8(&format!("{p}.input_mix_weight_up.weight"))?)).map_err(e)?,
                inject: if inject { Some(DeviceBuffer::from_slice(&q8(&format!("{p}.block_inject_weight.weight"))?).map_err(e)?) } else { None },
                planes: gr_planes,
            })
        };
        let (attn_gr, mlp_gr, mix_gr) = (gr("attn_hyper_connection", true)?, gr("mlp_hyper_connection", true)?, gr("hyper_connection_mixer", false)?);
        let (eb, blob, n_exp, ff) = w.experts();
        let experts = DeviceBuffer::from_slice(eb).map_err(e)?;
        // draft head: the trunk head's rows of the draft vocabulary (all rows if the subset is absent)
        let dvocab: Vec<u32> = if w.dvocab.is_empty() { (0..reference.n_vocab as u32).collect() } else { w.dvocab.clone() };
        let mut ranges: Vec<Range<usize>> = vec![];
        for &t in &dvocab {
            let t = t as usize;
            match ranges.last_mut() {
                Some(l) if l.end == t => l.end += 1,
                _ => ranges.push(t..t + 1),
            }
        }
        let head = DevMat::shard(files, "output.weight", Some(&ranges), None)?;
        let m = Mtp {
            fc_emb: dm("fc_embedding.weight")?,
            fc_hidden: dm("fc_hidden.weight")?,
            q: dm("self_attn.q_proj.weight")?,
            k: dm("self_attn.k_proj.weight")?,
            v: dm("self_attn.v_proj.weight")?,
            o: dm("self_attn.o_proj.weight")?,
            router: dm("mlp.gate.weight")?,
            sh_inp: dm("mlp.shared_expert_gate.weight")?,
            sh_gate: dm("mlp.shared_expert.gate_proj.weight")?,
            sh_up: dm("mlp.shared_expert.up_proj.weight")?,
            sh_down: dm("mlp.shared_expert.down_proj.weight")?,
            w_en: dev_f("pre_fc_norm_embedding.weight")?,
            w_hn: dev_f("pre_fc_norm_hidden.weight")?,
            q_norm: dev_f("self_attn.q_norm.weight")?,
            k_norm: dev_f("self_attn.k_norm.weight")?,
            bytes: bytes + experts.len() + head.bytes() + attn_gr.bytes() + mlp_gr.bytes() + mix_gr.bytes(),
            attn_gr,
            mlp_gr,
            mix_gr,
            experts,
            blob,
            ff,
            n_exp,
            n_used: reference.n_used(),
            head,
            dvocab,
        };
        if m.ff > 512 || m.n_used > 8 || m.router.rows() != m.n_exp {
            return Err(format!("mtp: unsupported shape ff {} k {} router rows {}", m.ff, m.n_used, m.router.rows()));
        }
        eprintln!("mtp: drafter on device {dev}: {:.0} MiB, draft vocabulary {}", m.bytes as f64 / 1048576.0, m.dvocab.len());
        Ok(m)
    }
}

impl MtpState {
    pub(crate) fn new(m: &Mtp) -> R<Self> {
        let nb = |n: usize| DeviceBuffer::<f32>::new(n).map_err(e);
        Ok(MtpState {
            sc: Scratch::new(m.n_exp, 8 * m.ff, [1, 1, 1], Some(m.head.rows()))?,
            kv: cu::AttnDevState::new().map_err(e)?,
            hin: nb(H)?,
            hn: nb(H)?,
            h2: nb(H)?,
            en: nb(D)?,
            e2: nb(D)?,
            qx8: Qx::new(H)?,
        })
    }
}

impl<'a> TpEngine<'a> {
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// One drafter step at cache index `pos` from the residual at `src` and the next token `token`; `head`: return
    /// the draft for x_{pos+2}. Ends with a stream sync (the next host uploads may reuse the inputs).
    pub(crate) fn mtp_step(&self, st: &mut TpState, src: Src, token: u32, pos: usize, head: bool) -> R<Option<u32>> {
        let m = self.mtp.as_ref().ok_or("no MTP drafter (WM_MTP)")?;
        assert!(pos < cu::ATTN_MAX_CTX);
        cu::set_device(self.devs[0]).map_err(e)?;
        let TpState { sc, win, mtp, .. } = st;
        let ms = mtp.as_mut().ok_or("no MTP state")?;
        match src {
            Src::Single => cu::copy_f32(&mut ms.hin, &sc[0].h, H),
            Src::Win(i) => cu::copy_f32(&mut ms.hin, &window::win_h(win.as_ref().ok_or("no window")?).slice(i * H, H), H),
            Src::Chain => cu::copy_f32(&mut ms.hin, &ms.sc.h, H),
        }
        .map_err(e)?;
        let s = &mut ms.sc;
        // inputs: fc_hidden(rms(h) * w_h) per stream + fc_emb(rms(emb) * w_e)
        cu::mtp_rms_norm(&ms.hin, &m.w_hn, &mut ms.hn, H, EPS).map_err(e)?;
        ms.qx8.set(&ms.hn, H)?;
        m.fc_hidden.mvq_t(&ms.hn, &ms.qx8, &mut ms.h2, 4)?;
        s.emb.copy_from(&self.reference.embedding(token)).map_err(e)?;
        s.pos.copy_from(&[pos as i32]).map_err(e)?;
        cu::mtp_rms_norm(&s.emb, &m.w_en, &mut ms.en, D, EPS).map_err(e)?;
        s.qx.set(&ms.en, D)?;
        m.fc_emb.mvq(&ms.en, &s.qx, &mut ms.e2)?;
        cu::mtp_bcast_add(&mut s.h, &ms.h2, &ms.e2).map_err(e)?;
        // attention block (own KV cache, 16 q / 2 kv heads)
        let g = &m.attn_gr;
        cu::hc_gated_residual_p(&s.h, &g.norm, &g.down, &g.up, g.inject.as_ref(), &mut s.hc, &mut s.x, 1, EPS, g.planes).map_err(e)?;
        s.qx.set(&s.x, D)?;
        m.q.mvq(&s.x, &s.qx, &mut s.big)?;
        m.k.mvq(&s.x, &s.qx, &mut s.k)?;
        m.v.mvq(&s.x, &s.qx, &mut s.v)?;
        cu::attn_decode_at(&s.big, &s.k, &s.v, &m.q_norm, &m.k_norm, &mut ms.kv, &mut s.mid, &s.pos, self.rope_dims, self.rope_base, EPS).map_err(e)?;
        s.qx.set(&s.mid, m.o.k())?;
        m.o.mvq(&s.mid, &s.qx, &mut s.o)?;
        cu::hc_inject(&mut s.h, &s.o, &s.hc.inj).map_err(e)?;
        // MoE block: top-k of the routed Q8_0 experts + the sigmoid-gated shared expert
        let g = &m.mlp_gr;
        cu::hc_gated_residual_p(&s.h, &g.norm, &g.down, &g.up, g.inject.as_ref(), &mut s.hc, &mut s.x, 1, EPS, g.planes).map_err(e)?;
        m.router.mv(&s.x, &mut s.logits_r)?;
        cu::moe_route(&s.logits_r, m.n_exp, m.n_used, &mut s.ids, &mut s.wts).map_err(e)?;
        s.qx.set(&s.x, D)?;
        cu::mtp_gate_up_q8(&m.experts, m.blob, &s.ids, &s.qx.q, &s.qx.d, &mut s.act, m.ff, m.n_used).map_err(e)?;
        cu::mtp_down_q8(&m.experts, m.blob, &s.ids, &s.wts, &s.act, &mut s.y, m.ff, m.n_used).map_err(e)?;
        m.sh_inp.mv(&s.x, &mut s.gl)?;
        m.sh_gate.mvq(&s.x, &s.qx, &mut s.g)?;
        m.sh_up.mvq(&s.x, &s.qx, &mut s.u)?;
        let sff = m.sh_gate.rows();
        cu::swiglu(&s.g, &s.u, &mut s.a, sff).map_err(e)?;
        s.qx.set(&s.a, sff)?;
        m.sh_down.mvq(&s.a, &s.qx, &mut s.o)?;
        cu::gated_add(&mut s.y, &s.o, &s.gl, D).map_err(e)?;
        cu::hc_inject(&mut s.h, &s.y, &s.hc.inj).map_err(e)?;
        let mut draft = None;
        if head {
            let g = &m.mix_gr;
            cu::hc_gated_residual_p(&s.h, &g.norm, &g.down, &g.up, None, &mut s.hc, &mut s.x, 1, EPS, g.planes).map_err(e)?;
            s.qx.set(&s.x, D)?;
            let lg = s.logits.as_mut().unwrap();
            m.head.mvq(&s.x, &s.qx, lg)?;
            cu::argmax_shard(lg, m.head.rows(), &mut s.am).map_err(e)?;
        }
        cu::stream_synchronize().map_err(e)?;
        if head {
            let v = s.am.to_vec().map_err(e)?;
            draft = Some(m.dvocab[cu::argmax_combine(&[([v[0], v[1], v[2]], 0)])]);
        }
        Ok(draft)
    }

    /// After `prefill_window` of `tokens` (rows at st.pos - t ..): the drafter's cache entries for those rows;
    /// `next` = the token after the last row.
    pub fn mtp_prefill_rows(&self, st: &mut TpState, tokens: &[u32], next: u32) -> R<()> {
        let t = tokens.len();
        let pos0 = st.pos - t;
        for i in 0..t {
            let nt = if i + 1 < t { tokens[i + 1] } else { next };
            self.mtp_step(st, Src::Win(i), nt, pos0 + i, false)?;
        }
        Ok(())
    }

    /// Drafts for the next window, after the trunk accepted `keep` rows of a window starting with `toks` (or, with
    /// `keep == 0`, after a single-token forward) and chose `next`. Up to `depth` chained drafts (fewer near the
    /// context limit).
    pub fn mtp_drafts(&self, st: &mut TpState, toks: &[u32], keep: usize, next: u32, depth: usize) -> R<Vec<u32>> {
        let mut d = vec![];
        let last = st.pos - 1;
        if last + 1 >= cu::ATTN_MAX_CTX {
            return Ok(d);
        }
        let first = if keep == 0 {
            self.mtp_step(st, Src::Single, next, last, true)?
        } else {
            let pos0 = st.pos - keep;
            for i in 0..keep - 1 {
                self.mtp_step(st, Src::Win(i), toks[i + 1], pos0 + i, false)?;
            }
            self.mtp_step(st, Src::Win(keep - 1), next, last, true)?
        };
        d.push(first.unwrap());
        while d.len() < depth && last + d.len() + 1 < cu::ATTN_MAX_CTX {
            let p = self.mtp_step(st, Src::Chain, *d.last().unwrap(), last + d.len(), true)?;
            d.push(p.unwrap());
        }
        Ok(d)
    }
}
