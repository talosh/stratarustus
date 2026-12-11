//! A4 chunked prefill (H2): prompt rows in chunks of up to `WM_PREFILL_CHUNK` (default 256) rows, without logits.
//!
//! Weight-heavy steps run as GEMMs over the whole chunk, so each weight is read once per chunk:
//! - dense Q8 projections: DP4A GEMM on the same int8 activations as decode;
//! - routed experts: grouped by expert, Q6_K x f32;
//! - PLE projections and the router: f32 GEMM;
//! - shared expert: SwiGLU GEMM.
//! The rest still runs in sub-batches of up to 8 rows with the window kernels:
//! - attention (sub-batches of 8);
//! - GDN (row by row, on the live state).
//! Results equal the window path up to f32 summation order (not bitwise): judged by KL against wm-ref.
//! `WM_PREFILL=window` reverts to the E066 window prefill.
use super::*;

/// A3 / E093: rows per QSA call in the chunked prefill (the many-row attention kernels start at 32)
const QSA_ROWS: usize = 64;

pub(crate) struct PfState {
    cap: usize,
    sc: Vec<PrefillScratch>,
    ar: cu::Allreduce2,
    offs: Vec<DeviceBuffer<i32>>, // [257]
    perm: Vec<DeviceBuffer<i32>>, // [cap * 8]
    inj: Vec<DeviceBuffer<f32>>,  // [cap][4] the GatedResidual inject weights of the chunk
    gr: Vec<cu::GrChunk>,
    /// A3: QSA selection scratch for sub-batches of 8 rows (capacity past ATTN_MAX_CTX)
    qsa: Vec<Option<cu::QsaScratch>>,
    /// E095: many-row dense attention scratch
    dense: Vec<Option<cu::QsaScratch>>,
    stage_x: Vec<f32>,
    stage_e: Vec<f32>,
}

struct PrefillScratch {
    cap: usize,
    h: DeviceBuffer<f32>,
    x: DeviceBuffer<f32>,
    o: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    // The mixer uses the leading rows for packed projections and core outputs.
    // The MoE down projection later reuses the allocation for its per-pair outputs.
    work: DeviceBuffer<f32>,
    a: DeviceBuffer<f32>,
    logits_r: DeviceBuffer<f32>,
    ids: DeviceBuffer<i32>,
    wts: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    hc: cu::HcScratch,
    qx: Qx,
    emb: DeviceBuffer<f32>,
    pos: DeviceBuffer<i32>,
}

impl PrefillScratch {
    fn new(layer: &TpLayer, cap: usize) -> R<Self> {
        let rows = |n| DeviceBuffer::<f32>::new(cap * n).map_err(e);
        Ok(Self {
            cap,
            h: rows(H)?,
            x: rows(D)?,
            o: rows(D)?,
            y: rows(D)?,
            work: rows(8 * D)?,
            a: rows(layer.sh_gate.rows())?,
            logits_r: rows(layer.router.rows())?,
            ids: DeviceBuffer::new(cap * 8).map_err(e)?,
            wts: rows(8)?,
            act: rows(8 * layer.ff)?,
            hc: cu::HcScratch::new().map_err(e)?,
            qx: Qx::new(cap * 4096)?,
            emb: rows(D)?,
            pos: DeviceBuffer::new(cap).map_err(e)?,
        })
    }
}

pub(super) fn chunk_rows() -> usize {
    std::env::var("WM_PREFILL_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(256usize).clamp(8, 1024)
}

impl<'a> TpEngine<'a> {
    pub(crate) fn chunked_prefill_on(&self) -> bool {
        if std::env::var("WM_PREFILL").as_deref() == Ok("window")
            || matches!(std::env::var("WM_ACT").as_deref(), Ok("f32" | "x2" | "x3"))
            || self.reference.n_used() != 8
            || self.reference.n_expert() != 256
        {
            return false;
        }
        let gemm = |m: &DevMat| matches!(m, DevMat::F32(..))
            || matches!(m, DevMat::Q8Planes(_, _, k) if k % 64 == 0);
        self.layers.iter().flatten().all(|l| {
            let mixer = match &l.mixer {
                Mixer::GdnPacked { proj, out, .. } | Mixer::AttnPacked { proj, out, .. } =>
                    gemm(proj) && gemm(out),
                _ => false,
            };
            mixer && l.padded && l.router.rows() == 257 && gemm(&l.router)
                && matches!((&l.sh_gate, &l.sh_up), (DevMat::Q8Planes(_, _, k), DevMat::Q8Planes(..)) if k % 64 == 0)
                && gemm(&l.sh_down)
                && l.ple.as_ref().is_none_or(|p| matches!((&p.key, &p.value), (DevMat::F32(..), DevMat::F32(..))))
        })
    }

    fn pf_state(&self, st: &mut TpState, cap: usize) -> R<()> {
        if st.pf.as_ref().is_some_and(|p| p.cap >= cap) {
            return Ok(());
        }
        st.pf = None;
        let (mut sc, mut offs, mut perm, mut inj, mut gr, mut qsa, mut dense) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            sc.push(PrefillScratch::new(&self.layers[0][c], cap)?);
            offs.push(DeviceBuffer::new(257).map_err(e)?);
            perm.push(DeviceBuffer::new(cap * 8).map_err(e)?);
            inj.push(DeviceBuffer::new(cap * 4).map_err(e)?);
            gr.push(cu::GrChunk::new(cap).map_err(e)?);
            dense.push(if std::env::var("WM_ATTN_DENSE").as_deref() != Ok("0") { Some(cu::QsaScratch::new(cu::ATTN_MAX_CTX, QSA_ROWS, 8).map_err(e)?) } else { None });
            qsa.push(if st.cap > cu::ATTN_MAX_CTX { Some(cu::QsaScratch::new(st.cap, QSA_ROWS, 8).map_err(e)?) } else { None });
        }
        st.pf = Some(PfState { cap, sc, ar: cu::Allreduce2::new(self.devs, cap * D).map_err(e)?, offs, perm, inj, gr, qsa, dense, stage_x: vec![], stage_e: vec![] });
        Ok(())
    }

    /// Feed `tokens` (consecutive prompt rows, any count) without logits; state and position advance as
    /// `prefill_window` would. `next` is the token after them (the MTP drafter's input for the last row).
    pub(crate) fn prefill_chunks(&self, st: &mut TpState, tokens: &[u32], next: u32) -> R<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        if tokens.len() > st.cap.saturating_sub(st.pos) {
            return Err(format!("context limit {}", st.cap));
        }
        let cap = chunk_rows().min(tokens.len());
        self.pf_state(st, cap)?;
        let mut off = 0;
        while off < tokens.len() {
            let n = (tokens.len() - off).min(cap);
            let c = &tokens[off..off + n];
            let nx = tokens.get(off + n).copied().unwrap_or(next);
            self.prefill_chunk(st, c, nx)?;
            off += n;
        }
        Ok(())
    }

    fn prefill_chunk(&self, st: &mut TpState, tokens: &[u32], next: u32) -> R<()> {
        let t = tokens.len();
        let pos0 = st.pos;
        // host side: embeddings, PLE rows, positions (as prepare_window_sync)
        {
            let p = st.pf.as_mut().unwrap();
            p.stage_x.clear();
            p.stage_e.clear();
            p.stage_e.resize(t * D, 0.0);
            let mut pv = Vec::with_capacity(t);
            for (j, &tok) in tokens.iter().enumerate() {
                st.ple.push_token(tok);
                st.ple.pos = pos0 + j;
                p.stage_x.extend_from_slice(&self.reference.embedding(tok));
                if let Some(em) = (0..self.layers.len()).find_map(|li| wm_ref::ple_embedding(&self.reference, li, &st.ple)) {
                    p.stage_e[j * D..j * D + em.len()].copy_from_slice(&em);
                }
                pv.push((pos0 + j) as i32);
            }
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                let sc = &mut p.sc[c];
                sc.x.slice_mut(0, t * D).copy_from(&p.stage_x).map_err(e)?;
                sc.emb.slice_mut(0, t * D).copy_from(&p.stage_e).map_err(e)?;
                sc.pos.slice_mut(0, t).copy_from(&pv).map_err(e)?;
                cu::expand_streams(&mut sc.h, &sc.x, t).map_err(e)?;
            }
        }
        let k = self.reference.n_used();
        let ne = self.reference.n_expert();
        for (li, pair) in self.layers.iter().enumerate() {
            let p = st.pf.as_mut().unwrap();
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                let (l, sc, ls) = (&pair[c], &mut p.sc[c], &mut st.layers[li][c]);
                if let (Some(pb), Some(ps)) = (&l.ple, ls.ple.as_mut()) {
                    let (kr, vr) = (pb.key.rows(), pb.value.rows());
                    let mut key = sc.work.slice_mut(0, t * kr);
                    gemm_any(&pb.key, &sc.emb, &mut sc.qx, &mut key, t, false)?;
                    gemm_any(&pb.value, &sc.emb, &mut sc.qx, &mut sc.o, t, false)?;
                    for j in 0..t {
                        cu::ple_at(&pb.w, ps, &key.slice(j * kr, kr), &sc.o.slice(j * vr, vr), &mut sc.h.slice_mut(j * H, H), &sc.pos.slice(j, 1), EPS).map_err(e)?;
                    }
                }
                gr_chunk(&l.attn_hc, sc, &mut p.gr[c], &mut p.inj[c], t)?;
                self.mixer_chunk(l, ls, sc, p.qsa[c].as_mut(), p.dense[c].as_mut(), t)?;
            }
            {
                let (a, b) = p.sc.split_at_mut(1);
                p.ar.run(&mut a[0].o, &mut b[0].o, t * D).map_err(e)?;
            }
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                let (l, sc) = (&pair[c], &mut p.sc[c]);
                cu::hc_inject_rows(&mut sc.h, &sc.o, &p.inj[c], t).map_err(e)?;
                gr_chunk(&l.ffn_hc, sc, &mut p.gr[c], &mut p.inj[c], t)?;
                moe_chunk(l, sc, &mut p.offs[c], &mut p.perm[c], t, k, ne)?;
            }
            {
                let (a, b) = p.sc.split_at_mut(1);
                p.ar.run(&mut a[0].y, &mut b[0].y, t * D).map_err(e)?;
            }
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                let sc = &mut p.sc[c];
                cu::hc_inject_rows(&mut sc.h, &sc.y, &p.inj[c], t).map_err(e)?;
            }
        }
        st.pos = pos0 + t;
        st.ple.pos = st.pos.saturating_sub(1);
        // the drafter's cache: its rows from the chunk's residuals (card 0), in sub-batches of the window size
        if self.has_mtp() {
            self.win_state_pub(st)?;
            cu::set_device(self.devs[0]).map_err(e)?;
            let mut j0 = 0;
            while j0 < t {
                let n = (t - j0).min(window::WMAX);
                {
                    let (pf, win) = (st.pf.as_ref().unwrap(), st.win.as_mut().unwrap());
                    cu::copy_f32(window::win_h_mut(win), &pf.sc[0].h.slice(j0 * H, n * H), n * H).map_err(e)?;
                }
                let nt: Vec<u32> = (j0..j0 + n).map(|i| if i + 1 < t { tokens[i + 1] } else { next }).collect();
                self.mtp_window_rows_pub(st, &nt, pos0 + j0)?;
                j0 += n;
            }
        }
        // single-token graphs hold pointers to live buffers that did not change: they stay valid
        Ok(())
    }

    fn mixer_chunk(&self, l: &TpLayer, ls: &mut LayerState, sc: &mut PrefillScratch, mut qsa: Option<&mut cu::QsaScratch>, mut dense: Option<&mut cu::QsaScratch>, t: usize) -> R<()> {
        let (mut big, mut core) = sc.work.split_at_mut(sc.cap * H);
        match (&l.mixer, &mut ls.mix) {
            (Mixer::GdnPacked { proj, rows, w, out }, MixState::Gdn(gs)) => {
                let pr = proj.rows();
                gemm_any(proj, &sc.x, &mut sc.qx, &mut big, t, true)?;
                let [r0, r1, r2, r3] = *rows;
                let ok = out.k();
                if std::env::var("WM_GDN_SEQ").as_deref() != Ok("0") {
                    // E094: the rows in four launches (bitwise equal to the row loop)
                    let _ = r3;
                    cu::gdn_seq(w, gs, &big, pr, r0, r0 + r1, r0 + r1 + r2, &mut core, ok, t, EPS).map_err(e)?;
                } else {
                    for j in 0..t {
                        let b = j * pr;
                        let (raw, z) = (big.slice(b, r0), big.slice(b + r0, r1));
                        let (bt, al) = (big.slice(b + r0 + r1, r2), big.slice(b + r0 + r1 + r2, r3));
                        cu::gdn_step(w, gs, &raw, &z, &bt, &al, &mut core.slice_mut(j * ok, ok), EPS).map_err(e)?;
                    }
                }
                gemm_any(out, &core, &mut sc.qx, &mut sc.o, t, true)
            }
            (Mixer::AttnPacked { proj, rows, q_norm, k_norm, out }, MixState::Attn(ast)) => {
                let pr = proj.rows();
                gemm_any(proj, &sc.x, &mut sc.qx, &mut big, t, true)?;
                let [r0, r1, _] = *rows;
                let ok = out.k();
                let mut j0 = 0;
                // E095: rows that see <= ATTN_MAX_CTX tokens through the many-row kernels (`WM_ATTN_DENSE=0`: 8-row decode kernels)
                if let Some(ds) = dense.as_deref_mut() {
                    while j0 < t {
                        let n = (t - j0).min(QSA_ROWS);
                        cu::attn_dense_rows(&big.slice(j0 * pr, n * pr), r0, r0 + r1, pr, q_norm, k_norm, ast, ds, &mut core.slice_mut(j0 * ok, n * ok), ok, &sc.pos.slice(j0, n), n, self.rope_dims, self.rope_base, EPS)
                            .map_err(e)?;
                        j0 += n;
                    }
                }
                while j0 < t {
                    let n = (t - j0).min(8);
                    cu::attn_decode_rows(
                        &big.slice(j0 * pr, n * pr),
                        r0,
                        r0 + r1,
                        pr,
                        q_norm,
                        k_norm,
                        ast,
                        &mut core.slice_mut(j0 * ok, n * ok),
                        ok,
                        &sc.pos.slice(j0, n),
                        n,
                        self.rope_dims,
                        self.rope_base,
                        EPS,
                    )
                    .map_err(e)?;
                    j0 += n;
                }
                // A3: QSA keys / selection / sparse attention in sub-batches of QSA_ROWS (after every row's K/V is written)
                if let Some(qs) = qsa.as_deref_mut() {
                    let mut j0 = 0;
                    while j0 < t {
                        let n = (t - j0).min(QSA_ROWS);
                        self.qsa_attn(l, &mut ls.qsa, ast, qs, &sc.x.slice(j0 * D, n * D), &sc.pos.slice(j0, n), &big.slice(j0 * pr, n * pr), pr, &mut core.slice_mut(j0 * ok, n * ok), ok, n, true)?;
                        j0 += n;
                    }
                }
                gemm_any(out, &core, &mut sc.qx, &mut sc.o, t, true)
            }
            _ => Err("chunked prefill needs the packed planar mixers (WM_Q8_PLANES=1, WM_GDN_PACK / WM_ATTN_PACK on)".into()),
        }
    }
}

/// y [t][rows] = W x_t over a chunk: Q8 planes (DP4A GEMM; `quantize` first when x is not quantised yet), f32 (GEMM),
fn gemm_any(m: &DevMat, x: &DeviceBuffer<f32>, qx: &mut Qx, y: &mut DeviceBuffer<f32>, t: usize, quantize: bool) -> R<()> {
    let (r, k) = (m.rows(), m.k());
    match m {
        DevMat::Q8Planes(w, ..) if k % 64 == 0 => {
            if quantize {
                qx.set(x, t * k)?;
            }
            w.gemm(&qx.q, &qx.d, y, r, k, t).map_err(e)
        }
        DevMat::F32(w, ..) => cu::sgemm_f32(w, x, y, r, k, t).map_err(e),
        _ => Err("chunked prefill: unsupported matrix type (needs Q8 planes or f32)".into()),
    }
}

/// GatedResidual over the chunk: GEMM form (planes weights; `WM_PREFILL_GR=rows` reverts to sub-batches of 8).
fn gr_chunk(g: &Gr, sc: &mut PrefillScratch, s: &mut cu::GrChunk, inj: &mut DeviceBuffer<f32>, t: usize) -> R<()> {
    if !g.planes || std::env::var("WM_PREFILL_GR").as_deref() == Ok("rows") {
        return gr_rows(g, sc, inj, t);
    }
    cu::gr_chunk(&sc.h, &g.norm, &g.down, &g.up, g.inject.as_ref(), s, &mut sc.x, inj, t, EPS).map_err(e)
}

/// GatedResidual over t rows in sub-batches of 8 (the window kernels); keeps each row's inject weights in `inj`.
fn gr_rows(g: &Gr, sc: &mut PrefillScratch, inj: &mut DeviceBuffer<f32>, t: usize) -> R<()> {
    let mut j0 = 0;
    while j0 < t {
        let n = (t - j0).min(8);
        cu::hc_gated_residual_p(&sc.h.slice(j0 * H, n * H), &g.norm, &g.down, &g.up, g.inject.as_ref(), &mut sc.hc, &mut sc.x.slice_mut(j0 * D, n * D), n, EPS, g.planes)
            .map_err(e)?;
        cu::copy_f32(&mut inj.slice_mut(j0 * 4, n * 4), &sc.hc.inj, n * 4).map_err(e)?;
        j0 += n;
    }
    Ok(())
}

/// Routed + shared experts over the chunk.
#[allow(clippy::too_many_arguments)]
fn moe_chunk(l: &TpLayer, sc: &mut PrefillScratch, offs: &mut DeviceBuffer<i32>, perm: &mut DeviceBuffer<i32>, t: usize, k: usize, ne: usize) -> R<()> {
    let rr = l.router.rows();
    if rr != ne + 1 || !l.padded || k != 8 || ne != 256 {
        return Err("chunked prefill needs the merged router, 256 experts top-8 and padded experts (defaults)".into());
    }
    let ff = l.ff;
    gemm_any(&l.router, &sc.x, &mut sc.qx, &mut sc.logits_r, t, true)?;
    cu::moe_route_rows(&sc.logits_r, rr, ne, k, &mut sc.ids, &mut sc.wts, t).map_err(e)?;
    cu::moe_sort(&sc.ids, t, offs, perm).map_err(e)?;
    cu::moe_gate_up_g(&l.gate_exps, &l.up_exps, offs, perm, &sc.x, &mut sc.act, ff, D, t).map_err(e)?;
    cu::moe_down_g(&l.down_exps, offs, perm, &sc.wts, &sc.act, &mut sc.work, &mut sc.y, ff, D, k, t).map_err(e)?;
    match (&l.sh_gate, &l.sh_up) {
        (DevMat::Q8Planes(gate, rows, kk), DevMat::Q8Planes(up, ..)) if kk % 64 == 0 => {
            sc.qx.set(&sc.x, t * D)?;
            gate.gemm_swiglu(up, &sc.qx.q, &sc.qx.d, &mut sc.a, *rows, *kk, t).map_err(e)?
        }
        _ => return Err("chunked prefill needs planar shared experts (WM_Q8_PLANES=1)".into()),
    }
    gemm_any(&l.sh_down, &sc.a, &mut sc.qx, &mut sc.o, t, true)?;
    cu::gated_add_rows(&mut sc.y, &sc.o, &sc.logits_r, rr, ne, t).map_err(e)
}
