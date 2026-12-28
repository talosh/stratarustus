//! AQ4 (from NM126): one verify window for the rows of two conversations. Weight-heavy steps (GatedResiduals, projections, experts, exchanges, the
//! head) run once over all rows, the first conversation's first; recurrences, attention, PLE rings and QSA caches are each conversation's own. Rows and state
//! bits are those of separate windows (every batched kernel computes a row as its T = 1 form does; `window-test`).
//! The window runs in `a`'s scratch and exchange; `b`'s rows go there at its start and its residual rows and logits come back at its end, so all that
//! follows a window (top-k, the drafter, `window_accept`) finds them where a window of its own leaves them.
use super::window::{Head, WMAX};
use super::*;

/// What one conversation puts into a shared window.
pub struct Part<'s> {
    pub st: &'s mut TpState,
    pub tokens: &'s [u32],
    /// each row's most likely token on the cards (greedy requests), else logits only
    pub greedy: bool,
}

/// The second conversation's own steps beside the first's (default; `WM_JOINT_BESIDE=0`: behind them).
fn beside() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WM_JOINT_BESIDE").as_deref() != Ok("0"))
}

impl<'a> TpEngine<'a> {
    /// Whether these two may share windows.
    pub fn can_join(&self, a: &TpState, b: &TpState) -> bool {
        self.gdn_lazy() && window::xinj() && window::rowk() && [a, b].iter().all(|s| s.use_graph && s.mrope.is_empty() && s.img.is_none())
    }

    /// Runs the window and leaves it pending in both (`window_accept` each).
    pub fn window_two(&self, a: Part, b: Part) -> R<()> {
        let (ta, tb) = (a.tokens.len(), b.tokens.len());
        if ta == 0 || tb == 0 || ta + tb > WMAX || !self.can_join(a.st, b.st) {
            return Err(format!("no shared window of {ta} and {tb} rows"));
        }
        let mut lap = Lap::new();
        for p in [&*a.st, &*b.st] {
            if p.pos == 0 {
                return Err("a shared window needs two conversations under way".into());
            }
        }
        for (st, tokens) in [(&mut *a.st, a.tokens), (&mut *b.st, b.tokens)] {
            self.win_state(st)?;
            self.prepare_window(st, tokens)?;
        }
        lap.to(0);
        let h = |g: bool| if g { Head::Argmax } else { Head::Logits };
        let (ha, hb) = (h(a.greedy), h(b.greedy));
        let wb = b.st.win.as_ref().unwrap();
        let key = (wb.uid, ta, tb, ha, hb);
        let wa = a.st.win.as_mut().unwrap();
        wa.check_spin();
        // graphs of another conversation, or of this one before its buffers moved, are of no use any more
        wa.joint.retain(|(k, _)| k.0 == key.0);
        let g = match wa.joint.iter().position(|(k, _)| *k == key) {
            Some(i) => wa.joint.swap_remove(i).1,
            None => {
                let bst = &mut *b.st;
                self.capture_two_card(a.st, |en, st| en.joint_body(st, bst, [ta, tb], [ha, hb]))?
            }
        };
        self.launch_two_card(a.st, &g)?;
        a.st.win.as_mut().unwrap().joint.push((key, g));
        lap.to(1);
        Ok(())
    }

    /// What this conversation's rows of a shared window say: its likeliest tokens, or the `k` largest logits of each row.
    pub fn window_two_rows(&self, st: &mut TpState, t: usize, k: usize) -> R<(Vec<u32>, Vec<TopRow>)> {
        if k == 0 {
            return Ok((self.greedy_collect(st, t)?, vec![]));
        }
        for c in 0..if topk::topk_pin() { 0 } else { 2 } {
            cu::set_device(self.devs[c]).map_err(e)?;
            cu::stream_synchronize().map_err(e)?;
        }
        Ok((vec![], self.topk_collect(st, t, k, true)?))
    }

    fn joint_body(&self, a: &mut TpState, b: &mut TpState, n: [usize; 2], heads: [Head; 2]) -> R<()> {
        let (ta, t) = (n[0], n[0] + n[1]);
        let at = [0, ta];
        let (k, ne, pos0) = (self.reference.n_used(), self.reference.n_expert(), a.pos);
        let w = a.win.as_mut().unwrap();
        let wb = b.win.as_mut().unwrap();
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            cu::copy_d2d_async(&mut w.sc[c].h.slice_mut(ta * H, n[1] * H), &wb.sc[c].h.slice(0, n[1] * H)).map_err(e)?;
            cu::copy_d2d_async(&mut w.sc[c].emb.slice_mut(ta * D, n[1] * D), &wb.sc[c].emb.slice(0, n[1] * D)).map_err(e)?;
        }
        w.ar.spin_start();
        for (li, pair) in self.layers.iter().enumerate() {
            // as in `window_body`
            let put = cu::ar_put() && w.ar.is_mapped();
            let mput = put && cu::mix_put() && w.ar.linked();
            let eput = put && (w.ar.linked() || !cu::moe_join());
            let spin = mput && w.ar.spins();
            let split = w.ar.gr_splits();
            let mut done = [false; 2];
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                let x = spin.then(|| w.ar.spin_slot(c));
                let slot = x.map_or_else(|| if mput { w.ar.next_slot(c, t * D) } else { std::ptr::null_mut() }, |x| x.put);
                let (l, sc, other) = (&pair[c], &mut w.sc[c], &mut wb.sc[c]);
                let mut ls = [&mut a.layers[li][c], &mut b.layers[li][c]];
                if let Some(p) = &l.ple {
                    let (kr, vr) = (p.key.rows(), p.value.rows());
                    p.key.mvq_t(&sc.emb, &sc.qx, &mut sc.big, t)?;
                    p.value.mvq_t(&sc.emb, &sc.qx, &mut sc.o, t)?;
                    for i in 0..2 {
                        let ps = ls[i].ple.as_mut().ok_or("no PLE ring")?;
                        for j in 0..n[i] {
                            let r = at[i] + j;
                            let pos = if i == 0 { sc.pos.slice(j, 1) } else { other.pos.slice(j, 1) };
                            cu::ple_at(&p.w, ps, &sc.big.slice(r * kr, kr), &sc.o.slice(r * vr, vr), &mut sc.h.slice_mut(r * H, H), &pos, EPS).map_err(e)?;
                        }
                    }
                }
                window::gr_rows(&l.attn_hc, sc, t, split.then(|| w.ar.gr_slot(c, 2 * li, 0)))?;
                done[c] = self.joint_mixer(l, &mut ls, sc, other, n, slot, x)?;
            }
            if spin {
                self.spin_inject(w, t, true, done)?;
            } else {
                let (p, q) = w.sc.split_at_mut(1);
                let (sa, sb) = (&mut p[0], &mut q[0]);
                w.ar.run_inject_rows(&mut sa.o, &mut sb.o, &mut sa.h, &mut sb.h, &sa.hc.inj, &sb.hc.inj, t, mput).map_err(e)?;
            }
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                let l = &pair[c];
                window::gr_rows(&l.ffn_hc, &mut w.sc[c], t, split.then(|| w.ar.gr_slot(c, 2 * li + 1, 1)))?;
                let slot = if spin {
                    w.ar.spin_slot(c).put
                } else if eput {
                    w.ar.next_slot(c, t * D)
                } else {
                    std::ptr::null_mut()
                };
                self.moe_rows(l, &mut w.sc[c], t, k, ne, slot, li, c, pos0)?;
            }
            if spin {
                self.spin_inject(w, t, false, [false; 2])?;
            } else {
                let (p, q) = w.sc.split_at_mut(1);
                let (sa, sb) = (&mut p[0], &mut q[0]);
                w.ar.run_inject_rows(&mut sa.y, &mut sb.y, &mut sa.h, &mut sb.h, &sa.hc.inj, &sb.hc.inj, t, eput).map_err(e)?;
            }
        }
        let split = w.ar.gr_splits();
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            let (sc, other) = (&mut w.sc[c], &mut wb.sc[c]);
            window::gr_rows(&self.out_hc[c], sc, t, split.then(|| w.ar.gr_slot(c, 2 * self.layers.len(), 2)))?;
            sc.qx.set(&sc.x, t * D)?;
            let r = self.head[c].rows();
            let lg = sc.logits.as_mut().unwrap();
            self.head[c].mvq_t(&sc.x, &sc.qx, lg, t)?;
            for i in 0..2 {
                for j in 0..if heads[i] == Head::Argmax { n[i] } else { 0 } {
                    let am = if i == 0 { &mut sc.am } else { &mut other.am };
                    cu::argmax_shard(&lg.slice((at[i] + j) * r, r), r, &mut am.slice_mut(4 * j, 4)).map_err(e)?;
                }
            }
            cu::copy_d2d_async(&mut other.h.slice_mut(0, n[1] * H), &sc.h.slice(ta * H, n[1] * H)).map_err(e)?;
            if heads[1] == Head::Logits {
                cu::copy_d2d_async(&mut other.logits.as_mut().unwrap().slice_mut(0, n[1] * r), &lg.slice(ta * r, n[1] * r)).map_err(e)?;
            }
        }
        Ok(())
    }

    /// `mixer_rows` over the rows of both: `other` holds the second conversation's positions, control words and QSA scratch.
    #[allow(clippy::too_many_arguments)]
    fn joint_mixer(&self, l: &TpLayer, ls: &mut [&mut LayerState; 2], sc: &mut Scratch, other: &mut Scratch, n: [usize; 2], put: *mut f32, x: Option<cu::XSlot>) -> R<bool> {
        let t = n[0] + n[1];
        let at = [0, n[0]];
        match &l.mixer {
            Mixer::GdnPacked { proj: DevMat::Q8Planes(pw, pr, pk), rows: [r0, r1, r2, _], w, out: DevMat::Q8Planes(ow, or, ok) } => {
                // the second conversation's projection and core run beside the first's (each fills a small part of a card); its input codes go to its own scratch,
                // the cores' codes of both to `sc.qx` for the one output projection
                let [la, lb] = &mut *ls;
                let (MixState::Gdn(ga), MixState::Gdn(gb)) = (&mut la.mix, &mut lb.mix) else { return Err("a recurrent layer without its state".into()) };
                let one = |gs: &mut cu::GdnDevState, x: &DeviceBuffer<f32>, big: &mut DeviceBuffer<f32>, ctl: &DeviceBuffer<i32>, inp: Option<&mut Qx>, qx: &mut Qx, r: usize, m: usize| -> R<()> {
                    let own = m <= 2;
                    let mut y = big.slice_mut(r * pr, m * pr);
                    match inp {
                        Some(q) => {
                            if !own {
                                q.set(x, m * pk)?;
                            }
                            cu::gdn_proj_conv(pw, w, gs, own.then_some(x), &q.q, &q.d, &mut y, *pr, *pk, m, ctl).map_err(e)?;
                        }
                        None => {
                            if !own {
                                qx.set(x, m * pk)?;
                            }
                            cu::gdn_proj_conv(pw, w, gs, own.then_some(x), &qx.q, &qx.d, &mut y, *pr, *pk, m, ctl).map_err(e)?;
                        }
                    }
                    cu::gdn_window_lazy(w, gs, &y, *pr, *r0, r0 + r1, r0 + r1 + r2, &mut qx.q.slice_mut(r * ok, m * ok), &mut qx.d.slice_mut(r * ok / 32, m * ok / 32), m, EPS, ctl).map_err(e)
                };
                let br = sc.branch(beside(), |sc| {
                    let Scratch { x, big, qx, .. } = &mut *sc;
                    let Scratch { qx: inp, pos, .. } = &mut *other;
                    one(gb, &x.slice(at[1] * pk, n[1] * pk), big, &pos.slice(WMAX, 4), Some(inp), qx, at[1], n[1])
                })?;
                {
                    let Scratch { x, big, qx, pos, .. } = &mut *sc;
                    one(ga, &x.slice(0, n[0] * pk), big, &pos.slice(WMAX, 4), None, qx, 0, n[0])?;
                }
                sc.moe_join(br)?;
                if put.is_null() {
                    ow.matvec_t(&sc.qx.q, &sc.qx.d, &mut sc.o, *or, *ok, t).map_err(e).map(|_| false)
                } else if x.map_or(Ok(false), |x| ow.rows_inj(None, &sc.qx.q, &sc.qx.d, &x, &mut sc.h, &sc.hc.inj, *or, *ok, t)).map_err(e)? {
                    Ok(true)
                } else if ow.rows_put(None, &sc.qx.q, &sc.qx.d, &mut sc.o, put, *or, *ok, t).map_err(e)? {
                    Ok(false)
                } else {
                    Err("T111: the output projection has no merged kernel".into())
                }
            }
            Mixer::AttnPacked { proj, rows, q_norm, k_norm, out } => {
                let pr = proj.rows();
                let [r0, r1, _] = *rows;
                let ok = out.k();
                // the choice of positions of both, beside the projection where a graph is captured (`qsa_branch`)
                let sel = {
                    let [la, lb] = &mut *ls;
                    let (qa, qb) = (&mut la.qsa, &mut lb.qsa);
                    if l.qsa.is_some() && cu::capturing() && !cu::side() {
                        let mut left = false;
                        let br = sc.branch(true, |sc| {
                            left = self.joint_select(l, [qa, qb], sc, other, n)?;
                            Ok(())
                        })?;
                        (br, left)
                    } else {
                        (false, false)
                    }
                };
                proj.mvx_t(&sc.x, &mut sc.qx, &mut sc.big, t)?;
                for i in 0..2 {
                    let MixState::Attn(ast) = &mut ls[i].mix else { return Err("an attention layer without its cache".into()) };
                    let (r, m) = (at[i], n[i]);
                    let pos = if i == 0 { sc.pos.slice(0, m) } else { other.pos.slice(0, m) };
                    cu::attn_decode_rows(
                        &sc.big.slice(r * pr, m * pr), r0, r0 + r1, pr, q_norm, k_norm, ast, &mut sc.mid.slice_mut(r * ok, m * ok), ok, &pos, m, self.rope_dims, self.rope_base, EPS, true,
                    )
                    .map_err(e)?;
                }
                sc.moe_join(sel.0)?;
                let [la, lb] = &mut *ls;
                let one = |ls: &mut LayerState, sc: &mut Scratch, other: Option<&mut Scratch>, r: usize, m: usize| -> R<()> {
                    let LayerState { mix: MixState::Attn(ast), qsa, .. } = ls else { unreachable!() };
                    let Scratch { x, big, mid, qsa: qs, pos, .. } = sc;
                    let (qs, pos) = match other {
                        None => (qs.as_mut(), pos.slice(0, m)),
                        Some(o) => (o.qsa.as_mut(), o.pos.slice(0, m)),
                    };
                    match qs {
                        Some(qs) => self.qsa_attn(l, qsa, ast, qs, &x.slice(r * D, m * D), &pos, &big.slice(r * pr, m * pr), pr, &mut mid.slice_mut(r * ok, m * ok), ok, m, false, sel.1),
                        None => Ok(()),
                    }
                };
                let br = sc.branch(beside(), |sc| one(lb, sc, Some(other), at[1], n[1]))?;
                one(la, sc, None, 0, n[0])?;
                sc.moe_join(br)?;
                self.out_rows(out, &sc.mid, &mut sc.qx, &mut sc.o, t, put, x.map(|x| (x, &mut sc.h, &sc.hc.inj)))
            }
            _ => Err("shared windows need the packed planar mixers".into()),
        }
    }

    /// QSA keys and selection of both conversations' rows; false: a state without the scratch for it (short contexts).
    fn joint_select(&self, l: &TpLayer, caches: [&mut Option<cu::QsaCache>; 2], sc: &mut Scratch, other: &mut Scratch, n: [usize; 2]) -> R<bool> {
        let Some(w) = &l.qsa else { return Ok(false) };
        if sc.qsa.is_none() || other.qsa.is_none() || caches.iter().any(|c| c.is_none()) {
            return Ok(false);
        }
        let mut r = 0;
        for (i, cache) in caches.into_iter().enumerate() {
            let cache = cache.as_mut().unwrap();
            let Scratch { x, qsa, pos, .. } = &mut *sc;
            let (qs, pos) = if i == 0 { (qsa.as_mut().unwrap(), &*pos) } else { (other.qsa.as_mut().unwrap(), &other.pos) };
            let xs = x.slice(r * D, n[i] * D);
            if !cu::qsa_window(w, cache, qs, &xs, D, pos, n[i], self.rope_dims, self.rope_base, EPS).map_err(e)? {
                cu::qsa_keys(w, cache, &xs, D, pos, n[i], self.rope_dims, self.rope_base, EPS).map_err(e)?;
                cu::qsa_select(w, cache, qs, &xs, D, pos, n[i], self.rope_dims, self.rope_base, EPS).map_err(e)?;
            }
            r += n[i];
        }
        Ok(true)
    }
}
