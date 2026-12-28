//! Verify windows (OPTIMIZATION_TRIALS, large experiment; E056): T <= 4 consecutive tokens in one pass.
//!
//! Weight-heavy steps run once over all T rows: the GatedResidual (T-wide kernels), quantise + dense projections
//! (`mvq_t`), the shared-expert down projection, both exchanges (payload T x D) and the head. Recurrent and causal
//! steps run row by row in order: PLE, the GDN step, attention, routing, the routed experts, the shared gate/up and
//! the router. Every batched kernel computes each row exactly as its T = 1 form does, so a window's logits are
//! bit-identical to T serial `forward` calls (tested), and the state it leaves is the serial state.
use super::*;

/// RC2-G3 (default; `WM_WIN_ROWK=0` reverts): the window's per-row inject / routing / shared-gate launches as one T-row launch each
/// (the A4 chunk kernels, same per-row expressions).
pub(super) fn rowk() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WM_WIN_ROWK").as_deref() != Ok("0"))
}

/// RC2-G3b (default; `WM_WIN_XINJ=0` reverts): the window's two exchanges per layer fused with the inject (E061 for t rows).
pub(super) fn xinj() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WM_WIN_XINJ").as_deref() != Ok("0"))
}

/// Rows per window: verify windows use T <= 4, prefill windows up to 8 (E067).
pub(crate) const WMAX: usize = 8;
/// T112: control words of a window's recurrent layers (gdn_step.cu, gdn_win2_k); T119 uses the tag.
const CTL: usize = 4;
/// The bank a window writes when the state is `open`, and its control words: the bank, the rows of the other bank to apply, where
/// the conv state starts in it (-1: in the layer's own buffer), and a tag no other window of the process has.
fn lazy_ctl(open: Option<(usize, usize)>) -> [i32; CTL] {
    static TAG: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(1);
    let mut tag = 0;
    while tag & 0xff_ffff == 0 {
        tag = TAG.fetch_add(1, std::sync::atomic::Ordering::Relaxed); // (wraps; 0 is what a new exchange area holds, T119 has 24 bits of it)
    }
    open.map_or([0, 0, -1, tag], |(bank, rows)| [1 - bank as i32, rows as i32, rows as i32, tag])
}

/// What a window ends with: nothing (prompt rows), its rows' logits, or (T116: only greedy requests need it) their argmax too.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Head {
    No,
    Logits,
    Argmax,
}

/// A number no other window state or set of graphs of this process has.
fn uid() -> u64 {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Window scratch and exchange (room for WMAX rows), created on first use.
pub(crate) struct WinState {
    pub(super) sc: Vec<Scratch>,
    pub(super) ar: cu::Allreduce2,
    /// T115: the captured graphs exchange without events
    spun: bool,
    /// The pending (not yet accepted) window: start position, PLE history length, rows.
    pending: Option<(usize, usize, usize)>,
    /// T112: the recurrent state is lazy (`TpState::gdn_open`); its control words follow the positions in `sc.pos`
    lazy: bool,
    /// E084: double-buffered pinned staging (token embeddings | PLE rows, positions) and per-card "copies done" events
    stage: [(cu::PinnedHost<f32>, cu::PinnedHost<i32>, [cu::Event; 2], bool); 2],
    next_stage: usize,
    /// T004 (`WM_GRAPH=1`, `WM_WIN_GRAPH=0` reverts): captured window bodies per (rows, head) and bank commits per keep.
    graphs: Vec<((usize, Head), cu::Graph)>,
    commits: Vec<(usize, cu::Graph)>,
    /// AQ4: windows shared with another conversation: (its `uid`, rows of both, heads of both); `uid` changes when graphs with pointers of this state die
    pub(super) joint: Vec<((u64, usize, usize, Head, Head), cu::Graph)>,
    pub(super) uid: u64,
    /// One event per card (created on it): orders the other card's stream around a graph launched on card 0.
    order: [cu::Event; 2],
    /// RC2-G14: per-card argmax rows of a window, read back through pinned memory ([card][4 WMAX])
    am_h: cu::PinnedHost<f32>,
    /// RC2-G12: card 1's event, recorded by every captured two-card graph at the end of card 1's part (an external
    /// record node); card 1's stream waits on it after a launch (same-card wait) instead of on card 0's `order`.
    done1: cu::Event,
}

/// RC2-G14: small device results (argmax rows) through pinned memory and async copies (`WM_PIN_READ=0`: pageable).
pub(super) fn pin_read() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WM_PIN_READ").as_deref() != Ok("0"))
}

/// RC2-G12: card 1 waits after a two-card graph launch on a same-card event recorded inside the graph (default), or on
/// card 0's event after the launch (`WM_WIN_POSTWAIT=xdev`, the RC1 order).
fn postwait_same() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WM_WIN_POSTWAIT").as_deref() != Ok("xdev"))
}

/// A4: card 0's window residual rows, writable (the chunked prefill stages its rows here for the drafter).
pub(super) fn win_h_mut(w: &mut WinState) -> &mut DeviceBuffer<f32> {
    &mut w.sc[0].h
}

/// Card 0's residual rows [t][8192] of the last window (the MTP drafter's input, E078).
pub(super) fn win_h(w: &WinState) -> &DeviceBuffer<f32> {
    &w.sc[0].h
}

impl WinState {
    pub(super) fn is_pending(&self) -> bool {
        self.pending.is_some()
    }
    /// T029: forget a window nobody accepted (its request was stopped).
    pub(super) fn drop_pending(&mut self) {
        self.pending = None;
    }
    /// C2: captured window graphs hold KV pool pointers; drop them when the pool is reallocated.
    pub(crate) fn drop_graphs(&mut self) {
        self.graphs.clear();
        self.commits.clear();
        self.joint.clear();
        self.uid = uid();
    }
    /// T115: a wait ran out, in this state or another one: graphs are captured again, with events.
    pub(super) fn check_spin(&mut self) {
        if self.spun != self.ar.spins() {
            self.graphs.clear();
            self.joint.clear();
            self.spun = self.ar.spins();
        }
    }
}

/// `Engine::gr_t`; with `s` (T119, over NVLink) this card computes half of it and gets the other half from the other card.
pub(super) fn gr_rows(g: &Gr, sc: &mut Scratch, t: usize, s: Option<cu::GrSlot>) -> R<()> {
    if let Some(s) = s {
        let ctl = sc.pos.slice(WMAX, CTL);
        if cu::hc_gated_residual_split(&sc.h, &g.norm, &g.down, &g.up, g.inject.as_ref(), &mut sc.hc, &mut sc.x, t, EPS, g.planes, &ctl, &s).map_err(e)? {
            return Ok(());
        }
    }
    Engine::gr_t(g, sc, t)
}

impl<'a> TpEngine<'a> {
    pub(super) fn win_state_pub(&self, st: &mut TpState) -> R<()> {
        self.win_state(st)
    }
    pub(super) fn win_state(&self, st: &mut TpState) -> R<()> {
        if st.win.is_none() {
            let mut sc = vec![];
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                let l0 = &self.layers[0][c];
                let _m = cu::mem::scope(cu::mem::Tag::ScratchWin);
                let mut s = Scratch::new_rows(l0.router.rows(), 8 * l0.ff, [1, 1, 1], Some(self.head[c].rows()), WMAX)?;
                s.pos = DeviceBuffer::from_slice(&[0i32; WMAX + CTL]).map_err(e)?;
                if st.cap > cu::ATTN_MAX_CTX {
                    s.qsa = Some(cu::QsaScratch::new(st.cap, WMAX, 8).map_err(e)?);
                }
                sc.push(s);
            }
            let mut stage = vec![];
            for _ in 0..2 {
                let mut ev = vec![];
                for c in 0..2 {
                    cu::set_device(self.devs[c]).map_err(e)?;
                    ev.push(cu::Event::new().map_err(e)?);
                }
                let e1 = ev.pop().unwrap();
                let e0 = ev.pop().unwrap();
                stage.push((cu::PinnedHost::new(2 * WMAX * D).map_err(e)?, cu::PinnedHost::new(WMAX + CTL).map_err(e)?, [e0, e1], false));
            }
            let s1 = stage.pop().unwrap();
            let s0 = stage.pop().unwrap();
            let mut order = vec![];
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                order.push(cu::Event::new().map_err(e)?);
            }
            let o1 = order.pop().unwrap();
            let o0 = order.pop().unwrap();
            cu::set_device(self.devs[1]).map_err(e)?;
            let done1 = cu::Event::new().map_err(e)?;
            st.win = Some(WinState {
                sc,
                ar: cu::Allreduce2::new(self.devs, WMAX * D).and_then(|a| a.with_spin()).map_err(e)?,
                spun: true,
                pending: None,
                lazy: self.gdn_lazy(),
                stage: [s0, s1],
                next_stage: 0,
                graphs: vec![],
                commits: vec![],
                joint: vec![],
                uid: uid(),
                order: [o0, o1],
                done1,
                am_h: cu::PinnedHost::new(2 * 4 * WMAX).map_err(e)?,
            });
        }
        Ok(())
    }

    /// Host side of a window: the PLE history advances token by token; embeddings, PLE rows and positions upload.
    pub(super) fn prepare_window(&self, st: &mut TpState, tokens: &[u32]) -> R<()> {
        let t = tokens.len();
        assert!((1..=WMAX).contains(&t));
        assert!(st.pos + t <= st.cap, "context limit {} (state capacity)", st.cap);
        assert!(st.win.as_ref().unwrap().pending.is_none(), "accept the previous window first");
        self.kv_pool_ready(st)?;
        st.win.as_mut().unwrap().pending = Some((st.pos, st.ple.n_tokens(), t));
        self.kv_grow(st, st.pos + t)?;
        // V1: GDN checkpoint banks grow to the largest window used (MTP depth 3: 4 rows), not WMAX. Allocated outside any
        // capture; existing banks keep their addresses, so captured window graphs stay valid. `WM_GDN_BANKS=max` reverts.
        // V12: the last row of a window of t >= 2 writes the live state, so t - 1 banks
        let lazy = st.win.as_ref().unwrap().lazy;
        let nb = if std::env::var("WM_GDN_BANKS").as_deref() == Ok("max") { WMAX } else if t >= 2 && cu::gdn_live_last() { t - 1 } else { t };
        for pair in st.layers.iter_mut() {
            for (c, ls) in pair.iter_mut().enumerate() {
                if let MixState::Gdn(g) = &mut ls.mix {
                    if lazy {
                        if g.lazy.is_none() {
                            cu::set_device(self.devs[c]).map_err(e)?;
                            g.ensure_lazy().map_err(e)?;
                        }
                    } else if cu::gdn_win() {
                        if t >= 2 && g.log.is_none() {
                            cu::set_device(self.devs[c]).map_err(e)?;
                            g.ensure_log().map_err(e)?;
                        }
                    } else if g.bank.len() < nb {
                        cu::set_device(self.devs[c]).map_err(e)?;
                        g.ensure_banks(nb).map_err(e)?;
                    }
                }
            }
        }
        if std::env::var("WM_WIN_STAGE").as_deref() == Ok("0") {
            return self.prepare_window_sync(st, tokens);
        }
        // E084: rows into a pinned staging buffer (the one not used by the previous window: wait for its copies),
        // async copies, the 4-stream expansion of the embeddings on the device
        let w = st.win.as_mut().unwrap();
        let ctl = lazy || w.ar.gr_splits();
        let si = w.next_stage;
        w.next_stage ^= 1;
        let (f, p, ev, used) = &mut w.stage[si];
        if *used {
            for x in ev.iter() {
                x.synchronize().map_err(e)?;
            }
        }
        {
            let fs = f.as_mut_slice();
            let ps = p.as_mut_slice();
            let pre = st.mtp.as_ref().map(|m| &m.pre).filter(|p| p.fits(st.ple.tokens()));
            for (j, &tok) in tokens.iter().enumerate() {
                st.ple.push_token(tok);
                let (em, pr) = fs.split_at_mut(WMAX * D);
                let (em, pr) = (&mut em[j * D..(j + 1) * D], &mut pr[j * D..(j + 1) * D]);
                if let Some((e0, p0)) = pre.and_then(|p| p.get(tokens, j)) {
                    em.copy_from_slice(e0);
                    pr.copy_from_slice(p0);
                    st.ple.pos = st.pos + j;
                } else {
                    mtp::host_row(&self.reference, &mut st.ple, st.pos + j, tok, em, pr);
                }
                ps[j] = (st.pos + j) as i32;
            }
            if ctl {
                ps[WMAX..].copy_from_slice(&lazy_ctl(st.gdn_open));
            }
        }
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            let sc = &mut w.sc[c];
            cu::copy_h2d_async(&mut sc.x, f, 0, t * D).map_err(e)?;
            cu::copy_h2d_async(&mut sc.emb, f, WMAX * D, t * D).map_err(e)?;
            cu::copy_h2d_async(&mut sc.pos, p, 0, if ctl { WMAX + CTL } else { t }).map_err(e)?;
            ev[c].record().map_err(e)?;
            cu::expand_streams(&mut sc.h, &sc.x, t).map_err(e)?;
        }
        *used = true;
        Ok(())
    }

    /// The pre-E084 host side (`WM_WIN_STAGE=0`): synchronous uploads of the 4-stream rows.
    fn prepare_window_sync(&self, st: &mut TpState, tokens: &[u32]) -> R<()> {
        let t = tokens.len();
        let (mut hv, mut ev, mut pv) = (Vec::with_capacity(t * H), vec![0f32; t * D], vec![]);
        for (j, &tok) in tokens.iter().enumerate() {
            st.ple.push_token(tok);
            st.ple.pos = st.pos + j;
            let emb = self.reference.embedding(tok);
            for _ in 0..4 {
                hv.extend_from_slice(&emb);
            }
            if let Some(em) = (0..self.layers.len()).find_map(|li| wm_ref::ple_embedding(&self.reference, li, &st.ple)) {
                ev[j * D..j * D + em.len()].copy_from_slice(&em);
            }
            pv.push((st.pos + j) as i32);
        }
        let ctl = lazy_ctl(st.gdn_open);
        let w = st.win.as_mut().unwrap();
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            let sc = &mut w.sc[c];
            sc.pos.slice_mut(WMAX, CTL).copy_from(&ctl).map_err(e)?;
            sc.h.slice_mut(0, t * H).copy_from(&hv).map_err(e)?;
            sc.emb.slice_mut(0, t * D).copy_from(&ev).map_err(e)?;
            sc.pos.slice_mut(0, t).copy_from(&pv).map_err(e)?;
        }
        Ok(())
    }

    /// Run `tokens` (1..=4, consecutive) and return each row's full logits (vocabulary order). State and position
    /// advance by tokens.len(), exactly as that many `forward` calls would.
    pub fn forward_window(&self, st: &mut TpState, tokens: &[u32]) -> R<Vec<Vec<f32>>> {
        let rows = self.forward_window_pending(st, tokens)?;
        self.window_accept(st, tokens.len())?;
        Ok(rows)
    }

    /// E066: prefill `tokens` (1..=4) as one window without the head: state and position advance exactly as that
    /// many `advance` calls would (window rows are bitwise equal to serial, E056).
    pub fn prefill_window(&self, st: &mut TpState, tokens: &[u32]) -> R<()> {
        let t = tokens.len();
        self.win_state(st)?;
        self.prepare_window(st, tokens)?;
        self.run_window_body(st, t, Head::No)?;
        self.window_accept(st, t)
    }

    /// `forward_window` leaving the window pending (`window_accept` decides how many rows stay).
    pub fn forward_window_pending(&self, st: &mut TpState, tokens: &[u32]) -> R<Vec<Vec<f32>>> {
        let t = tokens.len();
        self.win_state(st)?;
        self.prepare_window(st, tokens)?;
        self.run_window_body(st, t, Head::Logits)?;
        let w = st.win.as_mut().unwrap();
        let mut rows = vec![vec![]; t];
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            cu::stream_synchronize().map_err(e)?;
            let n = self.head[c].rows();
            let v = w.sc[c].logits.as_ref().unwrap().slice(0, t * n).to_vec().map_err(e)?;
            for (j, r) in rows.iter_mut().enumerate() {
                r.extend_from_slice(&v[j * n..(j + 1) * n]);
            }
        }
        Ok(rows)
    }

    /// Keep the first `keep` rows (1..=t) of the pending window: GDN banks swap in, positions and the PLE history
    /// move to just after row keep - 1. Rows beyond it leave only KV / PLE-ring entries that are rewritten before
    /// any later read (E057).
    pub fn window_accept(&self, st: &mut TpState, keep: usize) -> R<()> {
        let mut lap = Lap::new();
        let w = st.win.as_mut().ok_or("no window")?;
        if w.ar.spin_late() {
            // the state is wrong: callers drop it on an error. New windows exchange with events
            return Err("the cards' exchange timed out (T115); windows use events from now on".into());
        }
        let (pos0, ple0, t) = w.pending.take().ok_or("no pending window")?;
        assert!((1..=t).contains(&keep));
        if w.lazy {
            // T112: the next window (or `gdn_settle`) applies the kept rows from this window's bank
            st.gdn_open = Some((lazy_ctl(st.gdn_open)[0] as usize, keep));
        } else if keep == t && (cu::gdn_win() || t >= 2 && cu::gdn_live_last()) {
            // V12 / T038: every row kept: the last row already wrote the live state
        } else if self.win_graphed(st) {
            // T004: copy bank keep - 1 into the fixed live buffers (one captured graph per keep): every captured
            // graph, the single-token ones included, keeps valid pointers
            let w = st.win.as_mut().unwrap();
            let g = match w.commits.iter().position(|(k, _)| *k == keep) {
                Some(i) => w.commits.swap_remove(i).1,
                None => self.capture_two_card(st, |en, st| en.commit_copies(st, keep - 1))?,
            };
            self.launch_two_card(st, &g)?;
            st.win.as_mut().unwrap().commits.push((keep, g));
        } else if cu::gdn_win() {
            self.commit_copies(st, keep - 1)?;
        } else {
            for pair in st.layers.iter_mut() {
                for ls in pair.iter_mut() {
                    if let MixState::Gdn(g) = &mut ls.mix {
                        g.commit_bank(keep - 1);
                    }
                }
            }
            // commit_bank swaps the live GDN state buffers: graphs captured before hold the old pointers (E080 found
            // this when a single-token graph step followed decode windows); drop them, the next token re-captures
            st.graph = None;
            st.graph_nohead = None;
        }
        st.pos = pos0 + keep;
        st.ple.truncate_tokens(ple0 + keep);
        st.ple.pos = st.pos.saturating_sub(1);
        lap.to(3);
        Ok(())
    }

    /// Each row's greedy next token (device argmax per row and card). The window stays pending: call
    /// `window_accept` with the number of rows to keep.
    pub fn forward_window_greedy(&self, st: &mut TpState, tokens: &[u32]) -> R<Vec<u32>> {
        let t = tokens.len();
        self.win_state(st)?;
        let mut lap = Lap::new();
        self.prepare_window(st, tokens)?;
        lap.to(0);
        self.run_window_body(st, t, Head::Argmax)?;
        lap.to(1);
        let r = self.greedy_collect(st, t);
        lap.to(2);
        STEPS[7].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        r
    }
    /// The likeliest token of each of the window's `t` rows (`Head::Argmax`).
    pub(super) fn greedy_collect(&self, st: &mut TpState, t: usize) -> R<Vec<u32>> {
        let w = st.win.as_mut().unwrap();
        let mut am = vec![];
        if pin_read() {
            // RC2-G14: async copies into pinned memory behind each card's part of the window (card 1's stream already
            // waits for its part: `launch_two_card`), then one wait per card
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                cu::copy_d2h_async(&w.am_h, c * 4 * WMAX, &w.sc[c].am, 4 * t).map_err(e)?;
            }
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                cu::stream_synchronize().map_err(e)?;
            }
            let v = w.am_h.as_slice();
            am.push(v[..4 * t].to_vec());
            am.push(v[4 * WMAX..4 * WMAX + 4 * t].to_vec());
        } else {
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                cu::stream_synchronize().map_err(e)?;
                am.push(w.sc[c].am.slice(0, 4 * t).to_vec().map_err(e)?);
            }
        }
        let n0 = self.head[0].rows();
        Ok((0..t)
            .map(|j| {
                let r = |c: usize| [am[c][4 * j], am[c][4 * j + 1], am[c][4 * j + 2]];
                cu::argmax_combine(&[(r(0), 0), (r(1), n0)]) as u32
            })
            .collect())
    }

    /// T004: windows as captured graphs when single tokens are (`WM_GRAPH=1`); `WM_WIN_GRAPH=0` reverts.
    fn win_graphed(&self, st: &TpState) -> bool {
        st.use_graph && std::env::var("WM_WIN_GRAPH").as_deref() != Ok("0")
    }

    /// `window_body`, replayed from a graph captured on first use per (t, head) when `win_graphed`.
    pub(super) fn run_window_body(&self, st: &mut TpState, t: usize, head: Head) -> R<()> {
        if !self.win_graphed(st) {
            return self.window_body(st, t, head);
        }
        let w = st.win.as_mut().unwrap();
        w.check_spin();
        let g = match w.graphs.iter().position(|(k, _)| *k == (t, head)) {
            Some(i) => w.graphs.swap_remove(i).1,
            None => self.capture_two_card(st, |en, st| en.window_body(st, t, head))?,
        };
        self.launch_two_card(st, &g)?;
        st.win.as_mut().unwrap().graphs.push(((t, head), g));
        Ok(())
    }

    /// The state after row `i` -> live state on every GDN layer and both cards (bank copies, or T038's replay).
    fn commit_copies(&self, st: &mut TpState, i: usize) -> R<()> {
        for pair in st.layers.iter_mut() {
            for (c, ls) in pair.iter_mut().enumerate() {
                if let MixState::Gdn(g) = &mut ls.mix {
                    cu::set_device(self.devs[c]).map_err(e)?;
                    if cu::gdn_win() { g.replay(i + 1) } else { g.commit_bank_copy(i) }.map_err(e)?;
                }
            }
        }
        Ok(())
    }

    /// Capture `f` as a two-card graph (origin card 0's stream; card 1 forked in and joined by events), as `capture`.
    pub(super) fn capture_two_card(&self, st: &mut TpState, f: impl FnOnce(&Self, &mut TpState) -> R<()>) -> R<cu::Graph> {
        cu::set_device(self.devs[0]).map_err(e)?;
        let fork = cu::Event::new().map_err(e)?;
        cu::set_device(self.devs[1]).map_err(e)?;
        let join = cu::Event::new().map_err(e)?;
        cu::set_device(self.devs[0]).map_err(e)?;
        cu::capture_begin().map_err(e)?;
        fork.record().map_err(e)?;
        cu::set_device(self.devs[1]).map_err(e)?;
        fork.wait().map_err(e)?;
        f(self, st)?;
        cu::set_device(self.devs[1]).map_err(e)?;
        if postwait_same() {
            st.win.as_ref().unwrap().done1.record_external().map_err(e)?;
        }
        join.record().map_err(e)?;
        cu::set_device(self.devs[0]).map_err(e)?;
        join.wait().map_err(e)?;
        cu::capture_end().map_err(e)
    }

    /// Launch a two-card graph on card 0's stream, ordered after card 1's earlier work (the window staging copies)
    /// and before card 1's later work. Leaves card 0 current.
    pub(super) fn launch_two_card(&self, st: &mut TpState, g: &cu::Graph) -> R<()> {
        let w = st.win.as_ref().unwrap();
        cu::set_device(self.devs[1]).map_err(e)?;
        w.order[1].record().map_err(e)?;
        cu::set_device(self.devs[0]).map_err(e)?;
        w.order[1].wait().map_err(e)?;
        g.launch().map_err(e)?;
        if postwait_same() {
            // RC2-G12: card 1's later work waits for card 1's part of the graph (same-card event, recorded inside the
            // graph). A cross-card wait on card 0's event stays pending for the whole graph and slowed every mapped
            // exchange by 2-3 us (RC2-G11). `WM_WIN_POSTWAIT=xdev` restores it.
            cu::set_device(self.devs[1]).map_err(e)?;
            w.done1.wait().map_err(e)?;
        } else {
            w.order[0].record().map_err(e)?;
            cu::set_device(self.devs[1]).map_err(e)?;
            w.order[0].wait().map_err(e)?;
        }
        cu::set_device(self.devs[0]).map_err(e)
    }

    fn window_body(&self, st: &mut TpState, t: usize, head: Head) -> R<()> {
        let k = self.reference.n_used();
        let pos0 = st.pos;
        let ne = self.reference.n_expert();
        st.win.as_mut().unwrap().ar.spin_start();
        for (li, pair) in self.layers.iter().enumerate() {
            let w = st.win.as_mut().unwrap();
            // T040, T111: the expert block and the mixer write their partials into the exchange slot
            let put = cu::ar_put() && xinj() && rowk() && w.ar.is_mapped();
            // without a link the slot is host memory: the kernels of T111 and T113 store values one by one, each a transfer of its own over PCIe (T127)
            let mput = put && cu::mix_put() && w.ar.linked();
            let eput = put && (w.ar.linked() || !cu::moe_join());
            // T115: no events; who injects waits for the other card's values themselves. T118: a mixer that has done it says so
            let spin = mput && w.ar.spins();
            let split = w.ar.gr_splits();
            let mut done = [false; 2];
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                let x = spin.then(|| w.ar.spin_slot(c));
                let slot = x.map_or_else(|| if mput { w.ar.next_slot(c, t * D) } else { std::ptr::null_mut() }, |x| x.put);
                let (l, sc, ls) = (&pair[c], &mut w.sc[c], &mut st.layers[li][c]);
                if let (Some(p), Some(ps)) = (&l.ple, ls.ple.as_mut()) {
                    // E068: f32 key / value projections over all rows in one launch each (per row bitwise)
                    let (kr, vr) = (p.key.rows(), p.value.rows());
                    let batched = t >= 2
                        && [&p.key, &p.value].iter().all(|m| matches!(m, DevMat::F32(..) | DevMat::Bf16(..)))
                        && t * kr <= sc.big.len()
                        && t * vr <= sc.o.len()
                        && std::env::var("WM_PLE_T").as_deref() != Ok("0");
                    if batched {
                        p.key.mvq_t(&sc.emb, &sc.qx, &mut sc.big, t)?;
                        p.value.mvq_t(&sc.emb, &sc.qx, &mut sc.o, t)?;
                        for j in 0..t {
                            cu::ple_at(&p.w, ps, &sc.big.slice(j * kr, kr), &sc.o.slice(j * vr, vr), &mut sc.h.slice_mut(j * H, H), &sc.pos.slice(j, 1), EPS)
                                .map_err(e)?;
                        }
                    } else {
                        for j in 0..t {
                            p.key.mv(&sc.emb.slice(j * D, D), &mut sc.big)?;
                            p.value.mv(&sc.emb.slice(j * D, D), &mut sc.o)?;
                            cu::ple_at(&p.w, ps, &sc.big, &sc.o, &mut sc.h.slice_mut(j * H, H), &sc.pos.slice(j, 1), EPS).map_err(e)?;
                        }
                    }
                }
                gr_rows(&l.attn_hc, sc, t, split.then(|| w.ar.gr_slot(c, 2 * li, 0)))?;
                done[c] = self.mixer_rows(l, ls, sc, t, slot, x, w.lazy)?;
            }
            if spin {
                self.spin_inject(w, t, true, done)?;
            } else {
                let (a, b) = w.sc.split_at_mut(1);
                if xinj() {
                    let (sa, sb) = (&mut a[0], &mut b[0]);
                    w.ar.run_inject_rows(&mut sa.o, &mut sb.o, &mut sa.h, &mut sb.h, &sa.hc.inj, &sb.hc.inj, t, mput).map_err(e)?;
                } else {
                    w.ar.run(&mut a[0].o, &mut b[0].o, t * D).map_err(e)?;
                }
            }
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                let (l, sc) = (&pair[c], &mut w.sc[c]);
                if xinj() {
                    // injected by the exchange
                } else if rowk() {
                    cu::hc_inject_rows(&mut sc.h, &sc.o, &sc.hc.inj, t).map_err(e)?;
                } else {
                    for j in 0..t {
                        cu::hc_inject(&mut sc.h.slice_mut(j * H, H), &sc.o.slice(j * D, D), &sc.hc.inj.slice(j * 4, 4)).map_err(e)?;
                    }
                }
                gr_rows(&l.ffn_hc, sc, t, split.then(|| w.ar.gr_slot(c, 2 * li + 1, 1)))?;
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
                let (a, b) = w.sc.split_at_mut(1);
                if xinj() {
                    let (sa, sb) = (&mut a[0], &mut b[0]);
                    w.ar.run_inject_rows(&mut sa.y, &mut sb.y, &mut sa.h, &mut sb.h, &sa.hc.inj, &sb.hc.inj, t, eput).map_err(e)?;
                } else {
                    w.ar.run(&mut a[0].y, &mut b[0].y, t * D).map_err(e)?;
                }
            }
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                let sc = &mut w.sc[c];
                if xinj() {
                    // injected by the exchange
                } else if rowk() {
                    cu::hc_inject_rows(&mut sc.h, &sc.y, &sc.hc.inj, t).map_err(e)?;
                } else {
                    for j in 0..t {
                        cu::hc_inject(&mut sc.h.slice_mut(j * H, H), &sc.y.slice(j * D, D), &sc.hc.inj.slice(j * 4, 4)).map_err(e)?;
                    }
                }
            }
        }
        if head == Head::No {
            return Ok(());
        }
        let w = st.win.as_mut().unwrap();
        let split = w.ar.gr_splits();
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            let sc = &mut w.sc[c];
            gr_rows(&self.out_hc[c], sc, t, split.then(|| w.ar.gr_slot(c, 2 * self.layers.len(), 2)))?;
            sc.qx.set(&sc.x, t * D)?;
            let n = self.head[c].rows();
            let lg = sc.logits.as_mut().unwrap();
            self.head[c].mvq_t(&sc.x, &sc.qx, lg, t)?;
            for j in 0..if head == Head::Argmax { t } else { 0 } {
                cu::argmax_shard(&lg.slice(j * n, n), n, &mut sc.am.slice_mut(4 * j, 4)).map_err(e)?;
            }
        }
        Ok(())
    }

    /// T115: the end of an exchange without events on both cards (but where the producer has done it), then the other slot's turn.
    pub(super) fn spin_inject(&self, w: &mut WinState, t: usize, mixer: bool, done: [bool; 2]) -> R<()> {
        for c in 0..2 {
            if !done[c] {
                cu::set_device(self.devs[c]).map_err(e)?;
                let sc = &mut w.sc[c];
                w.ar.spin_inject(c, if mixer { &sc.o } else { &sc.y }, &mut sc.h, &sc.hc.inj, t).map_err(e)?;
            }
        }
        w.ar.spin_next();
        Ok(())
    }

    /// T111: y = W x for t rows, stored at `put` (the exchange slot) too unless that is null. T118: with `fin` (slot, residual, injection weights) the launch
    /// may finish the exchange itself: true.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn out_rows(
        &self, out: &DevMat, x: &DeviceBuffer<f32>, qx: &mut Qx, y: &mut DeviceBuffer<f32>, t: usize, put: *mut f32, fin: Option<(cu::XSlot, &mut DeviceBuffer<f32>, &DeviceBuffer<f32>)>,
    ) -> R<bool> {
        if put.is_null() {
            return out.mvx_t(x, qx, y, t).map(|_| false);
        }
        if let DevMat::Q8Planes(w, r, k) = out {
            // the launch quantises x itself where `matvec_x` does (T012)
            let own = t <= 2;
            if !own {
                qx.set(x, t * k)?;
            }
            if let Some((s, h, inj)) = fin {
                if w.rows_inj(own.then_some(x), &qx.q, &qx.d, &s, h, inj, *r, *k, t).map_err(e)? {
                    return Ok(true);
                }
            }
            if w.rows_put(own.then_some(x), &qx.q, &qx.d, y, put, *r, *k, t).map_err(e)? {
                return Ok(false);
            }
        }
        out.mvx_t(x, qx, y, t)?;
        cu::copy_to(put, y, t * out.rows()).map_err(e)?;
        Ok(false)
    }

    /// The mixer over t rows: one projection launch for all rows, the recurrent / causal core row by row. `put`: `out_rows`;
    /// `lazy`: T112, the recurrent layers' three launches; `x`: T118, the exchange the output projection may finish: true if it did.
    #[allow(clippy::too_many_arguments)]
    fn mixer_rows(&self, l: &TpLayer, ls: &mut LayerState, sc: &mut Scratch, t: usize, put: *mut f32, x: Option<cu::XSlot>, lazy: bool) -> R<bool> {
        match (&l.mixer, &mut ls.mix) {
            (Mixer::GdnPacked { proj: DevMat::Q8Planes(pw, pr, pk), rows: [r0, r1, r2, _], w, out: DevMat::Q8Planes(ow, or, ok) }, MixState::Gdn(gs)) if lazy => {
                let ctl = sc.pos.slice(WMAX, CTL);
                let own = t <= 2;
                if !own {
                    sc.qx.set(&sc.x, t * pk)?;
                }
                cu::gdn_proj_conv(pw, w, gs, own.then_some(&sc.x), &sc.qx.q, &sc.qx.d, &mut sc.big, *pr, *pk, t, &ctl).map_err(e)?;
                cu::gdn_window_lazy(w, gs, &sc.big, *pr, *r0, r0 + r1, r0 + r1 + r2, &mut sc.qx.q, &mut sc.qx.d, t, EPS, &ctl).map_err(e)?;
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
            (Mixer::GdnPacked { proj, rows, w, out }, MixState::Gdn(gs)) => {
                let pr = proj.rows();
                proj.mvx_t(&sc.x, &mut sc.qx, &mut sc.big, t)?;
                let [r0, r1, r2, r3] = *rows;
                let ok = out.k();
                if cu::gdn_win() {
                    cu::gdn_window(w, gs, &sc.big, pr, r0, r0 + r1, r0 + r1 + r2, &mut sc.core, ok, t, EPS).map_err(e)?;
                    return self.out_rows(out, &sc.core, &mut sc.qx, &mut sc.o, t, put, x.map(|x| (x, &mut sc.h, &sc.hc.inj)));
                }
                for j in 0..t {
                    let b = j * pr;
                    let (raw, z) = (sc.big.slice(b, r0), sc.big.slice(b + r0, r1));
                    let (bt, al) = (sc.big.slice(b + r0 + r1, r2), sc.big.slice(b + r0 + r1 + r2, r3));
                    // E057: row j reads the live state (j = 0) or bank j - 1 and writes bank j
                    let src = if j == 0 { None } else { Some(j - 1) };
                    let dst = if j + 1 == t && t >= 2 && cu::gdn_live_last() { None } else { Some(j) };
                    cu::gdn_step_bank(w, gs, src, dst, &raw, &z, &bt, &al, &mut sc.core.slice_mut(j * ok, ok), EPS).map_err(e)?;
                }
                self.out_rows(out, &sc.core, &mut sc.qx, &mut sc.o, t, put, x.map(|x| (x, &mut sc.h, &sc.hc.inj)))
            }
            (Mixer::AttnPacked { proj, rows, q_norm, k_norm, out }, MixState::Attn(ast)) => {
                let pr = proj.rows();
                let sel = self.qsa_branch(l, &mut ls.qsa, sc, t)?;
                proj.mvx_t(&sc.x, &mut sc.qx, &mut sc.big, t)?;
                let [r0, r1, r2] = *rows;
                let ok = out.k();
                if std::env::var("WM_ATTN_ROWS").as_deref() != Ok("0") {
                    // E070: all rows' prep, then all rows' attention (one launch each)
                    cu::attn_decode_rows(&sc.big, r0, r0 + r1, pr, q_norm, k_norm, ast, &mut sc.mid, ok, &sc.pos, t, self.rope_dims, self.rope_base, EPS, true).map_err(e)?;
                } else {
                    for j in 0..t {
                        let b = j * pr;
                        let (qg, kk, vv) = (sc.big.slice(b, r0), sc.big.slice(b + r0, r1), sc.big.slice(b + r0 + r1, r2));
                        cu::attn_decode_at(&qg, &kk, &vv, q_norm, k_norm, ast, &mut sc.mid.slice_mut(j * ok, ok), &sc.pos.slice(j, 1), self.rope_dims, self.rope_base, EPS)
                            .map_err(e)?;
                    }
                }
                sc.moe_join(sel)?;
                self.qsa_rows(l, ls, sc, t, &sc.big as *const _, pr, ok, sel)?;
                self.out_rows(out, &sc.mid, &mut sc.qx, &mut sc.o, t, put, x.map(|x| (x, &mut sc.h, &sc.hc.inj)))
            }
            _ => Err("verify windows need the packed planar mixers (WM_Q8_PLANES=1, WM_GDN_PACK / WM_ATTN_PACK on)".into()),
        }
    }

    /// The last launch of the expert block: the experts' down, the gated shared expert `sc.o` and the exchange slot (T113).
    #[allow(clippy::too_many_arguments)]
    fn moe_last(&self, l: &TpLayer, sc: &mut Scratch, t: usize, k: usize, ne: usize, put: *mut f32, li: usize, card: usize, pos0: usize) -> R<()> {
        let rr = l.router.rows();
        if let Some((ex, blob)) = &l.q8 {
            if k == 8 && cu::moe_down_add_q8(ex, *blob, &sc.ids, &sc.wts, &sc.act, &mut sc.y, l.ff, D, t, &sc.o, &sc.logits_r, rr, ne, put).map_err(e)? {
                return Ok(());
            }
            cu::moe_down_q8(ex, *blob, &sc.ids, &sc.wts, &sc.act, &mut sc.y, l.ff, D, k, t).map_err(e)?;
            cu::gated_add_rows_put(&mut sc.y, &sc.o, &sc.logits_r, rr, ne, t, put).map_err(e)?;
        } else {
            cu::moe_down_add_q6k_pt(&l.down_exps, &sc.ids, &sc.wts, &sc.act, &mut sc.y, l.ff, D, k, t, &sc.o, &sc.logits_r, rr, ne, put).map_err(e)?;
        }
        if super::route::dump_on() {
            super::route::observe(li, card, pos0, t, &sc.logits_r, rr, ne, &sc.ids, &sc.wts)?;
        }
        Ok(())
    }
    /// Routed + shared experts over t rows; `put`: the exchange slot, or null.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_rows(&self, l: &TpLayer, sc: &mut Scratch, t: usize, k: usize, ne: usize, put: *mut f32, li: usize, card: usize, pos0: usize) -> R<()> {
        let rr = l.router.rows();
        if super::route::replay().is_some() {
            return Err("WM_ROUTE_REPLAY covers single-token decode only (verify windows would run unforced)".into());
        }
        if super::donor::on() {
            return Err("WM_DOWN_DONOR covers single-token decode only (verify windows would use the Q6_K down rows)".into());
        }
        if rr != ne + 1 || !(l.padded || l.q8.is_some()) {
            return Err("verify windows need the merged router and padded experts (defaults)".into());
        }
        let (ff, sff) = (l.ff, l.sh_gate.rows());
        // E059: router over all rows in one launch, experts grouped across rows (each expert's weights read once)
        let grouped = std::env::var("WM_WIN_GROUPED").as_deref() != Ok("0") && k == 8 && (ff == 256 || ff == 512);
        // RC2-G3: the shared expert's gate/up + SwiGLU over all rows in one launch
        let sh_rows = rowk() && grouped && matches!((&l.sh_gate, &l.sh_up), (DevMat::Q8Planes(..), DevMat::Q8Planes(..)));
        // T009: with one launch for the shared expert's rows, it runs as a parallel branch of the captured graph (it shares
        // only x and its quantised rows with the router and the routed experts; the f32 router reads x itself)
        let branch = sh_rows && matches!(l.router, DevMat::F32(..) | DevMat::Bf16(..));
        // T124: the same work in a chain of three launches, without the branch: the first routes too, the second takes the shared expert's down rows along
        if branch && rowk() && cu::moe_join() && (ff, rr) == (256, 257) {
            if let (DevMat::F32(wr, ..), DevMat::Q8Planes(gate, 256, D), DevMat::Q8Planes(up, ..), DevMat::Q8Planes(down, D, 256)) = (&l.router, &l.sh_gate, &l.sh_up, &l.sh_down) {
                if cu::moe_head_win(wr, gate, up, &sc.x, &mut sc.logits_r, &mut sc.a, &mut sc.ids, &mut sc.wts, &mut sc.cnt, D, t).map_err(e)? {
                    if let Some((ex, blob)) = &l.q8 {
                        if k != 8 || !cu::moe_gate_up_sh_q8(ex, *blob, &sc.ids, &sc.x, &mut sc.act, ff, D, t, down, &sc.a, &mut sc.o).map_err(e)? {
                            l.sh_down.mvx_t(&sc.a, &mut sc.qx, &mut sc.o, t)?;
                            cu::moe_gate_up_q8(ex, *blob, &sc.ids, &sc.x, &mut sc.act, ff, D, k, t).map_err(e)?;
                        }
                    } else if !cu::moe_gate_up_sh_q6k_pt(&l.gate_exps, &l.up_exps, &sc.ids, &sc.x, &mut sc.act, ff, D, t, down, &sc.a, &mut sc.o).map_err(e)? {
                        l.sh_down.mvx_t(&sc.a, &mut sc.qx, &mut sc.o, t)?;
                        cu::moe_gate_up_q6k_pt(&l.gate_exps, &l.up_exps, &sc.ids, &sc.x, &mut sc.act, ff, D, k, t).map_err(e)?;
                    }
                    return self.moe_last(l, sc, t, k, ne, put, li, card, pos0);
                }
            }
        }
        if !branch {
            sc.qx.set(&sc.x, t * D)?;
        }
        let br = if branch {
            sc.moe_branch(|sc| {
                if let (DevMat::Q8Planes(gate, rows, kk), DevMat::Q8Planes(up, ..)) = (&l.sh_gate, &l.sh_up) {
                    if !up.matvec_x(Some(gate), &sc.x, &mut sc.a, *rows, *kk, t).map_err(e)? {
                        sc.qx.set(&sc.x, t * D)?;
                        gate.swiglu_t(up, &sc.qx.q, &sc.qx.d, &mut sc.a, *rows, *kk, t).map_err(e)?;
                    }
                }
                l.sh_down.mvx_t(&sc.a, &mut sc.qx, &mut sc.o, t)
            })?
        } else {
            false
        };
        if grouped {
            l.router.mvq_t(&sc.x, &sc.qx, &mut sc.logits_r, t)?;
            if rowk() {
                cu::moe_route_rows(&sc.logits_r, rr, ne, k, &mut sc.ids, &mut sc.wts, t).map_err(e)?;
            } else {
                for j in 0..t {
                    cu::moe_route(&sc.logits_r.slice(j * rr, rr), ne, k, &mut sc.ids.slice_mut(j * 8, k), &mut sc.wts.slice_mut(j * 8, k)).map_err(e)?;
                }
            }
            if let Some((ex, blob)) = &l.q8 {
                cu::moe_gate_up_q8(ex, *blob, &sc.ids, &sc.x, &mut sc.act, ff, D, k, t).map_err(e)?;
            } else {
                cu::moe_gate_up_q6k_pt(&l.gate_exps, &l.up_exps, &sc.ids, &sc.x, &mut sc.act, ff, D, k, t).map_err(e)?;
            }
            if branch && rowk() && cu::moe_join() {
                // T113: the shared expert is ready long before the routed ones are: their last kernel adds it
                sc.moe_join(br)?;
                return self.moe_last(l, sc, t, k, ne, put, li, card, pos0);
            }
            if let Some((ex, blob)) = &l.q8 {
                cu::moe_down_q8(ex, *blob, &sc.ids, &sc.wts, &sc.act, &mut sc.y, ff, D, k, t).map_err(e)?;
            } else {
                cu::moe_down_q6k_pt(&l.down_exps, &sc.ids, &sc.wts, &sc.act, &mut sc.y, ff, D, k, t).map_err(e)?;
            }
        }
        if !branch {
            if sh_rows {
                if let (DevMat::Q8Planes(gate, rows, kk), DevMat::Q8Planes(up, ..)) = (&l.sh_gate, &l.sh_up) {
                    gate.swiglu_t(up, &sc.qx.q, &sc.qx.d, &mut sc.a, *rows, *kk, t).map_err(e)?;
                }
            }
            for j in 0..t {
                if sh_rows {
                    break;
                }
                let x = sc.x.slice(j * D, D);
                if !grouped {
                    if l.q8.is_some() {
                        return Err("Q8_0 experts need grouped windows (WM_WIN_GROUPED default)".into());
                    }
                    l.router.mv(&x, &mut sc.logits_r.slice_mut(j * rr, rr))?;
                    cu::moe_route(&sc.logits_r.slice(j * rr, rr), ne, k, &mut sc.ids.slice_mut(j * 8, k), &mut sc.wts.slice_mut(j * 8, k)).map_err(e)?;
                    cu::moe_gate_up_q6k_p(&l.gate_exps, &l.up_exps, &sc.ids.slice(j * 8, k), &x, &mut sc.act.slice_mut(j * k * ff, k * ff), ff, D, k).map_err(e)?;
                    cu::moe_down_q6k_p(&l.down_exps, &sc.ids.slice(j * 8, k), &sc.wts.slice(j * 8, k), &sc.act.slice(j * k * ff, k * ff), &mut sc.y.slice_mut(j * D, D), ff, D, k)
                        .map_err(e)?;
                }
                match (&l.sh_gate, &l.sh_up) {
                    (DevMat::Q8Planes(gate, rows, kk), DevMat::Q8Planes(up, ..)) => gate
                        .swiglu(up, &sc.qx.q.slice(j * D, D), &sc.qx.d.slice(j * D / 32, D / 32), &mut sc.a.slice_mut(j * sff, sff), *rows, *kk)
                        .map_err(e)?,
                    _ => return Err("verify windows need planar shared experts (WM_Q8_PLANES=1)".into()),
                }
            }
            sc.qx.set(&sc.a, t * sff)?;
            l.sh_down.mvq_t(&sc.a, &sc.qx, &mut sc.o, t)?;
        }
        sc.moe_join(br)?;
        if rowk() {
            cu::gated_add_rows_put(&mut sc.y, &sc.o, &sc.logits_r, rr, ne, t, put).map_err(e)?;
        } else {
            for j in 0..t {
                cu::gated_add_at(&mut sc.y.slice_mut(j * D, D), &sc.o.slice(j * D, D), &sc.logits_r.slice(j * rr, rr), ne, D).map_err(e)?;
            }
        }
        if super::route::dump_on() {
            super::route::observe(li, card, pos0, t, &sc.logits_r, rr, ne, &sc.ids, &sc.wts)?;
        }
        Ok(())
    }
}
