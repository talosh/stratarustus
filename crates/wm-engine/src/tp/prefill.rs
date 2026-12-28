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

/// C2: one card's whole-layer KV staging for a prompt over paged KV: rows [0, upto) of attention layer `layer`
/// in identity layout (the resident kernels run on it unchanged); new rows go back to the host copy.
pub(crate) struct KvStage {
    k: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    layer: usize,
    upto: usize,
    /// C4: write-backs and the next attention layer's history load run on this card's copy stream, overlapping the
    /// GDN / MoE layers in between (`WM_KV_PREFETCH=0`: synchronous on the compute stream)
    cs: *mut std::ffi::c_void,
    ev_main: cu::Event,
    ev_done: cu::Event,
    pending: bool,
    end: usize,
    /// every attention layer's host segments (K, V) on this card, for the prefetch of another layer's history
    hosts: Vec<Option<(Vec<usize>, Vec<usize>)>>,
}

/// T020: one chunk's host rows in pinned memory: token embeddings, PLE rows, positions. `done`: each card's uploads.
pub(crate) struct StageSlot {
    x: cu::PinnedHost<f32>,
    e: cu::PinnedHost<f32>,
    pos: cu::PinnedHost<i32>,
    done: [cu::Event; 2],
    rows: usize,
}
// SAFETY: pinned host memory and event handles, owned by one thread at a time (moved through channels).
unsafe impl Send for StageSlot {}
impl StageSlot {
    fn new(rows: usize, devs: [i32; 2]) -> R<Self> {
        let ev = |d: i32| -> R<cu::Event> {
            cu::set_device(d).map_err(e)?;
            cu::Event::new().map_err(e)
        };
        Ok(StageSlot {
            x: cu::PinnedHost::new(rows * D).map_err(e)?,
            e: cu::PinnedHost::new(rows * D).map_err(e)?,
            pos: cu::PinnedHost::new(rows).map_err(e)?,
            done: [ev(devs[0])?, ev(devs[1])?],
            rows,
        })
    }
    /// The rows pos0 .. pos0 + t of `hist` (all tokens, the prompt included), once the slot's last uploads are done.
    /// V1: a picture cell takes its row from `img` instead of the pad token's embedding, as in `stage_host`.
    fn fill(&mut self, m: &wm_ref::Model, img: Option<&super::ImgRows>, hist: &[i64], pos0: usize, t: usize, nth: usize) -> R<()> {
        self.done[0].synchronize().map_err(e)?;
        self.done[1].synchronize().map_err(e)?;
        for (j, (row, &tok)) in self.x.as_mut_slice()[..t * D].chunks_exact_mut(D).zip(&hist[pos0..pos0 + t]).enumerate() {
            match img.and_then(|g| g.row(pos0 + j)) {
                Some(r) => row.copy_from_slice(r),
                None => row.copy_from_slice(&m.embedding(tok as u32)),
            }
        }
        let pe = &mut self.e.as_mut_slice()[..t * D];
        pe.fill(0.0);
        wm_ref::ple_embeddings(m, &hist[..pos0 + t], pos0, pe, nth);
        for (j, p) in self.pos.as_mut_slice()[..t].iter_mut().enumerate() {
            *p = (pos0 + j) as i32;
        }
        Ok(())
    }
}
/// AQ8 (NM127 for this engine): a chunk that waits between two of its layers while another conversation has the cards. What it has computed is in the state's scratch and in
/// the layers that are done; the state's position stays in front of it until its end, and `ck` leads back there.
pub(crate) struct Under {
    tokens: Vec<u32>,
    next: u32,
    pos0: usize,
    rows: Vec<(usize, usize)>,
    li: usize,
    ck: super::TpCheckpoint,
    /// the host's part, before the first layer: embeddings and n-gram rows, on a thread
    stage: Option<std::thread::JoinHandle<R<StageSlot>>>,
}
impl Under {
    /// Its tokens, and how many the layers done stand for.
    pub(super) fn done(&self, layers: usize) -> (usize, usize) {
        (self.tokens.len(), self.tokens.len() * self.li / (layers + 1))
    }
    pub(super) fn staging(&self) -> bool {
        self.stage.as_ref().is_some_and(|h| !h.is_finished())
    }
}
impl Drop for Under {
    fn drop(&mut self) {
        if let Some(h) = self.stage.take() {
            let _ = h.join();
        }
    }
}
/// T020: chunks are staged by a worker, one ahead of the launches, and uploaded on a stream of their own (`WM_PF_AHEAD=0`:
/// gathered and copied synchronously at each chunk's start, with both cards idle).
fn ahead_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cu::on("WM_PF_AHEAD"))
}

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
    /// E096: drafter prompt attention scratch (16 q heads, card 0)
    mtp_dense: Option<cu::QsaScratch>,
    stage_x: Vec<f32>,
    stage_e: Vec<f32>,
    /// C5: the first prompt row the drafter pass must see (rows below never re-enter its window)
    mtp_from: usize,
    /// PS-7 (`WM_ACT_PREFILL_TAIL`): chunks that end at or before this position run one int8 plane (0: none)
    tail_from: usize,
    /// E101: the second row half of a pipelined chunk (`WM_PF_PIPE`): its own scratch and inject weights per card,
    /// and the exchange that overlaps one half's card-to-card copies with the other half's compute
    half: Option<Half>,
}

/// T020: per card the order of a chunk's uploads: `free` = the previous chunk's launches (main stream), then per half the
/// embeddings + positions (`x`) and the PLE rows (`e`) on the staging stream.
struct StageEv {
    free: cu::Event,
    x: [cu::Event; 2],
    e: [cu::Event; 2],
}

struct Half {
    ev: Vec<StageEv>,
    sc: Vec<PrefillScratch>,
    inj: Vec<DeviceBuffer<f32>>,
    gr: Vec<cu::GrChunk>,
    x: cu::PipeXchg,
}

/// E101: split each chunk into two row halves whose exchanges overlap the other half's compute (`WM_PF_PIPE=0`
/// reverts; needs the batched drafter prompt pass)
pub(super) fn pipe_on() -> bool {
    std::env::var("WM_PF_PIPE").as_deref() != Ok("0") && std::env::var("WM_MTP_PREFILL").as_deref() != Ok("windows")
}

/// AQ6: a chunk of up to this many rows runs in one piece: over NVLink its exchange takes microseconds, so halves that overlap it only launch every kernel twice
/// (`WM_PF_ONE=n`, 0: always halves). Without the link the halves stay.
pub(super) fn one_rows(devs: [i32; 2]) -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("WM_PF_ONE").ok().and_then(|v| v.parse().ok()).unwrap_or(if cu::peer_link(devs).unwrap_or(false) { ONE_ROWS } else { 0 }))
}
/// AQ6, measured on 2x RTX 6000 with NVLink: 64 rows 128 -> 86 ms, 300 rows 183 -> 160, 1,500 rows 486 -> 479; at 3,000 rows the halves are ahead.
const ONE_ROWS: usize = 1536;

/// AQ9: the scratch of a prompt of up to this many rows stays for the next one (`WM_PF_SMALL=n`, 0: none does): some 150 allocations and as many releases are a fifth of the
/// time to the first token of a short turn, and this one is small. Only where such a prompt runs in one piece, for a foreground whose KV is on the cards.
const SMALL_ROWS: usize = 1024;
/// ... and while this much stays free on both cards.
pub(super) const SMALL_FREE: usize = 1536 << 20;
fn small_rows(devs: [i32; 2]) -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let n = *N.get_or_init(|| std::env::var("WM_PF_SMALL").ok().and_then(|v| v.parse().ok()).unwrap_or(SMALL_ROWS));
    n.min(one_rows(devs))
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

/// R5K-3: device memory left free beside a prompt's scratch (the chunks' own late allocations)
const PF_FLOOR: usize = 48 << 20;

pub(super) fn chunk_rows() -> usize {
    std::env::var("WM_PREFILL_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).map_or(0, |c| c.clamp(8, if cu::compute_capability() >= 70 { 8192 } else { 2048 }))
}

impl<'a> TpEngine<'a> {
    pub(crate) fn chunked_prefill_on(&self) -> bool {
        if std::env::var("WM_PREFILL").as_deref() == Ok("window")
            || matches!(std::env::var("WM_ACT").as_deref(), Ok("f32" | "x3"))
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
            mixer && (l.padded || l.q8.is_some()) && l.router.rows() == 257 && (gemm(&l.router) || matches!(l.router, DevMat::Bf16(..)))
                && matches!((&l.sh_gate, &l.sh_up), (DevMat::Q8Planes(_, _, k), DevMat::Q8Planes(..)) if k % 64 == 0)
                && gemm(&l.sh_down)
                && l.ple.as_ref().is_none_or(|p| [&p.key, &p.value].iter().all(|m| matches!(m, DevMat::F32(..) | DevMat::Bf16(..))))
        })
    }

    fn pf_state(&self, st: &mut TpState, cap: usize) -> R<()> {
        let _m = cu::mem::scope(cu::mem::Tag::ScratchPrefill);
        if st.pf.as_ref().is_some_and(|p| p.cap >= cap && p.half.is_some() == pipe_on()) {
            return Ok(());
        }
        st.pf = None;
        let (mut sc, mut offs, mut perm, mut inj, mut gr, mut qsa, mut dense) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            sc.push(PrefillScratch::new(&self.layers[0][c], cap)?);
            offs.push(DeviceBuffer::new(257).map_err(e)?);
            perm.push(DeviceBuffer::new(if cu::moe_sort3_on() { cu::moe_perm_len(cap) } else { cap * 8 }).map_err(e)?);
            inj.push(DeviceBuffer::new(cap * 4).map_err(e)?);
            gr.push(cu::GrChunk::new(cap).map_err(e)?);
            dense.push(if std::env::var("WM_ATTN_DENSE").as_deref() != Ok("0") { Some(cu::QsaScratch::new(cu::ATTN_MAX_CTX, QSA_ROWS, 8).map_err(e)?) } else { None });
            qsa.push(if st.cap > cu::ATTN_MAX_CTX { Some(cu::QsaScratch::new(st.cap, QSA_ROWS, 8).map_err(e)?) } else { None });
        }
        let half = if pipe_on() {
            let (mut hs, mut hi, mut hg, mut ev) = (vec![], vec![], vec![], vec![]);
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                let n = || cu::Event::new().map_err(e);
                ev.push(StageEv { free: n()?, x: [n()?, n()?], e: [n()?, n()?] });
                hs.push(PrefillScratch::new(&self.layers[0][c], cap)?);
                hi.push(DeviceBuffer::new(cap * 4).map_err(e)?);
                hg.push(cu::GrChunk::new(cap).map_err(e)?);
            }
            Some(Half { ev, sc: hs, inj: hi, gr: hg, x: cu::PipeXchg::new(self.devs, cap * D).map_err(e)? })
        } else {
            None
        };
        let ar = cu::Allreduce2::new(self.devs, if half.is_some() { D } else { cap * D }).map_err(e)?;
        st.pf = Some(PfState { cap, sc, ar, offs, perm, inj, gr, qsa, dense, mtp_dense: None, stage_x: vec![], stage_e: vec![], mtp_from: 0, tail_from: 0, half });
        Ok(())
    }

    /// The scratch for a prompt of `len` tokens from here on; the rows of its chunks, at most `most`.
    fn chunk_room(&self, st: &mut TpState, len: usize, most: usize) -> R<usize> {
        let small = small_rows(self.devs);
        if st.pf.as_ref().is_some_and(|p| p.cap <= small && p.cap < len.min(most)) {
            // a small one stayed; this prompt needs more
            st.pf = None;
            cu::prefill_scratch_release();
        }
        let mut cap = self.plan_chunk(st).min(len).min(most);
        cu::mem_log("before prefill scratch", &self.devs);
        if len <= small && cap == len && st.promote && !Self::kv_paged(st) {
            match self.pf_state(st, small) {
                Ok(()) if self.free_mem()?.iter().all(|&f| f >= PF_FLOOR) => return Ok(cap),
                Err(m) if !super::is_oom(&m) => return Err(m),
                _ => {
                    st.pf = None;
                    cu::prefill_scratch_release();
                }
            }
        }
        // E101: pipelined chunks hold two halves of cap / 2 rows
        // at least 16 rows of scratch: a 2-3 token prompt (1-row halves) left card 0's scratch too narrow for one
        // drafter row of the wider shared expert (E096 forced 1 row: assertion in gemm_swiglu)
        // R5K-3: nothing of the prompt has run yet, so a scratch that does not fit costs speed, not the request: smaller chunks,
        // then the resident KV goes back to its host copy. Some memory stays free for what the chunks allocate as they run.
        loop {
            let tight = match self.pf_state(st, (if pipe_on() && len > one_rows(self.devs) { cap.div_ceil(2) } else { cap }).max(16)) {
                Ok(()) if self.free_mem()?.iter().all(|&f| f >= PF_FLOOR) => break,
                Ok(()) => None,
                Err(m) if super::is_oom(&m) => Some(m),
                Err(m) => return Err(m),
            };
            let fits = tight.is_none();
            if cap > 128 || st.kv_promoted_at > 0 {
                st.pf = None;
                cu::prefill_scratch_release();
            }
            if cap > 128 {
                cap = (cap / 2).max(128);
            } else if self.demote(st)? {
                self.kv_stage_begin(st, st.pos + len)?;
                cap = self.plan_chunk(st).min(len).min(most);
                eprintln!("[mem] the prompt needs the memory of the resident KV: back to paged KV, chunks of {cap} rows");
            } else if fits {
                break;
            } else {
                return Err(tight.unwrap());
            }
        }
        Ok(cap)
    }

    /// Feed `tokens` (consecutive prompt rows, any count) without logits; state and position advance as
    /// `prefill_window` would. `next` is the token after them (the MTP drafter's input for the last row).
    pub(crate) fn prefill_chunks(&self, st: &mut TpState, tokens: &[u32], next: u32) -> R<()> {
        self.prefill_chunks_cb(st, tokens, next, &mut |_| true).map(|_| ())
    }

    /// C8c: `prefill_chunks` calling `cb(rows fed so far)` after each chunk but the last; `false` stops after that
    /// chunk (the state then holds the rows fed, which are returned). One call per prompt keeps one KV stage, one
    /// scratch and one promotion (a caller feeding 1024-token parts paid ~0.1-0.2 s per part and promoted too early).
    pub(crate) fn prefill_chunks_cb(&self, st: &mut TpState, tokens: &[u32], next: u32, cb: &mut dyn FnMut(usize) -> bool) -> R<usize> {
        if tokens.is_empty() {
            return Ok(0);
        }
        if tokens.len() > st.cap.saturating_sub(st.pos) {
            return Err(format!("context limit {}", st.cap));
        }
        if st.gdn_open.is_some() {
            self.gdn_settle(st)?;
            self.sync()?; // the chunks run on streams of their own
        }
        // C10: resident KV promoted at a smaller occupancy grows before this prompt writes past it (+1: the last token)
        if !Self::kv_paged(st) {
            self.kv_grow(st, (st.pos + tokens.len() + 1).min(st.cap))?;
        }
        let tt = std::env::var("WM_PF_TIME").is_ok();
        let t0 = std::time::Instant::now();
        self.kv_stage_begin(st, st.pos + tokens.len())?;
        let t_stage = t0.elapsed().as_secs_f64();
        let cap = self.chunk_room(st, tokens.len(), usize::MAX)?;
        cu::mem_log("after prefill scratch", &self.devs);
        let t_pf = t0.elapsed().as_secs_f64();
        let end = st.pos + tokens.len();
        {
            let p = st.pf.as_mut().unwrap();
            p.mtp_from = end.saturating_sub(mtp::MTP_WIN);
            p.tail_from = cu::act_prefill_tail().map_or(0, |n| end.saturating_sub(n));
        }
        // E103: fault in the call's PLE n-gram table rows from background threads while the chunks run
        // (`WM_PLE_PREFETCH=0` disables; value = threads, default 24)
        let nth = std::env::var("WM_PLE_PREFETCH").ok().and_then(|v| v.parse().ok()).unwrap_or(24usize);
        let hist = if nth > 0 { st.ple.tokens().to_vec() } else { vec![] };
        let reference = &self.reference;
        let fed = std::thread::scope(|sc| -> R<usize> {
            if nth > 0 && tokens.len() > 1 {
                sc.spawn(|| wm_ref::ple_prefetch(reference, &hist, tokens, nth));
            }
            // T020: the staging worker (full: filled slots in chunk order; empty: slots whose uploads are enqueued)
            // (the history must end at this prompt's first position, as `stage_host` also needs)
            let ahead = ahead_on() && pipe_on() && tokens.len() >= 2 && st.ple.tokens().len() == st.pos;
            let (full_tx, full_rx) = std::sync::mpsc::channel::<R<StageSlot>>();
            let (empty_tx, empty_rx) = std::sync::mpsc::channel::<StageSlot>();
            let p0 = st.pos;
            let worker = if ahead {
                let mut slots = std::mem::take(&mut st.stage_slots);
                slots.retain(|s| s.rows >= cap);
                while slots.len() < if tokens.len() > cap { 2 } else { 1 } {
                    slots.push(StageSlot::new(cap.max(small_rows(self.devs)), self.devs)?);
                }
                for s in slots {
                    let _ = empty_tx.send(s);
                }
                let mut hist = st.ple.tokens().to_vec();
                hist.extend(tokens.iter().map(|&t| t as i64));
                let img = st.img.clone();
                let nth = std::env::var("WM_PLE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(12usize);
                Some(sc.spawn(move || -> Vec<StageSlot> {
                    let mut off = 0;
                    let n_tok = hist.len() - p0;
                    while off < n_tok {
                        let n = (n_tok - off).min(cap);
                        let Ok(mut s) = empty_rx.recv() else { return vec![] };
                        let r = s.fill(reference, img.as_deref(), &hist, p0 + off, n, nth);
                        let bad = r.is_err();
                        if full_tx.send(r.map(|_| s)).is_err() || bad {
                            return vec![];
                        }
                        off += n;
                    }
                    empty_rx.into_iter().collect()
                }))
            } else {
                None
            };
            let mut off = 0;
            let run = (|| -> R<()> {
                while off < tokens.len() {
                    let n = (tokens.len() - off).min(cap);
                    let c = &tokens[off..off + n];
                    let nx = tokens.get(off + n).copied().unwrap_or(next);
                    if pipe_on() && n >= 2 {
                        let slot = if ahead { Some(full_rx.recv().map_err(|_| "prompt staging worker stopped")??) } else { None };
                        self.prefill_chunk_pipe(st, c, nx, slot.as_ref())?;
                        if let Some(s) = slot {
                            let _ = empty_tx.send(s);
                        }
                    } else {
                        self.prefill_chunk(st, c, nx)?;
                    }
                    if off == 0 {
                        cu::mem_log("after first chunk", &self.devs);
                    }
                    off += n;
                    if off < tokens.len() && !cb(off) {
                        break;
                    }
                }
                Ok(())
            })();
            // both ends closed: the worker stops, and hands back the slots for the next prompt
            drop(full_rx);
            drop(empty_tx);
            if let Some(w) = worker {
                st.stage_slots = w.join().map_err(|_| "prompt staging worker panicked")?;
            }
            run?;
            Ok(off)
        })?;
        // E097: the chunk scratch is released after the prompt (decode's verify-window state allocates next;
        // `WM_PF_KEEP=1` keeps it for the next request). C8: before the KV stage ends, so a promotion can use it.
        let t_run = t0.elapsed().as_secs_f64();
        let stays = st.promote && !Self::kv_paged(st) && st.pf.as_ref().is_some_and(|p| p.cap <= small_rows(self.devs)) && self.free_mem()?.iter().all(|&f| f >= SMALL_FREE);
        if !stays && std::env::var("WM_PF_KEEP").as_deref() != Ok("1") {
            st.pf = None;
            cu::prefill_scratch_release();
        }
        let t_rel = t0.elapsed().as_secs_f64();
        let r = self.kv_stage_end(st);
        if tt {
            let t_end = t0.elapsed().as_secs_f64();
            eprintln!(
                "[pf] {} rows to {}: stage {:.0} ms, scratch {:.0} ms, run {:.0} ms, release {:.0} ms, stage end {:.0} ms",
                tokens.len(),
                st.pos,
                t_stage * 1e3,
                (t_pf - t_stage) * 1e3,
                (t_run - t_pf) * 1e3,
                (t_rel - t_run) * 1e3,
                (t_end - t_rel) * 1e3
            );
            let n = cu::ps_count();
            if n.iter().any(|&v| v > 0) {
                eprintln!("[pf] PS kernel launches so far: dual {}, GR up + combine {}, rolled {}, experts {}", n[0], n[1], n[2], n[3]);
            }
        }
        r.map(|_| fed)
    }

    /// AQ8: the next chunk of the prompt `tokens`, `next` behind them, of at most `most` rows, layer by layer until `stop` says so. Returns the rows fed; 0: the chunk
    /// waits in the state, and the same call goes on with it (then `tokens` and `most` do not count). Until its end, or `settle`, the state can do nothing else.
    pub(crate) fn prefill_part(&self, st: &mut TpState, tokens: &[u32], next: u32, most: usize, stop: &mut dyn FnMut() -> bool) -> R<usize> {
        if st.under.is_none() {
            // a single row has no halves
            if tokens.len() < 2 {
                self.prefill_chunks(st, tokens, next)?;
                return Ok(tokens.len());
            }
            self.part_open(st, tokens, next, most)?;
        }
        let r = self.part_go(st, tokens.len(), stop);
        if r.is_err() {
            // whoever asked gives the state up; nothing of it may still run
            st.under = None;
            let _ = self.sync();
        }
        r
    }
    fn part_open(&self, st: &mut TpState, tokens: &[u32], next: u32, most: usize) -> R<()> {
        if tokens.len() > st.cap.saturating_sub(st.pos) {
            return Err(format!("context limit {}", st.cap));
        }
        let ck = self.checkpoint(st)?;
        let end = st.pos + tokens.len();
        if !Self::kv_paged(st) {
            self.kv_grow(st, (end + 1).min(st.cap))?;
        }
        self.kv_stage_begin(st, end)?;
        let n = self.chunk_room(st, tokens.len(), most.max(2))?;
        // ... so none is left for the end
        let n = if tokens.len() == n + 1 && n > 2 { n - 1 } else { n };
        let p = st.pf.as_mut().unwrap();
        p.mtp_from = end.saturating_sub(mtp::MTP_WIN);
        p.tail_from = cu::act_prefill_tail().map_or(0, |n| end.saturating_sub(n));
        st.stage_slots.retain(|s| s.rows >= n);
        let mut slot = match st.stage_slots.pop() {
            Some(s) => s,
            None => StageSlot::new(n, self.devs)?,
        };
        let (m, img, p0, mut hist) = (self.reference.clone(), st.img.clone(), st.pos, st.ple.tokens().to_vec());
        if hist.len() != p0 {
            return Err("the n-gram history does not end where the prompt starts".into());
        }
        hist.extend(tokens[..n].iter().map(|&t| t as i64));
        let fill = move || slot.fill(&m, img.as_deref(), &hist, p0, n, 12).map(|_| slot);
        // SAFETY: the thread borrows the model's files only, which outlive every state; `Under` joins it before the state goes
        let h = unsafe { std::thread::Builder::new().spawn_unchecked(fill) }.map_err(|x| x.to_string())?;
        st.under = Some(Under { next: tokens.get(n).copied().unwrap_or(next), tokens: tokens[..n].to_vec(), pos0: p0, rows: vec![], li: 0, ck, stage: Some(h) });
        Ok(())
    }
    fn part_go(&self, st: &mut TpState, left: usize, stop: &mut dyn FnMut() -> bool) -> R<usize> {
        let mut u = st.under.take().unwrap();
        if u.staging() && stop() {
            st.under = Some(u);
            return Ok(0);
        }
        if let Some(h) = u.stage.take() {
            let slot = h.join().map_err(|_| "the prompt's staging thread panicked")??;
            u.rows = self.chunk_open(st, &u.tokens, Some(&slot))?;
            st.stage_slots.push(slot);
        }
        let (t, nl) = (u.tokens.len(), self.layers.len());
        // never more than one layer launched ahead of the cards: whoever comes waits for two at most
        let mut marks: Vec<[cu::Event; 2]> = vec![];
        while u.li <= nl {
            let phase = cu::PrefillPhase::enter(u.pos0 + t <= st.pf.as_ref().unwrap().tail_from);
            self.chunk_layer(st, u.li, u.pos0, &u.rows, true)?;
            phase.leave()?;
            u.li += 1;
            if u.li <= nl && stop() {
                self.sync()?;
                st.under = Some(u);
                return Ok(0);
            }
            let mut m = if marks.len() == 2 { marks.remove(0) } else { [self.event_on(0)?, self.event_on(1)?] };
            for (c, x) in m.iter_mut().enumerate() {
                cu::set_device(self.devs[c]).map_err(e)?;
                x.record().map_err(e)?;
            }
            marks.push(m);
            if marks.len() == 2 {
                for x in &marks[0] {
                    x.synchronize().map_err(e)?;
                }
            }
        }
        self.chunk_close(st, &u.tokens, u.next, u.pos0, &u.rows)?;
        self.sync()?;
        if t >= left {
            st.pf = None;
            cu::prefill_scratch_release();
        }
        self.kv_stage_end(st)?;
        Ok(t)
    }
    fn event_on(&self, c: usize) -> R<cu::Event> {
        cu::set_device(self.devs[c]).map_err(e)?;
        cu::Event::new().map_err(e)
    }
    /// Drops a chunk that waits in the state: it is what it was before it.
    pub(crate) fn settle(&self, st: &mut TpState) -> R<()> {
        let Some(mut u) = st.under.take() else { return Ok(()) };
        if let Some(h) = u.stage.take() {
            if let Ok(Ok(slot)) = h.join() {
                st.stage_slots.push(slot);
            }
        }
        self.sync()?;
        st.pf = None;
        cu::prefill_scratch_release();
        self.restore(st, &u.ck)?;
        self.kv_stage_end(st)
    }

    fn prefill_chunk(&self, st: &mut TpState, tokens: &[u32], next: u32) -> R<()> {
        let t = tokens.len();
        let pos0 = st.pos;
        // host side: embeddings, PLE rows, positions (as prepare_window_sync)
        {
            let pv = self.stage_host(st, tokens, pos0);
            let p = st.pf.as_mut().unwrap();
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
        let phase = cu::PrefillPhase::enter(pos0 + t <= st.pf.as_ref().unwrap().tail_from);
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
                    if ple_rows_on() && kr == H && vr == D {
                        cu::ple_rows(&pb.w, ps, &key, &sc.o, &mut sc.h, &sc.pos, t, EPS).map_err(e)?;
                    } else {
                        for j in 0..t {
                            cu::ple_at(&pb.w, ps, &key.slice(j * kr, kr), &sc.o.slice(j * vr, vr), &mut sc.h.slice_mut(j * H, H), &sc.pos.slice(j, 1), EPS).map_err(e)?;
                        }
                    }
                }
                gr_chunk(&l.attn_hc, sc, &mut p.gr[c], &mut p.inj[c], t)?;
                self.mixer_chunk(l, ls, sc, p.qsa[c].as_mut(), p.dense[c].as_mut(), t, st.kv_stage.get_mut(c), li, pos0, (pos0, pos0 + t))?;
            }
            {
                let (a, b) = p.sc.split_at_mut(1);
                p.ar.run(&mut a[0].o, &mut b[0].o, t * D).map_err(e)?;
            }
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                let (l, sc) = (&pair[c], &mut p.sc[c]);
                gr_chunk_inj(&l.ffn_hc, sc, &mut p.gr[c], &mut p.inj[c], t, false)?;
                moe_chunk(l, sc, &mut p.offs[c], &mut p.perm[c], t, k, ne, (li, c, pos0))?;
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
        phase.leave()?;
        st.pos = pos0 + t;
        st.ple.pos = st.pos.saturating_sub(1);
        // E096: the drafter's prompt rows as a batched pass over the chunk (`WM_MTP_PREFILL=windows` reverts)
        if self.has_mtp() && st.mtp.is_some() && std::env::var("WM_MTP_PREFILL").as_deref() != Ok("windows") {
            // C5: with the ring, only chunks reaching the last MTP_WIN prompt rows (earlier rows never re-enter a window)
            let (lo, hi) = if mtp::ring_on() { (st.pf.as_ref().unwrap().mtp_from, usize::MAX) } else { (0, cu::ATTN_MAX_CTX) };
            if pos0 < hi && pos0 + t > lo {
                let td = t.min(hi - pos0);
                let nt: Vec<u32> = (0..td).map(|i| if i + 1 < t { tokens[i + 1] } else { next }).collect();
                return self.mtp_prefill_batch(st, &nt, pos0, 0);
            }
            return Ok(());
        }
        // the drafter's cache: its rows from the chunk's residuals (card 0), in sub-batches of the window size
        if self.has_mtp() && st.mtp.is_some() {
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

    /// E101: `prefill_chunk` with the rows in two halves (A = the first ceil(t / 2), B = the rest), each with its
    /// own scratch. Per layer: mixer A, exchange A starts; mixer B, exchange B starts; MoE A after A's exchange
    /// lands, its exchange starts; MoE B; the y exchanges land at the next layer's start of each half. Every
    /// row's arithmetic is the plain path's at chunk size ceil(t / 2) (bitwise).
    fn prefill_chunk_pipe(&self, st: &mut TpState, tokens: &[u32], next: u32, staged: Option<&StageSlot>) -> R<()> {
        let pos0 = st.pos;
        let rows = self.chunk_open(st, tokens, staged)?;
        let phase = cu::PrefillPhase::enter(pos0 + tokens.len() <= st.pf.as_ref().unwrap().tail_from);
        for li in 0..=self.layers.len() {
            self.chunk_layer(st, li, pos0, &rows, staged.is_some())?;
        }
        phase.leave()?;
        self.chunk_close(st, tokens, next, pos0, &rows)
    }

    /// A chunk's rows on their way to the cards, `tokens` in the n-gram history; the row ranges it runs in.
    fn chunk_open(&self, st: &mut TpState, tokens: &[u32], staged: Option<&StageSlot>) -> R<Vec<(usize, usize)>> {
        let t = tokens.len();
        let pos0 = st.pos;
        let ta = t.div_ceil(2);
        let rows = if t <= one_rows(self.devs) && t <= st.pf.as_ref().unwrap().cap { vec![(0usize, t)] } else { vec![(0usize, ta), (ta, t - ta)] };
        let t_stage = std::time::Instant::now();
        if let Some(slot) = staged {
            for &tok in tokens {
                st.ple.push_token(tok);
            }
            st.ple.pos = pos0 + t - 1;
            let PfState { sc, half, .. } = st.pf.as_mut().unwrap();
            let hf = half.as_mut().ok_or("E101: no half state")?;
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                let (up, ev) = (cu::aux_stream(1).map_err(e)?, &hf.ev[c]);
                ev.free.record().map_err(e)?;
                ev.free.wait_on(up).map_err(e)?;
                for (h, &(r0, n)) in rows.iter().enumerate() {
                    let s = if h == 0 { &mut sc[c] } else { &mut hf.sc[c] };
                    cu::copy_h2d_on(up, &mut s.x, &slot.x, r0 * D, n * D).map_err(e)?;
                    cu::copy_h2d_on(up, &mut s.pos, &slot.pos, r0, n).map_err(e)?;
                    ev.x[h].record_on(up).map_err(e)?;
                }
                for (h, &(r0, n)) in rows.iter().enumerate() {
                    let s = if h == 0 { &mut sc[c] } else { &mut hf.sc[c] };
                    cu::copy_h2d_on(up, &mut s.emb, &slot.e, r0 * D, n * D).map_err(e)?;
                    ev.e[h].record_on(up).map_err(e)?;
                }
                slot.done[c].record_on(up).map_err(e)?;
            }
        } else {
            let pv = self.stage_host(st, tokens, pos0);
            let p = st.pf.as_mut().unwrap();
            let PfState { sc, half, stage_x, stage_e, .. } = p;
            let hf = half.as_mut().ok_or("E101: no half state")?;
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                for (h, &(r0, n)) in rows.iter().enumerate() {
                    let s = if h == 0 { &mut sc[c] } else { &mut hf.sc[c] };
                    s.x.slice_mut(0, n * D).copy_from(&stage_x[r0 * D..(r0 + n) * D]).map_err(e)?;
                    s.emb.slice_mut(0, n * D).copy_from(&stage_e[r0 * D..(r0 + n) * D]).map_err(e)?;
                    s.pos.slice_mut(0, n).copy_from(&pv[r0..r0 + n]).map_err(e)?;
                    cu::expand_streams(&mut s.h, &s.x, n).map_err(e)?;
                }
            }
        }
        if std::env::var("WM_PF_TIME").as_deref() == Ok("1") {
            eprintln!("[pf] chunk at {pos0}: {t} rows staged in {:.1} ms", t_stage.elapsed().as_secs_f64() * 1e3);
        }
        Ok(rows)
    }

    /// Layer `li` of an open chunk of `rows` at `pos0`; behind the last one what is left of its exchange. `staged`: its rows came through a slot.
    fn chunk_layer(&self, st: &mut TpState, li: usize, pos0: usize, rows: &[(usize, usize)], staged: bool) -> R<()> {
        let t = rows.iter().map(|r| r.1).sum::<usize>();
        let k = self.reference.n_used();
        let ne = self.reference.n_expert();
        let nl = self.layers.len();
        let tap_end = st.pf.as_ref().map_or(0, |p| if p.mtp_from > 0 { p.mtp_from + mtp::MTP_WIN } else { 0 });
        // AQ12: from `first` on (behind the last n-gram block, which needs every row's streams) each card keeps the residual streams of its own share of the rows
        let first = self.layers.iter().rposition(|l| l[0].ple.is_some()).unwrap_or(0);
        let splits = st.pf.as_ref().unwrap().half.as_ref().unwrap().x.splits() && gr_split_on() && gr_fuse() && !gr_rows_on() && self.layers.iter().all(|l| l.iter().all(|l| l.attn_hc.planes && l.ffn_hc.planes));
        let share = |n: usize| if splits && n >= GR_SPLIT_ROWS { Some(n.div_ceil(2)) } else { None };
        let own = |c: usize, n: usize, cut: Option<usize>| match cut {
            Some(m) if c == 0 => (0, m),
            Some(m) => (m, n - m),
            None => (0, n),
        };
        let drafter = li == nl && self.has_mtp() && st.mtp.is_some();
        {
            let p = st.pf.as_mut().unwrap();
            let PfState { sc, half, offs, perm, inj, gr, qsa, dense, mtp_from, .. } = p;
            let hf = half.as_mut().unwrap();
            // mixer phase per half (after the previous layer's y exchange of that half lands). Split: the GatedResiduals of both halves first, so that x crosses
            // while the other half computes
            let split = li >= first && rows.iter().all(|r| share(r.1).is_some());
            let order: Vec<(usize, bool)> = if split { (0..rows.len()).map(|h| (h, true)).chain((0..rows.len()).map(|h| (h, false))).collect() } else { (0..rows.len()).flat_map(|h| [(h, true), (h, false)]).collect() };
            for &(h, norm) in &order {
                let n = rows[h].1;
                if norm {
                    let cut = if split { share(n) } else { None };
                    let was = if split && li > first { cut } else { None }; // the rows whose streams each card holds so far
                    if li > 0 {
                        let (a, b) = if h == 0 { sc.split_at_mut(1) } else { hf.sc.split_at_mut(1) };
                        match was {
                            Some(m) => hf.x.finish_split(h, &mut a[0].y, &mut b[0].y, m * D, n * D).map_err(e)?,
                            None => hf.x.finish(h, &mut a[0].y, &mut b[0].y, n * D).map_err(e)?,
                        }
                        for c in 0..2 {
                            // E112: fused into the attention GatedResidual below when nothing (PLE) touches h in between
                            if li < nl && self.layers[li][c].ple.is_none() && gr_fuse() {
                                continue;
                            }
                            cu::set_device(self.devs[c]).map_err(e)?;
                            let (s, ij) = if h == 0 { (&mut sc[c], &inj[c]) } else { (&mut hf.sc[c], &hf.inj[c]) };
                            let (r0, m) = own(c, n, was);
                            cu::hc_inject_rows(&mut s.h.slice_mut(r0 * H, m * H), &s.y.slice(r0 * D, m * D), &ij.slice(r0 * 4, m * 4), m).map_err(e)?;
                        }
                    }
                    if li == nl {
                        if let (Some(m), true) = (was, drafter && (!mtp::ring_on() || pos0 + rows[h].0 + n > *mtp_from)) {
                            // the drafter's prompt pass runs on card 0 and reads every row's streams
                            let (a, b) = if h == 0 { sc.split_at_mut(1) } else { hf.sc.split_at_mut(1) };
                            hf.x.gather(h, &mut a[0].h, &b[0].h, m * H, n * H).map_err(e)?;
                        }
                        continue;
                    }
                    for c in 0..2 {
                        cu::set_device(self.devs[c]).map_err(e)?;
                        let (l, ls) = (&self.layers[li][c], &mut st.layers[li][c]);
                        let (s, ij, g) = if h == 0 { (&mut sc[c], &mut inj[c], &mut gr[c]) } else { (&mut hf.sc[c], &mut hf.inj[c], &mut hf.gr[c]) };
                        if staged && li == 0 {
                            hf.ev[c].x[h].wait().map_err(e)?;
                            cu::expand_streams(&mut s.h, &s.x, n).map_err(e)?;
                        }
                        if let (Some(pb), Some(ps)) = (&l.ple, ls.ple.as_mut()) {
                            if staged {
                                hf.ev[c].e[h].wait().map_err(e)?;
                            }
                            let (kr, vr) = (pb.key.rows(), pb.value.rows());
                            let mut key = s.work.slice_mut(0, n * kr);
                            gemm_any(&pb.key, &s.emb, &mut s.qx, &mut key, n, false)?;
                            gemm_any(&pb.value, &s.emb, &mut s.qx, &mut s.o, n, false)?;
                            if ple_rows_on() && kr == H && vr == D {
                                cu::ple_rows(&pb.w, ps, &key, &s.o, &mut s.h, &s.pos, n, EPS).map_err(e)?;
                            } else {
                                for j in 0..n {
                                    cu::ple_at(&pb.w, ps, &key.slice(j * kr, kr), &s.o.slice(j * vr, vr), &mut s.h.slice_mut(j * H, H), &s.pos.slice(j, 1), EPS).map_err(e)?;
                                }
                            }
                        }
                        let fused = li > 0 && l.ple.is_none() && gr_fuse();
                        if cut.is_some() {
                            let (r0, m) = own(c, n, cut);
                            gr_chunk_own(&l.attn_hc, s, g, ij, r0, m, if fused { Some(true) } else { None })?;
                        } else if fused {
                            gr_chunk_inj(&l.attn_hc, s, g, ij, n, true)?;
                        } else {
                            gr_chunk(&l.attn_hc, s, g, ij, n)?;
                        }
                    }
                    if let Some(m) = cut {
                        let (a, b) = if h == 0 { sc.split_at_mut(1) } else { hf.sc.split_at_mut(1) };
                        hf.x.share(h, &mut a[0].x, &mut b[0].x, m * D, n * D).map_err(e)?;
                    }
                } else if li < nl {
                    if split {
                        hf.x.shared(h).map_err(e)?;
                    }
                    for c in 0..2 {
                        cu::set_device(self.devs[c]).map_err(e)?;
                        let (l, ls) = (&self.layers[li][c], &mut st.layers[li][c]);
                        let s = if h == 0 { &mut sc[c] } else { &mut hf.sc[c] };
                        if c == 0 {
                            tap_dump(li, pos0 + rows[h].0, n, &s.x, tap_end)?;
                        }
                        self.mixer_chunk(l, ls, s, qsa[c].as_mut(), dense[c].as_mut(), n, st.kv_stage.get_mut(c), li, pos0 + rows[h].0, (pos0, pos0 + t))?;
                    }
                    let (a, b) = if h == 0 { sc.split_at(1) } else { hf.sc.split_at(1) };
                    match share(n) {
                        Some(m) if split => hf.x.start_split(h, &a[0].o, &b[0].o, m * D, n * D).map_err(e)?,
                        _ => hf.x.start(h, &a[0].o, &b[0].o, n * D).map_err(e)?,
                    }
                }
            }
            if li == nl {
                return Ok(());
            }
            // MoE phase per half
            for &(h, norm) in &order {
                let n = rows[h].1;
                let cut = if split { share(n) } else { None };
                if norm {
                    {
                        let (a, b) = if h == 0 { sc.split_at_mut(1) } else { hf.sc.split_at_mut(1) };
                        match cut {
                            Some(m) => hf.x.finish_split(h, &mut a[0].o, &mut b[0].o, m * D, n * D).map_err(e)?,
                            None => hf.x.finish(h, &mut a[0].o, &mut b[0].o, n * D).map_err(e)?,
                        }
                    }
                    for c in 0..2 {
                        cu::set_device(self.devs[c]).map_err(e)?;
                        let l = &self.layers[li][c];
                        let (s, ij, g) = if h == 0 { (&mut sc[c], &mut inj[c], &mut gr[c]) } else { (&mut hf.sc[c], &mut hf.inj[c], &mut hf.gr[c]) };
                        let (r0, m) = own(c, n, cut);
                        if cut.is_some() {
                            gr_chunk_own(&l.ffn_hc, s, g, ij, r0, m, Some(false))?;
                        } else {
                            gr_chunk_inj(&l.ffn_hc, s, g, ij, n, false)?;
                        }
                    }
                    if let Some(m) = cut {
                        let (a, b) = if h == 0 { sc.split_at_mut(1) } else { hf.sc.split_at_mut(1) };
                        hf.x.share(h, &mut a[0].x, &mut b[0].x, m * D, n * D).map_err(e)?;
                    }
                } else {
                    if split {
                        hf.x.shared(h).map_err(e)?;
                    }
                    for c in 0..2 {
                        cu::set_device(self.devs[c]).map_err(e)?;
                        let l = &self.layers[li][c];
                        let s = if h == 0 { &mut sc[c] } else { &mut hf.sc[c] };
                        moe_chunk(l, s, &mut offs[c], &mut perm[c], n, k, ne, (li, c, pos0 + rows[h].0))?;
                    }
                    let (a, b) = if h == 0 { sc.split_at(1) } else { hf.sc.split_at(1) };
                    match cut {
                        Some(m) => hf.x.start_split(h, &a[0].y, &b[0].y, m * D, n * D).map_err(e)?,
                        None => hf.x.start(h, &a[0].y, &b[0].y, n * D).map_err(e)?,
                    }
                }
            }
        }
        Ok(())
    }

    /// The end of a chunk whose layers have all run: the position, and the drafter's rows.
    fn chunk_close(&self, st: &mut TpState, tokens: &[u32], next: u32, pos0: usize, rows: &[(usize, usize)]) -> R<()> {
        let t = tokens.len();
        st.pos = pos0 + t;
        st.ple.pos = st.pos.saturating_sub(1);
        let (lo, hi) = if mtp::ring_on() { (st.pf.as_ref().unwrap().mtp_from, usize::MAX) } else { (0, cu::ATTN_MAX_CTX) };
        if self.has_mtp() && st.mtp.is_some() && pos0 < hi {
            for (h, &(r0, n)) in rows.iter().enumerate() {
                let p0 = pos0 + r0;
                if p0 >= hi {
                    break;
                }
                if p0 + n <= lo {
                    continue; // C5: these rows never re-enter a drafter window
                }
                let td = n.min(hi - p0);
                let nt: Vec<u32> = (r0..r0 + td).map(|i| if i + 1 < t { tokens[i + 1] } else { next }).collect();
                self.mtp_prefill_batch(st, &nt, p0, h)?;
            }
        }
        Ok(())
    }

    /// E104: rows per chunk. `WM_PREFILL_CHUNK` if set; else the existing scratch's size; else (T049: 4096 on Turing
    /// with room) the largest of 2048 / 1024 / 512 / 256 / 128 whose scratch (measured ~0.235 MiB per row with two pipelined halves, card 0
    /// with the drafter pass) plus 96 MiB fits the smaller free memory of the two cards. Chunk 2048 measured +2.4%
    /// over 1024 at 32K (expert tiles fill better); the scratch is released after the prompt (E097).
    fn plan_chunk(&self, st: &TpState) -> usize {
        if let Some(c) = std::env::var("WM_PREFILL_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()) {
            return c.clamp(8, if cu::compute_capability() >= 70 { 8192 } else { 2048 });
        }
        if let Some(p) = &st.pf {
            return if p.half.is_some() { 2 * p.cap } else { p.cap };
        }
        let min_free = || {
            self.devs
                .iter()
                .map(|&d| {
                    let _ = cu::set_device(d);
                    cu::mem_info().0 as f64 / 1048576.0
                })
                .fold(f64::INFINITY, f64::min)
        };
        // PP-4: two activation planes add a plane-2 row to the chunk Qx (4096 + 512 B) and to the chunk GatedResidual
        // scratch (8192 + 256 B) per row and card (both halves together); PP-7 (x2, fused): also the GR plane-2 scales
        // (1024 + 32 B); X2P-3 (x2, `WM_X2_GEMM=two`): no chunk GR planes, its 2 KiB SwiGLU scratch instead
        let per_row = 0.235
            + match std::env::var("WM_ACT").as_deref() {
                Ok("x2f") if cu::act_split() => 0.0135, // PP-15: adaptive x2 chunk scratch
                Ok("x2f") => 0.0125,
                Ok("x2") if std::env::var("WM_X2_GEMM").as_deref() == Ok("two") => 0.0065,
                Ok("x2") => 0.0135,
                _ => 0.0,
            }
            - if cu::gr_gl_needed() { 0.0 } else { 0.03125 }; // PS-1: no [t][8192] gate buffer in the GatedResidual scratch
        // T049: on Turing a chunk of 4096 rows fills the expert tiles and the pipelined halves better (+4-6% of prompt
        // speed measured); taken only while a further GiB stays free beside its ~1 GiB of scratch
        let turing = cu::compute_capability() >= 70;
        let pick = |free: f64| {
            if turing && per_row * 4096.0 + 1024.0 <= free {
                return 4096;
            }
            [2048usize, 1024, 512, 256, 128].into_iter().find(|&c| per_row * c as f64 + 96.0 <= free).unwrap_or(64)
        };
        let mut free = min_free();
        let mut c = pick(free);
        // short of the full chunk: in-process guests (the embedding service) give their memory back first
        if c < 2048 && self.devs.iter().map(|&d| cu::guest_release(d)).sum::<usize>() > 0 {
            free = min_free();
            c = pick(free);
        }
        if std::env::var("WM_MEM_LOG").as_deref() == Ok("1") {
            eprintln!("[mem] chunk plan: {c} rows (min free {free:.0} MiB)");
        }
        c
    }

    /// Host side of a chunk: token embeddings into `stage_x`, PLE n-gram rows into `stage_e` (E103: gathered from
    /// threads, `WM_PLE_THREADS`, default 12), positions; pushes the tokens into the PLE history.
    fn stage_host(&self, st: &mut TpState, tokens: &[u32], pos0: usize) -> Vec<i32> {
        let t = tokens.len();
        for &tok in tokens {
            st.ple.push_token(tok);
        }
        st.ple.pos = pos0 + t - 1;
        let TpState { pf, ple, img, .. } = st;
        let p = pf.as_mut().unwrap();
        p.stage_x.clear();
        for (j, &tok) in tokens.iter().enumerate() {
            // V1: a picture cell takes its row from the reader instead of the pad token's embedding
            match img.as_ref().and_then(|m| m.row(pos0 + j)) {
                Some(r) => p.stage_x.extend_from_slice(r),
                None => p.stage_x.extend_from_slice(&self.reference.embedding(tok)),
            }
        }
        p.stage_e.clear();
        p.stage_e.resize(t * D, 0.0);
        let nth = std::env::var("WM_PLE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(12usize);
        wm_ref::ple_embeddings(&self.reference, ple.tokens(), pos0, &mut p.stage_e, nth);
        (0..t).map(|j| (pos0 + j) as i32).collect()
    }

    /// C2: `mixer_chunk_inner` with a paged attention layer's KV staged whole: history rows [0, p0) from the host copy
    /// (unless this card's stage already holds the layer), the kernels on the stage as if resident, rows [p0, p0 + t)
    /// back to the host copy.
    #[allow(clippy::too_many_arguments)]
    fn mixer_chunk(&self, l: &TpLayer, ls: &mut LayerState, sc: &mut PrefillScratch, qsa: Option<&mut cu::QsaScratch>, dense: Option<&mut cu::QsaScratch>, t: usize, ks: Option<&mut KvStage>, li: usize, p0: usize, chunk: (usize, usize)) -> R<()> {
        let (ks, ast) = match (ks, &mut ls.mix) {
            (Some(ks), MixState::Attn(a)) if a.paged.is_some() => (ks, a),
            _ => return self.mixer_chunk_inner(l, ls, sc, qsa, dense, t),
        };
        let (kr, vr) = ast.row_bytes();
        let pg = ast.paged.take().unwrap();
        if ks.pending {
            ks.ev_done.wait().map_err(e)?;
            ks.pending = false;
        }
        if ks.layer != li {
            ks.layer = li;
            ks.upto = 0;
        }
        if ks.upto < p0 {
            pg.copy_rows(ks.k.as_mut_ptr() as *mut _, ks.upto, p0, kr, true, false).map_err(e)?;
            pg.copy_rows(ks.v.as_mut_ptr() as *mut _, ks.upto, p0, vr, false, false).map_err(e)?;
        }
        std::mem::swap(&mut ast.k, &mut ks.k);
        std::mem::swap(&mut ast.v, &mut ks.v);
        let r = self.mixer_chunk_inner(l, ls, sc, qsa, dense, t);
        let MixState::Attn(ast) = &mut ls.mix else { unreachable!() };
        std::mem::swap(&mut ast.k, &mut ks.k);
        std::mem::swap(&mut ast.v, &mut ks.v);
        let prefetch = std::env::var("WM_KV_PREFETCH").as_deref() != Ok("0");
        let cs = if prefetch {
            ks.ev_main.record().map_err(e)?;
            ks.ev_main.wait_on(ks.cs).map_err(e)?;
            ks.cs
        } else {
            cu::cur_stream()
        };
        pg.copy_rows_on(ks.k.as_mut_ptr() as *mut _, p0, p0 + t, kr, true, true, cs).map_err(e)?;
        pg.copy_rows_on(ks.v.as_mut_ptr() as *mut _, p0, p0 + t, vr, false, true, cs).map_err(e)?;
        ks.upto = p0 + t;
        // C4: after the chunk's last rows of this layer, load the next attention layer's history (this chunk's start;
        // or, past the last attention layer, the next chunk's first one) while the layers in between compute
        if prefetch && p0 + t == chunk.1 {
            let next = (li + 1..self.layers.len()).find(|&j| matches!(self.layers[j][0].mixer, Mixer::AttnPacked { .. } | Mixer::Attn { .. }));
            let target = match next {
                Some(j) => Some((j, chunk.0)),
                None if chunk.1 < ks.end => (0..self.layers.len()).find(|&j| matches!(self.layers[j][0].mixer, Mixer::AttnPacked { .. } | Mixer::Attn { .. })).map(|j| (j, chunk.1)),
                None => None,
            };
            if let Some((j, upto)) = target {
                if j != li {
                    let (hk, hv) = ks.hosts[j].as_ref().ok_or("C4: no host copy for the prefetched layer")?;
                    cu::kv_copy_rows(hk, ks.k.as_mut_ptr() as *mut _, 0, upto, kr, false, cs).map_err(e)?;
                    cu::kv_copy_rows(hv, ks.v.as_mut_ptr() as *mut _, 0, upto, vr, false, cs).map_err(e)?;
                    ks.layer = j;
                    ks.upto = upto;
                }
                ks.ev_done.record_on(cs).map_err(e)?;
                ks.pending = true;
            }
        }
        ast.paged = Some(pg);
        r
    }

    /// C2: before a prompt over paged KV: host segments to `end`, the decode pools released (their memory goes to one
    /// whole-layer stage per card), captured graphs dropped (they hold pool pointers).
    fn kv_stage_begin(&self, st: &mut TpState, end: usize) -> R<()> {
        if !Self::kv_paged(st) {
            return Ok(());
        }
        self.kv_grow(st, end)?;
        let end = end.div_ceil(4) * 4;
        st.graph = None;
        st.graph_nohead = None;
        if let Some(w) = st.win.as_mut() {
            w.drop_graphs();
        }
        let mut rb = (0, 0);
        for pair in st.layers.iter_mut() {
            for (c, ls) in pair.iter_mut().enumerate() {
                if let MixState::Attn(a) = &mut ls.mix {
                    cu::set_device(self.devs[c]).map_err(e)?;
                    a.pool_release().map_err(e)?;
                    rb = a.row_bytes();
                }
            }
        }
        st.kv_stage.clear();
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            let _m = cu::mem::scope(cu::mem::Tag::KvStage);
            st.kv_stage.push(KvStage {
                k: DeviceBuffer::new(end * rb.0 / 4).map_err(e)?,
                v: DeviceBuffer::new(end * rb.1 / 4).map_err(e)?,
                layer: usize::MAX,
                upto: 0,
                cs: cu::kv_copy_stream().map_err(e)?,
                ev_main: cu::Event::new().map_err(e)?,
                ev_done: cu::Event::new().map_err(e)?,
                pending: false,
                end,
                hosts: st
                    .layers
                    .iter()
                    .map(|p| match &p[c].mix {
                        MixState::Attn(a) => a.paged.as_ref().map(|g| g.host_segments()),
                        _ => None,
                    })
                    .collect(),
            });
        }
        Ok(())
    }

    /// C2: after the prompt: the stages freed, each layer's pool back with its fixed rows (positions < 2048) and the
    /// most recent pages (as many as the dynamic slots hold) loaded from the host copy, the residency map rebuilt.
    fn kv_stage_end(&self, st: &mut TpState) -> R<()> {
        if st.kv_stage.is_empty() {
            return Ok(());
        }
        for (c, ks) in st.kv_stage.iter().enumerate() {
            cu::set_device(self.devs[c]).map_err(e)?;
            ks.ev_main.record_on(ks.cs).map_err(e)?;
            ks.ev_main.synchronize().map_err(e)?;
        }
        st.kv_stage.clear();
        let end = st.pos;
        if self.kv_promote(st, end)? {
            return Ok(());
        }
        // SC144-6: a background session that only reads its prompt keeps no pool between its pieces
        if !st.promote && super::bg_pool_lazy() {
            st.pool_deferred = true;
            return Ok(());
        }
        self.kv_pool_setup(st, end)
    }

    /// C2: each paged layer's pool back with its fixed rows (positions < 2048) and the most recent pages (as many as
    /// the dynamic slots hold) loaded from the host copy, the residency map rebuilt (after a prompt; C10: after a
    /// demotion).
    pub(super) fn kv_pool_setup(&self, st: &mut TpState, end: usize) -> R<()> {
        st.pool_deferred = false;
        for pair in st.layers.iter_mut() {
            for (c, ls) in pair.iter_mut().enumerate() {
                if let MixState::Attn(a) = &mut ls.mix {
                    cu::set_device(self.devs[c]).map_err(e)?;
                    a.pool_alloc().map_err(e)?;
                    let (kr, vr) = a.row_bytes();
                    let (kp, vp) = (a.k.as_mut_ptr() as *mut u8, a.v.as_mut_ptr() as *mut u8);
                    let pg = a.paged.as_ref().unwrap();
                    pg.reset().map_err(e)?;
                    let fixed_end = end.min(cu::ATTN_MAX_CTX);
                    pg.copy_rows(kp as *mut _, 0, fixed_end, kr, true, false).map_err(e)?;
                    pg.copy_rows(vp as *mut _, 0, fixed_end, vr, false, false).map_err(e)?;
                    let nb = end.div_ceil(4);
                    if nb > cu::KV_FIXED {
                        let n = (nb - cu::KV_FIXED).min(pg.n_slots - cu::KV_FIXED);
                        let b0 = nb - n;
                        // pool row of position p (page b0..): (KV_FIXED + (p / 4 - b0)) * 4 + p % 4 = p + 4 (KV_FIXED - b0)
                        let shift = |base: *mut u8, row: usize| base.wrapping_add(4 * cu::KV_FIXED * row).wrapping_sub(4 * b0 * row);
                        pg.copy_rows(shift(kp, kr) as *mut _, 4 * b0, end, kr, true, false).map_err(e)?;
                        pg.copy_rows(shift(vp, vr) as *mut _, 4 * b0, end, vr, false, false).map_err(e)?;
                        pg.warm(b0, n).map_err(e)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// C8: after a paged prompt, when the whole context's KV fits on both cards with `WM_KV_PROMOTE_MARGIN` MiB to
    /// spare (default 384: the decode state that grows later), make every paged layer resident (rows uploaded from the
    /// host copy, pages and host copy released): the paged decode path's resolve and misses go away. `WM_KV_PROMOTE=0`
    /// keeps the pools. Later prompts over a promoted state take the resident path.
    pub(super) fn kv_promote(&self, st: &mut TpState, end: usize) -> R<bool> {
        // SC-1: a background session keeps its KV on the host until it is adopted
        if !st.promote || std::env::var("WM_KV_PROMOTE").as_deref() == Ok("0") {
            return Ok(false);
        }
        let fixed = std::env::var("WM_KV_PROMOTE_MARGIN").ok().and_then(|v| v.parse::<usize>().ok()).map(|m| m << 20);
        // C10: occupancy + WM_KV_GROW headroom when both cards fit it; Q6F-Q2: else the largest of 8K / 4K / 2K / 1K
        // (kv_grow then grows the buffers, or returns to paged KV when even 1K more does not fit)
        let need_with = |st: &TpState, c: usize, h: usize| -> usize {
            st.layers
                .iter()
                .map(|p| match &p[c].mix {
                    MixState::Attn(a) if a.paged.is_some() => {
                        let (kr, vr) = a.row_bytes();
                        // whole 2 MiB granules per buffer
                        let rows = super::kv_rows_h(end, a.cap, h);
                        (rows * kr).div_ceil(2 << 20) * (2 << 20) + (rows * vr).div_ceil(2 << 20) * (2 << 20)
                    }
                    _ => 0,
                })
                .sum()
        };
        let reserve = self.reserve();
        let hmin = if reserve > 0 { 8192 } else { 1024 };
        let mut room = [0usize; 2];
        for c in 0..2 {
            // the decode state still to come: GDN verify banks (4 per layer with MTP, V1 sizes them to the window),
            // plus 64 MiB for window scratch and captured graphs (C10, 96K with MTP: decode after the promotion used
            // 147-149 MiB per card, 94 of them banks; earlier 96)
            let banks: usize = if self.mtp.is_some() && st.mtp.is_some() {
                st.layers
                    .iter()
                    .map(|p| match &p[c].mix {
                        MixState::Gdn(g) if self.gdn_lazy() => if g.lazy.is_some() { 0 } else { 4 * cu::gdn_lazy_values(g.nk, g.nv) },
                        MixState::Gdn(g) if cu::gdn_win() => if g.log.is_some() { 0 } else { 4 * cu::GdnLog::values(g.nk, g.nv) },
                        MixState::Gdn(g) => (if cu::gdn_live_last() { 3usize } else { 4 }).saturating_sub(g.bank.len()) * 4 * (g.conv.len() + g.s.len()),
                        _ => 0,
                    })
                    .sum()
            } else {
                0
            };
            // SC144-7: plus the background reserve; while it is set, only an 8K headroom or more is worth a promotion
            // (a smaller one would demote again within a few requests)
            let margin = fixed.unwrap_or(banks + (64 << 20)) + reserve;
            let (need, need_min) = (need_with(st, c, 0), need_with(st, c, hmin));
            cu::set_device(self.devs[c]).map_err(e)?;
            let mut free = cu::mem_info().0;
            // short: in-process guests (the embedding service) give their memory back first
            if need > 0 && need + margin > free && cu::guest_release(self.devs[c]) > 0 {
                free = cu::mem_info().0;
            }
            if std::env::var("WM_MEM_LOG").is_ok() {
                eprintln!(
                    "[mem] C8 card {c}: resident KV needs {} MiB (minimal headroom {} MiB) + margin {} MiB, free {} MiB",
                    need >> 20,
                    need_min >> 20,
                    margin >> 20,
                    free >> 20
                );
            }
            if need == 0 || need_min + margin > free {
                return Ok(false);
            }
            room[c] = free - margin;
        }
        let Some(&h) = super::KV_HEADROOMS.iter().filter(|&&h| h == 0 || h >= hmin).find(|&&h| (0..2).all(|c| need_with(st, c, h) <= room[c])) else {
            return Ok(false);
        };
        // uploads queued on both cards (one sync per card at the end); the host copies retire with the state
        for pair in st.layers.iter_mut() {
            for (c, ls) in pair.iter_mut().enumerate() {
                if let MixState::Attn(a) = &mut ls.mix {
                    if a.paged.is_none() {
                        continue;
                    }
                    cu::set_device(self.devs[c]).map_err(e)?;
                    let (kr, vr) = a.row_bytes();
                    let _m = cu::mem::scope(cu::mem::Tag::KvMain);
                    // C10: sized to the occupancy plus headroom (grown by kv_grow when the state passes it)
                    let rows = super::kv_rows_h(end, a.cap, h);
                    let mut k = DeviceBuffer::<f32>::new(rows * kr / 4).map_err(e)?;
                    let mut v = DeviceBuffer::<f32>::new(rows * vr / 4).map_err(e)?;
                    let pg = a.paged.take().unwrap();
                    pg.copy_rows(k.as_mut_ptr() as *mut _, 0, end, kr, true, false).map_err(e)?;
                    pg.copy_rows(v.as_mut_ptr() as *mut _, 0, end, vr, false, false).map_err(e)?;
                    a.k = k;
                    a.v = v;
                    st.kv_retired.push(pg);
                }
            }
        }
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            cu::stream_synchronize().map_err(e)?;
        }
        st.kv_promoted_at = end;
        if std::env::var("WM_MEM_LOG").is_ok() {
            eprintln!("[mem] C8: paged KV promoted to resident at {end} positions (headroom {})", if h == 0 { "WM_KV_GROW".to_string() } else { format!("+{h}") });
        }
        Ok(true)
    }

    fn mixer_chunk_inner(&self, l: &TpLayer, ls: &mut LayerState, sc: &mut PrefillScratch, mut qsa: Option<&mut cu::QsaScratch>, mut dense: Option<&mut cu::QsaScratch>, t: usize) -> R<()> {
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
                        true,
                    )
                    .map_err(e)?;
                    j0 += n;
                }
                // A3: QSA keys / selection / sparse attention in sub-batches of QSA_ROWS (after every row's K/V is written)
                if let Some(qs) = qsa.as_deref_mut() {
                    // E106: both indexer projections once over the chunk (`WM_QSA_HOIST=0`: per sub-batch), into the free
                    // tail of `work` after the attention outputs
                    let hoist = std::env::var("WM_QSA_HOIST").as_deref() != Ok("0") && core.len() >= sc.cap * (ok + 640);
                    let (mut co, mut ex) = core.split_at_mut(sc.cap * ok);
                    let (mut raw_all, mut q_all) = ex.split_at_mut(sc.cap * 128);
                    let (Some(w), Some(cache)) = (&l.qsa, ls.qsa.as_mut()) else {
                        return Err("QSA scratch without QSA weights / cache".into());
                    };
                    if hoist {
                        cu::qsa_proj(w, &sc.x, D, t, &mut raw_all, &mut q_all).map_err(e)?;
                    }
                    let mut j0 = 0;
                    while j0 < t {
                        let n = (t - j0).min(QSA_ROWS);
                        let pos = sc.pos.slice(j0, n);
                        if hoist {
                            cu::qsa_keys_pre(w, cache, &raw_all.slice(j0 * 128, n * 128), &pos, n, self.rope_dims, self.rope_base, EPS).map_err(e)?;
                            cu::qsa_select_pre(w, cache, qs, &mut q_all.slice_mut(j0 * 512, n * 512), &pos, n, self.rope_dims, self.rope_base, EPS).map_err(e)?;
                        } else {
                            cu::qsa_keys(w, cache, &sc.x.slice(j0 * D, n * D), D, &pos, n, self.rope_dims, self.rope_base, EPS).map_err(e)?;
                            cu::qsa_select(w, cache, qs, &sc.x.slice(j0 * D, n * D), D, &pos, n, self.rope_dims, self.rope_base, EPS).map_err(e)?;
                        }
                        cu::attn_sel_rows(&big.slice(j0 * pr, n * pr), r0, r0 + r1, pr, q_norm, k_norm, ast, qs, &mut co.slice_mut(j0 * ok, n * ok), ok, &pos, n, self.rope_dims, self.rope_base, EPS, true, true)
                            .map_err(e)?;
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
        DevMat::Bf16(w, ..) => cu::sgemm_bf16(w, x, y, r, k, t).map_err(e),
        _ => Err("chunked prefill: unsupported matrix type (needs Q8 planes or f32)".into()),
    }
}

/// T109, evaluation only: `WM_TAP_DUMP=<file>` appends the mixer inputs a DFlash2 drafter reads (layers 20, 24, 28, 32, 36) of every prompt row:
/// i32 layer, first position, rows, then rows x 2048 f32. `WM_TAP_LAST=<n>`: only halves that reach into the last n rows of the prompt;
/// `WM_TAP_ALL=1`: every layer.
fn tap_dump(li: usize, p0: usize, n: usize, x: &DeviceBuffer<f32>, end: usize) -> R<()> {
    static F: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    let Some(f) = F.get_or_init(|| std::env::var("WM_TAP_DUMP").ok().and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).ok()).map(std::sync::Mutex::new)) else { return Ok(()) };
    let last = std::env::var("WM_TAP_LAST").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(usize::MAX);
    if !(matches!(li, 20 | 24 | 28 | 32 | 36) || std::env::var("WM_TAP_ALL").is_ok()) || (p0 + n).saturating_add(last) <= end {
        return Ok(());
    }
    use std::io::Write;
    let v = x.slice(0, n * D).to_vec().map_err(e)?;
    let mut b: Vec<u8> = [li as i32, p0 as i32, n as i32].iter().flat_map(|i| i.to_le_bytes()).collect();
    b.extend(v.iter().flat_map(|f| f.to_le_bytes()));
    f.lock().unwrap().write_all(&b).map_err(|x| x.to_string())
}

/// AQ12: a prompt's GatedResiduals split by rows between the cards, NVLink only (`WM_PF_GRSPLIT=0` reverts); pieces of fewer rows stay whole.
fn gr_split_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cu::on("WM_PF_GRSPLIT"))
}
const GR_SPLIT_ROWS: usize = 128;
/// AQ12: rows r0 .. r0 + m of a chunk's GatedResidual, with `gr_chunk_inj`'s injection of `sc.y` (`Some(true)`) or `sc.o` first. The same bits as those rows of the whole.
fn gr_chunk_own(g: &Gr, sc: &mut PrefillScratch, s: &mut cu::GrChunk, inj: &mut DeviceBuffer<f32>, r0: usize, m: usize, from_y: Option<bool>) -> R<()> {
    let (h, x, inj) = (&mut sc.h.slice_mut(r0 * H, m * H), &mut sc.x.slice_mut(r0 * D, m * D), &mut inj.slice_mut(r0 * 4, m * 4));
    match from_y {
        Some(y) => cu::gr_chunk_inj(h, &(if y { &sc.y } else { &sc.o }).slice(r0 * D, m * D), &g.norm, &g.down, &g.up, g.inject.as_ref(), s, x, inj, m, EPS).map_err(e),
        None => cu::gr_chunk(h, &g.norm, &g.down, &g.up, g.inject.as_ref(), s, x, inj, m, EPS).map_err(e),
    }
}

/// GatedResidual over the chunk: GEMM form (planes weights; `WM_PREFILL_GR=rows` reverts to sub-batches of 8).
/// E112: inject the sub-layer output (`sc.o`, or `sc.y` when `from_y`) into h, then the GatedResidual, fused into one
/// pass over h on the planes path (`WM_GR_FUSE=0`: the two calls).
fn gr_fuse() -> bool {
    static FUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FUSE.get_or_init(|| std::env::var("WM_GR_FUSE").as_deref() != Ok("0"))
}
fn gr_chunk_inj(g: &Gr, sc: &mut PrefillScratch, s: &mut cu::GrChunk, inj: &mut DeviceBuffer<f32>, t: usize, from_y: bool) -> R<()> {
    if !gr_fuse() || !g.planes || gr_rows_on() {
        cu::hc_inject_rows(&mut sc.h, if from_y { &sc.y } else { &sc.o }, inj, t).map_err(e)?;
        return gr_chunk(g, sc, s, inj, t);
    }
    let o = if from_y { &sc.y } else { &sc.o };
    cu::gr_chunk_inj(&mut sc.h, o, &g.norm, &g.down, &g.up, g.inject.as_ref(), s, &mut sc.x, inj, t, EPS).map_err(e)
}
fn gr_chunk(g: &Gr, sc: &mut PrefillScratch, s: &mut cu::GrChunk, inj: &mut DeviceBuffer<f32>, t: usize) -> R<()> {
    if !g.planes || gr_rows_on() {
        return gr_rows(g, sc, inj, t);
    }
    cu::gr_chunk(&sc.h, &g.norm, &g.down, &g.up, g.inject.as_ref(), s, &mut sc.x, inj, t, EPS).map_err(e)
}

/// `WM_PREFILL_GR=rows`, and X2P-3: under `WM_ACT=x2` the chunk GatedResidual runs the window kernels, which carry
/// both activation planes (the GEMM-form chunk kernels quantise to one plane).
fn gr_rows_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // PP-7: adaptive x2 has its own chunk GR on the fused GEMM; the two-pass GEMMs (`WM_X2_GEMM=two`) keep the window GR
    *ON.get_or_init(|| {
        std::env::var("WM_PREFILL_GR").as_deref() == Ok("rows")
            || (std::env::var("WM_ACT").as_deref() == Ok("x2") && std::env::var("WM_X2_GEMM").as_deref() == Ok("two"))
    })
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

/// Q6F-A1 study hook: `WM_DUMP_MOE=<dir>` writes the routed-expert inputs, weights and outputs of the
/// `WM_DUMP_MOE_CALL`-th (default 80: layer 20, first half, card 0 in the pipelined path) `moe_chunk` call, for the
/// standalone kernel bench `bench/kern/moe_bench.cu`. Never in Git (real weights).
/// Q6R: `WM_DUMP_MOE_CALL` may list several calls (`80,200,...`: one subdirectory `c<call>` each), and
/// `WM_DUMP_MOE_IDS=<file>` appends the routing of every call (u32 call, u32 t, then t x 8 i32 expert ids) for routing
/// statistics across layers, prompts and context lengths (4 calls per layer: two halves on each of the two cards).
fn moe_dump(l: &TpLayer, sc: &PrefillScratch, t: usize, ff: usize) -> R<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let ids_file = std::env::var("WM_DUMP_MOE_IDS").ok();
    let dir = std::env::var("WM_DUMP_MOE").ok();
    if ids_file.is_none() && dir.is_none() {
        return Ok(());
    }
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    if let Some(f) = ids_file {
        use std::io::Write;
        cu::synchronize().map_err(e)?;
        let ids = sc.ids.to_vec().map_err(e)?;
        let mut out = std::fs::OpenOptions::new().create(true).append(true).open(&f).map_err(|x| format!("{f}: {x}"))?;
        let mut rec = Vec::with_capacity(8 + t * 32);
        rec.extend_from_slice(&(call as u32).to_le_bytes());
        rec.extend_from_slice(&(t as u32).to_le_bytes());
        for v in &ids[..t * 8] {
            rec.extend_from_slice(&v.to_le_bytes());
        }
        out.write_all(&rec).map_err(|x| format!("{f}: {x}"))?;
    }
    let Some(dir) = dir else { return Ok(()) };
    let list = std::env::var("WM_DUMP_MOE_CALL").unwrap_or_else(|_| "80".into());
    let calls: Vec<usize> = list.split(',').filter_map(|v| v.trim().parse().ok()).collect();
    if !calls.contains(&call) {
        return Ok(());
    }
    let want = call;
    let dir = if calls.len() > 1 { format!("{dir}/c{call}") } else { dir };
    cu::synchronize().map_err(e)?;
    let w = |name: &str, b: &[u8]| std::fs::write(format!("{dir}/{name}"), b).map_err(|x| format!("{dir}/{name}: {x}"));
    fn bytes<T: Copy>(v: &[T]) -> &[u8] {
        // SAFETY: plain-old-data slices viewed as bytes for a file write.
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
    }
    std::fs::create_dir_all(&dir).map_err(|x| x.to_string())?;
    w("x.f32", bytes(&sc.x.to_vec().map_err(e)?[..t * D]))?;
    w("ids.i32", bytes(&sc.ids.to_vec().map_err(e)?[..t * 8]))?;
    w("wts.f32", bytes(&sc.wts.to_vec().map_err(e)?[..t * 8]))?;
    w("act.f32", bytes(&sc.act.to_vec().map_err(e)?[..t * 8 * ff]))?;
    w("y.f32", bytes(&sc.y.to_vec().map_err(e)?[..t * D]))?;
    w("gate.q6s", &l.gate_exps.to_vec().map_err(e)?)?;
    w("up.q6s", &l.up_exps.to_vec().map_err(e)?)?;
    w("down.q6s", &l.down_exps.to_vec().map_err(e)?)?;
    w("meta.txt", format!("t {t}\nff {ff}\ndim {D}\n").as_bytes())?;
    eprintln!("[dump] routed-expert call {want}: t = {t}, ff = {ff} -> {dir}");
    Ok(())
}

/// T018: the PLE block over all rows of a half in three launches (bitwise); `WM_PLE_ROWS=0`: two per row.
fn ple_rows_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cu::on("WM_PLE_ROWS"))
}

/// Routed + shared experts over the chunk.
#[allow(clippy::too_many_arguments)]
/// `at` = (layer, card, first position of the rows), for the PP-12 route dump.
#[allow(clippy::too_many_arguments)]
fn moe_chunk(l: &TpLayer, sc: &mut PrefillScratch, offs: &mut DeviceBuffer<i32>, perm: &mut DeviceBuffer<i32>, t: usize, k: usize, ne: usize, at: (usize, usize, usize)) -> R<()> {
    let rr = l.router.rows();
    if super::route::replay().is_some() {
        return Err("WM_ROUTE_REPLAY covers single-token decode only (chunked prefill would run unforced)".into());
    }
    if super::donor::on() {
        return Err("WM_DOWN_DONOR covers single-token decode only (chunked prefill would use the Q6_K down rows)".into());
    }
    if rr != ne + 1 || !(l.padded || l.q8.is_some()) || k != 8 || ne != 256 {
        return Err("chunked prefill needs the merged router, 256 experts top-8 and padded experts (defaults)".into());
    }
    let ff = l.ff;
    gemm_any(&l.router, &sc.x, &mut sc.qx, &mut sc.logits_r, t, true)?;
    cu::moe_route_rows(&sc.logits_r, rr, ne, k, &mut sc.ids, &mut sc.wts, t).map_err(e)?;
    if super::route::dump_on() {
        super::route::observe(at.0, at.1, at.2, t, &sc.logits_r, rr, ne, &sc.ids, &sc.wts)?;
    }
    cu::moe_sort(&sc.ids, t, offs, perm).map_err(e)?;
    if let Some((ex, blob)) = &l.q8 {
        cu::moe_q8_grouped(ex, true, *blob, offs, perm, &sc.x, &sc.wts, &mut sc.act, &mut sc.work, &mut sc.y, ff, D, t).map_err(e)?;
    } else {
        cu::moe_gate_up_g(&l.gate_exps, &l.up_exps, offs, perm, &sc.x, &mut sc.act, ff, D, t).map_err(e)?;
        cu::moe_down_g(&l.down_exps, offs, perm, &sc.wts, &sc.act, &mut sc.work, &mut sc.y, ff, D, k, t).map_err(e)?;
    }
    moe_dump(l, sc, t, ff)?;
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

impl<'a> TpEngine<'a> {
    /// E096: drafter rows pos0 .. pos0 + n for the chunk just committed (inputs: the trunk residual rows in card 0's
    /// prefill scratch `h`, the next tokens' embeddings), with the chunk kernels. Card 0's prefill scratch is free once
    /// the trunk chunk is done, so the drafter reuses it (its residual stream overwrites `h` after the input norms).
    fn mtp_prefill_batch(&self, st: &mut TpState, next: &[u32], pos0: usize, half: usize) -> R<()> {
        let m = self.mtp.as_ref().ok_or("no MTP drafter")?;
        cu::set_device(self.devs[0]).map_err(e)?;
        let n = next.len();
        let TpState { pf, mtp, img, .. } = st;
        let p = pf.as_mut().unwrap();
        let ms = mtp.as_mut().ok_or("no MTP state")?;
        if ms.side_pending {
            ms.ev_done.wait().map_err(e)?;
            ms.side_pending = false;
        }
        if p.mtp_dense.is_none() {
            p.mtp_dense = Some(cu::QsaScratch::new(cu::ATTN_MAX_CTX, QSA_ROWS, ms.kv.nh).map_err(e)?);
        }
        let sc = if half == 0 { &mut p.sc[0] } else { &mut p.half.as_mut().ok_or("no half")?.sc[0] };
        let (k, ff, ne) = (m.n_used, m.ff, m.n_exp);
        let sff = m.sh_gate.rows();
        let qr = m.qkv.rows();
        // rows per pass: what card 0's prefill scratch holds for the drafter's (wider) expert and shared buffers
        // rows per expert / shared-expert pass: card 0's prefill scratch holds fewer drafter rows (wider ff)
        let mut sb = n.min(sc.act.len() / (8 * ff)).min(sc.a.len() / sff).max(1);
        if m.split.is_some() {
            sb = sb.min(super::mtp::SPLIT_B); // V9: rows per exchange with card 1
        }
        if n > sc.logits_r.len() / ne.max(1) || n * (qr + 4096) > sc.work.len() {
            return Err(format!("E096: drafter chunk {n} too large for the prefill scratch (WM_MTP_PREFILL=windows)"));
        }
        // inputs: next-token embeddings
        let mut emb = Vec::with_capacity(n * D);
        for (i, &tk) in next.iter().enumerate() {
            // V1: row i's next token is cell pos0 + i + 1; a picture cell gives its reader row
            match img.as_ref().and_then(|m| m.row(pos0 + i + 1)) {
                Some(r) => emb.extend_from_slice(r),
                None => emb.extend_from_slice(&self.reference.embedding(tk)),
            }
        }
        sc.emb.slice_mut(0, n * D).copy_from(&emb).map_err(e)?;
        {
            let (mut hn, mut h2) = sc.work.split_at_mut(n * H);
            cu::mtp_rms_norm(&sc.h, &m.w_hn, &mut hn.slice_mut(0, n * H), H, n, EPS).map_err(e)?;
            // 4n stream rows, as many per GEMM as the quantisation scratch holds
            let step = (sc.qx.q.len() / D).max(1);
            let mut r0 = 0;
            while r0 < 4 * n {
                let rn = (4 * n - r0).min(step);
                gemm_any(&m.fc_hidden, &hn.slice(r0 * D, rn * D), &mut sc.qx, &mut h2.slice_mut(r0 * D, rn * D), rn, true)?;
                r0 += rn;
            }
        }
        cu::mtp_rms_norm(&sc.emb, &m.w_en, &mut sc.x, D, n, EPS).map_err(e)?;
        gemm_any(&m.fc_emb, &sc.x, &mut sc.qx, &mut sc.o, n, true)?;
        cu::mtp_bcast_add(&mut sc.h, &sc.work.slice(n * H, n * H), &sc.o, n).map_err(e)?;
        // attention block
        gr_chunk(&m.attn_gr, sc, &mut p.gr[0], &mut p.inj[0], n)?;
        {
            let (mut qkv, mut mid) = sc.work.split_at_mut(n * qr);
            gemm_any(&m.qkv, &sc.x, &mut sc.qx, &mut qkv.slice_mut(0, n * qr), n, true)?;
            let ds = p.mtp_dense.as_mut().unwrap();
            let mut j0 = 0;
            while j0 < n {
                let nn = (n - j0).min(QSA_ROWS);
                cu::attn_dense_rows(&qkv.slice(j0 * qr, nn * qr), 8192, 8704, qr, &m.q_norm, &m.k_norm, &mut ms.kv, ds, &mut mid.slice_mut(j0 * 4096, nn * 4096), 4096, &sc.pos.slice(j0, nn), nn, self.rope_dims, self.rope_base, EPS)
                    .map_err(e)?;
                if ms.kv.ring > 0 && pos0 + j0 + nn > cu::ATTN_MAX_CTX {
                    // C5: rows past 2048 over their ring lists
                    cu::ring_sel(&sc.pos.slice(j0, nn), nn, ms.kv.ring, ds).map_err(e)?;
                    cu::attn_sel_rows(&qkv.slice(j0 * qr, nn * qr), 8192, 8704, qr, &m.q_norm, &m.k_norm, &mut ms.kv, ds, &mut mid.slice_mut(j0 * 4096, nn * 4096), 4096, &sc.pos.slice(j0, nn), nn, self.rope_dims, self.rope_base, EPS, false, true)
                        .map_err(e)?;
                }
                j0 += nn;
            }
            gemm_any(&m.o, &mid.slice(0, n * 4096), &mut sc.qx, &mut sc.o, n, true)?;
        }
        cu::hc_inject_rows(&mut sc.h, &sc.o, &p.inj[0], n).map_err(e)?;
        // MoE block
        gr_chunk(&m.mlp_gr, sc, &mut p.gr[0], &mut p.inj[0], n)?;
        gemm_any(&m.router, &sc.x, &mut sc.qx, &mut sc.logits_r, n, true)?;
        cu::moe_route_rows(&sc.logits_r, ne, ne, k, &mut sc.ids, &mut sc.wts, n).map_err(e)?;
        let (gate, up, srows, skk) = match (&m.sh_gate, &m.sh_up) {
            (DevMat::Q8Planes(gate, rows, kk), DevMat::Q8Planes(up, ..)) if kk % 64 == 0 => (gate, up, *rows, *kk),
            _ => return Err("E096 needs planar drafter shared experts (WM_Q8_PLANES=1)".into()),
        };
        // E100: routed experts grouped by expert through the DP4A kernel (`WM_MTP_DP4A=0`: per-row Q8 kernels)
        let grouped = ne == 256 && k == 8 && ff % 256 == 0 && std::env::var("WM_MTP_DP4A").as_deref() != Ok("0");
        let mut j0 = 0;
        while j0 < n {
            let nn = (n - j0).min(sb);
            sc.qx.set(&sc.x, n * D)?;
            let (xq, xd) = (sc.qx.q.slice(j0 * D, nn * D), sc.qx.d.slice(j0 * D / 32, nn * D / 32));
            if let Some([g6, u6, d6]) = &m.q6 {
                // E102: Q6_K drafter experts: the trunk's grouped kernels (V9: card 0's ff half, card 1 the other)
                let fe = m.ff_card();
                // SC144-5: the drafter's shared card-1 scratch, else the state's own
                let mut shared = m.s1.as_ref().map(|x| x.lock()).transpose().map_err(|_| "drafter card-1 scratch: lock poisoned")?;
                let mut s1 = match shared.as_deref_mut() {
                    Some(x) => Some(x),
                    None => ms.s1.as_mut(),
                };
                if let (Some((_, q1)), Some(s1)) = (&m.split, s1.as_mut()) {
                    s1.start(q1, &sc.x.slice(j0 * D, nn * D), &sc.ids.slice(j0 * 8, nn * 8), &sc.wts.slice(j0 * 8, nn * 8), nn, k, true)?;
                }
                let (offs, perm) = (&mut p.offs[0], &mut p.perm[0]);
                cu::moe_sort(&sc.ids.slice(j0 * 8, nn * 8), nn, offs, perm).map_err(e)?;
                cu::moe_gate_up_g(g6, u6, offs, perm, &sc.x.slice(j0 * D, nn * D), &mut sc.act, fe, D, nn).map_err(e)?;
                cu::moe_down_g(d6, offs, perm, &sc.wts.slice(j0 * 8, nn * 8), &sc.act, &mut sc.work, &mut sc.y.slice_mut(j0 * D, nn * D), fe, D, k, nn).map_err(e)?;
                if let Some(s1) = s1.as_mut() {
                    s1.finish(&mut sc.y.slice_mut(j0 * D, nn * D), nn)?;
                }
            } else if grouped {
                let (offs, perm) = (&mut p.offs[0], &mut p.perm[0]);
                cu::moe_sort(&sc.ids.slice(j0 * 8, nn * 8), nn, offs, perm).map_err(e)?;
                cu::moe_q8_grouped(&m.experts, false, m.blob, offs, perm, &sc.x.slice(j0 * D, nn * D), &sc.wts.slice(j0 * 8, nn * 8), &mut sc.act, &mut sc.work, &mut sc.y.slice_mut(j0 * D, nn * D), ff, D, nn)
                    .map_err(e)?;
            } else {
                cu::mtp_gate_up_q8(&m.experts, m.blob, &sc.ids.slice(j0 * 8, nn * 8), &xq, &xd, &mut sc.act, ff, k, nn).map_err(e)?;
                cu::mtp_down_q8(&m.experts, m.blob, &sc.ids.slice(j0 * 8, nn * 8), &sc.wts.slice(j0 * 8, nn * 8), &sc.act, &mut sc.y.slice_mut(j0 * D, nn * D), ff, k, nn).map_err(e)?;
            }
            gate.gemm_swiglu(up, &xq, &xd, &mut sc.a, srows, skk, nn).map_err(e)?;
            gemm_any(&m.sh_down, &sc.a, &mut sc.qx, &mut sc.o.slice_mut(j0 * D, nn * D), nn, true)?;
            j0 += nn;
        }
        // the shared-expert gate logit per row (after the loop: gemm_any quantises into sc.qx)
        let gl_off = n * ne;
        if sc.logits_r.len() < gl_off + n * m.sh_inp.rows() {
            return Err("E096: logits scratch".into());
        }
        gemm_any(&m.sh_inp, &sc.x, &mut sc.qx, &mut sc.logits_r.slice_mut(gl_off, n * m.sh_inp.rows()), n, true)?;
        cu::gated_add_rows(&mut sc.y, &sc.o, &sc.logits_r.slice(gl_off, n * m.sh_inp.rows()), m.sh_inp.rows(), 0, n).map_err(e)?;
        cu::hc_inject_rows(&mut sc.h, &sc.y, &p.inj[0], n).map_err(e)?;
        ms.last = 0;
        Ok(())
    }
}
