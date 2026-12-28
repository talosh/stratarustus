//! H2 (docs/M3_PLAN.md Amendment 2): every layer split over two cards. Each card holds half of every projection
//! (GDN / attention heads, the ff half of every expert and of the shared expert, half the vocab). The hyper-connection
//! state, GatedResidual, router and PLE are replicated, so h stays bit-identical on both cards. Two host-staged
//! all-reduces per layer (mixer output, MoE output); the CPU enqueues a whole token without blocking.
use super::*;
use std::ops::Range;

mod mtp;
mod donor;
mod prefill;
mod route;
mod topk;
pub use route::{calib_flush, replay_header, replay_stats, token_hash, ReplayStats};
pub mod joint;
mod window;
pub use mtp::Pick;
pub use topk::{TopRow, TOPK_MAX};

struct TpLayer {
    ple: Option<PleBlock>,
    attn_hc: Gr,
    ffn_hc: Gr,
    mixer: Mixer,
    router: DevMat,
    sh_inp: DevMat,
    sh_gate: DevMat,
    sh_up: DevMat,
    sh_down: DevMat,
    gate_exps: DeviceBuffer<u8>,
    up_exps: DeviceBuffer<u8>,
    down_exps: DeviceBuffer<u8>,
    /// PP-14: donor down rows for listed experts (WM_DOWN_DONOR)
    down_donor: Option<donor::DonorDown>,
    ff: usize,    // this card's ff per expert
    padded: bool, // experts in 212-byte blocks (E041, `WM_Q6_PAD=1`)
    q8: Option<(DeviceBuffer<u8>, usize)>, // AQ1: Q8_0 experts as the file has them, (blocks, bytes per expert); gate / up / down_exps are empty then
    /// A3: the QSA indexer of an attention layer (replicated on both cards; BF16 as in the GGUF)
    qsa: Option<cu::QsaWeights>,
}

pub struct TpEngine<'a> {
    /// shared with the threads that stage a waiting piece's rows (AQ8)
    pub reference: std::sync::Arc<wm_ref::Model<'a>>,
    devs: [i32; 2],
    layers: Vec<[TpLayer; 2]>,
    out_hc: [Gr; 2],
    head: [DevMat; 2],
    rope_dims: usize,
    rope_base: f32,
    /// Resident bytes per card.
    pub resident: [usize; 2],
    /// Collect per-layer taps and routing (device-to-host copies per layer; off for speed runs).
    pub taps: bool,
    /// E050 (`WM_GPU_ARGMAX=1`): the head graph ends with a per-card argmax; `forward_greedy` reads 12 bytes per card.
    pub gpu_argmax: bool,
    /// E051 (`WM_AR_DIRECT=1`): mixer output projections write straight into the mapped exchange slot.
    pub ar_direct: bool,
    /// E061 (default; `WM_ADD_INJECT=0` reverts): exchange add fused with the hyper-connection inject.
    pub add_inject: bool,
    /// E078 (opt-in, `WM_MTP=<mtp-rt dir>`): the MTP drafter on card 0.
    mtp: Option<mtp::Mtp>,
    /// SC144-7: bytes per card that KV promotion and growth leave free (the server sets it while background work is
    /// queued, so a promoted foreground KV does not take what the background needs; 0: the C8 / C10 margins only)
    reserve: std::sync::atomic::AtomicUsize,
}

/// C10: resident KV rows for a state that must hold positions < `upto`: the occupancy plus `WM_KV_GROW` positions
/// (default 16384), in 4096-position steps, at most the capacity.
pub(crate) fn kv_rows_for(upto: usize, cap: usize) -> usize {
    let grow = std::env::var("WM_KV_GROW").ok().and_then(|v| v.parse().ok()).unwrap_or(16384usize);
    (upto + grow).div_ceil(4096).saturating_mul(4096).min(cap)
}

/// Q6F-Q1: initial QSA compressed-key capacity: occupancy-sized (grown by `qsa_grow`); `WM_QSA_FULL=1` sizes it to the
/// context ceiling as before.
fn qsa_rows0(cap: usize) -> usize {
    if std::env::var("WM_QSA_FULL").as_deref() == Ok("1") { cap } else { kv_rows_for(0, cap) }
}

/// C10: the minimal headroom when `kv_rows_for` does not fit: `upto` + 1024 positions in 1024-position steps.
pub(crate) fn kv_rows_min(upto: usize, cap: usize) -> usize {
    kv_rows_h(upto, cap, 1024)
}

/// R5K-3: the message of a failed device allocation (`CudaError` 2).
pub fn is_oom(m: &str) -> bool {
    m.contains("cuda error 2:")
}

/// Q6F-Q2: `upto` + `h` positions in 1024-position steps (`h` = 0: `kv_rows_for`).
pub(crate) fn kv_rows_h(upto: usize, cap: usize, h: usize) -> usize {
    if h == 0 {
        return kv_rows_for(upto, cap);
    }
    (upto + h).div_ceil(1024).saturating_mul(1024).min(cap)
}

/// Q6F-Q2: headroom candidates for promotion and growth, largest first (0: `kv_rows_for`); the last is `kv_rows_min`.
pub(crate) const KV_HEADROOMS: [usize; 5] = [0, 8192, 4096, 2048, 1024];

/// T031: host time of the decode steps in µs, summed (`WM_SERVE_PROF=1` prints them per request): window: staging, launch,
/// wait, accept; drafter: staging, launch, wait; counts of windows and passes.
pub static STEPS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];
pub(crate) struct Lap(std::time::Instant);
impl Lap {
    pub(crate) fn new() -> Self {
        Lap(std::time::Instant::now())
    }
    /// Time since the last lap goes to step `i`.
    pub(crate) fn to(&mut self, i: usize) {
        let n = std::time::Instant::now();
        STEPS[i].fetch_add((n - self.0).as_nanos() as u64 / 100, std::sync::atomic::Ordering::Relaxed);
        self.0 = n;
    }
}

/// Q6F-I1: a host copy of a state's recurrent and ring buffers at position `pos` (`TpEngine::checkpoint`).
/// SC144-6: background sessions allocate their page pool only before they decode (default; `WM_BG_POOL_LAZY=0`:
/// at creation and after every prompt piece, as before). Read once.
pub(crate) fn bg_pool_lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WM_BG_POOL_LAZY").as_deref() != Ok("0"))
}

/// SC-1: where a state keeps its attention KV.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvStorage {
    /// paged past 64K unless the whole KV fits (T023)
    Auto,
    Resident,
    /// host-backed pages with a device pool (contexts past ATTN_MAX_CTX)
    Paged,
}

/// SC-1: how a session state is built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateOpts {
    pub kv: KvStorage,
    /// paged KV is promoted to resident after a prompt when it fits (C8 / C10)
    pub promote: bool,
    /// the drafter's KV and scratch (when the engine has a drafter)
    pub mtp: bool,
}

impl StateOpts {
    /// The foreground default: `WM_KV_STORAGE=resident|paged|auto`, with the drafter.
    pub fn from_env() -> Self {
        let kv = match std::env::var("WM_KV_STORAGE").as_deref() {
            Ok("paged") => KvStorage::Paged,
            Ok("resident") => KvStorage::Resident,
            _ => KvStorage::Auto,
        };
        StateOpts { kv, promote: true, mtp: true }
    }
    /// A background session: paged KV (the host holds it; the device keeps its pool), with the drafter's cache, so
    /// that the session can become the foreground (its prompt pass writes the drafter rows as the foreground's does).
    /// `WM_BG_MTP=0`: without it (such a session can be adopted only when the foreground runs without drafts).
    pub fn background() -> Self {
        StateOpts {
            // sm_70+ (24 GB cards): resident where it fits, so that slices between foreground tokens can use decode's
            // windows (a paged state needs the chunked prompt pass, ~80 ms per call before its rows); Pascal: paged
            kv: match std::env::var("WM_BG_KV").as_deref() {
                Ok("paged") => KvStorage::Paged,
                Ok("resident") => KvStorage::Resident,
                Ok("auto") => KvStorage::Auto,
                _ if crate::after_pascal() => KvStorage::Auto,
                _ => KvStorage::Paged,
            },
            promote: false,
            mtp: std::env::var("WM_BG_MTP").as_deref() != Ok("0") }
    }
}

pub struct TpCheckpoint {
    pub pos: usize,
    bufs: Vec<Vec<f32>>,
    /// T028b: one pinned block per card instead (the buffers back to back, in `ck_bufs` order)
    pin: Option<[cu::PinnedHost<f32>; 2]>,
    /// NemoChonk's (`nemo/talk.rs`): the last window's tokens and how many rows of it count
    nemo: Option<(Vec<u32>, usize)>,
    /// AQ10: what `pin` is to hold still lies on the cards
    late: std::cell::RefCell<Option<Late>>,
}
/// AQ10: a checkpoint on the cards themselves (some 40 MB each), which takes no time to make; its way to RAM begins behind the first token (`send`), or when it is needed.
struct Snap {
    b: [DeviceBuffer<f32>; 2],
    devs: [i32; 2],
    /// the last copy from here to RAM
    out: std::cell::RefCell<Option<std::rc::Rc<[cu::Event; 2]>>>,
}
enum Late {
    Here(std::rc::Rc<Snap>),
    Sent(std::rc::Rc<[cu::Event; 2]>),
}
/// Such copies a state may have at a time.
const SNAPS: usize = 2;
impl TpCheckpoint {
    /// Its copy to RAM begins, beside whatever runs.
    pub fn send(&self) -> R<()> {
        let mut l = self.late.borrow_mut();
        let (Some(Late::Here(snap)), Some(pin)) = (l.as_ref(), self.pin.as_ref()) else { return Ok(()) };
        let cur = cu::cur_device();
        let go = |c: usize| -> R<cu::Event> {
            cu::set_device(snap.devs[c]).map_err(e)?;
            let s = cu::kv_copy_stream().map_err(e)?;
            cu::copy_d2h_pieces(&pin[c], &snap.b[c], snap.b[c].len(), s).map_err(e)?;
            let ev = cu::Event::new().map_err(e)?;
            ev.record_on(s).map_err(e)?;
            Ok(ev)
        };
        let evs = std::rc::Rc::new([go(0)?, go(1)?]);
        cu::set_device(cur).map_err(e)?;
        *snap.out.borrow_mut() = Some(evs.clone());
        *l = Some(Late::Sent(evs));
        Ok(())
    }
    /// It is in RAM when this returns.
    fn arrive(&self) -> R<()> {
        self.send()?;
        if let Some(Late::Sent(evs)) = self.late.borrow_mut().take() {
            for ev in evs.iter() {
                ev.synchronize().map_err(e)?;
            }
        }
        Ok(())
    }
    pub(crate) fn of_nemo(pos: usize, pin: [cu::PinnedHost<f32>; 2], last: Vec<u32>, kept: usize) -> Self {
        TpCheckpoint { pos, bufs: vec![], pin: Some(pin), nemo: Some((last, kept)), late: Default::default() }
    }
    pub(crate) fn nemo(&self) -> Option<(&[cu::PinnedHost<f32>; 2], &[u32], usize)> {
        self.pin.as_ref().zip(self.nemo.as_ref()).map(|(p, (l, k))| (p, &l[..], *k))
    }
    /// SC144-11: a copy, for when a parked conversation and the adopted one both hold its prefix (the caller has
    /// synchronised the cards). None when the pinned block cannot be allocated: that checkpoint is then not copied.
    pub fn try_clone(&self) -> Option<TpCheckpoint> {
        self.arrive().ok()?;
        let pin = match &self.pin {
            None => None,
            Some([a, b]) => {
                let [mut na, mut nb] = match self.nemo.as_ref().and_then(|_| spare_pin([a.as_slice().len(), b.as_slice().len()])) {
                    Some(p) => p,
                    None => [cu::PinnedHost::<f32>::new(a.as_slice().len()).ok()?, cu::PinnedHost::<f32>::new(b.as_slice().len()).ok()?],
                };
                na.as_mut_slice().copy_from_slice(a.as_slice());
                nb.as_mut_slice().copy_from_slice(b.as_slice());
                Some([na, nb])
            }
        };
        Some(TpCheckpoint { pos: self.pos, bufs: self.bufs.clone(), pin, nemo: self.nemo.clone(), late: Default::default() })
    }
}
/// T028b: blocks of dropped checkpoints, for the next ones (a server keeps a few checkpoints and replaces them as it goes).
struct CkPin([cu::PinnedHost<f32>; 2]);
// SAFETY: pinned host memory belongs to the process, not to a thread; a pooled block has one owner and no pending copies
unsafe impl Send for CkPin {}
static CK_POOL: std::sync::Mutex<Vec<CkPin>> = std::sync::Mutex::new(vec![]);
/// A dropped checkpoint's blocks of these lengths, for NemoChonk's next one (NM134). Both cards were waited for before it was dropped: `checkpoint` and `restore` end that way.
pub(crate) fn spare_pin(len: [usize; 2]) -> Option<[cu::PinnedHost<f32>; 2]> {
    let mut pool = CK_POOL.lock().ok()?;
    let i = pool.iter().position(|p| [0, 1].iter().all(|&c| p.0[c].as_slice().len() == len[c]))?;
    Some(pool.swap_remove(i).0)
}
/// Memory for `n` checkpoints of these lengths at once, so that no prompt waits for it (18 ms each).
pub(crate) fn stock_pins(len: [usize; 2], n: usize) -> R<()> {
    for _ in 0..n {
        let p = CkPin([cu::PinnedHost::new(len[0]).map_err(e)?, cu::PinnedHost::new(len[1]).map_err(e)?]);
        CK_POOL.lock().map_err(|_| "checkpoint pool")?.push(p);
    }
    Ok(())
}
impl Drop for TpCheckpoint {
    fn drop(&mut self) {
        // AQ10: nothing may still write into the blocks; a copy that has not begun is not needed any more
        if let Some(Late::Sent(evs)) = self.late.get_mut().take() {
            evs.iter().for_each(|ev| _ = ev.synchronize());
        }
        if let (Some(p), Ok(mut pool)) = (self.pin.take(), CK_POOL.lock()) {
            if pool.len() < if self.nemo.is_some() { 16 } else { 6 } {
                pool.push(CkPin(p));
            }
        }
    }
}

/// V1 (vision): picture rows for prompt cells (strata-vision SVE1 records, already projected to the model width). A
/// cell listed here takes its row in place of its token's embedding in the prompt pass, and the MTP drafter takes it
/// as that cell's "next token" input. The token id stays the image pad (the PLE n-gram hash reads it, as upstream).
#[derive(Default)]
pub struct ImgRows {
    /// absolute cell -> row index into `rows`
    pub cells: std::collections::HashMap<usize, usize>,
    /// [rows][D]
    pub rows: Vec<f32>,
}
impl ImgRows {
    pub fn row(&self, cell: usize) -> Option<&[f32]> {
        self.cells.get(&cell).map(|&r| &self.rows[r * D..(r + 1) * D])
    }
}

/// AQ3, drafts copied from the text (`copy::Copier`): window sizes, and what windows cost in ms (2x RTX 6000 with NVLink, Q6_K experts): one with the drafter's
/// drafts and its passes, and one of n given tokens with the drafter's catch-up. Only the ratios count; Q8_0 experts and cards without a link have about the same.
pub const COPY_ROWS: [usize; 3] = [4, 6, 8];
pub const COPY_COST: crate::copy::Cost = crate::copy::Cost { drafted: 10.4, base: 4.3, row: 1.05, draft: 0.65, yields: 1.3 };

impl TpState {
    /// AQ8: the chunk that waits there: its tokens, how many the layers done stand for.
    pub fn reading(&self) -> Option<(usize, usize)> {
        self.under.as_ref().map(|u| u.done(self.layers.len()))
    }
    /// ... and its first layer still waits for the host.
    pub fn staging(&self) -> bool {
        self.under.as_ref().is_some_and(|u| u.staging())
    }
}
pub struct TpState {
    layers: Vec<[LayerState; 2]>,
    /// V1: picture rows of the prompt being fed (None: text only); shared with the staging worker (T020)
    pub img: Option<std::sync::Arc<ImgRows>>,
    /// V1: the M-RoPE tables (one per card; the drafter shares card 0's), created at the first picture
    mrope: Vec<cu::MropeTable>,
    ple: wm_ref::State,
    sc: Vec<Scratch>,
    ar: cu::Allreduce2,
    pub pos: usize,
    /// A3: KV capacity in tokens (`new_state_ctx`); the QSA indexer runs when it exceeds ATTN_MAX_CTX.
    pub cap: usize,
    /// The whole-token graph (`WM_GRAPH=1`, taps off), captured on the first token.
    graph: Option<cu::Graph>,
    /// The same token without the final GatedResidual and vocabulary head (prompt positions whose logits are unused).
    graph_nohead: Option<cu::Graph>,
    use_graph: bool,
    /// SC-1: paged KV may be promoted to resident after a prompt (a background session: not until it is adopted)
    promote: bool,
    /// Verify-window scratch (E056), created on first use.
    win: Option<window::WinState>,
    /// A4: chunked-prefill scratch, created on first use.
    pf: Option<prefill::PfState>,
    /// AQ8: a chunk of a prompt that waits between two layers
    under: Option<prefill::Under>,
    /// AQ10: checkpoints on the cards, on their way to RAM or free for the next
    snaps: Vec<std::rc::Rc<Snap>>,
    /// T020: pinned host slots of the prompt staging, kept between prompts
    stage_slots: Vec<prefill::StageSlot>,
    /// C2: per-card whole-layer KV staging while a prompt runs over paged KV (empty otherwise).
    kv_stage: Vec<prefill::KvStage>,
    /// C8: host copies of promoted layers, freed with the state (freeing pinned memory synchronises the device)
    kv_retired: Vec<cu::KvPaged>,
    /// C10: the position at which the paged KV was promoted (0: not promoted); the host copies hold rows below it
    kv_promoted_at: usize,
    /// SC144-6: a paged state whose page pool is not allocated yet (a background session that has only read its
    /// prompt): `kv_pool_ready` sets it up before the first decode step
    pool_deferred: bool,
    /// E078: the drafter's KV cache and scratch (when the engine has one).
    mtp: Option<mtp::MtpState>,
    /// Host time to enqueue the last token (up to the logits download), µs: diagnostic for launch-bound decode.
    pub enqueue_us: f64,
    /// RC2-G2: per-card top-k outputs, created on first use.
    topk: Vec<topk::TopkBuf>,
    /// T112: (bank, rows kept) of the last window, which the recurrent layers' `s` and `conv` do not hold yet (`gdn_settle`)
    gdn_open: Option<(usize, usize)>,
    /// RC2-G11: single-token staging, created on first use (`WM_TOK_STAGE=0`: the synchronous uploads).
    tok: Option<TokStage>,
}

/// RC2-G11: the single-token host side as E084's windows: the embedding row, the PLE rows and the position in pinned
/// memory with async copies and the 4-stream expansion on the device (was three synchronous pageable uploads per
/// card); the argmax shards come back through async copies into pinned memory (was two pageable downloads).
struct TokStage {
    f: cu::PinnedHost<f32>,  // [2 D]: embedding | PLE rows
    p: cu::PinnedHost<i32>,  // [1]: position
    am: cu::PinnedHost<f32>, // [8]: card c's argmax shard at 4 c
    /// per card: "staging copies done" (guards the pinned buffers) and the launch order around a two-card graph
    done: [cu::Event; 2],
    order: [cu::Event; 2],
    used: bool,
}

fn tok_stage_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WM_TOK_STAGE").as_deref() != Ok("0"))
}

/// A3: the indexer weights of attention layer `l` (BF16 projections as in the GGUF).
fn qsa_weights(files: &[GgufFile], l: usize) -> R<cu::QsaWeights> {
    let b = |s: &str| format!("blk.{l}.indexer.{s}");
    let u16s = |n: &str| -> R<Vec<u16>> {
        let (bb, ty, _, _) = tensor(files, &b(n))?;
        if ty != dequant::BF16 {
            return Err(format!("{}: indexer projections must be BF16 (type {ty})", b(n)));
        }
        Ok(bb.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    };
    cu::QsaWeights::bf16(&u16s("q_proj.weight")?, &u16s("k_proj.weight")?, &dev_f32_host(files, &b("q_norm.weight"))?, &dev_f32_host(files, &b("k_norm.weight"))?).map_err(e)
}
fn dev_f32_host(files: &[GgufFile], name: &str) -> R<Vec<f32>> {
    let (bb, ty, _, _) = tensor(files, name)?;
    if ty != dequant::F32 {
        return Err(format!("{name}: expected F32"));
    }
    Ok(bb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn mat_bytes(m: &DevMat) -> usize {
    m.bytes()
}

impl<'a> TpEngine<'a> {
    pub fn load(files: &'a [GgufFile], devs: [i32; 2]) -> R<Self> {
        // T108: known before the arena maps its first region, which then gets the other card's access too
        mtp::mtp_peer(devs[0], devs[1])?;
        // V2: the weights in shared chunks (no 2 MiB rounding per tensor); `WM_ARENA=0` reverts
        let _arena = cu::mem::arena();
        let tl = std::time::Instant::now();
        let mut lt = [0f64; 5]; // V3 load phases: reference, mixer, ple, experts, rest of the layer
        let reference = wm_ref::Model::load(files)?;
        lt[0] = tl.elapsed().as_secs_f64();
        let meta_u = |k: &str| files.iter().find_map(|f| f.meta_u64(k)).ok_or(format!("missing {k}"));
        let n_layer = meta_u("qwen4exp.block_count")? as usize;
        let n_exp = reference.n_expert();
        // E035: dense projections consumed by mvq may be repacked into Q8 planes (same bits out)
        let pack_q8 = std::env::var("WM_Q8_PLANES").as_deref() == Ok("1");
        let merge_router = std::env::var("WM_MERGE_ROUTER").as_deref() != Ok("0");
        let pad_q6 = std::env::var("WM_Q6_PAD").as_deref() != Ok("0"); // E041, default since E044
        let pack_gdn = pack_q8 && std::env::var("WM_GDN_PACK").as_deref() != Ok("0"); // E049
        let pack_attn = pack_q8 && std::env::var("WM_ATTN_PACK").as_deref() != Ok("0"); // E052
        let proj = |name: &str, rs: Option<&[Range<usize>]>, cs: Option<&[Range<usize>]>| -> R<DevMat> {
            let (bb, ty, k, rows) = tensor(files, name)?;
            let (v, r2, k2) = shard_bytes(bb, ty, k, rows, rs, cs);
            if pack_q8 && ty == dequant::Q8_0 {
                Ok(DevMat::Q8Planes(cu::Q8Planes::from_gguf(&v).map_err(e)?, r2, k2))
            } else {
                DevMat::from_raw(&v, ty, r2, k2)
            }
        };
        let mut resident = [0usize; 2];
        let mut layers = vec![];
        for l in 0..n_layer {
            let b = |s: &str| format!("blk.{l}.{s}");
            let has = |s: &str| files.iter().any(|f| f.tensor(&b(s)).is_some());
            let mut pair = vec![];
            for (c, &dev) in devs.iter().enumerate() {
                cu::set_device(dev).map_err(e)?;
                let r = |a: usize, n: usize| a..a + n;
                let t_l = std::time::Instant::now();
                let _m = cu::mem::scope(cu::mem::Tag::WDense);
                let mixer = if has("ssm_out.weight") {
                    // K heads 8c..8c+7; V heads 8c..8c+7 and 16+8c..16+8c+7 (V head j uses K head j % 16)
                    let qkv: Vec<Range<usize>> = vec![r(1024 * c, 1024), r(2048 + 1024 * c, 1024), r(4096 + 1024 * c, 1024), r(6144 + 1024 * c, 1024)];
                    let vrows: Vec<Range<usize>> = vec![r(1024 * c, 1024), r(2048 + 1024 * c, 1024)];
                    let vheads: Vec<Range<usize>> = vec![r(8 * c, 8), r(16 + 8 * c, 8)];
                    let w = cu::GdnWeights {
                        conv_w: into_f32(DevMat::shard(files, &b("ssm_conv1d.weight"), Some(&qkv), None)?, "conv")?,
                        a: into_f32(DevMat::shard(files, &b("ssm_a"), None, Some(&vheads))?, "ssm_a")?,
                        dt_bias: into_f32(DevMat::shard(files, &b("ssm_dt.bias"), None, Some(&vheads))?, "dt")?,
                        norm: dev_f32(files, &b("ssm_norm.weight"))?,
                    };
                    let parts = [("attn_qkv.weight", &qkv), ("attn_gate.weight", &vrows), ("ssm_beta.weight", &vheads), ("ssm_alpha.weight", &vheads)];
                    let all_q8 = parts.iter().all(|(n, _)| tensor(files, &b(n)).map(|t| t.1 == dequant::Q8_0 && t.2 == D).unwrap_or(false));
                    if pack_gdn && all_q8 {
                        // E049: the four row shards stacked into one planar matrix (one launch, same per-row bits)
                        let (mut blocks, mut rows) = (vec![], [0usize; 4]);
                        for (i, (n, rs)) in parts.iter().enumerate() {
                            let (bb, ty, k, nrows) = tensor(files, &b(n))?;
                            let (v, r2, _) = shard_bytes(bb, ty, k, nrows, Some(rs), None);
                            blocks.extend_from_slice(&v);
                            rows[i] = r2;
                        }
                        let total = rows.iter().sum();
                        Mixer::GdnPacked {
                            proj: DevMat::Q8Planes(cu::Q8Planes::from_gguf(&blocks).map_err(e)?, total, D),
                            rows,
                            w,
                            out: proj(&b("ssm_out.weight"), None, Some(&vrows))?,
                        }
                    } else {
                    Mixer::Gdn {
                        qkv: proj(&b("attn_qkv.weight"), Some(&qkv), None)?,
                        z: proj(&b("attn_gate.weight"), Some(&vrows), None)?,
                        beta: proj(&b("ssm_beta.weight"), Some(&vheads), None)?,
                        alpha: proj(&b("ssm_alpha.weight"), Some(&vheads), None)?,
                        w,
                        out: proj(&b("ssm_out.weight"), None, Some(&vrows))?,
                    }
                    }
                } else {
                    // q heads 8c..8c+7 ([q | gate] 512 rows each), kv head c
                    let qr = [r(4096 * c, 4096)];
                    let kr = [r(256 * c, 256)];
                    let parts = [("attn_q.weight", &qr), ("attn_k.weight", &kr), ("attn_v.weight", &kr)];
                    let all_q8 = parts.iter().all(|(n, _)| tensor(files, &b(n)).map(|t| t.1 == dequant::Q8_0 && t.2 == D).unwrap_or(false));
                    if pack_attn && all_q8 {
                        let (mut blocks, mut rows) = (vec![], [0usize; 3]);
                        for (i, (n, rs)) in parts.iter().enumerate() {
                            let (bb, ty, k, nrows) = tensor(files, &b(n))?;
                            let (v, r2, _) = shard_bytes(bb, ty, k, nrows, Some(&rs[..]), None);
                            blocks.extend_from_slice(&v);
                            rows[i] = r2;
                        }
                        let total = rows.iter().sum();
                        Mixer::AttnPacked {
                            proj: DevMat::Q8Planes(cu::Q8Planes::from_gguf(&blocks).map_err(e)?, total, D),
                            rows,
                            q_norm: dev_f32(files, &b("attn_q_norm.weight"))?,
                            k_norm: dev_f32(files, &b("attn_k_norm.weight"))?,
                            out: proj(&b("attn_output.weight"), None, Some(&[r(2048 * c, 2048)]))?,
                        }
                    } else {
                    Mixer::Attn {
                        q: proj(&b("attn_q.weight"), Some(&[r(4096 * c, 4096)]), None)?,
                        k: proj(&b("attn_k.weight"), Some(&[r(256 * c, 256)]), None)?,
                        v: proj(&b("attn_v.weight"), Some(&[r(256 * c, 256)]), None)?,
                        q_norm: dev_f32(files, &b("attn_q_norm.weight"))?,
                        k_norm: dev_f32(files, &b("attn_k_norm.weight"))?,
                        out: proj(&b("attn_output.weight"), None, Some(&[r(2048 * c, 2048)]))?,
                    }
                    }
                };
                lt[1] += t_l.elapsed().as_secs_f64();
                let t_l = std::time::Instant::now();
                let _m = cu::mem::scope(cu::mem::Tag::WPle);
                let ple = if reference.has_ple(l) {
                    Some(PleBlock {
                        w: cu::PleWeights {
                            norm_key: dev_f32(files, &b("ple_norm_key.weight"))?,
                            norm_query: dev_f32(files, &b("ple_norm_query.weight"))?,
                            norm_conv: dev_f32(files, &b("ple_norm_conv.weight"))?,
                            conv: dev_f32(files, &b("ple_conv1d.weight"))?,
                        },
                        key: DevMat::upload_bf16(files, &b("ple_key.weight"))?,
                        value: DevMat::upload_bf16(files, &b("ple_value.weight"))?,
                    })
                } else {
                    None
                };
                // routed experts: ff half c of every expert
                lt[2] += t_l.elapsed().as_secs_f64();
                let t_l = std::time::Instant::now();
                let _m = cu::mem::scope(cu::mem::Tag::WExperts);
                let (gb, gty, gk, grows) = tensor(files, &b("ffn_gate_exps.weight"))?;
                let ff_all = grows / n_exp;
                let ff = ff_all / 2;
                let erows: Vec<Range<usize>> = (0..n_exp).map(|ex| r(ex * ff_all + ff * c, ff)).collect();
                let q6 = |name: &str, rs: Option<&[Range<usize>]>, cs: Option<&[Range<usize>]>| -> R<DeviceBuffer<u8>> {
                    let (bb, ty, k, rows) = tensor(files, &b(name))?;
                    // PP-16: zero-byte refit blocks (WM_Q6_PATCH), routed down projections only
                    let patched = if name == "ffn_down_exps.weight" { donor::q6_patched(l, bb) } else { None };
                    let bb: &[u8] = patched.as_deref().unwrap_or(bb);
                    if ty != dequant::Q6_K {
                        return Err(format!("{name}: the engine takes Q6_K or Q8_0 experts, one format per layer"));
                    }
                    // V3: shard + pad in one multi-threaded pass (`WM_LOAD_PAR=0`: the two single-threaded steps)
                    if std::env::var("WM_LOAD_PAR").as_deref() != Ok("0") {
                        let (v, ..) = shard_bytes_par(bb, ty, k, rows, rs, cs, pad_q6);
                        return DeviceBuffer::from_slice(&v).map_err(e);
                    }
                    let (v, ..) = shard_bytes(bb, ty, k, rows, rs, cs);
                    if pad_q6 {
                        DeviceBuffer::from_slice(&cu::q6k_split8(&v)).map_err(e)
                    } else {
                        DeviceBuffer::from_slice(&v).map_err(e)
                    }
                };
                let _ = (gb, gk);
                // AQ1: Q8_0 experts stay as they are, one block per expert (gate, up, down); each layer has its own format
                let q8 = if gty == dequant::Q8_0 {
                    if std::env::var("WM_Q6_PATCH").is_ok() {
                        return Err("WM_Q6_PATCH is for Q6_K experts".into());
                    }
                    let part = |name: &str, rs: Option<&[Range<usize>]>, cs: Option<&[Range<usize>]>| -> R<Vec<u8>> {
                        let (bb, ty, k, rows) = tensor(files, &b(name))?;
                        if ty != gty {
                            return Err(format!("{name}: a layer's experts need one format"));
                        }
                        Ok(shard_bytes_par(bb, ty, k, rows, rs, cs, false).0)
                    };
                    let p = [part("ffn_gate_exps.weight", Some(&erows), None)?, part("ffn_up_exps.weight", Some(&erows), None)?, part("ffn_down_exps.weight", None, Some(&[r(ff * c, ff)]))?];
                    let (all, blob) = cu::q8_experts([&p[0], &p[1], &p[2]], n_exp, D, ff);
                    Some((DeviceBuffer::from_slice(&all).map_err(e)?, blob))
                } else {
                    None
                };
                let gate_exps = if q8.is_some() { DeviceBuffer::new(1).map_err(e)? } else { q6("ffn_gate_exps.weight", Some(&erows), None)? };
                let up_exps = if q8.is_some() { DeviceBuffer::new(1).map_err(e)? } else { q6("ffn_up_exps.weight", Some(&erows), None)? };
                let down_exps = if q8.is_some() { DeviceBuffer::new(1).map_err(e)? } else { q6("ffn_down_exps.weight", None, Some(&[r(ff * c, ff)]))? };
                let down_donor = donor::load(l, c, ff, D)?;
                lt[3] += t_l.elapsed().as_secs_f64();
                let t_l = std::time::Instant::now();
                let sff = tensor(files, &b("ffn_gate_shexp.weight"))?.3 / 2;
                let layer = TpLayer {
                    ple,
                    attn_hc: { let _m = cu::mem::scope(cu::mem::Tag::WHc); Gr::load(files, &b("hc_attn"), true)? },
                    ffn_hc: { let _m = cu::mem::scope(cu::mem::Tag::WHc); Gr::load(files, &b("hc_ffn"), true)? },
                    mixer,
                    // E044: the shared-expert gate row appended to the router (one matvec, 257 rows)
                    router: {
                        let _m = cu::mem::scope(cu::mem::Tag::WRouter);
                        let (rb, rty, rk, rrows) = tensor(files, &b("ffn_gate_inp.weight"))?;
                        let (sb, sty, sk, srows) = tensor(files, &b("ffn_gate_inp_shexp.weight"))?;
                        if merge_router && rty == dequant::F32 && sty == dequant::F32 && rk == sk && srows == 1 {
                            let mut v = rb.to_vec();
                            v.extend_from_slice(sb);
                            // T105 (`WM_ROUTER_BF16=1`, opt-in): the GGUF widened these from BF16; kept as BF16 when that loses nothing
                            let exact = std::env::var("WM_ROUTER_BF16").as_deref() == Ok("1") && v.chunks_exact(4).all(|x| x[0] == 0 && x[1] == 0);
                            if exact {
                                let h: Vec<u16> = v.chunks_exact(4).map(|x| u16::from_le_bytes([x[2], x[3]])).collect();
                                DevMat::Bf16(DeviceBuffer::from_slice(&h).map_err(e)?, rrows + 1, rk)
                            } else {
                                DevMat::from_raw(&v, rty, rrows + 1, rk)?
                            }
                        } else {
                            DevMat::upload(files, &b("ffn_gate_inp.weight"))?
                        }
                    },
                    sh_inp: { let _m = cu::mem::scope(cu::mem::Tag::WRouter); DevMat::upload(files, &b("ffn_gate_inp_shexp.weight"))? },
                    sh_gate: { let _m = cu::mem::scope(cu::mem::Tag::WShared); proj(&b("ffn_gate_shexp.weight"), Some(&[r(sff * c, sff)]), None)? },
                    sh_up: { let _m = cu::mem::scope(cu::mem::Tag::WShared); proj(&b("ffn_up_shexp.weight"), Some(&[r(sff * c, sff)]), None)? },
                    sh_down: { let _m = cu::mem::scope(cu::mem::Tag::WShared); proj(&b("ffn_down_shexp.weight"), None, Some(&[r(sff * c, sff)]))? },
                    gate_exps,
                    up_exps,
                    down_exps,
                    down_donor,
                    ff,
                    padded: pad_q6 && q8.is_none(),
                    q8,
                    qsa: if has("indexer.q_proj.weight") { let _m = cu::mem::scope(cu::mem::Tag::WQsa); Some(qsa_weights(files, l)?) } else { None },
                };
                let mut bytes = layer.attn_hc.bytes() + layer.ffn_hc.bytes() + layer.gate_exps.len() + layer.up_exps.len() + layer.down_exps.len() + layer.q8.as_ref().map_or(0, |x| x.0.len()) + layer.down_donor.as_ref().map_or(0, |d| d.bank.len());
                bytes += match &layer.mixer {
                    Mixer::Gdn { qkv, z, beta, alpha, out, .. } => mat_bytes(qkv) + mat_bytes(z) + mat_bytes(beta) + mat_bytes(alpha) + mat_bytes(out),
                    Mixer::GdnPacked { proj, out, .. } | Mixer::AttnPacked { proj, out, .. } => mat_bytes(proj) + mat_bytes(out),
                    Mixer::Attn { q, k, v, out, .. } => mat_bytes(q) + mat_bytes(k) + mat_bytes(v) + mat_bytes(out),
                };
                bytes += [&layer.router, &layer.sh_inp, &layer.sh_gate, &layer.sh_up, &layer.sh_down].iter().map(|m| m.bytes()).sum::<usize>();
                if let Some(p) = &layer.ple {
                    bytes += p.key.bytes() + p.value.bytes();
                }
                bytes += layer.qsa.as_ref().map_or(0, |q| q.bytes());
                resident[c] += bytes;
                pair.push(layer);
                lt[4] += t_l.elapsed().as_secs_f64();
            }
            let p1 = pair.pop().unwrap();
            let p0 = pair.pop().unwrap();
            layers.push([p0, p1]);
        }
        if std::env::var("WM_LOAD_TIME").as_deref() == Ok("1") {
            eprintln!("[load] reference {:.1} s, mixers {:.1} s, ple {:.1} s, experts {:.1} s, rest {:.1} s; layers done at {:.1} s", lt[0], lt[1], lt[2], lt[3], lt[4], tl.elapsed().as_secs_f64());
        }
        let head_rows = tensor(files, "output.weight")?.3;
        // V4: card 0's share of the vocab rows (`WM_HEAD0`, a fraction; 0.5 = the even split), rounded to 256 rows.
        // Card 0 also holds the drafter, so a smaller share balances free memory.
        let f0: f64 = std::env::var("WM_HEAD0").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5);
        let half = ((head_rows as f64 * f0.clamp(0.0, 1.0) / 256.0).round() as usize * 256).clamp(256, head_rows - 256);
        let mut out_hc = vec![];
        let mut head = vec![];
        for (c, &dev) in devs.iter().enumerate() {
            cu::set_device(dev).map_err(e)?;
            let _m = cu::mem::scope(cu::mem::Tag::WHc);
            out_hc.push(Gr::load(files, "output_hc", false)?);
            let _m2 = cu::mem::scope(cu::mem::Tag::WHead);
            let rs = if c == 0 { 0..half } else { half..head_rows };
            head.push(proj("output.weight", Some(&[rs]), None)?);
            resident[c] += out_hc[c].bytes() + head[c].bytes();
        }
        let rope_base = files
            .iter()
            .find_map(|f| f.metadata.get("qwen4exp.rope.freq_base"))
            .and_then(|v| v.as_f64())
            .ok_or("missing rope.freq_base")? as f32;
        let h1 = head.pop().unwrap();
        let h0 = head.pop().unwrap();
        let head0_planes = matches!(h0, DevMat::Q8Planes(..));
        let o1 = out_hc.pop().unwrap();
        let o0 = out_hc.pop().unwrap();
        // E071: shared-K attention scores (default; WM_ATTN_SCORE8=0 reverts)
        let score8 = std::env::var("WM_ATTN_SCORE8").as_deref() != Ok("0");
        for &d in devs.iter() {
            cu::set_device(d).map_err(e)?;
            cu::attn_set_score8(score8).map_err(e)?;
            cu::qsa_comp_init().map_err(e)?;
        }
        x2_filter(&layers, &[&o0, &o1], &[&h0, &h1], devs)?;
        prec_tags(&layers, &[&o0, &o1], &[&h0, &h1])?;
        Ok(TpEngine {
            reserve: std::sync::atomic::AtomicUsize::new(0),
            devs,
            layers,
            out_hc: [o0, o1],
            head: [h0, h1],
            rope_dims: meta_u("qwen4exp.rope.dimension_count")? as usize,
            rope_base,
            resident,
            taps: true,
            gpu_argmax: std::env::var("WM_GPU_ARGMAX").as_deref() != Ok("0"),
            add_inject: std::env::var("WM_ADD_INJECT").as_deref() != Ok("0"),
            // E051: needs mapped exchanges and planar output projections
            ar_direct: std::env::var("WM_AR_DIRECT").as_deref() == Ok("1")
                && std::env::var("WM_AR_MAPPED").as_deref() != Ok("0")
                && std::env::var("WM_Q8_PLANES").as_deref() == Ok("1"),
            mtp: match std::env::var("WM_MTP") {
                Ok(dir) if !dir.is_empty() => {
                    let _m = cu::mem::scope(cu::mem::Tag::MtpWeights);
                    let share = head0_planes.then_some(half);
                    Some(mtp::Mtp::load(files, &dir, devs[0], &reference, share, Some(devs[1]))?)
                }
                _ => None,
            },
            reference: std::sync::Arc::new(reference),
        })
    }

    pub fn devices(&self) -> [i32; 2] {
        self.devs
    }

    /// A state with the default capacity: `WM_MAX_CTX` or ATTN_MAX_CTX (2048).
    pub fn new_state(&self) -> R<TpState> {
        let cap = std::env::var("WM_MAX_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(cu::ATTN_MAX_CTX);
        self.new_state_ctx(cap)
    }

    /// Q6F-I1: the device buffers that carry a state's history beyond its KV rows, in a fixed order with their card:
    /// GDN conv / S / C, the PLE rings, the QSA raw-key rings and the drafter's KV ring. KV rows (resident or the
    /// paged host copy) and QSA compressed keys below a position stay valid by construction (they are rewritten in
    /// order past it), so these plus the position are a complete checkpoint.
    fn ck_bufs(st: &mut TpState) -> Vec<(usize, &mut DeviceBuffer<f32>)> {
        let mut v: Vec<(usize, &mut DeviceBuffer<f32>)> = vec![];
        for pair in st.layers.iter_mut() {
            for (c, ls) in pair.iter_mut().enumerate() {
                if let MixState::Gdn(g) = &mut ls.mix {
                    v.push((c, &mut g.conv));
                    v.push((c, &mut g.s));
                    v.push((c, &mut g.c));
                }
                if let Some(p) = ls.ple.as_mut() {
                    v.push((c, &mut p.ring));
                    v.push((c, &mut p.gv));
                    v.push((c, &mut p.gvn));
                }
                if let Some(q) = ls.qsa.as_mut() {
                    v.push((c, &mut q.raw));
                }
            }
        }
        if let Some(m) = st.mtp.as_mut() {
            v.push((0, &mut m.kv.k));
            v.push((0, &mut m.kv.v));
        }
        v
    }
    /// T112: whether this engine's verify windows keep a lazy recurrent state.
    fn gdn_lazy(&self) -> bool {
        let planes = |m: &DevMat| matches!(m, DevMat::Q8Planes(..));
        cu::gdn_lazy() && self.layers.iter().flatten().all(|l| match &l.mixer {
            Mixer::Gdn { .. } => false,
            Mixer::GdnPacked { proj, out, .. } => planes(proj) && planes(out),
            _ => true,
        })
    }
    /// T112: the kept rows of the last window go into the recurrent layers' own buffers: before anything but a window reads them.
    fn gdn_settle(&self, st: &mut TpState) -> R<()> {
        let Some((bank, rows)) = st.gdn_open else { return Ok(()) };
        if st.win.as_ref().is_some_and(|w| w.is_pending()) {
            return Err("the recurrent state is read while a window is pending".into());
        }
        for pair in st.layers.iter_mut() {
            for (c, ls) in pair.iter_mut().enumerate() {
                if let MixState::Gdn(g) = &mut ls.mix {
                    cu::set_device(self.devs[c]).map_err(e)?;
                    g.settle(bank, rows).map_err(e)?;
                }
            }
        }
        st.gdn_open = None;
        Ok(())
    }
    /// AQ10: room on the cards for a checkpoint of `n` values; None: it goes straight to RAM (`WM_CK_LATE=0`, Pascal, memory short, or the others are still on their way).
    fn snap(&self, st: &mut TpState, n: [usize; 2]) -> R<Option<std::rc::Rc<Snap>>> {
        if !cu::turing("WM_CK_LATE") {
            return Ok(None);
        }
        st.snaps.retain(|s| s.b[0].len() == n[0] && s.b[1].len() == n[1]);
        if let Some(s) = st.snaps.iter().find(|s| std::rc::Rc::strong_count(s) == 1) {
            // begun a turn ago
            if let Some(evs) = s.out.borrow_mut().take() {
                evs.iter().try_for_each(|ev| ev.synchronize()).map_err(e)?;
            }
            return Ok(Some(s.clone()));
        }
        if st.snaps.len() >= SNAPS || self.free_mem()?.iter().any(|&f| f < prefill::SMALL_FREE) {
            return Ok(None);
        }
        let new = |c: usize| -> R<DeviceBuffer<f32>> {
            cu::set_device(self.devs[c]).map_err(e)?;
            DeviceBuffer::new(n[c]).map_err(e)
        };
        let s = std::rc::Rc::new(Snap { b: [new(0)?, new(1)?], devs: self.devs, out: Default::default() });
        st.snaps.push(s.clone());
        Ok(Some(s))
    }
    /// Q6F-I1: host copy of the state at its current position (prompt-end checkpoint).
    pub fn checkpoint(&self, st: &mut TpState) -> R<TpCheckpoint> {
        self.gdn_settle(st)?;
        for &d in &self.devs {
            cu::set_device(d).map_err(e)?;
            cu::synchronize().map_err(e)?;
        }
        let pos = st.pos;
        let devs = self.devs;
        let mut bufs = vec![];
        if std::env::var("WM_CK_PIN").as_deref() != Ok("0") {
            // T028b: async copies into pinned blocks, both cards at once; done before this returns (later prompt passes
            // write these buffers from other streams)
            let n = {
                let v = Self::ck_bufs(st);
                [0, 1].map(|c| v.iter().filter(|(d, _)| *d == c).map(|(_, b)| b.len()).sum::<usize>())
            };
            let snap = self.snap(st, n)?;
            let v = Self::ck_bufs(st);
            let old = {
                let mut pool = CK_POOL.lock().map_err(|_| "checkpoint pool")?;
                pool.retain(|CkPin(p)| p[0].as_slice().len() == n[0] && p[1].as_slice().len() == n[1]);
                pool.pop()
            };
            let pin = match old {
                Some(CkPin(p)) => p,
                None => [cu::PinnedHost::new(n[0]).map_err(e)?, cu::PinnedHost::new(n[1]).map_err(e)?],
            };
            let mut off = [0usize; 2];
            if let Some(snap) = snap {
                for (c, b) in v {
                    cu::set_device(devs[c]).map_err(e)?;
                    cu::copy_d2d_to(&snap.b[c], off[c], b).map_err(e)?;
                    off[c] += b.len();
                }
                for &d in &devs {
                    cu::set_device(d).map_err(e)?;
                    cu::stream_synchronize().map_err(e)?;
                }
                return Ok(TpCheckpoint { pos, bufs, pin: Some(pin), nemo: None, late: std::cell::RefCell::new(Some(Late::Here(snap))) });
            }
            for (c, b) in v {
                cu::set_device(devs[c]).map_err(e)?;
                cu::copy_d2h_async(&pin[c], off[c], b, b.len()).map_err(e)?;
                off[c] += b.len();
            }
            for &d in &devs {
                cu::set_device(d).map_err(e)?;
                cu::stream_synchronize().map_err(e)?;
            }
            return Ok(TpCheckpoint { pos, bufs, pin: Some(pin), nemo: None, late: Default::default() });
        }
        for (c, b) in Self::ck_bufs(st) {
            cu::set_device(devs[c]).map_err(e)?;
            bufs.push(b.to_vec().map_err(e)?);
        }
        Ok(TpCheckpoint { pos, bufs, pin: None, nemo: None, late: Default::default() })
    }
    /// T029: back to an empty state in place: every buffer, and with them the captured graphs, stays. What a checkpoint
    /// covers is zeroed, as in a new state; everything else is written before it is read (KV rows and compressed keys in
    /// order of position, scratch by each step). False: the state must be built anew (paged or promoted KV: its storage is
    /// chosen again for every conversation).
    pub fn reset(&self, st: &mut TpState) -> R<bool> {
        if std::env::var("WM_STATE_KEEP").as_deref() == Ok("0") || Self::kv_paged(st) || st.kv_promoted_at > 0 || !st.kv_stage.is_empty() {
            return Ok(false);
        }
        let devs = self.devs;
        for &d in &devs {
            cu::set_device(d).map_err(e)?;
            cu::synchronize().map_err(e)?;
        }
        for (c, b) in Self::ck_bufs(st) {
            cu::set_device(devs[c]).map_err(e)?;
            b.zero_async().map_err(e)?;
        }
        for &d in &devs {
            cu::set_device(d).map_err(e)?;
            cu::stream_synchronize().map_err(e)?;
        }
        self.set_mrope(st, None)?;
        st.img = None;
        st.pf = None;
        st.gdn_open = None;
        if let Some(w) = st.win.as_mut() {
            w.drop_pending();
        }
        st.pos = 0;
        st.ple.truncate_tokens(0);
        st.ple.pos = 0;
        Ok(true)
    }
    /// SC: free memory and the inventory per category on both cards (stderr; only with `WM_MEM_LOG=1` or `2`).
    pub fn mem_log(&self, label: &str) {
        cu::mem_log(label, &self.devs);
    }
    /// T028: rows per decode window for feeding a short piece of prompt (None: the state needs the prompt pass: paged KV
    /// rebuilds its pool there). 8-row windows need 7 GDN banks (about 30 MiB each per card): only where memory is plenty.
    pub fn short_window(&self, st: &TpState) -> Option<usize> {
        if Self::kv_paged(st) || !self.chunked_prefill_on() {
            return None;
        }
        let roomy = self.devs.iter().all(|&d| cu::set_device(d).is_ok() && cu::mem_info().0 >= 1 << 30);
        Some(if roomy { window::WMAX } else { 4 })
    }
    /// Prompt pieces of up to this many tokens are read faster by windows (T028); a pass in one piece (AQ6) is ahead earlier.
    pub fn short_rows(&self) -> usize {
        if self.chunked_prefill_on() && prefill::pipe_on() && prefill::one_rows(self.devs) > 0 { 32 } else { 40 }
    }
    /// Whether a prompt can be read in pieces that wait between two layers (`prefill_part`).
    pub fn parts_on(&self) -> bool {
        self.chunked_prefill_on() && prefill::pipe_on()
    }
    /// Q6F-I1: rewind the state to a checkpoint taken from it (same capacity). The tokens fed after the checkpoint are
    /// forgotten; the caller must feed at least one prompt row before decoding (a paged state rebuilds its page pool
    /// at the end of every prompt).
    pub fn restore(&self, st: &mut TpState, ck: &TpCheckpoint) -> R<()> {
        if ck.pos > st.pos || ck.pos > st.ple.n_tokens() {
            return Err(format!("checkpoint at {} is past the state ({} positions)", ck.pos, st.pos));
        }
        for &d in &self.devs {
            cu::set_device(d).map_err(e)?;
            cu::synchronize().map_err(e)?;
        }
        let devs = self.devs;
        ck.arrive()?;
        if let Some(pin) = &ck.pin {
            let bufs = Self::ck_bufs(st);
            let sum = |c: usize| bufs.iter().filter(|(d, _)| *d == c).map(|(_, b)| b.len()).sum::<usize>();
            if (0..2).any(|c| sum(c) != pin[c].as_slice().len()) {
                return Err("checkpoint from a different state layout".into());
            }
            let mut off = [0usize; 2];
            for (c, b) in bufs {
                cu::set_device(devs[c]).map_err(e)?;
                let n = b.len();
                cu::copy_h2d_async(b, &pin[c], off[c], n).map_err(e)?;
                off[c] += n;
            }
            for &d in &devs {
                cu::set_device(d).map_err(e)?;
                cu::stream_synchronize().map_err(e)?;
            }
            st.gdn_open = None;
            st.pos = ck.pos;
            st.ple.truncate_tokens(ck.pos);
            st.ple.pos = ck.pos.saturating_sub(1);
            return Ok(());
        }
        let bufs = Self::ck_bufs(st);
        if bufs.len() != ck.bufs.len() {
            return Err("checkpoint from a different state layout".into());
        }
        for ((c, b), h) in bufs.into_iter().zip(&ck.bufs) {
            if b.len() != h.len() {
                return Err("checkpoint from a different state layout".into());
            }
            cu::set_device(devs[c]).map_err(e)?;
            b.copy_from(h).map_err(e)?;
        }
        st.gdn_open = None;
        st.pos = ck.pos;
        st.ple.truncate_tokens(ck.pos);
        st.ple.pos = ck.pos.saturating_sub(1);
        Ok(())
    }
    /// Q6F-I1: bytes a checkpoint of this state takes in host memory.
    /// SC-1: give back what a state rebuilds on demand (token graphs, verify-window and top-k scratch, the token
    /// staging and the prompt staging slots): a background state between its slices, or one that waits in the pool.
    /// Its history (KV, recurrent, ring and PLE state) stays. Freeing device memory synchronises the card.
    /// AQ9: gives the small prompt scratch back that waits for the next short prompt. False: there was none.
    pub fn shed(&self, st: &mut TpState) -> bool {
        let had = st.under.is_none() && st.pf.take().is_some();
        st.snaps.clear();
        if had {
            cu::prefill_scratch_release();
        }
        had
    }
    pub fn trim(&self, st: &mut TpState) {
        // a chunk that waits needs its scratch
        if st.under.is_some() {
            return;
        }
        st.graph = None;
        st.graph_nohead = None;
        st.win = None;
        st.pf = None;
        st.topk.clear();
        st.tok = None;
        st.stage_slots.clear();
        st.snaps.clear();
    }

    /// SC-1: a background session becomes the foreground: its paged KV may be promoted from now on, and is now if
    /// it fits (returns whether it was).
    pub fn adopt(&self, st: &mut TpState) -> R<bool> {
        st.promote = true;
        if !Self::kv_paged(st) || st.kv_promoted_at > 0 {
            return Ok(false);
        }
        let end = st.pos;
        if self.kv_promote(st, end)? {
            return Ok(true);
        }
        Ok(false)
    }

    /// SC144-7: bytes per card that promotion and growth of a resident KV leave free from now on.
    pub fn set_reserve(&self, bytes: usize) {
        self.reserve.store(bytes, std::sync::atomic::Ordering::Relaxed);
    }
    pub(super) fn reserve(&self) -> usize {
        self.reserve.load(std::sync::atomic::Ordering::Relaxed)
    }
    /// SC144-7: a promoted (resident) KV goes back to paged KV, giving its memory back. Returns whether it did.
    pub fn demote(&self, st: &mut TpState) -> R<bool> {
        if st.kv_promoted_at == 0 || Self::kv_paged(st) {
            return Ok(false);
        }
        self.kv_demote(st)?;
        Ok(true)
    }

    /// SC-1: free device memory per card, bytes.
    pub fn free_mem(&self) -> R<[usize; 2]> {
        let cur = cu::cur_device();
        let mut f = [0usize; 2];
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            f[c] = cu::mem_info().0;
        }
        cu::set_device(cur).map_err(e)?;
        Ok(f)
    }

    /// SC-1: wait for both cards (a switch between sessions: global kernel scratch is shared between them).
    pub fn sync(&self) -> R<()> {
        let cur = cu::cur_device();
        for &d in &self.devs {
            cu::set_device(d).map_err(e)?;
            cu::synchronize().map_err(e)?;
        }
        cu::set_device(cur).map_err(e)?;
        Ok(())
    }

    pub fn checkpoint_bytes(st: &mut TpState) -> usize {
        Self::ck_bufs(st).iter().map(|(_, b)| b.len() * 4).sum()
    }

    /// SC144-8: whether `restore` accepts this checkpoint for this state (same buffer layout: a checkpoint taken from
    /// another state, e.g. the foreground before an adoption, fits when both were built with the same options).
    pub fn checkpoint_fits(st: &mut TpState, ck: &TpCheckpoint) -> bool {
        let bufs = Self::ck_bufs(st);
        // T028b: a pinned checkpoint holds one block per card (the check `restore` makes); else one vector per buffer
        if let Some(pin) = &ck.pin {
            return (0..2).all(|c| bufs.iter().filter(|(d, _)| *d == c).map(|(_, b)| b.len()).sum::<usize>() == pin[c].as_slice().len());
        }
        bufs.len() == ck.bufs.len() && bufs.iter().zip(&ck.bufs).all(|((_, b), h)| b.len() == h.len())
    }

    /// T023: whether each card holds the whole KV of `cap` positions and keeps `WM_KV_RESERVE` MiB free (default 4096: the
    /// prompt scratch, verify banks, graphs and guests such as vision and embeddings). A 16 GB card never does with this
    /// model, so it keeps paging.
    fn kv_fits(&self, cap: usize) -> R<bool> {
        let reserve = std::env::var("WM_KV_RESERVE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4096) << 20;
        let cur = cu::cur_device();
        let mut fits = true;
        for c in 0..2 {
            let n = self.layers.iter().filter(|p| matches!(p[c].mixer, Mixer::Attn { .. } | Mixer::AttnPacked { .. })).count();
            let need = n * cap * cu::kv_row_bytes(1);
            cu::set_device(self.devs[c]).map_err(e)?;
            let free = cu::mem_info().0;
            fits &= free >= need + reserve;
            if std::env::var("WM_MEM_LOG").is_ok() {
                eprintln!("[mem] T023 card {c}: whole KV of {cap} positions {} MiB, free {} MiB, reserve {} MiB", need >> 20, free >> 20, reserve >> 20);
            }
        }
        cu::set_device(cur).map_err(e)?;
        Ok(fits)
    }

    /// A3: a state holding up to `cap` tokens (rounded up to a multiple of 4). Past ATTN_MAX_CTX the QSA indexer runs
    /// on every token (key caches) and selects the attended tokens once a query sees more than 2048 + 3.
    pub fn new_state_ctx(&self, cap: usize) -> R<TpState> {
        self.new_state_opts(cap, StateOpts::from_env())
    }

    /// SC-1: a state with explicit options (a background session: KV paged to the host, no drafter).
    pub fn new_state_opts(&self, cap: usize, opts: StateOpts) -> R<TpState> {
        let cap = cap.max(1).div_ceil(4) * 4;
        let qsa_on = cap > cu::ATTN_MAX_CTX;
        // C2: KV storage. `WM_KV_STORAGE=resident|paged|auto` (auto: paged past 64K unless the whole KV fits, T023);
        // `WM_KV_RESIDENT` = pool positions per layer and card beyond the fixed first 2048 (default 16384)
        let paged = match opts.kv {
            KvStorage::Paged => qsa_on,
            KvStorage::Resident => false,
            KvStorage::Auto => cap > 65536 && !self.kv_fits(cap)?,
        };
        let resident = std::env::var("WM_KV_RESIDENT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(16384).max(4 * 514);
        let n_slots = cu::KV_FIXED + resident.div_ceil(4);
        // SC144-6: a session that cannot be promoted yet (background) gets its pool only when it decodes
        let lazy = paged && !opts.promote && bg_pool_lazy();
        let mut layers = vec![];
        for pair in &self.layers {
            let mut st = vec![];
            for (c, l) in pair.iter().enumerate() {
                cu::set_device(self.devs[c]).map_err(e)?;
                let _m = cu::mem::scope(cu::mem::Tag::PleState);
                st.push(LayerState {
                    mix: match l.mixer {
                        Mixer::Gdn { .. } | Mixer::GdnPacked { .. } => MixState::Gdn(cu::GdnDevState::with_heads(8, 16).map_err(e)?),
                        Mixer::Attn { .. } | Mixer::AttnPacked { .. } if paged => MixState::Attn(cu::AttnDevState::with_heads_paged(8, 1, cap, n_slots, !lazy).map_err(e)?),
                        Mixer::Attn { .. } | Mixer::AttnPacked { .. } => MixState::Attn(cu::AttnDevState::with_heads_ctx(8, 1, cap).map_err(e)?),
                    },
                    ple: if l.ple.is_some() { Some(cu::PleDevState::new().map_err(e)?) } else { None },
                    qsa: if qsa_on && l.qsa.is_some() { Some(cu::QsaCache::new(qsa_rows0(cap)).map_err(e)?) } else { None },
                });
            }
            let s1 = st.pop().unwrap();
            let s0 = st.pop().unwrap();
            layers.push([s0, s1]);
        }
        let mut sc = vec![];
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            let l0 = &self.layers[0][c];
            let _m = cu::mem::scope(cu::mem::Tag::ScratchDecode);
            let mut s = Scratch::new(l0.router.rows(), 8 * l0.ff, [1, 1, 1], Some(self.head[c].rows()))?;
            if qsa_on {
                s.qsa = Some(cu::QsaScratch::new(cap, 1, 8).map_err(e)?);
            }
            sc.push(s);
        }
        let ar = cu::Allreduce2::new(self.devs, D).map_err(e)?;

        let mtp = match &self.mtp {
            Some(m) if opts.mtp => {
                cu::set_device(self.devs[0]).map_err(e)?;
                let _m = cu::mem::scope(cu::mem::Tag::MtpState);
                Some(mtp::MtpState::new(m)?)
            }
            _ => None,
        };
        Ok(TpState { layers, img: None, mrope: vec![], ple: wm_ref::State::new(&self.reference), under: None, snaps: vec![], sc, ar, pos: 0, cap, enqueue_us: 0.0, graph: None, graph_nohead: None, win: None, pf: None, stage_slots: vec![], kv_stage: vec![], kv_retired: vec![], kv_promoted_at: 0, pool_deferred: lazy, mtp, topk: vec![], gdn_open: None, tok: None, promote: opts.promote, use_graph: std::env::var("WM_GRAPH").as_deref() == Ok("1") && !self.taps && !route::dump_on() && route::replay().is_none() && !route::calib_on() })
    }

    /// V1: the rotary positions of cells 0 .. tab.len() / 3 (t, h, w), or None for the identity (text). The table is
    /// sized to the state's capacity at the first call; rows past `tab` keep what was there last (callers pass every
    /// cell a request can reach).
    pub fn set_mrope(&self, st: &mut TpState, tab: Option<&[i32]>) -> R<()> {
        match tab {
            None => {
                for t in &mut st.mrope {
                    t.deactivate().map_err(e)?;
                }
            }
            Some(tab) => {
                if tab.len() / 3 > st.cap {
                    return Err(format!("M-RoPE table of {} cells for a state of {}", tab.len() / 3, st.cap));
                }
                if st.mrope.is_empty() {
                    for c in 0..2 {
                        st.mrope.push(cu::MropeTable::new(self.devs[c], st.cap).map_err(e)?);
                    }
                }
                for t in &mut st.mrope {
                    t.activate(tab).map_err(e)?;
                }
            }
        }
        Ok(())
    }

    /// `slot`: also store the output partial there (E051; the out projections are planar when `ar_direct`).
    fn mixer(&self, l: &TpLayer, ls: &mut LayerState, sc: &mut Scratch, slot: Option<*mut f32>) -> R<()> {
        // quantises x itself (T012)
        let outp = |out: &DevMat, x: &DeviceBuffer<f32>, qx: &mut Qx, y: &mut DeviceBuffer<f32>| -> R<()> {
            match (slot, out) {
                (Some(p), DevMat::Q8Planes(w, r, k)) => {
                    qx.set(x, *k)?;
                    w.matvec2(&qx.q, &qx.d, y, p, *r, *k).map_err(e)
                }
                (Some(_), _) => Err("E051 needs planar output projections".into()),
                (None, _) => out.mvx_t(x, qx, y, 1),
            }
        };
        match (&l.mixer, &mut ls.mix) {
            (Mixer::Gdn { qkv, z, beta, alpha, w, out }, MixState::Gdn(gs)) => {
                sc.qx.set(&sc.x, D)?;
                qkv.mvq(&sc.x, &sc.qx, &mut sc.big)?;
                z.mvq(&sc.x, &sc.qx, &mut sc.mid)?;
                beta.mvq(&sc.x, &sc.qx, &mut sc.k)?;
                alpha.mvq(&sc.x, &sc.qx, &mut sc.v)?;
                cu::gdn_step(w, gs, &sc.big, &sc.mid, &sc.k, &sc.v, &mut sc.core, EPS).map_err(e)?;
                outp(out, &sc.core, &mut sc.qx, &mut sc.o)
            }
            (Mixer::GdnPacked { proj, rows, w, out }, MixState::Gdn(gs)) => {
                proj.mvx_t(&sc.x, &mut sc.qx, &mut sc.big, 1)?;
                let [r0, r1, r2, r3] = *rows;
                let (raw, z) = (sc.big.slice(0, r0), sc.big.slice(r0, r1));
                let (bt, al) = (sc.big.slice(r0 + r1, r2), sc.big.slice(r0 + r1 + r2, r3));
                if cu::gdn_win() {
                    cu::gdn_window(w, gs, &sc.big, proj.rows(), r0, r0 + r1, r0 + r1 + r2, &mut sc.core, out.k(), 1, EPS).map_err(e)?;
                } else {
                    cu::gdn_step(w, gs, &raw, &z, &bt, &al, &mut sc.core, EPS).map_err(e)?;
                }
                outp(out, &sc.core, &mut sc.qx, &mut sc.o)
            }
            (Mixer::AttnPacked { proj, rows, q_norm, k_norm, out }, MixState::Attn(ast)) => {
                let sel = self.qsa_branch(l, &mut ls.qsa, sc, 1)?;
                proj.mvx_t(&sc.x, &mut sc.qx, &mut sc.big, 1)?;
                let [r0, r1, r2] = *rows;
                let (qg, kk, vv) = (sc.big.slice(0, r0), sc.big.slice(r0, r1), sc.big.slice(r0 + r1, r2));
                cu::attn_decode_at(&qg, &kk, &vv, q_norm, k_norm, ast, &mut sc.mid, &sc.pos, self.rope_dims, self.rope_base, EPS).map_err(e)?;
                sc.moe_join(sel)?;
                self.qsa_rows(l, ls, sc, 1, &sc.big as *const _, 0, 0, sel)?;
                outp(out, &sc.mid, &mut sc.qx, &mut sc.o)
            }
            (Mixer::Attn { q, k, v, q_norm, k_norm, out }, MixState::Attn(ast)) => {
                sc.qx.set(&sc.x, D)?;
                q.mvq(&sc.x, &sc.qx, &mut sc.big)?;
                k.mvq(&sc.x, &sc.qx, &mut sc.k)?;
                v.mvq(&sc.x, &sc.qx, &mut sc.v)?;
                cu::attn_decode_at(&sc.big, &sc.k, &sc.v, q_norm, k_norm, ast, &mut sc.mid, &sc.pos, self.rope_dims, self.rope_base, EPS).map_err(e)?;
                self.qsa_rows(l, ls, sc, 1, &sc.big as *const _, 0, 0, false)?;
                outp(out, &sc.mid, &mut sc.qx, &mut sc.o)
            }
            _ => unreachable!(),
        }
    }

    /// A3, after the dense attention of t rows (which skips rows past ATTN_MAX_CTX): the QSA indexer keys of the rows,
    /// the selection, and the sparse attention of the rows past ATTN_MAX_CTX into sc.mid (row stride `o_stride`, the
    /// q|gate rows at `qkv` + j * `in_stride`). No-op when the state has no QSA caches (capacity <= ATTN_MAX_CTX).
    #[allow(clippy::too_many_arguments)]
    fn qsa_rows(&self, l: &TpLayer, ls: &mut LayerState, sc: &mut Scratch, t: usize, qkv: *const DeviceBuffer<f32>, in_stride: usize, o_stride: usize, selected: bool) -> R<()> {
        let Some(qs) = sc.qsa.as_mut() else {
            return Ok(());
        };
        // SAFETY: `qkv` points at a scratch buffer (sc.big) that is not written by the calls below.
        let qkv = unsafe { &*qkv };
        let o_stride = if o_stride == 0 { 8 * 256 } else { o_stride };
        let MixState::Attn(ast) = &mut ls.mix else {
            return Ok(());
        };
        self.qsa_attn(l, &mut ls.qsa, ast, qs, &sc.x, &sc.pos, qkv, in_stride, &mut sc.mid, o_stride, t, false, selected)
    }

    /// T013 (sm_70+, `WM_QSA_CONC=0/1` forces): inside a captured graph, the QSA indexer keys and the selection of t rows
    /// (they read only sc.x, sc.pos and the layer's QSA cache) run as a parallel branch beside the attention projection and
    /// prep. True: the caller joins (`Scratch::moe_join`) before `qsa_rows(.., selected = true)`. Same kernels, same bits.
    fn qsa_branch(&self, l: &TpLayer, cache: &mut Option<cu::QsaCache>, sc: &mut Scratch, t: usize) -> R<bool> {
        static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        let on = ON.get_or_init(|| std::env::var("WM_QSA_CONC").ok().map(|v| v != "0")).unwrap_or_else(|| cu::compute_capability() >= 70);
        let (Some(w), Some(cache)) = (&l.qsa, cache.as_mut()) else {
            return Ok(false);
        };
        if !on || !cu::capturing() || cu::side() || sc.qsa.is_none() {
            return Ok(false);
        }
        sc.branch(true, |sc| {
            let qs = sc.qsa.as_mut().unwrap();
            if cu::qsa_window(w, cache, qs, &sc.x, D, &sc.pos, t, self.rope_dims, self.rope_base, EPS).map_err(e)? {
                return Ok(());
            }
            cu::qsa_keys(w, cache, &sc.x, D, &sc.pos, t, self.rope_dims, self.rope_base, EPS).map_err(e)?;
            cu::qsa_select(w, cache, qs, &sc.x, D, &sc.pos, t, self.rope_dims, self.rope_base, EPS).map_err(e)
        })
    }

    /// A3: QSA keys, selection and sparse attention of t consecutive rows (x [t][D], positions `pos`, q|gate rows of
    /// `qkv` at stride `in_stride`; K/V already written by the dense prep) into `o` (stride `o_stride`). Rows that see
    /// at most ATTN_MAX_CTX tokens keep the dense result. No-op without QSA caches.
    #[allow(clippy::too_many_arguments)]
    fn qsa_attn(
        &self, l: &TpLayer, cache: &mut Option<cu::QsaCache>, ast: &mut cu::AttnDevState, qs: &mut cu::QsaScratch, x: &DeviceBuffer<f32>, pos: &DeviceBuffer<i32>, qkv: &DeviceBuffer<f32>, in_stride: usize,
        o: &mut DeviceBuffer<f32>, o_stride: usize, t: usize, prep: bool, selected: bool,
    ) -> R<()> {
        let (Some(w), Some(cache)) = (&l.qsa, cache.as_mut()) else {
            return Ok(());
        };
        if !selected {
            cu::qsa_keys(w, cache, x, D, pos, t, self.rope_dims, self.rope_base, EPS).map_err(e)?;
            cu::qsa_select(w, cache, qs, x, D, pos, t, self.rope_dims, self.rope_base, EPS).map_err(e)?;
        }
        let (qn, kn, k_off, v_off) = match &l.mixer {
            Mixer::AttnPacked { q_norm, k_norm, rows, .. } => (q_norm, k_norm, rows[0], rows[0] + rows[1]),
            Mixer::Attn { q_norm, k_norm, .. } if !prep => (q_norm, k_norm, 0, 0),
            _ => return Err("QSA prep needs the packed attention projection".into()),
        };
        let Some(pg) = &ast.paged else {
            return cu::attn_sel_rows(qkv, k_off, v_off, in_stride, qn, kn, ast, qs, o, o_stride, pos, t, self.rope_dims, self.rope_base, EPS, prep, true).map_err(e);
        };
        // C2: the selected pages resident in the pool (rows tiled so one call's pages always fit), lists -> pool rows
        assert!(!prep, "paged KV: the prep runs before the selection");
        let tile = ((pg.n_slots - cu::KV_FIXED) / 514).max(1);
        let mut r0 = 0;
        while r0 < t {
            let n = (t - r0).min(tile);
            cu::kv_resolve(ast, qs, r0, n).map_err(e)?;
            if n == t {
                cu::attn_sel_rows(qkv, k_off, v_off, in_stride, qn, kn, ast, qs, o, o_stride, pos, t, self.rope_dims, self.rope_base, EPS, false, true).map_err(e)?;
            } else {
                let (qo, oo) = (r0 * in_stride, r0 * o_stride);
                cu::attn_sel_rows_at(&qkv.slice(qo, qkv.len() - qo), k_off, v_off, in_stride, qn, kn, ast, qs, r0, &mut o.slice_mut(oo, o.len() - oo), o_stride, &pos.slice(r0, n), n, self.rope_dims, self.rope_base, EPS, false, true)
                    .map_err(e)?;
            }
            r0 += n;
        }
        Ok(())
    }

    /// C2: host KV segments for positions < `upto` on every paged attention layer (outside any capture).
    /// C10: a promoted (resident) KV sized to its occupancy grows to hold positions < `upto`; when even the minimal
    /// growth does not fit, the state goes back to paged KV (`kv_demote`) instead of failing.
    pub(super) fn kv_grow(&self, st: &mut TpState, upto: usize) -> R<()> {
        self.qsa_grow(st, upto)?;
        // C10 test hook: WM_KV_DEMOTE_AT=<pos> forces the demotion path once a promoted state reaches pos
        if st.kv_promoted_at > 0 && std::env::var("WM_KV_DEMOTE_AT").ok().and_then(|v| v.parse::<usize>().ok()).is_some_and(|p| upto > p) {
            self.kv_demote(st)?;
        }
        let mut short = false;
        for pair in st.layers.iter_mut() {
            for (c, ls) in pair.iter_mut().enumerate() {
                if let MixState::Attn(a) = &mut ls.mix {
                    let rb = a.row_bytes();
                    if let Some(p) = a.paged.as_mut() {
                        if p.host_positions() < upto.min(p.cap) {
                            cu::set_device(self.devs[c]).map_err(e)?;
                            p.ensure_host(upto, rb).map_err(e)?;
                        }
                    } else if a.ring == 0 && a.k.len() * 4 / rb.0 < upto.min(a.cap) {
                        short = true;
                    }
                }
            }
        }
        if short {
            if !self.kv_grow_resident(st, upto)? {
                self.kv_demote(st)?;
                return self.kv_grow(st, upto);
            }
            // captured graphs hold the old buffers' addresses
            st.graph = None;
            st.graph_nohead = None;
            if let Some(w) = st.win.as_mut() {
                w.drop_graphs();
            }
            if std::env::var("WM_MEM_LOG").is_ok() {
                eprintln!("[mem] C10: resident KV grown for {upto} positions");
                cu::mem_log("after KV growth", &self.devs);
            }
        }
        Ok(())
    }

    /// Q6F-Q1: compressed indexer keys sized to occupancy like the promoted KV (`kv_rows_for`, else `kv_rows_min`, else
    /// that after the guests release memory), grown by a device copy of the prefix. Exact: same keys, larger buffer.
    fn qsa_grow(&self, st: &mut TpState, upto: usize) -> R<()> {
        let cap = st.cap;
        let upto = upto.min(cap);
        let mut grown = false;
        for pair in st.layers.iter_mut() {
            for (c, ls) in pair.iter_mut().enumerate() {
                let Some(q) = ls.qsa.as_mut() else { continue };
                if q.groups * cu::QSA_GROUP >= upto {
                    continue;
                }
                cu::set_device(self.devs[c]).map_err(e)?;
                cu::synchronize().map_err(e)?;
                let tries = [kv_rows_for(upto, cap), kv_rows_min(upto, cap)];
                let mut nb = None;
                for (i, &rows) in tries.iter().chain(tries[1..].iter()).enumerate() {
                    if i == 2 && cu::guest_release(self.devs[c]) == 0 {
                        break;
                    }
                    if let Ok(b) = cu::QsaCache::comp_buffer(rows) {
                        nb = Some((b, rows));
                        break;
                    }
                }
                let Some((mut b, rows)) = nb else {
                    return Err(format!("QSA keys for {upto} positions: out of device memory on card {c}"));
                };
                cu::copy_d2d_async(&mut b, &q.comp).map_err(e)?;
                cu::stream_synchronize().map_err(e)?;
                q.comp = b;
                q.groups = rows.div_ceil(cu::QSA_GROUP);
                grown = true;
            }
        }
        if grown {
            st.graph = None;
            st.graph_nohead = None;
            if let Some(w) = st.win.as_mut() {
                w.drop_graphs();
            }
            if std::env::var("WM_MEM_LOG").is_ok() {
                eprintln!("[mem] Q1: QSA keys grown for {upto} positions");
            }
        }
        Ok(())
    }

    /// C10: grow every resident attention layer short of `upto` positions, one buffer at a time (rows copied on the
    /// device): `kv_rows_for` headroom, else `upto` + 1024, else the same after the in-process guests release their
    /// memory. False when that does not fit (the caller demotes).
    fn kv_grow_resident(&self, st: &mut TpState, upto: usize) -> R<bool> {
        for pair in st.layers.iter_mut() {
            for (c, ls) in pair.iter_mut().enumerate() {
                let MixState::Attn(a) = &mut ls.mix else { continue };
                let rb = a.row_bytes();
                if a.paged.is_some() || a.ring != 0 || a.k.len() * 4 / rb.0 >= upto.min(a.cap) {
                    continue;
                }
                cu::set_device(self.devs[c]).map_err(e)?;
                cu::synchronize().map_err(e)?;
                let _m = cu::mem::scope(cu::mem::Tag::KvMain);
                // Q6F-Q2: the largest headroom that fits, the minimal one again after the guests release memory
                let tries = KV_HEADROOMS.map(|h| kv_rows_h(upto, a.cap, h));
                let last = tries.len() - 1;
                for (buf, row) in [(&mut a.k, rb.0), (&mut a.v, rb.1)] {
                    let mut nb = None;
                    for (i, &rows) in tries.iter().chain(tries[last..].iter()).enumerate() {
                        if i == last + 1 && cu::guest_release(self.devs[c]) == 0 {
                            break;
                        }
                        // keep a floor free for the decode state allocated later (window scratch, graphs); SC144-7:
                        // plus the background reserve
                        let floor = (std::env::var("WM_KV_GROW_FLOOR").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(32) << 20) + self.reserve();
                        if cu::mem_info().0 < rows * row + floor {
                            continue;
                        }
                        if let Ok(b) = DeviceBuffer::<f32>::new(rows * row / 4) {
                            nb = Some(b);
                            break;
                        }
                    }
                    let Some(mut nb) = nb else { return Ok(false) };
                    cu::copy_d2d_async(&mut nb, buf).map_err(e)?;
                    cu::stream_synchronize().map_err(e)?;
                    *buf = nb;
                }
            }
        }
        Ok(true)
    }

    /// C10: back from promoted (resident) KV to paged KV: rows written since the promotion go to the host copies kept
    /// in `kv_retired`, the resident buffers are freed, and the decode pools are set up as after a paged prompt.
    fn kv_demote(&self, st: &mut TpState) -> R<()> {
        self.kv_demote_opt(st, true)
    }

    /// C10 / SC144-9: `kv_demote`; `pool == false` leaves the page pool unallocated (deferred: a parked state).
    fn kv_demote_opt(&self, st: &mut TpState, pool: bool) -> R<()> {
        let (p0, end) = (st.kv_promoted_at, st.pos);
        let mut retired = std::mem::take(&mut st.kv_retired).into_iter();
        for pair in st.layers.iter_mut() {
            for (c, ls) in pair.iter_mut().enumerate() {
                let MixState::Attn(a) = &mut ls.mix else { continue };
                if a.paged.is_some() || a.ring != 0 {
                    continue;
                }
                let mut pg = retired.next().ok_or("C10: demotion without the host copies")?;
                cu::set_device(self.devs[c]).map_err(e)?;
                let (kr, vr) = a.row_bytes();
                pg.ensure_host(end, (kr, vr)).map_err(e)?;
                if end > p0 {
                    pg.copy_rows(a.k.as_mut_ptr() as *mut _, p0, end, kr, true, true).map_err(e)?;
                    pg.copy_rows(a.v.as_mut_ptr() as *mut _, p0, end, vr, false, true).map_err(e)?;
                }
                cu::stream_synchronize().map_err(e)?;
                a.pool_release().map_err(e)?;
                a.paged = Some(pg);
            }
        }
        st.kv_promoted_at = 0;
        st.graph = None;
        st.graph_nohead = None;
        if let Some(w) = st.win.as_mut() {
            w.drop_graphs();
        }
        if pool {
            self.kv_pool_setup(st, end)?;
        } else {
            st.pool_deferred = true;
        }
        if std::env::var("WM_MEM_LOG").is_ok() {
            eprintln!("[mem] C10: resident KV demoted to paged at {end} positions (promoted at {p0})");
        }
        Ok(())
    }

    /// SC144-9: set a state aside (a parked conversation): a promoted KV goes back to its host copy, the page pool, the
    /// verify banks and everything `trim` drops are released; the history (host KV, recurrent, ring, PLE and indexer
    /// state) stays, so the state can be adopted later and decode on. False (nothing changed) for a resident-only
    /// state, whose KV has no host copy.
    pub fn park(&self, st: &mut TpState) -> R<bool> {
        if st.kv_promoted_at > 0 && !Self::kv_paged(st) {
            self.kv_demote_opt(st, false)?;
        }
        if !Self::kv_paged(st) {
            return Ok(false);
        }
        self.gdn_settle(st)?;
        self.trim(st);
        for pair in st.layers.iter_mut() {
            for (c, ls) in pair.iter_mut().enumerate() {
                cu::set_device(self.devs[c]).map_err(e)?;
                match &mut ls.mix {
                    MixState::Attn(a) if a.paged.is_some() => a.pool_release().map_err(e)?,
                    MixState::Gdn(g) => {
                        g.bank.clear();
                        g.lazy = None; // (the window graphs that knew its address went with `trim`)
                    }
                    _ => {}
                }
            }
        }
        st.pool_deferred = true;
        self.sync()?;
        Ok(true)
    }

    /// SC144-6: a deferred page pool is set up (fixed rows and the most recent pages from the host copy) before the
    /// state decodes. Captured graphs go: they would hold the released pool's addresses.
    pub(super) fn kv_pool_ready(&self, st: &mut TpState) -> R<()> {
        if !st.pool_deferred {
            return Ok(());
        }
        if Self::kv_paged(st) {
            st.graph = None;
            st.graph_nohead = None;
            if let Some(w) = st.win.as_mut() {
                w.drop_graphs();
            }
            let end = st.pos;
            self.kv_pool_setup(st, end)?;
            if std::env::var("WM_MEM_LOG").is_ok() {
                eprintln!("[mem] SC144-6: deferred page pool set up at {end} positions");
            }
        }
        st.pool_deferred = false;
        Ok(())
    }

    /// C2: whether the attention KV is paged (host-backed).
    pub(super) fn kv_paged(st: &TpState) -> bool {
        st.layers.iter().any(|p| matches!(&p[0].mix, MixState::Attn(a) if a.paged.is_some()))
    }

    /// This card's half of the MoE output (routed ff half + shared ff half) into sc.y.
    /// `li` / `card` / `pos`: the decision's identity for the PP-12 route dump and replay (diagnostics only).
    fn moe(&self, l: &TpLayer, sc: &mut Scratch, li: usize, card: usize, pos: usize) -> R<()> {
        let k = self.reference.n_used();
        // the shared expert (T009: a parallel branch of the captured graph; it shares only x with the routed experts)
        let br = sc.moe_branch(|sc| {
            let sff = l.sh_gate.rows();
            match (&l.sh_gate, &l.sh_up) {
                (DevMat::Q8Planes(gate, rows, k), DevMat::Q8Planes(up, ur, uk)) if (rows, k) == (ur, uk) => {
                    if up.matvec_x(Some(gate), &sc.x, &mut sc.a, *rows, *k, 1).map_err(e)? {
                        return l.sh_down.mvx_t(&sc.a, &mut sc.qx, &mut sc.o, 1); // T012
                    }
                    sc.qx.set(&sc.x, D)?;
                    gate.swiglu(up, &sc.qx.q, &sc.qx.d, &mut sc.a, *rows, *k).map_err(e)?; // E038
                }
                _ => {
                    sc.qx.set(&sc.x, D)?;
                    l.sh_gate.mvq(&sc.x, &sc.qx, &mut sc.g)?;
                    l.sh_up.mvq(&sc.x, &sc.qx, &mut sc.u)?;
                    cu::swiglu(&sc.g, &sc.u, &mut sc.a, sff).map_err(e)?;
                }
            }
            l.sh_down.mvx_t(&sc.a, &mut sc.qx, &mut sc.o, 1)
        })?;
        l.router.mv(&sc.x, &mut sc.logits_r)?; // rows: experts (+ the shared-expert gate when merged)
        let merged = l.router.rows() == self.reference.n_expert() + 1;
        cu::moe_route(&sc.logits_r, self.reference.n_expert(), k, &mut sc.ids, &mut sc.wts).map_err(e)?;
        let ne = self.reference.n_expert();
        if route::dump_on() {
            route::observe(li, card, pos, 1, &sc.logits_r, l.router.rows(), ne, &sc.ids, &sc.wts)?;
        }
        if let Some(f) = route::forced(pos, li, k)? {
            // PP-12 replay (eager only): the reference run's ordered experts, weights by the native GPU arithmetic
            cu::synchronize().map_err(e)?;
            let (own, ow) = (sc.ids.to_vec().map_err(e)?, sc.wts.to_vec().map_err(e)?);
            route::account(pos, li, card, &own[..k], &ow[..k], f)?;
            let fd = DeviceBuffer::from_slice(f).map_err(e)?;
            cu::moe_route_forced(&sc.logits_r, ne, k, &fd, &mut sc.ids, &mut sc.wts).map_err(e)?;
            cu::synchronize().map_err(e)?;
            if sc.ids.to_vec().map_err(e)?[..k] != *f {
                return Err(format!("route replay: forced ids not in place at position {pos} layer {li}"));
            }
        }
        if l.down_donor.is_some() && !l.padded {
            return Err("WM_DOWN_DONOR needs padded experts (WM_Q6_PAD default)".into());
        }
        if let Some((ex, blob)) = &l.q8 {
            cu::moe_gate_up_q8(ex, *blob, &sc.ids, &sc.x, &mut sc.act, l.ff, D, k, 1).map_err(e)?;
            cu::moe_down_q8(ex, *blob, &sc.ids, &sc.wts, &sc.act, &mut sc.y, l.ff, D, k, 1).map_err(e)?;
        } else if l.padded {
            cu::moe_gate_up_q6k_p(&l.gate_exps, &l.up_exps, &sc.ids, &sc.x, &mut sc.act, l.ff, D, k).map_err(e)?;
            if let Some(dd) = &l.down_donor {
                cu::moe_down_mix_p(&l.down_exps, &dd.bank, &dd.map, dd.ty, &sc.ids, &sc.wts, &sc.act, &mut sc.y, l.ff, D, k).map_err(e)?;
            } else {
                cu::moe_down_q6k_p(&l.down_exps, &sc.ids, &sc.wts, &sc.act, &mut sc.y, l.ff, D, k).map_err(e)?;
            }
            if route::calib_on() {
                route::calib_add(self.layers.len(), ne, li, card, pos, k, l.ff, &sc.act, &sc.ids, &sc.wts)?;
            }
        } else {
            cu::moe_gate_up_q6k(&l.gate_exps, &l.up_exps, &sc.ids, &sc.x, &mut sc.act, l.ff, D, k).map_err(e)?;
            cu::moe_down_q6k(&l.down_exps, &sc.ids, &sc.wts, &sc.act, &mut sc.y, l.ff, D, k).map_err(e)?;
        }
        if !merged {
            l.sh_inp.mv(&sc.x, &mut sc.gl)?;
        }
        sc.moe_join(br)?;
        if merged {
            cu::gated_add_at(&mut sc.y, &sc.o, &sc.logits_r, self.reference.n_expert(), D).map_err(e)
        } else {
            cu::gated_add(&mut sc.y, &sc.o, &sc.gl, D).map_err(e)
        }
    }

    /// One token at `st.pos`.
    /// The resolved engine switches, for run records (OPTIMIZATION_TRIALS: record padding, router, exchange, graph).
    pub fn settings(&self) -> String {
        let env = |k: &str| std::env::var(k).unwrap_or_default();
        let l = &self.layers[0][0];
        format!(
            "planes={} q6_pad={} router_merged={} route_kernel={} exchange={} graph={} streams={} gdn_packed={} attn_packed={} gr_planes={} gpu_argmax={} ar_direct={} add_inject={} attn_score8={} prefill={} mtp_kvonly={} win_rowk={} win_xinj={} attn_lat={} attn_hg={} mv_smem={} tok_stage={} win_postwait={} mtp_head_split={} pin_read={}",
            env("WM_Q8_PLANES") == "1",
            l.padded,
            l.router.rows() == self.reference.n_expert() + 1,
            if env("WM_ROUTE_BLOCK").is_empty() { "warp" } else { "block" },
            if env("WM_AR_MAPPED") == "0" { "copy" } else { "mapped" },
            env("WM_GRAPH") == "1" && !self.taps,
            if env("WM_LEGACY_STREAM") == "1" { "legacy" } else { "per-device" },
            self.layers.iter().any(|p| matches!(p[0].mixer, Mixer::GdnPacked { .. })),
            self.layers.iter().any(|p| matches!(p[0].mixer, Mixer::AttnPacked { .. })),
            l.attn_hc.planes,
            self.gpu_argmax,
            self.ar_direct,
            self.add_inject,
            std::env::var("WM_ATTN_SCORE8").as_deref() != Ok("0"),
            if self.chunked_prefill_on() {
                match prefill::chunk_rows() { 0 => "chunk:auto".to_string(), c => format!("chunk:{c}") }
            } else {
                "window".to_string()
            },
            mtp::kv_only(),
            window::rowk(),
            window::xinj(),
            env("WM_ATTN_LAT") != "0",
            env("WM_ATTN_HG") != "0",
            env("WM_MV_SMEM") == "1",
            tok_stage_on(),
            if env("WM_WIN_POSTWAIT") == "xdev" { "xdev" } else { "same" },
            self.mtp.as_ref().is_some_and(|m| m.head_b.is_some()),
            window::pin_read(),
        )
    }

    pub fn forward(&self, st: &mut TpState, token: u32) -> R<Step> {
        self.forward_opt(st, token, true)
    }

    /// `head == false`: advance every layer's state (recurrent, KV, PLE, position) but skip the final GatedResidual,
    /// the vocabulary head and the logits download; the returned logits are empty (E047).
    /// E050: run the token and return the greedy next token from the per-card device argmax (12 bytes per card
    /// downloaded instead of the logits). Same choice as `wm_core::oracle::argmax` on the full logits.
    pub fn forward_greedy(&self, st: &mut TpState, token: u32) -> R<u32> {
        assert!(self.gpu_argmax, "forward_greedy needs WM_GPU_ARGMAX=1 at load");
        let t_enq = std::time::Instant::now();
        self.launch(st, token, true)?;
        st.enqueue_us = t_enq.elapsed().as_secs_f64() * 1e6;
        let mut shards = vec![];
        let mut off = 0;
        if let Some(ts) = st.tok.as_ref() {
            // RC2-G11: card 0's shard by an async copy behind the graph; card 1's once card 0's stream (which the graph
            // joins) has finished, so card 1's stream needs no cross-card wait
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                if c == 0 {
                    cu::copy_d2h_async(&ts.am, 0, &st.sc[0].am, 4).map_err(e)?;
                    cu::stream_synchronize().map_err(e)?;
                } else {
                    cu::copy_d2h_async(&ts.am, 4, &st.sc[1].am, 4).map_err(e)?;
                    cu::stream_synchronize().map_err(e)?;
                }
            }
            let v = ts.am.as_slice();
            for c in 0..2 {
                shards.push(([v[4 * c], v[4 * c + 1], v[4 * c + 2]], off));
                off += self.head[c].rows();
            }
        } else {
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                cu::stream_synchronize().map_err(e)?;
                let v = st.sc[c].am.to_vec().map_err(e)?;
                shards.push(([v[0], v[1], v[2]], off));
                off += self.head[c].rows();
            }
        }
        st.pos += 1;
        Ok(cu::argmax_combine(&shards) as u32)
    }

    /// Launch the token graph on card 0's stream; with RC2-G11 staging, ordered after card 1's staging copies and
    /// before card 1's later work (as `launch_two_card` for windows). Leaves card 0 current.
    fn launch_graph(&self, st: &TpState, head: bool) -> R<()> {
        let g = if head { &st.graph } else { &st.graph_nohead };
        let g = g.as_ref().unwrap();
        let Some(ts) = st.tok.as_ref() else {
            cu::set_device(self.devs[0]).map_err(e)?;
            return g.launch().map_err(e);
        };
        cu::set_device(self.devs[1]).map_err(e)?;
        ts.order[1].record().map_err(e)?;
        cu::set_device(self.devs[0]).map_err(e)?;
        ts.order[1].wait().map_err(e)?;
        g.launch().map_err(e)?;
        // No "card 1 waits for the graph" here (unlike `launch_two_card`): every caller synchronises card 0's stream,
        // which the graph joins, before card 1 gets more work; a cross-card wait left pending for the whole token
        // slowed every mapped exchange (+2-3 us each, 80 per token: RC2-G11 v1). `WM_TOK_POSTWAIT=1` restores it.
        if std::env::var("WM_TOK_POSTWAIT").as_deref() == Ok("1") {
            ts.order[0].record().map_err(e)?;
            cu::set_device(self.devs[1]).map_err(e)?;
            ts.order[0].wait().map_err(e)?;
        }
        cu::set_device(self.devs[0]).map_err(e)
    }

    /// prepare + graph launch (capturing on first use) or eager body, without waiting.
    fn launch(&self, st: &mut TpState, token: u32, head: bool) -> R<()> {
        self.prepare(st, token)?;
        if st.use_graph {
            if head && st.graph.is_none() {
                st.graph = Some(self.capture(st, true)?);
            }
            if !head && st.graph_nohead.is_none() {
                st.graph_nohead = Some(self.capture(st, false)?);
            }
            self.launch_graph(st, head)?;
        } else {
            let (mut t, mut r) = (vec![], vec![]);
            self.body(st, &mut t, &mut r, head)?;
        }
        Ok(())
    }

    pub fn forward_opt(&self, st: &mut TpState, token: u32, head: bool) -> R<Step> {
        let t_enq = std::time::Instant::now();
        self.prepare(st, token)?;
        let (mut taps, mut routing) = (vec![], vec![]);
        if st.use_graph {
            if head && st.graph.is_none() {
                st.graph = Some(self.capture(st, true)?);
            }
            if !head && st.graph_nohead.is_none() {
                st.graph_nohead = Some(self.capture(st, false)?);
            }
            self.launch_graph(st, head)?;
        } else {
            self.body(st, &mut taps, &mut routing, head)?;
        }
        st.enqueue_us = t_enq.elapsed().as_secs_f64() * 1e6;
        cu::set_device(self.devs[0]).map_err(e)?;
        cu::stream_synchronize().map_err(e)?; // a graph launch completes when every node, on both cards, has
        let mut logits = vec![];
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            cu::stream_synchronize().map_err(e)?;
            if head {
                logits.extend(st.sc[c].logits.as_ref().unwrap().to_vec().map_err(e)?);
            }
        }
        // E077 study hook: append the final residual streams h [8192] of every position to $WM_DUMP_H
        if let Ok(path) = std::env::var("WM_DUMP_H") {
            use std::io::Write;
            cu::set_device(self.devs[0]).map_err(e)?;
            let h = st.sc[0].h.slice(0, H).to_vec().map_err(e)?;
            let bytes: Vec<u8> = h.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::OpenOptions::new().create(true).append(true).open(&path).and_then(|mut f| f.write_all(&bytes)).map_err(|er| er.to_string())?;
        }
        st.pos += 1;
        Ok(Step { taps, logits, routing })
    }

    /// Host side of a token: the embedding, the PLE rows and the position on both cards (RC2-G11: staged async copies
    /// and the device-side 4-stream expansion; `WM_TOK_STAGE=0`: synchronous uploads).
    fn prepare(&self, st: &mut TpState, token: u32) -> R<()> {
        let pos = st.pos;
        assert!(pos < st.cap, "context limit {} (state capacity)", st.cap);
        self.gdn_settle(st)?;
        self.kv_pool_ready(st)?;
        self.kv_grow(st, pos + 1)?;
        st.ple.push_token(token);
        st.ple.pos = pos;
        let emb = self.reference.embedding(token);
        let ple_emb: Option<Vec<f32>> = (0..self.layers.len()).find_map(|li| wm_ref::ple_embedding(&self.reference, li, &st.ple));
        if tok_stage_on() {
            if st.tok.is_none() {
                let mut ev = vec![];
                for c in 0..2 {
                    cu::set_device(self.devs[c]).map_err(e)?;
                    ev.push((cu::Event::new().map_err(e)?, cu::Event::new().map_err(e)?));
                }
                let (d1, o1) = ev.pop().unwrap();
                let (d0, o0) = ev.pop().unwrap();
                st.tok = Some(TokStage {
                    f: cu::PinnedHost::new(2 * D).map_err(e)?,
                    p: cu::PinnedHost::new(1).map_err(e)?,
                    am: cu::PinnedHost::new(8).map_err(e)?,
                    done: [d0, d1],
                    order: [o0, o1],
                    used: false,
                });
            }
            let ts = st.tok.as_mut().unwrap();
            if ts.used {
                for x in ts.done.iter() {
                    x.synchronize().map_err(e)?;
                }
            }
            {
                let fs = ts.f.as_mut_slice();
                fs[..D].copy_from_slice(&emb);
                match &ple_emb {
                    Some(em) => {
                        fs[D..D + em.len()].copy_from_slice(em);
                        fs[D + em.len()..].fill(0.0);
                    }
                    None => fs[D..].fill(0.0),
                }
                ts.p.as_mut_slice()[0] = pos as i32;
            }
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                let sc = &mut st.sc[c];
                cu::copy_h2d_async(&mut sc.x, &ts.f, 0, D).map_err(e)?;
                if ple_emb.is_some() {
                    cu::copy_h2d_async(&mut sc.emb, &ts.f, D, D).map_err(e)?;
                }
                cu::copy_h2d_async(&mut sc.pos, &ts.p, 0, 1).map_err(e)?;
                ts.done[c].record().map_err(e)?;
                cu::expand_streams(&mut sc.h, &sc.x, 1).map_err(e)?;
            }
            ts.used = true;
            return Ok(());
        }
        let mut hv: Vec<f32> = Vec::with_capacity(H);
        for _ in 0..4 {
            hv.extend_from_slice(&emb);
        }
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            let sc = &mut st.sc[c];
            sc.h.copy_from(&hv).map_err(e)?;
            sc.pos.copy_from(&[pos as i32]).map_err(e)?;
            if let Some(em) = &ple_emb {
                sc.emb.copy_from(em).map_err(e)?;
            }
        }
        Ok(())
    }

    /// Capture `body` once as a two-card graph (origin: card 0's stream; card 1 forked in and joined by events).
    fn capture(&self, st: &mut TpState, head: bool) -> R<cu::Graph> {
        cu::set_device(self.devs[0]).map_err(e)?;
        let fork = cu::Event::new().map_err(e)?;
        cu::set_device(self.devs[1]).map_err(e)?;
        let join = cu::Event::new().map_err(e)?;
        cu::set_device(self.devs[0]).map_err(e)?;
        cu::capture_begin().map_err(e)?;
        fork.record().map_err(e)?;
        cu::set_device(self.devs[1]).map_err(e)?;
        fork.wait().map_err(e)?;
        let (mut t, mut r) = (vec![], vec![]);
        self.body(st, &mut t, &mut r, head)?;
        cu::set_device(self.devs[1]).map_err(e)?;
        join.record().map_err(e)?;
        cu::set_device(self.devs[0]).map_err(e)?;
        join.wait().map_err(e)?;
        let g = cu::capture_end().map_err(e)?;
        eprintln!("captured the token graph (head: {head})");
        Ok(g)
    }

    /// Every kernel and exchange of a token (no host copies unless taps are on).
    fn body(&self, st: &mut TpState, taps: &mut Vec<Vec<f32>>, routing: &mut Vec<Vec<(usize, f32)>>, head: bool) -> R<()> {
        for (li, pair) in self.layers.iter().enumerate() {
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                let (l, sc, ls) = (&pair[c], &mut st.sc[c], &mut st.layers[li][c]);
                if let (Some(p), Some(ps)) = (&l.ple, ls.ple.as_mut()) {
                    p.key.mv(&sc.emb, &mut sc.big)?;
                    p.value.mv(&sc.emb, &mut sc.o)?;
                    cu::ple_at(&p.w, ps, &sc.big, &sc.o, &mut sc.h, &sc.pos, EPS).map_err(e)?;
                }
                TpEngine::gr(&l.attn_hc, sc)?;
                // E051: the output projection also writes its partial into the next exchange slot
                let slot = if self.ar_direct { Some(st.ar.next_slot(c, D)) } else { None };
                self.mixer(l, ls, sc, slot)?;
            }
            // E061: exchange + inject fused (WM_ADD_INJECT=0 reverts); taps read o / y afterwards only via h
            let fuse = self.add_inject && !self.ar_direct;
            {
                let (a, b) = st.sc.split_at_mut(1);
                let (sa, sb) = (&mut a[0], &mut b[0]);
                if fuse {
                    st.ar.run_inject(&mut sa.o, &mut sb.o, &mut sa.h, &mut sb.h, &sa.hc.inj, &sb.hc.inj).map_err(e)?;
                } else if self.ar_direct {
                    st.ar.run_staged(&mut sa.o, &mut sb.o, D).map_err(e)?;
                } else {
                    st.ar.run(&mut sa.o, &mut sb.o, D).map_err(e)?;
                }
            }
            for c in 0..2 {
                cu::set_device(self.devs[c]).map_err(e)?;
                let (l, sc) = (&pair[c], &mut st.sc[c]);
                if !fuse {
                    cu::hc_inject(&mut sc.h, &sc.o, &sc.hc.inj).map_err(e)?;
                }
                TpEngine::gr(&l.ffn_hc, sc)?;
                self.moe(l, sc, li, c, st.pos)?;
            }
            {
                let (a, b) = st.sc.split_at_mut(1);
                let (sa, sb) = (&mut a[0], &mut b[0]);
                if fuse {
                    st.ar.run_inject(&mut sa.y, &mut sb.y, &mut sa.h, &mut sb.h, &sa.hc.inj, &sb.hc.inj).map_err(e)?;
                } else {
                    st.ar.run(&mut sa.y, &mut sb.y, D).map_err(e)?;
                }
            }
            if !fuse {
                for c in 0..2 {
                    cu::set_device(self.devs[c]).map_err(e)?;
                    let sc = &mut st.sc[c];
                    cu::hc_inject(&mut sc.h, &sc.y, &sc.hc.inj).map_err(e)?;
                }
            }
            if self.taps {
                cu::set_device(self.devs[0]).map_err(e)?;
                let sc = &mut st.sc[0];
                cu::stream_mean(&sc.h, &mut sc.tap).map_err(e)?;
                taps.push(sc.tap.to_vec().map_err(e)?);
                let (ids, w) = (sc.ids.to_vec().map_err(e)?, sc.wts.to_vec().map_err(e)?);
                routing.push(ids.iter().zip(&w).map(|(&i, &w)| (i as usize, w)).collect());
            }
        }
        if !head {
            return Ok(());
        }
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            let sc = &mut st.sc[c];
            TpEngine::gr(&self.out_hc[c], sc)?;
            sc.qx.set(&sc.x, D)?;
            let lg = sc.logits.as_mut().unwrap();
            self.head[c].mvq(&sc.x, &sc.qx, lg)?;
            if self.gpu_argmax {
                cu::argmax_shard(lg, self.head[c].rows(), &mut sc.am).map_err(e)?;
            }
        }
        Ok(())
    }

    fn gr(g: &Gr, sc: &mut Scratch) -> R<()> {
        Engine::gr(g, sc)
    }
}

/// X2P-4 (`WM_ACT=x2 WM_X2_ONLY=<families>`): x2 only for the listed weight families, one plane (the int8 path)
/// elsewhere. Families: attn (attention projections in + out), gdn (GDN projections in + out), shexp (shared expert:
/// gate, up, down, gate logit), gr (GatedResidual down / up / inject, incl. the output one), head, ple (key / value).
/// The drafter's own weights are never listed (drafts only steer verify windows).
/// PP-3d: tag every trunk weight for the precision trace (`WM_PREC_TRACE=1` / `WM_PREC_STRICT=1`).
fn prec_tags(layers: &[[TpLayer; 2]], out_hc: &[&Gr; 2], head: &[&DevMat; 2]) -> R<()> {
    if std::env::var("WM_PREC_TRACE").as_deref() != Ok("1") && std::env::var("WM_PREC_STRICT").as_deref() != Ok("1") {
        return Ok(());
    }
    let tag = |m: &DevMat, t: String| -> R<()> {
        match m {
            DevMat::Q8Planes(w, ..) => cu::prec_tag(w.buf(), &t),
            DevMat::Q8(w, ..) | DevMat::Q6K(w, ..) => cu::prec_tag(w, &t),
            DevMat::F32(w, ..) => cu::prec_tag(w, &t),
            DevMat::Bf16(w, ..) => cu::prec_tag(w, &t),
        }
        .map_err(e)
    };
    let gr = |g: &Gr, t: &str| -> R<()> {
        cu::prec_tag(&g.down, &format!("{t}.down")).map_err(e)?;
        cu::prec_tag(&g.up, &format!("{t}.up")).map_err(e)?;
        if let Some(i) = &g.inject {
            cu::prec_tag(i, &format!("{t}.inj")).map_err(e)?;
        }
        Ok(())
    };
    for (li, pair) in layers.iter().enumerate() {
        for (c, l) in pair.iter().enumerate() {
            let p = |f: &str| format!("L{li}.{f} c{c}");
            match &l.mixer {
                Mixer::Gdn { qkv, z, beta, alpha, out, .. } => {
                    for (m, n) in [(qkv, "qkv"), (z, "z"), (beta, "beta"), (alpha, "alpha"), (out, "out")] {
                        tag(m, p(&format!("gdn.{n}")))?;
                    }
                }
                Mixer::GdnPacked { proj, out, .. } => {
                    tag(proj, p("gdn.proj"))?;
                    tag(out, p("gdn.out"))?;
                }
                Mixer::AttnPacked { proj, out, .. } => {
                    tag(proj, p("attn.proj"))?;
                    tag(out, p("attn.out"))?;
                }
                Mixer::Attn { q, k, v, out, .. } => {
                    for (m, n) in [(q, "q"), (k, "k"), (v, "v"), (out, "out")] {
                        tag(m, p(&format!("attn.{n}")))?;
                    }
                }
            }
            tag(&l.router, p("router"))?;
            for (m, n) in [(&l.sh_inp, "inp"), (&l.sh_gate, "gate"), (&l.sh_up, "up"), (&l.sh_down, "down")] {
                tag(m, p(&format!("shexp.{n}")))?;
            }
            if let Some(b) = &l.ple {
                tag(&b.key, p("ple.key"))?;
                tag(&b.value, p("ple.value"))?;
            }
            gr(&l.attn_hc, &p("gr.attn"))?;
            gr(&l.ffn_hc, &p("gr.ffn"))?;
        }
    }
    for (c, g) in out_hc.iter().enumerate() {
        gr(g, &format!("out.gr c{c}"))?;
    }
    for (c, h) in head.iter().enumerate() {
        tag(h, format!("head c{c}"))?;
    }
    Ok(())
}

fn x2_filter(layers: &[[TpLayer; 2]], out_hc: &[&Gr; 2], head: &[&DevMat; 2], devs: [i32; 2]) -> R<()> {
    // PP-3: under `WM_ACT=x2f` the filter is always on: the trunk families in two planes (default all of them), the
    // MTP drafter's own weights (never registered) in int8, its validated arithmetic
    cu::x2_reset(); // a filter or ranges left by an earlier engine in this process
    let x2f = std::env::var("WM_ACT").as_deref() == Ok("x2f");
    if std::env::var("WM_ACT").as_deref() != Ok("x2") && !x2f {
        return Ok(());
    }
    let list = match std::env::var("WM_X2_ONLY") {
        Ok(l) => l,
        Err(_) if x2f => "attn,gdn,shexp,gr,ple,head".to_string(),
        Err(_) => return Ok(()),
    };
    let fam: Vec<&str> = list.split(',').map(|f| f.trim()).filter(|f| !f.is_empty()).collect();
    for f in &fam {
        if !["attn", "gdn", "shexp", "gr", "head", "ple", "none"].contains(f) {
            return Err(format!("WM_X2_ONLY: unknown family {f} (attn gdn shexp gr head ple none)"));
        }
    }
    let on = |f: &str| fam.contains(&f);
    let mut n = 0usize;
    let mut reg = |m: &DevMat| -> R<()> {
        match m {
            DevMat::Q8Planes(w, ..) => cu::x2_weights(Some(w.buf())).map_err(e)?,
            DevMat::Q8(w, ..) => cu::x2_weights(Some(w)).map_err(e)?,
            _ => return Ok(()),
        }
        n += 1;
        Ok(())
    };
    let gr = |g: &Gr| -> R<usize> {
        cu::x2_weights(Some(&g.down)).map_err(e)?;
        cu::x2_weights(Some(&g.up)).map_err(e)?;
        if let Some(i) = &g.inject {
            cu::x2_weights(Some(i)).map_err(e)?;
        }
        Ok(3)
    };
    cu::x2_weights::<u8>(None).map_err(e)?;
    let mut ng = 0;
    for pair in layers {
        for l in pair {
            match &l.mixer {
                Mixer::Gdn { qkv, z, beta, alpha, out, .. } if on("gdn") => {
                    for m in [qkv, z, beta, alpha, out] {
                        reg(m)?;
                    }
                }
                Mixer::GdnPacked { proj, out, .. } if on("gdn") => {
                    reg(proj)?;
                    reg(out)?;
                }
                Mixer::AttnPacked { proj, out, .. } if on("attn") => {
                    reg(proj)?;
                    reg(out)?;
                }
                Mixer::Attn { q, k, v, out, .. } if on("attn") => {
                    for m in [q, k, v, out] {
                        reg(m)?;
                    }
                }
                _ => {}
            }
            if on("shexp") {
                for m in [&l.sh_inp, &l.sh_gate, &l.sh_up, &l.sh_down] {
                    reg(m)?;
                }
            }
            if on("ple") {
                if let Some(p) = &l.ple {
                    reg(&p.key)?;
                    reg(&p.value)?;
                }
            }
            if on("gr") {
                ng += gr(&l.attn_hc)? + gr(&l.ffn_hc)?;
            }
        }
    }
    if on("gr") {
        for g in out_hc {
            ng += gr(g)?;
        }
    }
    if on("head") {
        for h in head {
            reg(h)?;
        }
    }
    let _ = devs;
    eprintln!("x2 filter (WM_X2_ONLY={list}): {n} projection buffers, {ng} GatedResidual buffers in x2");
    Ok(())
}
