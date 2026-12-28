//! wm-engine: the stratarustus decode engine (docs/M3_PLAN.md).
//!
//! M3 v1: layers are split over devices (default: two P5000s at upstream's K = 21); every weight of a layer lives on
//! its card, routed experts included (Q6: 13.9 + 13.1 GiB, measured), so no weight crosses PCIe while decoding. The
//! hyper-connection state (32 KB) is handed to the next card through the host (never peer access, HARDWARE.md).
//! v0's mode (experts copied from the host per token) stays available for one-card runs. PLE: the host gathers the
//! token's n-gram rows (they depend only on tokens, 8 KB), the device does the rest. Every op is L0-tested against
//! wm-ref.
use std::ops::Range;
use wm_core::gguf::GgufFile;
use wm_cpu::dequant::{self, dequant_row, row_bytes};
use wm_cuda as cu;
use wm_cuda::DeviceBuffer;

pub mod copy;
pub mod nemo;
pub mod sample;
mod tp;
pub use tp::{calib_flush, is_oom, replay_header, replay_stats, token_hash, ImgRows, KvStorage, ReplayStats, StateOpts, STEPS, TopRow, TpCheckpoint, TpEngine, TpState, TOPK_MAX};
/// T041: drafts per window: 5 where a window row is cheap (sm_70+), 3 on Pascal (T025, Q6F-D2).
pub fn mtp_depth_default() -> usize {
    if after_pascal() { 5 } else { 3 }
}

/// Whether the cards are newer than Pascal (the gate of the changes measured on Turing only).
pub fn after_pascal() -> bool {
    wm_cuda::compute_capability() >= 70
}

const D: usize = 2048;
const H: usize = 8192;
const EPS: f32 = 1e-6;

type R<T> = Result<T, String>;
fn e(x: cu::CudaError) -> String {
    x.to_string()
}

/// A weight matrix [rows][k] on the device: native Q8_0 / Q6_K, opt-in planar Q8_0, or f32.
pub enum DevMat {
    Q8(DeviceBuffer<u8>, usize, usize),
    Q8Planes(cu::Q8Planes, usize, usize),
    Q6K(DeviceBuffer<u8>, usize, usize),
    F32(DeviceBuffer<f32>, usize, usize),
    /// V11: the GGUF's BF16 kept as BF16 (the f32 kernels widen on load: the same products as `F32`)
    Bf16(DeviceBuffer<u16>, usize, usize),
}

fn tensor<'a>(files: &'a [GgufFile], name: &str) -> R<(&'a [u8], u32, usize, usize)> {
    let (f, t) = files.iter().find_map(|f| f.tensor(name).map(|t| (f, t))).ok_or(format!("missing tensor {name}"))?;
    Ok((f.tensor_data(t), t.type_id, t.dims[0] as usize, t.dims[1..].iter().product::<u64>() as usize))
}

/// The GGUF bytes of a block of a [rows][k] tensor: the given row ranges, and within each row the given column ranges
/// (element indices, multiples of the type's block). `None` = all. Returns (bytes, rows, k) of the block.
fn shard_bytes(b: &[u8], ty: u32, k: usize, rows: usize, rsel: Option<&[Range<usize>]>, csel: Option<&[Range<usize>]>) -> (Vec<u8>, usize, usize) {
    let (be, bb) = dequant::block_shape(ty).expect("known type");
    let rb = row_bytes(ty, k);
    let all_r = [0..rows];
    let all_c = [0..k];
    let rsel = rsel.unwrap_or(&all_r);
    let csel = csel.unwrap_or(&all_c);
    let k2: usize = csel.iter().map(|c| c.len()).sum();
    let mut out = Vec::with_capacity(rsel.iter().map(|r| r.len()).sum::<usize>() * row_bytes(ty, k2));
    let mut n_rows = 0;
    for rr in rsel {
        assert!(rr.end <= rows);
        for r in rr.clone() {
            for c in csel {
                assert!(c.start % be == 0 && c.end % be == 0 && c.end <= k, "column range {c:?} not block aligned");
                out.extend_from_slice(&b[r * rb + c.start / be * bb..r * rb + c.end / be * bb]);
            }
            n_rows += 1;
        }
    }
    (out, n_rows, k2)
}

/// V3: `shard_bytes` (then the V7 split Q6_K layout when `pad`) over the mmapped
/// tensor, rows split across `WM_LOAD_THREADS` threads (default 12). Same bytes as the two-step path.
fn shard_bytes_par(b: &[u8], ty: u32, k: usize, rows: usize, rsel: Option<&[Range<usize>]>, csel: Option<&[Range<usize>]>, pad: bool) -> (Vec<u8>, usize, usize) {
    let (be, bb) = dequant::block_shape(ty).expect("known type");
    assert!(!pad || bb == 210);
    let rb = row_bytes(ty, k);
    let all_r = [0..rows];
    let all_c = [0..k];
    let rsel = rsel.unwrap_or(&all_r);
    let csel = csel.unwrap_or(&all_c);
    for c in csel {
        assert!(c.start % be == 0 && c.end % be == 0 && c.end <= k, "column range {c:?} not block aligned");
    }
    let k2: usize = csel.iter().map(|c| c.len()).sum();
    assert!(!pad || bb == 210);
    let obb = bb;
    let orb = k2 / be * obb;
    let src_rows: Vec<usize> = rsel.iter().flat_map(|r| {
        assert!(r.end <= rows);
        r.clone()
    }).collect();
    let n = src_rows.len();
    let mut out = vec![0u8; n * orb];
    let nth = std::env::var("WM_LOAD_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(12usize).max(1);
    let per = n.div_ceil(nth).max(1);
    std::thread::scope(|sc| {
        for (ci, chunk) in out.chunks_mut(per * orb).enumerate() {
            let src_rows = &src_rows;
            sc.spawn(move || {
                for (i, orow) in chunk.chunks_exact_mut(orb).enumerate() {
                    let r = src_rows[ci * per + i];
                    let mut o = 0;
                    for c in csel {
                        let src = &b[r * rb + c.start / be * bb..r * rb + c.end / be * bb];
                        orow[o..o + src.len()].copy_from_slice(src);
                        o += src.len();
                    }
                }
            });
        }
    });
    if pad {
        // V7: the split layout over the whole shard (block groups span rows when a row has fewer than 8 blocks)
        let mut s = vec![0u8; out.len()];
        cu::q6k_split8_into(&out, &mut s);
        return (s, n, k2);
    }
    (out, n, k2)
}

impl DevMat {
    fn upload(files: &[GgufFile], name: &str) -> R<Self> {
        let (b, ty, k, rows) = tensor(files, name)?;
        Self::from_raw(b, ty, rows, k)
    }
    /// V11: `upload`, keeping a BF16 tensor as BF16 (`WM_BF16_KEEP=0`: widened to f32 as before).
    fn upload_bf16(files: &[GgufFile], name: &str) -> R<Self> {
        let (b, ty, k, rows) = tensor(files, name)?;
        if ty == dequant::BF16 && std::env::var("WM_BF16_KEEP").as_deref() != Ok("0") {
            let v: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            return Ok(DevMat::Bf16(DeviceBuffer::from_slice(&v).map_err(e)?, rows, k));
        }
        Self::from_raw(b, ty, rows, k)
    }
    /// Rows `rsel` / columns `csel` of a tensor (H2 shards).
    fn shard(files: &[GgufFile], name: &str, rsel: Option<&[Range<usize>]>, csel: Option<&[Range<usize>]>) -> R<Self> {
        let (b, ty, k, rows) = tensor(files, name)?;
        let (v, r2, k2) = shard_bytes(b, ty, k, rows, rsel, csel);
        Self::from_raw(&v, ty, r2, k2)
    }
    fn from_raw(b: &[u8], ty: u32, rows: usize, k: usize) -> R<Self> {
        Ok(match ty {
            dequant::Q8_0 => DevMat::Q8(DeviceBuffer::from_slice(b).map_err(e)?, rows, k),
            dequant::Q6_K => DevMat::Q6K(DeviceBuffer::from_slice(b).map_err(e)?, rows, k),
            ty => {
                let mut v = vec![0f32; rows * k];
                let rb = row_bytes(ty, k);
                for r in 0..rows {
                    dequant_row(ty, &b[r * rb..(r + 1) * rb], &mut v[r * k..(r + 1) * k]);
                }
                DevMat::F32(DeviceBuffer::from_slice(&v).map_err(e)?, rows, k)
            }
        })
    }
    fn k(&self) -> usize {
        match self {
            DevMat::Q8(_, _, k) | DevMat::Q8Planes(_, _, k) | DevMat::Q6K(_, _, k) | DevMat::F32(_, _, k) | DevMat::Bf16(_, _, k) => *k,
        }
    }
    fn rows(&self) -> usize {
        match self {
            DevMat::Q8(_, r, _) | DevMat::Q8Planes(_, r, _) | DevMat::Q6K(_, r, _) | DevMat::F32(_, r, _) | DevMat::Bf16(_, r, _) => *r,
        }
    }
    fn bytes(&self) -> usize {
        match self {
            DevMat::Q8(b, ..) | DevMat::Q6K(b, ..) => b.len(),
            DevMat::F32(b, ..) => b.len() * 4,
            DevMat::Bf16(b, ..) => b.len() * 2,
            DevMat::Q8Planes(_, r, k) => r * (k / 32) * 34,
        }
    }
    /// y = W x where x is also given quantised (`quantize_x_q8` of the same x): Q8_0 weights run on DP4A
    /// (int8 activations per 32-block, as upstream's q8_1 path), other types use the f32 kernels.
    fn mvq(&self, x: &DeviceBuffer<f32>, xq: &Qx, y: &mut DeviceBuffer<f32>) -> R<()> {
        match self {
            DevMat::Q8(w, r, k) => {
                debug_assert!(xq.n >= *k);
                cu::q8_0_matvec_dp4a(w, &xq.q, &xq.d, y, *r, *k, 1).map_err(e)
            }
            DevMat::Q8Planes(w, r, k) => w.matvec(&xq.q, &xq.d, y, *r, *k).map_err(e),
            _ => self.mv(x, y),
        }
    }
    /// t rows: x [t][k] (quantised in xq), y [t][rows]; each row as `mvq` computes it (bit-identical).
    fn mvq_t(&self, x: &DeviceBuffer<f32>, xq: &Qx, y: &mut DeviceBuffer<f32>, t: usize) -> R<()> {
        let (r, k) = (self.rows(), self.k());
        match self {
            DevMat::Q8(w, ..) => cu::q8_0_matvec_dp4a(w, &xq.q, &xq.d, y, r, k, t).map_err(e),
            DevMat::Q8Planes(w, ..) => w.matvec_t(&xq.q, &xq.d, y, r, k, t).map_err(e),
            // E059: the T-row f32 kernel pays off from T = 2 (T = 1 keeps the original kernel)
            DevMat::F32(w, ..) if t >= 2 && std::env::var("WM_WIN_GROUPED").as_deref() != Ok("0") => cu::f32_matvec_t(w, x, y, r, k, t).map_err(e),
            DevMat::Bf16(w, ..) if t >= 2 && std::env::var("WM_WIN_GROUPED").as_deref() != Ok("0") => cu::bf16_matvec_t(w, x, y, r, k, t).map_err(e),
            _ => {
                for j in 0..t {
                    self.mv(&x.slice(j * k, k), &mut y.slice_mut(j * r, r))?;
                }
                Ok(())
            }
        }
    }
    /// t rows of f32 x [t][k], quantised here: one launch where the fused kernel applies (T012, sm_70+), else `Qx::set` +
    /// `mvq_t`. Bit-identical either way; `xq` holds x's codes afterwards only in the second case.
    fn mvx_t(&self, x: &DeviceBuffer<f32>, xq: &mut Qx, y: &mut DeviceBuffer<f32>, t: usize) -> R<()> {
        if let DevMat::Q8Planes(w, r, k) = self {
            if w.matvec_x(None, x, y, *r, *k, t).map_err(e)? {
                return Ok(());
            }
        }
        xq.set(x, t * self.k())?;
        if t == 1 {
            self.mvq(x, xq, y)
        } else {
            self.mvq_t(x, xq, y, t)
        }
    }
    /// y = W x (one token).
    fn mv(&self, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>) -> R<()> {
        match self {
            DevMat::Q8Planes(..) => return Err("Q8 planes require quantised activations".into()),
            DevMat::Q8(w, r, k) => cu::q8_0_matvec_f32(w, x, y, *r, *k, 1),
            DevMat::Q6K(w, r, k) => cu::q6_k_matvec_f32(w, 0, x, y, *r, *k, 1),
            DevMat::F32(w, r, k) => cu::f32_matvec(w, x, y, *r, *k),
            DevMat::Bf16(w, r, k) => cu::bf16_matvec(w, x, y, *r, *k),
        }
        .map_err(e)
    }
}

/// An activation vector quantised to int8 per 32-block (for the DP4A matvecs).
struct Qx {
    /// PP-4: the mode's extra buffers (owned; unregistered before `q` is freed)
    _reg: Option<cu::QxReg>,
    q: DeviceBuffer<i8>,
    d: DeviceBuffer<f32>,
    n: usize,
}
impl Qx {
    fn new(cap: usize) -> R<Self> {
        let q = DeviceBuffer::new(cap).map_err(e)?;
        let reg = cu::qx_register(&q).map_err(e)?;
        Ok(Qx { _reg: reg, q, d: DeviceBuffer::new(cap / 32).map_err(e)?, n: 0 })
    }
    fn set(&mut self, x: &DeviceBuffer<f32>, n: usize) -> R<&Self> {
        cu::quantize_x_q8(x, &mut self.q, &mut self.d, n).map_err(e)?;
        self.n = n;
        Ok(self)
    }
}

fn dev_f32(files: &[GgufFile], name: &str) -> R<DeviceBuffer<f32>> {
    into_f32(DevMat::upload(files, name)?, name)
}
fn into_f32(m: DevMat, name: &str) -> R<DeviceBuffer<f32>> {
    match m {
        DevMat::F32(b, ..) => Ok(b),
        _ => Err(format!("{name}: expected a float tensor")),
    }
}
fn q8(files: &[GgufFile], name: &str) -> R<DeviceBuffer<u8>> {
    match DevMat::upload(files, name)? {
        DevMat::Q8(b, ..) => Ok(b),
        _ => Err(format!("{name}: expected Q8_0 (the GatedResidual kernel reads the GGUF's Q8_0)")),
    }
}

struct Gr {
    norm: DeviceBuffer<f32>,
    down: DeviceBuffer<u8>,
    up: DeviceBuffer<u8>,
    inject: Option<DeviceBuffer<u8>>,
    /// down / up in the planes layout (E048, `WM_GR_PLANES=1`); inject stays native
    planes: bool,
}
impl Gr {
    fn load(files: &[GgufFile], p: &str, inject: bool) -> R<Self> {
        let planes = std::env::var("WM_GR_PLANES").as_deref() != Ok("0");
        let q8p = |n: &str| -> R<DeviceBuffer<u8>> {
            if !planes {
                return q8(files, n);
            }
            let (b, ty, _, _) = tensor(files, n)?;
            if ty != dequant::Q8_0 {
                return Err(format!("{n}: expected Q8_0"));
            }
            DeviceBuffer::from_slice(&cu::q8_planes_pack(b)).map_err(e)
        };
        Ok(Gr {
            norm: dev_f32(files, &format!("{p}_norm.weight"))?,
            down: q8p(&format!("{p}_down.weight"))?,
            up: q8p(&format!("{p}_up.weight"))?,
            inject: if inject { Some(q8(files, &format!("{p}_inject.weight"))?) } else { None },
            planes,
        })
    }
    fn bytes(&self) -> usize {
        self.down.len() + self.up.len() + self.inject.as_ref().map_or(0, |b| b.len()) + self.norm.len() * 4
    }
}

enum Mixer {
    Gdn { qkv: DevMat, z: DevMat, beta: DevMat, alpha: DevMat, w: cu::GdnWeights, out: DevMat },
    /// H2 only (E049, `WM_GDN_PACK=1`): rows [qkv | z | beta | alpha] of one card's shard in one matrix.
    GdnPacked { proj: DevMat, rows: [usize; 4], w: cu::GdnWeights, out: DevMat },
    /// H2 only (E052, `WM_ATTN_PACK=1`): rows [q+gate | k | v] of one card's shard in one matrix.
    AttnPacked { proj: DevMat, rows: [usize; 3], q_norm: DeviceBuffer<f32>, k_norm: DeviceBuffer<f32>, out: DevMat },
    Attn { q: DevMat, k: DevMat, v: DevMat, q_norm: DeviceBuffer<f32>, k_norm: DeviceBuffer<f32>, out: DevMat },
}

/// One routed-expert tensor [k, rows, n_expert]: resident on the layer's card, or the host bytes (v0 mode).
struct Experts<'a> {
    host: &'a [u8],
    dev: Option<DeviceBuffer<u8>>,
    ty: u32,
    rows: usize,
    k: usize,
}
impl<'a> Experts<'a> {
    fn get(files: &'a [GgufFile], name: &str, resident: bool) -> R<Self> {
        let (b, ty, k, _) = tensor(files, name)?;
        let (_, t) = files.iter().find_map(|f| f.tensor(name).map(|t| (f, t))).unwrap();
        if ty != dequant::Q6_K && ty != dequant::Q8_0 {
            return Err(format!("{name}: expert type {ty} not supported (Q6_K, Q8_0)"));
        }
        let dev = if resident { Some(DeviceBuffer::from_slice(b).map_err(e)?) } else { None };
        Ok(Experts { host: b, dev, ty, rows: t.dims[1] as usize, k })
    }
    fn per_expert(&self) -> usize {
        self.rows * row_bytes(self.ty, self.k)
    }
    /// y = W_e x, from the resident copy or through `stage` (v0 mode).
    fn mv(&self, ei: usize, stage: &mut DeviceBuffer<u8>, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>) -> R<()> {
        let n = self.per_expert();
        let (w, off) = match &self.dev {
            Some(d) => (d, ei * n),
            None => {
                stage.copy_from(&self.host[ei * n..(ei + 1) * n]).map_err(e)?;
                (&*stage, 0)
            }
        };
        if self.ty == dequant::Q6_K {
            cu::q6_k_matvec_f32(w, off, x, y, self.rows, self.k, 1)
        } else {
            assert_eq!(off, 0, "resident Q8_0 experts need an offset matvec (not yet)");
            cu::q8_0_matvec_f32(w, x, y, self.rows, self.k, 1)
        }
        .map_err(e)
    }
}

struct PleBlock {
    w: cu::PleWeights,
    key: DevMat,
    value: DevMat,
}

struct Layer<'a> {
    dev: i32,
    ple: Option<PleBlock>,
    attn_hc: Gr,
    ffn_hc: Gr,
    mixer: Mixer,
    router: DevMat,
    sh_inp: DevMat,
    sh_gate: DevMat,
    sh_up: DevMat,
    sh_down: DevMat,
    gate_exps: Experts<'a>,
    up_exps: Experts<'a>,
    down_exps: Experts<'a>,
}

enum MixState {
    Gdn(cu::GdnDevState),
    Attn(cu::AttnDevState),
}
struct LayerState {
    mix: MixState,
    ple: Option<cu::PleDevState>,
    /// A3: the QSA indexer's key caches (attention layers, when the state's capacity exceeds ATTN_MAX_CTX).
    qsa: Option<cu::QsaCache>,
}

/// Scratch buffers for one token, one set per device.
struct Scratch {
    /// T009: fork / join events of the shared-expert branch (this card), created on first use
    fork: Option<[cu::Event; 2]>,
    /// T124: counts the blocks of `moe_head_win` that have finished; 0 between launches
    cnt: DeviceBuffer<i32>,
    h: DeviceBuffer<f32>,
    x: DeviceBuffer<f32>,
    o: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    big: DeviceBuffer<f32>,  // qkv / q+gate projection [8192]
    mid: DeviceBuffer<f32>,  // GDN z [4096], or the attention core output [4096]
    core: DeviceBuffer<f32>, // GDN core output [4096]
    k: DeviceBuffer<f32>,    // attn k [512] / GDN beta
    v: DeviceBuffer<f32>,    // attn v [512] / GDN alpha
    g: DeviceBuffer<f32>,    // expert gate [512]
    u: DeviceBuffer<f32>,    // expert up [512]
    a: DeviceBuffer<f32>,    // swiglu [512]
    logits_r: DeviceBuffer<f32>,
    gl: DeviceBuffer<f32>,
    ids: DeviceBuffer<i32>,     // routed experts [k]
    wts: DeviceBuffer<f32>,     // their weights [k]
    act: DeviceBuffer<f32>,     // gate/up activations [k][ff]
    stage: [DeviceBuffer<u8>; 3], // v0 mode: expert staging (gate, up, down); 1 byte when experts are resident
    hc: cu::HcScratch,
    tap: DeviceBuffer<f32>,
    /// E050: [max, index bits, isnan(x[0])] of this card's vocabulary shard
    am: DeviceBuffer<f32>,
    logits: Option<DeviceBuffer<f32>>,
    qx: Qx,
    emb: DeviceBuffer<f32>, // PLE n-gram embedding [16 x 128]
    pos: DeviceBuffer<i32>, // the token's position, for graph-safe kernels
    /// A3: QSA selection / sparse-attention scratch (H2 states with capacity > ATTN_MAX_CTX).
    qsa: Option<cu::QsaScratch>,
}

impl Scratch {
    /// On the current device. `act`: MoE activations [k][ff]; `stage`: v0 expert staging bytes; `logits`: head rows.
    fn new(router_rows: usize, act: usize, stage: [usize; 3], logits: Option<usize>) -> R<Self> {
        Scratch::new_rows(router_rows, act, stage, logits, 1)
    }
    /// Room for t token rows in every per-token buffer (verify windows); rows are contiguous.
    /// T009 (`WM_MOE_CONC`: 1 / 0 forces; default on sm_70+): inside a captured graph, run `f` (work independent of what
    /// the main stream launches until `moe_join`) as a parallel branch on this card's side stream. Elsewhere: in line.
    fn moe_branch(&mut self, f: impl FnOnce(&mut Self) -> R<()>) -> R<bool> {
        static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        let on = ON.get_or_init(|| std::env::var("WM_MOE_CONC").ok().map(|v| v != "0")).unwrap_or_else(|| cu::compute_capability() >= 70);
        self.branch(on, f)
    }
    /// Runs `f` on the side stream, forked from here, when `on` and a graph is being captured (true: the caller joins with
    /// `moe_join` before it uses f's outputs); else in line (false).
    fn branch(&mut self, on: bool, f: impl FnOnce(&mut Self) -> R<()>) -> R<bool> {
        if !on || !cu::capturing() || cu::side() {
            return f(self).map(|_| false);
        }
        if self.fork.is_none() {
            self.fork = Some([cu::Event::new().map_err(e)?, cu::Event::new().map_err(e)?]);
        }
        self.fork.as_ref().unwrap()[0].record().map_err(e)?;
        cu::set_side(true);
        let r = (|| -> R<()> {
            self.fork.as_ref().unwrap()[0].wait().map_err(e)?;
            f(self)?;
            self.fork.as_ref().unwrap()[1].record().map_err(e)
        })();
        cu::set_side(false);
        r.map(|_| true)
    }
    fn moe_join(&self, branched: bool) -> R<()> {
        if branched { self.fork.as_ref().unwrap()[1].wait().map_err(e) } else { Ok(()) }
    }
    fn new_rows(router_rows: usize, act: usize, stage: [usize; 3], logits: Option<usize>, t: usize) -> R<Self> {
        let nb = |n: usize| DeviceBuffer::<f32>::new(t * n).map_err(e);
        let sb = |n| DeviceBuffer::<u8>::new(n).map_err(e);
        Ok(Scratch {
            fork: None,
            cnt: DeviceBuffer::from_slice(&[0i32]).map_err(e)?,
            h: nb(H)?,
            x: nb(D)?,
            o: nb(D)?,
            y: nb(D)?,
            big: nb(H)?,
            mid: nb(4096)?,
            core: nb(4096)?,
            k: nb(512)?,
            v: nb(512)?,
            g: nb(512)?,
            u: nb(512)?,
            a: nb(512)?,
            logits_r: nb(router_rows)?,
            gl: nb(1)?,
            ids: DeviceBuffer::<i32>::new(t * 8).map_err(e)?,
            wts: nb(8)?,
            act: nb(act)?,
            stage: [sb(stage[0])?, sb(stage[1])?, sb(stage[2])?], // v0 only (t = 1)
            hc: cu::HcScratch::new().map_err(e)?,
            tap: nb(D)?,
            am: nb(4)?,
            logits: match logits {
                Some(n) => Some(nb(n)?),
                None => None,
            },
            qx: Qx::new(t * 4096)?,
            emb: nb(D)?,
            pos: DeviceBuffer::from_slice(&vec![0i32; t]).map_err(e)?,
            qsa: None,
        })
    }
}

/// Where layers go. `split[i]` = (device, first layer); the last entry runs to the end and also holds the head.
#[derive(Clone, Debug)]
pub struct Placement {
    pub split: Vec<(i32, usize)>,
    pub resident_experts: bool,
}
impl Placement {
    /// Q6 on two P5000s: upstream's K = 21, all experts resident (13.9 + 13.1 GiB).
    pub fn two_cards(k: usize) -> Self {
        Placement { split: vec![(0, 0), (1, k)], resident_experts: true }
    }
    pub fn one_card_host_experts(dev: i32) -> Self {
        Placement { split: vec![(dev, 0)], resident_experts: false }
    }
    fn device_of(&self, layer: usize) -> i32 {
        self.split.iter().rev().find(|(_, first)| layer >= *first).map(|(d, _)| *d).unwrap()
    }
}

pub struct Engine<'a> {
    pub reference: wm_ref::Model<'a>,
    layers: Vec<Layer<'a>>,
    out_hc: Gr,
    head: DevMat,
    head_dev: i32,
    rope_dims: usize,
    rope_base: f32,
    pub placement: Placement,
    /// Resident bytes per device, in placement order.
    pub resident: Vec<(i32, usize)>,
    /// Collect per-layer taps (a device-to-host copy per layer; off for speed runs).
    pub taps: bool,
}

pub struct EngineState {
    layers: Vec<LayerState>,
    ple: wm_ref::State,
    sc: Vec<(i32, Scratch)>,
    pub pos: usize,
}

/// What one token's forward produced (same meaning as wm_ref::Step; taps empty unless `Engine::taps`).
#[derive(Default)]
pub struct Step {
    pub taps: Vec<Vec<f32>>,
    pub logits: Vec<f32>,
    pub routing: Vec<Vec<(usize, f32)>>,
}

impl<'a> Engine<'a> {
    /// Load: each layer's weights on its device. `files`: the trunk GGUF plus the PLE shard.
    pub fn load(files: &'a [GgufFile], placement: Placement) -> R<Self> {
        let reference = wm_ref::Model::load(files)?;
        let pack_q8 = std::env::var("WM_Q8_PLANES").as_deref() == Ok("1");
        // Only projections that use mvq accept planar weights. HC and f32-activation
        // matvecs continue to consume their native representation.
        let projection = |name: &str| -> R<DevMat> {
            let (b, ty, k, rows) = tensor(files, name)?;
            if pack_q8 && ty == dequant::Q8_0 {
                Ok(DevMat::Q8Planes(cu::Q8Planes::from_gguf(b).map_err(e)?, rows, k))
            } else {
                DevMat::from_raw(b, ty, rows, k)
            }
        };
        let meta_u = |k: &str| files.iter().find_map(|f| f.meta_u64(k)).ok_or(format!("missing {k}"));
        let n_layer = meta_u("qwen4exp.block_count")? as usize;
        let mut layers = vec![];
        let mut resident: Vec<(i32, usize)> = placement.split.iter().map(|(d, _)| (*d, 0)).collect();
        for l in 0..n_layer {
            let dev = placement.device_of(l);
            cu::set_device(dev).map_err(e)?;
            let b = |s: &str| format!("blk.{l}.{s}");
            let has = |s: &str| files.iter().any(|f| f.tensor(&b(s)).is_some());
            let mixer = if has("ssm_out.weight") {
                Mixer::Gdn {
                    qkv: projection(&b("attn_qkv.weight"))?,
                    z: projection(&b("attn_gate.weight"))?,
                    beta: projection(&b("ssm_beta.weight"))?,
                    alpha: projection(&b("ssm_alpha.weight"))?,
                    w: cu::GdnWeights {
                        conv_w: dev_f32(files, &b("ssm_conv1d.weight"))?,
                        a: dev_f32(files, &b("ssm_a"))?,
                        dt_bias: dev_f32(files, &b("ssm_dt.bias"))?,
                        norm: dev_f32(files, &b("ssm_norm.weight"))?,
                    },
                    out: projection(&b("ssm_out.weight"))?,
                }
            } else {
                Mixer::Attn {
                    q: projection(&b("attn_q.weight"))?,
                    k: projection(&b("attn_k.weight"))?,
                    v: projection(&b("attn_v.weight"))?,
                    q_norm: dev_f32(files, &b("attn_q_norm.weight"))?,
                    k_norm: dev_f32(files, &b("attn_k_norm.weight"))?,
                    out: projection(&b("attn_output.weight"))?,
                }
            };
            let re = placement.resident_experts;
            let ple = if reference.has_ple(l) {
                Some(PleBlock {
                    w: cu::PleWeights {
                        norm_key: dev_f32(files, &b("ple_norm_key.weight"))?,
                        norm_query: dev_f32(files, &b("ple_norm_query.weight"))?,
                        norm_conv: dev_f32(files, &b("ple_norm_conv.weight"))?,
                        conv: dev_f32(files, &b("ple_conv1d.weight"))?,
                    },
                    key: DevMat::upload(files, &b("ple_key.weight"))?,
                    value: DevMat::upload(files, &b("ple_value.weight"))?,
                })
            } else {
                None
            };
            let layer = Layer {
                dev,
                ple,
                attn_hc: Gr::load(files, &b("hc_attn"), true)?,
                ffn_hc: Gr::load(files, &b("hc_ffn"), true)?,
                mixer,
                router: DevMat::upload(files, &b("ffn_gate_inp.weight"))?,
                sh_inp: DevMat::upload(files, &b("ffn_gate_inp_shexp.weight"))?,
                sh_gate: projection(&b("ffn_gate_shexp.weight"))?,
                sh_up: projection(&b("ffn_up_shexp.weight"))?,
                sh_down: projection(&b("ffn_down_shexp.weight"))?,
                gate_exps: Experts::get(files, &b("ffn_gate_exps.weight"), re)?,
                up_exps: Experts::get(files, &b("ffn_up_exps.weight"), re)?,
                down_exps: Experts::get(files, &b("ffn_down_exps.weight"), re)?,
            };
            let mut bytes = layer.attn_hc.bytes() + layer.ffn_hc.bytes();
            if let Some(p) = &layer.ple {
                bytes += p.key.bytes() + p.value.bytes() + 4 * (3 * H + 4 * H);
            }
            bytes += match &layer.mixer {
                Mixer::Gdn { qkv, z, beta, alpha, out, .. } => qkv.bytes() + z.bytes() + beta.bytes() + alpha.bytes() + out.bytes(),
                Mixer::GdnPacked { .. } | Mixer::AttnPacked { .. } => unreachable!("H2 only"),
                Mixer::Attn { q, k, v, out, .. } => q.bytes() + k.bytes() + v.bytes() + out.bytes(),
            };
            bytes += layer.router.bytes() + layer.sh_inp.bytes() + layer.sh_gate.bytes() + layer.sh_up.bytes() + layer.sh_down.bytes();
            for x in [&layer.gate_exps, &layer.up_exps, &layer.down_exps] {
                bytes += x.dev.as_ref().map_or(0, |d| d.len());
            }
            resident.iter_mut().find(|(d, _)| *d == dev).unwrap().1 += bytes;
            layers.push(layer);
        }
        let head_dev = placement.split.last().unwrap().0;
        cu::set_device(head_dev).map_err(e)?;
        let out_hc = Gr::load(files, "output_hc", false)?;
        let head = projection("output.weight")?;
        resident.iter_mut().find(|(d, _)| *d == head_dev).unwrap().1 += out_hc.bytes() + head.bytes();
        let rope_base = files
            .iter()
            .find_map(|f| f.metadata.get("qwen4exp.rope.freq_base"))
            .and_then(|v| v.as_f64())
            .ok_or("missing rope.freq_base")? as f32;
        Ok(Engine {
            layers,
            out_hc,
            head,
            head_dev,
            rope_dims: meta_u("qwen4exp.rope.dimension_count")? as usize,
            rope_base,
            placement,
            resident,
            taps: true,
            reference,
        })
    }

    pub fn new_state(&self) -> R<EngineState> {
        let mut layers = vec![];
        for l in &self.layers {
            cu::set_device(l.dev).map_err(e)?;
            layers.push(LayerState {
                mix: match l.mixer {
                    Mixer::Gdn { .. } => MixState::Gdn(cu::GdnDevState::new().map_err(e)?),
                    Mixer::GdnPacked { .. } | Mixer::AttnPacked { .. } => unreachable!("H2 only"),
                    Mixer::Attn { .. } => MixState::Attn(cu::AttnDevState::new().map_err(e)?),
                },
                ple: if l.ple.is_some() { Some(cu::PleDevState::new().map_err(e)?) } else { None },
                qsa: None,
            });
        }
        let mut sc = vec![];
        for &(dev, _) in &self.placement.split {
            cu::set_device(dev).map_err(e)?;
            let ex = &self.layers[0];
            let stage = |x: &Experts| if x.dev.is_some() { 1 } else { x.per_expert() };
            let logits = if dev == self.head_dev { Some(self.head.rows()) } else { None };
            let st = [stage(&ex.gate_exps), stage(&ex.up_exps), stage(&ex.down_exps)];
            sc.push((
                dev,
                Scratch::new(ex.router.rows(), 8 * ex.gate_exps.rows, st, logits)?,
            ));
        }
        Ok(EngineState { layers, ple: wm_ref::State::new(&self.reference), sc, pos: 0 })
    }

    /// GatedResidual over t rows of sc.h -> sc.x (each row bit-identical to t = 1).
    fn gr_t(g: &Gr, sc: &mut Scratch, t: usize) -> R<()> {
        cu::hc_gated_residual_p(&sc.h, &g.norm, &g.down, &g.up, g.inject.as_ref(), &mut sc.hc, &mut sc.x, t, EPS, g.planes).map_err(e)
    }
    fn gr(g: &Gr, sc: &mut Scratch) -> R<()> {
        cu::hc_gated_residual_p(&sc.h, &g.norm, &g.down, &g.up, g.inject.as_ref(), &mut sc.hc, &mut sc.x, 1, EPS, g.planes).map_err(e)
    }

    fn moe(&self, l: &Layer, sc: &mut Scratch) -> R<Vec<(usize, f32)>> {
        l.router.mv(&sc.x, &mut sc.logits_r)?;
        let device_moe = l.gate_exps.dev.is_some() && l.gate_exps.ty == dequant::Q6_K && l.down_exps.ty == dequant::Q6_K;
        if device_moe {
            // routing, experts and their weighted sum on the device: no host sync
            let (k, ff) = (self.reference.n_used(), l.gate_exps.rows);
            let ne = self.reference.n_expert();
            cu::moe_route(&sc.logits_r, ne, k, &mut sc.ids, &mut sc.wts).map_err(e)?;
            let (g, u, dn) = (l.gate_exps.dev.as_ref().unwrap(), l.up_exps.dev.as_ref().unwrap(), l.down_exps.dev.as_ref().unwrap());
            cu::moe_gate_up_q6k(g, u, &sc.ids, &sc.x, &mut sc.act, ff, D, k).map_err(e)?;
            cu::moe_down_q6k(dn, &sc.ids, &sc.wts, &sc.act, &mut sc.y, ff, D, k).map_err(e)?;
            self.shared_expert(l, sc)?;
            if !self.taps {
                return Ok(vec![]);
            }
            let (ids, w) = (sc.ids.to_vec().map_err(e)?, sc.wts.to_vec().map_err(e)?);
            return Ok(ids.iter().zip(&w).map(|(&i, &w)| (i as usize, w)).collect());
        }
        let chosen = wm_ref::route(&sc.logits_r.to_vec().map_err(e)?, self.reference.n_used());
        sc.y.copy_from(&[0f32; D]).map_err(e)?;
        let ff = l.gate_exps.rows;
        for &(ei, w) in &chosen {
            let [s0, s1, s2] = &mut sc.stage;
            l.gate_exps.mv(ei, s0, &sc.x, &mut sc.g)?;
            l.up_exps.mv(ei, s1, &sc.x, &mut sc.u)?;
            cu::swiglu(&sc.g, &sc.u, &mut sc.a, ff).map_err(e)?;
            l.down_exps.mv(ei, s2, &sc.a, &mut sc.o)?;
            cu::axpy(&mut sc.y, &sc.o, w, D).map_err(e)?;
        }
        self.shared_expert(l, sc)?;
        Ok(chosen)
    }

    /// y += sigmoid(w_sg . x) * MLP_shared(x)
    fn shared_expert(&self, l: &Layer, sc: &mut Scratch) -> R<()> {
        l.sh_inp.mv(&sc.x, &mut sc.gl)?;
        sc.qx.set(&sc.x, D)?;
        let sff = l.sh_gate.rows();
        match (&l.sh_gate, &l.sh_up) {
            (DevMat::Q8Planes(gate, rows, k), DevMat::Q8Planes(up, ur, uk)) if (rows, k) == (ur, uk) => {
                gate.swiglu(up, &sc.qx.q, &sc.qx.d, &mut sc.a, *rows, *k).map_err(e)?;
            }
            _ => {
                l.sh_gate.mvq(&sc.x, &sc.qx, &mut sc.g)?;
                l.sh_up.mvq(&sc.x, &sc.qx, &mut sc.u)?;
                cu::swiglu(&sc.g, &sc.u, &mut sc.a, sff).map_err(e)?;
            }
        }
        sc.qx.set(&sc.a, sff)?;
        l.sh_down.mvq(&sc.a, &sc.qx, &mut sc.o)?;
        cu::gated_add(&mut sc.y, &sc.o, &sc.gl, D).map_err(e)
    }

    /// One token at `st.pos`.
    pub fn forward(&self, st: &mut EngineState, token: u32) -> R<Step> {
        let pos = st.pos;
        st.ple.push_token(token);
        st.ple.pos = pos;
        let emb = self.reference.embedding(token);
        let mut hv: Vec<f32> = Vec::with_capacity(H);
        for _ in 0..4 {
            hv.extend_from_slice(&emb);
        }
        // PLE row gathers depend only on the tokens: upload them before any kernel runs (no mid-token sync)
        for (li, l) in self.layers.iter().enumerate() {
            if l.ple.is_some() {
                let emb = wm_ref::ple_embedding(&self.reference, li, &st.ple).unwrap();
                cu::set_device(l.dev).map_err(e)?;
                let si = st.sc.iter().position(|(d, _)| *d == l.dev).unwrap();
                st.sc[si].1.emb.copy_from(&emb).map_err(e)?;
            }
        }
        let mut cur_dev = -1;
        let mut taps = vec![];
        let mut routing = vec![];
        for (li, l) in self.layers.iter().enumerate() {
            if l.dev != cur_dev {
                // hand the hyper-connection state to this layer's card (through the host)
                if cur_dev >= 0 {
                    let si = st.sc.iter().position(|(d, _)| *d == cur_dev).unwrap();
                    hv = st.sc[si].1.h.to_vec().map_err(e)?;
                }
                cu::set_device(l.dev).map_err(e)?;
                let si = st.sc.iter().position(|(d, _)| *d == l.dev).unwrap();
                st.sc[si].1.h.copy_from(&hv).map_err(e)?;
                cur_dev = l.dev;
            }
            let si = st.sc.iter().position(|(d, _)| *d == l.dev).unwrap();
            let sc = &mut st.sc[si].1;
            if let (Some(p), Some(ps)) = (&l.ple, st.layers[li].ple.as_mut()) {
                p.key.mv(&sc.emb, &mut sc.big)?;
                p.value.mv(&sc.emb, &mut sc.o)?;
                cu::ple(&p.w, ps, &sc.big, &sc.o, &mut sc.h, pos, EPS).map_err(e)?;
            }
            Self::gr(&l.attn_hc, sc)?;
            match (&l.mixer, &mut st.layers[li].mix) {
                (Mixer::Gdn { qkv, z, beta, alpha, w, out }, MixState::Gdn(gs)) => {
                    sc.qx.set(&sc.x, D)?;
                    qkv.mvq(&sc.x, &sc.qx, &mut sc.big)?;
                    z.mvq(&sc.x, &sc.qx, &mut sc.mid)?;
                    beta.mvq(&sc.x, &sc.qx, &mut sc.k)?;
                    alpha.mvq(&sc.x, &sc.qx, &mut sc.v)?;
                    cu::gdn_step(w, gs, &sc.big, &sc.mid, &sc.k, &sc.v, &mut sc.core, EPS).map_err(e)?;
                    sc.qx.set(&sc.core, 4096)?;
                    out.mvq(&sc.core, &sc.qx, &mut sc.o)?;
                }
                (Mixer::Attn { q, k, v, q_norm, k_norm, out }, MixState::Attn(ast)) => {
                    sc.qx.set(&sc.x, D)?;
                    q.mvq(&sc.x, &sc.qx, &mut sc.big)?;
                    k.mvq(&sc.x, &sc.qx, &mut sc.k)?;
                    v.mvq(&sc.x, &sc.qx, &mut sc.v)?;
                    cu::attn_decode(&sc.big, &sc.k, &sc.v, q_norm, k_norm, ast, &mut sc.mid, pos, self.rope_dims, self.rope_base, EPS)
                        .map_err(e)?;
                    sc.qx.set(&sc.mid, 4096)?;
                    out.mvq(&sc.mid, &sc.qx, &mut sc.o)?;
                }
                _ => unreachable!(),
            }
            cu::hc_inject(&mut sc.h, &sc.o, &sc.hc.inj).map_err(e)?;
            Self::gr(&l.ffn_hc, sc)?;
            routing.push(self.moe(l, sc)?);
            cu::hc_inject(&mut sc.h, &sc.y, &sc.hc.inj).map_err(e)?;
            if self.taps {
                cu::stream_mean(&sc.h, &mut sc.tap).map_err(e)?;
                taps.push(sc.tap.to_vec().map_err(e)?);
            }
        }
        if cur_dev != self.head_dev {
            let si = st.sc.iter().position(|(d, _)| *d == cur_dev).unwrap();
            hv = st.sc[si].1.h.to_vec().map_err(e)?;
            cu::set_device(self.head_dev).map_err(e)?;
            let hi = st.sc.iter().position(|(d, _)| *d == self.head_dev).unwrap();
            st.sc[hi].1.h.copy_from(&hv).map_err(e)?;
        }
        let hi = st.sc.iter().position(|(d, _)| *d == self.head_dev).unwrap();
        let sc = &mut st.sc[hi].1;
        Self::gr(&self.out_hc, sc)?;
        sc.qx.set(&sc.x, D)?;
        let lg = sc.logits.as_mut().unwrap();
        self.head.mvq(&sc.x, &sc.qx, lg)?;
        let logits = lg.to_vec().map_err(e)?;
        st.pos += 1;
        Ok(Step { taps, logits, routing })
    }
}

/// Either engine layout behind one interface (for the CLI): layers split over cards (M3 v1) or every layer split over
/// two cards (H2, `TpEngine`).
pub enum AnyEngine<'a> {
    Layers(Engine<'a>),
    Tp(TpEngine<'a>),
    /// NemoChonk, another model with an engine of its own
    Nemo(nemo::Nemo<'a>),
}
pub enum AnyState {
    Layers(EngineState),
    Tp(TpState),
    Nemo(nemo::State),
}
impl<'a> AnyEngine<'a> {
    /// `tp`: H2 over `devs` (exactly two); otherwise `placement` decides.
    pub fn load(files: &'a [GgufFile], placement: Placement, tp: Option<[i32; 2]>) -> R<Self> {
        Ok(match tp {
            Some(d) => AnyEngine::Tp(TpEngine::load(files, d)?),
            None => AnyEngine::Layers(Engine::load(files, placement)?),
        })
    }
    pub fn set_taps(&mut self, on: bool) {
        match self {
            AnyEngine::Layers(en) => en.taps = on,
            AnyEngine::Tp(en) => en.taps = on,
            AnyEngine::Nemo(_) => {}
        }
    }
    pub fn describe(&self) -> String {
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        match self {
            AnyEngine::Layers(en) => {
                let r: Vec<String> = en.resident.iter().map(|(d, b)| format!("GPU {d} {:.2} GiB", gib(*b))).collect();
                format!("{:?}; resident {}", en.placement, r.join(", "))
            }
            AnyEngine::Tp(en) => format!(
                "H2 split over {:?}; resident {:.2} + {:.2} GiB; settings {}",
                en.devices(),
                gib(en.resident[0]),
                gib(en.resident[1]),
                en.settings()
            ),
            AnyEngine::Nemo(en) => en.describe(),
        }
    }
    pub fn new_state(&self) -> R<AnyState> {
        Ok(match self {
            AnyEngine::Layers(en) => AnyState::Layers(en.new_state()?),
            AnyEngine::Tp(en) => AnyState::Tp(en.new_state()?),
            AnyEngine::Nemo(en) => AnyState::Nemo(en.new_state(en.cap())?),
        })
    }
    /// A3: a state holding `cap` tokens (H2; the layer-split engine holds ATTN_MAX_CTX).
    pub fn new_state_ctx(&self, cap: usize) -> R<AnyState> {
        Ok(match self {
            AnyEngine::Layers(en) if cap <= wm_cuda::ATTN_MAX_CTX => AnyState::Layers(en.new_state()?),
            AnyEngine::Layers(_) => return Err(format!("context {cap} needs --tp (the layer-split engine holds {})", wm_cuda::ATTN_MAX_CTX)),
            AnyEngine::Tp(en) => AnyState::Tp(en.new_state_ctx(cap)?),
            AnyEngine::Nemo(en) => AnyState::Nemo(en.new_state(cap)?),
        })
    }
    /// SC-1: a state with explicit options (H2 only).
    pub fn new_state_opts(&self, cap: usize, opts: StateOpts) -> R<AnyState> {
        match self {
            AnyEngine::Tp(en) => Ok(AnyState::Tp(en.new_state_opts(cap, opts)?)),
            AnyEngine::Nemo(en) => Ok(AnyState::Nemo(en.new_state(cap)?)),
            _ => Err("no background sessions with this engine".into()),
        }
    }
    /// NemoChonk: a hint that the state will hold `tokens` tokens, so that its memory grows once (UR5K-13). Others: their memory is set when they are made.
    pub fn fit(&self, st: &mut AnyState, tokens: usize) -> R<()> {
        match (self, st) {
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => en.fit(s, tokens),
            _ => Ok(()),
        }
    }
    /// NemoChonk: the empty state `st` takes over what `from` read up to its checkpoint `ck`, on the cards (UR5K-14). False: this engine cannot.
    pub fn seed(&self, st: &mut AnyState, from: &mut AnyState, ck: &TpCheckpoint) -> R<bool> {
        match (self, st, from) {
            (AnyEngine::Nemo(en), AnyState::Nemo(s), AnyState::Nemo(f)) => en.seed(s, f, ck).map(|_| true),
            _ => Ok(false),
        }
    }
    /// Memory a foreground state keeps only to begin its next prompt sooner goes back (AQ9). False: there was none.
    pub fn shed(&self, st: &mut AnyState) -> bool {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.shed(s),
            _ => false,
        }
    }
    /// SC-1: give back what the state rebuilds on demand (H2; a no-op otherwise).
    pub fn trim(&self, st: &mut AnyState) {
        if let (AnyEngine::Tp(en), AnyState::Tp(s)) = (self, st) {
            en.trim(s);
        }
    }
    /// SC-1: a background session becomes the foreground (paged KV promoted when it fits). Returns whether it was.
    pub fn adopt(&self, st: &mut AnyState) -> R<bool> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.adopt(s),
            _ => Ok(false),
        }
    }
    /// SC144-7: bytes per card that KV promotion and growth leave free (H2; a no-op otherwise).
    pub fn set_reserve(&self, bytes: usize) {
        if let AnyEngine::Tp(en) = self {
            en.set_reserve(bytes);
        }
    }
    /// SC144-9: set a state aside, keeping its history (H2). False: it cannot be (nothing changed).
    pub fn park(&self, st: &mut AnyState) -> R<bool> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.park(s),
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => en.park(s),
            _ => Ok(false),
        }
    }
    /// SC144-7: a promoted (resident) KV goes back to paged KV (H2). Returns whether it did.
    pub fn demote(&self, st: &mut AnyState) -> R<bool> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.demote(s),
            _ => Ok(false),
        }
    }
    /// SC-1: free device memory per card (H2), bytes.
    pub fn free_mem(&self) -> R<Vec<usize>> {
        match self {
            AnyEngine::Tp(en) => Ok(en.free_mem()?.to_vec()),
            AnyEngine::Nemo(en) => Ok(vec![en.room()?; 2]),
            _ => Ok(vec![]),
        }
    }
    /// SC-1: wait for the devices (between sessions).
    pub fn sync(&self) -> R<()> {
        match self {
            AnyEngine::Tp(en) => en.sync(),
            AnyEngine::Layers(_) => wm_cuda::synchronize().map_err(|e| e.to_string()),
            AnyEngine::Nemo(_) => Ok(()), // every call waits for its own work
        }
    }
    /// Host enqueue time of the last forward (µs), when the engine records it (H2).
    pub fn enqueue_us(st: &AnyState) -> Option<f64> {
        match st {
            AnyState::Tp(s) => Some(s.enqueue_us),
            _ => None,
        }
    }
    pub fn forward(&self, st: &mut AnyState, token: u32) -> R<Step> {
        match (self, st) {
            (AnyEngine::Layers(en), AnyState::Layers(s)) => en.forward(s, token),
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.forward(s, token),
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => {
                let row = en.step(s, &[token], 0, nemo::Want::All, None)?.2.remove(0);
                s.keep(1);
                let TopRow::Full(logits) = row else { unreachable!() };
                Ok(Step { logits, ..Default::default() })
            }
            _ => Err("engine / state mismatch".into()),
        }
    }
    /// Advance the state by one token without computing its logits where the engine supports it (H2, E047);
    /// the layer-split engine computes and drops them.
    /// One token, returning the greedy next token chosen on the device (H2 with `WM_GPU_ARGMAX=1`, E050);
    /// otherwise the logits are downloaded and scanned on the host.
    pub fn forward_greedy(&self, st: &mut AnyState, token: u32) -> R<u32> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) if en.gpu_argmax => en.forward_greedy(s, token),
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => {
                let t = en.step(s, &[token], 0, nemo::Want::Best, None)?.1[0];
                s.keep(1);
                Ok(t)
            }
            (en, st) => Ok(wm_core::oracle::argmax(&en.forward(st, token)?.logits) as u32),
        }
    }
    /// Verify window (H2 only, E056): each row's full logits.
    pub fn forward_window(&self, st: &mut AnyState, tokens: &[u32]) -> R<Vec<Vec<f32>>> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.forward_window(s, tokens),
            _ => Err("verify windows need --tp".into()),
        }
    }
    /// Verify window left pending (H2 only): each row's full logits; follow with `window_accept`.
    pub fn forward_window_pending(&self, st: &mut AnyState, tokens: &[u32]) -> R<Vec<Vec<f32>>> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.forward_window_pending(s, tokens),
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => Ok(en.step(s, tokens, 0, nemo::Want::All, None)?.2.into_iter().map(|r| if let TopRow::Full(l) = r { l } else { unreachable!() }).collect()),
            _ => Err("verify windows need --tp".into()),
        }
    }
    /// RC2-G2: `forward` returning the next token's top-k (k <= 128) instead of the logits (H2 only).
    pub fn forward_topk(&self, st: &mut AnyState, token: u32, k: usize) -> R<TopRow> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.forward_topk(s, token, k),
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => {
                let r = en.step(s, &[token], 0, nemo::Want::Top(k, 0.0), None)?.2.remove(0);
                s.keep(1);
                Ok(r)
            }
            _ => Err("device top-k needs --tp".into()),
        }
    }
    /// RC2-G2: row `r` of the last head's full logits (the pending window's when `win`).
    pub fn logits_row(&self, st: &mut AnyState, win: bool, r: usize) -> R<Vec<f32>> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.logits_row(s, win, r),
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => en.logits_row(s, r),
            _ => Err("device top-k needs --tp".into()),
        }
    }
    /// RC2-G2: `forward_window_pending` returning each row's top-k instead of its logits.
    /// `within`: see `nemo::Ask`; the other engine gives all `k` exactly.
    pub fn forward_window_topk(&self, st: &mut AnyState, tokens: &[u32], k: usize, within: f32) -> R<Vec<TopRow>> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.forward_window_topk(s, tokens, k),
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => Ok(en.step(s, tokens, 0, nemo::Want::Top(k, within), None)?.2),
            _ => Err("verify windows need --tp".into()),
        }
    }
    /// Keep the first `keep` rows of the pending window (E057 rollback).
    pub fn window_accept(&self, st: &mut AnyState, keep: usize) -> R<()> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.window_accept(s, keep),
            (AnyEngine::Nemo(_), AnyState::Nemo(s)) => {
                s.keep(keep);
                Ok(())
            }
            _ => Err("verify windows need --tp".into()),
        }
    }
    /// Verify window left pending (H2 only): each row's greedy next token; follow with `window_accept`.
    pub fn forward_window_greedy(&self, st: &mut AnyState, tokens: &[u32]) -> R<Vec<u32>> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.forward_window_greedy(s, tokens),
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => Ok(en.step(s, tokens, 0, nemo::Want::Best, None)?.1),
            _ => Err("verify windows need --tp".into()),
        }
    }
    /// The model on the host, where the engine keeps one.
    pub fn reference(&self) -> Option<&wm_ref::Model<'_>> {
        match self {
            AnyEngine::Layers(en) => Some(&en.reference),
            AnyEngine::Tp(en) => Some(&en.reference),
            AnyEngine::Nemo(_) => None,
        }
    }
    /// For drafts copied from `text` (NM49), where windows of many rows are cheap enough for them: NemoChonk, and Qwen4 on Turing (AQ3; elsewhere with WM_COPY=1). WM_COPY=0: none.
    /// `want`: the request's own wish instead of the switch.
    pub fn copier(&self, text: &[u32], want: Option<bool>) -> Option<copy::Copier> {
        let on = want.or(std::env::var("WM_COPY").ok().map(|v| v != "0"));
        let cost = match self {
            AnyEngine::Nemo(_) if on != Some(false) => nemo::COST,
            AnyEngine::Tp(en) if en.has_mtp() && on.unwrap_or(cu::compute_capability() >= 70) => tp::COPY_COST,
            _ => return None,
        };
        Some(copy::Copier::new(text, cost))
    }
    /// Window sizes for copied drafts, the smallest first.
    pub fn copy_rows(&self) -> &'static [usize] {
        if matches!(self, AnyEngine::Nemo(_)) { &nemo::COPY_ROWS } else { &tp::COPY_ROWS }
    }
    /// AQ3: the drafter between windows follows what was kept without drafting (`TpEngine::mtp_follow`).
    pub fn mtp_follow(&self, st: &mut AnyState, toks: &[u32], keep: usize, next: u32) -> R<()> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.mtp_follow(s, toks, keep, next),
            _ => Err("the MTP drafter needs --tp".into()),
        }
    }
    /// NemoChonk drafts inside its windows, not between them: `window_drafting`.
    pub fn drafts_inside(&self) -> bool {
        matches!(self, AnyEngine::Nemo(en) if en.has_drafter())
    }
    /// A window of `cur` and up to `drafts` tokens the engine drafts behind it, or `by` for it, left pending: its tokens, each row's best token or what `want` says.
    pub fn window_drafting(&self, st: &mut AnyState, cur: u32, drafts: usize, want: nemo::Want, by: Option<nemo::Choose>) -> R<(Vec<u32>, Vec<u32>, Vec<TopRow>)> {
        match (self, st) {
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => en.step(s, &[cur], drafts, want, by),
            _ => Err("this engine drafts between windows".into()),
        }
    }
    /// NM126: a window of two conversations at once, of at most `nemo::JOINT` rows, left pending for both.
    pub fn windows_drafting(&self, a: nemo::Wish<'_, '_, AnyState>, b: nemo::Wish<'_, '_, AnyState>) -> R<[nemo::Told; 2]> {
        match (self, a.st, b.st) {
            (AnyEngine::Nemo(en), AnyState::Nemo(x), AnyState::Nemo(y)) => {
                en.steps(nemo::Wish { st: x, given: a.given, drafts: a.drafts, want: a.want, by: a.by }, nemo::Wish { st: y, given: b.given, drafts: b.drafts, want: b.want, by: b.by })
            }
            _ => Err("this engine takes one conversation a window".into()),
        }
    }
    /// AQ4: whether these two Qwen4 conversations may share windows of given tokens (`window_two`).
    pub fn can_join(&self, a: &AnyState, b: &AnyState) -> bool {
        matches!((self, a, b), (AnyEngine::Tp(en), AnyState::Tp(x), AnyState::Tp(y)) if en.can_join(x, y))
    }
    /// One window for two conversations, at most 8 rows together, left pending in both. `ka`, `kb`: how many logits of each row are wanted (0: its likeliest token).
    pub fn window_two(&self, a: &mut AnyState, ta: &[u32], ka: usize, b: &mut AnyState, tb: &[u32], kb: usize) -> R<[(Vec<u32>, Vec<TopRow>); 2]> {
        match (self, a, b) {
            (AnyEngine::Tp(en), AnyState::Tp(a), AnyState::Tp(b)) => {
                en.window_two(tp::joint::Part { st: a, tokens: ta, greedy: ka == 0 }, tp::joint::Part { st: b, tokens: tb, greedy: kb == 0 })?;
                Ok([en.window_two_rows(a, ta.len(), ka)?, en.window_two_rows(b, tb.len(), kb)?])
            }
            _ => Err("this engine takes one conversation a window".into()),
        }
    }
    /// E078: whether the engine has the MTP drafter (`WM_MTP`, H2 only).
    pub fn has_mtp(&self) -> bool {
        matches!(self, AnyEngine::Tp(en) if en.has_mtp())
    }
    /// Whether this state holds the drafter's cache (drafts can be asked for it).
    pub fn state_has_mtp(&self, st: &AnyState) -> bool {
        matches!((self, st), (AnyEngine::Tp(en), AnyState::Tp(s)) if en.has_mtp() && en.state_has_mtp(s))
    }
    /// G0: timing of the last `mtp_drafts` call (see `TpEngine::mtp_last_times`).
    pub fn mtp_last_times(&self) -> [f64; 4] {
        match self {
            AnyEngine::Tp(en) => en.mtp_last_times(),
            _ => [0.0; 4],
        }
    }
    /// E078: MTP drafts for the next window (see `TpEngine::mtp_drafts`).
    pub fn mtp_drafts(&self, st: &mut AnyState, toks: &[u32], keep: usize, next: u32, depth: usize, min_p: f32) -> R<Vec<(u32, f32)>> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.mtp_drafts(s, toks, keep, next, depth, min_p),
            _ => Err("the MTP drafter needs --tp".into()),
        }
    }
    /// T035: drafts chosen by `f` from the drafter's k largest logits.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_drafts_by(&self, st: &mut AnyState, toks: &[u32], keep: usize, next: u32, depth: usize, min_p: f32, pick: Option<(usize, tp::Pick)>) -> R<Vec<(u32, f32)>> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.mtp_drafts_by(s, toks, keep, next, depth, min_p, pick),
            _ => Err("the MTP drafter needs --tp".into()),
        }
    }
    /// Feed `tokens` without logits. H2 uses A4 chunks when supported, or the E066
    /// windows of up to `WM_PREFILL_T` (default 8) rows, bitwise equal to per-token advances.
    /// `next`: the token after `tokens` (the MTP drafter, E078, fills its cache from every prefill row).
    /// C8c: `prefill` reporting progress: `cb(rows fed so far)` between chunks, `false` stops early. Returns the
    /// rows fed (all of `tokens` unless stopped).
    /// Q6F-I1: prompt-end checkpoint (H2 only; None for the layer-split engine).
    pub fn checkpoint(&self, st: &mut AnyState) -> R<Option<TpCheckpoint>> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.checkpoint(s).map(Some),
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => en.checkpoint(s).map(Some),
            _ => Ok(None),
        }
    }
    /// T029: empty the state in place (false: build a new one).
    pub fn reset(&self, st: &mut AnyState) -> R<bool> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.reset(s),
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => en.reset(s).map(|_| true),
            _ => Ok(false),
        }
    }
    /// SC: see `TpEngine::mem_log`
    pub fn mem_log(&self, label: &str) {
        if let AnyEngine::Tp(en) = self {
            en.mem_log(label);
        }
    }
    /// T028: whether (and in windows of how many rows) a short piece of prompt can go through decode's windows.
    pub fn short_window(&self, st: &AnyState) -> Option<usize> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.short_window(s),
            (AnyEngine::Nemo(_), AnyState::Nemo(_)) => Some(nemo::WIN),
            _ => None,
        }
    }
    /// SC144-8: whether `restore` accepts this checkpoint for this state (same buffer layout).
    pub fn checkpoint_fits(&self, st: &mut AnyState, ck: &TpCheckpoint) -> bool {
        match (self, st) {
            (AnyEngine::Tp(_), AnyState::Tp(s)) => TpEngine::checkpoint_fits(s, ck),
            (AnyEngine::Nemo(_), AnyState::Nemo(s)) => nemo::Nemo::checkpoint_fits(s, ck),
            _ => false,
        }
    }
    /// Q6F-I1: rewind to a checkpoint taken from this state.
    pub fn restore(&self, st: &mut AnyState, ck: &TpCheckpoint) -> R<()> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.restore(s, ck),
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => en.restore(s, ck),
            _ => Err("checkpoints need the H2 engine".into()),
        }
    }
    /// V1: whether this engine can take pictures (the H2 engine with chunked prefill: the prompt rows are staged on
    /// the host, where picture rows replace token embeddings)
    pub fn images_ok(&self) -> bool {
        matches!(self, AnyEngine::Tp(en) if en.chunked_prefill_on())
    }
    /// V1: picture rows for the next prompt pass (None: text only)
    pub fn set_images(&self, st: &mut AnyState, img: Option<ImgRows>) -> R<()> {
        match st {
            AnyState::Tp(s) => {
                s.img = img.map(std::sync::Arc::new);
                Ok(())
            }
            _ if img.is_none() => Ok(()),
            _ => Err("pictures need the H2 engine".into()),
        }
    }
    /// V1: the M-RoPE (t, h, w) table of cells 0.. (None: the identity, text)
    pub fn set_mrope(&self, st: &mut AnyState, tab: Option<&[i32]>) -> R<()> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.set_mrope(s, tab),
            _ if tab.is_none() => Ok(()),
            _ => Err("pictures need the H2 engine".into()),
        }
    }
    pub fn prefill_progress(&self, st: &mut AnyState, tokens: &[u32], next: u32, cb: &mut dyn FnMut(usize) -> bool) -> R<usize> {
        match (self, &mut *st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) if en.chunked_prefill_on() => en.prefill_chunks_cb(s, tokens, next, cb),
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => en.feed(s, tokens, cb),
            _ => self.prefill(st, tokens, next).map(|_| tokens.len()),
        }
    }
    /// `prefill` that may be given up: NemoChonk asks `stop` after every block of a long piece, the others read all of `tokens`. Returns the tokens read.
    pub fn prefill_until(&self, st: &mut AnyState, tokens: &[u32], next: u32, stop: &mut dyn FnMut() -> bool) -> R<usize> {
        match (self, &mut *st) {
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => en.feed_asking(s, tokens, &mut |_, _| !stop()),
            _ => self.prefill(st, tokens, next).map(|_| tokens.len()),
        }
    }
    /// NemoChonk (NM127): the next piece of `tokens`, at most `most`, until `stop` says so after a block. Returns the tokens read; 0: the piece waits in the conversation, the same call goes on.
    /// `None`: another engine.
    /// AQ8: Qwen4 on two cards too, `next` being the token behind `tokens`.
    pub fn prefill_part(&self, st: &mut AnyState, tokens: &[u32], next: u32, most: usize, stop: &mut dyn FnMut() -> bool) -> R<Option<usize>> {
        match (self, st) {
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => en.feed_part(s, tokens, most, stop).map(Some),
            (AnyEngine::Tp(en), AnyState::Tp(s)) if self.reads_parts() => en.prefill_part(s, tokens, next, most, stop).map(Some),
            _ => Ok(None),
        }
    }
    /// The piece that waits there: its tokens, how many of them the blocks done stand for.
    pub fn reading(&self, st: &AnyState) -> Option<(usize, usize)> {
        match st {
            AnyState::Nemo(s) => s.reading().map(|(n, b)| (n, n * b / nemo::BLOCKS)),
            AnyState::Tp(s) => s.reading(),
            _ => None,
        }
    }
    /// Whether a prompt can be read in pieces that wait for others (`WM_PF_PARTS=0`: Qwen4 as before AQ8; not tried on Pascal, off there).
    pub fn reads_parts(&self) -> bool {
        match self {
            AnyEngine::Nemo(_) => true,
            AnyEngine::Tp(en) => cu::turing("WM_PF_PARTS") && en.parts_on(),
            _ => false,
        }
    }
    /// The longest prompt piece that windows read faster than a prompt pass.
    pub fn short_rows(&self) -> usize {
        match self {
            AnyEngine::Tp(en) => en.short_rows(),
            _ => 40,
        }
    }
    /// The piece that waits there has not begun: the host still gathers its rows.
    pub fn staging(&self, st: &AnyState) -> bool {
        matches!(st, AnyState::Tp(s) if s.staging())
    }
    /// Drops such a piece.
    pub fn settle(&self, st: &mut AnyState) -> R<()> {
        match (self, st) {
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => en.settle(s),
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.settle(s),
            _ => Ok(()),
        }
    }
    /// The piece that the last `prefill_until` or `prefill_progress` gave up, once: its tokens, the blocks it had come through. NemoChonk only.
    pub fn given_up(&self, st: &mut AnyState) -> Option<(usize, usize)> {
        match st {
            AnyState::Nemo(s) => s.given_up.take(),
            _ => None,
        }
    }
    pub fn prefill(&self, st: &mut AnyState, tokens: &[u32], next: u32) -> R<()> {
        match (self, st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) if en.chunked_prefill_on() => en.prefill_chunks(s, tokens, next),
            (AnyEngine::Tp(en), AnyState::Tp(s)) => {
                // E067: window rows for prefill (1..=8; default 8)
                let w = std::env::var("WM_PREFILL_T").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize).clamp(1, 8);
                let mut off = 0;
                for c in tokens.chunks(w) {
                    en.prefill_window(s, c)?;
                    off += c.len();
                    if en.has_mtp() && en.state_has_mtp(s) {
                        en.mtp_prefill_rows(s, c, tokens.get(off).copied().unwrap_or(next))?;
                    }
                }
                Ok(())
            }
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => en.feed(s, tokens, &mut |_| true).map(|_| ()),
            (en, st) => {
                for &t in tokens {
                    en.advance(st, t)?;
                }
                Ok(())
            }
        }
    }
    /// Live text (speech) of a few tokens: windows of up to 8 rows on decode's kernels and buffers. `prefill` in chunks costs 0.1-0.2 s per call
    /// before the first row (scratch, KV stage, release), whatever the length.
    pub fn feed(&self, st: &mut AnyState, tokens: &[u32], next: u32) -> R<()> {
        self.feed_rows(st, tokens, next, 8)
    }
    /// `feed` in windows of up to `w` rows (1..=8).
    pub fn feed_rows(&self, st: &mut AnyState, tokens: &[u32], next: u32, w: usize) -> R<()> {
        match (self, &mut *st) {
            (AnyEngine::Tp(en), AnyState::Tp(s)) => {
                let mut off = 0;
                for c in tokens.chunks(w.clamp(1, 8)) {
                    en.prefill_window(s, c)?;
                    off += c.len();
                    if en.has_mtp() && en.state_has_mtp(s) {
                        en.mtp_prefill_rows(s, c, tokens.get(off).copied().unwrap_or(next))?;
                    }
                }
                Ok(())
            }
            _ => self.prefill(st, tokens, next),
        }
    }
    pub fn advance(&self, st: &mut AnyState, token: u32) -> R<()> {
        match (self, st) {
            (AnyEngine::Layers(en), AnyState::Layers(s)) => en.forward(s, token).map(|_| ()),
            (AnyEngine::Tp(en), AnyState::Tp(s)) => en.forward_opt(s, token, false).map(|_| ()),
            (AnyEngine::Nemo(en), AnyState::Nemo(s)) => en.feed(s, &[token], &mut |_| true).map(|_| ()),
            _ => Err("engine / state mismatch".into()),
        }
    }
}
