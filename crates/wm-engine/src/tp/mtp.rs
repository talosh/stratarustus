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
    pub(super) fc_emb: DevMat,
    pub(super) fc_hidden: DevMat,
    pub(super) w_en: DeviceBuffer<f32>,
    pub(super) w_hn: DeviceBuffer<f32>,
    pub(super) attn_gr: Gr,
    pub(super) mlp_gr: Gr,
    pub(super) mix_gr: Gr,
    /// q (16 x (q 256 | gate 256)) | k (2 x 256) | v (2 x 256) rows in one matrix (E079)
    pub(super) qkv: DevMat,
    pub(super) o: DevMat,
    pub(super) q_norm: DeviceBuffer<f32>,
    pub(super) k_norm: DeviceBuffer<f32>,
    pub(super) router: DevMat,
    pub(super) sh_inp: DevMat,
    pub(super) sh_gate: DevMat,
    pub(super) sh_up: DevMat,
    pub(super) sh_down: DevMat,
    pub(super) experts: DeviceBuffer<u8>,
    pub(super) blob: usize,
    /// E102 (default; `WM_MTP_EXPERTS=q8` keeps Q8_0): the routed experts requantised to padded Q6_K in the trunk's layout
    /// (gate / up [n_exp][ff][2048], down [n_exp][2048][ff]); `experts` is then empty
    pub(super) q6: Option<[DeviceBuffer<u8>; 3]>,
    /// V9 (`WM_MTP_SPLIT`, default on with two cards): the routed experts split by ff halves like the trunk's: `q6` holds
    /// card 0's half, this card 1's (device, gate, up, down); each drafter pass sends its MoE input rows to card 1
    pub(super) split: Option<(i32, [DeviceBuffer<u8>; 3])>,
    /// SC144-5 (`WM_MTP_SPLIT1_SHARED=0`: one per state): card 1's V9 scratch, shared by every state. States never run
    /// drafter passes at the same time (a background slice waits for the foreground's work first), so one is enough:
    /// ~44 MiB on card 1 per extra session.
    pub(super) s1: Option<std::sync::Mutex<Split1>>,
    pub(super) ff: usize,
    pub(super) n_exp: usize,
    pub(super) n_used: usize,
    pub(super) head: DevMat,
    /// V5: the first `n` draft ids read card 0's trunk head rows `idx` (planes) instead of a copy; `head` then holds
    /// only the remaining rows (ids past card 0's vocab share). `WM_MTP_HEAD_SHARE=0` keeps the full copy.
    pub(super) head_share: Option<(DeviceBuffer<i32>, usize)>,
    /// RC2-G13 (`WM_MTP_HEAD_SPLIT` = card 1's share of the shared rows, default 0.45; 0: off): card 1 holds a copy
    /// of the shared draft rows dvocab[n_b .. n_share] and computes their logits beside card 0's (device, rows, n_b)
    pub(super) head_b: Option<(i32, DevMat, usize)>,
    pub(super) dvocab: Vec<u32>,
    pub bytes: usize,
}

/// T031: the next window's host rows, gathered while the drafter runs. `WM_PRE_ROWS` forces it off (0) or on; unset: on from sm_75 (never
/// measured beside a P5000).
pub(super) fn pre_rows_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WM_PRE_ROWS").map_or_else(|_| cu::compute_capability() >= 75, |v| v != "0"))
}
/// One window row of token `tok` at position `pos` (history in `ple`, which ends with `tok`): embedding, then the PLE row.
pub(super) fn host_row(m: &wm_ref::Model, ple: &mut wm_ref::State, pos: usize, tok: u32, em: &mut [f32], pr: &mut [f32]) {
    ple.pos = pos;
    em.copy_from_slice(&m.embedding(tok));
    match (0..m.n_layers()).find_map(|li| wm_ref::ple_embedding(m, li, ple)) {
        Some(v) => {
            pr[..v.len()].copy_from_slice(&v);
            pr[v.len()..].fill(0.0);
        }
        None => pr.fill(0.0),
    }
}
#[derive(Default)]
pub(crate) struct PreRows {
    /// The history the rows follow (its length and last `TAIL` tokens: a row depends on its n-gram only), and their tokens.
    base: usize,
    tail: Vec<i64>,
    toks: Vec<u32>,
    /// [rows][2][D]: embedding, PLE row
    v: Vec<f32>,
}
impl PreRows {
    const TAIL: usize = 16;
    fn tail(h: &[i64]) -> &[i64] {
        &h[h.len().saturating_sub(Self::TAIL)..]
    }
    /// Forget the rows (a new window starts after the next accepted token).
    pub(super) fn clear(&mut self) {
        self.toks.clear();
        self.v.clear();
    }
    /// Add the row of `tok`, which follows the rows so far; `ple` and its position are left as they were.
    fn add(&mut self, m: &wm_ref::Model, ple: &mut wm_ref::State, spos: usize, tok: u32) {
        let (n, p) = (ple.n_tokens(), ple.pos);
        if self.toks.is_empty() {
            self.base = n;
            self.tail = Self::tail(ple.tokens()).to_vec();
        }
        if self.base != n || self.toks.len() >= ROWS || m.ple_ngram() > Self::TAIL {
            return;
        }
        self.toks.iter().for_each(|&t| ple.push_token(t));
        ple.push_token(tok);
        let j = self.toks.len();
        self.v.resize((j + 1) * 2 * D, 0.0);
        let (em, pr) = self.v[j * 2 * D..].split_at_mut(D);
        host_row(m, ple, spos + j, tok, em, pr);
        self.toks.push(tok);
        ple.truncate_tokens(n);
        ple.pos = p;
    }
    pub(super) fn fits(&self, history: &[i64]) -> bool {
        self.base == history.len() && !self.toks.is_empty() && self.tail == Self::tail(history)
    }
    /// Row j of a window of `tokens`, once `fits` holds for the history before it.
    pub(super) fn get(&self, tokens: &[u32], j: usize) -> Option<(&[f32], &[f32])> {
        (j < self.toks.len() && self.toks[..=j] == tokens[..=j]).then(|| self.v[j * 2 * D..(j + 1) * 2 * D].split_at(D))
    }
}
pub(crate) struct MtpState {
    pub(super) pre: PreRows,
    pub(super) sc: Scratch,
    pub(super) kv: cu::AttnDevState,
    pub(super) hin: DeviceBuffer<f32>,
    pub(super) hn: DeviceBuffer<f32>,
    pub(super) h2: DeviceBuffer<f32>,
    pub(super) en: DeviceBuffer<f32>,
    pub(super) e2: DeviceBuffer<f32>,
    pub(super) qkv: DeviceBuffer<f32>,
    pub(super) qx8: Qx,
    /// the row of `sc.h` holding the last step's residual (chained drafts start from it)
    pub(super) last: usize,
    /// E087: double-buffered pinned staging of the pass inputs (embeddings, positions) with "copies done" events
    pub(super) stage: [(cu::PinnedHost<f32>, cu::PinnedHost<i32>, cu::Event, bool); 2],
    pub(super) next_stage: usize,
    /// E087: prompt passes on card 0's side stream: inputs ready (main) / pass done (side)
    /// V9: card 1's half of the routed experts
    pub(super) s1: Option<Split1>,
    pub(super) ev_ready: cu::Event,
    pub(super) ev_done: cu::Event,
    pub(super) side_pending: bool,
    /// C5: ring-list scratch for drafter rows past 2048 (16 q heads)
    pub(super) qs: Option<cu::QsaScratch>,
    /// RC2-G13: card 1's draft-head part
    pub(super) hs: Option<HeadSplit1>,
    /// RC2-G14: the head's [max, index bits, isnan, top prob | sum] read back through pinned memory
    pub(super) am_h: cu::PinnedHost<f32>,
    /// T005: captured passes, one per (rows, ring lists used, head); every buffer they touch lives in this state or in
    /// the drafter's weights, so they stay valid as long as the state does (the trunk's KV growth does not matter)
    pub(super) graphs: Vec<((usize, bool, bool, usize), cu::Graph)>,
    /// T035: the draft head's top-k over card 0's rows (created at the first sampled request), and the last merged list
    pub(super) tk: Option<HeadTopk>,
    pub(super) top: Vec<(f32, u32)>,
}

/// T035: one card's part of the draft head reduced to its k largest logits, read back through pinned memory.
pub(super) struct HeadTopk {
    val: DeviceBuffer<f32>,
    idx: DeviceBuffer<i32>,
    flag: DeviceBuffer<i32>,
    ws: DeviceBuffer<i32>,
    hv: cu::PinnedHost<f32>,
    hi: cu::PinnedHost<i32>,
}
const HK: usize = 64;
impl HeadTopk {
    /// On the current device.
    fn new() -> R<Self> {
        Ok(HeadTopk {
            val: DeviceBuffer::new(HK).map_err(e)?,
            idx: DeviceBuffer::new(HK).map_err(e)?,
            flag: DeviceBuffer::new(1).map_err(e)?,
            ws: DeviceBuffer::from_slice(&vec![0i32; cu::topk_ws_len(1)]).map_err(e)?, // zeros: `topk_sum`
            hv: cu::PinnedHost::new(HK).map_err(e)?,
            hi: cu::PinnedHost::new(HK).map_err(e)?,
        })
    }
    /// Enqueue the selection and its copies on the current stream.
    fn run(&mut self, lg: &DeviceBuffer<f32>, n: usize, k: usize) -> R<()> {
        cu::topk_rows(lg, n, k, 1, &mut self.val, &mut self.idx, &mut self.flag, &mut self.ws).map_err(e)?;
        cu::copy_d2h_async(&self.hv, 0, &self.val, k).map_err(e)?;
        cu::copy_d2h_async(&self.hi, 0, &self.idx, k).map_err(e)
    }
}

/// T035: chooses a draft from the drafter's top-k logits (largest first, real token ids) and its top probability over the whole draft
/// vocabulary. T110: `None`: not worth a window row, drafting ends without it; the flag: whether another pass may follow.
pub type Pick<'p> = &'p mut dyn FnMut(&[(f32, u32)], f32) -> (Option<u32>, bool);

/// T125: a drafter pass is CPU time first, about 5 us for each of 60 launches and copies. Projections quantise their own input and the shared expert takes two launches
/// (both as in the windows), three copies to card 1 are one, the attention's dense kernels run only where rows need them, and the draft's top-k, maximum and sum come
/// from three launches that write to host memory. `WM_MTP_FUSE=0` reverts.
fn fuse() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| cu::turing("WM_MTP_FUSE"))
}
/// y [t][rows] = m x, x quantised on the way.
fn project(m: &DevMat, x: &DeviceBuffer<f32>, xq: &mut Qx, y: &mut DeviceBuffer<f32>, t: usize) -> R<()> {
    if fuse() {
        return m.mvx_t(x, xq, y, t);
    }
    xq.set(x, t * m.k())?;
    m.mvq_t(x, xq, y, t)
}
/// The drafter's shared expert: s.o [t][D] and its gate logits s.gl [t] from s.x; `codes`: s.qx holds the codes of s.x.
fn shared_expert(m: &Mtp, s: &mut Scratch, t: usize, codes: bool) -> R<()> {
    m.sh_inp.mvq_t(&s.x, &s.qx, &mut s.gl, t)?;
    let one = match (&m.sh_gate, &m.sh_up) {
        (DevMat::Q8Planes(g, rows, k), DevMat::Q8Planes(u, ..)) if fuse() => u.matvec_x(Some(g), &s.x, &mut s.a, *rows, *k, t).map_err(e)?,
        _ => false,
    };
    if !one {
        if !codes {
            s.qx.set(&s.x, t * D)?;
        }
        m.sh_gate.mvq_t(&s.x, &s.qx, &mut s.g, t)?;
        m.sh_up.mvq_t(&s.x, &s.qx, &mut s.u, t)?;
        cu::swiglu(&s.g, &s.u, &mut s.a, t * m.sh_gate.rows()).map_err(e)?;
    }
    project(&m.sh_down, &s.a, &mut s.qx, &mut s.o, t)
}

/// T005 / T107 (`WM_MTP_GRAPH=1`, opt-in): drafter passes replayed as CUDA graphs when the trunk's windows are.
fn mtp_graph_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WM_MTP_GRAPH").as_deref() == Ok("1"))
}

/// T107: with `WM_MTP_GRAPH=1`, sampled passes too (their top-k runs inside the graph; `WM_MTP_GRAPH_TOPK=0`: only greedy ones, as T005).
fn mtp_graph_topk() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WM_MTP_GRAPH_TOPK").as_deref() != Ok("0"))
}

/// T108: the drafter's hand-overs to card 1 and back are written straight into the other card's memory (`cu::mtp_peer_wanted`, NVLink only).
pub(super) fn mtp_peer(d0: i32, d1: i32) -> R<bool> {
    Ok(cu::mtp_peer_wanted() && cu::peer_link([d0, d1]).map_err(e)?)
}

/// C5: the drafter's KV is a ring of RING slots (`WM_MTP_RING=0`: the old 2048-position cache, no drafts past it).
/// A row at position P attends the last n_sel(P + 1) <= 2051 positions (the trunk's attention budget); RING leaves
/// room for the up to 64 rows one prompt batch writes before reading (2051 + 64 <= 2128).
pub(super) const RING: usize = 2128;
static TIMES: std::sync::Mutex<[f64; 4]> = std::sync::Mutex::new([0.0; 4]);

/// G1: cache-only catch-up rows (default; `WM_MTP_KVONLY=0` reverts; read once).
pub(super) fn kv_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WM_MTP_KVONLY").as_deref() != Ok("0"))
}

pub(super) fn ring_on() -> bool {
    std::env::var("WM_MTP_RING").as_deref() != Ok("0")
}
/// Prompt rows below `end - MTP_WIN` can never enter a later drafter row's window: their drafter pass is skipped.
pub(super) const MTP_WIN: usize = 2052;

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
    /// `share`: card 0's trunk head rows when they are Q8 planes (V5).
    pub(crate) fn load(files: &[GgufFile], dir: &str, dev: i32, reference: &wm_ref::Model, share: Option<usize>, dev1: Option<i32>) -> R<Self> {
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
        let raw = if std::env::var("WM_MTP_EXPERTS").as_deref() != Ok("q8") && ff % 256 == 0 { Some(requant_q6(eb, blob, n_exp, ff)) } else { None };
        let dev1 = dev1.filter(|_| ff == 512 && std::env::var("WM_MTP_SPLIT").as_deref() != Ok("0"));
        let up = |v: &[u8]| DeviceBuffer::from_slice(&cu::q6k_split8(v)).map_err(e);
        let (q6, split) = match (&raw, dev1) {
            (Some(all), Some(d1)) => {
                // V9: card c gets ff rows [256 c, 256 c + 256) of gate / up per expert, Q6_K block c of every down row
                let rg = (D / 256) * 210;
                let half = |c: usize| -> [Vec<u8>; 3] {
                    let mut g = Vec::with_capacity(all[0].len() / 2);
                    let mut u = Vec::with_capacity(all[1].len() / 2);
                    for ex in 0..n_exp {
                        let r0 = (ex * ff + c * ff / 2) * rg;
                        g.extend_from_slice(&all[0][r0..r0 + ff / 2 * rg]);
                        u.extend_from_slice(&all[1][r0..r0 + ff / 2 * rg]);
                    }
                    let d: Vec<u8> = all[2].chunks_exact(2 * 210).flat_map(|row| row[c * 210..c * 210 + 210].iter().copied()).collect();
                    [g, u, d]
                };
                let (h0, h1) = (half(0), half(1));
                let q0 = [up(&h0[0])?, up(&h0[1])?, up(&h0[2])?];
                cu::set_device(d1).map_err(e)?;
                let q1 = [up(&h1[0])?, up(&h1[1])?, up(&h1[2])?];
                cu::set_device(dev).map_err(e)?;
                (Some(q0), Some((d1, q1)))
            }
            (Some(all), None) => (Some([up(&all[0])?, up(&all[1])?, up(&all[2])?]), None),
            _ => (None, None),
        };
        let experts = if q6.is_some() { DeviceBuffer::new(1).map_err(e)? } else { DeviceBuffer::from_slice(eb).map_err(e)? };
        let q6_bytes = q6.as_ref().map_or(0, |b| b.iter().map(|x| x.len()).sum::<usize>());
        // draft head: the trunk head's rows of the draft vocabulary (all rows if the subset is absent)
        let dvocab: Vec<u32> = if w.dvocab.is_empty() { (0..reference.n_vocab as u32).collect() } else { w.dvocab.clone() };
        let share = share.filter(|_| {
            std::env::var("WM_MTP_HEAD_SHARE").as_deref() != Ok("0") && std::env::var("WM_ACT").map_or(true, |v| v.is_empty() || v == "x2" || v == "x2f")
        });
        let n_a = match share {
            Some(split) if dvocab.windows(2).all(|w| w[0] < w[1]) => dvocab.partition_point(|&t| (t as usize) < split).min(dvocab.len() - 1),
            _ => 0,
        };
        let head_share = if n_a > 0 {
            let ix: Vec<i32> = dvocab[..n_a].iter().map(|&t| t as i32).collect();
            Some((DeviceBuffer::from_slice(&ix).map_err(e)?, n_a))
        } else {
            None
        };
        let mut ranges: Vec<Range<usize>> = vec![];
        for &t in &dvocab[n_a..] {
            let t = t as usize;
            match ranges.last_mut() {
                Some(l) if l.end == t => l.end += 1,
                _ => ranges.push(t..t + 1),
            }
        }
        let head = DevMat::shard(files, "output.weight", Some(&ranges), None)?;
        // RC2-G13: card 1's part of the shared draft rows (drafts only steer verify windows: the output stays exact)
        let frac = std::env::var("WM_MTP_HEAD_SPLIT").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.45).clamp(0.0, 0.9);
        let head_b = match (n_a, dev1) {
            (na, Some(d1)) if na >= 1024 && frac > 0.0 => {
                let n_b = ((na as f64) * (1.0 - frac)).round() as usize;
                let mut rb: Vec<Range<usize>> = vec![];
                for &t in &dvocab[n_b..na] {
                    let t = t as usize;
                    match rb.last_mut() {
                        Some(l) if l.end == t => l.end += 1,
                        _ => rb.push(t..t + 1),
                    }
                }
                cu::set_device(d1).map_err(e)?;
                let hb = DevMat::shard(files, "output.weight", Some(&rb), None);
                cu::set_device(dev).map_err(e)?;
                let hb = hb?;
                eprintln!("mtp: draft head rows {n_b}..{na} on device {d1} ({:.0} MiB)", hb.bytes() as f64 / 1048576.0);
                Some((d1, hb, n_b))
            }
            _ => None,
        };
        let mut m = Mtp {
            fc_emb: dm("fc_embedding.weight")?,
            fc_hidden: dm("fc_hidden.weight")?,
            qkv: {
                let mut b = vec![];
                let mut rows = 0;
                for n in ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"] {
                    let (ty, r, c, bb) = w.tensor(n)?;
                    if ty != dequant::Q8_0 || c != D {
                        return Err(format!("mtp: {n}: expected Q8_0 [{D}] rows"));
                    }
                    b.extend_from_slice(bb);
                    rows += r;
                }
                if planes { DevMat::Q8Planes(cu::Q8Planes::from_gguf(&b).map_err(e)?, rows, D) } else { DevMat::from_raw(&b, dequant::Q8_0, rows, D)? }
            },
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
            bytes: bytes + experts.len() + q6_bytes + head.bytes() + attn_gr.bytes() + mlp_gr.bytes() + mix_gr.bytes(),
            attn_gr,
            mlp_gr,
            mix_gr,
            experts,
            blob,
            q6,
            split,
            s1: None,
            ff,
            n_exp,
            n_used: reference.n_used(),
            head,
            head_share,
            head_b,
            dvocab,
        };
        m.bytes += m.qkv.bytes();
        if let Some((d1, _)) = &m.split {
            if split1_shared() {
                cu::set_device(dev).map_err(e)?;
                let _m = cu::mem::scope(cu::mem::Tag::MtpState);
                m.s1 = Some(std::sync::Mutex::new(Split1::new(*d1)?));
            }
        }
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
            pre: PreRows::default(),
            sc: Scratch::new_rows(m.n_exp, 8 * m.ff, [1, 1, 1], Some(m.dvocab.len()), ROWS)?,
            kv: if ring_on() {
                let mut kv = cu::AttnDevState::with_heads_ctx(16, 2, RING).map_err(e)?;
                kv.ring = RING;
                // Q6F-J: zeroed, so a ring slot never written (drafter rows skipped before a cancelled prompt that
                // later resumes with a shorter or changed suffix) holds finite values, not uninitialised memory
                kv.k.copy_from(&vec![0f32; kv.k.len()]).map_err(e)?;
                kv.v.copy_from(&vec![0f32; kv.v.len()]).map_err(e)?;
                kv
            } else {
                cu::AttnDevState::new().map_err(e)?
            },
            hin: nb(ROWS * H)?,
            hn: nb(ROWS * H)?,
            h2: nb(ROWS * H)?,
            en: nb(ROWS * D)?,
            e2: nb(ROWS * D)?,
            qkv: nb(ROWS * m.qkv.rows())?,
            qx8: Qx::new(8 * D)?,
            last: 0,
            stage: [
                (cu::PinnedHost::new(ROWS * D).map_err(e)?, cu::PinnedHost::new(ROWS).map_err(e)?, cu::Event::new().map_err(e)?, false),
                (cu::PinnedHost::new(ROWS * D).map_err(e)?, cu::PinnedHost::new(ROWS).map_err(e)?, cu::Event::new().map_err(e)?, false),
            ],
            next_stage: 0,
            s1: match &m.split {
                Some((d1, _)) if m.s1.is_none() => Some(Split1::new(*d1)?),
                _ => None,
            },
            ev_ready: cu::Event::new().map_err(e)?,
            ev_done: cu::Event::new().map_err(e)?,
            side_pending: false,
            qs: if ring_on() { Some(cu::QsaScratch::new(4, ROWS, 16).map_err(e)?) } else { None },
            am_h: cu::PinnedHost::new(4).map_err(e)?,
            graphs: vec![],
            tk: None,
            top: vec![],
            hs: match &m.head_b {
                Some((d1, hb, _)) => Some(HeadSplit1::new(*d1, hb.rows())?),
                None => None,
            },
        })
    }
}

/// Most token rows per drafter pass (the T-row kernels' limit).
const ROWS: usize = 8;

impl<'a> TpEngine<'a> {
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// SC-1: this state has the drafter's cache (a background session has none).
    pub fn state_has_mtp(&self, st: &TpState) -> bool {
        st.mtp.is_some()
    }

    /// E079: drafter steps for token rows j = 0..t at cache indices pos0 + j in one pass (rows are independent
    /// except for causal attention among them, as in verify windows). Row j reads the residual of `src` row j
    /// and the next token `tokens[j]`. `head`: return the draft from the last row. Ends with a stream sync (the
    /// next host uploads reuse the inputs).
    /// `side`: E087, run the pass (no head) on card 0's side stream, overlapping the trunk's next prompt window;
    /// the main stream only copies the input rows. Any later pass waits for it.
    /// `topk` > 0 (with `head`): also leave the draft head's top-k in the state's `top` (T035).
    #[allow(clippy::too_many_arguments)]
    fn mtp_rows_on(&self, st: &mut TpState, src: Src, tokens: &[u32], pos0: usize, head: bool, side: bool, topk: usize) -> R<Option<(u32, f32)>> {
        assert!(!(side && head));
        let m = self.mtp.as_ref().ok_or("no MTP drafter (WM_MTP)")?;
        // A3: without the ring the drafter's cache holds ATTN_MAX_CTX positions; rows past it are not drafted from
        let lim = if ring_on() { usize::MAX } else { cu::ATTN_MAX_CTX };
        if pos0 >= lim {
            return Ok(None);
        }
        let tokens = &tokens[..tokens.len().min(lim - pos0)];
        let t = tokens.len();
        assert!((1..=ROWS).contains(&t));
        cu::set_device(self.devs[0]).map_err(e)?;
        let graphed = st.use_graph && mtp_graph_on() && !side && window::pin_read() && (topk == 0 || mtp_graph_topk());
        let spos = st.pos;
        let TpState { sc, win, mtp, ple, .. } = st;
        let ms = mtp.as_mut().ok_or("no MTP state")?;
        if ms.side_pending {
            ms.ev_done.wait().map_err(e)?; // main stream: the previous side pass (it reads hin, writes the scratch)
            ms.side_pending = false;
        }
        match src {
            Src::Single => cu::copy_f32(&mut ms.hin, &sc[0].h, H),
            Src::Win(i) => cu::copy_f32(&mut ms.hin, &window::win_h(win.as_ref().ok_or("no window")?).slice(i * H, t * H), t * H),
            Src::Chain => cu::copy_f32(&mut ms.hin, &ms.sc.h.slice(ms.last * H, H), H),
        }
        .map_err(e)?;
        assert!(t == 1 || matches!(src, Src::Win(_)));
        if side {
            ms.ev_ready.record().map_err(e)?;
            cu::set_side(true);
            ms.ev_ready.wait().map_err(e)?;
        }
        let r = Self::mtp_pass(self, m, ms, tokens, pos0, head, graphed, topk.min(HK), (ple, spos));
        if side {
            let rec = ms.ev_done.record().map_err(e);
            cu::set_side(false);
            rec?;
            ms.side_pending = true;
        }
        r
    }

    /// The pass itself on the current stream (inputs in `ms.hin`).
    #[allow(clippy::too_many_arguments)]
    fn mtp_pass(&self, m: &Mtp, ms: &mut MtpState, tokens: &[u32], pos0: usize, head: bool, graphed: bool, topk: usize, (ple, spos): (&mut wm_ref::State, usize)) -> R<Option<(u32, f32)>> {
        let t = tokens.len();
        let mut lap = Lap::new();
        // E087: inputs through pinned staging (async; a synchronous copy would serialise with the other stream)
        let si = ms.next_stage;
        ms.next_stage ^= 1;
        {
            let (f, p, ev, used) = &mut ms.stage[si];
            if *used {
                ev.synchronize().map_err(e)?;
            }
            let fs = f.as_mut_slice();
            for (j, &tk) in tokens.iter().enumerate() {
                fs[j * D..(j + 1) * D].copy_from_slice(&self.reference.embedding(tk));
            }
            let ps = p.as_mut_slice();
            for j in 0..t {
                ps[j] = (pos0 + j) as i32;
            }
            cu::copy_h2d_async(&mut ms.sc.emb, f, 0, t * D).map_err(e)?;
            cu::copy_h2d_async(&mut ms.sc.pos, p, 0, t).map_err(e)?;
            ev.record().map_err(e)?;
            *used = true;
        }
        lap.to(4);
        let ring = ms.qs.is_some() && pos0 + t > cu::ATTN_MAX_CTX;
        ms.last = t - 1;
        let split = self.head_split(m);
        if head && topk > 0 && ms.tk.is_none() {
            ms.tk = Some(HeadTopk::new()?);
        }
        if let Some(hs) = ms.hs.as_mut() {
            hs.topk = if head { topk } else { 0 };
            if hs.topk > 0 {
                hs.reserve_topk()?; // before a capture
            }
        }
        if graphed {
            let key = (t, ring, head, if head { topk } else { 0 });
            let i = match ms.graphs.iter().position(|(k, _)| *k == key) {
                Some(i) => i,
                None => {
                    cu::capture_begin().map_err(e)?;
                    let r = self.mtp_body(m, ms, t, ring, head, true, topk, true);
                    let g = cu::capture_end().map_err(e);
                    r?;
                    ms.graphs.push((key, g?));
                    ms.graphs.len() - 1
                }
            };
            ms.graphs[i].1.launch().map_err(e)?;
        } else {
            self.mtp_body(m, ms, t, ring, head, false, topk, !fuse() || pos0 < cu::ATTN_MAX_CTX)?;
        }
        if !head {
            return Ok(None);
        }
        let n = m.dvocab.len();
        // card 0's rows of the draft head: all, or (split) its shared rows and those past its vocabulary share
        let n0 = split.map_or(n, |(n_b, na)| n_b + n - na);
        // T031: while the cards run this pass, the host gathers the next window's row for the token it consumes
        if pre_rows_on() {
            ms.pre.add(&self.reference, ple, spos, tokens[t - 1]);
        }
        lap.to(5);
        STEPS[8].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let direct = split.is_some() && ms.hs.is_some() && topk > 0 && fuse(); // the pass wrote the result to host memory
        let v = if direct || window::pin_read() {
            if !graphed && !direct {
                cu::copy_d2h_async(&ms.am_h, 0, &ms.sc.am, 4).map_err(e)?;
            }
            cu::stream_synchronize().map_err(e)?;
            ms.am_h.as_slice().to_vec()
        } else {
            cu::stream_synchronize().map_err(e)?;
            ms.sc.am.to_vec().map_err(e)?
        };
        if let (Some((n_b, na)), Some(hs)) = (split, ms.hs.as_ref()) {
            // the draft = argmax over both parts; its probability = 1 / (S0 e^(m0 - M) + S1 e^(m1 - M)), M = max(m0, m1)
            // (a graphed pass joins card 1's part: the stream wait above covers it)
            let v1 = if graphed { hs.read() } else { hs.wait()? };
            lap.to(6);
            let local = |g: usize| if g < n_b { g } else if g < n0 { na + (g - n_b) } else { n_b + (g - n0) };
            if let (true, Some(t0), Some(t1)) = (topk > 0, ms.tk.as_ref(), hs.tk.as_ref()) {
                let (k0, k1) = (topk.min(n0), topk.min(hs.rows));
                ms.top = cu::topk_merge(&[(&t0.hv.as_slice()[..k0], &t0.hi.as_slice()[..k0], 0), (&t1.hv.as_slice()[..k1], &t1.hi.as_slice()[..k1], n0)], topk);
                ms.top.iter_mut().for_each(|x| x.1 = m.dvocab[local(x.1 as usize)]);
            }
            let g = cu::argmax_combine(&[([v[0], v[1], v[2]], 0), ([v1[0], v1[1], v1[2]], n0)]);
            let di = local(g);
            let (m0, m1) = (v[0] as f64, v1[0] as f64);
            let mx = m0.max(m1);
            let p = 1.0 / (v[3] as f64 * (m0 - mx).exp() + v1[3] as f64 * (m1 - mx).exp());
            return Ok(Some((m.dvocab[di], p as f32)));
        }
        if let (true, Some(t0)) = (topk > 0, ms.tk.as_ref()) {
            let k0 = topk.min(n);
            ms.top = (0..k0).map(|i| (t0.hv.as_slice()[i], m.dvocab[t0.hi.as_slice()[i] as usize])).collect();
        }
        Ok(Some((m.dvocab[cu::argmax_combine(&[([v[0], v[1], v[2]], 0)])], v[3])))
    }

    /// RC2-G13: (first row on card 1, shared rows) when the draft head is split across the cards.
    fn head_split(&self, m: &Mtp) -> Option<(usize, usize)> {
        match (&m.head_share, &self.head[0], &m.head_b) {
            (Some((_, na)), DevMat::Q8Planes(..), Some((_, _, n_b))) => Some((*n_b, *na)),
            _ => None,
        }
    }

    /// T005: every device operation of a pass after the input staging (captured once per (t, ring, head)). Only the
    /// contents of `sc.pos` and the inputs change between replays. `cap`: under capture, card 1's head part joins the
    /// graph and the result goes to pinned memory inside it.
    /// `dense`: some row may lie inside the attention's dense range (a captured pass is replayed at other positions: always).
    #[allow(clippy::too_many_arguments)]
    fn mtp_body(&self, m: &Mtp, ms: &mut MtpState, t: usize, ring: bool, head: bool, cap: bool, topk: usize, dense: bool) -> R<()> {
        let s = &mut ms.sc;
        let (k, ff, ne) = (m.n_used, m.ff, m.n_exp);
        // inputs: fc_hidden(rms(h) * w_h) per stream (4t rows, 8 per launch) + fc_emb(rms(emb) * w_e)
        cu::mtp_rms_norm(&ms.hin, &m.w_hn, &mut ms.hn, H, t, EPS).map_err(e)?;
        for c0 in (0..4 * t).step_by(8) {
            let n = (4 * t - c0).min(8);
            ms.qx8.set(&ms.hn.slice(c0 * D, n * D), n * D)?;
            m.fc_hidden.mvq_t(&ms.hn.slice(c0 * D, n * D), &ms.qx8, &mut ms.h2.slice_mut(c0 * D, n * D), n)?;
        }
        cu::mtp_rms_norm(&s.emb, &m.w_en, &mut ms.en, D, t, EPS).map_err(e)?;
        project(&m.fc_emb, &ms.en, &mut s.qx, &mut ms.e2, t)?;
        cu::mtp_bcast_add(&mut s.h, &ms.h2, &ms.e2, t).map_err(e)?;
        // attention block (own KV cache, 16 q / 2 kv heads)
        let g = &m.attn_gr;
        cu::hc_gated_residual_p(&s.h, &g.norm, &g.down, &g.up, g.inject.as_ref(), &mut s.hc, &mut s.x, t, EPS, g.planes).map_err(e)?;
        let qr = m.qkv.rows();
        project(&m.qkv, &s.x, &mut s.qx, &mut ms.qkv, t)?;
        cu::attn_decode_rows(&ms.qkv, 8192, 8704, qr, &m.q_norm, &m.k_norm, &mut ms.kv, &mut s.mid, 4096, &s.pos, t, self.rope_dims, self.rope_base, EPS, dense).map_err(e)?;
        if let Some(qs) = ms.qs.as_mut().filter(|_| ring) {
            // C5: rows past 2048 over their ring lists (the dense kernels skipped them)
            cu::ring_sel(&s.pos, t, RING, qs).map_err(e)?;
            cu::attn_sel_rows(&ms.qkv, 8192, 8704, qr, &m.q_norm, &m.k_norm, &mut ms.kv, qs, &mut s.mid, 4096, &s.pos, t, self.rope_dims, self.rope_base, EPS, false, true).map_err(e)?;
        }
        // G1 (`WM_MTP_KVONLY=1`): only the last row's residual is ever read (the head, or the next chained pass), and
        // a row's K/V depend only on its own input projections, so the earlier rows stop once their K/V are written
        // and a head-less pass stops here altogether. The rows carried on (r0..t) run the same kernels as before.
        let r0 = if kv_only() { if !head { return Ok(()); } t - 1 } else { 0 };
        let tr = t - r0;
        project(&m.o, &s.mid.slice(r0 * 4096, tr * 4096), &mut s.qx, &mut s.o, tr)?;
        for j in 0..tr {
            cu::hc_inject(&mut s.h.slice_mut((r0 + j) * H, H), &s.o.slice(j * D, D), &s.hc.inj.slice((r0 + j) * 4, 4)).map_err(e)?;
        }
        // MoE block: top-k of the routed Q8_0 experts + the sigmoid-gated shared expert
        let g = &m.mlp_gr;
        cu::hc_gated_residual_p(&s.h.slice(r0 * H, tr * H), &g.norm, &g.down, &g.up, g.inject.as_ref(), &mut s.hc, &mut s.x, tr, EPS, g.planes).map_err(e)?;
        let t = tr; // the MoE block runs on rows r0..t (scratch rows 0..tr; residual rows r0 + j)
        // the codes of x: only Q8_0 matrices read them
        let codes = !fuse() || m.q6.is_none() || !matches!((&m.router, &m.sh_inp), (DevMat::F32(..), DevMat::F32(..)));
        if codes {
            s.qx.set(&s.x, t * D)?;
        }
        m.router.mvq_t(&s.x, &s.qx, &mut s.logits_r, t)?;
        for j in 0..t {
            cu::moe_route(&s.logits_r.slice(j * ne, ne), ne, k, &mut s.ids.slice_mut(j * 8, k), &mut s.wts.slice_mut(j * 8, k)).map_err(e)?;
        }
        if let Some([g6, u6, d6]) = &m.q6 {
            let fe = m.ff_card();
            let mut shared = m.s1.as_ref().map(|x| x.lock()).transpose().map_err(|_| "drafter card-1 scratch: lock poisoned")?;
            let mut s1 = match shared.as_deref_mut() {
                Some(x) => Some(x),
                None => ms.s1.as_mut(),
            };
            if let (Some((_, q1)), Some(s1)) = (&m.split, s1.as_mut()) {
                s1.start(q1, &s.x, &s.ids, &s.wts, t, k, false)?;
            }
            cu::moe_gate_up_q6k_pt(g6, u6, &s.ids, &s.x, &mut s.act, fe, D, k, t).map_err(e)?;
            cu::moe_down_q6k_pt(d6, &s.ids, &s.wts, &s.act, &mut s.y, fe, D, k, t).map_err(e)?;
            if let Some(s1) = s1.as_mut() {
                s1.finish(&mut s.y, t)?;
            }
        } else {
            cu::mtp_gate_up_q8(&m.experts, m.blob, &s.ids, &s.qx.q, &s.qx.d, &mut s.act, ff, k, t).map_err(e)?;
            cu::mtp_down_q8(&m.experts, m.blob, &s.ids, &s.wts, &s.act, &mut s.y, ff, k, t).map_err(e)?;
        }
        shared_expert(m, s, t, codes)?;
        for j in 0..t {
            cu::gated_add(&mut s.y.slice_mut(j * D, D), &s.o.slice(j * D, D), &s.gl.slice(j, 1), D).map_err(e)?;
            cu::hc_inject(&mut s.h.slice_mut((r0 + j) * H, H), &s.y.slice(j * D, D), &s.hc.inj.slice(j * 4, 4)).map_err(e)?;
        }
        let mut split = false;
        if head {
            let g = &m.mix_gr;
            cu::hc_gated_residual_p(&s.h.slice(ms.last * H, H), &g.norm, &g.down, &g.up, None, &mut s.hc, &mut s.x, 1, EPS, g.planes).map_err(e)?;
            s.qx.set(&s.x, D)?;
            let lg = s.logits.as_mut().unwrap();
            let n = m.dvocab.len();
            match (&m.head_share, &self.head[0], &m.head_b, ms.hs.as_mut()) {
                (Some((ix, na)), DevMat::Q8Planes(w, wr, k), Some((_, hb, n_b)), Some(hs)) => {
                    // RC2-G13: card 1 takes shared rows n_b..na; card 0 keeps 0..n_b and the rows past its vocab share
                    hs.start(hb, &s.qx, &s.x)?;
                    w.gather(ix, &s.qx.q, &s.qx.d, &mut lg.slice_mut(0, *n_b), *n_b, *wr, *k).map_err(e)?;
                    m.head.mvq(&s.x, &s.qx, &mut lg.slice_mut(*n_b, n - *na))?;
                    let n0 = *n_b + n - *na;
                    if topk == 0 || !fuse() {
                        cu::argmax_shard(lg, n0, &mut s.am).map_err(e)?;
                        cu::mtp_top_sum(lg, n0, &mut s.am).map_err(e)?;
                    }
                    split = true;
                }
                (Some((ix, na)), DevMat::Q8Planes(w, wr, k), ..) => {
                    w.gather(ix, &s.qx.q, &s.qx.d, &mut lg.slice_mut(0, *na), *na, *wr, *k).map_err(e)?;
                    m.head.mvq(&s.x, &s.qx, &mut lg.slice_mut(*na, n - *na))?;
                }
                _ => m.head.mvq(&s.x, &s.qx, lg)?,
            }
            if !split {
                cu::argmax_shard(lg, n, &mut s.am).map_err(e)?;
                cu::mtp_top_prob(lg, n, &mut s.am).map_err(e)?;
            }
            if let (true, Some(tk)) = (topk > 0, ms.tk.as_mut()) {
                // card 0's rows of the draft head: all, or (split) its shared rows and those past its vocabulary share
                let n0 = self.head_split(m).map_or(n, |(n_b, na)| n_b + n - na);
                if split && fuse() {
                    cu::topk_sum(lg, n0, topk.min(n0), &tk.hv, &tk.hi, &mut tk.flag, &mut tk.ws, &ms.am_h).map_err(e)?;
                } else {
                    tk.run(lg, n0, topk)?;
                }
            }
        }
        if head && cap {
            if !(split && topk > 0 && fuse()) {
                cu::copy_d2h_async(&ms.am_h, 0, &s.am, 4).map_err(e)?;
            }
            if let (true, Some(hs)) = (split, ms.hs.as_ref()) {
                hs.ev1.wait_on(cu::cur_stream()).map_err(e)?;
            }
        }
        Ok(())
    }

    /// Rows 0..t of the last window, next tokens `next[j]`, cache indices pos0 + j; one pass, or one per row
    /// with `WM_MTP_ROWS=0` (E079 revert).
    /// A4: drafter rows from the window residual buffer (staged by the chunked prefill).
    pub(super) fn mtp_window_rows_pub(&self, st: &mut TpState, next: &[u32], pos0: usize) -> R<()> {
        self.mtp_window_rows(st, next, pos0, false, 0).map(|_| ())
    }
    fn mtp_window_rows(&self, st: &mut TpState, next: &[u32], pos0: usize, head: bool, topk: usize) -> R<Option<(u32, f32)>> {
        let t = next.len();
        if std::env::var("WM_MTP_ROWS").as_deref() == Ok("0") {
            let mut d = None;
            for j in 0..t {
                d = self.mtp_rows_on(st, Src::Win(j), &next[j..j + 1], pos0 + j, head && j + 1 == t, false, topk)?;
            }
            return Ok(d);
        }
        self.mtp_rows_on(st, Src::Win(0), next, pos0, head, false, topk)
    }

    /// After `prefill_window` of `tokens` (rows at st.pos - t ..): the drafter's cache entries for those rows;
    /// `next` = the token after the last row.
    pub fn mtp_prefill_rows(&self, st: &mut TpState, tokens: &[u32], next: u32) -> R<()> {
        let t = tokens.len();
        let nt: Vec<u32> = (0..t).map(|i| if i + 1 < t { tokens[i + 1] } else { next }).collect();
        // E087: side-stream prompt passes are opt-in (`WM_MTP_SIDE=1`): overlapping the trunk's windows made TTFT
        // worse (512 tokens 2.41 -> 2.58 s, also with stream priorities): card 0's idle time is exchange waits
        if std::env::var("WM_MTP_SIDE").as_deref() == Ok("1") && std::env::var("WM_MTP_ROWS").as_deref() != Ok("0") {
            return self.mtp_rows_on(st, Src::Win(0), &nt, st.pos - t, false, true, 0).map(|_| ());
        }
        self.mtp_window_rows(st, &nt, st.pos - t, false, 0).map(|_| ())
    }

    /// Drafts for the next window, after the trunk accepted `keep` rows of a window starting with `toks` (or, with
    /// `keep == 0`, after a single-token forward) and chose `next`. Up to `depth` chained drafts (fewer near the
    /// context limit), each with the drafter's top probability; E080: chaining stops once the product of the
    /// probabilities (the chance that every draft so far is accepted) falls below `min_p`.
    /// G0: the last `mtp_drafts` call: [catch-up pass ms, its rows, chained passes ms, chained passes].
    pub fn mtp_last_times(&self) -> [f64; 4] {
        *TIMES.lock().unwrap()
    }

    /// AQ3: the drafter's cache follows the `keep` rows the trunk accepted (as in `mtp_drafts`) without drafting: the next window's drafts are copied from the text.
    pub fn mtp_follow(&self, st: &mut TpState, toks: &[u32], keep: usize, next: u32) -> R<()> {
        let last = st.pos - 1;
        if !ring_on() && last + 1 >= cu::ATTN_MAX_CTX {
            return Ok(());
        }
        if let Some(ms) = st.mtp.as_mut() {
            ms.pre.clear();
        }
        if keep == 0 {
            return self.mtp_rows_on(st, Src::Single, &[next], last, false, false, 0).map(|_| ());
        }
        let nt: Vec<u32> = (0..keep).map(|i| if i + 1 < keep { toks[i + 1] } else { next }).collect();
        self.mtp_window_rows(st, &nt, st.pos - keep, false, 0).map(|_| ())
    }

    pub fn mtp_drafts(&self, st: &mut TpState, toks: &[u32], keep: usize, next: u32, depth: usize, min_p: f32) -> R<Vec<(u32, f32)>> {
        self.mtp_drafts_by(st, toks, keep, next, depth, min_p, None)
    }
    /// T035: as `mtp_drafts`; with `pick` = (k, f), f chooses each draft from the drafter's k largest logits (else the argmax).
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_drafts_by(&self, st: &mut TpState, toks: &[u32], keep: usize, next: u32, depth: usize, min_p: f32, mut pick: Option<(usize, Pick)>) -> R<Vec<(u32, f32)>> {
        let topk = pick.as_ref().map_or(0, |p| p.0);
        let mut choose = |st: &TpState, d: Option<(u32, f32)>| -> (Option<(u32, f32)>, bool) {
            let d = d.unwrap();
            match (pick.as_mut(), st.mtp.as_ref()) {
                (Some((_, f)), Some(ms)) if !ms.top.is_empty() => {
                    let (t, more) = f(&ms.top, d.1);
                    (t.map(|t| (t, d.1)), more)
                }
                _ => (Some(d), true),
            }
        };
        let mut d = vec![];
        let last = st.pos - 1;
        let lim = if ring_on() { usize::MAX } else { cu::ATTN_MAX_CTX };
        if last + 1 >= lim {
            return Ok(d);
        }
        let t0 = std::time::Instant::now();
        if let Some(ms) = st.mtp.as_mut() {
            ms.pre.clear();
        }
        let first = if keep == 0 {
            self.mtp_rows_on(st, Src::Single, &[next], last, true, false, topk)?
        } else {
            let nt: Vec<u32> = (0..keep).map(|i| if i + 1 < keep { toks[i + 1] } else { next }).collect();
            self.mtp_window_rows(st, &nt, st.pos - keep, true, topk)?
        };
        let t1 = std::time::Instant::now();
        let (mut x, mut more) = choose(st, first);
        let mut passes = 0;
        while let Some(v) = x {
            d.push(v);
            if !more || d.len() >= depth || d.iter().map(|x| x.1).product::<f32>() < min_p || last + d.len() + 1 >= lim {
                break;
            }
            let p = self.mtp_rows_on(st, Src::Chain, &[v.0], last + d.len(), true, false, topk)?;
            passes += 1;
            (x, more) = choose(st, p);
        }
        // head passes end with a host read, so wall times are the passes' times
        *TIMES.lock().unwrap() = [(t1 - t0).as_secs_f64() * 1e3, keep.max(1) as f64, t1.elapsed().as_secs_f64() * 1e3, passes as f64];
        Ok(d)
    }
}

/// E102: the drafter's Q8_0 expert blobs (gate [ff][2048], up [ff][2048], down [2048][ff] per expert) requantised
/// to padded Q6_K (drafts only; verification stays exact). 8 threads.
/// Q6_K bytes (GGUF blocks) of the gate, up and down expert stacks.
fn requant_q6(eb: &[u8], blob: usize, n_exp: usize, ff: usize) -> [Vec<u8>; 3] {
    let t0 = std::time::Instant::now();
    let (rg, rd) = ((D / 32) * 34, (ff / 32) * 34);
    let job = |ex: usize| -> [Vec<u8>; 3] {
        let b = &eb[ex * blob..(ex + 1) * blob];
        let mut out = [vec![], vec![], vec![]];
        let row = |src: &[u8], k: usize, o: &mut Vec<u8>| {
            let x = wm_cpu::q8_0::dequantize_row(src, k);
            let mut q = vec![];
            wm_cpu::q6_k::quantize_row(&x, &mut q);
            o.extend_from_slice(&q);
        };
        for r in 0..ff {
            row(&b[r * rg..(r + 1) * rg], D, &mut out[0]);
            row(&b[(ff + r) * rg..(ff + r + 1) * rg], D, &mut out[1]);
        }
        let down = &b[2 * ff * rg..];
        for r in 0..D {
            row(&down[r * rd..(r + 1) * rd], ff, &mut out[2]);
        }
        out
    };
    let nth = 8;
    let parts: Vec<Vec<[Vec<u8>; 3]>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..nth).map(|i| sc.spawn(move || (i..n_exp).step_by(nth).map(job).collect::<Vec<_>>())).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut all = [vec![], vec![], vec![]];
    for ex in 0..n_exp {
        let p = &parts[ex % nth][ex / nth];
        for i in 0..3 {
            all[i].extend_from_slice(&p[i]);
        }
    }
    eprintln!("mtp: experts requantised Q8_0 -> Q6_K in {:.1} s ({:.0} MiB)", t0.elapsed().as_secs_f64(), all.iter().map(|b| b.len()).sum::<usize>() as f64 / 1048576.0);
    all
}

impl Mtp {
    /// The ff rows of every routed expert on one card (half when split, V9).
    pub(super) fn ff_card(&self) -> usize {
        if self.split.is_some() { self.ff / 2 } else { self.ff }
    }
}

/// V9: card 1's side of the split drafter MoE. Rows go card 0 -> pinned host -> card 1 (side stream) and the partial
/// y back, ordered by cross-device events (no peer access). At most `B` rows per exchange.
/// RC2-G13: card 1's part of the draft head. Card 0 sends the quantised drafter output (int8 codes + scales) through
/// pinned memory; card 1's side stream computes its rows' logits, argmax and softmax share; the host combines.
pub(super) struct HeadSplit1 {
    dev: i32,
    qx: Qx,
    lg: DeviceBuffer<f32>,
    am: DeviceBuffer<f32>,
    hq: cu::PinnedHost<i8>,
    hd: cu::PinnedHost<f32>,
    /// X2P-2 (`WM_ACT=x2`): card 0's unquantised x; card 1 quantises it with the same kernel (both planes)
    hx: Option<(cu::PinnedHost<f32>, DeviceBuffer<f32>)>,
    ham: cu::PinnedHost<f32>,
    ev0: cu::Event,
    ev1: cu::Event,
    rows: usize,
    /// T108: the quantised x goes straight to card 1
    peer: bool,
    /// T035: top-k wanted from the next `start`, and its buffers on this card
    topk: usize,
    tk: Option<HeadTopk>,
}
impl HeadSplit1 {
    /// Called with card 0 current.
    fn new(dev: i32, rows: usize) -> R<Self> {
        let d0 = cu::cur_device();
        let ev0 = cu::Event::new().map_err(e)?;
        let peer = mtp_peer(d0, dev)? && !act_x2();
        cu::set_device(dev).map_err(e)?;
        let r = (|| -> R<Self> {
            Ok(HeadSplit1 {
                dev,
                qx: Qx::new(D)?,
                lg: DeviceBuffer::new(rows).map_err(e)?,
                am: DeviceBuffer::new(4).map_err(e)?,
                hq: cu::PinnedHost::new(D).map_err(e)?,
                hd: cu::PinnedHost::new(D / 32).map_err(e)?,
                hx: if act_x2() { Some((cu::PinnedHost::new(D).map_err(e)?, DeviceBuffer::new(D).map_err(e)?)) } else { None },
                ham: cu::PinnedHost::new(4).map_err(e)?,
                ev0,
                ev1: cu::Event::new().map_err(e)?,
                rows,
                peer,
                topk: 0,
                tk: None,
            })
        })();
        cu::set_device(d0).map_err(e)?;
        r
    }
    /// Card 1's top-k buffers (a capture must not allocate).
    fn reserve_topk(&mut self) -> R<()> {
        if self.tk.is_none() {
            let d0 = cu::cur_device();
            cu::set_device(self.dev).map_err(e)?;
            let tk = HeadTopk::new();
            cu::set_device(d0).map_err(e)?;
            self.tk = Some(tk?);
        }
        Ok(())
    }
    /// Card 0 (current; its current stream holds the quantised `x`): launch card 1's part on its side stream.
    fn start(&mut self, hb: &DevMat, x: &Qx, xf: &DeviceBuffer<f32>) -> R<()> {
        let d0 = cu::cur_device();
        if let Some((hx, _)) = &self.hx {
            cu::copy_d2h_async(hx, 0, xf, D).map_err(e)?;
        } else if self.peer && fuse() {
            cu::put3([cu::Put::new(&mut self.qx.q, &x.q, D), cu::Put::new(&mut self.qx.d, &x.d, D / 32), cu::Put::none()]).map_err(e)?;
        } else if self.peer {
            cu::put(&mut self.qx.q, &x.q, D).map_err(e)?;
            cu::put(&mut self.qx.d, &x.d, D / 32).map_err(e)?;
        } else {
            cu::copy_d2h_async(&self.hq, 0, &x.q, D).map_err(e)?;
            cu::copy_d2h_async(&self.hd, 0, &x.d, D / 32).map_err(e)?;
        }
        self.ev0.record_on(cu::cur_stream()).map_err(e)?;
        let side = cu::side();
        cu::set_device(self.dev).map_err(e)?;
        cu::set_side(true);
        let r = (|| -> R<()> {
            self.ev0.wait_on(cu::cur_stream()).map_err(e)?;
            if let Some((hx, x1)) = self.hx.as_mut() {
                cu::copy_h2d_async(x1, hx, 0, D).map_err(e)?;
                self.qx.set(x1, D)?;
            } else if self.peer {
                self.qx.n = D;
            } else {
                cu::copy_h2d_async(&mut self.qx.q, &self.hq, 0, D).map_err(e)?;
                cu::copy_h2d_async(&mut self.qx.d, &self.hd, 0, D / 32).map_err(e)?;
                self.qx.n = D;
            }
            match hb {
                DevMat::Q8(w, r, k) => cu::q8_0_matvec_dp4a(w, &self.qx.q, &self.qx.d, &mut self.lg, *r, *k, 1).map_err(e)?,
                DevMat::Q8Planes(w, r, k) => w.matvec(&self.qx.q, &self.qx.d, &mut self.lg, *r, *k).map_err(e)?,
                _ => return Err("mtp head split: Q8_0 head rows expected".into()),
            }
            if self.topk > 0 && fuse() {
                let tk = self.tk.as_mut().unwrap();
                cu::topk_sum(&self.lg, self.rows, self.topk.min(self.rows), &tk.hv, &tk.hi, &mut tk.flag, &mut tk.ws, &self.ham).map_err(e)?;
                return self.ev1.record_on(cu::cur_stream()).map_err(e);
            }
            cu::argmax_shard(&self.lg, self.rows, &mut self.am).map_err(e)?;
            cu::mtp_top_sum(&self.lg, self.rows, &mut self.am).map_err(e)?;
            cu::copy_d2h_async(&self.ham, 0, &self.am, 4).map_err(e)?;
            if self.topk > 0 {
                self.tk.as_mut().unwrap().run(&self.lg, self.rows, self.topk.min(self.rows))?;
            }
            self.ev1.record_on(cu::cur_stream()).map_err(e)
        })();
        cu::set_side(side);
        cu::set_device(d0).map_err(e)?;
        r
    }
    /// Host: card 1's [max, index bits, isnan(x[0]), sum exp(x - max)].
    fn wait(&self) -> R<[f32; 4]> {
        self.ev1.synchronize().map_err(e)?;
        Ok(self.read())
    }
    /// The same values once the caller knows card 1's part is done.
    fn read(&self) -> [f32; 4] {
        let v = self.ham.as_slice();
        [v[0], v[1], v[2], v[3]]
    }
}

pub(super) struct Split1 {
    dev: i32,
    x: DeviceBuffer<f32>,
    ids: DeviceBuffer<i32>,
    wts: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    yp: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    offs: DeviceBuffer<i32>,
    perm: DeviceBuffer<i32>,
    hx: cu::PinnedHost<f32>,
    hids: cu::PinnedHost<i32>,
    hw: cu::PinnedHost<f32>,
    hy: cu::PinnedHost<f32>,
    /// card 0: the partial y landing (B rows)
    y0: DeviceBuffer<f32>,
    /// T108: card to card without the host buffers
    peer: bool,
    ev0: cu::Event,
    ev1: cu::Event,
}
pub(super) const SPLIT_B: usize = 512;
impl Split1 {
    /// Called with card 0 current.
    fn new(dev: i32) -> R<Self> {
        let b = SPLIT_B;
        let d0 = cu::cur_device();
        let ev0 = cu::Event::new().map_err(e)?;
        let y0 = DeviceBuffer::new(b * D).map_err(e)?;
        let peer = mtp_peer(d0, dev)?;
        cu::set_device(dev).map_err(e)?;
        let r = (|| -> R<Self> {
            Ok(Split1 {
                dev,
                x: DeviceBuffer::new(b * D).map_err(e)?,
                ids: DeviceBuffer::new(b * 8).map_err(e)?,
                wts: DeviceBuffer::new(b * 8).map_err(e)?,
                act: DeviceBuffer::new(b * 8 * 256).map_err(e)?,
                yp: DeviceBuffer::new(b * 8 * D).map_err(e)?,
                y: DeviceBuffer::new(b * D).map_err(e)?,
                offs: DeviceBuffer::new(257).map_err(e)?,
                perm: DeviceBuffer::new(b * 8).map_err(e)?,
                hx: cu::PinnedHost::new(b * D).map_err(e)?,
                hids: cu::PinnedHost::new(b * 8).map_err(e)?,
                hw: cu::PinnedHost::new(b * 8).map_err(e)?,
                hy: cu::PinnedHost::new(b * D).map_err(e)?,
                y0,
                peer,
                ev0,
                ev1: cu::Event::new().map_err(e)?,
            })
        })();
        cu::set_device(d0).map_err(e)?;
        r
    }
    /// Card 0 (current; its current stream): stage `t` rows of x / ids / wts (row stride 8) and launch card 1's half
    /// on its side stream (`grouped`: the prompt-batch kernels). Pair with `finish` before the next `start`.
    pub(super) fn start(&mut self, q1: &[DeviceBuffer<u8>; 3], x: &DeviceBuffer<f32>, ids: &DeviceBuffer<i32>, wts: &DeviceBuffer<f32>, t: usize, k: usize, grouped: bool) -> R<()> {
        assert!(t <= SPLIT_B && (grouped || t <= ROWS));
        let d0 = cu::cur_device();
        if self.peer && fuse() {
            cu::put3([cu::Put::new(&mut self.x, x, t * D), cu::Put::new(&mut self.ids, ids, t * 8), cu::Put::new(&mut self.wts, wts, t * 8)]).map_err(e)?;
        } else if self.peer {
            // card 1 is done with these: card 0's stream waited for it in the last `finish`
            cu::put(&mut self.x, x, t * D).map_err(e)?;
            cu::put(&mut self.ids, ids, t * 8).map_err(e)?;
            cu::put(&mut self.wts, wts, t * 8).map_err(e)?;
        } else {
            cu::copy_d2h_async(&self.hx, 0, x, t * D).map_err(e)?;
            cu::copy_d2h_async(&self.hids, 0, ids, t * 8).map_err(e)?;
            cu::copy_d2h_async(&self.hw, 0, wts, t * 8).map_err(e)?;
        }
        self.ev0.record_on(cu::cur_stream()).map_err(e)?;
        let side = cu::side();
        cu::set_device(self.dev).map_err(e)?;
        cu::set_side(true);
        let r = (|| -> R<()> {
            self.ev0.wait_on(cu::cur_stream()).map_err(e)?;
            if !self.peer {
                cu::copy_h2d_async(&mut self.x, &self.hx, 0, t * D).map_err(e)?;
                cu::copy_h2d_async(&mut self.ids, &self.hids, 0, t * 8).map_err(e)?;
                cu::copy_h2d_async(&mut self.wts, &self.hw, 0, t * 8).map_err(e)?;
            }
            let [g, u, d] = q1;
            if grouped {
                cu::moe_sort(&self.ids, t, &mut self.offs, &mut self.perm).map_err(e)?;
                cu::moe_gate_up_g(g, u, &self.offs, &self.perm, &self.x, &mut self.act, 256, D, t).map_err(e)?;
                cu::moe_down_g(d, &self.offs, &self.perm, &self.wts, &self.act, &mut self.yp, &mut self.y, 256, D, k, t).map_err(e)?;
            } else {
                cu::moe_gate_up_q6k_pt(g, u, &self.ids, &self.x, &mut self.act, 256, D, k, t).map_err(e)?;
                let y = if self.peer { &mut self.y0 } else { &mut self.y };
                cu::moe_down_q6k_pt(d, &self.ids, &self.wts, &self.act, y, 256, D, k, t).map_err(e)?;
            }
            match (self.peer, grouped) {
                (true, true) => cu::put(&mut self.y0, &self.y, t * D).map_err(e)?,
                (true, false) => {}
                _ => cu::copy_d2h_async(&self.hy, 0, &self.y, t * D).map_err(e)?,
            }
            self.ev1.record_on(cu::cur_stream()).map_err(e)
        })();
        cu::set_side(side);
        cu::set_device(d0).map_err(e)?;
        r
    }
    /// Card 0 (current): y[0 .. t D] += card 1's partial rows.
    pub(super) fn finish(&mut self, y: &mut DeviceBuffer<f32>, t: usize) -> R<()> {
        self.ev1.wait_on(cu::cur_stream()).map_err(e)?;
        if !self.peer {
            cu::copy_h2d_async(&mut self.y0, &self.hy, 0, t * D).map_err(e)?;
        }
        cu::axpy(y, &self.y0, 1.0, t * D).map_err(e)
    }
}

/// SC144-5: one card-1 V9 scratch for every state (default; `WM_MTP_SPLIT1_SHARED=0`: one per state, read once).
pub(super) fn split1_shared() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WM_MTP_SPLIT1_SHARED").as_deref() != Ok("0"))
}

/// X2P-2: `WM_ACT=x2` (two activation planes, E091) is on.
fn act_x2() -> bool {
    std::env::var("WM_ACT").as_deref() == Ok("x2")
}
