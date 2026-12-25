//! NemoChonk on two cards, one token at a time (docs/NEMOCHONK.md, N2). The mathematics is `wm_ref::nemo`'s, the kernels are `wm_cuda::nemo`.
//!
//! Every matrix in front of heads or inner rows is split by rows, the matrix after them by columns: each card then holds one addend of the block's 3072 output
//! values, and the two are exchanged and summed (a + b is the same number on both cards, so their streams stay bitwise equal). An expert is split along its 4096
//! inner rows the same way. What has no useful split (router, latent projections, attention's one key / value head) runs on both cards.
//!
//! A token is one captured graph per card, launched together: the cards wait for each other's addends inside kernels, and the host only follows the routings through
//! flags in its memory. Router and experts read the streams before the block's mixer, and their sum is needed after the shared expert: an expert that is not in
//! VRAM has that long to come from the CPU (`pool.rs`, `tier.rs`).
pub mod pool;
mod tier;
use super::{e, R};
use std::sync::Mutex;
use std::time::Instant;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicI32, Ordering::*};
use wm_core::gguf::{GgufFile, TensorInfo};
use wm_cuda::{self as cu, nemo as k, DeviceBuffer, Graph, PinnedHost};
use wm_ref::nemo::{self as rf, AD, AHEADS, DIM, DK, DSA_TOPK, DV, EXPERTS, HEADS, HH, ID, IHEADS, INTER, LATENT, STREAMS, TOP, VOCAB};

const BLOCKS: usize = 40;
const EPS: f32 = 1e-5;
const LN_EPS: f32 = 1e-6;
const BF16: u32 = 30;
/// A card's share of the heads, of an expert's inner rows and of the recurrence's channels.
const NH: usize = HEADS / 2;
const NA: usize = AHEADS / 2;
const FF: usize = INTER / 2;
const CH: usize = NH * (DK + HH * DK + HH * DV);
const PARTS: usize = 8;
/// Bytes per card kept free after loading (conversation state, scratch) unless `WM_NEMO_SLOTS` names the slots.
const RESERVE: usize = 1536 << 20;

type Fb = DeviceBuffer<f32>;
type Wb = DeviceBuffer<u16>;

struct Conn {
    read: Fb,
    write: Fb,
    keep: Fb,
}
enum Mix {
    /// `inp`: rows u (q, k, v), gate, alpha, beta of the card's heads, one matrix; `out` [3072][768]
    Gdp { inp: Wb, out: Wb, conv: Fb, a: Fb, dt: Fb, norm: Fb },
    /// `kv`: key rows, value rows, indexer key rows; `iq`: indexer query rows; `iw`: head weights
    Dsa { q: Wb, kv: Wb, out: Wb, iq: Wb, iw: Wb, kn: [Fb; 2], qn: [Fb; 2] },
}
struct Moe {
    read: Fb,
    pre: Fb,
    gate: Wb,
    bias: Fb,
    down: Wb,
    norm: Fb,
    up: Wb,
}
struct Ffn {
    conn: Conn,
    norm: Fb,
    inter: usize,
    up: Wb,
    down: Wb,
    moe: Option<Moe>,
}
struct Block {
    conn: Conn,
    norm: Fb,
    mix: Mix,
    ffn: Option<Ffn>,
}
struct Card {
    blocks: Vec<Block>,
    head_read: Fb,
    head_norm: Fb,
    head: Wb,
}
pub struct Nemo<'a> {
    files: &'a [GgufFile],
    devs: [i32; 2],
    peer: bool,
    cards: [Card; 2],
    /// block of each MoE layer
    moe: Vec<usize>,
    tier: Mutex<tier::Tier>,
    /// the slot pools on the cards
    pool: [usize; 2],
    pub slots: usize,
}

struct Src<'a>(&'a [GgufFile]);
impl<'a> Src<'a> {
    fn find(&self, n: &str) -> Option<(&'a GgufFile, &'a TensorInfo)> {
        self.0.iter().find_map(|f| f.tensor(n).map(|t| (f, t)))
    }
    fn raw(&self, n: &str) -> R<(&'a [u8], u32, usize)> {
        let (f, t) = self.find(n).ok_or(format!("no tensor {n}"))?;
        Ok((f.tensor_data(t), t.type_id, t.n_elements() as usize))
    }
    fn vec(&self, n: &str, len: usize) -> R<Vec<f32>> {
        let (b, ty, m) = self.raw(n)?;
        if m != len || ty != 0 {
            return Err(format!("{n}: {m} values of type {ty}, expected {len} f32"));
        }
        Ok(b.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    }
    /// Part of the matrix [rows][k] as BF16 bits: the row ranges `rs` one after the other, of each the columns `c0 .. c1`. An f32 tensor must hold BF16 values.
    fn mat(&self, n: &str, k: usize, rows: usize, rs: &[(usize, usize)], c0: usize, c1: usize) -> R<Vec<u16>> {
        let (b, ty, m) = self.raw(n)?;
        if m != k * rows || !matches!(ty, 0 | BF16) {
            return Err(format!("{n}: {m} values of type {ty}, expected {rows} x {k} BF16"));
        }
        let mut v = Vec::with_capacity(rs.iter().map(|r| r.1 - r.0).sum::<usize>() * (c1 - c0));
        for r in rs.iter().flat_map(|r| r.0..r.1) {
            if ty == BF16 {
                v.extend(b[(r * k + c0) * 2..(r * k + c1) * 2].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])));
            } else {
                for b in b[(r * k + c0) * 4..(r * k + c1) * 4].chunks_exact(4) {
                    if b[0] | b[1] != 0 {
                        return Err(format!("{n}: f32 values that BF16 does not hold"));
                    }
                    v.push(u16::from_le_bytes([b[2], b[3]]));
                }
            }
        }
        Ok(v)
    }
}
fn dev<T: Copy>(v: &[T]) -> R<DeviceBuffer<T>> {
    DeviceBuffer::from_slice(v).map_err(e)
}
fn zeros(n: usize) -> R<Fb> {
    dev(&vec![0f32; n])
}
fn bfs(v: Vec<f32>) -> Vec<f32> {
    v.into_iter().map(rf::bf).collect()
}

impl Card {
    /// Card `c`'s share of everything but the experts (on the current device).
    fn load(s: &Src, c: usize) -> R<Card> {
        let half = |n: usize| (c * n / 2, (c + 1) * n / 2);
        // the card's heads out of `parts` runs of 24 x n rows
        let heads = |parts: usize, n: usize| -> Vec<(usize, usize)> { (0..parts).map(|p| ((p * HEADS + c * NH) * n, (p * HEADS + (c + 1) * NH) * n)).collect() };
        let mut blocks = vec![];
        for b in 0..BLOCKS {
            let n = |t: &str| format!("blk.{b}.{t}");
            let w = |t: &str| format!("blk.{b}.{t}.weight");
            let rows = |t: &str, k: usize, rows: usize, rs: &[(usize, usize)]| s.mat(&w(t), k, rows, rs, 0, k);
            let cols = |t: &str, k: usize| s.mat(&w(t), k, DIM, &[(0, DIM)], half(k).0, half(k).1);
            let conn = |kind: &str| -> R<Conn> {
                let m = s.vec(&w(&format!("hc_{kind}_mix")), STREAMS * STREAMS)?;
                if (0..9).any(|i| i % 4 != 0 && m[i] != 0.0) {
                    return Err(format!("blk.{b}.hc_{kind}_mix: not diagonal"));
                }
                Ok(Conn { read: dev(&s.vec(&w(&format!("hc_{kind}_read")), STREAMS)?)?, write: dev(&s.vec(&w(&format!("hc_{kind}_write")), STREAMS)?)?, keep: dev(&[m[0], m[4], m[8]])? })
            };
            let mix = if s.find(&n("ssm_a.weight")).is_some() {
                let mut inp = rows("attn_q", DIM, HEADS * DK, &heads(1, DK))?;
                inp.extend(rows("attn_k", DIM, HH * HEADS * DK, &heads(HH, DK))?);
                inp.extend(rows("attn_v", DIM, HH * HEADS * DV, &heads(HH, DV))?);
                inp.extend(rows("attn_gate", DIM, HEADS * DV, &heads(1, DV))?);
                inp.extend(rows("ssm_alpha", DIM, HEADS, &heads(1, 1))?);
                inp.extend(rows("ssm_beta", DIM, HH * HEADS, &heads(HH, 1))?);
                let conv = bfs(s.vec(&w("ssm_conv1d"), 4 * 2 * CH)?);
                let (kq, kk) = (HEADS * DK, HH * HEADS * DK);
                let cut: Vec<f32> = [(0, heads(1, DK)), (kq, heads(HH, DK)), (kq + kk, heads(HH, DV))].iter().flat_map(|(o, r)| r.iter().flat_map(|r| conv[4 * (o + r.0)..4 * (o + r.1)].to_vec()).collect::<Vec<_>>()).collect();
                let h = half(HEADS);
                Mix::Gdp {
                    inp: dev(&inp)?,
                    out: dev(&cols("attn_output", HEADS * DV)?)?,
                    conv: dev(&cut)?,
                    a: dev(&s.vec(&w("ssm_a"), HEADS)?[h.0..h.1])?,
                    dt: dev(&s.vec(&n("ssm_dt.bias"), HEADS)?[h.0..h.1])?,
                    norm: dev(&bfs(s.vec(&w("ssm_norm"), HEADS * DV)?)[h.0 * DV..h.1 * DV])?,
                }
            } else {
                let mut kv = rows("attn_k", DIM, AD, &[(0, AD)])?;
                kv.extend(rows("attn_v", DIM, AD, &[(0, AD)])?);
                kv.extend(rows("indexer.attn_k", DIM, ID, &[(0, ID)])?);
                let pair = |t: &str, len| -> R<[Fb; 2]> { Ok([dev(&bfs(s.vec(&w(t), len)?))?, dev(&bfs(s.vec(&n(&format!("{t}.bias")), len)?))?]) };
                Mix::Dsa {
                    q: dev(&rows("attn_q", DIM, AHEADS * AD, &[half(AHEADS * AD)])?)?,
                    kv: dev(&kv)?,
                    out: dev(&cols("attn_output", AHEADS * AD)?)?,
                    iq: dev(&rows("indexer.attn_q_b", DIM, IHEADS * ID, &[(0, IHEADS * ID)])?)?,
                    iw: dev(&rows("indexer.proj", DIM, IHEADS, &[(0, IHEADS)])?)?,
                    kn: pair("indexer.k_norm", ID)?,
                    qn: pair("indexer.q_norm", DIM)?,
                }
            };
            let moe = s.find(&w("ffn_gate_inp")).is_some();
            let ffn = if moe || s.find(&w("ffn_up")).is_some() {
                let (up, down, inter) = if moe { ("ffn_up_shexp", "ffn_down_shexp", INTER) } else { ("ffn_up", "ffn_down", 12288) };
                Some(Ffn {
                    conn: conn("ffn")?,
                    norm: dev(&bfs(s.vec(&w("ffn_norm"), DIM)?))?,
                    inter: inter / 2,
                    up: dev(&rows(up, DIM, inter, &[half(inter)])?)?,
                    down: dev(&cols(down, inter)?)?,
                    moe: if moe {
                        Some(Moe {
                            read: dev(&s.vec(&w("hc_moe_read"), STREAMS)?)?,
                            pre: dev(&bfs(s.vec(&w("ffn_pre_exp_norm"), DIM)?))?,
                            gate: dev(&rows("ffn_gate_inp", DIM, EXPERTS, &[(0, EXPERTS)])?)?,
                            bias: dev(&s.vec(&n("exp_probs_b.bias"), EXPERTS)?)?,
                            down: dev(&rows("ffn_latent_down", DIM, LATENT, &[(0, LATENT)])?)?,
                            norm: dev(&bfs(s.vec(&w("ffn_routed_norm"), LATENT)?))?,
                            up: dev(&rows("ffn_latent_up", LATENT, DIM, &[(0, DIM)])?)?,
                        })
                    } else {
                        None
                    },
                })
            } else {
                None
            };
            blocks.push(Block { conn: conn("attn")?, norm: dev(&bfs(s.vec(&w("attn_norm"), DIM)?))?, mix, ffn });
        }
        Ok(Card {
            blocks,
            head_read: dev(&s.vec("hc_head_read.weight", STREAMS)?)?,
            head_norm: dev(&bfs(s.vec("output_norm.weight", DIM)?))?,
            head: dev(&s.mat("output.weight", DIM, VOCAB, &[half(VOCAB)], 0, DIM)?)?,
        })
    }
}

/// Where the other card's addends arrive: this card's memory over NVLink, else the host's.
enum Rx {
    Card(DeviceBuffer<i32>),
    Host(PinnedHost<i32>),
}
impl Rx {
    fn ptr(&mut self) -> *mut f32 {
        match self {
            Rx::Card(b) => b.as_mut_ptr().cast(),
            Rx::Host(b) => b.as_mut_slice().as_mut_ptr().cast(),
        }
    }
}
/// One card's part of a conversation: recurrence states and attention caches, and the buffers a token passes through.
struct Side {
    gdp: Vec<Option<(Fb, Fb)>>,
    dsa: Vec<Option<(Wb, Wb, Wb)>>,
    /// position and number of the token
    step: DeviceBuffer<i32>,
    h: Fb,
    x: Fb,
    u: Fb,
    o: Fb,
    part: Fb,
    rx: Rx,
    logit: Fb,
    ids: DeviceBuffer<i32>,
    w: Fb,
    lat: Fb,
    slot: DeviceBuffer<i32>,
    ea: Fb,
    ep: Fb,
    ye: Fb,
    yn: Fb,
    r: Fb,
    iq: Fb,
    iw: Fb,
    score: Fb,
    sel: DeviceBuffer<i32>,
    aw: Fb,
    ap: Fb,
    head: Fb,
    head_h: PinnedHost<f32>,
    taps_h: PinnedHost<f32>,
}
/// What a captured graph is good for: positions below `bound` (all of them on the same side of `DSA_TOPK`), with the head, with taps.
#[derive(Clone, Copy, PartialEq)]
struct Key {
    bound: usize,
    head: bool,
    taps: bool,
}
pub struct State {
    /// dropped before the buffers they use
    graphs: Vec<(Key, [Graph; 2])>,
    side: [Side; 2],
    emb: PinnedHost<f32>,
    step_h: PinnedHost<i32>,
    /// per MoE layer: the routing, the experts' input, the CPU's share; `told` / `ready`: the number of the token they belong to
    ids_h: PinnedHost<i32>,
    w_h: PinnedHost<f32>,
    lat_h: PinnedHost<f32>,
    miss_h: PinnedHost<f32>,
    told: PinnedHost<i32>,
    ready: PinnedHost<i32>,
    late: PinnedHost<i32>,
    cap: usize,
    pub pos: usize,
    /// experts used / of those computed on the CPU
    pub used: [usize; 2],
    /// seconds spent launching, waiting for routings, computing experts, waiting for the end of tokens, on the tier
    pub time: [f64; 5],
    /// the three streams after each block (both cards'), when asked for
    pub taps: Option<Vec<[Vec<f32>; 2]>>,
}
fn atom(p: &PinnedHost<i32>, i: usize) -> &AtomicI32 {
    // SAFETY: i is checked by the slice; the cards access the word with plain 32-bit loads and stores
    unsafe { AtomicI32::from_ptr(p.as_slice()[i..].as_ptr() as *mut i32) }
}

impl<'a> Nemo<'a> {
    /// `uses`: what `uses()` returned in an earlier run, to start with the right experts in VRAM (may be empty).
    pub fn load(files: &'a [GgufFile], devs: [i32; 2], uses: &[f32]) -> R<Self> {
        let s = Src(files);
        if files.iter().find_map(|f| f.meta_str("general.architecture")) != Some("nemochonk") {
            return Err("not a nemochonk GGUF".into());
        }
        if files.iter().any(|f| f.metadata.contains_key("nemochonk.ssm.decay_lower_bound")) {
            return Err("nemochonk.ssm.decay_lower_bound is not supported".into());
        }
        cu::set_device(devs[0]).map_err(e)?;
        let peer = cu::peer_link(devs).map_err(e)?;
        let load = |c: usize| -> R<Card> {
            cu::set_device(devs[c]).map_err(e)?;
            Card::load(&s, c)
        };
        let (c0, c1) = std::thread::scope(|t| {
            let h = t.spawn(|| load(1));
            (load(0), h.join().unwrap())
        });
        let cards = [c0?, c1?];
        let moe: Vec<usize> = (0..BLOCKS).filter(|&b| cards[0].blocks[b].ffn.as_ref().is_some_and(|f| f.moe.is_some())).collect();
        let sb = k::slot_bytes(FF);
        let mut slots = moe.len() * EXPERTS;
        // WM_NEMO_CARD_MIB: as if the cards had this much memory
        let card = std::env::var("WM_NEMO_CARD_MIB").ok().and_then(|v| v.parse::<usize>().ok()).map(|v| v << 20);
        for d in devs {
            cu::set_device(d).map_err(e)?;
            let (free, total) = cu::mem_info();
            slots = slots.min(free.saturating_sub(card.map_or(0, |c| total.saturating_sub(c)) + RESERVE) / sb);
        }
        if let Some(n) = std::env::var("WM_NEMO_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()) {
            slots = slots.min(n);
        }
        let tier = tier::Tier::load(&s, &moe, devs, slots, uses)?;
        let pool = [tier.vram[0].as_ptr() as usize, tier.vram[1].as_ptr() as usize];
        Ok(Nemo { files, devs, peer, cards, moe, tier: Mutex::new(tier), pool, slots })
    }
    pub fn describe(&self) -> String {
        format!("NemoChonk on cards {:?}, {}; {} of {} experts in VRAM", self.devs, if self.peer { "NVLink" } else { "exchange through the host" }, self.slots, self.moe.len() * EXPERTS)
    }
    /// An empty conversation of up to `cap` tokens.
    pub fn new_state(&self, cap: usize) -> R<State> {
        let side = |c: usize| -> R<Side> {
            cu::set_device(self.devs[c]).map_err(e)?;
            let u16z = |n: usize| dev(&vec![0u16; n]);
            let gdp = |b: &Block| matches!(b.mix, Mix::Gdp { .. });
            Ok(Side {
                gdp: self.cards[c].blocks.iter().map(|b| if gdp(b) { Ok(Some((zeros(3 * CH)?, zeros(NH * DV * DK)?))) } else { Ok(None) }).collect::<R<_>>()?,
                dsa: self.cards[c].blocks.iter().map(|b| if gdp(b) { Ok(None) } else { Ok(Some((u16z(cap * AD)?, u16z(cap * AD)?, u16z(cap * ID)?))) }).collect::<R<_>>()?,
                step: dev(&[0i32; 2])?,
                h: zeros(STREAMS * DIM)?,
                x: zeros(DIM)?,
                u: zeros((CH + NH * (DV + 1 + HH)).max(NA * AD).max(12288 / 2))?,
                o: zeros((NH * DV).max(NA * AD))?,
                part: zeros(DIM)?,
                rx: if self.peer {
                    Rx::Card(dev(&vec![-1i32; 2 * DIM])?)
                } else {
                    let mut h = PinnedHost::new(2 * DIM).map_err(e)?;
                    h.as_mut_slice().fill(-1);
                    Rx::Host(h)
                },
                logit: zeros(EXPERTS)?,
                ids: dev(&[0i32; TOP])?,
                w: zeros(TOP)?,
                lat: zeros(LATENT)?,
                slot: dev(&[-1i32; TOP])?,
                ea: zeros(TOP * FF)?,
                ep: zeros(TOP * LATENT)?,
                ye: zeros(LATENT)?,
                yn: zeros(LATENT)?,
                r: zeros(DIM)?,
                iq: zeros(DIM.max(2 * AD + ID))?,
                iw: zeros(IHEADS)?,
                score: zeros(cap.max(DSA_TOPK))?,
                sel: dev(&[0i32; DSA_TOPK])?,
                aw: zeros(NA * DSA_TOPK)?,
                ap: zeros(NA * PARTS * (AD + 2))?,
                head: zeros(VOCAB / 2)?,
                head_h: PinnedHost::new(VOCAB / 2).map_err(e)?,
                taps_h: PinnedHost::new(BLOCKS * STREAMS * DIM).map_err(e)?,
            })
        };
        let side = [side(0)?, side(1)?];
        let flags = |n: usize| -> R<PinnedHost<i32>> {
            let mut h = PinnedHost::new(n).map_err(e)?;
            h.as_mut_slice().fill(0);
            Ok(h)
        };
        let m = self.moe.len();
        Ok(State {
            graphs: vec![],
            side,
            emb: PinnedHost::new(STREAMS * DIM).map_err(e)?,
            step_h: flags(2)?,
            ids_h: flags(m * TOP)?,
            w_h: PinnedHost::new(m * TOP).map_err(e)?,
            lat_h: PinnedHost::new(m * LATENT).map_err(e)?,
            miss_h: PinnedHost::new(m * LATENT).map_err(e)?,
            told: flags(m)?,
            ready: flags(m)?,
            late: flags(1)?,
            cap,
            pos: 0,
            used: [0; 2],
            time: [0.0; 5],
            taps: None,
        })
    }
    /// Experts copied into VRAM since loading.
    pub fn copies(&self) -> usize {
        self.tier.lock().unwrap().copies
    }
    pub fn uses(&self) -> Vec<f32> {
        self.tier.lock().unwrap().uses()
    }
    /// From now on at most `n` experts in VRAM.
    pub fn limit(&mut self, n: usize) -> R<()> {
        self.slots = self.slots.min(n);
        self.tier.lock().unwrap().limit(n)
    }
    /// Experts that would fit on cards of `mib` MiB.
    pub fn slots_for(&self, mib: usize) -> R<usize> {
        let mut n = self.slots;
        for c in 0..2 {
            self.on(c)?;
            let (free, total) = cu::mem_info();
            // free now + this pool = free before it was made
            n = n.min((free + self.slots * k::slot_bytes(FF)).saturating_sub(total.saturating_sub(mib << 20) + RESERVE) / k::slot_bytes(FF));
        }
        Ok(n)
    }
    fn on(&self, c: usize) -> R<()> {
        cu::set_device(self.devs[c]).map_err(e)
    }
    /// The graph of card `c`: every kernel of one token.
    fn capture(&self, st: &mut State, c: usize, key: Key, table: *const i32) -> R<Graph> {
        self.on(c)?;
        cu::capture_begin().map_err(e)?;
        let r = self.body(st, c, key, table);
        let g = cu::capture_end().map_err(e);
        r?;
        g
    }
    fn body(&self, st: &mut State, c: usize, key: Key, table: *const i32) -> R<()> {
        let (cd, d, t) = (&self.cards[c], DIM as i32, 1);
        let (a, b) = st.side.split_at_mut(1);
        let (s, other) = if c == 0 { (&mut a[0], &mut b[0]) } else { (&mut b[0], &mut a[0]) };
        let (rx, tx, late) = (s.rx.ptr(), other.rx.ptr(), st.late.as_slice().as_ptr() as *mut i32);
        // exchanges take the two places in turn; a token has an even number of them
        let mut turn = 0;
        let mut place = || {
            turn ^= 1;
            unsafe { (tx.add(turn * DIM), rx.add(turn * DIM)) }
        };
        cu::copy_h2d_async(&mut s.h, &st.emb, 0, STREAMS * DIM).map_err(e)?;
        cu::copy_h2d_async(&mut s.step, &st.step_h, 0, 2).map_err(e)?;
        let (step, h, x, u, o, part) = (s.step.as_ptr(), s.h.as_mut_ptr(), s.x.as_mut_ptr(), s.u.as_mut_ptr(), s.o.as_mut_ptr(), s.part.as_mut_ptr());
        let mut m = 0;
        for b in 0..BLOCKS {
            let bl = &cd.blocks[b];
            let moe = bl.ffn.as_ref().and_then(|f| f.moe.as_ref());
            // SAFETY: all buffers belong to the engine or the state, which keep them as long as the graph; the sizes are the kernels'
            unsafe {
                if let Some(q) = moe {
                    let host = |p: &PinnedHost<f32>, n: usize| (p.as_slice().as_ptr() as *mut f32).add(m * n);
                    k::read(h, q.read.as_ptr(), q.pre.as_ptr(), x, t, EPS).map_err(e)?;
                    k::matvec(q.gate.as_ptr(), x, s.logit.as_mut_ptr(), EXPERTS as i32, d, t, 0).map_err(e)?;
                    k::matvec(q.down.as_ptr(), x, s.lat.as_mut_ptr(), LATENT as i32, d, t, 1).map_err(e)?;
                    k::route(s.logit.as_ptr(), q.bias.as_ptr(), s.ids.as_mut_ptr(), s.w.as_mut_ptr(), t).map_err(e)?;
                    let (ids_h, told) = ((st.ids_h.as_slice().as_ptr() as *mut i32).add(m * TOP), (st.told.as_slice().as_ptr() as *mut i32).add(m));
                    k::lookup(s.ids.as_ptr(), s.w.as_ptr(), s.lat.as_ptr(), step, table.add(m * EXPERTS), s.slot.as_mut_ptr(), t, (c == 0) as i32, ids_h, host(&st.w_h, TOP), host(&st.lat_h, LATENT), told).map_err(e)?;
                    k::experts(self.pool[c] as *const u8, k::slot_bytes(FF), s.slot.as_ptr(), s.w.as_ptr(), s.lat.as_ptr(), s.ea.as_mut_ptr(), s.ep.as_mut_ptr(), s.ye.as_mut_ptr(), FF as i32, t).map_err(e)?;
                }
                k::read(h, bl.conn.read.as_ptr(), bl.norm.as_ptr(), x, t, EPS).map_err(e)?;
                match &bl.mix {
                    Mix::Gdp { inp, out, conv, a, dt, norm } => {
                        let (cst, state) = s.gdp[b].as_mut().unwrap();
                        k::matvec(inp.as_ptr(), x, u, (CH + NH * (DV + 1 + HH)) as i32, d, t, 1).map_err(e)?;
                        let (gate, alpha) = (u.add(CH), u.add(CH + NH * DV));
                        k::gdp(u, conv.as_ptr(), cst.as_mut_ptr(), null_mut(), alpha, alpha.add(NH), a.as_ptr(), dt.as_ptr(), state.as_mut_ptr(), null_mut(), gate, norm.as_ptr(), o, NH as i32, t, EPS).map_err(e)?;
                        k::matvec(out.as_ptr(), o, part, d, (NH * DV) as i32, t, 0).map_err(e)?;
                    }
                    Mix::Dsa { q, kv, out, iq, iw, kn, qn } => {
                        let (keys, vals, ik) = s.dsa[b].as_mut().unwrap();
                        let (iqb, top, bound) = (s.iq.as_mut_ptr(), DSA_TOPK as i32, key.bound as i32);
                        k::matvec(kv.as_ptr(), x, iqb, (2 * AD + ID) as i32, d, t, 1).map_err(e)?;
                        k::put(iqb, keys.as_mut_ptr(), step, AD as i32, AD as i32).map_err(e)?;
                        k::put(iqb.add(AD), vals.as_mut_ptr(), step, AD as i32, AD as i32).map_err(e)?;
                        k::layer_norm(iqb.add(2 * AD), kn[0].as_ptr(), kn[1].as_ptr(), o, ID as i32, t, LN_EPS).map_err(e)?;
                        k::put(o, ik.as_mut_ptr(), step, ID as i32, ID as i32).map_err(e)?;
                        let sparse = key.bound > DSA_TOPK;
                        if sparse {
                            k::layer_norm(x, qn[0].as_ptr(), qn[1].as_ptr(), iqb, d, t, LN_EPS).map_err(e)?;
                            k::matvec(iq.as_ptr(), iqb, u, (IHEADS * ID) as i32, d, t, 1).map_err(e)?;
                            k::matvec(iw.as_ptr(), x, s.iw.as_mut_ptr(), IHEADS as i32, d, t, 1).map_err(e)?;
                            k::select(u, s.iw.as_ptr(), ik.as_ptr(), s.score.as_mut_ptr(), st.cap.max(DSA_TOPK) as i32, s.sel.as_mut_ptr(), step, bound, t, top).map_err(e)?;
                        }
                        k::matvec(q.as_ptr(), x, u, (NA * AD) as i32, d, t, 1).map_err(e)?;
                        k::attn(u, keys.as_ptr(), vals.as_ptr(), if sparse { s.sel.as_ptr() } else { null() }, s.aw.as_mut_ptr(), top, s.ap.as_mut_ptr(), PARTS as i32, o, NA as i32, step, bound, t, top).map_err(e)?;
                        k::matvec(out.as_ptr(), o, part, d, (NA * AD) as i32, t, 0).map_err(e)?;
                    }
                }
                let (to, from) = place();
                k::xwrite(h, part, to, from, late, null(), bl.conn.keep.as_ptr(), bl.conn.write.as_ptr(), t).map_err(e)?;
                if let Some(f) = &bl.ffn {
                    let n = f.inter as i32;
                    k::read(h, f.conn.read.as_ptr(), f.norm.as_ptr(), x, t, EPS).map_err(e)?;
                    k::matvec(f.up.as_ptr(), x, u, n, d, t, 1).map_err(e)?;
                    k::relu2(u, n * t).map_err(e)?;
                    k::matvec(f.down.as_ptr(), u, part, d, n, t, 0).map_err(e)?;
                    if let Some(q) = moe {
                        let (to, from) = place();
                        k::gather(s.ye.as_ptr(), to, from, late, s.slot.as_ptr(), step, st.ready.as_slice().as_ptr().add(m), st.miss_h.as_slice().as_ptr().add(m * LATENT), q.norm.as_ptr(), s.yn.as_mut_ptr(), t, EPS).map_err(e)?;
                        k::matvec(q.up.as_ptr(), s.yn.as_ptr(), s.r.as_mut_ptr(), d, LATENT as i32, t, 1).map_err(e)?;
                        m += 1;
                    }
                    let (to, from) = place();
                    k::xwrite(h, part, to, from, late, if moe.is_some() { s.r.as_ptr() } else { null() }, f.conn.keep.as_ptr(), f.conn.write.as_ptr(), t).map_err(e)?;
                }
            }
            if key.taps {
                cu::copy_d2h_async(&s.taps_h, b * STREAMS * DIM, &s.h, STREAMS * DIM).map_err(e)?;
            }
        }
        if key.head {
            unsafe {
                k::read(h, cd.head_read.as_ptr(), cd.head_norm.as_ptr(), x, t, EPS).map_err(e)?;
                k::matvec(cd.head.as_ptr(), x, s.head.as_mut_ptr(), (VOCAB / 2) as i32, d, t, 0).map_err(e)?;
            }
            cu::copy_d2h_async(&s.head_h, 0, &s.head, VOCAB / 2).map_err(e)?;
        }
        assert_eq!(turn, 0, "an odd number of exchanges");
        Ok(())
    }
    /// The host's part of a running token: follow the routings, compute what has no slot. Returns the experts it computed.
    fn serve(&self, st: &mut State, tier: &mut tier::Tier, seq: i32) -> R<Vec<usize>> {
        let mut cold = vec![];
        for m in 0..self.moe.len() {
            let t0 = Instant::now();
            let mut n = 0u32;
            while atom(&st.told, m).load(Acquire) != seq {
                std::hint::spin_loop();
                n += 1;
                if n % 65536 == 0 && t0.elapsed().as_secs() >= 5 {
                    return Err(format!("no routing from MoE layer {m} within 5 s"));
                }
            }
            let t1 = Instant::now();
            let mut ex = vec![];
            for j in 0..TOP {
                let x = m * EXPERTS + st.ids_h.as_slice()[m * TOP + j] as usize;
                if tier.used(x) < 0 {
                    ex.push((tier.ram(x), st.w_h.as_slice()[m * TOP + j]));
                    cold.push(x);
                }
            }
            if !ex.is_empty() {
                unsafe { tier.cpu.experts(&ex, &st.lat_h.as_slice()[m * LATENT..][..LATENT], &mut st.miss_h.as_mut_slice()[m * LATENT..][..LATENT]) };
                atom(&st.ready, m).store(seq, Release);
            }
            st.time[1] += (t1 - t0).as_secs_f64();
            st.time[2] += t1.elapsed().as_secs_f64();
        }
        st.used[0] += self.moe.len() * TOP;
        st.used[1] += cold.len();
        Ok(cold)
    }
    /// Feed one token; its logits when `head` (else empty).
    pub fn forward(&self, st: &mut State, token: u32, head: bool) -> R<Vec<f32>> {
        if st.pos >= st.cap || token as usize >= VOCAB {
            return Err(format!("token {token} at position {} of {}", st.pos, st.cap));
        }
        let (emb, ty, _) = Src(self.files).raw("token_embd.weight")?;
        if ty != BF16 {
            return Err("token_embd.weight: not BF16".into());
        }
        let mut tier = self.tier.lock().unwrap();
        let t0 = Instant::now();
        tier.tick()?;
        let row = &emb[token as usize * DIM * 2..][..DIM * 2];
        for s in st.emb.as_mut_slice().chunks_mut(DIM) {
            s.iter_mut().zip(row.chunks_exact(2)).for_each(|(o, b)| *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16));
        }
        let n = st.pos + 1;
        let bound = if n <= DSA_TOPK { n.next_multiple_of(256) } else { n.next_multiple_of(4096).min(st.cap) };
        let key = Key { bound, head, taps: st.taps.is_some() };
        let seq = st.step_h.as_slice()[1] % i32::MAX + 1;
        st.step_h.as_mut_slice().copy_from_slice(&[st.pos as i32, seq]);
        if !st.graphs.iter().any(|g| g.0 == key) {
            st.graphs.retain(|g| g.0.bound == bound);
            let g = [self.capture(st, 0, key, tier.table())?, self.capture(st, 1, key, tier.table())?];
            st.graphs.push((key, g));
        }
        let t1 = Instant::now();
        let g = &st.graphs.iter().find(|g| g.0 == key).unwrap().1;
        for (c, g) in g.iter().enumerate() {
            self.on(c)?;
            g.launch().map_err(e)?;
        }
        st.time[0] += t1.elapsed().as_secs_f64();
        let cold = self.serve(st, &mut tier, seq);
        let t2 = Instant::now();
        if cold.is_err() {
            // let the cards run to their end
            (0..self.moe.len()).for_each(|m| atom(&st.ready, m).store(seq, Release));
        }
        for c in 0..2 {
            self.on(c)?;
            cu::stream_synchronize().map_err(e)?;
        }
        let cold = cold?;
        if atom(&st.late, 0).load(Acquire) != 0 {
            return Err("a card waited too long for the other one or for the CPU".into());
        }
        let t3 = Instant::now();
        cold.into_iter().try_for_each(|x| tier.promote(x))?;
        st.time[3] += (t3 - t2).as_secs_f64();
        st.time[4] += (t1 - t0).as_secs_f64() + t3.elapsed().as_secs_f64();
        if let Some(t) = &mut st.taps {
            *t = (0..BLOCKS).map(|b| [0, 1].map(|c| st.side[c].taps_h.as_slice()[b * STREAMS * DIM..][..STREAMS * DIM].to_vec())).collect();
        }
        st.pos += 1;
        Ok(if head { [st.side[0].head_h.as_slice(), st.side[1].head_h.as_slice()].concat() } else { vec![] })
    }
}
