//! NemoChonk on two cards, one token at a time (docs/NEMOCHONK.md, N2). The mathematics is `wm_ref::nemo`'s, the kernels are `wm_cuda::nemo`.
//!
//! Every matrix in front of heads or inner rows is split by rows, the matrix after them by columns: each card then holds one addend of the block's 3072 output
//! values, and the two are exchanged and summed (a + b is the same number on both cards, so their streams stay bitwise equal). An expert is split along its 4096
//! inner rows the same way. What has no useful split (router, latent projections, attention's one key / value head) runs on both cards.
//!
//! Router and experts read the streams before the block's mixer: the routing goes to the host first, the mixer is enqueued, and the host fills in the slots (and
//! computes experts that are not in VRAM) meanwhile.
use super::{e, R};
use std::ptr::{null, null_mut};
use wm_core::gguf::{GgufFile, TensorInfo};
use wm_cuda::{self as cu, nemo as k, DeviceBuffer, Event, PinnedHost};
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
    pool: DeviceBuffer<u8>,
}
pub struct Nemo<'a> {
    files: &'a [GgufFile],
    devs: [i32; 2],
    peer: bool,
    cards: [Card; 2],
    /// block of each MoE layer
    moe: Vec<usize>,
    /// slot of (MoE layer, expert) on both cards, -1: not in VRAM
    slot: Vec<i32>,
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
            pool: DeviceBuffer::new(0).map_err(e)?,
        })
    }
}

/// One card's part of a conversation: recurrence states and attention caches, and the buffers a token passes through.
struct Side {
    gdp: Vec<Option<(Fb, Fb)>>,
    dsa: Vec<Option<(Wb, Wb, Wb)>>,
    h: Fb,
    x: Fb,
    u: Fb,
    o: Fb,
    /// this card's addend, the other card's (two in turn: the other card writes the next one while this one is still being summed)
    part: Fb,
    other: [Fb; 2],
    y: Fb,
    logit: Fb,
    ids: DeviceBuffer<i32>,
    w: Fb,
    lat: Fb,
    slot: DeviceBuffer<i32>,
    ea: Fb,
    ep: Fb,
    ye: Fb,
    miss: Fb,
    r: Fb,
    iq: Fb,
    iw: Fb,
    score: Fb,
    sel: DeviceBuffer<i32>,
    aw: Fb,
    ap: Fb,
    head: Fb,
    sent: [Event; 2],
    stage: [PinnedHost<f32>; 2],
    head_h: PinnedHost<f32>,
}
pub struct State {
    side: [Side; 2],
    turn: usize,
    emb: PinnedHost<f32>,
    ids_h: PinnedHost<i32>,
    w_h: PinnedHost<f32>,
    lat_h: PinnedHost<f32>,
    routed: Event,
    slot_h: PinnedHost<i32>,
    miss_h: PinnedHost<f32>,
    cap: usize,
    pub pos: usize,
    /// experts used / of those computed on the CPU
    pub used: [usize; 2],
    /// the three streams after each block (both cards'), when asked for
    pub taps: Option<Vec<[Vec<f32>; 2]>>,
}

/// What to exchange: which addend, into which buffer.
#[derive(Clone, Copy)]
enum Sum {
    Mixer,
    Experts,
}

impl<'a> Nemo<'a> {
    pub fn load(files: &'a [GgufFile], devs: [i32; 2]) -> R<Self> {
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
        let mut cards = [c0?, c1?];
        let moe: Vec<usize> = (0..BLOCKS).filter(|&b| cards[0].blocks[b].ffn.as_ref().is_some_and(|f| f.moe.is_some())).collect();
        let sb = k::slot_bytes(FF);
        let mut slots = moe.len() * EXPERTS;
        for d in devs {
            cu::set_device(d).map_err(e)?;
            slots = slots.min(cu::mem_info().0.saturating_sub(RESERVE) / sb);
        }
        if let Some(n) = std::env::var("WM_NEMO_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()) {
            slots = slots.min(n);
        }
        // expert 0 of every layer, then expert 1, ...
        let mut slot = vec![-1i32; moe.len() * EXPERTS];
        (0..slots).for_each(|i| slot[i % moe.len() * EXPERTS + i / moe.len()] = i as i32);
        let (sr, mr) = (&s, &moe);
        std::thread::scope(|t| {
            let hs: Vec<_> = cards.iter_mut().enumerate().map(|(c, card)| t.spawn(move || fill(sr, mr, card, devs[c], c, slots))).collect();
            hs.into_iter().try_for_each(|h| h.join().unwrap())
        })?;
        Ok(Nemo { files, devs, peer, cards, moe, slot, slots })
    }
    pub fn describe(&self) -> String {
        format!("NemoChonk on cards {:?}, {}; {} of {} experts in VRAM", self.devs, if self.peer { "NVLink" } else { "exchange through the host" }, self.slots, self.slot.len())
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
                h: zeros(STREAMS * DIM)?,
                x: zeros(DIM)?,
                u: zeros((CH + NH * (DV + 1 + HH)).max(NA * AD).max(12288 / 2))?,
                o: zeros((NH * DV).max(NA * AD))?,
                part: zeros(DIM)?,
                other: [zeros(DIM)?, zeros(DIM)?],
                y: zeros(DIM)?,
                logit: zeros(EXPERTS)?,
                ids: dev(&[0i32; TOP])?,
                w: zeros(TOP)?,
                lat: zeros(LATENT)?,
                slot: dev(&[-1i32; TOP])?,
                ea: zeros(TOP * FF)?,
                ep: zeros(TOP * LATENT)?,
                ye: zeros(LATENT)?,
                miss: zeros(LATENT)?,
                r: zeros(DIM)?,
                iq: zeros(DIM.max(2 * AD + ID))?,
                iw: zeros(IHEADS)?,
                score: zeros(cap.max(DSA_TOPK))?,
                sel: dev(&[0i32; DSA_TOPK])?,
                aw: zeros(NA * DSA_TOPK)?,
                ap: zeros(NA * PARTS * (AD + 2))?,
                head: zeros(VOCAB / 2)?,
                sent: [Event::new().map_err(e)?, Event::new().map_err(e)?],
                stage: [PinnedHost::new(DIM).map_err(e)?, PinnedHost::new(DIM).map_err(e)?],
                head_h: PinnedHost::new(VOCAB / 2).map_err(e)?,
            })
        };
        let side = [side(0)?, side(1)?];
        cu::set_device(self.devs[0]).map_err(e)?;
        Ok(State {
            side,
            turn: 0,
            emb: PinnedHost::new(STREAMS * DIM).map_err(e)?,
            ids_h: PinnedHost::new(TOP).map_err(e)?,
            w_h: PinnedHost::new(TOP).map_err(e)?,
            lat_h: PinnedHost::new(LATENT).map_err(e)?,
            routed: Event::new().map_err(e)?,
            slot_h: PinnedHost::new(self.moe.len() * TOP).map_err(e)?,
            miss_h: PinnedHost::new(self.moe.len() * LATENT).map_err(e)?,
            cap,
            pos: 0,
            used: [0; 2],
            taps: None,
        })
    }
    fn on(&self, c: usize) -> R<()> {
        cu::set_device(self.devs[c]).map_err(e)
    }
    /// Both cards' addends to the other card, then the sum on each: `part` -> `y` (rounded) or `ye` -> `ye` (not rounded).
    fn exchange(&self, st: &mut State, what: Sum) -> R<()> {
        let t = st.turn;
        st.turn ^= 1;
        let n = if let Sum::Mixer = what { DIM } else { LATENT };
        for c in 0..2 {
            self.on(c)?;
            let (a, b) = st.side.split_at_mut(1);
            let (own, peer) = if c == 0 { (&mut a[0], &mut b[0]) } else { (&mut b[0], &mut a[0]) };
            let src = if let Sum::Mixer = what { own.part.slice(0, n) } else { own.ye.slice(0, n) };
            if self.peer {
                cu::copy_d2d_async(&mut peer.other[t].slice_mut(0, n), &src).map_err(e)?;
            } else {
                cu::copy_d2h_async(&own.stage[t], 0, &src, n).map_err(e)?;
            }
            own.sent[t].record().map_err(e)?;
        }
        for c in 0..2 {
            self.on(c)?;
            let (a, b) = st.side.split_at_mut(1);
            let (own, peer) = if c == 0 { (&mut a[0], &b[0]) } else { (&mut b[0], &a[0]) };
            peer.sent[t].wait().map_err(e)?;
            if !self.peer {
                cu::copy_h2d_async(&mut own.other[t], &peer.stage[t], 0, n).map_err(e)?;
            }
            let (src, dst, round) = if let Sum::Mixer = what { (own.part.as_ptr(), own.y.as_mut_ptr(), 1) } else { (own.ye.as_ptr(), own.ye.as_mut_ptr(), 0) };
            unsafe { k::sum(src, own.other[t].as_ptr(), dst, n as i32, round) }.map_err(e)?;
        }
        Ok(())
    }
    /// Routing and the experts' input, sent to the host from card 0.
    fn route(&self, st: &mut State, b: usize) -> R<()> {
        for c in 0..2 {
            self.on(c)?;
            let (m, s) = (self.cards[c].blocks[b].ffn.as_ref().unwrap().moe.as_ref().unwrap(), &mut st.side[c]);
            unsafe {
                k::read(s.h.as_ptr(), m.read.as_ptr(), m.pre.as_ptr(), s.x.as_mut_ptr(), 1, EPS).map_err(e)?;
                k::matvec(m.gate.as_ptr(), s.x.as_ptr(), s.logit.as_mut_ptr(), EXPERTS as i32, DIM as i32, 1, 0).map_err(e)?;
                k::matvec(m.down.as_ptr(), s.x.as_ptr(), s.lat.as_mut_ptr(), LATENT as i32, DIM as i32, 1, 1).map_err(e)?;
                k::route(s.logit.as_ptr(), m.bias.as_ptr(), s.ids.as_mut_ptr(), s.w.as_mut_ptr(), 1).map_err(e)?;
            }
            if c == 0 {
                cu::copy_d2h_async(&st.ids_h, 0, &s.ids, TOP).map_err(e)?;
                cu::copy_d2h_async(&st.w_h, 0, &s.w, TOP).map_err(e)?;
                cu::copy_d2h_async(&st.lat_h, 0, &s.lat, LATENT).map_err(e)?;
                st.routed.record().map_err(e)?;
            }
        }
        Ok(())
    }
    fn mixer(&self, st: &mut State, b: usize) -> R<()> {
        let pos = st.pos;
        for c in 0..2 {
            self.on(c)?;
            let (bl, s) = (&self.cards[c].blocks[b], &mut st.side[c]);
            let d = DIM as i32;
            unsafe {
                k::read(s.h.as_ptr(), bl.conn.read.as_ptr(), bl.norm.as_ptr(), s.x.as_mut_ptr(), 1, EPS).map_err(e)?;
                let x = s.x.as_ptr();
                match &bl.mix {
                    Mix::Gdp { inp, out, conv, a, dt, norm } => {
                        let (cst, state) = s.gdp[b].as_mut().unwrap();
                        let u = s.u.as_mut_ptr();
                        k::matvec(inp.as_ptr(), x, u, (CH + NH * (DV + 1 + HH)) as i32, d, 1, 1).map_err(e)?;
                        let (gate, alpha) = (u.add(CH), u.add(CH + NH * DV));
                        k::gdp(u, conv.as_ptr(), cst.as_mut_ptr(), null_mut(), alpha, alpha.add(NH), a.as_ptr(), dt.as_ptr(), state.as_mut_ptr(), null_mut(), gate, norm.as_ptr(), s.o.as_mut_ptr(), NH as i32, 1, EPS).map_err(e)?;
                        k::matvec(out.as_ptr(), s.o.as_ptr(), s.part.as_mut_ptr(), d, (NH * DV) as i32, 1, 0).map_err(e)?;
                    }
                    Mix::Dsa { q, kv, out, iq, iw, kn, qn } => {
                        let (keys, vals, ik) = s.dsa[b].as_mut().unwrap();
                        k::matvec(kv.as_ptr(), x, s.iq.as_mut_ptr(), (2 * AD + ID) as i32, d, 1, 1).map_err(e)?;
                        k::put(s.iq.as_ptr(), keys.as_mut_ptr().add(pos * AD), AD as i32).map_err(e)?;
                        k::put(s.iq.as_ptr().add(AD), vals.as_mut_ptr().add(pos * AD), AD as i32).map_err(e)?;
                        k::layer_norm(s.iq.as_ptr().add(2 * AD), kn[0].as_ptr(), kn[1].as_ptr(), s.o.as_mut_ptr(), ID as i32, 1, LN_EPS).map_err(e)?;
                        k::put(s.o.as_ptr(), ik.as_mut_ptr().add(pos * ID), ID as i32).map_err(e)?;
                        let sparse = pos + 1 > DSA_TOPK;
                        if sparse {
                            k::layer_norm(x, qn[0].as_ptr(), qn[1].as_ptr(), s.iq.as_mut_ptr(), d, 1, LN_EPS).map_err(e)?;
                            k::matvec(iq.as_ptr(), s.iq.as_ptr(), s.u.as_mut_ptr(), (IHEADS * ID) as i32, d, 1, 1).map_err(e)?;
                            k::matvec(iw.as_ptr(), x, s.iw.as_mut_ptr(), IHEADS as i32, d, 1, 1).map_err(e)?;
                            k::select(s.u.as_ptr(), s.iw.as_ptr(), ik.as_ptr(), s.score.as_mut_ptr(), st.cap.max(DSA_TOPK) as i32, s.sel.as_mut_ptr(), pos as i32, 1, DSA_TOPK as i32).map_err(e)?;
                        }
                        k::matvec(q.as_ptr(), x, s.u.as_mut_ptr(), (NA * AD) as i32, d, 1, 1).map_err(e)?;
                        k::attn(s.u.as_ptr(), keys.as_ptr(), vals.as_ptr(), if sparse { s.sel.as_ptr() } else { null() }, s.aw.as_mut_ptr(), DSA_TOPK as i32, s.ap.as_mut_ptr(), PARTS as i32, s.o.as_mut_ptr(), NA as i32, pos as i32, 1, DSA_TOPK as i32).map_err(e)?;
                        k::matvec(out.as_ptr(), s.o.as_ptr(), s.part.as_mut_ptr(), d, (NA * AD) as i32, 1, 0).map_err(e)?;
                    }
                }
            }
        }
        self.exchange(st, Sum::Mixer)?;
        for c in 0..2 {
            self.on(c)?;
            let (bl, s) = (&self.cards[c].blocks[b], &mut st.side[c]);
            unsafe { k::write(s.h.as_mut_ptr(), s.y.as_ptr(), null(), bl.conn.keep.as_ptr(), bl.conn.write.as_ptr(), 1) }.map_err(e)?;
        }
        Ok(())
    }
    /// The routed experts of MoE layer `m`: each card's halves of those in VRAM, the rest on the CPU; their sum, normalised and projected, in `r`.
    fn experts(&self, st: &mut State, m: usize) -> R<()> {
        let b = self.moe[m];
        st.routed.synchronize().map_err(e)?;
        let mut cold = vec![];
        for j in 0..TOP {
            let x = st.ids_h.as_slice()[j] as usize;
            let s = self.slot[m * EXPERTS + x];
            st.slot_h.as_mut_slice()[m * TOP + j] = s;
            if s < 0 {
                cold.push((x, st.w_h.as_slice()[j]));
            }
        }
        st.used[0] += TOP;
        st.used[1] += cold.len();
        for c in 0..2 {
            self.on(c)?;
            let s = &mut st.side[c];
            cu::copy_h2d_async(&mut s.slot, &st.slot_h, m * TOP, TOP).map_err(e)?;
            unsafe { k::experts(self.cards[c].pool.as_ptr(), k::slot_bytes(FF), s.slot.as_ptr(), s.w.as_ptr(), s.lat.as_ptr(), s.ea.as_mut_ptr(), s.ep.as_mut_ptr(), s.ye.as_mut_ptr(), FF as i32, 1) }.map_err(e)?;
        }
        self.exchange(st, Sum::Experts)?;
        if !cold.is_empty() {
            let src = Src(self.files);
            let (w1, w2) = (src.raw(&format!("blk.{b}.ffn_up_exps.weight"))?.0, src.raw(&format!("blk.{b}.ffn_down_exps.weight"))?.0);
            let n = w1.len() / EXPERTS;
            let y = &mut st.miss_h.as_mut_slice()[m * LATENT..][..LATENT];
            y.fill(0.0);
            for (x, w) in cold.iter().copied() {
                y.iter_mut().zip(rf::expert(&w1[x * n..][..n], &w2[x * n..][..n], st.lat_h.as_slice())).for_each(|(y, v)| *y += v * w);
            }
        }
        for c in 0..2 {
            self.on(c)?;
            let (moe, s) = (self.cards[c].blocks[b].ffn.as_ref().unwrap().moe.as_ref().unwrap(), &mut st.side[c]);
            unsafe {
                if !cold.is_empty() {
                    cu::copy_h2d_async(&mut s.miss, &st.miss_h, m * LATENT, LATENT).map_err(e)?;
                    k::sum(s.ye.as_ptr(), s.miss.as_ptr(), s.ye.as_mut_ptr(), LATENT as i32, 0).map_err(e)?;
                }
                k::rms(s.ye.as_ptr(), moe.norm.as_ptr(), s.miss.as_mut_ptr(), LATENT as i32, 1, EPS).map_err(e)?;
                k::matvec(moe.up.as_ptr(), s.miss.as_ptr(), s.r.as_mut_ptr(), DIM as i32, LATENT as i32, 1, 1).map_err(e)?;
            }
        }
        Ok(())
    }
    fn ffn(&self, st: &mut State, b: usize) -> R<()> {
        let f = |c: usize| self.cards[c].blocks[b].ffn.as_ref().unwrap();
        for c in 0..2 {
            self.on(c)?;
            let (f, s) = (f(c), &mut st.side[c]);
            let n = f.inter as i32;
            unsafe {
                k::read(s.h.as_ptr(), f.conn.read.as_ptr(), f.norm.as_ptr(), s.x.as_mut_ptr(), 1, EPS).map_err(e)?;
                k::matvec(f.up.as_ptr(), s.x.as_ptr(), s.u.as_mut_ptr(), n, DIM as i32, 1, 1).map_err(e)?;
                k::relu2(s.u.as_mut_ptr(), n).map_err(e)?;
                k::matvec(f.down.as_ptr(), s.u.as_ptr(), s.part.as_mut_ptr(), DIM as i32, n, 1, 0).map_err(e)?;
            }
        }
        self.exchange(st, Sum::Mixer)?;
        for c in 0..2 {
            self.on(c)?;
            let (f, s) = (f(c), &mut st.side[c]);
            // the reference adds the shared expert to the routed ones: u = routed, v = shared
            let (u, v) = if f.moe.is_some() { (s.r.as_ptr(), s.y.as_ptr()) } else { (s.y.as_ptr(), null()) };
            unsafe { k::write(s.h.as_mut_ptr(), u, v, f.conn.keep.as_ptr(), f.conn.write.as_ptr(), 1) }.map_err(e)?;
        }
        Ok(())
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
        let row = &emb[token as usize * DIM * 2..][..DIM * 2];
        for s in st.emb.as_mut_slice().chunks_mut(DIM) {
            s.iter_mut().zip(row.chunks_exact(2)).for_each(|(o, b)| *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16));
        }
        for c in 0..2 {
            self.on(c)?;
            cu::copy_h2d_async(&mut st.side[c].h, &st.emb, 0, STREAMS * DIM).map_err(e)?;
        }
        if let Some(t) = &mut st.taps {
            t.clear();
        }
        let mut m = 0;
        for b in 0..BLOCKS {
            let ffn = self.cards[0].blocks[b].ffn.as_ref();
            let moe = ffn.is_some_and(|f| f.moe.is_some());
            if moe {
                self.route(st, b)?;
            }
            self.mixer(st, b)?;
            if moe {
                self.experts(st, m)?;
                m += 1;
            }
            if ffn.is_some() {
                self.ffn(st, b)?;
            }
            if st.taps.is_some() {
                let mut v = [vec![], vec![]];
                for (c, v) in v.iter_mut().enumerate() {
                    self.on(c)?;
                    cu::stream_synchronize().map_err(e)?;
                    *v = st.side[c].h.to_vec().map_err(e)?;
                }
                st.taps.as_mut().unwrap().push(v);
            }
        }
        for c in 0..2 {
            self.on(c)?;
            let (cd, s) = (&self.cards[c], &mut st.side[c]);
            if head {
                unsafe {
                    k::read(s.h.as_ptr(), cd.head_read.as_ptr(), cd.head_norm.as_ptr(), s.x.as_mut_ptr(), 1, EPS).map_err(e)?;
                    k::matvec(cd.head.as_ptr(), s.x.as_ptr(), s.head.as_mut_ptr(), (VOCAB / 2) as i32, DIM as i32, 1, 0).map_err(e)?;
                }
                cu::copy_d2h_async(&s.head_h, 0, &s.head, VOCAB / 2).map_err(e)?;
            }
        }
        // the next token reuses the pinned buffers
        for c in 0..2 {
            self.on(c)?;
            cu::stream_synchronize().map_err(e)?;
        }
        st.pos += 1;
        Ok(if head { [st.side[0].head_h.as_slice(), st.side[1].head_h.as_slice()].concat() } else { vec![] })
    }
}

/// Allocates the slot pool and copies card `c`'s halves of the first `slots` experts (in slot order) into it, 6 threads packing ahead of the copies.
fn fill(s: &Src, moe: &[usize], card: &mut Card, d: i32, c: usize, slots: usize) -> R<()> {
    cu::set_device(d).map_err(e)?;
    let sb = k::slot_bytes(FF);
    card.pool = DeviceBuffer::new(slots * sb).map_err(e)?;
    let src: Vec<(&[u8], &[u8])> = moe
        .iter()
        .map(|b| {
            let g = |t: &str| -> R<&[u8]> {
                let (d, ty, n) = s.raw(&format!("blk.{b}.{t}.weight"))?;
                if ty != 39 || n != INTER * LATENT * EXPERTS { Err(format!("blk.{b}.{t}: {n} values of type {ty}, expected MXFP4")) } else { Ok(d) }
            };
            Ok((g("ffn_up_exps")?, g("ffn_down_exps")?))
        })
        .collect::<R<_>>()?;
    const BATCH: usize = 48;
    let mut buf = PinnedHost::<u8>::new(BATCH * sb).map_err(e)?;
    for s0 in (0..slots).step_by(BATCH) {
        let n = BATCH.min(slots - s0);
        std::thread::scope(|t| {
            for (i, o) in buf.as_mut_slice()[..n * sb].chunks_mut(n.div_ceil(6) * sb).enumerate() {
                let src = &src;
                t.spawn(move || {
                    for (j, o) in o.chunks_mut(sb).enumerate() {
                        let at = s0 + i * n.div_ceil(6) + j;
                        let ((w1, w2), x) = (src[at % src.len()], at / src.len());
                        let b = w1.len() / EXPERTS;
                        k::pack_expert(&w1[x * b..][..b], &w2[x * b..][..b], c * FF, FF, o);
                    }
                });
            }
        });
        cu::copy_h2d_async(&mut card.pool.slice_mut(s0 * sb, n * sb), &buf, 0, n * sb).map_err(e)?;
        cu::stream_synchronize().map_err(e)?;
    }
    Ok(())
}
