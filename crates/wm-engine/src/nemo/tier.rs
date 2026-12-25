//! Which experts are in VRAM (docs/NEMOCHONK.md, "Expert tier"). Every expert has its copy in page-locked RAM; a slot holds one expert on both cards, half each.
//!
//! Heat = uses, halved every `hl` tokens. An expert that is missing when it is needed is computed by the CPU for that token; if it is hotter than the coldest
//! resident by more than `gain` uses, it is also copied into that one's slot, beside the next tokens, and used once the copy has arrived. The table of slots
//! changes only between tokens: the cards read it while a token runs.
use super::pool::{pack, Pool, EXPERT, W1};
use super::{e, Src, EXPERTS, FF, LATENT, R};
use std::ffi::c_void;
use wm_cuda::{self as cu, nemo as k, DeviceBuffer, Event, LockedRam, PinnedHost};

const SLOT: usize = k::slot_bytes(FF);
/// W2 codes come first in their part of an expert: 4096 columns of 384 bytes
const CODES: usize = 4096 * (LATENT / 2);
/// Copies under way at a time.
const FLIGHT: usize = 16;

struct Copy {
    expert: usize,
    slot: usize,
    /// W2's columns on their way to rows, per card
    stage: [DeviceBuffer<u8>; 2],
    done: [Event; 2],
}
pub struct Tier {
    devs: [i32; 2],
    ram: LockedRam,
    pub cpu: Pool,
    pub vram: [DeviceBuffer<u8>; 2],
    /// slot of an expert, -1: none; read by the cards
    slot: PinnedHost<i32>,
    /// expert in a slot; usize::MAX while a copy is under way
    owner: Vec<usize>,
    heat: Vec<f64>,
    /// all uses and tokens so far, for the next start
    uses: Vec<f32>,
    tokens: f32,
    unit: f64,
    hl: f64,
    gain: f64,
    streams: [*mut c_void; 2],
    flying: Vec<Copy>,
    free: Vec<Copy>,
    /// the coldest residents, coldest last; made anew each token that needs it
    cold: Vec<usize>,
    pub copies: usize,
}
// SAFETY: the raw stream handles are process-wide CUDA objects.
unsafe impl Send for Tier {}

fn var(n: &str, d: f64) -> f64 {
    std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}
impl Tier {
    /// Packs all experts of the blocks `moe` into RAM and `slots` of them into VRAM: the most used ones by `uses` (tokens, then uses per expert; empty: unknown).
    pub fn load(s: &Src, moe: &[usize], devs: [i32; 2], slots: usize, uses: &[f32]) -> R<Tier> {
        let n = moe.len() * EXPERTS;
        let src: Vec<(&[u8], &[u8])> = moe
            .iter()
            .map(|b| {
                let g = |t: &str| -> R<&[u8]> {
                    let (d, ty, m) = s.raw(&format!("blk.{b}.{t}.weight"))?;
                    if ty != 39 || m != 4096 * LATENT * EXPERTS { Err(format!("blk.{b}.{t}: {m} values of type {ty}, expected MXFP4")) } else { Ok(d) }
                };
                Ok((g("ffn_up_exps")?, g("ffn_down_exps")?))
            })
            .collect::<R<_>>()?;
        let t0 = std::time::Instant::now();
        let mut t1 = t0;
        let ram = LockedRam::new(n * EXPERT, |ram| {
            let next = std::sync::Mutex::new(ram.chunks_mut(EXPERT).enumerate());
            std::thread::scope(|t| {
                for _ in 0..24 {
                    t.spawn(|| loop {
                        let Some((i, o)) = next.lock().unwrap().next() else { return };
                        let (w1, w2) = src[i / EXPERTS];
                        let (b, x) = (w1.len() / EXPERTS, i % EXPERTS);
                        pack(&w1[x * b..][..b], &w2[x * b..][..b], o);
                    });
                }
            });
            t1 = std::time::Instant::now();
        })
        .map_err(e)?;
        let t2 = std::time::Instant::now();
        let two = |f: &dyn Fn(usize) -> R<DeviceBuffer<u8>>| -> R<[DeviceBuffer<u8>; 2]> {
            let on = |c: usize| { cu::set_device(devs[c]).map_err(e)?; f(c) };
            Ok([on(0)?, on(1)?])
        };
        let vram = two(&|_| DeviceBuffer::new(slots * SLOT).map_err(e))?;
        let ev = || -> R<[Event; 2]> {
            let on = |c: usize| { cu::set_device(devs[c]).map_err(e)?; Event::new().map_err(e) };
            Ok([on(0)?, on(1)?])
        };
        let free = (0..FLIGHT).map(|_| Ok(Copy { expert: 0, slot: 0, stage: two(&|_| DeviceBuffer::new(SLOT / 2).map_err(e))?, done: ev()? })).collect::<R<Vec<_>>>()?;
        let st = |c: usize| { cu::set_device(devs[c]).map_err(e)?; cu::stream_new().map_err(e) };
        let streams = [st(0)?, st(1)?];
        let cores = std::thread::available_parallelism().map_or(12, |v| v.get() / 2).max(1);
        let hl = var("WM_NEMO_HL", 64.0);
        let known = uses.len() == n + 1 && uses[0] > 0.0;
        let (tokens, uses) = if known { (uses[0], uses[1..].to_vec()) } else { (0.0, vec![0.0; n]) };
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| uses[b].total_cmp(&uses[a]).then((a % EXPERTS, a).cmp(&(b % EXPERTS, b))));
        let mut slot = PinnedHost::new(n).map_err(e)?;
        slot.as_mut_slice().fill(-1);
        let mut t = Tier {
            devs, ram, cpu: Pool::new(var("WM_NEMO_THREADS", cores as f64) as usize), vram, slot, owner: vec![usize::MAX; slots],
            // what steady use at the known rate would have left
            heat: uses.iter().map(|u| (u / tokens.max(1.0)) as f64 * hl / std::f64::consts::LN_2).collect(), uses, tokens, unit: 1.0,
            hl, gain: var("WM_NEMO_GAIN", 1.65), streams, flying: vec![], free, cold: vec![], copies: 0,
        };
        for (s, &x) in order[..slots].iter().enumerate() {
            while t.free.is_empty() {
                t.arrivals()?;
            }
            t.send(x, s)?;
        }
        while !t.flying.is_empty() {
            t.arrivals()?;
        }
        t.copies = 0;
        eprintln!("[nemo] experts: {:.1} s to pack {:.1} GiB, {:.1} s to lock it, {:.1} s to copy {slots} into VRAM", (t1 - t0).as_secs_f64(), (n * EXPERT) as f64 / (1u64 << 30) as f64, (t2 - t1).as_secs_f64(), t2.elapsed().as_secs_f64());
        Ok(t)
    }
    pub fn ram(&self, x: usize) -> *const u8 {
        self.ram.as_slice()[x * EXPERT..].as_ptr()
    }
    /// The table the cards read.
    pub fn table(&self) -> *const i32 {
        self.slot.as_slice().as_ptr()
    }
    /// Tokens and uses per expert so far (`load` takes it back).
    pub fn uses(&self) -> Vec<f32> {
        [&[self.tokens][..], &self.uses].concat()
    }
    /// Gives up the slots from `n` on (to measure a smaller card without loading again). Between tokens.
    pub fn limit(&mut self, n: usize) -> R<()> {
        while !self.flying.is_empty() {
            self.arrivals()?;
        }
        for x in self.owner.drain(n.min(self.owner.len())..) {
            self.slot.as_mut_slice()[x] = -1;
        }
        Ok(())
    }
    /// A token starts: copies that have arrived count from now on.
    pub fn tick(&mut self) -> R<()> {
        self.unit *= 2f64.powf(1.0 / self.hl);
        if self.unit > 1e12 {
            self.heat.iter_mut().for_each(|h| *h /= self.unit);
            self.unit = 1.0;
        }
        self.tokens += 1.0;
        self.cold.clear();
        self.arrivals()
    }
    fn arrivals(&mut self) -> R<()> {
        for i in (0..self.flying.len()).rev() {
            let f = &self.flying[i];
            if f.done[0].reached().map_err(e)? && f.done[1].reached().map_err(e)? {
                let f = self.flying.swap_remove(i);
                self.slot.as_mut_slice()[f.expert] = f.slot as i32;
                self.owner[f.slot] = f.expert;
                self.free.push(f);
            }
        }
        Ok(())
    }
    /// One use of expert `x`; its slot or -1.
    pub fn used(&mut self, x: usize) -> i32 {
        self.heat[x] += self.unit;
        self.uses[x] += 1.0;
        self.slot.as_slice()[x]
    }
    /// After a token in which the CPU computed `x`: a slot for it, if it deserves one.
    pub fn promote(&mut self, x: usize) -> R<()> {
        if self.free.is_empty() || self.flying.iter().any(|f| f.expert == x) {
            return Ok(());
        }
        if self.cold.is_empty() {
            let mut v: Vec<(f64, usize)> = self.owner.iter().filter(|&&o| o != usize::MAX).map(|&o| (self.heat[o], o)).collect();
            let n = 32.min(v.len());
            if n == 0 {
                return Ok(());
            }
            v.select_nth_unstable_by(n - 1, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            v.truncate(n);
            v.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
            self.cold = v.into_iter().map(|v| v.1).collect();
        }
        let old = *self.cold.last().unwrap();
        if self.heat[x] - self.heat[old] <= self.gain * self.unit {
            return Ok(());
        }
        self.cold.pop();
        let s = self.slot.as_slice()[old] as usize;
        self.slot.as_mut_slice()[old] = -1;
        self.owner[s] = usize::MAX;
        self.send(x, s)
    }
    /// Copies expert `x` into slot `s` on each card's copy stream. No token is running, and none reads the slot before the table names it again.
    fn send(&mut self, x: usize, s: usize) -> R<()> {
        let mut f = self.free.pop().unwrap();
        (f.expert, f.slot) = (x, s);
        let at = x * EXPERT;
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            let st = self.streams[c];
            let (row, ex, col, grp) = (LATENT / 2, LATENT / 32, LATENT / 2, FF / 32 * LATENT);
            let put = |d: &mut DeviceBuffer<u8>, to: usize, from: usize, n: usize| self.ram.copy_on(st, &mut d.slice_mut(to, n), at + from, n).map_err(e);
            let v = &mut self.vram[c];
            put(v, s * SLOT, c * FF * row, FF * row)?;
            put(v, s * SLOT + FF * row, 4096 * row + c * FF * ex, FF * ex)?;
            put(&mut f.stage[c], 0, W1 + c * FF * col, FF * col)?;
            put(&mut f.stage[c], FF * col, W1 + CODES + c * grp, grp)?;
            unsafe { k::w2_rows_on(st, f.stage[c].as_ptr(), v.as_mut_ptr().add(s * SLOT + SLOT / 2), FF) }.map_err(e)?;
            f.done[c].record_on(st).map_err(e)?;
        }
        self.copies += 1;
        self.flying.push(f);
        Ok(())
    }
}
