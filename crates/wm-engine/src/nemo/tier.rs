//! Which experts are in VRAM (docs/NEMOCHONK.md, "Expert tier"). Every expert has its copy in page-locked RAM; a slot holds one expert on both cards, half each.
//!
//! Heat = uses, halved every `hl` tokens. An expert that is missing when it is needed is computed by the CPU for that token; if it is hotter than the coldest
//! resident by more than `gain` uses, it is also copied into that one's slot beside the running work, and used from the token after the copy has arrived.
use super::pool::{pack, Pool, EXPERT, W1};
use super::{e, Src, EXPERTS, FF, LATENT, R};
use std::ffi::c_void;
use wm_cuda::{self as cu, nemo as k, DeviceBuffer, Event, PinnedHost};

const SLOT: usize = k::slot_bytes(FF);
/// W2 codes come first in their part of an expert: 4096 columns of 384 bytes
const CODES: usize = 4096 * (LATENT / 2);
/// Copies under way at a time.
const FLIGHT: usize = 6;

struct Copy {
    expert: usize,
    slot: usize,
    /// W2's columns on their way to rows, per card
    stage: [DeviceBuffer<u8>; 2],
    idle: [Event; 2],
    done: [Event; 2],
}
pub struct Tier {
    devs: [i32; 2],
    ram: PinnedHost<u8>,
    pub cpu: Pool,
    pub vram: [DeviceBuffer<u8>; 2],
    pub slot: Vec<i32>,
    /// expert in a slot; usize::MAX while a copy is under way
    owner: Vec<usize>,
    heat: Vec<f64>,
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
    /// Packs all experts of the blocks `moe` into RAM and the first `slots` (expert 0 of every layer, then expert 1, ...) into VRAM.
    pub fn load(s: &Src, moe: &[usize], devs: [i32; 2], slots: usize) -> R<Tier> {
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
        let mut ram = PinnedHost::<u8>::new(n * EXPERT).map_err(e)?;
        let t1 = std::time::Instant::now();
        let next = std::sync::Mutex::new(ram.as_mut_slice().chunks_mut(EXPERT).enumerate());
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
        drop(next);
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
        let free = (0..FLIGHT).map(|_| Ok(Copy { expert: 0, slot: 0, stage: two(&|_| DeviceBuffer::new(SLOT / 2).map_err(e))?, idle: ev()?, done: ev()? })).collect::<R<Vec<_>>>()?;
        let st = |c: usize| { cu::set_device(devs[c]).map_err(e)?; cu::stream_new().map_err(e) };
        let streams = [st(0)?, st(1)?];
        let cores = std::thread::available_parallelism().map_or(12, |v| v.get() / 2).max(1);
        let mut t = Tier {
            devs, ram, cpu: Pool::new(var("WM_NEMO_THREADS", cores as f64) as usize), vram, slot: vec![-1; n], owner: vec![usize::MAX; slots], heat: vec![0.0; n], unit: 1.0,
            hl: var("WM_NEMO_HL", 64.0), gain: var("WM_NEMO_GAIN", 1.65), streams, flying: vec![], free, cold: vec![], copies: 0,
        };
        for s in 0..slots {
            while t.free.is_empty() {
                t.arrivals()?;
            }
            t.send(s % moe.len() * EXPERTS + s / moe.len(), s)?;
        }
        while !t.flying.is_empty() {
            t.arrivals()?;
        }
        t.copies = 0;
        eprintln!("[nemo] experts: {:.1} s to lock {:.1} GiB, {:.1} s to pack, {:.1} s to copy {slots} into VRAM", (t1 - t0).as_secs_f64(), (n * EXPERT) as f64 / (1u64 << 30) as f64, (t2 - t1).as_secs_f64(), t2.elapsed().as_secs_f64());
        Ok(t)
    }
    pub fn ram(&self, x: usize) -> *const u8 {
        self.ram.as_slice()[x * EXPERT..].as_ptr()
    }
    /// A token starts: copies that have arrived count from now on.
    pub fn tick(&mut self) -> R<()> {
        self.unit *= 2f64.powf(1.0 / self.hl);
        if self.unit > 1e12 {
            self.heat.iter_mut().for_each(|h| *h /= self.unit);
            self.unit = 1.0;
        }
        self.cold.clear();
        self.arrivals()
    }
    fn arrivals(&mut self) -> R<()> {
        for i in (0..self.flying.len()).rev() {
            let f = &self.flying[i];
            if f.done[0].reached().map_err(e)? && f.done[1].reached().map_err(e)? {
                let f = self.flying.swap_remove(i);
                self.slot[f.expert] = f.slot as i32;
                self.owner[f.slot] = f.expert;
                self.free.push(f);
            }
        }
        Ok(())
    }
    /// One use of expert `x`; its slot or -1.
    pub fn used(&mut self, x: usize) -> i32 {
        self.heat[x] += self.unit;
        self.slot[x]
    }
    /// After `x` was computed on the CPU: a slot for it, if it deserves one.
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
        let s = self.slot[old] as usize;
        self.slot[old] = -1;
        self.owner[s] = usize::MAX;
        self.send(x, s)
    }
    /// Copies expert `x` into slot `s` on each card's copy stream, after the work enqueued so far (which may still read the slot).
    fn send(&mut self, x: usize, s: usize) -> R<()> {
        let mut f = self.free.pop().unwrap();
        (f.expert, f.slot) = (x, s);
        let at = x * EXPERT;
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            let st = self.streams[c];
            f.idle[c].record().map_err(e)?;
            f.idle[c].wait_on(st).map_err(e)?;
            let (row, ex, col, grp) = (LATENT / 2, LATENT / 32, LATENT / 2, FF / 32 * LATENT);
            let put = |d: &mut DeviceBuffer<u8>, to: usize, from: usize, n: usize| cu::copy_h2d_on(st, &mut d.slice_mut(to, n), &self.ram, at + from, n).map_err(e);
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
