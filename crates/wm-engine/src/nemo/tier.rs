//! Which experts are in VRAM (docs/NEMOCHONK.md, "Expert tier"). Every expert has its copy in page-locked RAM; a slot holds one expert on both cards, half each.
//!
//! Heat = uses, halved every `hl` tokens. An expert that is missing when it is needed is computed by the CPU for that window; if it is hotter than the coldest
//! resident by more than `gain` uses, a thread of its own also copies it into an empty slot while the window goes on, and it is used from the next window on that
//! starts after the copy has arrived. A few slots are kept empty for that by giving up the coldest residents. The table of slots changes only between windows: the
//! cards read it while one runs.
use super::pool::{pack, Pool, EXPERT, W1};
use super::{e, Src, EXPERTS, FF, LATENT, R, TOP};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::{mpsc, Arc};
use wm_cuda::{self as cu, nemo as k, DeviceBuffer, Event, LockedRam, PinnedHost};

const SLOT: usize = k::slot_bytes(FF);
/// W2 codes come first in their part of an expert: 4096 columns of 384 bytes
const CODES: usize = 4096 * (LATENT / 2);
/// Copies under way at a time.
const FLIGHT: usize = 128;

/// What the copying thread works with.
pub struct Mover {
    devs: [i32; 2],
    ram: LockedRam,
    vram: [usize; 2],
    streams: [*mut c_void; 2],
    /// per copy under way: its end on each card, valid once `sent`
    done: Vec<[Event; 2]>,
    sent: Vec<AtomicBool>,
    failed: AtomicBool,
}
// SAFETY: the stream handles, events and buffers are process-wide CUDA objects; `done[i]` is recorded by the copying thread before `sent[i]` and read after it.
unsafe impl Send for Mover {}
unsafe impl Sync for Mover {}
struct Copy {
    expert: usize,
    slot: usize,
    id: usize,
}
pub struct Tier {
    mv: Arc<Mover>,
    jobs: Option<mpsc::Sender<Copy>>,
    thread: Option<std::thread::JoinHandle<()>>,
    pub cpu: Pool,
    pub vram: [DeviceBuffer<u8>; 2],
    /// slot of an expert, -1: none; read by the cards
    slot: PinnedHost<i32>,
    /// expert in a slot; usize::MAX: empty, or a copy is under way
    owner: Vec<usize>,
    empty: Vec<usize>,
    /// how many slots to keep empty
    spare: usize,
    heat: Vec<f64>,
    /// all uses and tokens so far, for the next start
    uses: Vec<f32>,
    tokens: f32,
    unit: f64,
    hl: f64,
    gain: f64,
    /// what the coldest resident had when the window started
    floor: f64,
    /// (expert, slot, id) under way; free ids
    flying: Vec<(usize, usize, usize)>,
    ids: Vec<usize>,
    pub copies: usize,
}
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
        // WM_NEMO_KEEP: a file in /dev/shm that keeps the packed experts between runs of one model
        let keep = std::env::var("WM_NEMO_KEEP").ok();
        let ram = LockedRam::new(n * EXPERT, keep.as_deref(), |ram| {
            let next = std::sync::Mutex::new(ram.chunks_mut(EXPERT).enumerate());
            std::thread::scope(|t| {
                for _ in 0..24 {
                    t.spawn(|| loop {
                        let Some((i, o)) = next.lock().unwrap().next() else { return };
                        let (w1, w2) = src[i / EXPERTS];
                        let (b, x) = (w1.len() / EXPERTS, i % EXPERTS);
                        let (w1, w2) = (&w1[x * b..][..b], &w2[x * b..][..b]);
                        pack(w1, w2, o);
                        // this copy and the file's pages together do not fit in RAM: without this, pages not yet read are thrown out
                        s.forget(w1);
                        s.forget(w2);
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
        let st = |c: usize| { cu::set_device(devs[c]).map_err(e)?; cu::stream_new().map_err(e) };
        let streams = [st(0)?, st(1)?];
        let mv = Arc::new(Mover {
            devs, ram, vram: [vram[0].as_ptr() as usize, vram[1].as_ptr() as usize], streams,
            done: (0..FLIGHT).map(|_| ev()).collect::<R<_>>()?, sent: (0..FLIGHT).map(|_| AtomicBool::new(false)).collect(), failed: AtomicBool::new(false),
        });
        let (jobs, todo) = mpsc::channel::<Copy>();
        let m = mv.clone();
        let thread = std::thread::spawn(move || todo.iter().for_each(|c| m.copy(c)));
        let cores = std::thread::available_parallelism().map_or(12, |v| v.get() / 2).max(1);
        let hl = var("WM_NEMO_HL", 64.0);
        // a file from before the drafter's layer was added knows nothing of that one
        let known = uses.len() > 1 && uses.len() <= n + 1 && (n + 1 - uses.len()) % EXPERTS == 0 && uses[0] > 0.0;
        let (tokens, uses) = if known { (uses[0], uses[1..].iter().copied().chain(std::iter::repeat(uses[0] * TOP as f32 / EXPERTS as f32)).take(n).collect()) } else { (0.0, vec![0.0; n]) };
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| uses[b].total_cmp(&uses[a]).then((a % EXPERTS, a).cmp(&(b % EXPERTS, b))));
        let mut slot = PinnedHost::new(n).map_err(e)?;
        slot.as_mut_slice().fill(-1);
        let mut t = Tier {
            mv, jobs: Some(jobs), thread: Some(thread), cpu: Pool::new(var("WM_NEMO_THREADS", cores as f64) as usize), vram, slot, owner: vec![usize::MAX; slots],
            empty: vec![], spare: var("WM_NEMO_SPARE", 48.0) as usize, floor: 0.0,
            // what steady use at the known rate would have left
            heat: uses.iter().map(|u| (u / tokens.max(1.0)) as f64 * hl / std::f64::consts::LN_2).collect(), uses, tokens, unit: 1.0,
            hl, gain: var("WM_NEMO_GAIN", 1.65), flying: vec![], ids: (0..FLIGHT).collect(), copies: 0,
        };
        for (s, &x) in order[..slots].iter().enumerate() {
            while t.ids.is_empty() {
                t.arrivals()?;
            }
            t.send(x, s);
        }
        while !t.flying.is_empty() {
            t.arrivals()?;
        }
        t.copies = 0;
        eprintln!("[nemo] experts: {:.1} s to pack {:.1} GiB, {:.1} s to lock it, {:.1} s to copy {slots} into VRAM", (t1 - t0).as_secs_f64(), (n * EXPERT) as f64 / (1u64 << 30) as f64, (t2 - t1).as_secs_f64(), t2.elapsed().as_secs_f64());
        Ok(t)
    }
    pub fn ram(&self, x: usize) -> *const u8 {
        self.mv.ram.as_slice()[x * EXPERT..].as_ptr()
    }
    /// The table the cards read.
    pub fn table(&self) -> *const i32 {
        self.slot.as_slice().as_ptr()
    }
    /// Tokens and uses per expert so far (`load` takes it back).
    pub fn uses(&self) -> Vec<f32> {
        [&[self.tokens][..], &self.uses].concat()
    }
    /// Half-life in tokens, gain in uses, slots kept empty (to compare settings without loading again).
    pub fn tune(&mut self, hl: f64, gain: f64, spare: usize) {
        self.heat.iter_mut().for_each(|h| *h *= hl / self.hl);
        (self.hl, self.gain, self.spare) = (hl, gain, spare);
    }
    /// Gives up the slots from `n` on (to measure a smaller card without loading again). Between tokens.
    pub fn limit(&mut self, n: usize) -> R<()> {
        while !self.flying.is_empty() {
            self.arrivals()?;
        }
        for x in self.owner.drain(n.min(self.owner.len())..) {
            if x != usize::MAX {
                self.slot.as_mut_slice()[x] = -1;
            }
        }
        self.empty.retain(|&s| s < n);
        Ok(())
    }
    /// Lends the last `n` slots, on both cards; the experts in them that are hotter than the coldest elsewhere move there. Returns the first one. Between windows;
    /// `give_back` must follow before the next.
    pub fn lend(&mut self, n: usize) -> R<usize> {
        while !self.flying.is_empty() {
            self.arrivals()?;
        }
        let first = self.owner.len().checked_sub(n).filter(|&f| f > 0).ok_or(format!("{n} slots wanted for reading a prompt, there are {}", self.owner.len()))?;
        self.empty.retain(|&s| s < first);
        let hot = |t: &Tier, r: std::ops::Range<usize>| -> Vec<(f64, usize)> {
            let mut v: Vec<_> = r.filter(|&s| t.owner[s] != usize::MAX).map(|s| (t.heat[t.owner[s]], s)).collect();
            v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            v
        };
        let (mut rest, moving) = (hot(self, 0..first), hot(self, first..self.owner.len()));
        for (h, s) in moving {
            let x = std::mem::replace(&mut self.owner[s], usize::MAX);
            self.slot.as_mut_slice()[x] = -1;
            let to = match self.empty.pop() {
                Some(t) => t,
                None if rest.last().is_some_and(|r| r.0 < h) => {
                    let t = rest.pop().unwrap().1;
                    self.slot.as_mut_slice()[self.owner[t]] = -1;
                    t
                }
                None => continue,
            };
            for c in 0..2 {
                cu::set_device(self.mv.devs[c]).map_err(e)?;
                // SAFETY: two slots of the pool, no window runs
                unsafe { cu::copy_raw((self.mv.vram[c] + to * SLOT) as *mut c_void, (self.mv.vram[c] + s * SLOT) as *const c_void, SLOT).map_err(e)? };
            }
            (self.owner[to], self.slot.as_mut_slice()[x]) = (x, to as i32);
        }
        for c in 0..2 {
            cu::set_device(self.mv.devs[c]).map_err(e)?;
            cu::stream_synchronize().map_err(e)?;
        }
        Ok(first)
    }
    /// The lent slots are free again: the hottest experts go there, and into the places of residents that are colder by more than `gain` uses.
    pub fn give_back(&mut self, n: usize) -> R<()> {
        for c in 0..2 {
            cu::set_device(self.mv.devs[c]).map_err(e)?;
            // staging copies
            Event::new().and_then(|v| v.record_on(self.mv.streams[c]).and_then(|_| v.synchronize())).map_err(e)?;
        }
        let all = self.owner.len();
        self.empty.extend(all - n..all);
        let mut cold: Vec<(f64, usize)> = self.owner.iter().enumerate().filter(|o| *o.1 != usize::MAX).map(|(s, &x)| (self.heat[x], s)).collect();
        cold.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut hot: Vec<(f64, usize)> = self.slot.as_slice().iter().enumerate().filter(|s| *s.1 < 0).map(|(x, _)| (self.heat[x], x)).collect();
        hot.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for (h, x) in hot {
            let s = if self.empty.len() > self.spare {
                self.empty.pop().unwrap()
            } else if cold.last().is_some_and(|c| h - c.0 > self.gain * self.unit) {
                let s = cold.pop().unwrap().1;
                self.slot.as_mut_slice()[self.owner[s]] = -1;
                self.owner[s] = usize::MAX;
                s
            } else {
                break;
            };
            while self.ids.is_empty() {
                self.arrivals()?;
            }
            self.send(x, s);
        }
        Ok(())
    }
    /// Uses of MoE layer `layer` by the rows of a chunk, ten a row; `pass` ends the chunk.
    pub fn learn(&mut self, layer: usize, ids: &[i32]) {
        let step = 2f64.powf(1.0 / self.hl);
        let mut w = self.unit;
        for row in ids.chunks_exact(TOP) {
            w *= step;
            for &x in row {
                self.heat[layer * EXPERTS + x as usize] += w;
                self.uses[layer * EXPERTS + x as usize] += 1.0;
            }
        }
    }
    /// `rows` tokens have been read.
    pub fn pass(&mut self, rows: usize) {
        self.tokens += rows as f32;
        let unit = self.unit * 2f64.powf(rows as f64 / self.hl);
        self.heat.iter_mut().for_each(|h| *h /= unit);
        self.unit = 1.0;
    }
    /// Experts of MoE layer `layer` without a slot that `rows` tokens will use at least `least` times, by all uses so far; the likeliest first, at most `n`.
    pub fn likely(&self, layer: usize, rows: usize, least: f32, n: usize) -> Vec<usize> {
        let at = layer * EXPERTS;
        let least = least * self.tokens.max(1.0) / rows as f32;
        let mut v: Vec<usize> = (0..EXPERTS).filter(|&x| self.slot.as_slice()[at + x] < 0 && self.uses[at + x] >= least).collect();
        v.sort_by(|&a, &b| self.uses[at + b].total_cmp(&self.uses[at + a]).then(a.cmp(&b)));
        v.truncate(n);
        v
    }
    pub fn mover(&self) -> Arc<Mover> {
        self.mv.clone()
    }
    /// A window of `rows` tokens starts: copies that have arrived count from now on.
    pub fn tick(&mut self, rows: usize) -> R<()> {
        self.unit *= 2f64.powf(rows as f64 / self.hl);
        if self.unit > 1e12 {
            self.heat.iter_mut().for_each(|h| *h /= self.unit);
            self.unit = 1.0;
        }
        self.tokens += rows as f32;
        self.arrivals()?;
        // the coldest residents make room for what this window will copy
        let mut v: Vec<(f64, usize)> = self.owner.iter().filter(|&&o| o != usize::MAX).map(|&o| (self.heat[o], o)).collect();
        let n = self.spare.saturating_sub(self.empty.len() + self.flying.len()).min(v.len().saturating_sub(1));
        if v.is_empty() {
            return Ok(());
        }
        v.select_nth_unstable_by(n, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        self.floor = v[n].0;
        for &(_, x) in &v[..n] {
            let s = std::mem::replace(&mut self.slot.as_mut_slice()[x], -1) as usize;
            self.owner[s] = usize::MAX;
            self.empty.push(s);
        }
        Ok(())
    }
    fn arrivals(&mut self) -> R<()> {
        if self.mv.failed.load(Acquire) {
            return Err("copying an expert into VRAM failed".into());
        }
        for i in (0..self.flying.len()).rev() {
            let (x, s, id) = self.flying[i];
            let d = &self.mv.done[id];
            if self.mv.sent[id].load(Acquire) && d[0].reached().map_err(e)? && d[1].reached().map_err(e)? {
                self.flying.swap_remove(i);
                self.slot.as_mut_slice()[x] = s as i32;
                self.owner[s] = x;
                self.ids.push(id);
            }
        }
        Ok(())
    }
    pub fn slot(&self, x: usize) -> i32 {
        self.slot.as_slice()[x]
    }
    /// One use of expert `x`; its slot or -1.
    pub fn used(&mut self, x: usize) -> i32 {
        self.heat[x] += self.unit;
        self.uses[x] += 1.0;
        self.slot.as_slice()[x]
    }
    /// The CPU has just computed `x`: into VRAM with it, if it deserves a slot. While a window runs: no card looks at an empty slot.
    pub fn promote(&mut self, x: usize) {
        if self.empty.is_empty() || self.ids.is_empty() || self.heat[x] - self.floor <= self.gain * self.unit || self.flying.iter().any(|f| f.0 == x) {
            return;
        }
        let s = self.empty.pop().unwrap();
        self.send(x, s);
    }
    fn send(&mut self, x: usize, s: usize) {
        let id = self.ids.pop().unwrap();
        self.mv.sent[id].store(false, Release);
        self.copies += 1;
        self.flying.push((x, s, id));
        // the thread ends only after `jobs` is dropped
        self.jobs.as_ref().unwrap().send(Copy { expert: x, slot: s, id }).unwrap();
    }
}
impl Drop for Tier {
    fn drop(&mut self) {
        self.jobs = None;
        self.thread.take().map(|t| t.join());
    }
}
impl Mover {
    fn copy(&self, f: Copy) {
        if let Err(m) = self.try_copy(&f) {
            eprintln!("[nemo] copy of expert {}: {m}", f.expert);
            self.failed.store(true, Release);
        }
        self.sent[f.id].store(true, Release);
    }
    /// Copies an expert into a slot on each card's copy stream. No window reads the slot before the table names it again.
    fn try_copy(&self, f: &Copy) -> R<()> {
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            self.put(c, f.expert, f.slot)?;
            self.done[f.id][c].record_on(self.streams[c]).map_err(e)?;
        }
        Ok(())
    }
    /// Card `c`'s halves of some experts into lent slots, once `free` has passed; `here`: they have arrived.
    pub fn batch(&self, c: usize, list: &[(usize, usize)], free: &Event, here: &Event) -> R<()> {
        cu::set_device(self.devs[c]).map_err(e)?;
        free.wait_on(self.streams[c]).map_err(e)?;
        list.iter().try_for_each(|&(x, s)| self.put(c, x, s))?;
        here.record_on(self.streams[c]).map_err(e)
    }
    /// Card `c`'s half of an expert into a slot, on the card's copy stream; the card is the current one.
    fn put(&self, c: usize, expert: usize, slot: usize) -> R<()> {
        let at = expert * EXPERT;
        let (row, ex, col, grp) = (LATENT / 2, LATENT / 32, LATENT / 2, FF / 32 * LATENT);
        let slot = (self.vram[c] + slot * SLOT) as *mut u8;
        // SAFETY: the slot belongs to this copy until its end is seen, the engine keeps the pool allocated
        unsafe {
            let put = |to: usize, from: usize, n: usize| self.ram.copy_to(self.streams[c], slot.add(to), at + from, n).map_err(e);
            put(0, c * FF * row, FF * row)?;
            put(FF * row, 4096 * row + c * FF * ex, FF * ex)?;
            put(SLOT / 2, W1 + c * FF * col, FF * col)?;
            put(SLOT / 2 + FF * col, W1 + CODES + c * grp, grp)
        }
    }
}
