//! Which experts are in VRAM (docs/NEMOCHONK.md, "Expert tier"). Every expert has its copy in page-locked RAM. In VRAM its two matrices, W1 and W2, have places of
//! their own; a place holds one of them on both cards, half each. (`slots` counts whole experts, two places.)
//!
//! Heat = uses, halved every `hl` tokens. W1 counts `first` times as much as W2: without it the CPU reads all of W1 and W2's active columns, without W2 only those
//! (one in seven, NM34), from the inner values that the cards send it. So W1 comes first and goes last. What is missing when it is needed is computed by the CPU for that window;
//! if it is worth more than the least valuable resident by more than `gain`, a thread of its own also copies it into an empty place while the window goes on, and it is used
//! from the next window on that starts after the copy has arrived. A few places are kept empty for that by giving up the least valuable residents. The table
//! changes only between windows: the cards read theirs, which follow it (`changes`), while one runs.
use super::pool::{pack, Pool, EXPERT, W1};
use super::ram::Ram;
use super::{e, Src, EXPERTS, FF, LATENT, R, TOP};
use chonk_cpu::exps;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::{mpsc, Arc};
use wm_cuda::{self as cu, nemo as k, DeviceBuffer, Event, LockedRam, PinnedHost};

/// Bytes of a place: a card's part of W1 or W2, its codes and what `exps` has behind them.
const HALF: usize = k::slot_bytes(FF) / 2;
const CODES: usize = FF * LATENT / 2;
const _: () = assert!(FF == exps::FF && HALF == CODES + exps::INFO);
/// Copies under way at a time.
const FLIGHT: usize = 128;
/// Copies a window starts for slots that were lent.
const REFILL: usize = 12;

/// What the copying thread works with.
pub struct Mover {
    devs: [i32; 2],
    ram: LockedRam<Ram>,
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
    half: usize,
    place: usize,
    id: usize,
}
/// Slots lent for something else than experts, on both cards: given back when this is dropped, which only happens when no card uses them any more.
pub struct Loan {
    /// first place, places
    pub at: (usize, usize),
    back: Back,
}
type Back = Arc<std::sync::Mutex<Vec<(usize, usize)>>>;
impl Drop for Loan {
    fn drop(&mut self) {
        self.back.lock().unwrap().push(self.at);
    }
}
pub struct Tier {
    mv: Arc<Mover>,
    jobs: Option<mpsc::Sender<Copy>>,
    thread: Option<std::thread::JoinHandle<()>>,
    pub cpu: Pool,
    pub vram: [DeviceBuffer<u8>; 2],
    /// `k::both` of an expert's places; read by the cards
    slot: Vec<i32>,
    /// entries of `slot` the cards do not know yet
    changed: Vec<i32>,
    /// experts; a half is W1 of expert `h` or W2 of `h - n`
    n: usize,
    /// place of a half, -1: none
    place: Vec<i32>,
    /// half in a place; usize::MAX: empty, or a copy is under way
    owner: Vec<usize>,
    empty: Vec<usize>,
    /// what the last loan moved, (from, to)
    pairs: PinnedHost<i32>,
    /// places lent; those of dropped loans
    lent: Vec<(usize, usize)>,
    back: Back,
    /// halves to bring back into slots that were lent, the hottest last
    refill: Vec<usize>,
    /// how many places to keep empty
    spare: usize,
    /// what W1 is worth, in W2s
    first: f64,
    /// the least valuable residents, ascending, from `rank`; empty: not known
    cold: Vec<(f32, u32)>,
    heat: Vec<f64>,
    /// all uses and tokens so far, for the next start
    uses: Vec<f32>,
    /// chunks under way: while there are any, no resident gives up its place, which what has been copied ahead for them counts on
    pub busy: Arc<std::sync::atomic::AtomicUsize>,
    /// how often a half has lost its place all the same (a loan)
    pub gone: usize,
    tokens: f32,
    unit: f64,
    hl: f64,
    gain: f64,
    /// what the least valuable resident had when the window started
    floor: f64,
    /// (half, place, id) under way; free ids
    flying: Vec<(usize, usize, usize)>,
    ids: Vec<usize>,
    pub copies: usize,
}
fn var(n: &str, d: f64) -> f64 {
    std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}
/// Tokens and uses per expert from such a file; nothing: zeros. One from before the drafter's layer was added knows nothing of that.
fn known(uses: &[f32], n: usize) -> (f32, Vec<f32>) {
    if uses.len() > 1 && uses.len() <= n + 1 && (n + 1 - uses.len()) % EXPERTS == 0 && uses[0] > 0.0 {
        (uses[0], uses[1..].iter().copied().chain(std::iter::repeat(uses[0] * TOP as f32 / EXPERTS as f32)).take(n).collect())
    } else {
        (0.0, vec![0.0; n])
    }
}
/// The halves by what they are worth; where uses are unknown whole experts, the first ones of every layer.
fn order(uses: &[f32], first: f64) -> Vec<usize> {
    let n = uses.len();
    let worth = |h: usize| if h < n { uses[h] * first as f32 } else { uses[h - n] };
    let mut order: Vec<usize> = (0..2 * n).collect();
    order.sort_by(|&a, &b| worth(b).total_cmp(&worth(a)).then((a % n % EXPERTS, a % n, a).cmp(&(b % n % EXPERTS, b % n, b))));
    order
}
/// What steady use at that rate would have left.
fn heat(uses: &[f32], tokens: f32, hl: f64) -> Vec<f64> {
    uses.iter().map(|u| (u / tokens.max(1.0)) as f64 * hl / std::f64::consts::LN_2).collect()
}
impl Tier {
    /// Packs all experts of the blocks `moe` into RAM and `slots` of them into VRAM: the most used ones by `uses` (tokens, then uses per expert; empty: unknown).
    /// `extra` more slots stay empty, for what `lend` will be asked for first.
    pub fn load(s: &Src, moe: &[usize], devs: [i32; 2], slots: usize, extra: usize, uses: &[f32]) -> R<Tier> {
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
        let mut t1 = [t0; 2];
        let bad = std::sync::Mutex::new(None);
        // WM_NEMO_KEEP: a file in /dev/shm that keeps the packed experts between runs of one model
        let keep = std::env::var("WM_NEMO_KEEP").ok();
        // WM_NEMO_PLACE=1: slow parts of them move to faster memory, which takes nearly all that is free for half a minute
        let cores = std::thread::available_parallelism().map_or(12, |v| v.get() / 2).max(1);
        let ram = Ram::new(n * EXPERT, keep.as_deref(), if var("WM_NEMO_PLACE", 0.0) == 1.0 { cores } else { 0 }, |ram| {
            t1[0] = std::time::Instant::now();
            let next = std::sync::Mutex::new(ram.chunks_mut(EXPERT).enumerate());
            std::thread::scope(|t| {
                for _ in 0..24 {
                    t.spawn(|| loop {
                        let Some((i, o)) = next.lock().unwrap().next() else { return };
                        let (w1, w2) = src[i / EXPERTS];
                        let (b, x) = (w1.len() / EXPERTS, i % EXPERTS);
                        let (w1, w2) = (&w1[x * b..][..b], &w2[x * b..][..b]);
                        if let Err(m) = pack(w1, w2, o) {
                            *bad.lock().unwrap() = Some(format!("blk.{}, expert {x}: {m}", moe[i / EXPERTS]));
                            return;
                        }
                        // this copy and the file's pages together do not fit in RAM: without this, pages not yet read are thrown out
                        s.forget(w1);
                        s.forget(w2);
                    });
                }
            });
            t1[1] = std::time::Instant::now();
            bad.lock().unwrap().take().map_or(Ok(()), Err)
        })?;
        let t2 = std::time::Instant::now();
        let ram = LockedRam::new(ram).map_err(e)?;
        let t3 = std::time::Instant::now();
        let two = |f: &dyn Fn(usize) -> R<DeviceBuffer<u8>>| -> R<[DeviceBuffer<u8>; 2]> {
            let on = |c: usize| { cu::set_device(devs[c]).map_err(e)?; f(c) };
            Ok([on(0)?, on(1)?])
        };
        let vram = two(&|_| DeviceBuffer::new(2 * (slots + extra) * HALF).map_err(e))?;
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
        let (hl, first) = (var("WM_NEMO_HL", 256.0), var("WM_NEMO_FIRST", 4.0));
        let (tokens, uses) = known(uses, n);
        let order = order(&uses, first);
        // SAFETY: the pool goes before `mv`'s memory does: it only reads during calls, which borrow the tier
        let cpu = unsafe { Pool::over(var("WM_NEMO_THREADS", cores as f64) as usize, mv.ram.as_slice().as_ptr(), n) };
        let mut t = Tier {
            mv, jobs: Some(jobs), thread: Some(thread), cpu, vram, slot: vec![-1; n], changed: vec![], n, place: vec![-1; 2 * n], first, cold: vec![],
            owner: vec![usize::MAX; 2 * (slots + extra)], pairs: PinnedHost::new(4 * (slots + extra)).map_err(e)?,
            empty: (2 * slots..2 * (slots + extra)).collect(), lent: vec![], back: Default::default(), refill: vec![], spare: var("WM_NEMO_SPARE", 48.0) as usize, floor: 0.0,
            heat: heat(&uses, tokens, hl), uses, busy: Default::default(), gone: 0, tokens, unit: 1.0,
            hl, gain: var("WM_NEMO_GAIN", 3.0), flying: vec![], ids: (0..FLIGHT).collect(), copies: 0,
        };
        for (s, &x) in order[..2 * slots].iter().enumerate() {
            while t.ids.is_empty() {
                t.arrivals()?;
            }
            t.send(x, s);
        }
        while !t.flying.is_empty() {
            t.arrivals()?;
        }
        t.copies = 0;
        eprintln!("[nemo] experts: {:.1} GiB of RAM in {:.1} s, {:.1} of them to pack; {:.1} s to lock it, {:.1} s to copy {slots} into VRAM", (n * EXPERT) as f64 / (1u64 << 30) as f64, (t2 - t0).as_secs_f64(),
                  (t1[1] - t1[0]).as_secs_f64(), (t3 - t2).as_secs_f64(), t3.elapsed().as_secs_f64());
        Ok(t)
    }
    pub fn ram(&self, x: usize) -> *const u8 {
        self.mv.ram.as_slice()[x * EXPERT..].as_ptr()
    }
    /// What the cards must know of every expert (`k::both`), for tables of their own; `changes` from now on.
    pub fn table(&mut self) -> &[i32] {
        self.changed.clear();
        &self.slot
    }
    /// Entries of the table that changed since the last call, and what they are now.
    pub fn changes(&mut self) -> (Vec<i32>, Vec<i32>) {
        let mut at = std::mem::take(&mut self.changed);
        at.sort_unstable();
        at.dedup();
        let v = at.iter().map(|&x| self.slot[x as usize]).collect();
        (at, v)
    }
    /// Tokens and uses per expert so far (`load` takes it back).
    pub fn uses(&self) -> Vec<f32> {
        [&[self.tokens][..], &self.uses].concat()
    }
    /// Half-life in tokens, gain in uses, places kept empty (to compare settings without loading again).
    pub fn tune(&mut self, hl: f64, gain: f64, spare: usize, first: f64) {
        self.heat.iter_mut().for_each(|h| *h *= hl / self.hl);
        (self.hl, self.gain, self.spare, self.first) = (hl, gain, spare, first);
        self.cold.clear();
    }
    /// Back to what `load` leaves with these uses and settings, so that runs compared in one process begin alike. Between tokens, with nothing lent.
    pub fn restart(&mut self, uses: &[f32]) -> R<()> {
        (self.hl, self.first, self.gain) = (var("WM_NEMO_HL", 256.0), var("WM_NEMO_FIRST", 4.0), var("WM_NEMO_GAIN", 3.0));
        self.reclaim()?;
        self.refill.clear();
        while !self.flying.is_empty() {
            self.arrivals()?;
        }
        if !self.lent.is_empty() {
            return Err("slots are lent".into());
        }
        let (tokens, uses) = known(uses, self.n);
        let mut want = order(&uses, self.first);
        want.truncate(self.owner.len());
        (self.heat, self.uses, self.tokens, self.unit) = (heat(&uses, tokens, self.hl), uses, tokens, 1.0);
        let mut stays = vec![false; 2 * self.n];
        want.iter().for_each(|&h| stays[h] = true);
        for s in 0..self.owner.len() {
            let h = self.owner[s];
            if h != usize::MAX && !stays[h] {
                self.put_at(h, -1);
                self.owner[s] = usize::MAX;
                self.empty.push(s);
            }
        }
        for h in want {
            if self.place[h] < 0 {
                while self.ids.is_empty() {
                    self.arrivals()?;
                }
                let s = self.empty.pop().unwrap();
                self.send(h, s);
            }
        }
        while !self.flying.is_empty() {
            self.arrivals()?;
        }
        self.rank();
        Ok(())
    }
    /// Gives up the slots from `n` on (to measure a smaller card without loading again). Between tokens.
    pub fn limit(&mut self, n: usize) -> R<()> {
        self.reclaim()?;
        if !self.lent.is_empty() {
            return Err("slots are lent".into());
        }
        self.cold.clear();
        while !self.flying.is_empty() {
            self.arrivals()?;
        }
        for h in self.owner.split_off((2 * n).min(self.owner.len())) {
            if h != usize::MAX {
                self.put_at(h, -1);
            }
        }
        self.empty.retain(|&s| s < 2 * n);
        Ok(())
    }
    fn put_at(&mut self, h: usize, place: i32) {
        self.place[h] = place;
        self.gone += (place < 0) as usize;
        let x = h % self.n;
        self.slot[x] = k::both(self.place[x], self.place[self.n + x]);
        self.changed.push(x as i32);
    }
    /// What a half is worth in VRAM. W2 alone: nothing.
    fn worth(&self, h: usize) -> f64 {
        if h < self.n { self.heat[h] * self.first } else if self.place[h - self.n] < 0 { 0.0 } else { self.heat[h - self.n] }
    }
    /// Lends the last `n` slots, on both cards; what is in them and worth more than what is elsewhere moves there. Returns the first place. Between windows;
    /// `give_back` must follow before the next. Without `wait` the moves are only launched on the cards' current streams: work on others has to come behind those.
    pub fn lend(&mut self, n: usize, wait: bool) -> R<Loan> {
        self.reclaim()?;
        self.cold.clear();
        self.refill.clear();
        while !self.flying.is_empty() {
            self.arrivals()?;
        }
        if self.free() < 2 * n + self.owner.len() / 4 {
            return Err(format!("{n} slots wanted, {} of {} are left to the experts", self.free() / 2, self.owner.len() / 2));
        }
        // the last gap between loans that is large enough
        let mut end = self.owner.len();
        self.lent.sort_unstable();
        for &(at, len) in self.lent.iter().rev() {
            if end - (at + len) >= 2 * n {
                break;
            }
            end = at;
        }
        let first = end.checked_sub(2 * n).ok_or(format!("no {n} slots side by side"))?;
        let mine = first..end;
        self.empty.retain(|s| !mine.contains(s));
        let of = |t: &Tier, inside: bool| -> Vec<(f64, usize)> {
            (0..t.owner.len()).filter(|&s| t.owner[s] != usize::MAX && mine.contains(&s) == inside).map(|s| (t.worth(t.owner[s]), s)).collect()
        };
        let by = |a: &(f64, usize), b: &(f64, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        // the hottest first in both; of the others no more than could have to go
        let (mut rest, mut moving) = (of(self, false), of(self, true));
        moving.sort_unstable_by(by);
        let stay = rest.len().saturating_sub(moving.len());
        if stay > 0 && !moving.is_empty() {
            rest.select_nth_unstable_by(stay, by);
        }
        rest.drain(..stay);
        rest.sort_unstable_by(by);
        // the last list has been read
        for d in self.mv.devs {
            cu::set_device(d).and_then(|_| cu::stream_synchronize()).map_err(e)?;
        }
        let mut n_moved = 0;
        for (h, s) in moving {
            let x = std::mem::replace(&mut self.owner[s], usize::MAX);
            self.put_at(x, -1);
            let to = match self.empty.pop() {
                Some(t) => t,
                None if rest.last().is_some_and(|r| r.0 < h) => {
                    let t = rest.pop().unwrap().1;
                    self.put_at(self.owner[t], -1);
                    t
                }
                None => continue,
            };
            self.pairs.as_mut_slice()[2 * n_moved..][..2].copy_from_slice(&[s as i32, to as i32]);
            n_moved += 1;
            self.owner[to] = x;
            self.put_at(x, to as i32);
        }
        for c in 0..2 {
            cu::set_device(self.mv.devs[c]).map_err(e)?;
            if n_moved > 0 {
                // SAFETY: places of the pool, no window runs; the list stays as it is until the next loan
                unsafe { k::shift(self.mv.vram[c] as *mut u8, self.pairs.as_slice().as_ptr(), n_moved as i32, FF as i32).map_err(e)? };
            }
            if wait {
                cu::stream_synchronize().map_err(e)?;
            }
        }
        self.lent.push((first, 2 * n));
        Ok(Loan { at: (first, 2 * n), back: self.back.clone() })
    }
    /// Places that are not lent.
    pub fn free(&self) -> usize {
        self.owner.len() - self.lent.iter().map(|l| l.1).sum::<usize>()
    }
    /// The lent slots are free again: what is worth most goes there, and into the places of residents that are worth less by more than `gain`. As many copies as can be
    /// under way start now, the others beside the next windows (NM44).
    pub fn reclaim(&mut self) -> R<()> {
        let back = std::mem::take(&mut *self.back.lock().unwrap());
        if back.is_empty() {
            return Ok(());
        }
        self.cold.clear();
        for c in 0..2 {
            cu::set_device(self.mv.devs[c]).map_err(e)?;
            // staging copies
            Event::new().and_then(|v| v.record_on(self.mv.streams[c]).and_then(|_| v.synchronize())).map_err(e)?;
        }
        for (at, n) in back {
            self.lent.retain(|l| l.0 != at);
            self.empty.extend(at..at + n);
        }
        // W2 counts here as if its W1 were in VRAM: that one is worth more and comes before it
        let mut hot: Vec<(f64, usize)> = (0..2 * self.n).filter(|&h| self.place[h] < 0).map(|h| (if h < self.n { self.worth(h) } else { self.heat[h - self.n] }, h)).collect();
        let most = (2 * self.empty.len()).min(hot.len());
        if most < hot.len() {
            hot.select_nth_unstable_by(most, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            hot.truncate(most);
        }
        hot.sort_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
        self.refill = hot.into_iter().map(|h| h.1).collect();
        self.rank();
        self.fill(FLIGHT)
    }
    /// Starts up to `n` copies of `refill`.
    fn fill(&mut self, n: usize) -> R<()> {
        for _ in 0..n {
            let Some(&h) = self.refill.last() else { break };
            if self.ids.is_empty() {
                break;
            }
            self.refill.pop();
            if self.place[h] >= 0 || self.flying.iter().any(|f| f.0 == h) {
                continue;
            }
            let worth = if h < self.n { self.worth(h) } else { self.heat[h - self.n] };
            if self.empty.len() <= self.spare {
                // the places are full again: only what is worth more than the least valuable resident goes on
                let floor = self.cold.first().map_or(self.floor, |c| c.0 as f64);
                if worth - floor <= self.gain * self.unit || self.empty.is_empty() {
                    self.refill.clear();
                    break;
                }
            }
            let s = self.empty.pop().unwrap();
            self.send(h, s);
        }
        Ok(())
    }
    /// `rows` tokens have been read; what they used. Only now: of a chunk that is given up nothing counts, and while one is interrupted by windows its layers' uses must not stand
    /// beside those of the layers it has not come to (NM125, NM127).
    /// `beside`: windows of other conversations ran meanwhile. What those need stays the measure for who has a place in VRAM; else a piece's thousands of rows would outweigh them.
    pub fn pass(&mut self, rows: usize, l: &Learnt, beside: bool) {
        self.cold.clear();
        self.tokens += rows as f32;
        if beside {
            self.uses.iter_mut().zip(&l.uses).for_each(|(u, n)| *u += n);
            return;
        }
        let unit = self.unit * 2f64.powf(rows as f64 / self.hl);
        self.heat.iter_mut().zip(&l.heat).for_each(|(h, n)| *h = *h / unit + n);
        self.uses.iter_mut().zip(&l.uses).for_each(|(u, n)| *u += n);
        self.unit = 1.0;
    }
    /// An empty count for a chunk.
    pub fn learnt(&self) -> Learnt {
        Learnt { heat: vec![0.0; self.heat.len()], uses: vec![0.0; self.uses.len()], step: 2f64.powf(1.0 / self.hl) }
    }
    /// Experts of MoE layer `layer` not wholly in VRAM that `rows` tokens will use at least `least` times, by all uses so far; the likeliest first, at most `n`.
    pub fn likely(&self, layer: usize, rows: usize, least: f32, n: usize) -> Vec<usize> {
        let at = layer * EXPERTS;
        let least = least * self.tokens.max(1.0) / rows as f32;
        let mut v: Vec<usize> = (0..EXPERTS).filter(|&x| self.slot[at + x] < 0 && self.uses[at + x] >= least).collect();
        v.sort_by(|&a, &b| self.uses[at + b].total_cmp(&self.uses[at + a]).then(a.cmp(&b)));
        v.truncate(n);
        v
    }
    pub fn mover(&self) -> Arc<Mover> {
        self.mv.clone()
    }
    /// A window of `rows` tokens starts: copies that have arrived count from now on.
    pub fn tick(&mut self, rows: usize) -> R<()> {
        self.reclaim()?;
        self.unit *= 2f64.powf(rows as f64 / self.hl);
        if self.unit > 1e12 {
            self.heat.iter_mut().for_each(|h| *h /= self.unit);
            self.cold.clear();
            self.unit = 1.0;
        }
        self.tokens += rows as f32;
        self.arrivals()?;
        // WM_NEMO_STAY=0: what a reply needs may replace others beside a waiting piece too
        if self.busy.load(Acquire) > 0 && cu::on("WM_NEMO_STAY") {
            // only empty places are filled
            return self.fill(REFILL);
        }
        // the least valuable residents make room for what this window will copy
        let n = self.spare.saturating_sub(self.empty.len() + self.flying.len());
        if self.cold.len() <= n {
            self.rank();
        }
        let v = std::mem::take(&mut self.cold);
        let n = n.min(v.len().saturating_sub(1));
        for &(_, h) in v.iter().take(n) {
            let s = self.place[h as usize] as usize;
            self.put_at(h as usize, -1);
            self.owner[s] = usize::MAX;
            self.empty.push(s);
        }
        self.floor = v.get(n).map_or(self.floor, |v| v.0 as f64);
        self.fill(REFILL)
    }
    /// The window has `rows` tokens more than `tick` was told.
    pub fn more(&mut self, rows: usize) {
        self.unit *= 2f64.powf(rows as f64 / self.hl);
        self.tokens += rows as f32;
    }
    /// Finds the least valuable residents for the next `tick`: 0.2 ms that the CPU has while the cards finish a window. Its uses must be counted.
    pub fn rank(&mut self) {
        let mut v = std::mem::take(&mut self.cold);
        v.clear();
        v.extend(self.owner.iter().filter(|&&h| h != usize::MAX).map(|&h| (self.worth(h) as f32, h as u32)));
        let by = |a: &(f32, u32), b: &(f32, u32)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        let n = self.spare + 1;
        if v.len() > n {
            v.select_nth_unstable_by(n, by);
            v.truncate(n);
        }
        v.sort_unstable_by(by);
        self.cold = v;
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
                self.put_at(x, s as i32);
                self.owner[s] = x;
                self.ids.push(id);
            }
        }
        Ok(())
    }
    /// Negative: the CPU has something to do for `x`; -1: all of it.
    pub fn slot(&self, x: usize) -> i32 {
        self.slot[x]
    }
    /// One use of expert `x`; as `slot`.
    pub fn used(&mut self, x: usize) -> i32 {
        self.heat[x] += self.unit;
        self.uses[x] += 1.0;
        self.slot[x]
    }
    /// The CPU has just worked for `x`: into VRAM with what was missing, if it is worth a place. While a window runs: no card looks at an empty place.
    pub fn promote(&mut self, x: usize) {
        for (h, worth) in [(x, self.heat[x] * self.first), (self.n + x, self.heat[x])] {
            if self.place[h] >= 0 || self.flying.iter().any(|f| f.0 == h) {
                continue;
            }
            if self.empty.is_empty() || self.ids.is_empty() || worth - self.floor <= self.gain * self.unit {
                return;
            }
            let s = self.empty.pop().unwrap();
            self.send(h, s);
        }
    }
    /// Where W1 of expert `x` is, if it is in VRAM.
    pub fn up(&self, x: usize) -> Option<i32> {
        Some(self.place[x]).filter(|&p| p >= 0)
    }
    /// Where a chunk finds expert `x` with what is missing of it in slot `s` of the lent ones that start at place `stage`; what has to be copied there.
    pub fn staged(&self, x: usize, stage: usize, s: usize) -> ((i32, i32), Vec<(usize, usize)>) {
        let (mut at, mut todo) = ([self.place[x], self.place[self.n + x]], vec![]);
        for i in 0..2 {
            if at[i] < 0 {
                at[i] = (stage + 2 * s + i) as i32;
                todo.push((i * self.n + x, stage + 2 * s + i));
            }
        }
        ((at[0], at[1]), todo)
    }
    fn send(&mut self, x: usize, s: usize) {
        let id = self.ids.pop().unwrap();
        self.mv.sent[id].store(false, Release);
        self.copies += 1;
        self.flying.push((x, s, id));
        // the thread ends only after `jobs` is dropped
        self.jobs.as_ref().unwrap().send(Copy { half: x, place: s, id }).unwrap();
    }
}
/// What a chunk under way has used.
pub struct Learnt {
    heat: Vec<f64>,
    uses: Vec<f32>,
    step: f64,
}
impl Learnt {
    /// Uses of MoE layer `layer` by all rows of the chunk, ten a row; the last row counts 1.
    pub fn add(&mut self, layer: usize, ids: &[i32]) {
        let mut w = 1.0;
        for row in ids.chunks_exact(TOP).rev() {
            for &x in row {
                self.heat[layer * EXPERTS + x as usize] += w;
                self.uses[layer * EXPERTS + x as usize] += 1.0;
            }
            w /= self.step;
        }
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
            eprintln!("[nemo] copy of half {}: {m}", f.half);
            self.failed.store(true, Release);
        }
        self.sent[f.id].store(true, Release);
    }
    /// Copies a half into a place on each card's copy stream. No window reads the place before the table names it again.
    fn try_copy(&self, f: &Copy) -> R<()> {
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            self.put(c, f.half, f.place)?;
            self.done[f.id][c].record_on(self.streams[c]).map_err(e)?;
        }
        Ok(())
    }
    /// Card `c`'s part of some halves into lent places, once `free` has passed; `here`: they have arrived.
    pub fn batch(&self, c: usize, list: &[(usize, usize)], free: &Event, here: &Event) -> R<()> {
        cu::set_device(self.devs[c]).map_err(e)?;
        free.wait_on(self.streams[c]).map_err(e)?;
        list.iter().try_for_each(|&(x, s)| self.put(c, x, s))?;
        here.record_on(self.streams[c]).map_err(e)
    }
    /// Card `c`'s part of a half into a place, on the card's copy stream; the card is the current one.
    fn put(&self, c: usize, half: usize, place: usize) -> R<()> {
        let n = self.ram.as_slice().len() / EXPERT;
        let at = half % n * EXPERT + half / n * W1;
        let to = (self.vram[c] + place * HALF) as *mut u8;
        // SAFETY: the place belongs to this copy until its end is seen, the engine keeps the pool allocated
        unsafe {
            self.ram.copy_to(self.streams[c], to, at + c * CODES, CODES).map_err(e)?;
            self.ram.copy_to(self.streams[c], to.add(CODES), at + 2 * CODES + c * exps::INFO, exps::INFO).map_err(e)
        }
    }
}
