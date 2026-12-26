//! Prompts in chunks (docs/NEMOCHONK.md): up to `chunk` tokens go through a block at once, on both cards, launched by the host.
//!
//! The mathematics and the split over the cards are the windows'. Matrices are unpacked once a chunk and multiplied on the tensor cores; the recurrences and caches
//! take a run of rows after the other. An expert runs once for all the rows that chose it: first those in VRAM, then the others as they arrive over PCIe in a ring of
//! staging slots. Working memory and staging slots are lent by the expert pool for the time of the prompt.
//!
//! Order of a block, so that a card has something to compute while anything is on its way (NM84): mixer; experts in VRAM; feed-forward layer, and between its runs experts
//! that have been copied ahead; the other experts as they arrive; the sums of all of them, and with them, run by run, the choice of the next block's experts.
//!
//! The drafter only needs its cache for these positions: keys and values depend on the hidden states and tokens alone, its experts are not run.
use super::*;
use std::sync::{atomic::{AtomicBool, AtomicUsize, Ordering::{Acquire, Release}}, mpsc::{channel, Sender}, Arc};
use std::thread::JoinHandle;
use wm_cuda::{nemo::{Dense, Item}, Event};

/// Rows that go through a phase and between the cards together, in chunks of `n` (NM82): more fill a card better, fewer give the exchange more to hide behind.
fn run_of(n: usize) -> usize {
    let fixed = std::env::var("WM_NEMO_SUB").ok().and_then(|v| v.parse().ok()).filter(|r: &usize| r.is_power_of_two() && (64..=4096).contains(r));
    fixed.unwrap_or((n / 8).next_power_of_two().clamp(256, 1024)).min(n)
}
/// Rows of attention at a time; uses of experts whose inner values are held at a time; staging batches and their size.
const ROWS: usize = 32;
/// Runs that can be on their way between the cards.
const PLACES: usize = 4;
const ACT: usize = 4096;
const BATCHES: usize = 12;
const BATCH: usize = 16;
/// Uses the CPU computes in a layer at most.
const CPU: usize = 1024;
const LD: usize = CH + NH * (DV + 1 + HH);
const SLOT: usize = k::slot_bytes(FF);

/// A card's working memory, in the lent slots.
struct Desk {
    h: *mut f32,
    x: *mut f32,
    xh: *mut u32,
    ex: *mut i32,
    u: *mut f32,
    o: *mut f32,
    /// by place: this card's addends; what is exchanged: the other card's addends, or 16-bit rows with their exponents behind them, this card's (`own`) and the other's (`theirs`):
    /// the last matrix's inputs (NM41) or the experts' sums
    part: [*mut f32; PLACES],
    far: [*mut f32; PLACES],
    /// unpacked matrices by phase, `ROOMS`
    room: [*mut u32; 5],
    logit: *mut f32,
    ids: *mut i32,
    w: *mut f32,
    lat: *mut f32,
    lat_h: *mut u32,
    lat_ex: *mut i32,
    out: *mut f32,
    inner: *mut u32,
    r: *mut f32,
    kv: *mut f32,
    iq: *mut f32,
    iw: *mut f32,
    score: *mut f32,
    sel: *mut i32,
    aw: *mut f32,
    ap: *mut f32,
    tok: *mut i32,
    step: *mut i32,
    uses: *mut i32,
    items: *mut Item,
}
struct Area {
    base: usize,
    at: usize,
}
impl Area {
    fn take<T>(&mut self, n: usize) -> *mut T {
        let p = self.base + self.at;
        self.at += (n * std::mem::size_of::<T>()).next_multiple_of(256);
        p as *mut T
    }
}
impl Desk {
    /// Lays the buffers for chunks of `n` tokens in runs of `run` out from `base` on; the bytes they take.
    fn new(base: usize, n: usize, run: usize, cap: usize, rooms: [usize; 5]) -> (Desk, usize) {
        let a = &mut Area { base, at: 0 };
        let d = Desk {
            h: a.take(n * STREAMS * DIM),
            x: a.take(run * DIM),
            xh: a.take(run * 6144 / 2),
            ex: a.take(run),
            u: a.take(run * LD),
            o: a.take(run * (NA * AD)),
            part: std::array::from_fn(|_| a.take(run * DIM)),
            far: std::array::from_fn(|_| a.take(2 * run * WIDE)),
            room: rooms.map(|w| a.take(w)),
            logit: a.take(run * EXPERTS),
            ids: a.take(n * TOP),
            w: a.take(n * TOP),
            lat: a.take(run * LATENT),
            lat_h: a.take(n * LATENT / 2),
            lat_ex: a.take(n),
            out: a.take(n * TOP * LATENT),
            inner: a.take(ACT.max(n) * FF / 2),
            r: a.take(run * DIM),
            kv: a.take(run * (2 * AD + ID)),
            iq: a.take(run * IHEADS * ID),
            iw: a.take(run * IHEADS),
            score: a.take(ROWS * (cap.max(DSA_TOPK) + 3)),
            sel: a.take(ROWS * DSA_TOPK),
            aw: a.take(ROWS * NA * DSA_TOPK),
            ap: a.take(ROWS * NA * PARTS * (AD + 2)),
            tok: a.take(n + WIN),
            step: a.take(3 * steps(n, run)),
            uses: a.take(n * TOP),
            items: a.take(n * TOP / 32 + EXPERTS),
        };
        (d, a.at)
    }
    fn own(&self, p: usize) -> *mut u32 {
        self.far[p].cast()
    }
    fn theirs(&self, p: usize, run: usize) -> *mut u32 {
        // SAFETY: `far` has room for both
        unsafe { self.own(p).add(run * WIDE) }
    }
}
/// Words of a row on its way: at most DIM values of 16 bits and its exponent.
const WIDE: usize = DIM / 2 + 1;
/// Whether a last matrix's inputs may travel in place of its addends: wider ones are no fewer bytes, and each card would do both halves of the product.
fn narrow(m: &Mat) -> bool {
    m.k <= DIM
}
/// (position, 0, bank) of every `ROWS` rows, of every run, and of what the drafter has to catch up on.
fn steps(n: usize, run: usize) -> usize {
    n.div_ceil(ROWS) + n.div_ceil(run) + 1
}
struct Host {
    ids: PinnedHost<i32>,
    uses: PinnedHost<i32>,
    items: PinnedHost<Item>,
    ints: PinnedHost<i32>,
    /// the CPU's inputs and its outputs, a row a use
    lat: PinnedHost<f32>,
    out: PinnedHost<f32>,
    /// without a direct link: what is on its way, [card that sent it][place][run][2 WIDE]
    part: Option<PinnedHost<f32>>,
}
struct Marks {
    /// by place: what this card sends is computed / has been sent; what the other card sent may be overwritten there
    made: [Event; PLACES],
    sent: [Event; PLACES],
    free: [Event; PLACES],
    /// without a direct link: it has arrived in `far` / may be overwritten there
    got: [Event; PLACES],
    summed: [Event; PLACES],
    routed: Event,
    lat: Event,
}
/// What is on its way between the cards: the addends (or inputs) of a mixer's or a feed-forward layer's last matrix, the experts' sums, the drafter's first product.
#[derive(Clone, Copy, PartialEq)]
enum What {
    Mix,
    Ffn,
    Sums,
    Draft,
}
/// Rows `s .. s + t` of block `b`, in place `p`.
#[derive(Clone, Copy)]
struct Flight {
    what: What,
    b: usize,
    p: usize,
    s: usize,
    t: usize,
}
/// A layer's experts: calls in their order (a missing expert has the slot of its staging batch), and the copies that have still to be asked for, from batch `next` on.
struct Plan {
    calls: Vec<Call>,
    at: usize,
    copies: Vec<Vec<(usize, usize)>>,
    next: usize,
    sent: usize,
}
struct Call {
    items: std::ops::Range<usize>,
    base: usize,
    batch: Option<usize>,
}
/// The staging ring. A thread per card issues its copies, because the driver blocks a caller whose stream holds too many: the launching thread must not be that one.
struct Ring {
    /// by card and part of the ring: its batch has arrived / been used
    here: [Vec<Event>; 2],
    used: [Vec<Event>; 2],
    /// batches whose copies and `here` have been issued
    issued: [AtomicUsize; 2],
    failed: AtomicBool,
}
// SAFETY: events may be used from any thread; who records and who waits is ordered by the channel and by `issued`
unsafe impl Send for Ring {}
unsafe impl Sync for Ring {}
type Batch = (usize, Vec<(usize, usize)>);
struct Stager {
    ring: Arc<Ring>,
    jobs: Vec<Sender<Batch>>,
    threads: Vec<JoinHandle<()>>,
}
impl Stager {
    fn new(en: &Nemo, tier: &tier::Tier) -> R<Stager> {
        let evs = |c: usize| -> R<Vec<Event>> {
            en.on(c)?;
            (0..BATCHES).map(|_| Event::new().map_err(e)).collect()
        };
        let ring = Arc::new(Ring { here: [evs(0)?, evs(1)?], used: [evs(0)?, evs(1)?], issued: Default::default(), failed: AtomicBool::new(false) });
        let (mut jobs, mut threads) = (vec![], vec![]);
        for c in 0..2 {
            let (tx, rx) = channel::<Batch>();
            let (ring, mv) = (ring.clone(), tier.mover());
            jobs.push(tx);
            threads.push(std::thread::spawn(move || {
                for (b, list) in rx {
                    if let Err(m) = mv.batch(c, &list, &ring.used[c][b % BATCHES], &ring.here[c][b % BATCHES]) {
                        eprintln!("[nemo] staging experts: {m}");
                        ring.failed.store(true, Release);
                    }
                    ring.issued[c].store(b + 1, Release);
                }
            }));
        }
        Ok(Stager { ring, jobs, threads })
    }
    /// Copies batch `b` as soon as the cards are done with what was in its place: all uses of batch `b - BATCHES` have been launched. Batches come in order.
    fn send(&self, b: usize, list: &[(usize, usize)]) {
        // the threads end only after `jobs` is dropped
        self.jobs.iter().for_each(|j| j.send((b, list.to_vec())).unwrap());
    }
    /// The current stream, card `c`'s, waits for batch `b`.
    fn wait(&self, c: usize, b: usize) -> R<()> {
        while self.ring.issued[c].load(Acquire) <= b {
            std::hint::spin_loop();
        }
        if self.ring.failed.load(Acquire) {
            return Err("copying an expert into VRAM failed".into());
        }
        self.ring.here[c][b % BATCHES].wait().map_err(e)
    }
}
impl Drop for Stager {
    fn drop(&mut self) {
        self.jobs.clear();
        self.threads.drain(..).for_each(|t| drop(t.join()));
    }
}
/// Seconds spent on: waiting for routings, sorting them and launching the experts; experts used by chunk and layer, of those copied.
#[derive(Default, Debug, Clone, Copy)]
pub struct Read {
    pub wait: f64,
    pub plan: f64,
    pub experts: usize,
    pub copied: usize,
    /// copied before the routing was known, and of those not needed
    pub ahead: usize,
    pub wasted: usize,
    /// computed by the CPU, for how many rows in all; seconds spent waiting for that
    pub cpu: usize,
    pub cpu_rows: usize,
    pub cpu_wait: f64,
    /// experts copied for 1, 2, 3-4, 5-8, 9-16, 17-32 and more rows
    pub rows: [usize; 7],
}
struct Reader<'a> {
    /// the recurrence on the tensor cores (NM85)
    solve: bool,
    en: &'a Nemo<'a>,
    desk: [Desk; 2],
    marks: [Marks; 2],
    copies: Stager,
    /// before `host`: its threads end before their buffers
    cpu: bulk::Bulk,
    host: Host,
    /// first staging place (two a slot)
    stage: usize,
    place: usize,
    /// rows of a run, tokens of this chunk
    run: usize,
    len: usize,
    /// what is on its way, the oldest first, and the streams that carry it
    fly: std::collections::VecDeque<Flight>,
    /// by phase (`What::Mix`, `What::Ffn`), what is exchanged: addends (none), or inputs for the other card's half of the last matrix, unpacked on each card
    other: [Option<[Dense; 2]>; 2],
    /// gate and way down of the next block with experts; the way up of the last one
    gates: Vec<[Dense; 2]>,
    /// this block's mixer
    mats: Vec<Vec<Dense>>,
    ups: Vec<Dense>,
    /// chunks of at least this many tokens exchange inputs: unpacking the other card's halves takes 0.1 s a chunk whatever its length (NM44)
    long: usize,
    share: bool,
    side: [*mut std::ffi::c_void; 2],
    side_in: [*mut std::ffi::c_void; 2],
    /// staging batches begun so far; batch b uses part b % BATCHES of the ring
    batch: usize,
    /// experts of the next MoE layer that are on their way already, and their slots
    ahead: Vec<(usize, usize, usize)>,
    guess: bool,
    /// an expert is copied ahead if that many uses are to be expected
    least: f32,
    /// missing experts with at most `few` uses are the CPU's
    few: usize,
    /// microseconds: the CPU's for an expert, for each of its rows, PCIe's for a half
    cost: [f64; 3],
    /// its uses in this layer: where they stand in `uses`, how many
    mine: (usize, usize),
    down: *mut std::ffi::c_void,
    stat: Read,
}
unsafe fn copy<T>(dst: *mut T, src: *const T, n: usize) -> R<()> {
    cu::copy_raw(dst.cast(), src.cast(), n * std::mem::size_of::<T>()).map_err(e)
}

/// Unpacks `m` one behind the other from `at` on.
unsafe fn unpack<const N: usize>(mut at: *mut u32, m: [&Mat; N]) -> R<[Dense; N]> {
    let mut o = vec![];
    for m in m {
        o.push(m.unpack(at).map_err(e)?);
        at = at.add(m.dense_words());
    }
    o.try_into().map_err(|_| "matrices".into())
}

impl<'a> Nemo<'a> {
    /// Words that unpacked matrices take at most: a mixer's, the other card's half of its last one, a feed-forward layer's (with the way up from the experts), the same, a router's.
    /// Each phase has its own, because the next one begins while runs of it are on their way.
    fn rooms(&self) -> [usize; 5] {
        let mut r = [0; 5];
        let mut most = |i: usize, m: &[&Mat]| r[i] = r[i].max(m.iter().map(|m| m.dense_words()).sum());
        for c in &self.cards {
            for b in &c.blocks {
                match &b.mix {
                    Mix::Gdp { inp, out, .. } => { most(0, &[inp, out]); most(1, &[out]) }
                    Mix::Dsa { q, kv, out, iq, iw, .. } => { most(0, &[q, kv, out, iq, iw]); most(1, &[out]) }
                }
                let Some(f) = &b.ffn else { continue };
                most(2, &[&f.up, &f.down]);
                if narrow(&f.down) {
                    most(3, &[&f.down]);
                }
                if let Some(q) = &f.moe {
                    most(2, &[&f.up, &f.down, &q.up]);
                    most(4, &[&q.gate, &q.down]);
                }
            }
            if let Some(Draft { eh, mix: Mix::Dsa { kv, .. }, .. }) = &c.draft {
                most(0, &[eh, kv]);
            }
        }
        r
    }
    /// Whether `read` can run here.
    pub fn reads_chunks(&self) -> bool {
        self.on(0).is_ok() && k::has_tc()
    }
    /// Reads `toks` as the next tokens of the conversation, `chunk` at a time; at least one more token must follow in a window, which gives the first logits.
    pub fn read(&self, st: &mut State, toks: &[u32], chunk: usize) -> R<Read> {
        if st.kept.is_some() {
            self.grow(st, st.pos + toks.len() + 1)?;
        }
        if st.kept.is_none() || st.pos + toks.len() >= st.cap || toks.iter().any(|&t| t as usize >= VOCAB) {
            return Err(format!("{} tokens at position {} of {}", toks.len(), st.pos, st.cap));
        }
        if toks.is_empty() {
            return Ok(Read::default());
        }
        self.unpark(st)?;
        self.names.lock().unwrap().see(toks);
        let n = chunk.min(toks.len()).next_multiple_of(ROWS);
        let (run, rooms) = (run_of(n), self.rooms());
        let mut tier = self.tier.lock().unwrap();
        let bytes = Desk::new(0, n, run, st.cap, rooms).1;
        let slots = bytes.div_ceil(SLOT) + BATCHES * BATCH;
        let loan = tier.lend(slots)?;
        let first = loan.at.0;
        let r = (|| {
            let desk = [0, 1].map(|c| Desk::new(self.pool[c] + (first + 2 * BATCHES * BATCH) * (SLOT / 2), n, run, st.cap, rooms).0);
            let marks = |c: usize| -> R<Marks> {
                self.on(c)?;
                let ev = || Event::new().map_err(e);
                let evs = || -> R<[Event; PLACES]> { Ok([ev()?, ev()?, ev()?, ev()?]) };
                Ok(Marks { made: evs()?, sent: evs()?, free: evs()?, got: evs()?, summed: evs()?, routed: ev()?, lat: ev()? })
            };
            fn host<T: Copy>(n: usize) -> R<PinnedHost<T>> {
                PinnedHost::new(n).map_err(e)
            }
            let layers = self.layers();
            let host = Host { ids: host(n * TOP)?, uses: host(layers * n * TOP)?, items: host(layers * (n * TOP / 32 + EXPERTS))?, ints: host(3 * steps(n, run) + n + WIN)?, lat: host(CPU * LATENT)?, out: host(CPU * LATENT)?,
                part: (!self.peer).then(|| host(2 * PLACES * 2 * run * WIDE)).transpose()? };
            let var = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
            let mut cost = [40.0, 30.0, 140.0];
            if let Ok(v) = std::env::var("WM_NEMO_COST") {
                v.split(':').zip(&mut cost).for_each(|(v, c)| *c = v.parse().unwrap_or(*c));
            }
            self.on(0)?;
            let down = cu::aux_stream(2).map_err(e)?;
            let side = |c: usize, k: usize| -> R<_> {
                self.on(c)?;
                cu::aux_stream(k).map_err(e)
            };
            let solve = k::has_tc() && std::env::var("WM_NEMO_GDP").as_deref() != Ok("0");
            let mut rd = Reader { solve, fly: Default::default(), other: [None; 2], gates: vec![], mats: vec![], ups: vec![], run, len: 0, cost, long: var("WM_NEMO_HALVES", 768), share: false, side: [side(0, 1)?, side(1, 1)?], side_in: [side(0, 0)?, side(1, 0)?], en: self, desk, marks: [marks(0)?, marks(1)?], copies: Stager::new(self, &tier)?, host, stage: first, place: 0, batch: 0, ahead: vec![], guess: std::env::var("WM_NEMO_AHEAD").as_deref() != Ok("0"), least: var("WM_NEMO_LEAST", 48) as f32, few: var("WM_NEMO_FEW", 8).min(bulk::USERS), cpu: bulk::Bulk::new(var("WM_NEMO_THREADS", 12)), mine: (0, 0), down, stat: Read::default() };
            // tests: with WM_SMS=48 WM_NEMO_SLOTS=7503 two RTX 6000s are close to two RTX 5000s
            let _ballast = [0, 1].map(|c| self.on(c).and_then(|_| k::Ballast::wanted().map_err(e)));
            for t in toks.chunks(n) {
                // SAFETY: the buffers lie in the lent slots and in `st`, both held until the streams are drained below
                let r = unsafe { rd.chunk(st, &mut tier, t, n) };
                for c in 0..2 {
                    self.on(c)?;
                    cu::stream_synchronize().map_err(e)?;
                }
                r?;
                tier.pass(t.len());
                st.pos += t.len();
                st.last = vec![t[t.len() - 1]];
                st.kept = Some(1);
            }
            Ok(rd.stat)
        })();
        drop(loan);
        tier.reclaim()?;
        r
    }
}
impl Reader<'_> {
    /// Rows from `x` through dense matrices: y [t][ldy].
    unsafe fn mm(&self, c: usize, m: Dense, x: *const f32, ld: usize, y: *mut f32, ldy: usize, t: usize, round: bool) -> R<()> {
        let d = &self.desk[c];
        k::mm(m, x, ld, d.xh, d.ex, y, ldy, t, round).map_err(e)
    }
    /// Where what card `c` sends goes: into the other card, or, without a link, to page-locked memory. From there a kernel of the other card fetches it: a copy would
    /// stand in line behind the experts' (NM38).
    fn way(&self, c: usize, p: usize, rows: bool) -> *mut f32 {
        let d = &self.desk[1 - c];
        self.host.part.as_ref().map_or(if rows { d.theirs(p, self.run).cast() } else { d.far[p] }, |h| mp(h, (PLACES * c + p) * 2 * self.run * WIDE))
    }
    /// The last matrix of a phase on card `c`: its addends in their place, and what `send` takes when inputs travel.
    unsafe fn last(&self, what: What, c: usize, m: Dense, x: *const f32, t: usize) -> R<()> {
        let (d, p) = (&self.desk[c], self.place);
        if self.other[what as usize].is_none() {
            return self.mm(c, m, x, m.k, d.part[p], DIM, t, false);
        }
        let xh = d.own(p);
        let ex = xh.add(t.next_multiple_of(8) * m.k / 2).cast();
        k::rows(x, m.k, xh, ex, m.k, t).map_err(e)?;
        k::mul(m, xh, ex, d.part[p], DIM, t, false).map_err(e)
    }
    /// Both cards unpack the other one's half of a last matrix, if inputs are to travel. Nothing of this phase may be on its way.
    unsafe fn halves(&mut self, what: What, m: [&Mat; 2]) -> R<()> {
        let mut o = vec![];
        for c in (0..2).filter(|_| self.share && self.host.part.is_some() && narrow(m[0])) {
            self.en.on(c)?;
            o.push(m[1 - c].unpack_shared(self.desk[c].room[2 * what as usize + 1]).map_err(e)?);
        }
        self.other[what as usize] = o.try_into().ok();
        Ok(())
    }
    /// Before run `s ..` of a phase: what earlier phases have on its way for these rows must be in the streams, and there must be a free place.
    unsafe fn before(&mut self, what: What, b: usize, s: usize) -> R<()> {
        while self.fly.len() == PLACES || self.fly.front().is_some_and(|f| (f.what, f.b) != (what, b) && f.s <= s) {
            self.land()?;
        }
        Ok(())
    }
    /// Sends a run to the other card beside the computing: that takes milliseconds through the host, in which the cards can do the next runs (NM39).
    unsafe fn send(&mut self, what: What, b: usize, s: usize, t: usize) -> R<()> {
        // values of a 16-bit row, by the card that sends it
        let rows = match what {
            What::Sums => Some([LATENT; 2]),
            What::Draft => None,
            _ => self.other[what as usize].map(|o: [Dense; 2]| [o[1].k, o[0].k]),
        };
        let words = |c: usize| rows.map_or(t * DIM, |k| t.next_multiple_of(8) * (k[c] / 2 + 1));
        let p = self.place;
        self.place = (p + 1) % PLACES;
        for c in 0..2 {
            self.en.on(c)?;
            let (side, d) = (self.side[c], &self.desk[c]);
            self.marks[c].made[p].record().map_err(e)?;
            self.marks[c].made[p].wait_on(side).map_err(e)?;
            self.marks[1 - c].free[p].wait_on(side).map_err(e)?;
            let from = if rows.is_some() { d.own(p).cast() } else { d.part[p] };
            cu::copy_on(side, self.way(c, p, rows.is_some()).cast(), from.cast(), words(c) * 4).map_err(e)?;
            self.marks[c].sent[p].record_on(side).map_err(e)?;
        }
        for c in (0..2).filter(|_| self.host.part.is_some()) {
            self.en.on(c)?;
            let (side, own, d) = (self.side_in[c], &self.marks[c], &self.desk[c]);
            self.marks[1 - c].sent[p].wait_on(side).map_err(e)?;
            own.summed[p].wait_on(side).map_err(e)?;
            let to = if rows.is_some() { d.theirs(p, self.run).cast() } else { d.far[p] };
            k::fetch(to, self.way(1 - c, p, true), words(1 - c), side).map_err(e)?;
            own.free[p].record_on(side).map_err(e)?;
            own.got[p].record_on(side).map_err(e)?;
        }
        self.fly.push_back(Flight { what, b, p, s, t });
        Ok(())
    }
    /// The oldest run on its way arrives: into the streams, or for the drafter into `part`. False: there was none.
    unsafe fn land(&mut self) -> R<bool> {
        let Some(Flight { what, b, p, s, t }) = self.fly.pop_front() else { return Ok(false) };
        let (en, t8) = (self.en, t.next_multiple_of(8));
        for c in 0..2 {
            en.on(c)?;
            // its own copy must have been made too before the source is written again
            self.marks[c].sent[p].wait().map_err(e)?;
            let own = &self.marks[c];
            let (here, done) = if self.host.part.is_some() { (&own.got[p], &own.summed[p]) } else { (&self.marks[1 - c].sent[p], &own.free[p]) };
            here.wait().map_err(e)?;
            let d = &self.desk[c];
            let (mine, theirs) = (d.own(p), d.theirs(p, self.run));
            if what == What::Draft {
                k::sum(d.part[p], d.far[p], d.part[p], (t * DIM) as i32, 1).map_err(e)?;
                done.record().map_err(e)?;
                continue;
            }
            let bl = &en.cards[c].blocks[b];
            let h = d.h.add(s * STREAMS * DIM);
            if what == What::Sums {
                let (f, q) = bl.ffn.as_ref().and_then(|f| f.moe.as_ref().map(|q| (f, q))).unwrap();
                let ex = |xh: *mut u32| xh.add(t8 * LATENT / 2) as *const i32;
                k::sums(mine, ex(mine), theirs, ex(theirs), q.norm.as_ptr(), d.xh, d.ex, t as i32, EPS).map_err(e)?;
                done.record().map_err(e)?;
                k::mul(self.ups[c], d.xh, d.ex, d.r, DIM, t, true).map_err(e)?;
                k::write(h, d.r, null(), null(), f.conn.write.as_ptr(), t as i32, 0).map_err(e)?;
                continue;
            }
            let mut other = d.far[p];
            if let Some(o) = self.other[what as usize] {
                k::mul(o[c], theirs, theirs.add(t8 * o[c].k / 2).cast(), d.r, DIM, t, false).map_err(e)?;
                other = d.r;
            }
            let conn = if what == What::Mix { &bl.conn } else { &bl.ffn.as_ref().unwrap().conn };
            k::write(h, d.part[p], other, conn.keep.as_ptr(), conn.write.as_ptr(), t as i32, 1).map_err(e)?;
            done.record().map_err(e)?;
        }
        // block b's last word on these rows: the next one can choose their experts
        let f = en.cards[0].blocks.get(b).and_then(|b| b.ffn.as_ref());
        let last = match what {
            What::Mix => f.is_none(),
            What::Ffn => f.is_some_and(|f| f.moe.is_none()),
            What::Sums => true,
            What::Draft => false,
        };
        if last && self.chooses(b + 1) {
            self.route(b + 1, s, t)?;
        }
        Ok(true)
    }
    /// Whether block `b` has experts.
    fn chooses(&self, b: usize) -> bool {
        self.en.cards[0].blocks.get(b).and_then(|b| b.ffn.as_ref()).is_some_and(|f| f.moe.is_some())
    }
    /// The experts of block `b` for a run and their inputs. The host gets the choice with the chunk's last run.
    unsafe fn route(&mut self, b: usize, s: usize, t: usize) -> R<()> {
        if s == 0 {
            self.gates.clear();
        }
        for c in 0..2 {
            self.en.on(c)?;
            let (d, q) = (&self.desk[c], self.en.cards[c].blocks[b].ffn.as_ref().and_then(|f| f.moe.as_ref()).unwrap());
            if s == 0 {
                self.gates.push(unpack(d.room[4], [&q.gate, &q.down])?);
            }
            let [gate, down] = self.gates[c];
            k::read(d.h.add(s * STREAMS * DIM), q.read.as_ptr(), q.pre.as_ptr(), d.x, null_mut(), t as i32, EPS).map_err(e)?;
            self.mm(c, gate, d.x, DIM, d.logit, EXPERTS, t, false)?;
            k::mul(down, d.xh, d.ex, d.lat, LATENT, t, true).map_err(e)?;
            k::route(d.logit, q.bias.as_ptr(), d.ids.add(s * TOP), d.w.add(s * TOP), t as i32).map_err(e)?;
            k::lat(d.lat, d.lat_h.add(s * LATENT / 2), d.lat_ex.add(s), t as i32).map_err(e)?;
            if c == 0 && s + t == self.len {
                copy(mp(&self.host.ids, 0), d.ids, self.len * TOP)?;
                self.marks[0].routed.record().map_err(e)?;
            }
        }
        Ok(())
    }
    /// `toks` through the model; `n`: rows the working memory is laid out for.
    unsafe fn chunk(&mut self, st: &mut State, tier: &mut tier::Tier, toks: &[u32], n: usize) -> R<()> {
        let (en, len, pos, kept, run) = (self.en, toks.len(), st.pos, st.kept.unwrap(), self.run);
        (self.len, self.share) = (len, len >= self.long);
        let subs: Vec<(usize, usize)> = (0..len).step_by(run).map(|s| (s, run.min(len - s))).collect();
        let (by_rows, by_sub) = (0, n.div_ceil(ROWS));
        let old = by_sub + n.div_ceil(run);
        // the tokens, then what the last window's hidden states are paired with
        let pairs = if st.follow && en.cards[0].draft.is_some() { kept } else { 0 };
        let v = self.host.ints.as_mut_slice();
        for i in 0..n.div_ceil(ROWS) {
            v[3 * (by_rows + i)..][..3].copy_from_slice(&[(pos + i * ROWS) as i32, 0, 0]);
        }
        for i in 0..n.div_ceil(run) {
            v[3 * (by_sub + i)..][..3].copy_from_slice(&[(pos + i * run) as i32, 0, if i == 0 { kept.max(1) as i32 - 1 } else { 0 }]);
        }
        v[3 * old..][..3].copy_from_slice(&[(pos - pairs) as i32, 0, 0]);
        let at = 3 * steps(n, run);
        v[at..].iter_mut().zip(toks).for_each(|(o, &t)| *o = t as i32);
        for (r, o) in v[at + n..][..pairs].iter_mut().enumerate() {
            *o = *st.last.get(r + 1).filter(|_| r + 1 < pairs).unwrap_or(&toks[0]) as i32;
        }
        for c in 0..2 {
            en.on(c)?;
            let d = &self.desk[c];
            copy(d.step, mp(&self.host.ints, 0), at)?;
            copy(d.tok, mp(&self.host.ints, at), n + WIN)?;
            k::embed(d.tok, en.emb.as_slice().as_ptr(), d.h, STREAMS as i32, len as i32).map_err(e)?;
        }
        self.prefetch(tier, 0, len)?;
        for &(s, t) in subs.iter().filter(|_| self.chooses(0)).collect::<Vec<_>>() {
            self.route(0, s, t)?;
        }
        let mut layer = 0;
        for b in 0..BLOCKS {
            let bl = [&en.cards[0].blocks[b], &en.cards[1].blocks[b]];
            match &bl[0].mix {
                Mix::Gdp { .. } => self.recurrence(st, b, bl, &subs, by_sub)?,
                Mix::Dsa { .. } => self.attention(st, b, bl, &subs, pos, by_sub, by_rows)?,
            }
            if let (Some(f0), Some(f1)) = (&bl[0].ffn, &bl[1].ffn) {
                let mut plan = None;
                if f0.moe.is_some() {
                    let (mut p, jobs) = self.plan(tier, layer, len, n)?;
                    while self.call(&mut p, 0)? {}
                    if !jobs.is_empty() {
                        self.marks[0].lat.synchronize().map_err(e)?;
                        self.cpu.start(jobs);
                    }
                    plan = Some(p);
                }
                self.feed_forward(b, [f0, f1], &subs, plan.as_mut())?;
                if let Some(mut p) = plan {
                    // what the feed-forward layer has on its way arrives behind experts
                    while self.call(&mut p, usize::MAX)? {
                        self.land()?;
                    }
                    self.batch = p.next + p.copies.len();
                    layer += 1;
                    if layer < en.layers() {
                        self.prefetch(tier, layer, len)?;
                    }
                    self.few(len)?;
                    self.sums(b, &subs)?;
                }
            }
            // the sooner the next block's experts are known, the sooner they can be on their way
            while self.chooses(b + 1) && self.land()? {}
        }
        while self.land()? {}
        self.finish(st, &subs, len, pairs, n, by_sub, old)
    }
    /// The feed-forward layer of block `b`; it needs nothing of the experts, so those that have been copied ahead go between its runs.
    unsafe fn feed_forward(&mut self, b: usize, f: [&Ffn; 2], subs: &[(usize, usize)], mut plan: Option<&mut Plan>) -> R<()> {
        let mut m = vec![];
        self.ups.clear();
        for c in 0..2 {
            self.en.on(c)?;
            let room = self.desk[c].room[2];
            m.push(unpack(room, [&f[c].up, &f[c].down])?);
            if let Some(q) = &f[c].moe {
                self.ups.push(q.up.unpack(room.add(f[c].up.dense_words() + f[c].down.dense_words())).map_err(e)?);
            }
        }
        self.halves(What::Ffn, [&f[0].down, &f[1].down])?;
        for &(s, t) in subs {
            self.before(What::Ffn, b, s)?;
            for c in 0..2 {
                self.en.on(c)?;
                let (d, w) = (&self.desk[c], f[c].inter);
                k::read(d.h.add(s * STREAMS * DIM), f[c].conn.read.as_ptr(), f[c].norm.as_ptr(), d.x, null_mut(), t as i32, EPS).map_err(e)?;
                self.mm(c, m[c][0], d.x, DIM, d.u, w, t, true)?;
                k::relu2(d.u, null_mut(), w as i32, t as i32).map_err(e)?;
                self.last(What::Ffn, c, m[c][1], d.u, t)?;
            }
            self.send(What::Ffn, b, s, t)?;
            if let Some(p) = &mut plan {
                let ahead = p.next;
                self.call(p, ahead)?;
            }
        }
        Ok(())
    }
    unsafe fn recurrence(&mut self, st: &mut State, b: usize, bl: [&Block; 2], subs: &[(usize, usize)], by_sub: usize) -> R<()> {
        for (i, &(s, t)) in subs.iter().enumerate() {
            self.before(What::Mix, b, s)?;
            if i == 0 {
                self.mixer(bl)?;
            }
            for c in 0..2 {
                self.en.on(c)?;
                let d = &self.desk[c];
                let Mix::Gdp { conv, a, dt, norm, .. } = &bl[c].mix else { unreachable!() };
                k::read(d.h.add(s * STREAMS * DIM), bl[c].conn.read.as_ptr(), bl[c].norm.as_ptr(), d.x, null_mut(), t as i32, EPS).map_err(e)?;
                self.mm(c, self.mats[c][0], d.x, DIM, d.u, LD, t, true)?;
                let (cst, state) = st.side[c].gdp[b].as_mut().unwrap();
                let (gate, alpha) = (d.u.add(CH), d.u.add(CH + NH * DV));
                let step = d.step.add(3 * (by_sub + i)) as *const i32;
                if self.solve {
                    k::gdp_tc(d.u, LD as i32, conv.as_ptr(), cst.as_mut_ptr(), alpha, alpha.add(NH), a.as_ptr(), dt.as_ptr(), state.as_mut_ptr(), step, gate, norm.as_ptr(), d.xh.cast(), d.o, NH as i32, t as i32, EPS).map_err(e)?;
                } else {
                    k::gdp_chunk(d.u, LD as i32, conv.as_ptr(), cst.as_mut_ptr(), alpha, alpha.add(NH), a.as_ptr(), dt.as_ptr(), state.as_mut_ptr(), step, gate, norm.as_ptr(), d.kv, d.o, NH as i32, t as i32, EPS).map_err(e)?;
                }
                self.last(What::Mix, c, self.mats[c][1], d.o, t)?;
            }
            self.send(What::Mix, b, s, t)?;
        }
        Ok(())
    }
    /// Unpacks a mixer's matrices: `inp`, `out`, or `q`, `kv`, `out`, `iq`, `iw`.
    unsafe fn mixer(&mut self, bl: [&Block; 2]) -> R<()> {
        self.mats.clear();
        let mut outs = vec![];
        for c in 0..2 {
            self.en.on(c)?;
            let room = self.desk[c].room[0];
            let (m, out) = match &bl[c].mix {
                Mix::Gdp { inp, out, .. } => (unpack(room, [inp, out])?.to_vec(), out),
                Mix::Dsa { q, kv, out, iq, iw, .. } => (unpack(room, [q, kv, out, iq, iw])?.to_vec(), out),
            };
            self.mats.push(m);
            outs.push(out);
        }
        self.halves(What::Mix, [outs[0], outs[1]])
    }
    /// Keys, values and indexer keys of the rows in `x` into the caches of block `b`.
    unsafe fn caches(&self, st: &mut State, c: usize, b: usize, kv: Dense, kn: &[Fb; 2], x: *const f32, step: *const i32, t: usize) -> R<()> {
        let d = &self.desk[c];
        let (keys, vals, ik) = st.side[c].dsa[b].as_mut().unwrap();
        let ld = 2 * AD + ID;
        self.mm(c, kv, x, DIM, d.kv, ld, t, true)?;
        k::put(d.kv, ld as i32, keys.as_mut_ptr(), step, AD as i32, t as i32).map_err(e)?;
        k::put(d.kv.add(AD), ld as i32, vals.as_mut_ptr(), step, AD as i32, t as i32).map_err(e)?;
        k::layer_norm(d.kv.add(2 * AD), ld as i32, kn[0].as_ptr(), kn[1].as_ptr(), d.o, null_mut(), ID as i32, t as i32, LN_EPS).map_err(e)?;
        k::put(d.o, ID as i32, ik.as_mut_ptr(), step, ID as i32, t as i32).map_err(e)
    }
    #[allow(clippy::too_many_arguments)]
    unsafe fn attention(&mut self, st: &mut State, b: usize, bl: [&Block; 2], subs: &[(usize, usize)], pos: usize, by_sub: usize, by_rows: usize) -> R<()> {
        let top = DSA_TOPK;
        for (i, &(s, t)) in subs.iter().enumerate() {
            self.before(What::Mix, b, s)?;
            if i == 0 {
                self.mixer(bl)?;
            }
            for c in 0..2 {
                self.en.on(c)?;
                let &[q, kv, out, iq, iw] = &self.mats[c][..] else { unreachable!() };
                let Mix::Dsa { kn, qn, tc, fit, .. } = &bl[c].mix else { unreachable!() };
                let d = &self.desk[c];
                k::read(d.h.add(s * STREAMS * DIM), bl[c].conn.read.as_ptr(), bl[c].norm.as_ptr(), d.x, null_mut(), t as i32, EPS).map_err(e)?;
                self.caches(st, c, b, kv, kn, d.x, d.step.add(3 * (by_sub + i)), t)?;
                k::mul(q, d.xh, d.ex, d.u, NA * AD, t, true).map_err(e)?;
                if pos + s + t > top {
                    k::layer_norm(d.x, D, qn[0].as_ptr(), qn[1].as_ptr(), d.r, null_mut(), D, t as i32, LN_EPS).map_err(e)?;
                    self.mm(c, iq, d.r, DIM, d.iq, IHEADS * ID, t, true)?;
                    self.mm(c, iw, d.x, DIM, d.iw, IHEADS, t, true)?;
                }
                let (keys, vals, ik) = st.side[c].dsa[b].as_ref().unwrap();
                for a in (0..t).step_by(ROWS) {
                    let (n, step) = (ROWS.min(t - a), d.step.add(3 * (by_rows + (s + a) / ROWS)) as *const i32);
                    let bound = pos + s + a + n;
                    let sparse = bound > top;
                    if sparse && *tc {
                        k::select_tc(d.iq.add(a * IHEADS * ID), d.iw.add(a * IHEADS), ik.as_ptr(), d.score, d.sel, step, bound as i32, n as i32, top as i32, d.xh, lists(d.aw)).map_err(e)?;
                    } else if sparse {
                        k::select(d.iq.add(a * IHEADS * ID), d.iw.add(a * IHEADS), ik.as_ptr(), d.score, bound as i32, d.sel, step, bound as i32, n as i32, top as i32).map_err(e)?;
                    }
                    let (q, o, sel) = (d.u.add(a * NA * AD), d.o.add(a * NA * AD), if sparse { d.sel } else { null() });
                    if let &Some((ke, ve)) = fit {
                        k::attn_tc(q, keys.as_ptr(), vals.as_ptr(), sel, d.ap, PARTS as i32, o, null_mut(), NA as i32, step, bound as i32, n as i32, top as i32, ke, ve).map_err(e)?;
                    } else {
                        k::attn(q, keys.as_ptr(), vals.as_ptr(), sel, d.aw, top as i32, d.ap, PARTS as i32, o, null_mut(), NA as i32, step, bound as i32, n as i32, top as i32).map_err(e)?;
                    }
                }
                self.last(What::Mix, c, out, d.o, t)?;
            }
            self.send(What::Mix, b, s, t)?;
        }
        Ok(())
    }
    /// Starts copying what layer `layer` will probably miss: at most a ring full, so nothing waits for a routing that is not known yet.
    unsafe fn prefetch(&mut self, tier: &tier::Tier, layer: usize, len: usize) -> R<()> {
        self.ahead.clear();
        if !self.guess {
            return Ok(());
        }
        let list = tier.likely(layer, len, self.least, BATCHES * BATCH);
        for (i, l) in list.chunks(BATCH).enumerate() {
            let b = self.batch + i;
            let slot = |j: usize| b % BATCHES * BATCH + j;
            self.copies.send(b, &l.iter().enumerate().flat_map(|(j, &x)| tier.staged(layer * EXPERTS + x, self.stage, slot(j)).1).collect::<Vec<_>>());
            self.ahead.extend(l.iter().enumerate().map(|(j, &x)| (x, slot(j), b)));
        }
        self.stat.ahead += list.len();
        Ok(())
    }
    /// Which experts of MoE layer `layer` the chunk needs, once the cards have chosen, and who computes them: calls for the cards, jobs for the CPU, whose inputs are on their way.
    unsafe fn plan(&mut self, tier: &mut tier::Tier, layer: usize, len: usize, n: usize) -> R<(Plan, Vec<bulk::Job>)> {
        let t0 = Instant::now();
        self.marks[0].routed.synchronize().map_err(e)?;
        let t1 = Instant::now();
        let ids = &self.host.ids.as_slice()[..len * TOP];
        tier.learn(layer, ids);
        // uses by expert: those in VRAM first
        let mut count = [0usize; EXPERTS + 1];
        ids.iter().for_each(|&x| count[x as usize] += 1);
        // (expert, staging slot, staging batch): those in VRAM, those on their way, then the others in new batches
        let mut order: Vec<(usize, usize, Option<usize>)> = vec![];
        let mut miss = vec![];
        let mut early = [None; EXPERTS];
        self.ahead.iter().for_each(|&(x, s, b)| early[x] = Some((s, b)));
        let next = self.ahead.last().map_or(self.batch, |a| a.2 + 1);
        for x in (0..EXPERTS).filter(|&x| count[x] > 0) {
            match (tier.slot(layer * EXPERTS + x), early[x]) {
                (s, _) if s >= 0 => order.push((x, 0, None)),
                (_, None) => miss.push(x),
                _ => {}
            }
        }
        // the CPU's: those with the fewest uses
        let mut own = vec![];
        if self.few > 0 {
            miss.sort_by_key(|&x| (count[x], x));
            let mut left = CPU;
            // as many as keep it busy no longer than PCIe is with the rest (NM45): both work beside the block's mixer
            let halves = |x: usize| tier.staged(layer * EXPERTS + x, self.stage, 0).1.len() as f64;
            let (mut cpu, mut link) = (0.0, miss.iter().map(|&x| halves(x)).sum::<f64>() * self.cost[2]);
            let n = miss.iter().take_while(|&&x| {
                cpu += self.cost[0] + self.cost[1] * count[x] as f64;
                let more = if self.cost[2] > 0.0 { cpu <= link } else { count[x] <= self.few };
                link -= halves(x) * self.cost[2];
                more && left.checked_sub(count[x]).map(|l| left = l).is_some()
            }).count();
            own = miss.drain(..n).collect::<Vec<usize>>();
            miss.sort_unstable();
        }
        let staged = self.ahead.iter().filter(|a| count[a.0] > 0).count();
        order.extend(self.ahead.iter().filter(|a| count[a.0] > 0).map(|&(x, s, b)| (x, s, Some(b))));
        order.extend(miss.iter().enumerate().map(|(j, &x)| (x, (next + j / BATCH) % BATCHES * BATCH + j % BATCH, Some(next + j / BATCH))));
        let copies: Vec<Vec<(usize, usize)>> = order[order.len() - miss.len()..].chunks(BATCH).map(|l| l.iter().flat_map(|o| tier.staged(layer * EXPERTS + o.0, self.stage, o.1).1).collect()).collect();
        self.stat.experts += order.len();
        self.stat.copied += miss.len() + staged;
        self.stat.wasted += self.ahead.len() - staged;
        for o in order.iter().filter(|o| o.2.is_some()) {
            self.stat.rows[(count[o.0].next_power_of_two().trailing_zeros() as usize).min(6)] += 1;
        }
        let (mut first, mut sum) = ([0usize; EXPERTS], 0);
        for &(x, ..) in &order {
            first[x] = sum;
            sum += count[x];
        }
        self.mine = (sum, 0);
        for &x in &own {
            first[x] = sum;
            sum += count[x];
        }
        self.mine.1 = sum - self.mine.0;
        let (cap_u, cap_i) = (n * TOP, n * TOP / 32 + EXPERTS);
        let uses = &mut self.host.uses.as_mut_slice()[layer * cap_u..][..len * TOP];
        let mut at = first;
        for (u, &x) in ids.iter().enumerate() {
            uses[at[x as usize]] = u as i32;
            at[x as usize] += 1;
        }
        let mut jobs = vec![];
        if !own.is_empty() {
            self.en.on(0)?;
            let (at, d) = (self.mine.0, &self.desk[0]);
            k::hand(d.lat_h, d.lat_ex, uses[at..].as_ptr(), mp(&self.host.lat, 0), self.mine.1, self.down).map_err(e)?;
            self.marks[0].lat.record_on(self.down).map_err(e)?;
            let (x0, y0) = (self.host.lat.as_slice().as_ptr(), self.host.out.as_mut_slice().as_mut_ptr());
            // the largest first; at most USERS rows a job
            for &x in own.iter().rev() {
                for r in (first[x] - at..first[x] - at + count[x]).step_by(bulk::USERS) {
                    let end = (first[x] - at + count[x]).min(r + bulk::USERS);
                    jobs.push(bulk::Job { w: tier.ram(layer * EXPERTS + x), x: (r..end).map(|r| x0.add(r * LATENT)).collect(), y: y0.add(r * LATENT) });
                }
            }
            self.stat.cpu += own.len();
            self.stat.cpu_rows += self.mine.1;
        }
        // calls: runs of items with at most ACT uses
        let (mut calls, mut ni): (Vec<Call>, usize) = (vec![], 0);
        let items = &mut self.host.items.as_mut_slice()[layer * cap_i..][..cap_i];
        let mut held = 0;
        for &(x, slot, batch) in &order {
            if calls.last().is_none_or(|c| c.batch != batch || held + count[x] > ACT.max(n)) {
                calls.push(Call { items: ni..ni, base: first[x], batch });
                held = 0;
            }
            held += count[x];
            let (up, down) = tier.staged(layer * EXPERTS + x, self.stage, slot).0;
            for u in (0..count[x]).step_by(32) {
                items[ni] = Item { up, down, first: (first[x] + u) as i32, n: 32.min(count[x] - u) as i32 };
                ni += 1;
            }
            calls.last_mut().unwrap().items.end = ni;
        }
        for c in 0..2 {
            self.en.on(c)?;
            let d = &self.desk[c];
            k::pull(d.uses, mp(&self.host.uses, layer * cap_u), (len * TOP) as i32).map_err(e)?;
            k::pull(d.items.cast(), mp(&self.host.items, layer * cap_i).cast(), (ni * std::mem::size_of::<Item>() / 4) as i32).map_err(e)?;
        }
        self.stat.wait += (t1 - t0).as_secs_f64();
        self.stat.plan += t1.elapsed().as_secs_f64();
        Ok((Plan { calls, at: 0, copies, next, sent: 0 }, jobs))
    }
    /// Launches the next call of `p` if it is for experts in VRAM or of a staging batch below `end`. False: it is not, or there is none.
    unsafe fn call(&mut self, p: &mut Plan, end: usize) -> R<bool> {
        let Some(call) = p.calls.get(p.at).filter(|c| c.batch.is_none_or(|b| b < end)) else { return Ok(false) };
        // a batch may take the place of one whose calls are all launched
        while p.sent < p.copies.len() && p.next + p.sent < call.batch.unwrap_or(self.batch) + BATCHES {
            self.copies.send(p.next + p.sent, &p.copies[p.sent]);
            p.sent += 1;
        }
        for c in 0..2 {
            self.en.on(c)?;
            let d = &self.desk[c];
            if let Some(b) = call.batch {
                self.copies.wait(c, b)?;
            }
            k::chunk_experts(self.en.pool[c] as *const u8, d.items.add(call.items.start), d.uses, call.base as i32, d.lat_h, d.lat_ex, d.inner, d.out, FF as i32, call.items.len() as i32).map_err(e)?;
            if let Some(b) = call.batch.filter(|_| p.calls.get(p.at + 1).is_none_or(|n| n.batch != call.batch)) {
                self.copies.ring.used[c][b % BATCHES].record().map_err(e)?;
            }
        }
        p.at += 1;
        Ok(true)
    }
    /// The CPU's outputs, on card 0; card 1's halves of them are zero.
    unsafe fn few(&mut self, len: usize) -> R<()> {
        let (at, n) = self.mine;
        debug_assert!(at + n <= len * TOP);
        if n == 0 {
            return Ok(());
        }
        let t = Instant::now();
        self.cpu.finish();
        self.stat.cpu_wait += t.elapsed().as_secs_f64();
        for c in 0..2 {
            self.en.on(c)?;
            let d = &self.desk[c];
            k::place(d.out, d.uses.add(at), if c == 0 { self.host.out.as_slice().as_ptr() } else { null() }, n as i32).map_err(e)?;
        }
        Ok(())
    }
    /// Sends both cards' weighted sums of the experts' outputs.
    unsafe fn sums(&mut self, b: usize, subs: &[(usize, usize)]) -> R<()> {
        for &(s, t) in subs {
            self.before(What::Sums, b, s)?;
            for c in 0..2 {
                self.en.on(c)?;
                let d = &self.desk[c];
                let h = d.own(self.place);
                k::mix(d.out.add(s * TOP * LATENT), d.w.add(s * TOP), h, h.add(t.next_multiple_of(8) * LATENT / 2).cast(), t as i32).map_err(e)?;
            }
            self.send(What::Sums, b, s, t)?;
        }
        Ok(())
    }
    /// The drafter's cache for the pairs these tokens complete, and the last hidden state for the window that follows.
    #[allow(clippy::too_many_arguments)]
    unsafe fn finish(&mut self, st: &mut State, subs: &[(usize, usize)], len: usize, pairs: usize, n: usize, by_sub: usize, old: usize) -> R<()> {
        let en = self.en;
        let draft = [en.cards[0].draft.as_ref(), en.cards[1].draft.as_ref()];
        let mut m = vec![];
        for c in 0..2 {
            en.on(c)?;
            let Some(Draft { eh, mix: Mix::Dsa { kv, .. }, .. }) = draft[c] else { continue };
            let d = &self.desk[c];
            m.push(unpack(d.room[0], [eh, kv])?);
        }
        // rows of hidden states, where their tokens and steps are; first those the last window left
        let runs = (pairs > 0).then_some((None, n, old, pairs)).into_iter().chain(subs.iter().enumerate().map(|(i, &(s, t))| (Some((s, t)), s + 1, by_sub + i, t.min(len - 1 - s))));
        for (rows, tok, step, t) in runs {
            for c in 0..2 {
                en.on(c)?;
                let d = &self.desk[c];
                if let Some((s, t)) = rows {
                    k::read(d.h.add(s * STREAMS * DIM), en.cards[c].head_read.as_ptr(), en.cards[c].head_norm.as_ptr(), d.x, null_mut(), t as i32, EPS).map_err(e)?;
                    if s + t == len {
                        copy(st.side[c].fin.as_mut_ptr(), d.x.add((t - 1) * DIM), DIM)?;
                    }
                }
                let Some(dr) = draft[c].filter(|_| st.follow && t > 0) else { continue };
                let x = if rows.is_some() { d.x } else { st.side[c].fin.as_mut_ptr() };
                if c == 0 {
                    k::embed(d.tok.add(tok), en.emb.as_slice().as_ptr(), d.u, 1, t as i32).map_err(e)?;
                    k::rms(d.u, dr.enorm.as_ptr(), d.r, null_mut(), D, t as i32, EPS).map_err(e)?;
                } else {
                    k::rms(x, dr.hnorm.as_ptr(), d.r, null_mut(), D, t as i32, EPS).map_err(e)?;
                }
                self.mm(c, m[c][0], d.r, DIM, d.part[self.place], DIM, t, false)?;
            }
            if draft[0].is_none() || !st.follow || t == 0 {
                continue;
            }
            let p = self.place;
            self.send(What::Draft, BLOCKS, 0, t)?;
            self.land()?;
            for c in 0..2 {
                en.on(c)?;
                let (d, dr) = (&self.desk[c], draft[c].unwrap());
                let Mix::Dsa { kn, .. } = &dr.mix else { unreachable!() };
                k::rms(d.part[p], dr.norm.as_ptr(), d.r, null_mut(), D, t as i32, EPS).map_err(e)?;
                self.caches(st, c, BLOCKS, m[c][1], kn, d.r, d.step.add(3 * step), t)?;
            }
        }
        Ok(())
    }
}
