//! Prompts in chunks (docs/NEMOCHONK.md): up to `chunk` tokens go through a block at once, on both cards, launched by the host.
//!
//! The mathematics and the split over the cards are the windows'. Matrices are unpacked once a chunk and multiplied on the tensor cores; the recurrences and caches
//! take `SUB` rows after `SUB` rows. An expert runs once for all the rows that chose it: first those in VRAM, then the others as they arrive over PCIe in a ring of
//! staging slots, while the cards work on the block's mixer. Working memory and staging slots are lent by the expert pool for the time of the prompt.
//!
//! The drafter only needs its cache for these positions: keys and values depend on the hidden states and tokens alone, its experts are not run.
use super::*;
use std::sync::{atomic::{AtomicBool, AtomicUsize, Ordering::{Acquire, Release}}, mpsc::{channel, Sender}, Arc};
use std::thread::JoinHandle;
use wm_cuda::{nemo::{Dense, Item}, Event};

/// Rows that share the big scratch buffers; rows of attention at a time; uses of experts whose inner values are held at a time; staging batches and their size.
const SUB: usize = 256;
const ROWS: usize = 32;
/// Places for addends on their way between the cards; runs of `SUB` rows that may be on their way while the next is computed.
const PLACES: usize = 4;
const LAG: usize = 2;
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
    /// this card's addends and the other card's, `PLACES` in turn; its experts' sums
    part: [*mut f32; PLACES],
    far: [*mut f32; PLACES],
    /// the last matrix's inputs, this card's and the other card's (NM41): rows for `k::mul`, their exponents right behind them; the other card's half of that matrix
    own_in: [*mut u32; PLACES],
    far_in: [*mut u32; PLACES],
    other: *mut u32,
    far_y: *mut f32,
    logit: *mut f32,
    ids: *mut i32,
    w: *mut f32,
    lat: *mut f32,
    lat_h: *mut u32,
    lat_ex: *mut i32,
    out: *mut f32,
    inner: *mut u32,
    y: *mut f32,
    r: *mut f32,
    kv: *mut f32,
    iq: *mut f32,
    iw: *mut f32,
    score: *mut f32,
    sel: *mut i32,
    aw: *mut f32,
    ap: *mut f32,
    dense: [*mut u32; 2],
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
    /// Lays the buffers out from `base` on; the bytes they take.
    fn new(base: usize, n: usize, cap: usize) -> (Desk, usize) {
        let a = &mut Area { base, at: 0 };
        let d = Desk {
            h: a.take(n * STREAMS * DIM),
            x: a.take(SUB * DIM),
            xh: a.take(SUB * 6144 / 2),
            ex: a.take(SUB),
            u: a.take(SUB * LD),
            o: a.take(SUB * (NA * AD)),
            part: std::array::from_fn(|_| a.take(SUB * DIM)),
            far: std::array::from_fn(|_| a.take(SUB * DIM)),
            own_in: std::array::from_fn(|_| a.take(SUB * (DIM + 1))),
            far_in: std::array::from_fn(|_| a.take(SUB * (DIM + 1))),
            other: a.take(6144 * DIM / 2),
            far_y: a.take(n * LATENT),
            logit: a.take(SUB * EXPERTS),
            ids: a.take(n * TOP),
            w: a.take(n * TOP),
            lat: a.take(n * LATENT),
            lat_h: a.take(n * LATENT / 2),
            lat_ex: a.take(n),
            out: a.take(n * TOP * LATENT),
            inner: a.take(ACT.max(n) * FF / 2),
            y: a.take(n * LATENT),
            r: a.take(SUB * DIM),
            kv: a.take(SUB * (2 * AD + ID)),
            iq: a.take(SUB * IHEADS * ID),
            iw: a.take(SUB * IHEADS),
            score: a.take(ROWS * (cap.max(DSA_TOPK) + 3)),
            sel: a.take(ROWS * DSA_TOPK),
            aw: a.take(ROWS * NA * DSA_TOPK),
            ap: a.take(ROWS * NA * PARTS * (AD + 2)),
            dense: [a.take(LD.next_multiple_of(16) * DIM / 2), a.take(6144 * DIM / 2)],
            tok: a.take(n + WIN),
            step: a.take(3 * steps(n)),
            uses: a.take(n * TOP),
            items: a.take(n * TOP / 32 + EXPERTS),
        };
        (d, a.at)
    }
}
/// (position, 0, bank) of every `ROWS` rows, of every `SUB` rows, and of what the drafter has to catch up on.
fn steps(n: usize) -> usize {
    n.div_ceil(ROWS) + n.div_ceil(SUB) + 1
}
struct Host {
    ids: PinnedHost<i32>,
    uses: PinnedHost<i32>,
    items: PinnedHost<Item>,
    ints: PinnedHost<i32>,
    /// the CPU's inputs, every row's, and its outputs, a row a use
    lat: PinnedHost<f32>,
    out: PinnedHost<f32>,
    /// without a direct link: addends on their way, [card that sent them][place][SUB][DIM + 1], or inputs, and the experts' sums [card][rows][LATENT]
    part: Option<PinnedHost<f32>>,
    y: Option<PinnedHost<f32>>,
}
struct Marks {
    /// addends of a place are computed / sent / read; the same for the experts' sums
    made: [Event; PLACES],
    sent: [Event; PLACES],
    free: [Event; PLACES],
    made_y: Event,
    /// without a direct link: the other card's addends are in `far` / may be overwritten there
    got: [Event; PLACES],
    summed: [Event; PLACES],
    got_y: Event,
    summed_y: Event,
    sent_y: Event,
    free_y: Event,
    routed: Event,
    lat: Event,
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
    /// (place, first row, rows) of what is on its way between the cards, and the streams that carry it
    fly: std::collections::VecDeque<(usize, usize, usize)>,
    /// what runs on their way consist of: addends (none), or inputs for the other card's half of the last matrix, unpacked on each card
    other: Option<[Dense; 2]>,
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

impl<'a> Nemo<'a> {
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
        let mut tier = self.tier.lock().unwrap();
        let bytes = Desk::new(0, n, st.cap).1;
        let slots = bytes.div_ceil(SLOT) + BATCHES * BATCH;
        let loan = tier.lend(slots)?;
        let first = loan.at.0;
        let r = (|| {
            let desk = [0, 1].map(|c| Desk::new(self.pool[c] + (first + 2 * BATCHES * BATCH) * (SLOT / 2), n, st.cap).0);
            let marks = |c: usize| -> R<Marks> {
                self.on(c)?;
                let ev = || Event::new().map_err(e);
                let evs = || -> R<[Event; PLACES]> { Ok([ev()?, ev()?, ev()?, ev()?]) };
                Ok(Marks { made: evs()?, sent: evs()?, free: evs()?, got: evs()?, summed: evs()?, got_y: ev()?, summed_y: ev()?, made_y: ev()?, sent_y: ev()?, free_y: ev()?, routed: ev()?, lat: ev()? })
            };
            fn host<T: Copy>(n: usize) -> R<PinnedHost<T>> {
                PinnedHost::new(n).map_err(e)
            }
            let layers = self.layers();
            let host = Host { ids: host(n * TOP)?, uses: host(layers * n * TOP)?, items: host(layers * (n * TOP / 32 + EXPERTS))?, ints: host(3 * steps(n) + n + WIN)?, lat: host(n * LATENT)?, out: host(CPU * LATENT)?,
                part: (!self.peer).then(|| host(2 * PLACES * SUB * (DIM + 1))).transpose()?, y: (!self.peer).then(|| host(2 * n * LATENT)).transpose()? };
            let var = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
            let mut cost = [40.0, 30.0, 140.0];
            if let Ok(v) = std::env::var("WM_NEMO_COST") {
                v.split(':').zip(&mut cost).for_each(|(v, c)| *c = v.parse().unwrap_or(*c));
            }
            self.on(0)?;
            let down = cu::aux_stream(1).map_err(e)?;
            let side = |c: usize, k: usize| -> R<_> {
                self.on(c)?;
                cu::aux_stream(k).map_err(e)
            };
            let mut rd = Reader { fly: Default::default(), other: None, cost, long: var("WM_NEMO_HALVES", 768), share: false, side: [side(0, 1)?, side(1, 1)?], side_in: [side(0, 0)?, side(1, 0)?], en: self, desk, marks: [marks(0)?, marks(1)?], copies: Stager::new(self, &tier)?, host, stage: first, place: 0, batch: 0, ahead: vec![], guess: std::env::var("WM_NEMO_AHEAD").as_deref() != Ok("0"), least: var("WM_NEMO_LEAST", 48) as f32, few: var("WM_NEMO_FEW", 8).min(bulk::USERS), cpu: bulk::Bulk::new(var("WM_NEMO_THREADS", 12)), mine: (0, 0), down, stat: Read::default() };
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
    /// Where card `c`'s addends go: into the other card, or, without a link, to page-locked memory. From there a kernel of the other card fetches them: a copy would
    /// stand in line behind the experts' (NM38).
    fn far(&self, c: usize, p: usize) -> *mut f32 {
        self.host.part.as_ref().map_or(self.desk[1 - c].far[p], |h| mp(h, (PLACES * c + p) * SUB * (DIM + 1)))
    }
    fn far_y(&self, c: usize) -> *mut f32 {
        self.host.y.as_ref().map_or(self.desk[1 - c].far_y, |h| mp(h, c * h.as_slice().len() / 2))
    }
    /// Where card `c` puts its addends for the next exchange.
    fn part(&self, c: usize) -> *mut f32 {
        self.desk[c].part[self.place]
    }
    /// The last matrix on card `c`: its addends in their place, and what `send` takes when inputs travel.
    unsafe fn last(&self, c: usize, m: Dense, x: *const f32, t: usize) -> R<()> {
        if self.other.is_none() {
            return self.mm(c, m, x, m.k, self.part(c), DIM, t, false);
        }
        let xh = self.desk[c].own_in[self.place];
        let ex = xh.add(t.next_multiple_of(8) * m.k / 2).cast();
        k::rows(x, m.k, xh, ex, m.k, t).map_err(e)?;
        k::mul(m, xh, ex, self.part(c), DIM, t, false).map_err(e)
    }
    /// Both cards unpack the other one's half of a last matrix; from now on inputs travel. Nothing may be on its way.
    unsafe fn halves(&mut self, m: [&Mat; 2]) -> R<()> {
        if self.share && self.host.part.is_some() {
            let mut o = vec![];
            for c in 0..2 {
                self.en.on(c)?;
                o.push(m[1 - c].unpack_shared(self.desk[c].other).map_err(e)?);
            }
            self.other = Some([o[0], o[1]]);
        }
        Ok(())
    }
    /// Sends the addends of rows `s .. s + t` to the other card beside the computing: a run's exchange takes 1.3 ms through the host, in which the cards can do the next
    /// run (NM39).
    unsafe fn send(&mut self, s: usize, t: usize) -> R<()> {
        let inputs = self.other;
        // 32-bit words from card c
        let words = |c: usize| inputs.map_or(t * DIM, |o: [Dense; 2]| t.next_multiple_of(8) * (o[1 - c].k / 2 + 1));
        let p = self.place;
        self.place = (p + 1) % PLACES;
        for c in 0..2 {
            self.en.on(c)?;
            let side = self.side[c];
            self.marks[c].made[p].record().map_err(e)?;
            self.marks[c].made[p].wait_on(side).map_err(e)?;
            self.marks[1 - c].free[p].wait_on(side).map_err(e)?;
            let from = if inputs.is_some() { self.desk[c].own_in[p].cast() } else { self.desk[c].part[p] };
            cu::copy_on(side, self.far(c, p).cast(), from.cast(), words(c) * 4).map_err(e)?;
            self.marks[c].sent[p].record_on(side).map_err(e)?;
        }
        for c in (0..2).filter(|_| self.host.part.is_some()) {
            self.en.on(c)?;
            let (side, own) = (self.side_in[c], &self.marks[c]);
            self.marks[1 - c].sent[p].wait_on(side).map_err(e)?;
            own.summed[p].wait_on(side).map_err(e)?;
            let to = if inputs.is_some() { self.desk[c].far_in[p].cast() } else { self.desk[c].far[p] };
            k::fetch(to, self.far(1 - c, p), words(1 - c), side).map_err(e)?;
            own.free[p].record_on(side).map_err(e)?;
            own.got[p].record_on(side).map_err(e)?;
        }
        self.fly.push_back((p, s, t));
        Ok(())
    }
    /// The oldest run on its way, when more than `LAG` are or, with `all`, any: (its place, first row, rows). `desk.part[place]` = bf(both cards' part) then.
    unsafe fn due(&mut self, all: bool) -> R<Option<(usize, usize, usize)>> {
        if self.fly.len() <= if all { 0 } else { LAG } {
            return Ok(None);
        }
        let (p, s, t) = self.fly.pop_front().unwrap();
        for c in 0..2 {
            self.en.on(c)?;
            // its own copy must have been made too before the sum takes its place
            self.marks[c].sent[p].wait().map_err(e)?;
            let own = &self.marks[c];
            let (here, done) = if self.host.part.is_some() { (&own.got[p], &own.summed[p]) } else { (&self.marks[1 - c].sent[p], &own.free[p]) };
            here.wait().map_err(e)?;
            let part = self.desk[c].part[p];
            if let Some(o) = self.other {
                let x = self.desk[c].far_in[p];
                k::mul(o[c], x, x.add(t.next_multiple_of(8) * o[c].k / 2).cast(), self.desk[c].far[p], DIM, t, false).map_err(e)?;
            }
            k::sum(part, self.desk[c].far[p], part, (t * DIM) as i32, 1).map_err(e)?;
            done.record().map_err(e)?;
        }
        Ok(Some((p, s, t)))
    }
    /// `toks` through the model; `n`: rows the working memory is laid out for.
    unsafe fn chunk(&mut self, st: &mut State, tier: &mut tier::Tier, toks: &[u32], n: usize) -> R<()> {
        let (en, len, pos, kept) = (self.en, toks.len(), st.pos, st.kept.unwrap());
        self.share = len >= self.long;
        let subs: Vec<(usize, usize)> = (0..len).step_by(SUB).map(|s| (s, SUB.min(len - s))).collect();
        let (by_rows, by_sub) = (0, n.div_ceil(ROWS));
        let old = by_sub + n.div_ceil(SUB);
        // the tokens, then what the last window's hidden states are paired with
        let pairs = if st.follow && en.cards[0].draft.is_some() { kept } else { 0 };
        let v = self.host.ints.as_mut_slice();
        for i in 0..n.div_ceil(ROWS) {
            v[3 * (by_rows + i)..][..3].copy_from_slice(&[(pos + i * ROWS) as i32, 0, 0]);
        }
        for i in 0..n.div_ceil(SUB) {
            v[3 * (by_sub + i)..][..3].copy_from_slice(&[(pos + i * SUB) as i32, 0, if i == 0 { kept.max(1) as i32 - 1 } else { 0 }]);
        }
        v[3 * old..][..3].copy_from_slice(&[(pos - pairs) as i32, 0, 0]);
        let at = 3 * steps(n);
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
        let row = |d: &Desk, s: usize| d.h.add(s * STREAMS * DIM);
        let mut layer = 0;
        for b in 0..BLOCKS {
            let bl = [&en.cards[0].blocks[b], &en.cards[1].blocks[b]];
            let ffn = bl.map(|b| b.ffn.as_ref());
            let moe = ffn.map(|f| f.and_then(|f| f.moe.as_ref()));
            for c in 0..2 {
                let Some(q) = moe[c] else { continue };
                en.on(c)?;
                let d = &self.desk[c];
                let (gate, down) = (q.gate.unpack(d.dense[0]).map_err(e)?, q.down.unpack(d.dense[1]).map_err(e)?);
                for &(s, t) in &subs {
                    k::read(row(d, s), q.read.as_ptr(), q.pre.as_ptr(), d.x, null_mut(), t as i32, EPS).map_err(e)?;
                    self.mm(c, gate, d.x, DIM, d.logit, EXPERTS, t, false)?;
                    k::mul(down, d.xh, d.ex, d.lat.add(s * LATENT), LATENT, t, true).map_err(e)?;
                    k::route(d.logit, q.bias.as_ptr(), d.ids.add(s * TOP), d.w.add(s * TOP), t as i32).map_err(e)?;
                }
                k::lat(d.lat, d.lat_h, d.lat_ex, len as i32).map_err(e)?;
                if c == 0 {
                    copy(mp(&self.host.ids, 0), d.ids, len * TOP)?;
                    self.marks[0].routed.record().map_err(e)?;
                    if self.few > 0 {
                        // beside the block's mixer
                        self.marks[0].routed.wait_on(self.down).map_err(e)?;
                        cu::copy_on(self.down, mp(&self.host.lat, 0).cast(), d.lat.cast(), len * LATENT * 4).map_err(e)?;
                        self.marks[0].lat.record_on(self.down).map_err(e)?;
                    }
                }
            }
            match &bl[0].mix {
                Mix::Gdp { .. } => self.recurrence(st, b, bl, &subs, by_sub)?,
                Mix::Dsa { .. } => self.attention(st, b, bl, &subs, pos, by_sub, by_rows)?,
            }
            let (Some(f0), Some(f1)) = (ffn[0], ffn[1]) else { continue };
            let f = [f0, f1];
            if moe[0].is_some() {
                self.experts(tier, layer, len, n)?;
                layer += 1;
                if layer < en.layers() {
                    self.prefetch(tier, layer, len)?;
                }
                self.few(len)?;
                self.send_sums(len)?;
            }
            let mut m = vec![];
            for c in 0..2 {
                en.on(c)?;
                let d = &self.desk[c];
                let back = match moe[c] {
                    Some(q) => Some(q.up.unpack(d.dense[0].add(f[c].up.dense_words())).map_err(e)?),
                    None => None,
                };
                m.push((f[c].up.unpack(d.dense[0]).map_err(e)?, f[c].down.unpack(d.dense[1]).map_err(e)?, back));
            }
            self.halves([&f[0].down, &f[1].down])?;
            for &(s, t) in &subs {
                for c in 0..2 {
                    en.on(c)?;
                    let d = &self.desk[c];
                    let w = f[c].inter;
                    k::read(row(d, s), f[c].conn.read.as_ptr(), f[c].norm.as_ptr(), d.x, null_mut(), t as i32, EPS).map_err(e)?;
                    self.mm(c, m[c].0, d.x, DIM, d.u, w, t, true)?;
                    k::relu2(d.u, null_mut(), w as i32, t as i32).map_err(e)?;
                    self.last(c, m[c].1, d.u, t)?;
                }
                self.send(s, t)?;
                while let Some(run) = self.due(s + t == len)? {
                    if run.1 == 0 && moe[0].is_some() {
                        self.sums(moe, len)?;
                    }
                    self.fed(&f, &m, run)?;
                }
            }
        }
        self.finish(st, &subs, len, pairs, n, by_sub, old)
    }
    /// The feed-forward layer's output, and the experts', into the streams.
    #[allow(clippy::type_complexity)]
    unsafe fn fed(&mut self, f: &[&Ffn; 2], m: &[(Dense, Dense, Option<Dense>)], (p, s, t): (usize, usize, usize)) -> R<()> {
        for c in 0..2 {
            self.en.on(c)?;
            let d = &self.desk[c];
            if let Some(up) = m[c].2 {
                self.mm(c, up, d.y.add(s * LATENT), LATENT, d.r, DIM, t, true)?;
            }
            let r = if m[c].2.is_some() { d.r as *const f32 } else { null() };
            k::write(d.h.add(s * STREAMS * DIM), d.part[p], r, f[c].conn.keep.as_ptr(), f[c].conn.write.as_ptr(), t as i32).map_err(e)?;
        }
        Ok(())
    }
    unsafe fn recurrence(&mut self, st: &mut State, b: usize, bl: [&Block; 2], subs: &[(usize, usize)], by_sub: usize) -> R<()> {
        let mut m = vec![];
        for c in 0..2 {
            self.en.on(c)?;
            let Mix::Gdp { inp, out, .. } = &bl[c].mix else { unreachable!() };
            m.push((inp.unpack(self.desk[c].dense[0]).map_err(e)?, out.unpack(self.desk[c].dense[1]).map_err(e)?));
        }
        let outs = [0, 1].map(|c| match &bl[c].mix { Mix::Gdp { out, .. } | Mix::Dsa { out, .. } => out });
        self.halves(outs)?;
        for (i, &(s, t)) in subs.iter().enumerate() {
            for c in 0..2 {
                self.en.on(c)?;
                let d = &self.desk[c];
                let Mix::Gdp { conv, a, dt, norm, .. } = &bl[c].mix else { unreachable!() };
                k::read(d.h.add(s * STREAMS * DIM), bl[c].conn.read.as_ptr(), bl[c].norm.as_ptr(), d.x, null_mut(), t as i32, EPS).map_err(e)?;
                self.mm(c, m[c].0, d.x, DIM, d.u, LD, t, true)?;
                let (cst, state) = st.side[c].gdp[b].as_mut().unwrap();
                let (gate, alpha) = (d.u.add(CH), d.u.add(CH + NH * DV));
                k::gdp_chunk(d.u, LD as i32, conv.as_ptr(), cst.as_mut_ptr(), alpha, alpha.add(NH), a.as_ptr(), dt.as_ptr(), state.as_mut_ptr(), d.step.add(3 * (by_sub + i)), gate, norm.as_ptr(), d.kv, d.o, NH as i32, t as i32, EPS).map_err(e)?;
                self.last(c, m[c].1, d.o, t)?;
            }
            self.send(s, t)?;
            self.mixed(bl, i + 1 == subs.len())?;
        }
        Ok(())
    }
    /// The mixer's output into the streams, of the runs that are due.
    unsafe fn mixed(&mut self, bl: [&Block; 2], last: bool) -> R<()> {
        while let Some((p, s, t)) = self.due(last)? {
            for c in 0..2 {
                self.en.on(c)?;
                let d = &self.desk[c];
                k::write(d.h.add(s * STREAMS * DIM), d.part[p], null(), bl[c].conn.keep.as_ptr(), bl[c].conn.write.as_ptr(), t as i32).map_err(e)?;
            }
        }
        Ok(())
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
        let mut m = vec![];
        for c in 0..2 {
            self.en.on(c)?;
            let Mix::Dsa { q, kv, out, iq, iw, .. } = &bl[c].mix else { unreachable!() };
            let mut at = self.desk[c].dense[0];
            let mut un = |m: &Mat| -> R<Dense> {
                let d = m.unpack(at).map_err(e)?;
                at = at.add(m.dense_words());
                Ok(d)
            };
            m.push([un(q)?, un(kv)?, un(out)?, un(iq)?, un(iw)?]);
        }
        let outs = [0, 1].map(|c| match &bl[c].mix { Mix::Gdp { out, .. } | Mix::Dsa { out, .. } => out });
        self.halves(outs)?;
        let top = DSA_TOPK;
        for (i, &(s, t)) in subs.iter().enumerate() {
            for c in 0..2 {
                self.en.on(c)?;
                let [q, kv, out, iq, iw] = m[c];
                let Mix::Dsa { kn, qn, tc, .. } = &bl[c].mix else { unreachable!() };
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
                        k::select_tc(d.iq.add(a * IHEADS * ID), d.iw.add(a * IHEADS), ik.as_ptr(), d.score, d.sel, step, bound as i32, n as i32, top as i32, d.xh).map_err(e)?;
                    } else if sparse {
                        k::select(d.iq.add(a * IHEADS * ID), d.iw.add(a * IHEADS), ik.as_ptr(), d.score, bound as i32, d.sel, step, bound as i32, n as i32, top as i32).map_err(e)?;
                    }
                    k::attn(d.u.add(a * NA * AD), keys.as_ptr(), vals.as_ptr(), if sparse { d.sel } else { null() }, d.aw, top as i32, d.ap, PARTS as i32, d.o.add(a * NA * AD), null_mut(), NA as i32, step, bound as i32, n as i32, top as i32).map_err(e)?;
                }
                self.last(c, out, d.o, t)?;
            }
            self.send(s, t)?;
            self.mixed(bl, i + 1 == subs.len())?;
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
    /// The experts of MoE layer `layer` for the whole chunk, each use's output in `out`.
    unsafe fn experts(&mut self, tier: &mut tier::Tier, layer: usize, len: usize, n: usize) -> R<()> {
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
        if !own.is_empty() {
            self.marks[0].lat.synchronize().map_err(e)?;
            let (x0, y0) = (self.host.lat.as_slice().as_ptr(), self.host.out.as_mut_slice().as_mut_ptr());
            // the largest first; at most USERS rows a job
            let (from, uses, tier) = (self.mine.0, &uses[..], &*tier);
            let job = |&x: &usize| uses[first[x]..][..count[x]].chunks(bulk::USERS).enumerate().map(|(i, l)| bulk::Job {
                w: tier.ram(layer * EXPERTS + x),
                x: l.iter().map(|&u| x0.add(u as usize / TOP * LATENT)).collect(),
                y: y0.add((first[x] + i * bulk::USERS - from) * LATENT),
            }).collect::<Vec<_>>();
            self.cpu.start(own.iter().rev().flat_map(job).collect());
            self.stat.cpu += own.len();
            self.stat.cpu_rows += self.mine.1;
        }
        // calls: runs of items with at most ACT uses; a missing expert has the slot of its batch
        struct Call { items: std::ops::Range<usize>, base: usize, batch: Option<usize> }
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
        let mut sent = 0;
        for (i, call) in calls.iter().enumerate() {
            // a batch may take the place of one whose calls are all launched
            while sent < copies.len() && next + sent < call.batch.unwrap_or(self.batch) + BATCHES {
                self.copies.send(next + sent, &copies[sent]);
                sent += 1;
            }
            for c in 0..2 {
                self.en.on(c)?;
                let d = &self.desk[c];
                if let Some(b) = call.batch {
                    self.copies.wait(c, b)?;
                }
                k::chunk_experts(self.en.pool[c] as *const u8, d.items.add(call.items.start), d.uses, call.base as i32, d.lat_h, d.lat_ex, d.inner, d.out, FF as i32, call.items.len() as i32).map_err(e)?;
                if let Some(b) = call.batch.filter(|_| calls.get(i + 1).is_none_or(|n| n.batch != call.batch)) {
                    self.copies.ring.used[c][b % BATCHES].record().map_err(e)?;
                }
            }
        }
        self.batch = next + copies.len();
        self.stat.wait += (t1 - t0).as_secs_f64();
        self.stat.plan += t1.elapsed().as_secs_f64();
        Ok(())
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
    /// Both cards' weighted sums of the experts, normalised, in `y`.
    unsafe fn send_sums(&mut self, len: usize) -> R<()> {
        for c in 0..2 {
            self.en.on(c)?;
            let d = &self.desk[c];
            k::mix(d.out, d.w, d.y, len as i32).map_err(e)?;
            let side = self.side[c];
            self.marks[c].made_y.record().map_err(e)?;
            self.marks[c].made_y.wait_on(side).map_err(e)?;
            self.marks[1 - c].free_y.wait_on(side).map_err(e)?;
            cu::copy_on(side, self.far_y(c).cast(), d.y.cast(), len * LATENT * 4).map_err(e)?;
            self.marks[c].sent_y.record_on(side).map_err(e)?;
        }
        for c in (0..2).filter(|_| self.host.y.is_some()) {
            self.en.on(c)?;
            let (side, own) = (self.side_in[c], &self.marks[c]);
            self.marks[1 - c].sent_y.wait_on(side).map_err(e)?;
            own.summed_y.wait_on(side).map_err(e)?;
            k::fetch(self.desk[c].far_y, self.far_y(1 - c), len * LATENT, side).map_err(e)?;
            own.free_y.record_on(side).map_err(e)?;
            own.got_y.record_on(side).map_err(e)?;
        }
        Ok(())
    }
    /// Both cards' experts in `y`, normalised.
    unsafe fn sums(&mut self, moe: [Option<&Moe>; 2], len: usize) -> R<()> {
        for c in 0..2 {
            self.en.on(c)?;
            let d = &self.desk[c];
            self.marks[c].sent_y.wait().map_err(e)?;
            let own = &self.marks[c];
            let (here, done) = if self.host.y.is_some() { (&own.got_y, &own.summed_y) } else { (&self.marks[1 - c].sent_y, &own.free_y) };
            here.wait().map_err(e)?;
            k::sum(d.y, d.far_y, d.y, (len * LATENT) as i32, 0).map_err(e)?;
            done.record().map_err(e)?;
            k::rms(d.y, moe[c].unwrap().norm.as_ptr(), d.y, null_mut(), LATENT as i32, len as i32, EPS).map_err(e)?;
        }
        Ok(())
    }
    /// The drafter's cache for the pairs these tokens complete, and the last hidden state for the window that follows.
    #[allow(clippy::too_many_arguments)]
    unsafe fn finish(&mut self, st: &mut State, subs: &[(usize, usize)], len: usize, pairs: usize, n: usize, by_sub: usize, old: usize) -> R<()> {
        let en = self.en;
        self.other = None;
        let draft = [en.cards[0].draft.as_ref(), en.cards[1].draft.as_ref()];
        let mut m = vec![];
        for c in 0..2 {
            en.on(c)?;
            let Some(Draft { eh, mix: Mix::Dsa { kv, .. }, .. }) = draft[c] else { continue };
            let d = &self.desk[c];
            m.push((eh.unpack(d.dense[0]).map_err(e)?, kv.unpack(d.dense[1]).map_err(e)?));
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
                self.mm(c, m[c].0, d.r, DIM, self.part(c), DIM, t, false)?;
            }
            if draft[0].is_none() || !st.follow || t == 0 {
                continue;
            }
            self.send(0, t)?;
            let p = self.due(true)?.unwrap().0;
            for c in 0..2 {
                en.on(c)?;
                let (d, dr) = (&self.desk[c], draft[c].unwrap());
                let Mix::Dsa { kn, .. } = &dr.mix else { unreachable!() };
                k::rms(d.part[p], dr.norm.as_ptr(), d.r, null_mut(), D, t as i32, EPS).map_err(e)?;
                self.caches(st, c, BLOCKS, m[c].1, kn, d.r, d.step.add(3 * step), t)?;
            }
        }
        Ok(())
    }
}
