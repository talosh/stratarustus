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
use wm_cuda::{nemo::{Dense, Item, Look, Rows}, Event};

/// Rows that go through a phase and between the cards together, in chunks of `n` (NM82): more fill a card better, fewer give the exchange more to hide behind.
fn run_of(n: usize) -> usize {
    let fixed = std::env::var("WM_NEMO_SUB").ok().and_then(|v| v.parse().ok()).filter(|r: &usize| r.is_power_of_two() && (64..=4096).contains(r));
    fixed.unwrap_or((n / 8).next_power_of_two().clamp(256, 1024)).min(n)
}
/// Rows of attention at a time; uses of experts whose inner values are held at a time; staging batches and their size.
const ROWS: usize = 32;
/// Runs of fewer rows are not divided between the cards.
const SPLIT: usize = 4 * ROWS;
/// Runs that can be on their way between the cards.
const PLACES: usize = 4;
const ACT: usize = 4096;
const BATCHES: usize = 12;
/// Parts of the staging ring for a chunk of `n` tokens. The slots it borrows cost the experts that leave them, and they have to come back afterwards: a short chunk needs few
/// (NM130; `WM_NEMO_RING`: for chunks of up to 512 tokens).
fn parts(n: usize) -> usize {
    if n > 512 { BATCHES } else { std::env::var("WM_NEMO_RING").ok().and_then(|v| v.parse().ok()).unwrap_or(6).clamp(2, BATCHES) }
}
const BATCH: usize = 16;
/// Uses the CPU computes in a layer at most.
const CPU: usize = 1024;
const LD: usize = CH + NH * (DV + 1 + HH);
const SLOT: usize = k::slot_bytes(FF);

/// A card's working memory, in the lent slots.
struct Desk {
    h: *mut f32,
    /// what the next phase of a row takes, 16 bits a value (NM88): a mixer's inputs, then the feed-forward layer's, then that one's output until the experts' is there
    row: *mut u32,
    rex: *mut i32,
    x: *mut f32,
    xh: *mut u32,
    ex: *mut i32,
    u: *mut f32,
    o: *mut f32,
    /// by place, what is exchanged: 16-bit rows with their exponents behind them, this card's (`own`) and the other's (`theirs`): the last matrix's inputs (NM41), its addends,
    /// or the experts' sums
    far: [*mut u32; PLACES],
    /// unpacked matrices by phase, `ROOMS`
    room: [*mut u32; 5],
    logit: *mut f32,
    ids: *mut i32,
    w: *mut f32,
    lat: *mut f32,
    lat_h: *mut u32,
    lat_ex: *mut i32,
    lat_one: *mut f32,
    out: *mut f32,
    inner: *mut u32,
    /// inner values for the CPU
    part: *mut u32,
    r: *mut f32,
    kv: *mut f32,
    iq: *mut f32,
    iw: *mut f32,
    score: *mut f32,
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
    /// Lays the buffers for chunks of `n` tokens in runs of `run` out from `base` on; the bytes they take. `alone`: some attention takes its rows one by one; `scored`: or keeps
    /// the scores of its keys.
    fn new(base: usize, n: usize, run: usize, cap: usize, rooms: [usize; 5], alone: bool, scored: bool) -> (Desk, usize) {
        let a = &mut Area { base, at: 0 };
        let d = Desk {
            h: a.take(n * STREAMS * DIM),
            row: a.take(n * DIM / 2),
            rex: a.take(n),
            x: a.take(run * DIM),
            xh: a.take(run * 6144 / 2),
            ex: a.take(run),
            u: a.take(run * LD),
            o: a.take(run * (NA * AD)),
            far: std::array::from_fn(|_| a.take(2 * run * WIDE)),
            room: rooms.map(|w| a.take(w)),
            logit: a.take(run * EXPERTS),
            ids: a.take(n * TOP),
            w: a.take(n * TOP),
            lat: a.take(run * LATENT),
            lat_h: a.take(n * LATENT / 2),
            lat_ex: a.take(n),
            lat_one: a.take(n),
            out: a.take(n * TOP * LATENT),
            inner: a.take(inner_words(n)),
            part: a.take(split(n) * FF / 2),
            r: a.take(run * DIM),
            kv: a.take(run * (2 * AD + ID)),
            iq: a.take(run * IHEADS * ID),
            iw: a.take(run * IHEADS),
            score: a.take(if scored { ROWS * (cap.max(DSA_TOPK) + 3) } else { 0 }),
            aw: a.take(if alone || scored { ROWS * NA * DSA_TOPK } else { 0 }),
            ap: a.take(if alone { ROWS * NA * PARTS * (AD + 2) } else { 0 }),
            tok: a.take(n + WIN),
            step: a.take(3 * steps(n, run)),
            uses: a.take(n * TOP),
            items: a.take(items_of(n)),
        };
        (d, a.at)
    }
    /// The next phase's rows from `s` on.
    fn rows(&self, s: usize) -> Rows {
        // SAFETY: `s` is below the rows it was laid out for
        unsafe { Rows { x: self.row.add(s * DIM / 2), ex: self.rex.add(s) } }
    }
    /// A run's rows that are used at once.
    fn held(&self) -> Rows {
        Rows { x: self.xh, ex: self.ex }
    }
    /// `pick_room` words that a layer's experts use after its mixer.
    fn spare(&self) -> *mut u32 {
        // `inner` lies behind `out`
        if k::soft() { self.out.cast() } else { self.inner }
    }
    fn own(&self, p: usize) -> *mut u32 {
        self.far[p]
    }
    fn theirs(&self, p: usize, run: usize) -> *mut u32 {
        // SAFETY: `far` has room for both
        unsafe { self.own(p).add(run * WIDE) }
    }
}
/// Uses in a layer that the CPU can get inner values for from the cards, in a chunk of `n` tokens. WM_NEMO_SPLIT=0: none.
fn split(n: usize) -> usize {
    if k::chunks() && std::env::var("WM_NEMO_SPLIT").as_deref() != Ok("0") { CPU.min(n * TOP) } else { 0 }
}
/// Room for the experts' inner values of a chunk of `n` tokens; before a layer's experts the choice of keys works there.
fn inner_words(n: usize) -> usize {
    ACT.max(n) * k::inner_words()
}
/// Words for the choice of keys in chunks of `n` tokens: where a layer's experts leave their outputs and inner values, before they do.
fn pick_room(n: usize) -> usize {
    if k::soft() { n * TOP * LATENT + inner_words(n) } else { inner_words(n) }
}
/// How many of `t` rows with up to `bound` positions `k::pick` takes at once in `words` words.
fn picked(bound: usize, t: usize, words: usize) -> usize {
    let need = |t: usize, quick: bool| k::pick_words(bound, t, quick);
    if need(t, true) <= words {
        return t;
    }
    if need(ROWS, true) <= words {
        // part of it goes by the positions, not by the rows
        let most = 1 + (words - need(ROWS, true)) / (need(2 * ROWS, true) - need(ROWS, true));
        return (1..=most).rev().map(|n| n * ROWS).find(|&t| need(t, true) <= words).unwrap();
    }
    if need(t, false) <= words { t } else { (words / need(ROWS, false)).max(1) * ROWS }
}
/// Words of a row on its way: at most DIM values of 16 bits and its exponent.
const WIDE: usize = DIM / 2 + 1;
/// `t` rows of `k` values that are exchanged, with their exponents behind them.
unsafe fn behind(x: *mut u32, k: usize, t: usize) -> Rows {
    Rows { x, ex: x.add(t.next_multiple_of(8) * k / 2).cast() }
}
/// Whether a last matrix's inputs may travel in place of its addends: wider ones are no fewer bytes, and each card would do both halves of the product.
pub(super) fn narrow(m: &Mat) -> bool {
    m.k <= DIM
}
/// Whether each card computes both halves of a feed-forward layer's way up, so that only the results of mixers and experts are exchanged (NM91).
pub(super) fn twice() -> bool {
    // without tensor cores a product takes longer than its results on their way (UR5K-53)
    std::env::var("WM_NEMO_TWICE").map_or_else(|_| !k::soft(), |v| v != "0")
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
    /// by card, inner values of experts whose W1 it has: [use][FF], f16 times 64
    inner: [PinnedHost<u16>; 2],
    /// without a direct link: what is on its way, [card that sent it][place][run][WIDE]
    part: Option<PinnedHost<f32>>,
    /// `k::NO_EXPERT` from a kernel
    late: PinnedHost<i32>,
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
    /// inner values for the CPU: computed / delivered
    inner: [Event; 2],
}
/// What a prompt needs besides its slots, kept from one to the next: 25 ms to make and to drop (NM96).
pub(super) struct Kit {
    /// rows of a chunk and of a run there is room for
    n: usize,
    run: usize,
    marks: [Marks; 2],
    copies: Stager,
    /// before `host`: its threads end before their buffers
    cpu: bulk::Bulk,
    host: Host,
}
// SAFETY: events and page-locked memory may be used from any thread; one prompt at a time has it
unsafe impl Send for Kit {}
impl Kit {
    fn new(en: &Nemo, tier: &tier::Tier, n: usize, run: usize) -> R<Kit> {
        let marks = |c: usize| -> R<Marks> {
            en.on(c)?;
            let ev = || Event::new().map_err(e);
            let evs = || -> R<[Event; PLACES]> { Ok([ev()?, ev()?, ev()?, ev()?]) };
            Ok(Marks { made: evs()?, sent: evs()?, free: evs()?, got: evs()?, summed: evs()?, routed: ev()?, lat: ev()?, inner: [ev()?, ev()?] })
        };
        fn host<T: Copy>(n: usize) -> R<PinnedHost<T>> {
            PinnedHost::new(n).map_err(e)
        }
        let layers = en.layers();
        let part = split(n) * FF;
        let host = Host { ids: host(n * TOP)?, uses: host(layers * n * TOP)?, items: host(layers * items_of(n))?, ints: host(3 * steps(n, run) + n + WIN)?, lat: host(CPU * LATENT)?, out: host(CPU * LATENT)?,
            inner: [host(part)?, host(part)?], part: (!en.peer).then(|| host(2 * PLACES * run * WIDE)).transpose()?, late: host(1)? };
        let threads = std::env::var("WM_NEMO_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
        Ok(Kit { n, run, marks: [marks(0)?, marks(1)?], copies: Stager::new(en, tier)?, cpu: bulk::Bulk::new(threads), host })
    }
}
/// What is on its way between the cards: the addends (or inputs) of a mixer's or a feed-forward layer's last matrix, the experts' sums.
#[derive(Clone, Copy, PartialEq)]
enum What {
    Mix,
    Ffn,
    Sums,
}
/// Rows `s .. s + t` of block `b`, in place `p`.
#[derive(Clone, Copy)]
struct Flight {
    what: What,
    b: usize,
    p: usize,
    s: usize,
    t: usize,
    /// not 0: card 0 has done the first `cut` rows, card 1 the others
    cut: usize,
}
/// Both halves of an attention's `q` and `out` on one card, card 0's first.
#[derive(Clone, Copy)]
struct Wide {
    q: [Dense; 2],
    out: [Dense; 2],
}
/// A layer's experts: calls in their order (a missing expert has the slot of its staging batch), and the copies that have still to be asked for, from batch `next` on. `first`: the first
/// batch of this layer, which may have been sent ahead.
struct Plan {
    calls: Vec<Call>,
    at: usize,
    copies: Vec<Vec<(usize, usize)>>,
    first: usize,
    next: usize,
    sent: usize,
}
/// Places for the items of a layer with n rows: at most this many by 32 uses, and by 64.
fn items_of(n: usize) -> usize {
    n * TOP / 32 + n * TOP / 64 + 2 * EXPERTS
}
struct Call {
    /// its items of up to 32 uses, and how many of up to 64 follow them
    items: std::ops::Range<usize>,
    n64: usize,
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
    /// how many parts are in use: changes only between pieces, when nothing is on its way and every event stands for all the slots' earlier uses
    parts: AtomicUsize,
}
// SAFETY: events may be used from any thread; who records and who waits is ordered by the channel and by `issued`
unsafe impl Send for Ring {}
unsafe impl Sync for Ring {}
type Batch = (usize, Vec<(usize, usize)>);
struct Stager {
    ring: Arc<Ring>,
    /// the last batch sent, plus one
    sent: AtomicUsize,
    jobs: Vec<Sender<Batch>>,
    threads: Vec<JoinHandle<()>>,
}
impl Stager {
    fn new(en: &Nemo, tier: &tier::Tier) -> R<Stager> {
        let evs = |c: usize| -> R<Vec<Event>> {
            en.on(c)?;
            (0..BATCHES).map(|_| Event::new().map_err(e)).collect()
        };
        let ring = Arc::new(Ring { here: [evs(0)?, evs(1)?], used: [evs(0)?, evs(1)?], issued: Default::default(), failed: AtomicBool::new(false), parts: AtomicUsize::new(BATCHES) });
        let (mut jobs, mut threads) = (vec![], vec![]);
        for c in 0..2 {
            let (tx, rx) = channel::<Batch>();
            let (ring, mv) = (ring.clone(), tier.mover());
            jobs.push(tx);
            threads.push(std::thread::spawn(move || {
                for (b, list) in rx {
                    let at = b % ring.parts.load(Acquire);
                    if let Err(m) = mv.batch(c, &list, &ring.used[c][at], &ring.here[c][at]) {
                        eprintln!("[nemo] staging experts: {m}");
                        ring.failed.store(true, Release);
                    }
                    ring.issued[c].store(b + 1, Release);
                }
            }));
        }
        Ok(Stager { ring, sent: AtomicUsize::new(0), jobs, threads })
    }
    /// The number that the next batch gets: batch b uses part b % `parts` of the ring. Only `send` counts on, so no number comes twice while the threads live, which know a batch by it:
    /// they outlive a prompt (NM96) and chunks that are given up with batches on their way (UR5K-40).
    fn next(&self) -> usize {
        self.sent.load(Relaxed)
    }
    fn parts(&self) -> usize {
        self.ring.parts.load(Acquire)
    }
    /// Copies the next batch as soon as the cards are done with what was in its place: all uses of the one `parts` before it have been launched.
    fn send(&self, list: &[(usize, usize)]) {
        let b = self.next();
        // the threads end only after `jobs` is dropped
        self.jobs.iter().for_each(|j| j.send((b, list.to_vec())).unwrap());
        self.sent.store(b + 1, Relaxed);
    }
    /// Until the threads have launched all they were sent, also what turned out not to be needed: the slots may go to others then, once the tier's streams are through.
    fn drain(&self) {
        while self.ring.issued.iter().any(|i| i.load(Acquire) < self.sent.load(Relaxed)) {
            std::hint::spin_loop();
        }
    }
    /// The current stream, card `c`'s, waits for batch `b`.
    fn wait(&self, c: usize, b: usize) -> R<()> {
        while self.ring.issued[c].load(Acquire) <= b {
            std::hint::spin_loop();
        }
        if self.ring.failed.load(Acquire) {
            return Err("copying an expert into VRAM failed".into());
        }
        self.ring.here[c][b % self.parts()].wait().map_err(e)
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
    /// of the missing ones, those whose W1 was in VRAM: computed by the CPU, copied
    pub halves: [usize; 2],
}
/// A chunk under way: the next block and MoE layer, and what `begin` has laid out.
struct Under {
    b: usize,
    /// block `b`'s mixer is through, its feed-forward layer is not
    half: bool,
    layer: usize,
    subs: Vec<(usize, usize)>,
    by_rows: usize,
    by_sub: usize,
    old: usize,
    pairs: usize,
    kept: usize,
    learnt: tier::Learnt,
}
/// A piece of a prompt that is being read, chunk by chunk and block by block (NM127). Between two blocks windows of other conversations may run: its memory is its own, and the experts
/// that are in VRAM stay there meanwhile.
pub struct Piece {
    /// `None` once its kit is back with the engine
    rd: Option<Reader<'static>>,
    /// rows of a chunk
    n: usize,
    at: Option<Under>,
    /// the tokens, when it waits in its conversation (`Nemo::read_part`)
    toks: Vec<u32>,
    /// it has waited between blocks
    waited: bool,
    /// it has, since the last block
    paused: bool,
    /// `Tier::gone` when experts were last copied ahead
    gone: usize,
    devs: [i32; 2],
    busy: Arc<AtomicUsize>,
    /// goes back after everything on its way has arrived (`drop`)
    _loan: tier::Loan,
}
// SAFETY: as for `Kit`; the pointers are places in the loan and the cards' streams
unsafe impl Send for Piece {}
impl Piece {
    /// Its tokens, the blocks that are done.
    pub fn done(&self) -> (usize, usize) {
        (self.toks.len(), self.at.as_ref().map_or(0, |u| u.b))
    }
    /// Until nothing of it is on its way any more, on any stream.
    fn still(&self) -> R<()> {
        let Some(rd) = &self.rd else { return Ok(()) };
        rd.kit.copies.drain();
        for c in 0..2 {
            cu::set_device(self.devs[c]).map_err(e)?;
            for s in [rd.side[c], rd.side_in[c], rd.down[c]] {
                Event::new().and_then(|v| v.record_on(s).and_then(|_| v.synchronize())).map_err(e)?;
            }
            cu::stream_synchronize().map_err(e)?;
        }
        Ok(())
    }
}
impl Drop for Piece {
    fn drop(&mut self) {
        if let Err(m) = self.still() {
            eprintln!("[nemo] ending a piece of a prompt: {m}");
        }
        self.busy.fetch_sub(1, AcqRel);
    }
}
struct Reader<'a> {
    /// the recurrence on the tensor cores (NM85)
    solve: bool,
    en: &'a Nemo<'a>,
    desk: [Desk; 2],
    kit: Kit,
    /// first staging place (two a slot)
    stage: usize,
    place: usize,
    /// rows of a run, tokens of this chunk
    run: usize,
    len: usize,
    /// what is on its way, the oldest first, and the streams that carry it
    fly: std::collections::VecDeque<Flight>,
    /// by phase (`What::Mix`, `What::Ffn`), what is exchanged: addends (none), or inputs. Then each card has both halves of the last matrix: [card][whose half]
    both: [Option<[[Dense; 2]; 2]>; 2],
    /// by card, while a block's attention goes by rows, not by heads (UR5K-68)
    wide: Option<[Wide; 2]>,
    /// gate and way down of the next block with experts; the way up of the last one
    gates: Vec<[Dense; 2]>,
    /// this block's mixer
    mats: Vec<Vec<Dense>>,
    ups: Vec<Dense>,
    /// chunks of at least this many tokens exchange inputs: unpacking the other card's halves takes 0.1 s a chunk whatever its length (NM44)
    long: usize,
    share: bool,
    twice: bool,
    side: [*mut std::ffi::c_void; 2],
    side_in: [*mut std::ffi::c_void; 2],
    /// experts of the next MoE layer that are on their way already, and their slots
    ahead: Vec<(usize, usize, usize)>,
    guess: bool,
    /// the copies for the next MoE layer start with the next block; the layer they are for
    later: bool,
    due: Option<usize>,
    /// the choice of keys goes many rows at a time (`k::pick`; WM_NEMO_PICK=0: `k::select_tc`), in that many words from `Desk::spare` on
    picks: bool,
    words: usize,
    /// an expert is copied ahead if that many uses are to be expected
    least: f32,
    /// missing experts with at most `few` uses are the CPU's
    few: usize,
    /// microseconds: the CPU's for an expert, for each of its rows, PCIe's for a half; the CPU's for a W2 alone, for each of its rows
    cost: [f64; 5],
    /// its uses in this layer: where they stand in `uses`, how many
    mine: (usize, usize),
    down: [*mut std::ffi::c_void; 2],
    split: bool,
    stat: Read,
}
unsafe fn copy<T>(dst: *mut T, src: *const T, n: usize) -> R<()> {
    cu::copy_raw(dst.cast(), src.cast(), n * std::mem::size_of::<T>()).map_err(e)
}

/// Words at the front of a room for the inputs of its products, one after the other, or of two of up to 3072 columns (`k::fixed_words`); none with tensor cores.
fn front(run: usize) -> usize {
    if k::soft() { k::fixed_words(2 * DIM, run) } else { 0 }
}
/// Unpacks `m` one behind the other into a room for runs of `run` rows.
unsafe fn unpack<const N: usize>(room: *mut u32, run: usize, m: [&Mat; N]) -> R<[Dense; N]> {
    let (mut at, mut o) = (room.add(front(run)), vec![]);
    for m in m {
        o.push(m.unpack(at, room).map_err(e)?);
        at = at.add(m.dense_words());
    }
    o.try_into().map_err(|_| "matrices".into())
}

impl<'a> Nemo<'a> {
    /// Words that unpacked matrices take at most: a mixer's, the other card's half of its last one, a feed-forward layer's (with the way up from the experts), the same, a router's.
    /// Each phase has its own, because the next one begins while runs of it are on their way.
    fn rooms(&self, run: usize) -> [usize; 5] {
        let mut r = [0; 5];
        // the card's own matrices, and the other card's
        let mut most = |i: usize, m: &[&Mat], far: &[&Mat]| r[i] = r[i].max(m.iter().map(|m| m.dense_words()).chain(far.iter().map(|m| m.shared_words())).sum());
        for c in &self.cards {
            for b in &c.blocks {
                match &b.mix {
                    Mix::Gdp { inp, out, .. } => { most(0, &[inp, out], &[]); most(1, &[], &[out]) }
                    Mix::Dsa { q, kv, out, iq, iw, .. } => { most(0, &[q, kv, out, iq, iw], &[]); most(1, &[], &[out, q][..1 + k::soft() as usize]) }
                }
                let Some(f) = &b.ffn else { continue };
                most(2, &[&f.up, &f.down], &[]);
                if narrow(&f.down) {
                    most(3, &[], &[&f.down]);
                }
                if let Some(q) = &f.moe {
                    most(2, &[&f.up, &f.down, &q.up], &[&f.up]);
                    most(4, &[&q.gate, &q.down], &[]);
                }
            }
            if let Some(Draft { eh, mix: Mix::Dsa { kv, .. }, .. }) = &c.draft {
                most(0, &[eh, kv], &[eh]);
            }
        }
        r.map(|w| w + front(run))
    }
    /// Whether `read` can run here.
    pub fn reads_chunks(&self) -> bool {
        self.on(0).is_ok() && k::chunks()
    }
    /// The working memory of chunks of `n` tokens: its layout from `base` on, bytes, whether the choice of keys goes many rows at a time.
    fn plan_desk(&self, st: &State, n: usize, base: usize) -> (Desk, usize, bool) {
        let dsa = |f: fn(&Mix) -> bool| self.cards.iter().flat_map(|c| &c.blocks).any(|b| f(&b.mix));
        let alone = dsa(|m| matches!(m, Mix::Dsa { fit: None, .. }));
        let picks = k::chunks() && st.cap <= k::PICK_BOUND && k::pick_words(st.cap, ROWS, false) <= pick_room(n) && std::env::var("WM_NEMO_PICK").as_deref() != Ok("0");
        let scored = !picks || (dsa(|m| matches!(m, Mix::Dsa { tc: false, .. })) && !k::soft());
        let (d, bytes) = Desk::new(base, n, run_of(n), st.cap, self.rooms(run_of(n)), alone, scored);
        (d, bytes, picks)
    }
    /// Slots that chunks of `n` tokens borrow, on each card.
    fn loan(&self, st: &State, n: usize) -> usize {
        self.plan_desk(st, n, 0).1.div_ceil(SLOT) + parts(n) * BATCH
    }
    /// How many tokens of a prompt to read at once: a chunk copies the experts it lacks once, so the fewer chunks the better, but its memory comes from the experts, which keep
    /// at least half of what they have (NM94). WM_NEMO_CHUNK=N: at most N.
    pub fn longest(&self, st: &State) -> usize {
        let most = std::env::var("WM_NEMO_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX).max(256);
        let free = self.tier.lock().unwrap().free() / 2;
        [32768, 16384, 8192].into_iter().find(|&n| n <= most && 2 * self.loan(st, n) <= free).unwrap_or(most.min(4096))
    }
    /// Reads `toks` as the next tokens of the conversation, `chunk` at a time; at least one more token must follow in a window, which gives the first logits.
    pub fn read(&self, st: &mut State, toks: &[u32], chunk: usize) -> R<Read> {
        Ok(self.read_until(st, toks, chunk, None)?.1)
    }
    /// The same with a word after every block: `tell(tokens)`, how far it has come by the blocks done; false: the chunk under way is dropped, and the conversation goes on from
    /// where that began. Returns the tokens read.
    pub fn read_until(&self, st: &mut State, toks: &[u32], chunk: usize, mut tell: Option<&mut dyn FnMut(usize) -> bool>) -> R<(usize, Read)> {
        self.settle(st)?;
        if st.kept.is_some() {
            self.grow(st, st.pos + toks.len() + 1)?;
        }
        if st.kept.is_none() || st.pos + toks.len() >= st.cap || toks.iter().any(|&t| t as usize >= VOCAB) {
            return Err(format!("{} tokens at position {} of {}", toks.len(), st.pos, st.cap));
        }
        if toks.is_empty() {
            return Ok((0, Read::default()));
        }
        self.unpark(st)?;
        self.names.lock().unwrap().see(toks);
        let t0 = Instant::now();
        let mut p = self.open(st, chunk.min(toks.len()).next_multiple_of(ROWS))?;
        // tests: with WM_SMS=48 WM_NEMO_SLOTS=7503 two RTX 6000s are close to two RTX 5000s. Never while a kit goes or comes: freeing page-locked memory waits for every kernel
        let opened = t0.elapsed();
        let weights = self.weigh(1 << 30)?;
        let mut done = 0;
        for t in toks.chunks(p.n) {
            while !self.go_on(st, &mut p, t)? {
                let b = p.at.as_ref().map_or(0, |u| u.b);
                if !tell.as_mut().is_none_or(|f| f(done + t.len() * b / BLOCKS)) {
                    self.undo(st, &mut p)?;
                    st.given_up = Some((t.len(), b));
                    drop(weights);
                    return Ok((done, self.close(p)?));
                }
            }
            done += t.len();
        }
        drop(weights);
        let read = t0.elapsed();
        let stat = self.close(p)?;
        if std::env::var("WM_NEMO_TELL").is_ok() {
            eprintln!("[nemo] {} tokens at {}: borrowed after {:.1?}, read after {read:.1?}, given back after {:.1?}; {stat:.2?}", toks.len(), st.pos, opened, t0.elapsed());
        }
        Ok((done, stat))
    }
    /// Reads `toks` as one piece, or goes on with it, until it is read (its tokens) or `stop` says so after a block (`None`). Then the piece waits in the conversation: the same call goes on,
    /// anything else done with this conversation drops it. Other conversations may do whatever they like in between.
    pub fn read_part(&self, st: &mut State, toks: &[u32], stop: &mut dyn FnMut() -> bool) -> R<Option<usize>> {
        let mut p = match st.piece.take() {
            Some(p) if p.toks == toks => *p,
            p => {
                let t0 = Instant::now();
                st.piece = p;
                self.settle(st)?;
                self.unpark(st)?;
                self.grow(st, st.pos + toks.len() + WIN)?;
                if st.kept.is_none() || toks.is_empty() || st.pos + toks.len() >= st.cap || toks.iter().any(|&t| t as usize >= VOCAB) {
                    return Err(format!("{} tokens at position {} of {}", toks.len(), st.pos, st.cap));
                }
                self.names.lock().unwrap().see(toks);
                let grown = t0.elapsed();
                let mut p = self.open(st, toks.len().next_multiple_of(ROWS))?;
                if std::env::var("WM_NEMO_TELL").is_ok() {
                    eprintln!("[nemo] a piece of {} tokens had room after {grown:.1?}, its slots after {:.1?}", toks.len(), t0.elapsed());
                }
                p.toks = toks.to_vec();
                p
            }
        };
        let weights = self.weigh(1 << 30)?;
        loop {
            if self.go_on(st, &mut p, toks)? {
                drop(weights);
                self.close(p)?;
                return Ok(Some(toks.len()));
            }
            if stop() {
                // what comes next has the cards to itself, and its time is its own (starting it behind what is still launched wins nothing, NM131)
                for c in 0..2 {
                    self.on(c)?;
                    cu::stream_synchronize().map_err(e)?;
                }
                (p.waited, p.paused) = (true, true);
                st.piece = Some(Box::new(p));
                return Ok(None);
            }
        }
    }
    /// Drops a piece that waits in `st`, which is then as before it.
    pub fn settle(&self, st: &mut State) -> R<()> {
        let Some(mut p) = st.piece.take() else { return Ok(()) };
        self.undo(st, &mut p)?;
        st.given_up = Some(p.done());
        self.close(*p).map(|_| ())
    }
    /// The engine for a piece to keep: `go_on` and `undo` set it anew before anything uses it, so it may move in between.
    fn forever(&self) -> &'static Nemo<'static> {
        // SAFETY: see above
        unsafe { std::mem::transmute::<&Nemo<'_>, &'static Nemo<'static>>(self) }
    }
    /// Memory and threads for chunks of `n` tokens.
    fn open(&self, st: &State, n: usize) -> R<Piece> {
        let (run, slots, parts) = (run_of(n), self.loan(st, n), parts(n));
        let mut tier = self.tier.lock().unwrap();
        let loan = tier.lend(slots, false)?;
        let first = loan.at.0;
        let rd = (|| {
        let [(d0, _, picks), (d1, ..)] = [0, 1].map(|c| self.plan_desk(st, n, self.pool[c] + (first + 2 * parts * BATCH) * (SLOT / 2)));
        let desk = [d0, d1];
        let kit = {
            let mut kits = self.kit.lock().unwrap();
            // the smallest that will do; else the last one makes room for a larger one
            kits.sort_by_key(|k| k.n);
            match kits.iter().position(|k| k.n >= n && k.run >= run) {
                Some(i) => kits.remove(i),
                None => {
                    let k = kits.pop();
                    let (n, run) = k.as_ref().map_or((n, run), |k| (n.max(k.n), run.max(k.run)));
                    drop(k);
                    Kit::new(self, &tier, n, run)?
                }
            }
        };
        kit.copies.drain();
        kit.copies.ring.parts.store(parts, Release);
        // what other streams put into the slots comes behind the experts that have to leave them
        for c in 0..2 {
            self.on(c)?;
            let m = &kit.marks[c];
            kit.copies.ring.used[c].iter().chain(&m.summed).chain(&m.free).try_for_each(|u| u.record()).map_err(e)?;
        }
        let var = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let mut cost = [40.0, 20.0, 190.0, 4.0, 7.0];
        if let Ok(v) = std::env::var("WM_NEMO_COST") {
            v.split(':').zip(&mut cost).for_each(|(v, c)| *c = v.parse().unwrap_or(*c));
        }
        let side = |c: usize, k: usize| -> R<_> {
            self.on(c)?;
            cu::aux_stream(k).map_err(e)
        };
        let solve = k::has_tc() && std::env::var("WM_NEMO_GDP").as_deref() != Ok("0");
        let rd = Reader { solve, fly: Default::default(), both: [None; 2], wide: None, gates: vec![], mats: vec![], ups: vec![], run, len: 0, cost, long: var("WM_NEMO_HALVES", if k::soft() { usize::MAX } else { 768 }), share: false, twice: twice(), side: [side(0, 1)?, side(1, 1)?], side_in: [side(0, 0)?, side(1, 0)?], en: self.forever(), desk, kit, stage: first, place: 0, ahead: vec![], picks, words: pick_room(n), later: false, due: None, guess: std::env::var("WM_NEMO_AHEAD").as_deref() != Ok("0"), least: var("WM_NEMO_LEAST", 48) as f32, few: var("WM_NEMO_FEW", 8).min(bulk::USERS), mine: (0, 0), down: [side(0, 2)?, side(1, 2)?], split: split(n) > 0, stat: Read::default() };
            atom(&rd.kit.host.late, 0).store(0, Relaxed);
            Ok(rd)
        })();
        match rd {
            Ok(rd) => {
                tier.busy.fetch_add(1, AcqRel);
                Ok(Piece { rd: Some(rd), n, at: None, toks: vec![], waited: false, paused: false, gone: tier.gone, devs: self.devs, busy: tier.busy.clone(), _loan: loan })
            }
            Err(m) => {
                drop(loan);
                tier.reclaim()?;
                Err(m)
            }
        }
    }
    /// The next block of the chunk `toks` (at first also what comes before it, at last what comes after it). True: the chunk is read.
    fn go_on(&self, st: &mut State, p: &mut Piece, toks: &[u32]) -> R<bool> {
        let mut tier = self.tier.lock().unwrap();
        let rd = p.rd.as_mut().unwrap();
        rd.en = self.forever();
        // SAFETY: the buffers lie in the lent slots and in `st`, both held until the streams are drained
        unsafe {
            if p.at.is_none() {
                p.at = Some(rd.begin(st, &tier, toks, p.n)?);
                // borrowing the slots and this take as long as half a block
                if cu::on("WM_NEMO_HALF") {
                    p.gone = tier.gone;
                    return Ok(false);
                }
            } else if p.gone != tier.gone {
                // a half that was in VRAM when its other half was copied ahead may be gone
                rd.ahead.clear();
            }
            let u = p.at.as_mut().unwrap();
            // where it has just waited it will wait again: the reply's window would stand in line behind copies for the next block (NM132; WM_NEMO_LATER=0: it does)
            rd.later = std::mem::take(&mut p.paused) && cu::on("WM_NEMO_LATER");
            if let Some(layer) = rd.due.take() {
                rd.prefetch(&tier, layer, toks.len())?;
            }
            rd.block(st, &tier, u, p.n)?;
            p.gone = tier.gone;
            if u.b < BLOCKS {
                return Ok(false);
            }
            while rd.land()? {}
            rd.finish(st, &u.subs, toks.len(), u.pairs, p.n, u.by_sub, u.old)?;
        }
        rd.kit.copies.drain();
        for c in 0..2 {
            self.on(c)?;
            cu::stream_synchronize().map_err(e)?;
        }
        rd.sound()?;
        // WM_NEMO_BESIDE=0: a piece that waited counts like any other
        tier.pass(toks.len(), &p.at.take().unwrap().learnt, p.waited && cu::on("WM_NEMO_BESIDE"));
        st.pos += toks.len();
        st.last = vec![toks[toks.len() - 1]];
        st.kept = Some(1);
        Ok(true)
    }
    /// The conversation as before the chunk under way.
    fn undo(&self, st: &mut State, p: &mut Piece) -> R<()> {
        let (Some(rd), Some(u)) = (p.rd.as_mut(), p.at.as_ref()) else { return Ok(()) };
        rd.en = self.forever();
        // SAFETY: as in `go_on`
        unsafe {
            while rd.land()? {}
            if u.kept < 2 {
                rd.banks(st, 1, 0)?;
            }
        }
        Ok(())
    }
    /// The piece ends and its kit goes back.
    fn close(&self, mut p: Piece) -> R<Read> {
        p.still()?;
        let Reader { kit, stat, .. } = p.rd.take().unwrap();
        let mut kits = self.kit.lock().unwrap();
        kits.push(kit);
        // one for a long piece, one for what comes between its blocks
        if kits.len() > 2 {
            kits.sort_by_key(|k| k.n);
            kits.remove(0);
        }
        drop(kits);
        drop(p);
        self.tier.lock().unwrap().reclaim()?;
        Ok(stat)
    }
}
impl Reader<'_> {
    /// Where what card `c` sends goes: into the other card, or, without a link, to page-locked memory. From there a kernel of the other card fetches it: a copy would
    /// stand in line behind the experts' (NM38).
    fn way(&self, c: usize, p: usize) -> *mut u32 {
        self.kit.host.part.as_ref().map_or(self.desk[1 - c].theirs(p, self.run), |h| mp(h, (PLACES * c + p) * self.run * WIDE).cast())
    }
    /// A mixer's last matrix `m` on card `c`: what `send` takes of its inputs `x`.
    unsafe fn last(&self, c: usize, m: Dense, x: *const f32, t: usize) -> R<()> {
        let (d, to) = (&self.desk[c], behind(self.desk[c].own(self.place), m.k, t));
        if self.both[What::Mix as usize].is_some() {
            return k::rows(x, m.k, to.x, to.ex, m.k, t).map_err(e);
        }
        k::rows(x, m.k, d.xh, d.ex, m.k, t).map_err(e)?;
        self.addends(c, m, d.held(), t)
    }
    /// This card's addends of a last matrix, for `send`.
    unsafe fn addends(&self, c: usize, m: Dense, x: Rows, t: usize) -> R<()> {
        let (d, to) = (&self.desk[c], behind(self.desk[c].own(self.place), DIM, t));
        k::mul(m, x.x, x.ex, d.r, DIM, t, false).map_err(e)?;
        k::rows(d.r, DIM, to.x, to.ex, DIM, t).map_err(e)
    }
    /// Both cards unpack the other one's half of a last matrix as well, if inputs are to travel; `own`: theirs. Nothing of this phase may be on its way.
    unsafe fn halves(&mut self, what: What, m: [&Mat; 2], own: [Dense; 2]) -> R<()> {
        let mut o = vec![];
        for c in (0..2).filter(|_| self.share && self.kit.host.part.is_some() && narrow(m[0])) {
            self.en.on(c)?;
            let mut h = own;
            h[1 - c] = { let room = self.desk[c].room[2 * what as usize + 1]; m[1 - c].unpack_shared(room.add(front(self.run)), room.add(front(self.run) / 2)) }.map_err(e)?;
            o.push(h);
        }
        self.both[what as usize] = o.try_into().ok();
        Ok(())
    }
    /// What reads the streams once block `b - 1` is through: the mixer of `b`, and its experts' router, whose rows `route` takes at once.
    fn next(&self, c: usize, b: usize, s: usize) -> Vec<Look> {
        let (d, Some(bl)) = (&self.desk[c], self.en.cards[c].blocks.get(b)) else { return vec![] };
        let router = bl.ffn.as_ref().and_then(|f| f.moe.as_ref()).map(|q| Look { read: q.read.as_ptr(), norm: q.pre.as_ptr(), to: d.held() });
        std::iter::once(Look { read: bl.conn.read.as_ptr(), norm: bl.norm.as_ptr(), to: d.rows(s) }).chain(router).collect()
    }
    /// Before run `s ..` of a phase: what earlier phases have on its way for these rows must be in the streams, and there must be a free place.
    unsafe fn before(&mut self, what: What, b: usize, s: usize) -> R<()> {
        while self.fly.len() == PLACES || self.fly.front().is_some_and(|f| (f.what, f.b) != (what, b) && f.s <= s) {
            self.land()?;
        }
        Ok(())
    }
    /// Sends a run to the other card beside the computing: that takes milliseconds through the host, in which the cards can do the next runs (NM39).
    unsafe fn send(&mut self, what: What, b: usize, s: usize, t: usize, cut: usize) -> R<()> {
        // words of a row, by the card that sends it; the squares of a feed-forward layer need no exponent
        let row = match (what, self.both.get(what as usize).copied().flatten()) {
            (What::Sums, _) => [LATENT / 2 + 1; 2],
            (_, None) => [WIDE; 2],
            (_, Some([h, _])) => h.map(|m| m.k / 2 + (what == What::Mix) as usize),
        };
        let words = |c: usize| if cut > 0 { [cut, t - cut][c].next_multiple_of(8) * DIM / 2 } else { t.next_multiple_of(8) * row[c] };
        let p = self.place;
        self.place = (p + 1) % PLACES;
        for c in 0..2 {
            self.en.on(c)?;
            let (side, d) = (self.side[c], &self.desk[c]);
            self.kit.marks[c].made[p].record().map_err(e)?;
            self.kit.marks[c].made[p].wait_on(side).map_err(e)?;
            self.kit.marks[1 - c].free[p].wait_on(side).map_err(e)?;
            cu::copy_on(side, self.way(c, p).cast(), d.own(p).cast(), words(c) * 4).map_err(e)?;
            self.kit.marks[c].sent[p].record_on(side).map_err(e)?;
        }
        for c in (0..2).filter(|_| self.kit.host.part.is_some()) {
            self.en.on(c)?;
            let (side, own, d) = (self.side_in[c], &self.kit.marks[c], &self.desk[c]);
            self.kit.marks[1 - c].sent[p].wait_on(side).map_err(e)?;
            own.summed[p].wait_on(side).map_err(e)?;
            k::fetch(d.theirs(p, self.run).cast(), self.way(1 - c, p).cast(), words(1 - c), side).map_err(e)?;
            own.free[p].record_on(side).map_err(e)?;
            own.got[p].record_on(side).map_err(e)?;
        }
        self.fly.push_back(Flight { what, b, p, s, t, cut });
        Ok(())
    }
    /// The oldest run on its way arrives. False: there was none.
    unsafe fn land(&mut self) -> R<bool> {
        let Some(f) = self.fly.pop_front() else { return Ok(false) };
        for c in 0..2 {
            self.en.on(c)?;
            // its own copy must have been made too before the source is written again
            self.kit.marks[c].sent[f.p].wait().map_err(e)?;
            if self.kit.host.part.is_some() { &self.kit.marks[c].got[f.p] } else { &self.kit.marks[1 - c].sent[f.p] }.wait().map_err(e)?;
        }
        self.arrive(f)?;
        Ok(true)
    }
    /// Both cards' parts of a run go into the streams, and the next phase's rows leave them.
    unsafe fn arrive(&mut self, Flight { what, b, p, s, t, cut }: Flight) -> R<()> {
        let en = self.en;
        // block b's last word on these rows: the next one can begin, and choose their experts
        let f = en.cards[0].blocks[b].ffn.as_ref();
        let last = match what {
            What::Mix => f.is_none(),
            What::Ffn => f.is_some_and(|f| f.moe.is_none()),
            What::Sums => true,
        };
        for c in 0..2 {
            en.on(c)?;
            let (d, bl) = (&self.desk[c], &en.cards[c].blocks[b]);
            // card 0's, card 1's: both cards do the same with them and get the same bits
            let mut from = [d.own(p), d.theirs(p, self.run)];
            if c == 1 {
                from.reverse();
            }
            let now = d.rows(s);
            let mut terms = vec![now.x.cast_const()];
            if what == What::Sums {
                let q = bl.ffn.as_ref().and_then(|f| f.moe.as_ref()).unwrap();
                let [x, y] = from.map(|x| behind(x, LATENT, t));
                k::sums(x.x, x.ex, y.x, y.ex, q.norm.as_ptr(), d.xh, d.ex, t as i32, EPS).map_err(e)?;
                k::mul16(&[(self.ups[c], d.held())], d.r.cast(), t, false).map_err(e)?;
                terms.push(d.r.cast_const().cast());
            } else if let Some(m) = self.both[what as usize] {
                let of = |i: usize| {
                    let x = behind(from[i], m[c][i].k, t);
                    (m[c][i], if what == What::Ffn { Rows { ex: null_mut(), ..x } } else { x })
                };
                k::mul16(&[of(0), of(1)], now.x, t, false).map_err(e)?;
            } else if cut > 0 {
                for (x, first, n) in [(from[0], 0, cut), (from[1], cut, t - cut)] {
                    copy(now.x.add(first * DIM / 2), x.cast_const(), n.next_multiple_of(8) * DIM / 2)?;
                }
            } else {
                k::add_rows(behind(from[0], DIM, t), behind(from[1], DIM, t), now.x, t).map_err(e)?;
            }
            // its place may be written again
            if self.kit.host.part.is_some() { &self.kit.marks[c].summed[p] } else { &self.kit.marks[c].free[p] }.record().map_err(e)?;
            let (conn, looks) = match (what, &bl.ffn) {
                (What::Mix, Some(f)) => (&bl.conn, vec![Look { read: f.conn.read.as_ptr(), norm: f.norm.as_ptr(), to: now }]),
                (What::Mix, None) => (&bl.conn, self.next(c, b + 1, s)),
                // the experts' output joins it
                (What::Ffn, _) if !last => continue,
                (_, f) => (&f.as_ref().unwrap().conn, self.next(c, b + 1, s)),
            };
            k::turn(d.h.add(s * STREAMS * DIM), &terms, conn.keep.as_ptr(), conn.write.as_ptr(), &looks, t, EPS).map_err(e)?;
        }
        if last && self.chooses(b + 1) {
            self.route(b + 1, s, t)?;
        }
        Ok(())
    }
    /// Whether block `b` has experts.
    fn chooses(&self, b: usize) -> bool {
        self.en.cards[0].blocks.get(b).and_then(|b| b.ffn.as_ref()).is_some_and(|f| f.moe.is_some())
    }
    /// The experts of block `b` for a run and their inputs, from the rows the last `turn` left. The host gets the choice with the chunk's last run.
    unsafe fn route(&mut self, b: usize, s: usize, t: usize) -> R<()> {
        if s == 0 {
            self.gates.clear();
        }
        for c in 0..2 {
            self.en.on(c)?;
            let (d, q) = (&self.desk[c], self.en.cards[c].blocks[b].ffn.as_ref().and_then(|f| f.moe.as_ref()).unwrap());
            if s == 0 {
                self.gates.push(unpack(d.room[4], self.run, [&q.gate, &q.down])?);
            }
            let [gate, down] = self.gates[c];
            k::mul(gate, d.xh, d.ex, d.logit, EXPERTS, t, false).map_err(e)?;
            k::mul(down, d.xh, d.ex, d.lat, LATENT, t, true).map_err(e)?;
            k::route(d.logit, q.bias.as_ptr(), d.ids.add(s * TOP), d.w.add(s * TOP), t as i32).map_err(e)?;
            k::lat(d.lat, d.lat_h.add(s * LATENT / 2), d.lat_ex.add(s), d.lat_one.add(s), t as i32).map_err(e)?;
            if c == 0 && s + t == self.len {
                copy(mp(&self.kit.host.ids, 0), d.ids, self.len * TOP)?;
                self.kit.marks[0].routed.record().map_err(e)?;
            }
        }
        Ok(())
    }
    /// Copies the recurrences' states in bank `from` to bank `to`.
    unsafe fn banks(&self, st: &mut State, from: usize, to: usize) -> R<()> {
        for c in 0..2 {
            self.en.on(c)?;
            for (conv, state) in st.side[c].gdp.iter_mut().flatten() {
                for (p, n) in [(conv.as_mut_ptr(), 3 * CH), (state.as_mut_ptr(), NH * DV * DK)] {
                    copy(p.add(to * n), p.add(from * n), n)?;
                }
            }
        }
        Ok(())
    }
    /// The chunk `toks` starts: its tokens, their first streams, the choice of the first block's experts. `n`: rows the working memory is laid out for.
    unsafe fn begin(&mut self, st: &mut State, tier: &tier::Tier, toks: &[u32], n: usize) -> R<Under> {
        let (en, len, pos, kept, run) = (self.en, toks.len(), st.pos, st.kept.unwrap(), self.run);
        (self.len, self.share) = (len, len >= self.long);
        let subs: Vec<(usize, usize)> = (0..len).step_by(run).map(|s| (s, run.min(len - s))).collect();
        let (by_rows, by_sub) = (0, n.div_ceil(ROWS));
        let old = by_sub + n.div_ceil(run);
        // the tokens, then what the last window's hidden states are paired with
        let pairs = if st.follow && en.cards[0].draft.is_some() { kept } else { 0 };
        let v = self.kit.host.ints.as_mut_slice();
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
            copy(d.step, mp(&self.kit.host.ints, 0), at)?;
            copy(d.tok, mp(&self.kit.host.ints, at), n + WIN)?;
            k::embed(d.tok, en.emb.as_slice().as_ptr(), d.h, STREAMS as i32, len as i32).map_err(e)?;
        }
        // the chunk leaves its states in bank 0; if it starts from there, a copy lets it be given up
        if kept < 2 {
            self.banks(st, 0, 1)?;
        }
        self.prefetch(tier, 0, len)?;
        for &(s, t) in &subs {
            for c in 0..2 {
                en.on(c)?;
                k::turn(self.desk[c].h.add(s * STREAMS * DIM), &[], null(), null(), &self.next(c, 0, s), t, EPS).map_err(e)?;
            }
            if self.chooses(0) {
                self.route(0, s, t)?;
            }
        }
        Ok(Under { b: 0, half: false, layer: 0, subs, by_rows, by_sub, old, pairs, kept, learnt: tier.learnt() })
    }
    /// Its next block.
    unsafe fn block(&mut self, st: &mut State, tier: &tier::Tier, u: &mut Under, n: usize) -> R<()> {
        let (en, len, pos, b, by_rows, by_sub) = (self.en, self.len, st.pos, u.b, u.by_rows, u.by_sub);
        let subs = &u.subs;
        let bl = [&en.cards[0].blocks[b], &en.cards[1].blocks[b]];
        if !u.half {
            match &bl[0].mix {
                Mix::Gdp { .. } => self.recurrence(st, b, bl, &subs, by_sub)?,
                Mix::Dsa { .. } => self.attention(st, b, bl, &subs, pos, by_sub, by_rows)?,
            }
            // a piece can also wait here, so a reply's pauses and a request's wait are half as long (NM133; WM_NEMO_HALF=0: only behind whole blocks)
            if bl[0].ffn.is_some() && cu::on("WM_NEMO_HALF") {
                u.half = true;
                return self.sound();
            }
        }
        u.half = false;
        if let (Some(f0), Some(f1)) = (&bl[0].ffn, &bl[1].ffn) {
            let mut plan = None;
            if f0.moe.is_some() {
                let (mut p, jobs) = self.plan(tier, &mut u.learnt, u.layer, len, n)?;
                while self.call(&mut p, 0)? {}
                if !jobs.is_empty() {
                    self.kit.marks[0].lat.synchronize().map_err(e)?;
                    self.kit.cpu.start(jobs);
                }
                plan = Some(p);
            }
            self.feed_forward(b, [f0, f1], &subs, plan.as_mut())?;
            if let Some(mut p) = plan {
                // what the feed-forward layer has on its way arrives behind experts
                while self.call(&mut p, usize::MAX)? {
                    self.land()?;
                }
                debug_assert!(p.sent == p.copies.len());
                u.layer += 1;
                if u.layer < en.layers() {
                    if self.later {
                        self.ahead.clear();
                        self.due = Some(u.layer);
                    } else {
                        self.prefetch(tier, u.layer, len)?;
                    }
                }
                self.few(len)?;
                self.sums(b, &subs)?;
            }
        }
        self.sound()?;
        // the sooner the next block's experts are known, the sooner they can be on their way
        while self.chooses(b + 1) && self.land()? {}
        u.b += 1;
        Ok(())
    }
    /// An error if a kernel has met a slot without an expert so far.
    fn sound(&self) -> R<()> {
        if atom(&self.kit.host.late, 0).load(Acquire) == 0 { Ok(()) } else { Err(NO_EXPERT.into()) }
    }
    /// The feed-forward layer of block `b`; it needs nothing of the experts, so those that have been copied ahead go between its runs.
    unsafe fn feed_forward(&mut self, b: usize, f: [&Ffn; 2], subs: &[(usize, usize)], mut plan: Option<&mut Plan>) -> R<()> {
        let mut m = vec![];
        self.ups.clear();
        for c in 0..2 {
            self.en.on(c)?;
            let room = self.desk[c].room[2];
            m.push(unpack(room, self.run, [&f[c].up, &f[c].down])?);
            if let Some(q) = &f[c].moe {
                self.ups.push(q.up.unpack(room.add(front(self.run) + f[c].up.dense_words() + f[c].down.dense_words()), room).map_err(e)?);
            }
        }
        self.halves(What::Ffn, [&f[0].down, &f[1].down], [m[0][1], m[1][1]])?;
        let wide = self.both[What::Ffn as usize].is_none();
        // the other card's half of the way up: an exchange would stand in line with the experts that are still on their way
        let mut other = vec![];
        for c in (0..2).filter(|_| self.twice && !wide) {
            self.en.on(c)?;
            let behind = f[c].up.dense_words() + f[c].down.dense_words() + f[c].moe.as_ref().map_or(0, |q| q.up.dense_words());
            let room = self.desk[c].room[2];
            other.push(f[1 - c].up.unpack_shared(room.add(front(self.run) + behind), room).map_err(e)?);
        }
        for &(s, t) in subs {
            self.before(What::Ffn, b, s)?;
            if !other.is_empty() {
                let p = self.place;
                for c in 0..2 {
                    self.en.on(c)?;
                    let d = &self.desk[c];
                    k::mul16(&[(m[c][0], d.rows(s))], d.own(p), t, true).map_err(e)?;
                    k::mul16(&[(other[c], d.rows(s))], d.theirs(p, self.run), t, true).map_err(e)?;
                }
                self.arrive(Flight { what: What::Ffn, b, p, s, t, cut: 0 })?;
                if let Some(p) = &mut plan {
                    let ahead = p.next;
                    self.call(p, ahead)?;
                }
                continue;
            }
            for c in 0..2 {
                self.en.on(c)?;
                let d = &self.desk[c];
                let to = if wide { d.xh } else { d.own(self.place) };
                k::mul16(&[(m[c][0], d.rows(s))], to, t, true).map_err(e)?;
                if wide {
                    self.addends(c, m[c][1], Rows { x: to, ex: null_mut() }, t)?;
                }
            }
            self.send(What::Ffn, b, s, t, 0)?;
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
                let x = d.rows(s);
                k::mul(self.mats[c][0], x.x, x.ex, d.u, LD, t, true).map_err(e)?;
                let (cst, state) = st.side[c].gdp[b].as_mut().unwrap();
                let (gate, alpha) = (d.u.add(CH), d.u.add(CH + NH * DV));
                let step = d.step.add(3 * (by_sub + i)) as *const i32;
                if self.solve {
                    k::gdp_tc(d.u, LD as i32, conv.as_ptr(), cst.as_mut_ptr(), alpha, alpha.add(NH), a.as_ptr(), dt.as_ptr(), state.as_mut_ptr(), step, gate, norm.as_ptr(), d.xh.cast(), d.o, NH as i32, t as i32, EPS).map_err(e)?;
                } else {
                    k::gdp_chunk(d.u, LD as i32, conv.as_ptr(), cst.as_mut_ptr(), alpha, alpha.add(NH), a.as_ptr(), dt.as_ptr(), state.as_mut_ptr(), step, gate, norm.as_ptr(), d.kv, d.o, NH as i32, t as i32, EPS).map_err(e)?;
                }
                self.last(c, self.mats[c][1], d.o, t)?;
            }
            self.send(What::Mix, b, s, t, 0)?;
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
                Mix::Gdp { inp, out, .. } => (unpack(room, self.run, [inp, out])?.to_vec(), out),
                Mix::Dsa { q, kv, out, iq, iw, .. } => (unpack(room, self.run, [q, kv, out, iq, iw])?.to_vec(), out),
            };
            self.mats.push(m);
            outs.push(out);
        }
        let own = [0, 1].map(|c| self.mats[c][if matches!(bl[c].mix, Mix::Gdp { .. }) { 1 } else { 2 }]);
        self.wide = self.by_rows(bl)?;
        self.halves(What::Mix, [outs[0], outs[1]], own)
    }
    /// For an attention that goes by rows, the other card's halves of `q` and `out` too: without tensor cores a card then chooses keys for half of the rows, and reads the keys and values
    /// they choose once, not half of them for all rows (UR5K-68). As many bytes travel: rows of what goes into the streams.
    unsafe fn by_rows(&self, bl: [&Block; 2]) -> R<Option<[Wide; 2]>> {
        let (Mix::Dsa { q: q0, out: o0, fit: Some(_), .. }, Mix::Dsa { q: q1, out: o1, fit: Some(_), .. }) = (&bl[0].mix, &bl[1].mix) else { return Ok(None) };
        if !k::soft() || !self.picks || self.share || self.kit.host.part.is_none() || self.len < SPLIT || k::trial() == 1 || k::trial() & 32 != 0 || !cu::on("WM_NEMO_WIDE") {
            return Ok(None);
        }
        let mut o = vec![];
        for c in 0..2 {
            self.en.on(c)?;
            let (room, own) = (self.desk[c].room[1], &self.mats[c]);
            let (q, out) = ([q0, q1][1 - c], [o0, o1][1 - c]);
            let at = room.add(front(self.run));
            let mut w = Wide { q: [own[0]; 2], out: [own[2]; 2] };
            w.out[1 - c] = out.unpack_shared(at, room).map_err(e)?;
            w.q[1 - c] = q.unpack_shared(at.add(out.shared_words()), room.add(front(self.run) / 2)).map_err(e)?;
            o.push(w);
        }
        Ok(o.try_into().ok())
    }
    /// Keys, values and indexer keys of the rows in `x` into the caches of block `b`.
    unsafe fn caches(&self, st: &mut State, c: usize, b: usize, kv: Dense, kn: &[Fb; 2], x: Rows, step: *const i32, t: usize) -> R<()> {
        let d = &self.desk[c];
        let (keys, vals, ik) = st.side[c].dsa[b].as_mut().unwrap();
        let ld = 2 * AD + ID;
        k::mul(kv, x.x, x.ex, d.kv, ld, t, true).map_err(e)?;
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
            if let (Some(wide), true) = (self.wide, t >= SPLIT) {
                let cut = (t / 2).next_multiple_of(ROWS);
                for c in 0..2 {
                    let part = [(0, cut), (cut, t - cut)][c];
                    self.attend(st, c, b, &bl[c].mix, wide[c], (s, t), part, pos, by_sub + i, by_rows)?;
                }
                self.send(What::Mix, b, s, t, cut)?;
                continue;
            }
            for c in 0..2 {
                self.en.on(c)?;
                let &[q, kv, out, iq, iw] = &self.mats[c][..] else { unreachable!() };
                let Mix::Dsa { kn, qn, tc, fit, .. } = &bl[c].mix else { unreachable!() };
                let d = &self.desk[c];
                let (x, y) = (d.rows(s), d.held());
                self.caches(st, c, b, kv, kn, x, d.step.add(3 * (by_sub + i)), t)?;
                k::mul(q, x.x, x.ex, d.u, NA * AD, t, true).map_err(e)?;
                if pos + s + t > top {
                    k::ln_rows(x, qn[0].as_ptr(), qn[1].as_ptr(), y, t, LN_EPS).map_err(e)?;
                    k::mul(iq, y.x, y.ex, d.iq, IHEADS * ID, t, true).map_err(e)?;
                    k::mul(iw, x.x, x.ex, d.iw, IHEADS, t, true).map_err(e)?;
                }
                let (keys, vals, ik) = st.side[c].dsa[b].as_ref().unwrap();
                // the run's choices lie where the last matrix's addends go afterwards, the lists made of them where a recurrence has its results
                let chosen = d.r.cast::<i32>();
                let at = |a: usize| d.step.add(3 * (by_rows + (s + a) / ROWS)) as *const i32;
                let picks = self.picks && (*tc || k::soft());
                if picks && pos + s + t > top {
                    let most = picked(pos + s + t, t, self.words);
                    for a in (0..t).step_by(most) {
                        let n = most.min(t - a);
                        let bound = pos + s + a + n;
                        if bound > top {
                            k::pick(d.iq.add(a * IHEADS * ID), d.iw.add(a * IHEADS), ik.as_ptr(), chosen.add(a * top), at(a), bound as i32, n as i32, 0, d.spare(), self.words).map_err(e)?;
                        }
                    }
                }
                for a in (0..if picks && fit.is_some() { 0 } else { t }).step_by(ROWS) {
                    let (n, step, sel) = (ROWS.min(t - a), at(a), chosen.add(a * top));
                    let bound = pos + s + a + n;
                    let sparse = bound > top;
                    if picks {
                    } else if sparse && *tc {
                        k::select_tc(d.iq.add(a * IHEADS * ID), d.iw.add(a * IHEADS), ik.as_ptr(), d.score, sel, step, bound as i32, n as i32, top as i32, d.xh, lists(d.aw)).map_err(e)?;
                    } else if sparse {
                        k::select(d.iq.add(a * IHEADS * ID), d.iw.add(a * IHEADS), ik.as_ptr(), d.score, bound as i32, sel, step, bound as i32, n as i32, top as i32).map_err(e)?;
                    }
                    if fit.is_none() {
                        let (q, o, sel) = (d.u.add(a * NA * AD), d.o.add(a * NA * AD), if sparse { sel } else { null() });
                        k::attn(q, keys.as_ptr(), vals.as_ptr(), sel, d.aw, top as i32, d.ap, PARTS as i32, o, null_mut(), NA as i32, step, bound as i32, 0, n as i32, top as i32).map_err(e)?;
                    }
                }
                let &Some((ke, ve)) = fit else {
                    self.last(c, out, d.o, t)?;
                    continue;
                };
                let inputs = self.both[What::Mix as usize].is_some();
                let to = if inputs { behind(d.own(self.place), NA * AD, t) } else { d.held() };
                k::attn_run(d.u, keys.as_ptr(), vals.as_ptr(), chosen, d.o.cast(), d.iw.cast(), to.x, to.ex, (pos + s) as i32, t as i32, top as i32, ke, ve).map_err(e)?;
                if !inputs {
                    self.addends(c, out, to, t)?;
                }
            }
            self.send(What::Mix, b, s, t, 0)?;
        }
        Ok(())
    }
    /// All heads of the rows `first .. first + n` of a run on card `c`: what they add to the streams, for `send`. The caches get all rows of the run.
    #[allow(clippy::too_many_arguments)]
    unsafe fn attend(&self, st: &mut State, c: usize, b: usize, mix: &Mix, wide: Wide, (s, t): (usize, usize), (first, n): (usize, usize), pos: usize, sub: usize, by_rows: usize) -> R<()> {
        let (top, all) = (DSA_TOPK, 2 * NA * AD);
        self.en.on(c)?;
        let &[_, kv, _, iq, iw] = &self.mats[c][..] else { unreachable!() };
        let Mix::Dsa { kn, qn, .. } = mix else { unreachable!() };
        let d = &self.desk[c];
        self.caches(st, c, b, kv, kn, d.rows(s), d.step.add(3 * sub), t)?;
        let (x, y, at) = (d.rows(s + first), d.held(), pos + s + first);
        for (h, q) in wide.q.into_iter().enumerate() {
            k::mul(q, x.x, x.ex, d.u.add(h * NA * AD), all, n, true).map_err(e)?;
        }
        let (keys, vals, ik) = st.side[c].dsa[b].as_ref().unwrap();
        let chosen = d.r.cast::<i32>();
        if at + n > top {
            k::ln_rows(x, qn[0].as_ptr(), qn[1].as_ptr(), y, n, LN_EPS).map_err(e)?;
            k::mul(iq, y.x, y.ex, d.iq, IHEADS * ID, n, true).map_err(e)?;
            k::mul(iw, x.x, x.ex, d.iw, IHEADS, n, true).map_err(e)?;
            let most = picked(at + n, n, self.words);
            for a in (0..n).step_by(most) {
                let m = most.min(n - a);
                if at + a + m > top {
                    let step = d.step.add(3 * (by_rows + (s + first + a) / ROWS));
                    k::pick(d.iq.add(a * IHEADS * ID), d.iw.add(a * IHEADS), ik.as_ptr(), chosen.add(a * top), step, (at + a + m) as i32, m as i32, 0, d.spare(), self.words).map_err(e)?;
                }
            }
        }
        let up = n.next_multiple_of(8);
        let of = |h: usize| (wide.out[h], Rows { x: d.o.cast::<u32>().add(h * up * NA * AD / 2), ex: d.iw.cast::<i32>().add(h * up) });
        k::attn_rows(d.u, keys.as_ptr(), vals.as_ptr(), chosen, of(0).1.x, of(0).1.ex, at as i32, n as i32).map_err(e)?;
        k::mul16(&[of(0), of(1)], d.own(self.place), n, false).map_err(e)
    }
    /// Starts copying what layer `layer` will probably miss: at most a ring full, so nothing waits for a routing that is not known yet.
    unsafe fn prefetch(&mut self, tier: &tier::Tier, layer: usize, len: usize) -> R<()> {
        self.ahead.clear();
        if !self.guess {
            return Ok(());
        }
        let list = tier.likely(layer, len, self.least, self.kit.copies.parts() * BATCH);
        for l in list.chunks(BATCH) {
            let b = self.kit.copies.next();
            let slot = |j: usize| b % self.kit.copies.parts() * BATCH + j;
            self.kit.copies.send(&l.iter().enumerate().flat_map(|(j, &x)| tier.staged(layer * EXPERTS + x, self.stage, slot(j)).1).collect::<Vec<_>>());
            self.ahead.extend(l.iter().enumerate().map(|(j, &x)| (x, slot(j), b)));
        }
        self.stat.ahead += list.len();
        Ok(())
    }
    /// Which experts of MoE layer `layer` the chunk needs, once the cards have chosen, and who computes them: calls for the cards, jobs for the CPU, whose inputs are on their way.
    unsafe fn plan(&mut self, tier: &tier::Tier, learnt: &mut tier::Learnt, layer: usize, len: usize, n: usize) -> R<(Plan, Vec<bulk::Job>)> {
        let t0 = Instant::now();
        self.kit.marks[0].routed.synchronize().map_err(e)?;
        let t1 = Instant::now();
        let ids = &self.kit.host.ids.as_slice()[..len * TOP];
        learnt.add(layer, ids);
        // some may have come into VRAM since, for a window between the blocks
        self.ahead.retain(|a| tier.slot(layer * EXPERTS + a.0) < 0);
        // uses by expert: those in VRAM first
        let mut count = [0usize; EXPERTS + 1];
        ids.iter().for_each(|&x| count[x as usize] += 1);
        // (expert, staging slot, staging batch): those in VRAM, those on their way, then the others in new batches
        let mut order: Vec<(usize, usize, Option<usize>)> = vec![];
        let mut miss = vec![];
        let mut early = [None; EXPERTS];
        self.ahead.iter().for_each(|&(x, s, b)| early[x] = Some((s, b)));
        let next = self.kit.copies.next();
        for x in (0..EXPERTS).filter(|&x| count[x] > 0) {
            match (tier.slot(layer * EXPERTS + x), early[x]) {
                (s, _) if s >= 0 => order.push((x, 0, None)),
                (_, None) => miss.push(x),
                _ => {}
            }
        }
        // the CPU's: those that cost it least for what they save PCIe
        let (mut own, stage) = (vec![], self.stage);
        // the cards have W1: they compute the inner values, the CPU only reads W2's active columns
        let half = |x: usize| self.split && tier.up(layer * EXPERTS + x).is_some();
        if self.few > 0 {
            let [whole, row, copy, part, part_row] = self.cost;
            let cpu = |x: usize| if half(x) { part + part_row * count[x] as f64 } else { whole + row * count[x] as f64 };
            let link = |x: usize| tier.staged(layer * EXPERTS + x, stage, 0).1.len() as f64 * copy;
            miss.sort_by(|&a, &b| if copy > 0.0 { (cpu(a) * link(b)).total_cmp(&(cpu(b) * link(a))) } else { count[a].cmp(&count[b]) }.then(a.cmp(&b)));
            let mut left = CPU;
            // as many as keep it busy no longer than PCIe is with the rest (NM45): both work beside the block's mixer
            let (mut spent, mut rest) = (0.0, miss.iter().map(|&x| link(x)).sum::<f64>());
            let n = miss.iter().take_while(|&&x| {
                spent += cpu(x);
                let more = if copy > 0.0 { spent <= rest } else { count[x] <= self.few };
                rest -= link(x);
                more && left.checked_sub(count[x]).map(|l| left = l).is_some()
            }).count();
            own = miss.drain(..n).collect::<Vec<usize>>();
            miss.sort_unstable();
            // whole ones first: the others wait for the cards
            own.sort_by_key(|&x| (half(x), count[x], x));
        }
        let parts_at = own.partition_point(|&x| !half(x));
        self.stat.halves = [self.stat.halves[0] + own.len() - parts_at, self.stat.halves[1] + miss.iter().filter(|&&x| tier.up(layer * EXPERTS + x).is_some()).count()];
        let staged = self.ahead.iter().filter(|a| count[a.0] > 0).count();
        order.extend(self.ahead.iter().filter(|a| count[a.0] > 0).map(|&(x, s, b)| (x, s, Some(b))));
        order.extend(miss.iter().enumerate().map(|(j, &x)| (x, (next + j / BATCH) % self.kit.copies.parts() * BATCH + j % BATCH, Some(next + j / BATCH))));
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
        let (cap_u, cap_i) = (n * TOP, items_of(n));
        let uses = &mut self.kit.host.uses.as_mut_slice()[layer * cap_u..][..len * TOP];
        let mut at = first;
        for (u, &x) in ids.iter().enumerate() {
            uses[at[x as usize]] = u as i32;
            at[x as usize] += 1;
        }
        let mut jobs = vec![];
        // uses of whole experts, then those of W2s alone
        let (at, whole) = (self.mine.0, own[..parts_at].iter().map(|&x| count[x]).sum::<usize>());
        let y0 = self.kit.host.out.as_mut_slice().as_mut_ptr();
        // the largest first; at most USERS rows a job
        let deal = |x: usize| (first[x] - at..first[x] - at + count[x]).step_by(bulk::USERS).map(move |r| r..(first[x] - at + count[x]).min(r + bulk::USERS));
        if whole > 0 {
            self.en.on(0)?;
            let d = &self.desk[0];
            k::hand(d.lat_h, d.lat_ex, uses[at..].as_ptr(), mp(&self.kit.host.lat, 0), whole, self.down[0]).map_err(e)?;
            self.kit.marks[0].lat.record_on(self.down[0]).map_err(e)?;
            let x0 = self.kit.host.lat.as_slice().as_ptr();
            for &x in own[..parts_at].iter().rev() {
                jobs.extend(deal(x).map(|r| bulk::Job { w: tier.ram(layer * EXPERTS + x), y: y0.add(r.start * LATENT), x: bulk::Given::Latents(r.map(|r| x0.add(r * LATENT)).collect()) }));
            }
        }
        if parts_at < own.len() {
            let gate = bulk::Gate::new([0, 1].map(|c| &self.kit.marks[c].inner[1]));
            let h = [0, 1].map(|c| self.kit.host.inner[c].as_slice().as_ptr());
            for &x in own[parts_at..].iter().rev() {
                jobs.extend(deal(x).map(|r| bulk::Job { w: tier.ram(layer * EXPERTS + x), y: y0.add(r.start * LATENT), x: bulk::Given::Inner(r.len(), h.map(|h| h.add((r.start - whole) * FF)), gate.clone()) }));
            }
        }
        self.stat.cpu += own.len();
        self.stat.cpu_rows += self.mine.1;
        // calls: runs of items with at most ACT uses
        let (mut calls, mut ni): (Vec<Call>, usize) = (vec![], 0);
        let items = &mut self.kit.host.items.as_mut_slice()[layer * cap_i..][..cap_i];
        let (mut parts, uses_of): (Vec<(std::ops::Range<usize>, usize)>, _) = (vec![], |i: usize| count[order[i].0]);
        for i in 0..order.len() {
            match parts.last_mut() {
                Some((r, held)) if order[r.start].2 == order[i].2 && *held + uses_of(i) <= ACT.max(n) => (r.end, *held) = (i + 1, *held + uses_of(i)),
                _ => parts.push((i..i + 1, uses_of(i))),
            }
        }
        for (r, held) in parts {
            let start = ni;
            let mut put = |by: usize| {
                for &(x, slot, _) in &order[r.clone()] {
                    let (up, down) = tier.staged(layer * EXPERTS + x, self.stage, slot).0;
                    for u in (0..count[x]).step_by(by) {
                        items[ni] = Item { up, down, first: (first[x] + u) as i32, n: by.min(count[x] - u) as i32 };
                        ni += 1;
                    }
                }
                ni
            };
            let end = put(32);
            // the outputs go by 64 uses if such items are full enough (NM92), without tensor cores always (UR5K-61)
            let n64 = r.clone().map(|i| uses_of(i).div_ceil(64)).sum::<usize>();
            let n64 = if k::soft() || 5 * held >= 3 * 64 * n64 { put(64) - end } else { 0 };
            calls.push(Call { items: start..end, n64, base: first[order[r.start].0], batch: order[r.start].2 });
        }
        let inner = ni;
        for &x in &own[parts_at..] {
            for u in (0..count[x]).step_by(32) {
                items[ni] = Item { up: tier.up(layer * EXPERTS + x).unwrap(), down: 0, first: (first[x] + u) as i32, n: 32.min(count[x] - u) as i32 };
                ni += 1;
            }
        }
        for c in 0..2 {
            self.en.on(c)?;
            let d = &self.desk[c];
            k::pull(d.uses, mp(&self.kit.host.uses, layer * cap_u), (len * TOP) as i32).map_err(e)?;
            k::pull(d.items.cast(), mp(&self.kit.host.items, layer * cap_i).cast(), (ni * std::mem::size_of::<Item>() / 4) as i32).map_err(e)?;
            if ni > inner {
                k::chunk_inner(self.en.pool[c] as *const u8, d.items.add(inner), d.uses, (at + whole) as i32, d.lat_h, d.lat_ex, d.part, (ni - inner) as i32).map_err(e)?;
                let [made, there] = &self.kit.marks[c].inner;
                made.record().map_err(e)?;
                made.wait_on(self.down[c]).map_err(e)?;
                cu::copy_on(self.down[c], mp(&self.kit.host.inner[c], 0).cast(), d.part.cast(), (self.mine.1 - whole) * FF * 2).map_err(e)?;
                there.record_on(self.down[c]).map_err(e)?;
            }
        }
        self.stat.wait += (t1 - t0).as_secs_f64();
        self.stat.plan += t1.elapsed().as_secs_f64();
        Ok((Plan { calls, at: 0, copies, first: self.ahead.first().map_or(next, |a| a.2), next, sent: 0 }, jobs))
    }
    /// Launches the next call of `p` if it is for experts in VRAM or of a staging batch below `end`. False: it is not, or there is none.
    unsafe fn call(&mut self, p: &mut Plan, end: usize) -> R<bool> {
        let Some(call) = p.calls.get(p.at).filter(|c| c.batch.is_none_or(|b| b < end)) else { return Ok(false) };
        // a batch may take the place of one whose calls are all launched
        while p.sent < p.copies.len() && p.next + p.sent < call.batch.unwrap_or(p.first) + self.kit.copies.parts() {
            debug_assert!(self.kit.copies.next() == p.next + p.sent);
            self.kit.copies.send(&p.copies[p.sent]);
            p.sent += 1;
        }
        for c in 0..2 {
            self.en.on(c)?;
            let d = &self.desk[c];
            if let Some(b) = call.batch {
                self.kit.copies.wait(c, b)?;
            }
            k::chunk_experts(self.en.pool[c] as *const u8, d.items.add(call.items.start), d.uses, call.base as i32, d.lat_h, d.lat_ex, d.lat_one, d.inner, d.out, FF as i32, call.items.len() as i32, call.n64 as i32, mp(&self.kit.host.late, 0)).map_err(e)?;
            if let Some(b) = call.batch.filter(|_| p.calls.get(p.at + 1).is_none_or(|n| n.batch != call.batch)) {
                self.kit.copies.ring.used[c][b % self.kit.copies.parts()].record().map_err(e)?;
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
        self.kit.cpu.finish();
        self.stat.cpu_wait += t.elapsed().as_secs_f64();
        for c in 0..2 {
            self.en.on(c)?;
            let d = &self.desk[c];
            k::place(d.out, d.uses.add(at), if c == 0 { self.kit.host.out.as_slice().as_ptr() } else { null() }, n as i32).map_err(e)?;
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
            self.send(What::Sums, b, s, t, 0)?;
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
            // both halves of the first product, so that nothing is exchanged here (NM88)
            let (Some(own), Some(other)) = (draft[c], draft[1 - c]) else { continue };
            let Mix::Dsa { kv, .. } = &own.mix else { unreachable!() };
            let room = self.desk[c].room[0];
            let kv_words = kv.dense_words();
            let [eh, kv] = unpack(room, self.run, [&own.eh, kv])?;
            let front = front(self.run);
            let far = other.eh.unpack_shared(room.add(front + own.eh.dense_words() + kv_words), room.add(front / 2)).map_err(e)?;
            m.push((if c == 0 { [eh, far] } else { [far, eh] }, kv));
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
                let hidden = if rows.is_some() { d.x } else { st.side[c].fin.as_mut_ptr() };
                let (eh, kv) = m[c];
                let (x, y) = (d.held(), d.rows(0));
                k::embed(d.tok.add(tok), en.emb.as_slice().as_ptr(), d.u, 1, t as i32).map_err(e)?;
                k::rms16(d.u, false, dr.enorm.as_ptr(), x, t, EPS).map_err(e)?;
                k::rms16(hidden, false, dr.hnorm.as_ptr(), y, t, EPS).map_err(e)?;
                k::mul16(&[(eh[0], x), (eh[1], y)], d.r.cast(), t, false).map_err(e)?;
                k::rms16(d.r, true, dr.norm.as_ptr(), x, t, EPS).map_err(e)?;
                let Mix::Dsa { kn, .. } = &dr.mix else { unreachable!() };
                self.caches(st, c, BLOCKS, kv, kn, x, d.step.add(3 * step), t)?;
            }
        }
        Ok(())
    }
}
