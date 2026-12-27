//! What a server needs of a conversation beyond windows: reading a prompt of any length with progress, checkpoints to rewind to, single rows' full logits.
//! The attention caches only grow, so a checkpoint holds the recurrences' last bank and the rows the drafter has yet to read; the rest is a position.
use super::*;
use crate::{TopRow, TpCheckpoint};

/// Prompts of fewer tokens go through windows: lending and refilling the slots a chunk needs costs more.
const SHORT: usize = 64;
/// `WM_NEMO_SHORT`: another limit, read each time so that one run can compare them.
fn short() -> usize {
    std::env::var("WM_NEMO_SHORT").ok().and_then(|v| v.parse().ok()).map_or(SHORT, |n: usize| n.max(1))
}

/// What a window should return for each row.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Want {
    Best,
    /// so many likely tokens, of which only those at most so far below the best have to be exact (0: all)
    Top(usize, f32),
    All,
}

/// A window's tokens, each row's best token or likely ones.
pub type Told = (Vec<u32>, Vec<u32>, Vec<TopRow>);
/// One conversation's part in a window of two: its given tokens, drafts behind the only one, what to tell of each row, who chooses the drafts.
pub struct Wish<'s, 'c, S> {
    pub st: &'s mut S,
    pub given: &'s [u32],
    pub drafts: usize,
    pub want: Want,
    pub by: Option<Choose<'c>>,
}
fn asked(drafts: usize, want: Want) -> Ask {
    let (top, within) = if let Want::Top(k, w) = want { (k, w) } else { (0, 0.0) };
    Ask { drafts, best: want == Want::Best, logits: want == Want::All, top, within }
}
fn told(w: Window, want: Want) -> Told {
    let rows = match want {
        Want::Best => vec![],
        Want::Top(k, _) => w.top.into_iter().map(|mut t| { t.truncate(k); TopRow::Top(t) }).collect(),
        Want::All => w.logits.chunks_exact(VOCAB).take(w.rows).map(|r| TopRow::Full(r.to_vec())).collect(),
    };
    let mut toks = w.tokens;
    toks.truncate(w.rows);
    (toks, w.best, rows)
}
/// The next piece of `left` tokens, of at most `most`: as few pieces as can be, of about the same length, since a short one costs nearly as much as one of 8,192. What is left behind it
/// is no shorter than `SHORT`.
fn piece(left: usize, most: usize) -> usize {
    match left.div_ceil(most) {
        1 => left,
        n => left.div_ceil(n).next_multiple_of(256).min(most).min(left - short()),
    }
}

impl Nemo<'_> {
    pub fn has_drafter(&self) -> bool {
        self.cards[0].draft.is_some()
    }
    /// Empties the conversation; what it had grown by goes back to the experts.
    pub fn reset(&self, st: &mut State) -> R<()> {
        self.settle(st)?;
        let cap = roomy(0, st.most);
        if st.cap > cap || st.aside.is_some() {
            st.graphs.clear();
            (st.aside, st.loan, st.cap) = (None, None, cap);
            let (side, loan) = self.sides(cap)?;
            (st.side, st.loan, st.marks) = (side, Some(loan), 0);
        }
        for c in 0..2 {
            self.on(c)?;
            for (a, b) in st.side[c].gdp.iter_mut().flatten() {
                a.zero_async().map_err(e)?;
                b.zero_async().map_err(e)?;
            }
            cu::stream_synchronize().map_err(e)?;
        }
        (st.pos, st.kept, st.alive) = (0, Some(0), 0);
        st.last.clear();
        Ok(())
    }
    /// Reads `toks`; `cb(tokens read)` between pieces and, by how many blocks are done, a few times a second within a long one; false stops there: a piece under way is dropped.
    /// Returns the tokens read.
    pub fn feed(&self, st: &mut State, toks: &[u32], cb: &mut dyn FnMut(usize) -> bool) -> R<usize> {
        let mut told = std::time::Instant::now();
        self.feed_asking(st, toks, &mut |k, whole| {
            if !whole && told.elapsed().as_millis() < 250 {
                return true;
            }
            told = std::time::Instant::now();
            cb(k)
        })
    }
    /// The same, but `cb(tokens, whole)` hears after every block of a long piece too (then not `whole`: its tokens are not read yet, and false drops them).
    pub fn feed_asking(&self, st: &mut State, toks: &[u32], cb: &mut dyn FnMut(usize, bool) -> bool) -> R<usize> {
        let mut done = 0;
        self.unpark(st)?;
        self.grow(st, st.pos + toks.len() + WIN)?;
        if toks.len() >= short() && self.reads_chunks() {
            // no piece so short that a chunk is not worth it
            let most = self.longest(st);
            while toks.len() - done >= short() {
                let n = piece(toks.len() - done, most);
                let got = self.read_until(st, &toks[done..][..n], n, Some(&mut |k| cb(done + k, false)))?.0;
                done += got;
                if got < n || !cb(done, true) {
                    return Ok(done);
                }
            }
        }
        for (i, w) in toks[done..].chunks(WIN).enumerate() {
            self.window(st, w, Ask::default())?;
            st.keep(w.len());
            done += w.len();
            if i % 16 == 15 && !cb(done, true) {
                break;
            }
        }
        Ok(done)
    }
    /// Reads the next piece of `toks`, at most `most` tokens, until `stop` says so after a block: the tokens read, 0 if the piece waits (`read_part`; the same call goes on with it).
    pub fn feed_part(&self, st: &mut State, toks: &[u32], most: usize, stop: &mut dyn FnMut() -> bool) -> R<usize> {
        if toks.len() < short() || !self.reads_chunks() {
            return self.feed(st, toks, &mut |_| true);
        }
        let n = match st.reading() {
            Some((n, _)) if n <= toks.len() => n,
            _ => piece(toks.len(), most.min(self.longest(st))),
        };
        Ok(self.read_part(st, &toks[..n], stop)?.unwrap_or(0))
    }
    /// A window of `given` tokens with up to `drafts` of the drafter's behind the only one; its tokens, each row's best token or likely ones. `State::keep` must follow.
    /// `by`: chooses the drafts.
    pub fn step(&self, st: &mut State, given: &[u32], drafts: usize, want: Want, by: Option<Choose>) -> R<Told> {
        Ok(told(self.window_by(st, given, asked(drafts, want), by)?, want))
    }
    /// The same for two conversations in one window (`windows`).
    pub fn steps(&self, a: Wish<'_, '_, State>, b: Wish<'_, '_, State>) -> R<[Told; 2]> {
        fn turn<'s, 'c>(w: Wish<'s, 'c, State>) -> (Want, Turn<'s, 'c>) {
            (w.want, Turn { st: w.st, given: w.given, ask: asked(w.drafts, w.want), by: w.by })
        }
        let ((wa, a), (wb, b)) = (turn(a), turn(b));
        let (x, y) = self.windows(a, Some(b))?;
        Ok([told(x, wa), told(y.unwrap(), wb)])
    }
    /// All logits of row `r` of the last window.
    pub fn logits_row(&self, st: &mut State, r: usize) -> R<Vec<f32>> {
        self.unpark(st)?;
        if r >= st.alive {
            return Err(format!("row {r} of {}", st.alive));
        }
        for c in 0..2 {
            self.on(c)?;
            let s = &mut st.side[c];
            // SAFETY: buffers of the state, large enough for a row; no window runs
            unsafe { self.cards[c].head.run(s.fin.as_ptr().add(r * DIM), s.head.as_mut_ptr(), s.wide.as_mut_ptr(), s.most.as_mut_ptr(), self.cards[c].head.extra(), VOCAB / 2, 1, 0, null(), s.wide_x.as_mut_ptr()).map_err(e)? };
            cu::copy_d2h_async(&s.head_h, 0, &s.head, VOCAB / 2).map_err(e)?;
        }
        for c in 0..2 {
            self.on(c)?;
            cu::stream_synchronize().map_err(e)?;
        }
        Ok(Vocab::get().sort([0, 1].map(|c| &st.side[c].head_h.as_slice()[..VOCAB / 2])))
    }
    /// (device pointer, floats) of everything a checkpoint copies on card `c`: the bank after row `kept` of each recurrence, the rows for the drafter.
    fn banks(st: &mut State, c: usize, kept: usize) -> Vec<(*mut f32, usize)> {
        let (s, b) = (&mut st.side[c], kept - 1);
        let mut v = vec![];
        for (x, y) in s.gdp.iter_mut().flatten() {
            // SAFETY: both hold WIN banks
            v.extend(unsafe { [(x.as_mut_ptr().add(b * 3 * CH), 3 * CH), (y.as_mut_ptr().add(b * NH * DV * DK), NH * DV * DK)] });
        }
        v.push((s.fin.as_mut_ptr(), WIN * DIM));
        v
    }
    pub fn checkpoint(&self, st: &mut State) -> R<TpCheckpoint> {
        self.unpark(st)?;
        let kept = st.kept.filter(|&k| k > 0).ok_or("nothing to keep a checkpoint of")?;
        let t0 = std::time::Instant::now();
        let banks = [0, 1].map(|c| Self::banks(st, c, kept));
        let len = [0, 1].map(|c| banks[c].iter().map(|b| b.1).sum::<usize>());
        // WM_NEMO_SPARE=0: always new memory, as before NM134
        let mut pin = match cu::on("WM_NEMO_SPARE").then(|| crate::tp::spare_pin(len)).flatten() {
            Some(p) => p,
            None => [PinnedHost::<f32>::new(len[0]).map_err(e)?, PinnedHost::<f32>::new(len[1]).map_err(e)?],
        };
        let had = t0.elapsed();
        for (c, b) in banks.iter().enumerate() {
            self.on(c)?;
            let mut at = pin[c].as_mut_slice().as_mut_ptr();
            for &(p, n) in b {
                // SAFETY: `pin` has room for all of them and lives until the copies are done
                unsafe {
                    cu::copy_raw(at.cast(), p.cast(), 4 * n).map_err(e)?;
                    at = at.add(n);
                }
            }
        }
        for c in 0..2 {
            self.on(c)?;
            cu::stream_synchronize().map_err(e)?;
        }
        if std::env::var("WM_NEMO_TELL").is_ok() {
            eprintln!("[nemo] a checkpoint of {:.1} MB a card: memory after {had:.1?}, copied after {:.1?}", len[0] as f64 * 4e-6, t0.elapsed());
        }
        Ok(TpCheckpoint::of_nemo(st.pos, pin, st.last.clone(), kept))
    }
    /// (device address, bytes) of all a conversation at `pos` consists of on card `c`.
    fn held(st: &mut State, c: usize) -> Vec<(usize, usize)> {
        let (pos, kept) = (st.pos, st.kept.unwrap_or(0));
        if kept == 0 {
            return vec![];
        }
        let mut v: Vec<_> = Self::banks(st, c, kept).into_iter().map(|b| (b.0 as usize, 4 * b.1)).collect();
        for (a, b, i) in st.side[c].dsa.iter().flatten() {
            v.extend([(a.as_ptr() as usize, 2 * pos * AD), (b.as_ptr() as usize, 2 * pos * AD), (i.as_ptr() as usize, 2 * pos * ID)]);
        }
        v
    }
    /// Moves the conversation to RAM and gives its slots back to the experts; whatever comes next brings it back. False: too little RAM.
    pub fn park(&self, st: &mut State) -> R<bool> {
        self.settle(st)?;
        if st.aside.is_some() {
            return Ok(true);
        }
        let list = [Self::held(st, 0), Self::held(st, 1)];
        let bytes = list.each_ref().map(|l| l.iter().map(|x| x.1).sum::<usize>());
        let free = std::fs::read_to_string("/proc/meminfo").ok().and_then(|m| m.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.trim().split(' ').next()?.parse::<usize>().ok())).unwrap_or(0) << 10;
        if free < bytes[0] + bytes[1] + (4 << 30) {
            return Ok(false);
        }
        let two = std::thread::scope(|t| {
            let job = [0, 1].map(|c| {
                let l = &list[c];
                t.spawn(move || -> R<Vec<u8>> {
                    self.on(c)?;
                    let mut v = Vec::<u8>::with_capacity(bytes[c]);
                    for &(p, n) in l {
                        // SAFETY: room for all of them; the length covers what has been copied
                        unsafe {
                            cu::copy_wait(v.as_mut_ptr().add(v.len()).cast(), p as *const _, n).map_err(e)?;
                            v.set_len(v.len() + n);
                        }
                    }
                    Ok(v)
                })
            });
            job.map(|j| j.join().unwrap())
        });
        let [a, b] = two;
        st.aside = Some([a?, b?]);
        // the graphs name addresses in the loan
        st.graphs.clear();
        st.loan = None;
        Ok(true)
    }
    pub(super) fn unpark(&self, st: &mut State) -> R<()> {
        self.settle(st)?;
        if st.aside.is_none() {
            return Ok(());
        }
        let (side, loan) = self.sides(st.cap)?;
        (st.side, st.loan, st.marks) = (side, Some(loan), 0);
        let list = [Self::held(st, 0), Self::held(st, 1)];
        let aside = st.aside.take().unwrap();
        std::thread::scope(|t| {
            let job = [0, 1].map(|c| {
                let (l, v) = (&list[c], &aside[c]);
                t.spawn(move || -> R<()> {
                    self.on(c)?;
                    let mut at = 0;
                    for &(p, n) in l {
                        // SAFETY: the same list, for the new loan
                        unsafe { cu::copy_wait(p as *mut _, v[at..][..n].as_ptr().cast(), n).map_err(e)? };
                        at += n;
                    }
                    Ok(())
                })
            });
            job.map(|j| j.join().unwrap()).into_iter().collect::<R<()>>()
        })
    }
    /// Room for `tokens` tokens and some more, up to the most the conversation may hold. Between windows. Its memory moves to a larger loan on the cards themselves;
    /// graphs are captured again.
    pub(super) fn grow(&self, st: &mut State, tokens: usize) -> R<()> {
        if tokens <= st.cap || st.cap >= st.most {
            return Ok(());
        }
        self.resize(st, roomy(tokens, st.most))
    }
    fn resize(&self, st: &mut State, cap: usize) -> R<()> {
        self.settle(st)?;
        if st.aside.is_some() {
            // laid out when it comes back
            st.cap = cap;
            return Ok(());
        }
        let t0 = Instant::now();
        let Ok((side, loan)) = self.sides(cap) else {
            // the cards do not hold both at once
            if !self.park(st)? {
                return Err(format!("no memory for {cap} tokens"));
            }
            st.cap = cap;
            return self.unpark(st);
        };
        let from = [Self::held(st, 0), Self::held(st, 1)];
        // the graphs name addresses in the old loan, which goes back at the end
        st.graphs.clear();
        let _old = (std::mem::replace(&mut st.side, side), st.loan.replace(loan));
        (st.cap, st.marks) = (cap, 0);
        let to = [Self::held(st, 0), Self::held(st, 1)];
        self.carry(&from, &to)?;
        eprintln!("[nemo] room for {cap} tokens in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        Ok(())
    }
    /// Copies each card's places `from` to `to`, which are as large, and waits.
    fn carry(&self, from: &[Vec<(usize, usize)>; 2], to: &[Vec<(usize, usize)>; 2]) -> R<()> {
        for c in 0..2 {
            self.on(c)?;
            for (&(a, n), &(b, m)) in from[c].iter().zip(&to[c]) {
                assert_eq!(n, m);
                // SAFETY: `n` bytes of two conversations' memory on this card; no window runs
                unsafe { cu::copy_raw(b as *mut _, a as *const _, n).map_err(e)? };
            }
        }
        for c in 0..2 {
            self.on(c)?;
            cu::stream_synchronize().map_err(e)?;
        }
        Ok(())
    }
    /// The conversation is about to hold `tokens` tokens: one step instead of several. An empty one also gives back what it does not need.
    pub fn fit(&self, st: &mut State, tokens: usize) -> R<()> {
        let want = roomy(tokens, st.most);
        if st.pos == 0 && want < st.cap {
            return self.resize(st, want);
        }
        self.grow(st, tokens)
    }
    /// The empty conversation `st` as if it had read what `from` holds up to its checkpoint `ck`: copied on the cards.
    pub fn seed(&self, st: &mut State, from: &mut State, ck: &TpCheckpoint) -> R<()> {
        if st.pos != 0 || ck.pos > from.pos || ck.pos >= st.most {
            return Err(format!("a conversation of {} tokens starts from the first {} of {}", st.pos, ck.pos, from.pos));
        }
        self.unpark(from)?;
        self.unpark(st)?;
        self.grow(st, ck.pos + WIN)?;
        let rows = |s: &State| [0, 1].map(|c| s.side[c].dsa.iter().flatten().flat_map(|(a, b, i)| [(a.as_ptr() as usize, 2 * ck.pos * AD), (b.as_ptr() as usize, 2 * ck.pos * AD), (i.as_ptr() as usize, 2 * ck.pos * ID)]).collect::<Vec<_>>());
        self.carry(&rows(from), &rows(st))?;
        self.restore(st, ck)
    }
    /// Bytes per card that another conversation of the engine's length would still leave above half of the experts' slots.
    pub fn room(&self) -> R<usize> {
        let mut t = self.tier.lock().unwrap();
        t.reclaim()?;
        Ok((t.free() / 2).saturating_sub(self.state_slots(self.cap)? + self.slots / 2) * k::slot_bytes(FF))
    }
    pub fn checkpoint_fits(st: &State, ck: &TpCheckpoint) -> bool {
        ck.nemo().is_some() && ck.pos <= st.most
    }
    /// Back to where `ck` was taken; the conversation must have gone on from there.
    pub fn restore(&self, st: &mut State, ck: &TpCheckpoint) -> R<()> {
        self.unpark(st)?;
        let (pin, last, kept) = ck.nemo().ok_or("another engine's checkpoint")?;
        for c in 0..2 {
            self.on(c)?;
            let mut at = pin[c].as_slice().as_ptr();
            for (p, n) in Self::banks(st, c, kept) {
                // SAFETY: the same places the checkpoint was copied from
                unsafe {
                    cu::copy_raw(p.cast(), at.cast(), 4 * n).map_err(e)?;
                    at = at.add(n);
                }
            }
            cu::stream_synchronize().map_err(e)?;
        }
        (st.pos, st.kept, st.alive) = (ck.pos, Some(kept), kept);
        st.last = last.to_vec();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pieces_cover_a_prompt() {
        for most in [256, 4096, 8192, 32768] {
            for left in (SHORT..3 * most + 700).step_by(97).chain([most, most + 1, most + SHORT, 2 * most, 2 * most + 1]) {
                let (mut at, mut n) = (0, 0);
                while left - at >= SHORT {
                    let p = piece(left - at, most);
                    assert!((SHORT..=most).contains(&p) && at + p <= left, "{p} of {} by {most}", left - at);
                    (at, n) = (at + p, n + 1);
                }
                assert_eq!((at, n), (left, left.div_ceil(most)), "{left} by {most}");
            }
        }
    }
}
