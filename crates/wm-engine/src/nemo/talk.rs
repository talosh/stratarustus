//! What a server needs of a conversation beyond windows: reading a prompt of any length with progress, checkpoints to rewind to, single rows' full logits.
//! The attention caches only grow, so a checkpoint holds the recurrences' last bank and the rows the drafter has yet to read; the rest is a position.
use super::*;
use crate::{TopRow, TpCheckpoint};

/// Prompts of fewer tokens go through windows: lending and refilling the slots a chunk needs costs more.
const SHORT: usize = 64;
/// Tokens read at a time.
const CHUNK: usize = 4096;

/// What a window should return for each row.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Want {
    Best,
    Top(usize),
    All,
}

impl Nemo<'_> {
    pub fn has_drafter(&self) -> bool {
        self.cards[0].draft.is_some()
    }
    /// Empties the conversation; what it had grown by goes back to the experts.
    pub fn reset(&self, st: &mut State) -> R<()> {
        let room = self.by.min(st.cap);
        if st.room > room || st.aside.is_some() {
            st.graphs.clear();
            (st.aside, st.loan, st.room) = (None, None, room);
            let (side, loan) = self.sides(room)?;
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
    /// Reads `toks`; `cb(tokens read)` between pieces, false stops there. Returns the tokens read.
    pub fn feed(&self, st: &mut State, toks: &[u32], cb: &mut dyn FnMut(usize) -> bool) -> R<usize> {
        let mut done = 0;
        self.unpark(st)?;
        self.grow(st, (st.pos + toks.len() + WIN).min(st.cap))?;
        if toks.len() >= SHORT && self.reads_chunks() {
            // no piece so short that a chunk is not worth it
            while toks.len() - done >= SHORT {
                let left = toks.len() - done;
                let n = if left > CHUNK && left < CHUNK + SHORT { CHUNK - SHORT } else { left.min(CHUNK) };
                self.read(st, &toks[done..][..n], CHUNK)?;
                done += n;
                if !cb(done) {
                    return Ok(done);
                }
            }
        }
        for (i, w) in toks[done..].chunks(WIN).enumerate() {
            self.window(st, w, Ask::default())?;
            st.keep(w.len());
            done += w.len();
            if i % 16 == 15 && !cb(done) {
                break;
            }
        }
        Ok(done)
    }
    /// A window of `given` tokens with up to `drafts` of the drafter's behind the only one; its tokens, each row's best token or likely ones. `State::keep` must follow.
    pub fn step(&self, st: &mut State, given: &[u32], drafts: usize, want: Want) -> R<(Vec<u32>, Vec<u32>, Vec<TopRow>)> {
        let top = if let Want::Top(k) = want { k } else { 0 };
        let w = self.window(st, given, Ask { drafts, best: want == Want::Best, logits: want == Want::All, top })?;
        let rows = match want {
            Want::Best => vec![],
            Want::Top(k) => w.top.into_iter().map(|mut t| { t.truncate(k); TopRow::Top(t) }).collect(),
            Want::All => w.logits.chunks_exact(VOCAB).take(w.rows).map(|r| TopRow::Full(r.to_vec())).collect(),
        };
        let mut toks = w.tokens;
        toks.truncate(w.rows);
        Ok((toks, w.best, rows))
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
            unsafe { self.cards[c].head.run(s.fin.as_ptr().add(r * DIM), s.head.as_mut_ptr(), s.wide.as_mut_ptr(), s.most.as_mut_ptr(), self.cards[c].head.extra(), VOCAB / 2, 1, 0, s.wide_x.as_mut_ptr()).map_err(e)? };
            cu::copy_d2h_async(&s.head_h, 0, &s.head, VOCAB / 2).map_err(e)?;
        }
        for c in 0..2 {
            self.on(c)?;
            cu::stream_synchronize().map_err(e)?;
        }
        let part = |c: usize, from: usize, n: usize| &st.side[c].head_h.as_slice()[from..][..n];
        Ok([part(0, 0, COMMON), part(1, 0, COMMON), part(0, COMMON, VOCAB / 2 - COMMON), part(1, COMMON, VOCAB / 2 - COMMON)].concat())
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
        let mut pin = vec![];
        for c in 0..2 {
            self.on(c)?;
            let b = Self::banks(st, c, kept);
            let mut h = PinnedHost::<f32>::new(b.iter().map(|b| b.1).sum()).map_err(e)?;
            let mut at = h.as_mut_slice().as_mut_ptr();
            for (p, n) in b {
                // SAFETY: `h` has room for all of them and lives until the copies are done
                unsafe {
                    cu::copy_raw(at.cast(), p.cast(), 4 * n).map_err(e)?;
                    at = at.add(n);
                }
            }
            pin.push(h);
        }
        for c in 0..2 {
            self.on(c)?;
            cu::stream_synchronize().map_err(e)?;
        }
        let b = pin.pop().unwrap();
        Ok(TpCheckpoint::of_nemo(st.pos, [pin.pop().unwrap(), b], st.last.clone(), kept))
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
        if st.aside.is_none() {
            return Ok(());
        }
        let (side, loan) = self.sides(st.room)?;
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
    /// Makes room for `n` tokens of the conversation, `by` at a time: until then the experts have the use of the memory (NM72).
    pub(super) fn grow(&self, st: &mut State, n: usize) -> R<()> {
        if n <= st.room {
            return Ok(());
        }
        let t0 = Instant::now();
        let room = n.next_multiple_of(self.by).min(st.cap).max(n);
        let Ok((side, loan)) = self.sides(room) else {
            // no room for both at once
            if !self.park(st)? {
                return Err(format!("no memory for {room} tokens"));
            }
            st.room = room;
            return self.unpark(st);
        };
        let old = [Self::held(st, 0), Self::held(st, 1)];
        // the graphs name addresses in the old loan
        st.graphs.clear();
        let gone = (std::mem::replace(&mut st.side, side), st.loan.replace(loan));
        (st.room, st.marks) = (room, 0);
        for c in 0..2 {
            let new = Self::held(st, c);
            self.on(c)?;
            for (&(from, n), (to, _)) in old[c].iter().zip(new) {
                // SAFETY: the same list for both loans, which are held until the copies are done
                unsafe { cu::copy_raw(to as *mut _, from as *const _, n).map_err(e)? };
            }
        }
        for c in 0..2 {
            self.on(c)?;
            cu::stream_synchronize().map_err(e)?;
        }
        drop(gone);
        eprintln!("[nemo] room for {room} tokens in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        Ok(())
    }
    /// Bytes per card that another conversation of the engine's length would still leave above half of the experts' slots.
    pub fn room(&self) -> R<usize> {
        let mut t = self.tier.lock().unwrap();
        t.reclaim()?;
        Ok((t.free() / 2).saturating_sub(self.state_slots(self.cap)? + self.slots / 2) * k::slot_bytes(FF))
    }
    pub fn checkpoint_fits(st: &State, ck: &TpCheckpoint) -> bool {
        ck.nemo().is_some() && ck.pos <= st.cap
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
