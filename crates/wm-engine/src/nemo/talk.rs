//! What a server needs of a conversation beyond windows: reading a prompt of any length with progress, checkpoints to rewind to, single rows' full logits.
//! The attention caches only grow, so a checkpoint holds the recurrences' last bank and the rows the drafter has yet to read; the rest is a position.
use super::*;
use crate::{TopRow, TpCheckpoint};

/// Prompts of fewer tokens go through windows: lending and refilling the slots a chunk needs costs more.
const SHORT: usize = 256;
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
    /// Empties the conversation in place.
    pub fn reset(&self, st: &mut State) -> R<()> {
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
        if r >= st.alive {
            return Err(format!("row {r} of {}", st.alive));
        }
        for c in 0..2 {
            self.on(c)?;
            let s = &mut st.side[c];
            // SAFETY: buffers of the state, large enough for a row; no window runs
            unsafe { self.cards[c].head.run(s.fin.as_ptr().add(r * DIM), s.head.as_mut_ptr(), s.wide.as_mut_ptr(), s.most.as_mut_ptr(), VOCAB / 2, 1, 0).map_err(e)? };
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
    pub fn checkpoint_fits(st: &State, ck: &TpCheckpoint) -> bool {
        ck.nemo().is_some() && ck.pos <= st.cap
    }
    /// Back to where `ck` was taken; the conversation must have gone on from there.
    pub fn restore(&self, st: &mut State, ck: &TpCheckpoint) -> R<()> {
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
