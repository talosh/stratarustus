//! The tokens beyond the common ones that the drafter can name (NM61): those the conversations had lately. Their rows of the output matrix stand twice on their card, the second
//! time in front of the common ones, so that a pass of the drafter reads one piece of the matrix that is a fraction of the whole.
use super::{e, Vocab, COMMON, R, VOCAB};
use std::collections::HashMap;
use wm_cuda::PinnedHost;

pub struct Names {
    /// places a card; 0: no list
    n: usize,
    place: HashMap<u32, usize>,
    /// by card: the token of each place, whether it was seen since the hand came by, whether the card does not have it yet
    token: [Vec<u32>; 2],
    seen: [Vec<bool>; 2],
    new: [Vec<bool>; 2],
    hand: [usize; 2],
    /// places that are `new`
    todo: [Vec<usize>; 2],
    at: [PinnedHost<i32>; 2],
}
impl Names {
    pub fn new(n: usize) -> R<Self> {
        // to begin with, the lowest ids of each card's others: merges are numbered by how frequent they were
        let token = [0, 1].map(|c| Vocab::get().token[c][COMMON..][..n].to_vec());
        let at = || PinnedHost::new(3 * n.max(1)).map_err(e);
        Ok(Names {
            n,
            place: token.iter().flat_map(|t| t.iter().enumerate().map(|(i, &t)| (t, i))).collect(),
            token,
            seen: [0, 1].map(|_| vec![false; n]),
            new: [0, 1].map(|_| vec![true; n]),
            hand: [0; 2],
            todo: [0, 1].map(|_| (0..n).collect()),
            at: [at()?, at()?],
        })
    }
    /// The token of place `i` on card `c`.
    pub fn token(&self, c: usize, i: usize) -> u32 {
        self.token[c][i]
    }
    /// These tokens are part of a conversation.
    pub fn see(&mut self, toks: &[u32]) {
        for &t in toks.iter().filter(|&&t| self.n > 0 && (t as usize) < VOCAB) {
            let (c, row) = Vocab::get().place(t);
            if row < COMMON {
                continue;
            }
            if let Some(&i) = self.place.get(&t) {
                self.seen[c][i] = true;
                continue;
            }
            // the next place whose token was not seen for a round
            while std::mem::replace(&mut self.seen[c][self.hand[c]], false) {
                self.hand[c] = (self.hand[c] + 1) % self.n;
            }
            let i = self.hand[c];
            self.hand[c] = (i + 1) % self.n;
            self.place.remove(&std::mem::replace(&mut self.token[c][i], t));
            self.place.insert(t, i);
            self.seen[c][i] = true;
            if !std::mem::replace(&mut self.new[c][i], true) {
                self.todo[c].push(i);
            }
        }
    }
    /// What card `c` has to copy, as `Head::copy` takes it. The last call's copies must be over.
    pub fn due(&mut self, c: usize) -> (*const i32, usize) {
        let n = self.todo[c].len();
        for (i, at) in self.todo[c].drain(..).zip(self.at[c].as_mut_slice().chunks_exact_mut(3)) {
            let t = self.token[c][i];
            self.new[c][i] = false;
            at.copy_from_slice(&[(self.n + Vocab::get().place(t).1) as i32, i as i32, t as i32]);
        }
        (self.at[c].as_slice().as_ptr(), n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The list without a card: the places' tokens as the copies leave them.
    #[test]
    fn follows_the_text() {
        let Ok(mut l) = Names::new(64) else { return };
        let mut card = [vec![0u32; 64], vec![0u32; 64]];
        let mut run = |l: &mut Names| {
            let mut n = 0;
            for c in 0..2 {
                let (at, k) = l.due(c);
                n += k;
                let at = unsafe { std::slice::from_raw_parts(at, 3 * k) };
                for a in at.chunks_exact(3) {
                    assert_eq!((c, a[0] as usize - 64), Vocab::get().place(a[2] as u32));
                    card[c][a[1] as usize] = a[2] as u32;
                }
            }
            for c in 0..2 {
                assert_eq!(card[c], l.token[c]);
                assert!(card[c].iter().enumerate().all(|(i, t)| l.place[t] == i));
            }
            assert_eq!(l.place.len(), 128);
            n
        };
        assert_eq!(run(&mut l), 128);
        let rare = |i: usize| Vocab::get().token[0][COMMON + 5000 + i];
        let usual = |i: usize| Vocab::get().token[1][i];
        l.see(&[usual(5), usual(COMMON - 1), rare(1), rare(2), rare(1), Vocab::get().token[0][VOCAB / 2 - 1]]);
        assert_eq!(run(&mut l), 3);
        l.see(&[rare(2), usual(7)]);
        assert_eq!(run(&mut l), 0);
        // more than there are places: what is seen again and again stays, the rest makes room; a place changes hands twice before the card hears of it
        for i in 0..1000 {
            l.see(&[rare(10 + i), rare(1)]);
        }
        assert!(run(&mut l) <= 64);
        assert!(l.place.contains_key(&rare(1)) && l.place.contains_key(&rare(1009)) && !l.place.contains_key(&rare(2)));
    }
}
