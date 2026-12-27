//! Which row of the output matrix is where (NM118): each card's share starts with half of the tokens the model writes most, all the drafter chooses from apart from those the
//! conversations had lately (`names`); the others follow, both in the order of their ids. The list decides only what can be drafted, never what is answered.
use super::VOCAB;
use std::sync::OnceLock;

/// Common tokens per card.
pub const COMMON: usize = 16384;
const HALF: usize = VOCAB / 2;
/// A bit per token, lowest first: the 2 x COMMON most used in texts the model wrote, with a share of source files (bench/nemochonk/mklist.py). It misses 0.6 to 2.1 % of
/// what replies use beyond the text's own tokens; twice as many of the lowest ids, the list before it, 2.1 to 4.3 %.
static BITS: &[u8; VOCAB / 8] = include_bytes!("common.bits");

pub struct Vocab {
    /// by card: the token of each row
    pub token: [Vec<u32>; 2],
    /// by token: card x HALF + row
    place: Vec<u32>,
}
impl Vocab {
    pub fn get() -> &'static Vocab {
        static V: OnceLock<Vocab> = OnceLock::new();
        V.get_or_init(|| {
            let (common, rest): (Vec<u32>, Vec<u32>) = (0..VOCAB as u32).partition(|&t| BITS[t as usize / 8] >> (t % 8) & 1 == 1);
            assert_eq!(common.len(), 2 * COMMON);
            let token = [0, 1].map(|c| [&common[c * COMMON..][..COMMON], &rest[c * (HALF - COMMON)..][..HALF - COMMON]].concat());
            let mut place = vec![0; VOCAB];
            for (i, &t) in token.iter().flatten().enumerate() {
                place[t as usize] = i as u32;
            }
            Vocab { token, place }
        })
    }
    /// The card and the row of a token.
    pub fn place(&self, t: u32) -> (usize, usize) {
        let i = self.place[t as usize] as usize;
        (i / HALF, i % HALF)
    }
    /// The logits of all tokens in their order, from both cards' shares.
    pub fn sort(&self, share: [&[f32]; 2]) -> Vec<f32> {
        self.place.iter().map(|&i| share[i as usize / HALF][i as usize % HALF]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_token_once() {
        let v = Vocab::get();
        for c in 0..2 {
            assert_eq!(v.token[c].len(), HALF);
            assert!(v.token[c].iter().enumerate().all(|(i, &t)| v.place(t) == (c, i)));
            // ties go to the lower row and so to the lower token, within the common ones and within the others
            assert!(v.token[c][..COMMON].is_sorted() && v.token[c][COMMON..].is_sorted());
        }
        let share = [0, 1].map(|c| v.token[c].iter().map(|&t| t as f32).collect::<Vec<_>>());
        assert!(v.sort([&share[0], &share[1]]).iter().enumerate().all(|(t, &x)| x == t as f32));
        // what every conversation needs
        assert!([2u32, 3, 4, 9, 32, 34, 35].iter().filter(|&&t| v.place(t).1 < COMMON).count() >= 5);
    }
}
