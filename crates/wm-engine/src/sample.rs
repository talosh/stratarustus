//! Drawing tokens from a row's largest logits: cuts (top-k, top-p, min-p), the draw, and speculative sampling's acceptance, whose output follows the model's own
//! distribution exactly. Shared by the engines' reply loops.

/// How a request samples: temperature above 0.
#[derive(Clone, Copy, Debug)]
pub struct Cut {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
}
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    pub fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}
/// The tokens and probabilities `q` samples from, given a row's `top_k` (or more) largest logits, largest first.
pub fn dist(top: &[(f32, u32)], q: &Cut) -> Vec<(u32, f64)> {
    let top = &top[..top.len().min(q.top_k)];
    let v0 = top[0].0 as f64;
    let pr: Vec<f64> = top.iter().map(|t| ((t.0 as f64 - v0) / q.temperature as f64).exp()).collect();
    let z: f64 = pr.iter().sum();
    let mut cut = pr.len();
    if q.min_p > 0.0 {
        let mut c2 = 1;
        while c2 < pr.len() && pr[c2] >= q.min_p as f64 {
            c2 += 1;
        }
        cut = cut.min(c2);
    }
    if q.top_p < 1.0 {
        let mut acc = 0.0;
        for i in 0..cut {
            acc += pr[i] / z;
            if acc >= q.top_p as f64 {
                cut = i + 1;
                break;
            }
        }
    }
    let zc: f64 = pr[..cut].iter().sum();
    (0..cut).map(|i| (top[i].1, pr[i] / zc)).collect()
}

/// A token of `d`, never `without`.
pub fn draw(d: &[(u32, f64)], rng: &mut Rng, without: Option<u32>) -> u32 {
    let z: f64 = d.iter().filter(|x| Some(x.0) != without).map(|x| x.1).sum();
    let mut r = rng.uniform() * z;
    let mut last = d[0].0;
    for &(t, p) in d {
        if Some(t) == without {
            continue;
        }
        last = t;
        r -= p;
        if r <= 0.0 {
            return t;
        }
    }
    last
}

/// T035: a draft drawn from `qd` was refused: the token comes from max(p - q, 0), so accepted and redrawn tokens together
/// follow p exactly (speculative sampling).
pub fn draw_rest(p: &[(u32, f64)], qd: &[(u32, f64)], rng: &mut Rng) -> u32 {
    let rest: Vec<(u32, f64)> = p.iter().map(|&(t, a)| (t, (a - qd.iter().find(|x| x.0 == t).map_or(0.0, |x| x.1)).max(0.0))).filter(|x| x.1 > 0.0).collect();
    draw(if rest.is_empty() { p } else { &rest }, rng, None)
}
/// Speculative sampling: the accepted drafts and the token behind them. `drawn`: what each draft was drawn from; drafts beyond that were the drafter's one proposal. `p(i)`: the
/// distribution after the token before draft `i` (`drafts.len()`: after the last one).
pub fn accept(drafts: &[u32], drawn: &[Vec<(u32, f64)>], p: impl Fn(usize) -> Vec<(u32, f64)>, rng: &mut Rng) -> Vec<u32> {
    let share = |d: &[(u32, f64)], t: u32| d.iter().find(|x| x.0 == t).map_or(0.0, |x| x.1);
    let mut out = vec![];
    for (i, &t) in drafts.iter().enumerate() {
        let (d, q) = (p(i), drawn.get(i));
        if rng.uniform() * q.map_or(1.0, |q| share(q, t)) < share(&d, t) {
            out.push(t);
            continue;
        }
        out.push(match q {
            Some(q) => draw_rest(&d, q, rng),
            None => draw(&d, rng, Some(t)),
        });
        return out;
    }
    out.push(draw(&p(drafts.len()), rng, None));
    out
}
/// Drafts that are each drawn from the drafter's distribution, cut as the request cuts the model's (NM113), and how many of them a window gets: by the drafter's own probability of its
/// likeliest token and by what was drawn. The limits are fitted to 8,388 places of 12 replies at temperature 1 and flat around these values; a calibrated estimate did no better
/// (`bench/nemochonk/qpolicy.py`). Any distribution leaves the replies as they are; drawing from the drafter's to the power of 1 / 0.8 is kept a little more often (`qtemp.py`).
pub struct Drawing {
    sure: f32,
    /// what each draft was drawn from
    pub from: Vec<Vec<(u32, f64)>>,
}
impl Default for Drawing {
    fn default() -> Self {
        Drawing { sure: 1.0, from: vec![] }
    }
}
impl Drawing {
    /// The first draft, one behind others, and the pass for another one: so sure at least.
    const LEAST: [f32; 3] = [0.2, 0.5, 0.8];
    /// The next draft, from `d`, unless the drafts end before it, and whether another may follow. `best`: the drafter's probability of its likeliest token.
    pub fn next(&mut self, d: Vec<(u32, f64)>, best: f32, rng: &mut Rng) -> (Option<u32>, bool) {
        self.sure *= best;
        // also ends here when `best` is not a number
        if !(self.sure >= Self::LEAST[!self.from.is_empty() as usize]) {
            return (None, false);
        }
        let t = draw(&d, rng, None);
        let (most, share) = d.iter().fold((0.0f64, 0.0), |(m, s), x| (m.max(x.1), if x.0 == t { x.1 } else { s }));
        self.sure *= (share / most) as f32;
        self.from.push(d);
        (Some(t), self.sure >= Self::LEAST[2])
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    /// So do the first two when drafts are drawn, whatever the drafter thinks and however many drafts there are.
    #[test]
    fn drawn_drafts_leave_the_distribution() {
        let q = Cut { temperature: 1.0, top_k: 64, top_p: 1.0, min_p: 0.005 };
        let rows = [[(3.0f32, 5u32), (2.5, 9), (1.0, 2), (0.5, 7)], [(1.0, 9), (0.9, 5), (0.8, 7), (-6.0, 2)]];
        // the drafter: another order, tokens the model does not have, and at the end one that is all but sure of what the model hardly takes
        let drafter = [[(4.0f32, 9u32), (3.0, 5), (2.9, 11), (0.0, 2)], [(9.0, 7), (2.0, 9), (1.0, 5), (0.0, 11)]];
        let want = [0, 1].map(|i| dist(&rows[i], &q));
        let (mut rng, mut n, mut lens) = (Rng(5), std::collections::HashMap::new(), [0usize; 3]);
        const N: usize = 400_000;
        for _ in 0..N {
            let (mut dr, mut drafts) = (Drawing::default(), vec![]);
            for d in &drafter {
                let (t, more) = dr.next(dist(d, &q), 0.9, &mut rng);
                drafts.extend(t);
                if !more {
                    break;
                }
            }
            lens[drafts.len()] += 1;
            let mut out = accept(&drafts, &dr.from, |i| want[i.min(1)].clone(), &mut rng);
            if out.len() < 2 {
                out.push(draw(&want[1], &mut rng, None));
            }
            *n.entry((out[0], out[1])).or_insert(0usize) += 1;
        }
        assert!(lens[1] > N / 10 && lens[2] > N / 10, "{lens:?}");
        for &(a, p) in &want[0] {
            for &(b, r) in &want[1] {
                let got = *n.get(&(a, b)).unwrap_or(&0) as f64 / N as f64;
                assert!((got - p * r).abs() < 0.004, "{a} {b}: {got} for {}", p * r);
            }
        }
        assert!(want[0].iter().all(|x| x.0 != 11));
    }
    /// The first token of a window follows the model's distribution, whatever was drafted.
    #[test]
    fn accepted_tokens_follow_the_model() {
        let top = [(3.0f32, 5u32), (2.5, 9), (1.0, 2), (0.5, 7), (-4.0, 1)];
        let q = Cut { temperature: 0.8, top_k: 4, top_p: 0.97, min_p: 0.0 };
        let want = dist(&top, &q);
        assert!(want.iter().all(|x| x.0 != 1), "top-k");
        for draft in [5u32, 2, 1] {
            let (mut rng, mut n) = (Rng(3), std::collections::HashMap::new());
            for _ in 0..200_000 {
                *n.entry(accept(&[draft], &[], |_| want.clone(), &mut rng)[0]).or_insert(0usize) += 1;
            }
            for &(t, p) in &want {
                let got = *n.get(&t).unwrap_or(&0) as f64 / 200_000.0;
                assert!((got - p).abs() < 0.005, "draft {draft}, token {t}: {got} for {p}");
            }
        }
    }
}
