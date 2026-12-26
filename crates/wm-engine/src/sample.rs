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
/// Speculative sampling with drafts that were each the drafter's one proposal: the accepted drafts and the token behind them. `p(i)`: the distribution after the
/// token before draft `i` (`drafts.len()`: after the last one).
pub fn accept(drafts: &[u32], p: impl Fn(usize) -> Vec<(u32, f64)>, rng: &mut Rng) -> Vec<u32> {
    let mut out = vec![];
    for (i, &t) in drafts.iter().enumerate() {
        let d = p(i);
        if rng.uniform() < d.iter().find(|x| x.0 == t).map_or(0.0, |x| x.1) {
            out.push(t);
            continue;
        }
        out.push(draw(&d, rng, Some(t)));
        return out;
    }
    out.push(draw(&p(drafts.len()), rng, None));
    out
}
#[cfg(test)]
mod tests {
    use super::*;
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
                *n.entry(accept(&[draft], |_| want.clone(), &mut rng)[0]).or_insert(0usize) += 1;
            }
            for &(t, p) in &want {
                let got = *n.get(&t).unwrap_or(&0) as f64 / 200_000.0;
                assert!((got - p).abs() < 0.005, "draft {draft}, token {t}: {got} for {p}");
            }
        }
    }
}
