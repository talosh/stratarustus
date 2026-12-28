//! Drafts copied from the text itself (NM49): code edits, tool results and quotes repeat what the conversation already holds, so what followed the last tokens' earlier place is a
//! good guess for what follows now. No model runs for it; how far to copy follows from how long the match is and from what such matches were worth so far.
//! Only the tokens decide, not the clock: the same conversation gets the same windows again.

/// Tokens a match needs, its longest useful length, places looked at.
const LEAST: usize = 3;
const FAR: usize = 48;
const PLACES: usize = 32;
/// Match lengths from here on are one class; its chance that the first copied token is right, and that each later one is after a right one (the lower ones of code edits and of other
/// agent work, 72 replies); the tokens a window of the drafter's brings at such places, more than elsewhere (14 replies): `bench/nemochonk/copy_fit.py`, `yield_fit.py`.
const CLASSES: [(usize, f32, f32, f32); 7] =
    [(3, 0.41, 0.70, 2.25), (4, 0.60, 0.75, 2.2), (5, 0.65, 0.82, 2.3), (7, 0.77, 0.87, 2.6), (10, 0.92, 0.90, 2.5), (16, 0.93, 0.95, 2.7), (32, 0.99, 0.985, 2.7)];
/// What the numbers above count for, in tokens seen; how fast later ones fade.
const PRIOR: f32 = 6.0;
const FADE: f32 = 0.96;
/// The same for copies when their class was left to the drafter.
const REST: f32 = 0.97;
/// Tokens a copy must be expected to win: rare window sizes also cost a graph and experts that are not in VRAM.
const MARGIN: f32 = 0.3;

/// What a window costs, in any unit: a usual one with the drafter's drafts, and one of `n` given tokens: `base + row * n`. AQ3: where the drafter runs between
/// windows and drafts as far as it is sure, one of its own of `d` drafts costs `base + row * (d + 1) + draft * d` (`draft` 0: always `drafted`), and it
/// brings `yields` times the tokens of `CLASSES`.
#[derive(Clone, Copy, Debug)]
pub struct Cost {
    pub drafted: f32,
    pub base: f32,
    pub row: f32,
    pub draft: f32,
    pub yields: f32,
}
pub struct Copier {
    text: Vec<u32>,
    /// hash of `LEAST` tokens -> 1 + the place behind the last such run; from there back to the one before it
    head: Vec<u32>,
    before: Vec<u32>,
    cost: Cost,
    /// (right, seen) of first and of later copied tokens, by class
    seen: [[(f32, f32); 2]; CLASSES.len()],
    /// (tokens, what they cost) with the drafter's drafts, by class
    drafted: [(f32, f32); CLASSES.len()],
    /// ... and at all places, for a drafter whose windows differ (`Cost::draft`): text it knows by heart is not worth copying, whatever the match
    all: (f32, f32),
    /// the class of the last match and how many drafts were copied from it
    open: Option<(usize, usize)>,
}
/// `WM_COPY_LOG=1`: a line for every window at a place that has a match; `=dry` leaves them all to the drafter.
fn log_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WM_COPY_LOG").is_ok())
}
fn dry() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WM_COPY_LOG").as_deref() == Ok("dry"))
}
fn println_log(at: usize, len: usize, copied: usize, drafts: usize, kept: usize) {
    eprintln!("[copy] at {at} class {len} copied {copied} drafts {drafts} kept {kept}");
}
fn hash(t: &[u32]) -> usize {
    let h = t[..LEAST].iter().fold(0u64, |h, &t| (h ^ t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29));
    (h.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 46) as usize
}
impl Copier {
    pub fn new(text: &[u32], cost: Cost) -> Copier {
        let mut c = Copier { text: Vec::with_capacity(text.len() + 4096), head: vec![0; 1 << 18], before: Vec::with_capacity(text.len() + 4096), cost, seen: Default::default(), drafted: Default::default(), all: (0.0, 0.0), open: None };
        c.push(text);
        c
    }
    /// More of the text: all of it must come here, in order.
    pub fn push(&mut self, toks: &[u32]) {
        for &t in toks {
            // the run that ends before `t` can be looked for from now on: what follows it is known
            let n = self.text.len();
            let h = if n >= LEAST { Some(hash(&self.text[n - LEAST..])) } else { None };
            self.before.push(h.map_or(0, |h| std::mem::replace(&mut self.head[h], n as u32 + 1)));
            self.text.push(t);
        }
    }
    /// The place behind the longest earlier match of the text's end (the latest of equal ones), and its length.
    fn find(&self) -> Option<(usize, usize)> {
        let (t, n) = (&self.text[..], self.text.len());
        if n < LEAST {
            return None;
        }
        let (mut at, mut best) = (self.head[hash(&t[n - LEAST..])] as usize, None);
        for _ in 0..PLACES {
            if at == 0 {
                break;
            }
            let e = at - 1;
            let len = t[..e].iter().rev().zip(t.iter().rev()).take(FAR).take_while(|(a, b)| a == b).count();
            if len >= LEAST && best.is_none_or(|(_, l)| len > l) {
                best = Some((e, len));
            }
            at = self.before[e] as usize;
        }
        best
    }
    /// The tokens to try next, a window of one of `sizes` rows (the last token included) without its first; empty: the drafter's drafts are worth more.
    pub fn next(&mut self, sizes: &[usize]) -> Vec<u32> {
        self.open = None;
        let Some((at, len)) = self.find() else { return vec![] };
        let class = CLASSES.iter().rposition(|c| len >= c.0).unwrap();
        let p: [f32; 2] = std::array::from_fn(|i| {
            let (right, all) = self.seen[class][i];
            (right + PRIOR * [CLASSES[class].1, CLASSES[class].2][i]) / (all + PRIOR)
        });
        // a unit of time is worth what the drafter would make of it here
        let (toks, spent) = (self.drafted[class].0 + self.all.0, self.drafted[class].1 + self.all.1);
        let rate = (toks + PRIOR * CLASSES[class].3 * self.cost.yields) / (spent + PRIOR * self.cost.drafted);
        let (mut most, mut rows) = (MARGIN, 0);
        for &n in sizes.iter().filter(|&&n| n > 1 && at + n - 1 <= self.text.len()) {
            let (mut worth, mut q) = (1.0 - rate * (self.cost.base + self.cost.row * n as f32), p[0]);
            for _ in 1..n {
                worth += q;
                q *= p[1];
            }
            if worth > most {
                (most, rows) = (worth, n);
            }
        }
        self.open = Some((class, rows.max(1) - 1));
        if rows == 0 || dry() {
            self.open = Some((class, 0));
            return vec![];
        }
        self.text[at..at + rows - 1].to_vec()
    }
    /// Of the window's `drafts`, whoever made them, `kept` were right.
    pub fn learn(&mut self, kept: usize, drafts: usize) {
        let c = &self.cost;
        let spent = if c.draft == 0.0 { c.drafted } else { c.base + c.row * (drafts + 1) as f32 + c.draft * drafts as f32 };
        let open = self.open.take();
        if c.draft > 0.0 && open.is_none_or(|(_, n)| n == 0) {
            self.all = (self.all.0 * FADE + 1.0 + kept as f32, self.all.1 * FADE + spent);
        }
        let Some((class, n)) = open else { return };
        if log_on() {
            println_log(self.text.len(), CLASSES[class].0, n, drafts, kept);
        }
        if n == 0 {
            let d = &mut self.drafted[class];
            *d = (d.0 * FADE + 1.0 + kept as f32, d.1 * FADE + spent);
            // what misled once gets another chance: the text may have moved from prose to code
            self.seen[class].iter_mut().for_each(|s| *s = (s.0 * REST, s.1 * REST));
            return;
        }
        let mut add = |i: usize, right: usize, all: usize| {
            let s = &mut self.seen[class][i];
            *s = (s.0 * FADE + right as f32, s.1 * FADE + all as f32);
        };
        add(0, (kept > 0) as usize, 1);
        if kept > 0 && n > 1 {
            add(1, kept - 1, (kept - 1 + (kept < n) as usize).max(1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const COST: Cost = Cost { drafted: 13.6, base: 7.6, row: 1.86, draft: 0.0, yields: 1.0 };
    #[test]
    fn copies_the_longest_match() {
        let mut c = Copier::new(&[7, 1, 2, 3, 4, 5, 6, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 2, 3, 4, 50, 51, 52, 53], COST);
        assert!(c.next(&[4, 8]).is_empty(), "nothing like 51 52 53 before");
        // 2 3 4 stands there twice, the latest place last, but only the first one also has the 1 before it
        c.push(&[1, 2, 3, 4]);
        assert_eq!(c.find(), Some((5, 4)));
        c.push(&[5, 6, 90, 91, 92, 93]);
        assert_eq!(c.find().unwrap().1, 10);
        assert_eq!(c.next(&[4, 7]), [94, 95, 96, 97, 98, 99]);
        c.learn(6, 6);
        // no window longer than the text that is known
        let mut c = Copier::new(&[1, 2, 3, 1, 2, 3], COST);
        assert_eq!(c.find(), Some((3, 3)));
        assert!(c.next(&[16]).is_empty());
        for _ in 0..9 {
            c.push(&[1, 2, 3]);
        }
        assert_eq!(c.next(&[4]), [1, 2, 3], "a run that repeats itself");
    }
    /// The time and tokens the engine would need for `reply` behind `prompt`, the drafter bringing two tokens a window.
    fn run(prompt: &[u32], reply: &[u32]) -> (f32, usize, usize) {
        let (mut c, mut at, mut ms, mut copied) = (Copier::new(prompt, COST), 0, 0.0, 0);
        c.push(&reply[..1]);
        while at + 17 < reply.len() {
            let d = c.next(&[4, 8, 16]);
            let kept = if d.is_empty() { 1 } else { d.iter().zip(&reply[at + 1..]).take_while(|(a, b)| a == b).count() };
            c.learn(kept, d.len());
            c.push(&reply[at + 1..][..kept + 1]);
            at += kept + 1;
            copied += if d.is_empty() { 0 } else { kept };
            ms += if d.is_empty() { COST.drafted } else { COST.base + COST.row * (d.len() + 1) as f32 };
        }
        (ms, at, copied)
    }
    #[test]
    fn copies_far_what_repeats_and_costs_nothing_when_it_misleads() {
        let mut s = 1u64;
        let mut r = |n: u64| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 33) % n) as u32 };
        let text: Vec<u32> = (0..2000).map(|_| r(50000)).collect();
        let (ms, n, _) = run(&text, &text[100..900]);
        assert!(ms / (n as f32) < 0.45 * COST.drafted / 2.0, "{:.2} ms a token", ms / n as f32);
        // runs of a few known tokens, then always something new
        for known in [3, 4, 6, 12] {
            let lie: Vec<u32> = (0..300).flat_map(|_| { let a = r(1900) as usize; let mut v = text[a..a + known].to_vec(); v.extend([60000 + r(9000), 60000 + r(9000)]); v }).collect();
            let (ms, n, copied) = run(&text, &lie);
            let slower = ms / n as f32 / (COST.drafted / 2.0);
            println!("runs of {known}: {copied} of {n} tokens copied, time {slower:.3} of the drafter's");
            assert!(slower < 1.02);
        }
    }
}
