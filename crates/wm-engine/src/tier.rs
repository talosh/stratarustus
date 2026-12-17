//! Where routed experts live when they do not all fit on the card (branch p40, docs/p40/PLAN.md): a plan for a VRAM and a
//! RAM budget, and the slot cache that runs it. Host logic only: no GPU call in here, so it is tested on the CPU and can
//! replay routing traces (`strata-wm expert-plan`). `stream.rs` moves the bytes.
//!
//! An expert is one *blob*: its gate, up and down bytes, contiguous. Blob sizes differ between layers (the Q4 file has
//! three), so VRAM is divided into one pool per distinct size. A pool's first slots are *fixed*: hot experts, loaded once
//! and never evicted, with no RAM copy. The rest are *cache* slots, least recently used first out, for the cold experts.
//! Every cold expert has a source in RAM: page-locked memory up to the RAM budget, the file's mapping past it.

/// (layer, expert)
pub type Key = (u16, u16);

#[derive(Clone, Debug, Default)]
pub struct TierCfg {
    /// bytes of VRAM for expert slots
    pub vram: usize,
    /// bytes of page-locked host memory for cold experts
    pub ram: usize,
    /// experts by falling use (a routing profile); empty: no fixed slots, all VRAM is cache
    pub hot: Vec<Key>,
    /// share of `vram` the hot experts may take as fixed slots
    pub fixed_share: f64,
}

/// The slots of one blob size: slot i is at byte i * `blob` of the class's pool; slots 0..fixed.len() are fixed.
#[derive(Clone, Debug)]
pub struct Class {
    pub blob: usize,
    pub layers: Vec<u16>,
    pub fixed: Vec<Key>,
    pub cache: usize,
    /// experts of this class that are not fixed
    pub cold: usize,
}
impl Class {
    pub fn slots(&self) -> usize {
        self.fixed.len() + self.cache
    }
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub n_expert: usize,
    pub classes: Vec<Class>,
    /// class of each layer
    pub class_of: Vec<usize>,
    /// cold experts held in page-locked memory, in the order they are packed there
    pub pinned: Vec<Key>,
    /// cold experts read through the file mapping
    pub mapped: usize,
}

impl Plan {
    /// `blobs[l]`: blob bytes of layer l. `request`: the most distinct experts of one layer used by one launch.
    pub fn new(blobs: &[usize], n_expert: usize, request: usize, cfg: &TierCfg) -> Result<Plan, String> {
        let mut classes: Vec<Class> = vec![];
        let mut class_of = vec![];
        for (l, &blob) in blobs.iter().enumerate() {
            let c = classes.iter().position(|c| c.blob == blob).unwrap_or_else(|| {
                classes.push(Class { blob, layers: vec![], fixed: vec![], cache: 0, cold: 0 });
                classes.len() - 1
            });
            classes[c].layers.push(l as u16);
            class_of.push(c);
        }
        for c in &mut classes {
            c.cold = c.layers.len() * n_expert;
        }
        let all: usize = blobs.iter().map(|b| b * n_expert).sum();
        let mut is_fixed = vec![false; blobs.len() * n_expert];
        let at = |k: Key| k.0 as usize * n_expert + k.1 as usize;
        let mut left = cfg.vram;
        let mut fix = |k: Key, left: &mut usize, classes: &mut [Class]| {
            let c = &mut classes[class_of[k.0 as usize]];
            if !is_fixed[at(k)] && c.blob <= *left {
                is_fixed[at(k)] = true;
                c.fixed.push(k);
                c.cold -= 1;
                *left -= c.blob;
            }
        };
        if all <= cfg.vram {
            for l in 0..blobs.len() {
                for e in 0..n_expert {
                    fix((l as u16, e as u16), &mut left, &mut classes);
                }
            }
        } else {
            // the cache keeps room for one request per class whatever the share says
            let reserve: usize = classes.iter().map(|c| request.min(n_expert) * c.blob).sum();
            if reserve > cfg.vram {
                return Err(format!("expert VRAM budget {} MiB is below the minimum {} MiB", cfg.vram >> 20, reserve.div_ceil(1 << 20)));
            }
            let mut room = ((cfg.vram as f64 * cfg.fixed_share.clamp(0.0, 1.0)) as usize).min(cfg.vram - reserve);
            let room0 = room;
            for &k in &cfg.hot {
                if k.0 as usize >= blobs.len() || k.1 as usize >= n_expert {
                    return Err(format!("expert profile: layer {} expert {} is not in this model", k.0, k.1));
                }
                fix(k, &mut room, &mut classes);
            }
            left = cfg.vram - (room0 - room);
            for c in &mut classes {
                c.cache = request.min(c.cold);
                left -= c.cache * c.blob;
            }
            // then slot by slot to the class with the fewest cache slots per layer: each layer asks for the same number
            loop {
                let next = classes
                    .iter_mut()
                    .filter(|c| c.cache < c.cold && c.blob <= left)
                    .min_by(|a, b| (a.cache * b.layers.len()).cmp(&(b.cache * a.layers.len())));
                let Some(c) = next else { break };
                c.cache += 1;
                left -= c.blob;
            }
        }
        // page-locked: the warmest cold experts first, then evenly over the layers
        let mut pinned = vec![];
        let mut taken = is_fixed;
        let (mut ram, mut mapped) = (cfg.ram, 0);
        let rest = (0..n_expert as u16).flat_map(|e| (0..blobs.len() as u16).map(move |l| (l, e)));
        for k in cfg.hot.iter().copied().chain(rest) {
            if std::mem::replace(&mut taken[at(k)], true) {
                continue;
            }
            let b = blobs[k.0 as usize];
            if b <= ram {
                ram -= b;
                pinned.push(k);
            } else {
                mapped += 1;
            }
        }
        Ok(Plan { n_expert, classes, class_of, pinned, mapped })
    }
    pub fn vram(&self) -> usize {
        self.classes.iter().map(|c| c.slots() * c.blob).sum()
    }
    pub fn ram(&self) -> usize {
        self.pinned.iter().map(|k| self.classes[self.class_of[k.0 as usize]].blob).sum()
    }
    pub fn describe(&self) -> String {
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        let total: usize = self.classes.iter().map(|c| c.layers.len() * self.n_expert).sum();
        let mut s = format!(
            "experts: {total}, {} fixed and {} cache slots in {:.2} GiB VRAM; cold: {} page-locked in {:.2} GiB RAM, {} from the file mapping",
            self.classes.iter().map(|c| c.fixed.len()).sum::<usize>(),
            self.classes.iter().map(|c| c.cache).sum::<usize>(),
            gib(self.vram()),
            self.pinned.len(),
            gib(self.ram()),
            self.mapped
        );
        for c in &self.classes {
            s += &format!("\n  {:.2} MiB x {} layers: {} fixed, {} cache slots for {} cold", c.blob as f64 / (1 << 20) as f64, c.layers.len(), c.fixed.len(), c.cache, c.cold);
        }
        s
    }
}

const NONE: u32 = u32::MAX;

/// Least-recently-used slots of one class; slot numbers start at 0.
struct Lru {
    key: Vec<Option<Key>>,
    /// ring through node n = `key.len()`: next[n] = least, prev[n] = most recently used
    next: Vec<u32>,
    prev: Vec<u32>,
    /// the request that used a slot last
    stamp: Vec<u64>,
}
impl Lru {
    fn new(n: usize) -> Self {
        let ring = n as u32 + 1;
        Lru { key: vec![None; n], next: (0..ring).map(|i| (i + 1) % ring).collect(), prev: (0..ring).map(|i| (i + ring - 1) % ring).collect(), stamp: vec![0; n] }
    }
    /// Move slot s to the most (`recent`) or least recently used end.
    fn place(&mut self, s: u32, recent: bool) {
        let (n, i) = (self.key.len(), s as usize);
        let (p, q) = (self.prev[i], self.next[i]);
        self.next[p as usize] = q;
        self.prev[q as usize] = p;
        let (a, b) = if recent { (self.prev[n], n as u32) } else { (n as u32, self.next[n]) };
        (self.prev[i], self.next[i]) = (a, b);
        self.next[a as usize] = s;
        self.prev[b as usize] = s;
    }
}

/// One expert of a request: where it is, and whether its bytes still have to be copied there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loc {
    pub class: usize,
    pub slot: usize,
    pub miss: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub fixed: u64,
    pub hits: u64,
    pub misses: u64,
    pub miss_bytes: u64,
}
impl Stats {
    pub fn uses(&self) -> u64 {
        self.fixed + self.hits + self.misses
    }
}

/// What is in which slot right now.
pub struct Residency {
    plan: Plan,
    /// [layer * n_expert + expert] -> slot within the layer's class
    slot: Vec<u32>,
    lru: Vec<Lru>,
    clock: u64,
    pub stats: Stats,
}
impl Residency {
    pub fn new(plan: Plan) -> Self {
        let mut slot = vec![NONE; plan.class_of.len() * plan.n_expert];
        for c in &plan.classes {
            for (i, k) in c.fixed.iter().enumerate() {
                slot[k.0 as usize * plan.n_expert + k.1 as usize] = i as u32;
            }
        }
        let lru = plan.classes.iter().map(|c| Lru::new(c.cache)).collect();
        Residency { plan, slot, lru, clock: 0, stats: Stats::default() }
    }
    pub fn plan(&self) -> &Plan {
        &self.plan
    }
    /// Give every expert of one launch a slot. The caller copies the misses before the launch reads them; if a copy fails
    /// it calls `forget`. No slot handed out here is reused within the request.
    pub fn request(&mut self, layer: usize, experts: &[i32]) -> Result<Vec<Loc>, String> {
        let (class, ne) = (self.plan.class_of[layer], self.plan.n_expert);
        if let Some(&e) = experts.iter().find(|&&e| e < 0 || e as usize >= ne) {
            return Err(format!("layer {layer}: routed to expert {e} of {ne}"));
        }
        let (nf, blob) = (self.plan.classes[class].fixed.len(), self.plan.classes[class].blob);
        self.clock += 1;
        let lru = &mut self.lru[class];
        // hits first, so that no miss evicts one of them
        for &e in experts {
            let s = self.slot[layer * ne + e as usize];
            if s != NONE && s as usize >= nf {
                let i = s as usize - nf;
                lru.stamp[i] = self.clock;
                lru.place(i as u32, true);
            }
        }
        let mut out = Vec::with_capacity(experts.len());
        for &e in experts {
            let at = layer * ne + e as usize;
            let mut miss = false;
            if self.slot[at] == NONE {
                let v = lru.next[lru.key.len()] as usize;
                if v == lru.key.len() || lru.stamp[v] == self.clock {
                    // undo this request's claims: their bytes were never copied
                    for (&e, l) in experts.iter().zip(&out) {
                        if (l as &Loc).miss {
                            self.forget(layer, e);
                        }
                    }
                    return Err(format!("layer {layer}: a request of {} experts does not fit {} cache slots", experts.len(), self.plan.classes[class].cache));
                }
                if let Some(old) = lru.key[v].replace((layer as u16, e as u16)) {
                    self.slot[old.0 as usize * ne + old.1 as usize] = NONE;
                }
                self.slot[at] = (nf + v) as u32;
                lru.stamp[v] = self.clock;
                lru.place(v as u32, true);
                miss = true;
                self.stats.misses += 1;
                self.stats.miss_bytes += blob as u64;
            } else if (self.slot[at] as usize) < nf {
                self.stats.fixed += 1;
            } else {
                self.stats.hits += 1;
            }
            out.push(Loc { class, slot: self.slot[at] as usize, miss });
        }
        Ok(out)
    }
    /// P016: slots for experts of `layer`, which the next request is expected to use, without ending the request that
    /// is running now: none of its slots is handed out. Returns the experts that have to be copied in. A hint: it stops
    /// when only protected slots are left, and the real `request` for `layer` brings in whatever it left out.
    pub fn request_ahead(&mut self, layer: usize, experts: &[i32]) -> Vec<(i32, Loc)> {
        let (class, ne) = (self.plan.class_of[layer], self.plan.n_expert);
        let nf = self.plan.classes[class].fixed.len();
        let lru = &mut self.lru[class];
        // the ones already in a slot first, so that no other one evicts them
        for &e in experts {
            let s = self.slot[layer * ne + e as usize];
            if s != NONE && s as usize >= nf {
                let i = s as usize - nf;
                lru.stamp[i] = self.clock;
                lru.place(i as u32, true);
            }
        }
        let mut out = vec![];
        for &e in experts {
            let at = layer * ne + e as usize;
            if self.slot[at] != NONE {
                continue;
            }
            let v = lru.next[lru.key.len()] as usize;
            if v == lru.key.len() || lru.stamp[v] == self.clock {
                break;
            }
            if let Some(old) = lru.key[v].replace((layer as u16, e as u16)) {
                self.slot[old.0 as usize * ne + old.1 as usize] = NONE;
            }
            self.slot[at] = (nf + v) as u32;
            lru.stamp[v] = self.clock;
            lru.place(v as u32, true);
            out.push((e, Loc { class, slot: nf + v, miss: true }));
        }
        out
    }
    /// The slot of this cold expert does not hold its bytes (a copy failed): free it, first to be reused.
    pub fn forget(&mut self, layer: usize, expert: i32) {
        let (class, at) = (self.plan.class_of[layer], layer * self.plan.n_expert + expert as usize);
        let nf = self.plan.classes[class].fixed.len();
        if self.slot[at] != NONE && self.slot[at] as usize >= nf {
            let i = self.slot[at] as usize - nf;
            self.slot[at] = NONE;
            let lru = &mut self.lru[class];
            lru.key[i] = None;
            lru.stamp[i] = 0;
            lru.place(i as u32, false);
        }
    }
}

/// Routing lines "<pos> <layer> <expert>:<weight> ..." (`ref-forward`'s routing.txt) as (layer, experts), in file order.
pub fn parse_routing(text: &str) -> Result<Vec<(usize, Vec<i32>)>, String> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(n, l)| {
            let bad = || format!("routing line {}: {l:?}", n + 1);
            let mut f = l.split_whitespace();
            f.next();
            let layer = f.next().and_then(|v| v.parse().ok()).ok_or_else(bad)?;
            let ids = f.map(|v| v.split(':').next().and_then(|e| e.parse().ok()).ok_or_else(bad)).collect::<Result<_, _>>()?;
            Ok((layer, ids))
        })
        .collect()
}
/// Experts by falling use count in a trace (ties: lower layer, then lower expert).
pub fn rank(trace: &[(usize, Vec<i32>)]) -> Vec<(Key, u64)> {
    let mut n = std::collections::BTreeMap::<Key, u64>::new();
    for (l, ids) in trace {
        for &e in ids {
            *n.entry((*l as u16, e as u16)).or_default() += 1;
        }
    }
    let mut v: Vec<_> = n.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v
}
/// A profile: lines "<layer> <expert> <count>", most used first.
pub fn parse_profile(text: &str) -> Result<Vec<Key>, String> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty() && !l.starts_with('#'))
        .map(|(n, l)| {
            let mut f = l.split_whitespace().map(|v| v.parse::<u16>().ok());
            match (f.next().flatten(), f.next().flatten()) {
                (Some(l), Some(e)) => Ok((l, e)),
                _ => Err(format!("expert profile line {}: {l:?}", n + 1)),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    const Q4: usize = 589_824;
    const Q5: usize = 720_896;
    const Q6: usize = 860_160;

    /// Blob sizes per layer of the three files (GGUF headers of unsloth/Qwen4-35B-A3B-GGUF, 2026-12-14).
    fn files() -> [(&'static str, Vec<usize>); 3] {
        let v = |p: &[(usize, usize)]| p.iter().flat_map(|&(n, b)| vec![b; n]).collect::<Vec<_>>();
        [
            ("Q4", v(&[(16, 2 * Q4 + Q5), (8, 2 * Q4 + Q6), (16, 2 * Q5 + Q6)])),
            ("Q5", v(&[(32, 2 * Q5 + Q6), (8, 3 * Q6)])),
            ("Q6", v(&[(40, 3 * Q6)])),
        ]
    }
    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as usize % n
        }
    }
    fn shuffled(r: &mut Rng, layers: usize, ne: usize) -> Vec<Key> {
        let mut v: Vec<Key> = (0..layers as u16).flat_map(|l| (0..ne as u16).map(move |e| (l, e))).collect();
        for i in (1..v.len()).rev() {
            v.swap(i, r.below(i + 1));
        }
        v
    }

    #[test]
    fn plans_keep_their_budgets() {
        let mut r = Rng(3);
        for (name, blobs) in files() {
            let all: usize = blobs.iter().sum::<usize>() * 256;
            for gib in [0.25f64, 1.0, 8.0, 17.0, 20.0, 30.0] {
                for (ram_gib, share, hot) in [(0.0, 0.0, false), (4.0, 0.8, true), (64.0, 1.0, true)] {
                    let g = |x: f64| (x * (1u64 << 30) as f64) as usize;
                    let cfg = TierCfg { vram: g(gib), ram: g(ram_gib), hot: if hot { shuffled(&mut r, 40, 256) } else { vec![] }, fixed_share: share };
                    let p = Plan::new(&blobs, 256, 8, &cfg).unwrap();
                    let what = format!("{name} {gib} GiB, RAM {ram_gib}, share {share}");
                    assert!(p.vram() <= cfg.vram && p.ram() <= cfg.ram, "{what}: over budget");
                    let fixed: usize = p.classes.iter().map(|c| c.fixed.len()).sum();
                    // exclusive tiers: every expert is fixed in VRAM or has a source in RAM, never both
                    assert_eq!(fixed + p.pinned.len() + p.mapped, 40 * 256, "{what}");
                    let mut seen: Vec<Key> = p.classes.iter().flat_map(|c| c.fixed.iter().copied()).chain(p.pinned.iter().copied()).collect();
                    let n = seen.len();
                    seen.sort();
                    seen.dedup();
                    assert_eq!(seen.len(), n, "{what}: an expert in two tiers");
                    if all <= cfg.vram {
                        assert_eq!(fixed, 40 * 256, "{what}: everything fits");
                    } else {
                        assert!(p.classes.iter().all(|c| c.cache >= 8.min(c.cold)), "{what}: room for a request");
                        // no slot's worth of VRAM left idle
                        let smallest = p.classes.iter().filter(|c| c.cache < c.cold).map(|c| c.blob).min().unwrap_or(usize::MAX);
                        assert!(cfg.vram - p.vram() < smallest, "{what}: {} bytes idle", cfg.vram - p.vram());
                    }
                }
            }
            assert!(Plan::new(&blobs, 256, 8, &TierCfg { vram: 8 << 20, ..Default::default() }).is_err());
        }
    }

    #[test]
    fn size_classes_of_the_real_files() {
        let n: Vec<usize> = files().iter().map(|(_, b)| Plan::new(b, 256, 8, &TierCfg { vram: 1 << 30, ..Default::default() }).unwrap().classes.len()).collect();
        assert_eq!(n, [3, 2, 1]);
    }

    /// Random requests against a naive LRU, and against what the slots would really contain.
    #[test]
    fn cache_matches_naive_model() {
        let mut r = Rng(99);
        for round in 0..40 {
            let (layers, ne) = (1 + r.below(6), 12 + r.below(20));
            let blobs: Vec<usize> = (0..layers).map(|_| [100, 130, 170][r.below(3)]).collect();
            let vram = 4 * 8 * 170 + r.below(blobs.iter().sum::<usize>() * ne);
            let cfg = TierCfg { vram, ram: r.below(5000), hot: if round % 2 == 0 { shuffled(&mut r, layers, ne) } else { vec![] }, fixed_share: r.below(11) as f64 / 10.0 };
            let plan = Plan::new(&blobs, ne, 8, &cfg).unwrap();
            let mut content: Vec<Vec<Option<Key>>> = plan.classes.iter().map(|c| vec![None; c.slots()]).collect();
            for (c, m) in plan.classes.iter().zip(&mut content) {
                c.fixed.iter().zip(m).for_each(|(k, m)| *m = Some(*k));
            }
            let mut naive: Vec<Vec<Key>> = vec![vec![]; plan.classes.len()]; // least recent first
            let mut res = Residency::new(plan.clone());
            for step in 0..600 {
                let l = r.below(layers);
                let ids: Vec<i32> = (0..8).map(|_| r.below(ne) as i32).collect(); // repeats allowed (several rows)
                let locs = res.request(l, &ids).unwrap();
                let c = plan.class_of[l];
                let is_fixed = |e: i32| plan.classes[c].fixed.contains(&(l as u16, e as u16));
                let cold: Vec<Key> = ids.iter().filter(|&&e| !is_fixed(e)).map(|&e| (l as u16, e as u16)).collect();
                // naive: touch the hits in order, then bring in the misses
                let had = naive[c].clone();
                for k in cold.iter().filter(|k| had.contains(k)) {
                    naive[c].retain(|x| x != k);
                    naive[c].push(*k);
                }
                let mut want_miss = vec![];
                for k in &cold {
                    if !naive[c].contains(k) {
                        if naive[c].len() == plan.classes[c].cache {
                            naive[c].remove(0);
                        }
                        naive[c].push(*k);
                        want_miss.push(*k);
                    }
                }
                let got_miss: Vec<Key> = ids.iter().zip(&locs).filter(|(_, l)| l.miss).map(|(&e, _)| (l as u16, e as u16)).collect();
                assert_eq!(got_miss, want_miss, "round {round} step {step}");
                for (&e, loc) in ids.iter().zip(&locs) {
                    if loc.miss {
                        content[loc.class][loc.slot] = Some((l as u16, e as u16));
                    }
                }
                for (&e, loc) in ids.iter().zip(&locs) {
                    assert_eq!(content[loc.class][loc.slot], Some((l as u16, e as u16)), "round {round} step {step}: wrong expert in the slot");
                }
                // now and then a copy fails
                if step % 37 == 0 {
                    if let Some(k) = got_miss.first() {
                        res.forget(l, k.1 as i32);
                        naive[c].retain(|x| x != k);
                        for m in content[c].iter_mut().filter(|m| **m == Some(*k)) {
                            *m = None;
                        }
                    }
                }
            }
            assert_eq!(res.stats.uses(), 600 * 8);
        }
    }

    /// P016: a look-ahead never touches a slot of the running request, and what it brings in is there for the next one.
    #[test]
    fn look_ahead_leaves_the_running_request_alone() {
        let mut r = Rng(16);
        for round in 0..60 {
            let (layers, ne) = (2 + r.below(5), 12 + r.below(20));
            let blobs = vec![100; layers];
            let vram = 8 * 100 + r.below(layers * ne * 100);
            let cfg = TierCfg { vram, ram: 0, hot: if round % 2 == 0 { shuffled(&mut r, layers, ne) } else { vec![] }, fixed_share: r.below(11) as f64 / 10.0 };
            let plan = Plan::new(&blobs, ne, 8, &cfg).unwrap();
            let mut content: Vec<Option<Key>> = vec![None; plan.classes[0].slots()];
            plan.classes[0].fixed.iter().zip(&mut content).for_each(|(k, m)| *m = Some(*k));
            let mut res = Residency::new(plan);
            for step in 0..800 {
                let l = step % layers;
                let ids: Vec<i32> = (0..8).map(|_| r.below(ne) as i32).collect();
                let locs = res.request(l, &ids).unwrap();
                for (&e, loc) in ids.iter().zip(&locs) {
                    if loc.miss {
                        content[loc.slot] = Some((l as u16, e as u16));
                    }
                }
                let next = (l + 1) % layers;
                let ahead = res.request_ahead(next, &(0..ne as i32).collect::<Vec<_>>());
                for (e, loc) in &ahead {
                    assert!(!locs.iter().any(|q| q.slot == loc.slot), "round {round} step {step}: slot {} is in use", loc.slot);
                    content[loc.slot] = Some((next as u16, *e as u16));
                }
                for (&e, loc) in ids.iter().zip(&locs) {
                    assert_eq!(content[loc.slot], Some((l as u16, e as u16)), "round {round} step {step}: the running request lost an expert");
                }
                if let Some(&(e, loc)) = ahead.first() {
                    let got = res.request(next, &[e]).unwrap()[0];
                    assert_eq!((got.slot, got.miss), (loc.slot, false), "round {round} step {step}: prefetched and not found");
                }
            }
        }
    }

    #[test]
    fn oversized_request_is_refused_and_leaves_no_claims() {
        let plan = Plan::new(&[10], 64, 8, &TierCfg { vram: 80, ..Default::default() }).unwrap();
        let mut res = Residency::new(plan);
        res.request(0, &[1, 2, 3]).unwrap();
        assert!(res.request(0, &[1, 10, 11, 12, 13, 14, 15, 16, 17]).is_err());
        assert!(res.request(0, &[64]).is_err() && res.request(0, &[-1]).is_err());
        // expert 10 was claimed by the failed request without its bytes: it must miss again
        assert!(res.request(0, &[10]).unwrap()[0].miss);
        assert!(!res.request(0, &[1]).unwrap()[0].miss);
    }

    #[test]
    fn traces_and_profiles() {
        let t = parse_routing("0 0 3:0.5 7:0.5\n0 1 3:1.0\n1 0 7:0.9 2:0.1\n").unwrap();
        assert_eq!(t[2], (0, vec![7, 2]));
        let k = rank(&t);
        assert_eq!(k[0], ((0, 7), 2));
        let text: String = k.iter().map(|((l, e), n)| format!("{l} {e} {n}\n")).collect();
        assert_eq!(parse_profile(&text).unwrap(), k.iter().map(|x| x.0).collect::<Vec<_>>());
        assert!(parse_routing("0 x 1:2").is_err() && parse_profile("1").is_err());
    }
}
