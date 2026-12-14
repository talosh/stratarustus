//! PP-12: routing diagnostics (opt-in, never in timed runs).
//!
//! * `WM_ROUTE_DUMP=<file>`: every routing decision the engine takes (chunked prefill rows and single-token decode)
//!   is appended as a binary record: position, layer, card, the 8 ordered expert ids, their 8 weights (f32 bits), the
//!   9th-ranked expert and the router logits of ranks 8 and 9 (the near-tie margin). Both cards route the same
//!   replicated row; `bench/prec/routecmp.py` checks they agree and compares runs per logical decision. With the
//!   dump on, decode runs eagerly (a host observer cannot see inside a captured graph).
//! * `WM_ROUTE_REPLAY=<routing.txt>` (eager decode only): force a reference run's experts per (position, layer).
//!   The file must carry the `# routing v2` header (fixture hash, positions, layers, k) that `ref-forward` writes;
//!   entries are validated (no duplicates, ids in range and distinct, k per entry). Weights come from this run's own
//!   router logits by the native GPU arithmetic (`moe_route_forced`): identical ordered ids reproduce the native bits.
//!   Statistics count one logical decision per (position, layer), after checking both cards' native ids agree.
//!   Unsupported paths (chunked prefill, verify windows, graphs) refuse instead of running unforced.
use super::*;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::{Mutex, OnceLock};

pub(super) const RECORD_BYTES: usize = 4 + 2 + 2 + 8 * 4 + 8 * 4 + 4 + 4 + 4;

pub(super) fn dump_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("WM_ROUTE_DUMP").is_ok())
}

fn dump_file() -> &'static Mutex<std::fs::File> {
    static F: OnceLock<Mutex<std::fs::File>> = OnceLock::new();
    F.get_or_init(|| {
        let p = std::env::var("WM_ROUTE_DUMP").unwrap();
        Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&p).unwrap_or_else(|x| panic!("WM_ROUTE_DUMP {p}: {x}")))
    })
}

/// Rank-ordered top-9 of a router logit row (ties to the lower index, as route_warp): ids and logits.
fn top9(row: &[f32]) -> ([usize; 9], [f32; 9]) {
    let mut idx: Vec<usize> = (0..row.len()).collect();
    idx.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    let mut ids = [0usize; 9];
    let mut lg = [0f32; 9];
    for j in 0..9 {
        ids[j] = idx[j];
        lg[j] = row[idx[j]];
    }
    (ids, lg)
}

/// Append `t` rows (positions pos0..pos0 + t) of one routing call: logits [t][rr] (experts first), ids / wts [t][8].
#[allow(clippy::too_many_arguments)]
pub(super) fn observe(layer: usize, card: usize, pos0: usize, t: usize, logits: &DeviceBuffer<f32>, rr: usize, ne: usize, ids: &DeviceBuffer<i32>, wts: &DeviceBuffer<f32>) -> R<()> {
    cu::synchronize().map_err(e)?;
    let lg = logits.to_vec().map_err(e)?;
    let (iv, wv) = (ids.to_vec().map_err(e)?, wts.to_vec().map_err(e)?);
    let mut rec = Vec::with_capacity(t * RECORD_BYTES);
    for j in 0..t {
        let (top, tl) = top9(&lg[j * rr..j * rr + ne]);
        rec.extend_from_slice(&((pos0 + j) as u32).to_le_bytes());
        rec.extend_from_slice(&(layer as u16).to_le_bytes());
        rec.extend_from_slice(&(card as u16).to_le_bytes());
        for s in 0..8 {
            rec.extend_from_slice(&iv[j * 8 + s].to_le_bytes());
        }
        for s in 0..8 {
            rec.extend_from_slice(&wv[j * 8 + s].to_bits().to_le_bytes());
        }
        rec.extend_from_slice(&(top[8] as u32).to_le_bytes());
        rec.extend_from_slice(&tl[7].to_bits().to_le_bytes());
        rec.extend_from_slice(&tl[8].to_bits().to_le_bytes());
    }
    dump_file().lock().unwrap().write_all(&rec).map_err(|x| x.to_string())
}

/// FNV-1a over the token ids (the fixture identity a routing file records).
pub fn token_hash(tokens: &[u32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

pub struct Replay {
    pub hash: u64,
    pub positions: usize,
    pub layers: usize,
    pub k: usize,
    map: HashMap<(usize, usize), Vec<i32>>,
}

#[derive(Default, Debug, Clone)]
pub struct ReplayStats {
    /// logical decisions (position, layer) that consulted the replay
    pub decisions: usize,
    /// of those, the forced ordered list equalled the native one (native outputs kept)
    pub identical: usize,
    /// same expert set, different order
    pub order_only: usize,
    /// different expert set
    pub set_changed: usize,
    /// experts replaced, summed over set changes
    pub replacements: usize,
    /// native routing weight of the dropped experts, summed
    pub mass_dropped: f64,
    consumed: HashSet<(usize, usize)>,
    /// card 0's native ids of the current decision (checked against card 1)
    pending: Option<((usize, usize), Vec<i32>)>,
}

impl ReplayStats {
    pub fn covered(&self) -> usize {
        self.consumed.len()
    }
}

pub(super) fn replay() -> Option<&'static Replay> {
    static M: OnceLock<Option<Replay>> = OnceLock::new();
    M.get_or_init(|| {
        let f = std::env::var("WM_ROUTE_REPLAY").ok()?;
        Some(load(&f).unwrap_or_else(|x| panic!("WM_ROUTE_REPLAY {f}: {x}")))
    })
    .as_ref()
}

pub fn replay_stats() -> &'static Mutex<ReplayStats> {
    static S: OnceLock<Mutex<ReplayStats>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(ReplayStats::default()))
}

/// The loaded replay file's header (hash, positions, layers), for the caller's fixture check.
pub fn replay_header() -> Option<(u64, usize, usize)> {
    replay().map(|r| (r.hash, r.positions, r.layers))
}

fn load(path: &str) -> Result<Replay, String> {
    let txt = std::fs::read_to_string(path).map_err(|x| x.to_string())?;
    let mut lines = txt.lines();
    let head = lines.next().ok_or("empty file")?;
    // "# routing v2 hash <hex> positions <n> layers <L> k <k>"
    let w: Vec<&str> = head.split_whitespace().collect();
    if w.len() != 11 || w[..3] != ["#", "routing", "v2"] || w[3] != "hash" || w[5] != "positions" || w[7] != "layers" || w[9] != "k" {
        return Err(format!("missing or malformed '# routing v2' header: {head:?} (regenerate the reference with this binary)"));
    }
    let hash = u64::from_str_radix(w[4], 16).map_err(|x| x.to_string())?;
    let (positions, layers, k): (usize, usize, usize) = (w[6].parse().map_err(|_| "positions")?, w[8].parse().map_err(|_| "layers")?, w[10].parse().map_err(|_| "k")?);
    let mut map = HashMap::new();
    for (n, l) in lines.enumerate() {
        let f: Vec<&str> = l.split_whitespace().collect();
        if f.is_empty() {
            continue;
        }
        let bad = |m: &str| format!("line {}: {m}: {l:?}", n + 2);
        if f.len() != 2 + k {
            return Err(bad("wrong number of experts"));
        }
        let (p, li): (usize, usize) = (f[0].parse().map_err(|_| bad("position"))?, f[1].parse().map_err(|_| bad("layer"))?);
        if p >= positions || li >= layers {
            return Err(bad("position / layer outside the header's range"));
        }
        let ids: Vec<i32> = f[2..].iter().map(|t| t.split(':').next().unwrap().parse::<i32>()).collect::<Result<_, _>>().map_err(|_| bad("expert id"))?;
        if ids.iter().any(|&i| !(0..256).contains(&i)) {
            return Err(bad("expert id out of range"));
        }
        if ids.iter().collect::<HashSet<_>>().len() != k {
            return Err(bad("repeated expert"));
        }
        if map.insert((p, li), ids).is_some() {
            return Err(bad("duplicate (position, layer)"));
        }
    }
    if map.len() != positions * layers {
        return Err(format!("{} entries, the header promises {} x {} = {}", map.len(), positions, layers, positions * layers));
    }
    eprintln!("route replay: {} entries ({} positions x {} layers), fixture hash {hash:016x}, from {path}", map.len(), positions, layers);
    Ok(Replay { hash, positions, layers, k, map })
}

/// The forced list for (pos, layer), or an error when the replay is on but the entry is missing (never run unforced).
pub(super) fn forced(pos: usize, layer: usize, k: usize) -> R<Option<&'static [i32]>> {
    let Some(r) = replay() else { return Ok(None) };
    if r.k != k {
        return Err(format!("WM_ROUTE_REPLAY has {} experts per entry, the model routes {k}", r.k));
    }
    match r.map.get(&(pos, layer)) {
        Some(v) => Ok(Some(v.as_slice())),
        None => Err(format!("WM_ROUTE_REPLAY: no entry for position {pos} layer {layer}")),
    }
}

/// Record one card's decision: `native` = this card's own ordered ids and weights, `forced` the replayed list.
/// Card 0 is counted; card 1 must have the same native ids.
pub(super) fn account(pos: usize, layer: usize, card: usize, native: &[i32], native_w: &[f32], forced: &[i32]) -> R<()> {
    let mut s = replay_stats().lock().unwrap();
    if card == 0 {
        s.pending = Some(((pos, layer), native.to_vec()));
        if !s.consumed.insert((pos, layer)) {
            return Err(format!("route replay: (position {pos}, layer {layer}) consumed twice"));
        }
        s.decisions += 1;
        if native == forced {
            s.identical += 1;
        } else {
            let (a, b): (HashSet<i32>, HashSet<i32>) = (native.iter().copied().collect(), forced.iter().copied().collect());
            if a == b {
                s.order_only += 1;
            } else {
                s.set_changed += 1;
                s.replacements += a.difference(&b).count();
                s.mass_dropped += native.iter().zip(native_w).filter(|(i, _)| !b.contains(i)).map(|(_, &w)| w as f64).sum::<f64>();
            }
        }
    } else {
        match s.pending.take() {
            Some((key, n0)) if key == (pos, layer) => {
                if n0 != native {
                    return Err(format!("route replay: cards disagree at position {pos} layer {layer}: {n0:?} vs {native:?}"));
                }
            }
            other => return Err(format!("route replay: card {card} at ({pos}, {layer}) without card 0's decision ({other:?})")),
        }
    }
    Ok(())
}

/// PP-14 calibration (`WM_CALIB_MOE=<file>`, eager single-token decode only): per (layer, expert, full-ff channel) the
/// sums of w^2 a_i^2 (routing weight squared times the post-SwiGLU activation squared), and per (layer, expert) the
/// selection count, sum w and sum w^2. Written by `calib_flush` as u32 L, n_exp, ff, then f64 [L][n_exp][ff] moments,
/// then f64 [L][n_exp][3] (count, sum w, sum w^2).
pub(super) fn calib_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("WM_CALIB_MOE").is_ok())
}

struct Calib {
    layers: usize,
    ne: usize,
    ff: usize,
    m2: Vec<f64>,
    sel: Vec<f64>,
}

fn calib() -> &'static Mutex<Option<Calib>> {
    static C: OnceLock<Mutex<Option<Calib>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(None))
}

/// One card's half of a decode MoE call: `act` [k][ff_half] (slot order), ids / wts [k]; channel offset card * ff_half.
#[allow(clippy::too_many_arguments)]
pub(super) fn calib_add(layers: usize, ne: usize, layer: usize, card: usize, pos: usize, k: usize, ff_half: usize, act: &DeviceBuffer<f32>, ids: &DeviceBuffer<i32>, wts: &DeviceBuffer<f32>) -> R<()> {
    cu::synchronize().map_err(e)?;
    let (a, iv, wv) = (act.to_vec().map_err(e)?, ids.to_vec().map_err(e)?, wts.to_vec().map_err(e)?);
    // `WM_CALIB_TRACE=<layer>:<expert>:<full-ff channel>`: one stderr line per selection of that expert
    static TR: OnceLock<Option<(usize, usize, usize)>> = OnceLock::new();
    if let Some((tl, te, tc)) = *TR.get_or_init(|| {
        let v: Vec<usize> = std::env::var("WM_CALIB_TRACE").ok()?.split(':').filter_map(|x| x.parse().ok()).collect();
        (v.len() == 3).then(|| (v[0], v[1], v[2]))
    }) {
        if tl == layer && tc / ff_half == card {
            for j in 0..k {
                if iv[j] as usize == te {
                    let v = a[j * ff_half + tc % ff_half];
                    eprintln!("[trace] pos {pos} layer {layer} expert {te} slot {j} w {:.6} a {v:.4} wa {:.4}", wv[j], wv[j] * v);
                }
            }
        }
    }
    let mut g = calib().lock().unwrap();
    let c = g.get_or_insert_with(|| Calib { layers, ne, ff: 2 * ff_half, m2: vec![0.0; layers * ne * 2 * ff_half], sel: vec![0.0; layers * ne * 3] });
    for j in 0..k {
        let ex = iv[j] as usize;
        let w = wv[j] as f64;
        let base = (layer * c.ne + ex) * c.ff + card * ff_half;
        for i in 0..ff_half {
            let v = a[j * ff_half + i] as f64;
            c.m2[base + i] += w * w * v * v;
        }
        if card == 0 {
            let s = (layer * c.ne + ex) * 3;
            c.sel[s] += 1.0;
            c.sel[s + 1] += w;
            c.sel[s + 2] += w * w;
        }
    }
    Ok(())
}

/// Write the calibration sums (no-op without `WM_CALIB_MOE`).
pub fn calib_flush() -> R<()> {
    let Ok(path) = std::env::var("WM_CALIB_MOE") else { return Ok(()) };
    let g = calib().lock().unwrap();
    let Some(c) = g.as_ref() else { return Err("WM_CALIB_MOE: no decode MoE call was observed".into()) };
    let mut b = Vec::with_capacity(12 + 8 * (c.m2.len() + c.sel.len()));
    for v in [c.layers as u32, c.ne as u32, c.ff as u32] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for v in c.m2.iter().chain(&c.sel) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&path, b).map_err(|x| format!("{path}: {x}"))?;
    eprintln!("calibration: {} decode MoE selections per card written to {path}", c.sel.iter().step_by(3).sum::<f64>());
    Ok(())
}
