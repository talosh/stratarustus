//! PP-14: weight mixture, opt-in. `WM_DOWN_DONOR=<gguf>` (a trunk with the same tensor names: UD-Q8_K_XL's Q8_0 or the
//! BF16 conversion) and `WM_DOWN_DONOR_SET=<file>`: lines "<layer> <expert>", "<layer> *" (every expert of that layer)
//! or "*" (every expert of every layer); '#' comments. Those experts' routed down projections are read from the donor
//! (this card's ff half, file-native bytes: Q8_0 blocks or BF16) into a compact per-layer bank with a static
//! expert -> slot map; the rest stay Q6_K. Decode (single-token) only for now: verify windows and chunked prefill refuse.
use super::*;
use std::collections::BTreeMap;
use std::sync::OnceLock;

pub(super) struct DonorDown {
    pub bank: DeviceBuffer<u8>,
    pub map: DeviceBuffer<i32>,
    pub ty: u32,
}

fn set() -> Option<&'static BTreeMap<usize, Vec<usize>>> {
    static S: OnceLock<Option<BTreeMap<usize, Vec<usize>>>> = OnceLock::new();
    S.get_or_init(|| {
        std::env::var("WM_DOWN_DONOR").ok()?;
        let f = std::env::var("WM_DOWN_DONOR_SET").expect("WM_DOWN_DONOR needs WM_DOWN_DONOR_SET");
        let txt = std::fs::read_to_string(&f).unwrap_or_else(|x| panic!("{f}: {x}"));
        let mut m: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for line in txt.lines().map(|l| l.split('#').next().unwrap().trim()).filter(|l| !l.is_empty()) {
            let w: Vec<&str> = line.split_whitespace().collect();
            let layers: Vec<usize> = if w[0] == "*" { (0..64).collect() } else { vec![w[0].parse().unwrap_or_else(|_| panic!("{f}: {line:?}"))] };
            for l in layers {
                let v = m.entry(l).or_default();
                if w.len() < 2 || w[1] == "*" {
                    v.extend(0..256);
                } else {
                    v.push(w[1].parse().unwrap_or_else(|_| panic!("{f}: {line:?}")));
                }
            }
        }
        for v in m.values_mut() {
            v.sort_unstable();
            v.dedup();
            assert!(v.iter().all(|&e| e < 256), "{f}: expert id out of range");
        }
        Some(m)
    })
    .as_ref()
}

fn donor() -> &'static GgufFile {
    static G: OnceLock<GgufFile> = OnceLock::new();
    G.get_or_init(|| {
        let p = std::env::var("WM_DOWN_DONOR").unwrap();
        let g = GgufFile::open(&p).unwrap_or_else(|x| panic!("WM_DOWN_DONOR {p}: {x}"));
        eprintln!("weight mixture: down donor {p}");
        g
    })
}

pub(super) fn on() -> bool {
    set().is_some()
}

/// The donor bank of layer `l`, card `c` (ff half `ff` of `ff_all`), when the set lists experts there.
pub(super) fn load(l: usize, c: usize, ff: usize, dim: usize) -> R<Option<DonorDown>> {
    let Some(s) = set() else { return Ok(None) };
    let Some(ex) = s.get(&l).filter(|v| !v.is_empty()) else { return Ok(None) };
    let g = donor();
    let name = format!("blk.{l}.ffn_down_exps.weight");
    let t = g.tensor(&name).ok_or(format!("donor: no {name}"))?;
    let (ff_all, tdim) = (t.dims[0] as usize, t.dims[1] as usize);
    if tdim != dim || ff_all != 2 * ff || t.dims[2] != 256 {
        return Err(format!("donor {name}: dims {:?}", t.dims));
    }
    let (ty, rb) = (t.type_id, row_bytes(t.type_id, ff_all));
    let (off, len) = match ty {
        dequant::Q8_0 => (ff * c / 32 * 34, ff / 32 * 34),
        dequant::BF16 => (ff * c * 2, ff * 2),
        _ => return Err(format!("donor {name}: type {ty} (Q8_0 or BF16 only)")),
    };
    let data = g.tensor_data(t);
    let mut bank = Vec::with_capacity(ex.len() * dim * len);
    let mut map = vec![-1i32; 256];
    for (slot, &e) in ex.iter().enumerate() {
        map[e] = slot as i32;
        for r in 0..dim {
            let o = (e * dim + r) * rb + off;
            bank.extend_from_slice(&data[o..o + len]);
        }
    }
    if c == 0 {
        eprintln!("weight mixture: layer {l}: {} expert downs from the donor ({ty}), {:.2} MiB per card", ex.len(), bank.len() as f64 / 1048576.0);
    }
    Ok(Some(DonorDown { bank: DeviceBuffer::from_slice(&bank).map_err(e)?, map: DeviceBuffer::from_slice(&map).map_err(e)?, ty }))
}
