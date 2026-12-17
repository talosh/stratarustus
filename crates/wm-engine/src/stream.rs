//! Routed experts streamed from host RAM into a VRAM slot pool (branch p40, docs/p40/PLAN.md). `tier.rs` decides where an
//! expert lives; this file owns the memory and moves the bytes, GGUF blocks as they are in the file.
//!
//! Order of events for one layer: the caller reads the routed ids back, `prepare` gives each a slot and enqueues one copy
//! per miss on a copy stream of its own, and the expert kernels, launched after it on the compute stream, wait for the
//! copies. The copies in turn wait for everything already on the compute stream, because an evicted slot may still be
//! read by an earlier launch. The host only blocks when the staging ring (experts past the RAM budget) is full.
use crate::tier::{Key, Loc, Plan, Residency, Stats, TierCfg};
use crate::{e, tensor, R};
use std::os::raw::c_void;
use wm_core::gguf::GgufFile;
use wm_cpu::dequant::row_bytes;
use wm_cuda::{self as cu, DeviceBuffer, ExpertPart, PinnedHost};

/// Page-locked memory is taken in pieces of at most this size. The driver keeps one physically contiguous list of 8 bytes
/// per page: 512 KiB for a 256 MiB piece, which a host with fragmented RAM cannot give (P010: "invalid argument" with
/// 20 GiB available). 16 MiB needs 32 KiB.
const CHUNK: usize = 16 << 20;
/// Staging buffers, one expert each.
const RING: usize = 16;
const LOAD_THREADS: usize = 8;

/// One layer's expert tensors in the file mapping: gate, up, down.
struct Source<'a> {
    ty: [u32; 3],
    /// bytes of one expert in each tensor
    bytes: [usize; 3],
    data: [&'a [u8]; 3],
    /// slots hold the `q6k_split8` layout (`SlotView` kernels) instead of the file's blocks
    split: bool,
}
impl<'a> Source<'a> {
    fn open(files: &'a [GgufFile], layer: usize, n_expert: usize, split: bool) -> R<Self> {
        let (mut ty, mut bytes, mut data) = ([0; 3], [0; 3], [&[][..]; 3]);
        for (i, n) in ["gate", "up", "down"].iter().enumerate() {
            let name = format!("blk.{layer}.ffn_{n}_exps.weight");
            let (b, t, k, rows) = tensor(files, &name)?;
            if !cu::expert_type_ok(t) {
                return Err(format!("{name}: expert type {t} cannot be streamed (Q4_K, Q5_K, Q6_K)"));
            }
            if rows % n_expert != 0 {
                return Err(format!("{name}: {rows} rows for {n_expert} experts"));
            }
            (ty[i], bytes[i], data[i]) = (t, rows / n_expert * row_bytes(t, k), b);
        }
        if split && (ty != [wm_cpu::dequant::Q6_K; 3] || bytes.iter().any(|&b| b != bytes[0] || b % 1680 != 0)) {
            return Err(format!("blk.{layer}: the one-card fast path streams Q6_K experts only (types {ty:?}); leave --tp out for Q4_K / Q5_K"));
        }
        Ok(Source { ty, bytes, data, split })
    }
    fn blob(&self) -> usize {
        self.bytes.iter().sum()
    }
    /// Expert `x`'s blob into `out`.
    fn read(&self, x: usize, out: &mut [u8]) {
        let mut at = 0;
        for (b, &n) in self.data.iter().zip(&self.bytes) {
            let b = &b[x * n..(x + 1) * n];
            if self.split {
                cu::q6k_split8_seq(b, &mut out[at..at + n]);
            } else {
                out[at..at + n].copy_from_slice(b);
            }
            at += n;
        }
    }
}

/// What the kernels of one layer read: the types and one address per routed slot.
pub struct Parts<'a> {
    pub ty: [u32; 3],
    pub gate: Vec<ExpertPart<'a>>,
    pub up: Vec<ExpertPart<'a>>,
    pub down: Vec<ExpertPart<'a>>,
}

pub struct ExpertStore<'a> {
    dev: i32,
    src: Vec<Source<'a>>,
    res: Residency,
    /// VRAM, one pool per size class
    pool: Vec<DeviceBuffer<u8>>,
    /// page-locked cold experts, and where each one starts: [layer * n_expert + expert] -> (chunk, offset)
    ram: Vec<PinnedHost<u8>>,
    ram_at: Vec<Option<(u32, usize)>>,
    /// staging for experts read through the mapping: the event is the buffer's last copy
    ring: Vec<(PinnedHost<u8>, cu::Event)>,
    ring_next: usize,
    copy: *mut c_void,
    /// compute stream reached / copies done
    reached: cu::Event,
    copied: cu::Event,
    /// misses served through the mapping (the rest came from page-locked memory)
    mapped_misses: u64,
    /// P016: compute stream before the running layer's kernels / look-ahead copies done, and whether one is in flight
    before: cu::Event,
    ahead_done: cu::Event,
    ahead_pending: bool,
    /// experts and bytes copied by look-aheads
    ahead: (u64, u64),
}

impl<'a> ExpertStore<'a> {
    /// Plan for the budgets in `cfg`, take the memory on device `dev` (made current) and load the fixed and the
    /// page-locked experts. `request`: the most experts of one layer in one launch. `split`: `slots` instead of `prepare`.
    pub fn load(files: &'a [GgufFile], dev: i32, n_layer: usize, n_expert: usize, request: usize, cfg: &TierCfg, split: bool) -> R<Self> {
        let src = (0..n_layer).map(|l| Source::open(files, l, n_expert, split)).collect::<R<Vec<_>>>()?;
        let plan = Plan::new(&src.iter().map(Source::blob).collect::<Vec<_>>(), n_expert, request, cfg)?;
        cu::set_device(dev).map_err(e)?;
        let _tag = cu::mem::scope(cu::mem::Tag::WExperts);
        let pool = plan.classes.iter().map(|c| DeviceBuffer::new(c.slots() * c.blob)).collect::<Result<Vec<_>, _>>().map_err(|x| format!("{:.2} GiB of expert slots: {x}", plan.vram() as f64 / (1u64 << 30) as f64))?;
        let mut st = ExpertStore {
            dev,
            ram: vec![],
            ram_at: vec![None; n_layer * n_expert],
            ring: vec![],
            ring_next: 0,
            copy: cu::stream_new().map_err(e)?,
            reached: cu::Event::new().map_err(e)?,
            copied: cu::Event::new().map_err(e)?,
            mapped_misses: 0,
            before: cu::Event::new().map_err(e)?,
            ahead_done: cu::Event::new().map_err(e)?,
            ahead_pending: false,
            ahead: (0, 0),
            pool,
            src,
            res: Residency::new(plan),
        };
        st.load_ram(n_expert)?;
        let fixed: Vec<(usize, usize, Key)> = st.res.plan().classes.iter().enumerate().flat_map(|(c, cl)| cl.fixed.iter().enumerate().map(move |(i, &k)| (c, i, k))).collect();
        if st.res.plan().mapped > 0 || !fixed.is_empty() {
            let big = st.src.iter().map(Source::blob).max().unwrap_or(0);
            for _ in 0..RING {
                st.ring.push((PinnedHost::new(big).map_err(e)?, cu::Event::new().map_err(e)?));
            }
        }
        st.load_fixed(&fixed)?;
        if st.res.plan().mapped == 0 {
            st.ring.clear();
        }
        Ok(st)
    }

    fn load_ram(&mut self, n_expert: usize) -> R<()> {
        let keys = self.res.plan().pinned.clone();
        let mut i = 0;
        while i < keys.len() {
            let (first, mut len) = (i, 0);
            let mut blobs = vec![];
            while i < keys.len() && (len == 0 || len + self.src[keys[i].0 as usize].blob() <= CHUNK) {
                let k = keys[i];
                self.ram_at[k.0 as usize * n_expert + k.1 as usize] = Some((self.ram.len() as u32, len));
                blobs.push(self.src[k.0 as usize].blob());
                len += blobs[i - first];
                i += 1;
            }
            let mut chunk = PinnedHost::<u8>::new(len).map_err(|x| format!("page-locking {} MiB of experts (--expert-ram): {x}", len >> 20))?;
            let mut rest = chunk.as_mut_slice();
            let mut jobs = vec![];
            for (n, k) in blobs.iter().zip(&keys[first..i]) {
                let (a, b) = rest.split_at_mut(*n);
                jobs.push((a, *k));
                rest = b;
            }
            let (src, per) = (&self.src, jobs.len().div_ceil(LOAD_THREADS));
            std::thread::scope(|s| {
                for part in jobs.chunks_mut(per) {
                    s.spawn(move || part.iter_mut().for_each(|(out, k)| src[k.0 as usize].read(k.1 as usize, out)));
                }
            });
            self.ram.push(chunk);
        }
        Ok(())
    }

    fn load_fixed(&mut self, fixed: &[(usize, usize, Key)]) -> R<()> {
        for batch in fixed.chunks(RING) {
            for (_, ev) in &self.ring {
                ev.synchronize().map_err(e)?;
            }
            let src = &self.src;
            std::thread::scope(|s| {
                for ((buf, _), &(_, _, k)) in self.ring.iter_mut().zip(batch) {
                    let out = buf.as_mut_slice();
                    s.spawn(move || {
                        let m = &src[k.0 as usize];
                        m.read(k.1 as usize, &mut out[..m.blob()]);
                    });
                }
            });
            for ((buf, ev), &(class, slot, k)) in self.ring.iter().zip(batch) {
                let n = self.src[k.0 as usize].blob();
                cu::copy_h2d_on(self.copy, &mut self.pool[class].slice_mut(slot * n, n), buf, 0, n).map_err(e)?;
                ev.record_on(self.copy).map_err(e)?;
            }
        }
        for (_, ev) in &self.ring {
            ev.synchronize().map_err(e)?;
        }
        Ok(())
    }

    /// Enqueue the copy of expert `x` of `layer` into its slot.
    fn copy_in(&mut self, layer: usize, x: usize, to: Loc) -> R<()> {
        let n = self.src[layer].blob();
        let mut dst = self.pool[to.class].slice_mut(to.slot * n, n);
        if let Some((chunk, off)) = self.ram_at[layer * self.res.plan().n_expert + x] {
            return cu::copy_h2d_on(self.copy, &mut dst, &self.ram[chunk as usize], off, n).map_err(e);
        }
        let i = self.ring_next;
        let (buf, ev) = &mut self.ring[i];
        ev.synchronize().map_err(e)?; // the buffer's previous copy must have left
        self.src[layer].read(x, &mut buf.as_mut_slice()[..n]);
        cu::copy_h2d_on(self.copy, &mut dst, buf, 0, n).map_err(e)?;
        ev.record_on(self.copy).map_err(e)?;
        self.ring_next = (i + 1) % self.ring.len();
        self.mapped_misses += 1;
        Ok(())
    }

    fn fetch(&mut self, layer: usize, ids: &[i32], locs: &[Loc]) -> R<()> {
        self.reached.record().map_err(e)?;
        self.reached.wait_on(self.copy).map_err(e)?;
        for (&x, &l) in ids.iter().zip(locs).filter(|(_, l)| l.miss) {
            self.copy_in(layer, x as usize, l)?;
        }
        self.copied.record_on(self.copy).map_err(e)?;
        self.copied.wait().map_err(e)
    }

    /// The addresses of experts `ids` of `layer` for kernels launched next on the current (compute) stream. They stay
    /// valid until the next `prepare`; launches already enqueued by then keep theirs.
    pub fn prepare(&mut self, layer: usize, ids: &[i32]) -> R<Parts<'_>> {
        assert!(!self.src[layer].split);
        let locs = self.locate(layer, ids)?;
        let s = &self.src[layer];
        let (blob, pool) = (s.blob(), &self.pool);
        let at = |skip: usize| locs.iter().map(|l| ExpertPart { buf: &pool[l.class], off: l.slot * blob + skip }).collect::<Vec<_>>();
        Ok(Parts { ty: s.ty, gate: at(0), up: at(s.bytes[0]), down: at(s.bytes[0] + s.bytes[1]) })
    }
    /// `prepare` for a store loaded with `split`: the slots of experts `ids`, in that order, or with `by_id` as a table over
    /// all experts of the layer. Valid as long as `prepare`'s addresses.
    pub fn slots(&mut self, layer: usize, ids: &[i32], by_id: bool) -> R<cu::SlotView<'_>> {
        assert!(self.src[layer].split);
        let locs = self.locate(layer, ids)?;
        let slot = if by_id {
            let mut t = vec![0; self.res.plan().n_expert];
            ids.iter().zip(&locs).for_each(|(&x, l)| t[x as usize] = l.slot as u32);
            t
        } else {
            locs.iter().map(|l| l.slot as u32).collect()
        };
        Ok(cu::SlotView { pool: &self.pool[self.res.plan().class_of[layer]], blob: self.src[layer].blob(), slot })
    }
    /// P016: mark the point on the compute stream that the copies of the next `look_ahead` wait for. Call it before the
    /// running layer's expert kernels are launched, or the copies would wait for those kernels too.
    pub fn mark(&mut self) -> R<()> {
        self.before.record().map_err(e)
    }
    /// P016: start copying the page-locked experts of `layer` that have no slot, beside the kernels launched since
    /// `mark`. They go into slots the running request does not use. The next `slots` / `prepare` waits for them.
    pub fn look_ahead(&mut self, layer: usize) -> R<()> {
        if layer >= self.src.len() {
            return Ok(());
        }
        let ne = self.res.plan().n_expert;
        // experts read through the mapping need the host for every copy: they stay with the request
        let ids: Vec<i32> = (0..ne).filter(|&x| self.ram_at[layer * ne + x].is_some()).map(|x| x as i32).collect();
        let take = self.res.request_ahead(layer, &ids);
        if take.is_empty() {
            return Ok(());
        }
        let r = (|| -> R<()> {
            self.before.wait_on(self.copy).map_err(e)?;
            for &(x, l) in &take {
                self.copy_in(layer, x as usize, l)?;
            }
            self.ahead_done.record_on(self.copy).map_err(e)
        })();
        if let Err(x) = r {
            take.iter().for_each(|&(x, _)| self.res.forget(layer, x));
            return Err(format!("layer {layer}: expert look-ahead: {x}"));
        }
        self.ahead_pending = true;
        self.ahead.0 += take.len() as u64;
        self.ahead.1 += (take.len() * self.src[layer].blob()) as u64;
        Ok(())
    }
    /// (experts, bytes) copied by look-aheads so far
    pub fn ahead_stats(&self) -> (u64, u64) {
        self.ahead
    }
    /// A slot for every expert of `ids`, the copies of the missing ones enqueued.
    fn locate(&mut self, layer: usize, ids: &[i32]) -> R<Vec<Loc>> {
        if self.ahead_pending {
            self.ahead_done.wait().map_err(e)?;
            self.ahead_pending = false;
        }
        let locs = self.res.request(layer, ids)?;
        if locs.iter().any(|l| l.miss) {
            if let Err(x) = self.fetch(layer, ids, &locs) {
                // whatever did arrive is copied again: no slot may claim bytes it does not hold
                for (&x, _) in ids.iter().zip(&locs).filter(|(_, l)| l.miss) {
                    self.res.forget(layer, x);
                }
                return Err(format!("layer {layer}: expert upload: {x}"));
            }
        }
        Ok(locs)
    }

    pub fn vram(&self) -> usize {
        self.pool.iter().map(|p| p.len()).sum()
    }
    pub fn describe(&self) -> String {
        self.res.plan().describe()
    }
    /// (counters, misses that went through the file mapping)
    pub fn stats(&self) -> (Stats, u64) {
        (self.res.stats, self.mapped_misses)
    }
}
impl Drop for ExpertStore<'_> {
    fn drop(&mut self) {
        // copies in flight read the page-locked buffers
        if cu::set_device(self.dev).is_ok() {
            let _ = self.copied.synchronize();
            let _ = self.ahead_done.synchronize();
            let _ = self.ring.iter().try_for_each(|(_, ev)| ev.synchronize());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GGUF of `layers` x 16 tiny experts (random bytes; types differ per layer), and its path.
    fn tiny_model(layers: usize) -> std::path::PathBuf {
        let types = [(12u32, 144usize), (13, 176), (14, 210)];
        let (mut dir, mut data) = (vec![], vec![]);
        let mut s = 42u64;
        for l in 0..layers {
            // rows of one 256-block: gate / up 8 rows, down 24 rows per expert
            for (n, rows, t) in [("gate", 8usize, l % 2), ("up", 8, l % 2), ("down", 24, 1 + l % 3 / 2)] {
                let (ty, bb) = types[t];
                let name = format!("blk.{l}.ffn_{n}_exps.weight");
                dir.extend((name.len() as u64).to_le_bytes());
                dir.extend(name.as_bytes());
                dir.extend(3u32.to_le_bytes());
                for d in [256u64, rows as u64, 16] {
                    dir.extend(d.to_le_bytes());
                }
                dir.extend(ty.to_le_bytes());
                dir.extend((data.len() as u64).to_le_bytes());
                for _ in 0..rows * 16 * bb {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    data.push((s >> 56) as u8);
                }
                data.resize(data.len().next_multiple_of(32), 0);
            }
        }
        let mut f = b"GGUF".to_vec();
        f.extend(3u32.to_le_bytes());
        f.extend((3 * layers as u64).to_le_bytes());
        f.extend(0u64.to_le_bytes());
        f.extend(dir);
        f.resize(f.len().next_multiple_of(32), 0);
        f.extend(data);
        let p = std::env::temp_dir().join(format!("wm-stream-test-{}.gguf", std::process::id()));
        std::fs::write(&p, f).unwrap();
        p
    }

    /// P007: whatever the budgets, the addresses `prepare` returns hold the requested experts' file bytes.
    #[test]
    fn slots_hold_the_requested_experts() {
        let Some(dev) = cu::gpu_tests_enabled() else { return };
        let (layers, ne) = (6usize, 16usize);
        let path = tiny_model(layers);
        let files = [GgufFile::open(&path).unwrap()];
        std::fs::remove_file(&path).unwrap(); // the mapping stays
        let blob: Vec<usize> = (0..layers).map(|l| Source::open(&files, l, ne, false).unwrap().blob()).collect();
        let total: usize = blob.iter().sum::<usize>() * ne;
        let hot: Vec<Key> = (0..40).map(|i| ((i * 5 % layers) as u16, (i * 7 % ne) as u16)).collect();
        let mut s = 7u64;
        for (what, vram, ram, hot) in [
            ("mapping only", total / 3, 0, vec![]),
            ("all page-locked", total / 3, total, vec![]),
            ("mixed, hot experts fixed", total / 2, total / 4, hot),
            ("everything fits", total, 0, vec![]),
        ] {
            let cfg = TierCfg { vram, ram, hot, fixed_share: 0.5 };
            let mut st = ExpertStore::load(&files, dev, layers, ne, 4, &cfg, false).unwrap();
            for step in 0..300 {
                let l = step % layers;
                let ids: Vec<i32> = (0..4)
                    .map(|_| {
                        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (s >> 40) as i32 % ne as i32
                    })
                    .collect();
                let want: Vec<[Vec<u8>; 3]> = {
                    let m = &st.src[l];
                    ids.iter().map(|&x| [0, 1, 2].map(|i| m.data[i][x as usize * m.bytes[i]..(x as usize + 1) * m.bytes[i]].to_vec())).collect()
                };
                let p = st.prepare(l, &ids).unwrap();
                let back = |q: &ExpertPart, n: usize| {
                    // through the compute stream, as a kernel would read it
                    let mut d = DeviceBuffer::<u8>::new(n).unwrap();
                    cu::copy_d2d_async(&mut d, &q.buf.slice(q.off, n)).unwrap();
                    cu::stream_synchronize().unwrap();
                    d.to_vec().unwrap()
                };
                for (j, w) in want.iter().enumerate() {
                    for (q, w) in [&p.gate[j], &p.up[j], &p.down[j]].into_iter().zip(w) {
                        assert!(back(q, w.len()) == *w, "{what}, step {step}: layer {l} expert {} has wrong bytes", ids[j]);
                    }
                }
            }
            let (c, mapped) = st.stats();
            assert_eq!(c.uses(), 1200);
            assert_eq!(mapped == 0, ram >= total || vram >= total, "{what}: {mapped} misses through the mapping");
            assert_eq!(c.misses == 0, vram >= total, "{what}: {} misses", c.misses);
        }
    }
}
