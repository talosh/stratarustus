//! C1 memory inventory: live bytes of every `DeviceBuffer` (per device) and `PinnedHost` allocation, by category.
//! The category is the calling thread's current tag (`scope`), captured at allocation; views are not counted.
//! `report` prints the table with CUDA's own used bytes, so the untracked part (context, kernel-owned scratch,
//! graphs, allocator rounding) shows as the difference.
use std::cell::Cell;
use std::sync::atomic::{AtomicIsize, Ordering};

pub const VIEW: u16 = u16::MAX;
const NDEV: usize = 8;
const HOST: usize = NDEV; // row of the pinned-host counters

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Tag {
    Other = 0,
    WDense,
    WExperts,
    WShared,
    WRouter,
    WQsa,
    WPle,
    WHead,
    WHc,
    MtpWeights,
    KvMain,
    KvStage,
    KvPool,
    QsaComp,
    QsaRaw,
    QsaScratch,
    Gdn,
    GdnBank,
    PleState,
    ScratchDecode,
    ScratchWin,
    ScratchPrefill,
    Xchg,
    MtpState,
}
pub const NTAG: usize = 24;
const NAMES: [&str; NTAG] = [
    "other", "w.dense", "w.experts", "w.shared", "w.router", "w.qsa", "w.ple", "w.head", "w.hc", "mtp.weights", "kv.main", "kv.stage", "kv.pool",
    "qsa.comp", "qsa.raw", "qsa.scratch", "gdn.state", "gdn.bank", "ple.state", "scr.decode", "scr.window", "scr.prefill", "xchg", "mtp.state",
];

#[allow(clippy::declare_interior_mutable_const)]
const Z: AtomicIsize = AtomicIsize::new(0);
#[allow(clippy::declare_interior_mutable_const)]
const ROW: [AtomicIsize; NTAG] = [Z; NTAG];
static LIVE: [[AtomicIsize; NTAG]; NDEV + 1] = [ROW; NDEV + 1];
static PEAK: [[AtomicIsize; NTAG]; NDEV + 1] = [ROW; NDEV + 1];

thread_local! {
    static CUR: Cell<Tag> = const { Cell::new(Tag::Other) };
}

/// Allocations of this thread are counted under `t` until the guard drops (nesting restores the outer tag).
pub struct Scope(Tag);
pub fn scope(t: Tag) -> Scope {
    Scope(CUR.with(|c| c.replace(t)))
}
impl Drop for Scope {
    fn drop(&mut self) {
        CUR.with(|c| c.set(self.0));
    }
}

fn add(row: usize, tag: usize, bytes: usize) {
    let v = LIVE[row][tag].fetch_add(bytes as isize, Ordering::Relaxed) + bytes as isize;
    PEAK[row][tag].fetch_max(v, Ordering::Relaxed);
}
pub(crate) fn add_dev(bytes: usize) -> u16 {
    let mut d = 0;
    unsafe { super::sys::cudaGetDevice(&mut d) };
    let d = (d.max(0) as usize).min(NDEV - 1);
    let t = CUR.with(|c| c.get()) as usize;
    add(d, t, bytes);
    ((d as u16) << 8) | t as u16
}
pub const ARENA_BIT: u16 = 0x80;
pub(crate) fn sub_dev(acct: u16, bytes: usize) {
    if acct != VIEW {
        LIVE[(acct >> 8) as usize][(acct & 0x7f) as usize].fetch_sub(bytes as isize, Ordering::Relaxed);
    }
}
pub(crate) fn add_host(bytes: usize) -> u16 {
    let t = CUR.with(|c| c.get()) as usize;
    add(HOST, t, bytes);
    ((HOST as u16) << 8) | t as u16
}
pub(crate) fn sub_host(acct: u16, bytes: usize) {
    sub_dev(acct, bytes)
}

/// Live bytes of tag `t` on device `d` (`None`: pinned host).
pub fn live(d: Option<usize>, t: Tag) -> usize {
    LIVE[d.unwrap_or(HOST)][t as usize].load(Ordering::Relaxed).max(0) as usize
}
pub fn live_total(d: Option<usize>) -> usize {
    (0..NTAG).map(|t| LIVE[d.unwrap_or(HOST)][t].load(Ordering::Relaxed).max(0) as usize).sum()
}

fn rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()))
        .map_or(0.0, |kb| kb / 1024.0)
}

/// The inventory table for devices `devs` at `label` (stderr), when `WM_MEM_LOG` is 1 or 2 (2: with peaks).
pub fn report(label: &str, devs: &[i32]) {
    let lvl = std::env::var("WM_MEM_LOG").unwrap_or_default();
    if lvl != "1" && lvl != "2" {
        return;
    }
    let mib = |b: isize| b as f64 / 1048576.0;
    let mut cur = 0;
    unsafe { super::sys::cudaGetDevice(&mut cur) };
    let mut used = vec![];
    for &d in devs {
        let _ = super::set_device(d);
        let (f, t) = super::mem_info();
        used.push((t - f) as isize);
    }
    let _ = super::set_device(cur);
    let mut s = format!("[mem] == {label} ==\n[mem] {:<12}", "category");
    for &d in devs {
        s += &format!(" {:>9}", format!("gpu{d}"));
    }
    s += &format!(" {:>9}\n", "pinned");
    for t in 0..NTAG {
        let row: Vec<isize> = devs.iter().map(|&d| LIVE[d as usize][t].load(Ordering::Relaxed)).chain([LIVE[HOST][t].load(Ordering::Relaxed)]).collect();
        let peak: Vec<isize> = devs.iter().map(|&d| PEAK[d as usize][t].load(Ordering::Relaxed)).chain([PEAK[HOST][t].load(Ordering::Relaxed)]).collect();
        if row.iter().chain(peak.iter()).all(|&v| v == 0) {
            continue;
        }
        s += &format!("[mem] {:<12}", NAMES[t]);
        for (i, v) in row.iter().enumerate() {
            if lvl == "2" {
                s += &format!(" {:>9}", format!("{:.0}/{:.0}", mib(*v), mib(peak[i])));
            } else {
                s += &format!(" {:>9.1}", mib(*v));
            }
        }
        s += "\n";
    }
    let tracked: Vec<isize> = devs.iter().map(|&d| (0..NTAG).map(|t| LIVE[d as usize][t].load(Ordering::Relaxed)).sum()).collect();
    s += &format!("[mem] {:<12}", "tracked");
    for v in &tracked {
        s += &format!(" {:>9.1}", mib(*v));
    }
    s += &format!(" {:>9.1}\n[mem] {:<12}", mib(live_total(None) as isize), "arena rsv");
    for &d in devs {
        s += &format!(" {:>9.1}", mib(arena_reserved(d as usize) as isize));
    }
    s += &format!("\n[mem] {:<12}", "cuda used");
    for v in &used {
        s += &format!(" {:>9.1}", mib(*v));
    }
    s += &format!("   rss {:.0} MiB\n[mem] {:<12}", rss_mib(), "untracked");
    for (u, t) in used.iter().zip(&tracked) {
        s += &format!(" {:>9.1}", mib(u - t));
    }
    eprintln!("{s}");
}

// ---- V2: weight arena. cudaMalloc rounds every allocation above 1 MiB up to a multiple of 2 MiB (measured on the
// P5000: 100 x (2 MiB + 4 KiB) take 400 MiB), and the model makes hundreds of them per card. While an `arena()` guard is
// live on this thread, `DeviceBuffer`s are carved first-fit (512-byte aligned) from shared chunks of at least
// `CHUNK` bytes; a chunk is freed when its last buffer drops. `WM_ARENA=0` disables.
use std::sync::Mutex;
const CHUNK: usize = 64 << 20;
const ALIGN: usize = 512;
struct Chunk {
    dev: i32,
    base: usize,
    size: usize,
    used: usize,
    live: usize,
    /// V8: a virtual range (`size` = reserved) with physical memory mapped on demand: `mapped` bytes in `handles`
    vmm: Option<(usize, Vec<(u64, usize)>)>,
}

// ---- V8: VMM arena region. One reserved virtual range per device; physical memory is created and mapped in
// granularity steps (2 MiB on the P5000) as the bump pointer advances, so the rounding waste of all weights on a card
// is under one granule (the chunked arena lost 30-94 MiB per card to chunk tails). `WM_ARENA_VMM=0` reverts.
mod vmm {
    use std::os::raw::{c_int, c_void};
    #[repr(C)]
    pub struct Loc {
        pub ty: u32,
        pub id: c_int,
    }
    #[repr(C)]
    pub struct Prop {
        pub ty: u32,
        pub handle_types: u32,
        pub loc: Loc,
        pub win32: *mut c_void,
        pub flags: [u8; 8],
    }
    #[repr(C)]
    pub struct Access {
        pub loc: Loc,
        pub flags: u32,
    }
    #[link(name = "cuda")]
    extern "C" {
        pub fn cuMemAddressReserve(p: *mut u64, size: usize, align: usize, addr: u64, flags: u64) -> c_int;
        pub fn cuMemAddressFree(p: u64, size: usize) -> c_int;
        pub fn cuMemCreate(h: *mut u64, size: usize, prop: *const Prop, flags: u64) -> c_int;
        pub fn cuMemRelease(h: u64) -> c_int;
        pub fn cuMemMap(p: u64, size: usize, off: usize, h: u64, flags: u64) -> c_int;
        pub fn cuMemUnmap(p: u64, size: usize) -> c_int;
        pub fn cuMemSetAccess(p: u64, size: usize, desc: *const Access, n: usize) -> c_int;
        pub fn cuMemGetAllocationGranularity(g: *mut usize, prop: *const Prop, opt: c_int) -> c_int;
    }
    pub fn prop(d: i32) -> Prop {
        // CU_MEM_ALLOCATION_TYPE_PINNED = 1, CU_MEM_LOCATION_TYPE_DEVICE = 1
        Prop { ty: 1, handle_types: 0, loc: Loc { ty: 1, id: d }, win32: std::ptr::null_mut(), flags: [0; 8] }
    }
    /// Map `n` more bytes (a multiple of the granularity) at `at`; the handle on success.
    pub fn grow(d: i32, at: u64, n: usize) -> Option<u64> {
        let pr = prop(d);
        let mut h = 0u64;
        unsafe {
            if cuMemCreate(&mut h, n, &pr, 0) != 0 {
                return None;
            }
            if cuMemMap(at, n, 0, h, 0) != 0 {
                cuMemRelease(h);
                return None;
            }
            // CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3. T108: `cudaDeviceEnablePeerAccess` does not cover mapped regions, so with the drafter's direct
            // hand-overs the other card gets its access here
            let other = if std::env::var("WM_MTP_PEER").as_deref() == Ok("1") { crate::peer_of(d) } else { None };
            let acc = [Access { loc: Loc { ty: 1, id: d }, flags: 3 }, Access { loc: Loc { ty: 1, id: other.unwrap_or(d) }, flags: 3 }];
            if cuMemSetAccess(at, n, acc.as_ptr(), 1 + usize::from(other.is_some())) != 0 {
                cuMemUnmap(at, n);
                cuMemRelease(h);
                return None;
            }
        }
        Some(h)
    }
    pub fn granularity(d: i32) -> Option<usize> {
        let pr = prop(d);
        let mut g = 0usize;
        (unsafe { cuMemGetAllocationGranularity(&mut g, &pr, 0) } == 0 && g > 0).then_some(g)
    }
}
/// V8: reserved virtual bytes per device region (more than any card's memory)
const VMM_RESERVE: usize = 32 << 30;
fn vmm_alloc(ch: &mut Vec<Chunk>, d: i32, need: usize) -> Option<Option<*mut std::ffi::c_void>> {
    if std::env::var("WM_ARENA_VMM").as_deref() == Ok("0") {
        return None;
    }
    let i = match ch.iter().position(|c| c.dev == d && c.vmm.is_some()) {
        Some(i) => i,
        None => {
            let g = vmm::granularity(d)?;
            let mut base = 0u64;
            if unsafe { vmm::cuMemAddressReserve(&mut base, VMM_RESERVE, g, 0, 0) } != 0 {
                return None;
            }
            ch.push(Chunk { dev: d, base: base as usize, size: VMM_RESERVE, used: 0, live: 0, vmm: Some((0, vec![])) });
            ch.len() - 1
        }
    };
    let c = &mut ch[i];
    if c.used + need > c.size {
        return Some(None);
    }
    let (mapped, hs) = c.vmm.as_mut().unwrap();
    if c.used + need > *mapped {
        let g = vmm::granularity(d)?;
        let n = (c.used + need - *mapped).div_ceil(g) * g;
        let Some(h) = vmm::grow(d, (c.base + *mapped) as u64, n) else { return Some(None) };
        hs.push((h, n));
        *mapped += n;
        ARENA_RES[d.clamp(0, NDEV as i32 - 1) as usize].fetch_add(n as isize, Ordering::Relaxed);
    }
    let p = c.base + c.used;
    c.used += need;
    c.live += 1;
    Some(Some(p as *mut _))
}
static CHUNKS: Mutex<Vec<Chunk>> = Mutex::new(Vec::new());
thread_local! {
    static ARENA: Cell<bool> = const { Cell::new(false) };
}
pub struct ArenaScope(bool);
pub fn arena() -> ArenaScope {
    let on = std::env::var("WM_ARENA").as_deref() != Ok("0");
    ArenaScope(ARENA.with(|a| a.replace(on)))
}
impl Drop for ArenaScope {
    fn drop(&mut self) {
        ARENA.with(|a| a.set(self.0));
    }
}
pub(crate) fn arena_on() -> bool {
    ARENA.with(|a| a.get())
}
/// A sub-allocation of `bytes` on the current device (None: allocation failed).
pub(crate) fn arena_alloc(bytes: usize) -> Option<*mut std::ffi::c_void> {
    let mut d = 0;
    unsafe { super::sys::cudaGetDevice(&mut d) };
    let need = bytes.div_ceil(ALIGN) * ALIGN;
    let mut ch = CHUNKS.lock().unwrap();
    if let Some(r) = vmm_alloc(&mut ch, d, need) {
        return r;
    }
    if let Some(c) = ch.iter_mut().find(|c| c.dev == d && c.vmm.is_none() && c.size - c.used >= need) {
        let p = c.base + c.used;
        c.used += need;
        c.live += 1;
        return Some(p as *mut _);
    }
    // V7: chunk size `WM_ARENA_CHUNK` MiB (default 64)
    let chunk = std::env::var("WM_ARENA_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).map_or(CHUNK, |m| m << 20);
    let mut size = need.max(chunk).div_ceil(2 << 20) * (2 << 20);
    let mut p = std::ptr::null_mut();
    if unsafe { super::sys::cudaMalloc(&mut p, size) } != 0 {
        // near the end of the card: a chunk of just this buffer
        // clear the error, or the next kernel launch's cudaGetLastError reports it
        extern "C" {
            fn cudaGetLastError() -> std::os::raw::c_int;
        }
        unsafe { cudaGetLastError() };
        size = need.div_ceil(2 << 20) * (2 << 20);
        if unsafe { super::sys::cudaMalloc(&mut p, size) } != 0 {
            return None;
        }
    }
    ch.push(Chunk { dev: d, base: p as usize, size, used: need, live: 1, vmm: None });
    ARENA_RES[d.clamp(0, NDEV as i32 - 1) as usize].fetch_add(size as isize, Ordering::Relaxed);
    Some(p)
}
/// Release one buffer at `p`; frees its chunk when it was the last one.
pub(crate) fn arena_free(p: *mut std::ffi::c_void) {
    let mut ch = CHUNKS.lock().unwrap();
    let a = p as usize;
    if let Some(i) = ch.iter().position(|c| a >= c.base && a < c.base + c.size) {
        ch[i].live -= 1;
        if ch[i].live == 0 {
            let c = ch.swap_remove(i);
            if let Some((mapped, hs)) = c.vmm {
                // V8: the whole region goes when its last buffer drops (weights live until the engine drops)
                unsafe {
                    super::sys::cudaDeviceSynchronize();
                    vmm::cuMemUnmap(c.base as u64, mapped);
                    for (h, _) in hs {
                        vmm::cuMemRelease(h);
                    }
                    vmm::cuMemAddressFree(c.base as u64, c.size);
                }
                ARENA_RES[c.dev.clamp(0, NDEV as i32 - 1) as usize].fetch_sub(mapped as isize, Ordering::Relaxed);
                return;
            }
            ARENA_RES[c.dev.clamp(0, NDEV as i32 - 1) as usize].fetch_sub(c.size as isize, Ordering::Relaxed);
            unsafe { super::sys::cudaFree(c.base as *mut _) };
        }
    }
}
#[allow(clippy::declare_interior_mutable_const)]
static ARENA_RES: [AtomicIsize; NDEV] = [Z; NDEV];
/// Bytes reserved by arena chunks on device `d` (the tracked tags count what the buffers use).
pub fn arena_reserved(d: usize) -> usize {
    ARENA_RES[d].load(Ordering::Relaxed).max(0) as usize
}
