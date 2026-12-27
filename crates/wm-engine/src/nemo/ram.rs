//! RAM for the packed experts, chosen by the clock (NM111). When a machine's memory modules are not spread evenly over its channels, some addresses are served by few of them. Here (two
//! sockets, 2 and 4 modules) all threads together read a third slower from a third of the RAM, and the CPU's part of a window, the CPU's part of a prompt and the copies to the cards with
//! them. A program can not ask for addresses, but the clock tells it what it got, down to units of 128 KB: so it takes all that is free, gives the kernel back what is fast, and writes the
//! slow units of the experts anew, which then land there. That is also for a file from an earlier run: between runs the kernel swaps parts of it or moves them (compaction carries pages
//! to the upper end of memory). Where they fall 75 to 80 % lie well, and the rest costs 1 to 2 %; after a swap it was 54 %, and replies took 10 % longer.
//! Only on demand (`WM_NEMO_PLACE=1`): it wants nearly all free memory for half a minute, which a machine with other work may not have to give.
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::{fs::File, time::Instant};

type R<T> = Result<T, String>;
/// What is timed and moved as a whole. Smaller ones are not told apart: at 64 KB one in sixteen is taken for the other kind; of larger ones more are mixtures, as pages have 4 KB.
pub const UNIT: usize = 128 << 10;
/// Bytes that stay free for others at any time.
const LEAVE: usize = 4 << 30;
/// So much slower than the fast ones is slow (here: 6.8 to 7.4 us against 8.2 to 8.8).
const SLOW: f32 = 1.12;
/// Units moved at a time: more than all caches hold, so that the clock sees the memory.
const BATCH: usize = 2048;
/// Units taken at a time while looking for fast ones.
const LOOK: usize = 8192;
/// What may go to swap meanwhile, in pages: a kernel that is asked for memory swaps a little even when there is a file cache to take it from.
const SWAP: usize = 1 << 16;

extern "C" {
    fn mmap(at: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(p: *mut u8, len: usize) -> i32;
    fn madvise(p: *mut u8, len: usize, advice: i32) -> i32;
    fn flock(fd: i32, op: i32) -> i32;
    fn sched_setaffinity(pid: i32, bytes: usize, set: *const u64) -> i32;
}
/// Microseconds in which `t` threads together read each of these units, the least of `rounds`. Makes sense only for much more than the caches hold.
///
/// # Safety
/// `UNIT` readable bytes at each address (a multiple of 64), which nobody writes meanwhile.
pub unsafe fn times(at: &[usize], t: usize, rounds: usize) -> Vec<f32> {
    use std::arch::x86_64::*;
    let n = at.len();
    let mut us = vec![f32::MAX; n];
    let (go, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
    // the threads take turns with 1 KB
    let part = |k: usize, i: usize| {
        let p = at[k] as *const u8;
        // SAFETY: SSE2; every line is one of the unit
        unsafe {
            let mut a = _mm_setzero_si128();
            for b in (i * 1024..UNIT).step_by(t * 1024) {
                for o in (b..b + 1024).step_by(64) {
                    a = _mm_xor_si128(a, _mm_load_si128(p.add(o).cast()));
                }
            }
            std::hint::black_box(a);
        }
    };
    let (part, go, done) = (&part, &go, &done);
    std::thread::scope(|s| {
        for i in 1..t {
            s.spawn(move || {
                for r in 0..n * rounds {
                    while go.load(Acquire) <= r {
                        std::hint::spin_loop();
                    }
                    part(r % n, i);
                    done.fetch_add(1, AcqRel);
                }
            });
        }
        for r in 0..n * rounds {
            let from = Instant::now();
            go.store(r + 1, Release);
            part(r % n, 0);
            while done.load(Acquire) < (r + 1) * (t - 1) {
                std::hint::spin_loop();
            }
            us[r % n] = us[r % n].min(from.elapsed().as_secs_f32() * 1e6);
        }
    });
    us
}
/// What the fast ones among these units take.
pub fn fast(us: &[f32]) -> f32 {
    let mut v = us.to_vec();
    v.sort_by(f32::total_cmp);
    v.get(v.len() / 10).copied().unwrap_or(f32::MAX)
}
pub fn mean(us: &[f32]) -> f32 {
    us.iter().sum::<f32>() / us.len().max(1) as f32
}
fn number(file: &str, name: &str) -> usize {
    let m = std::fs::read_to_string(file).unwrap_or_default();
    m.lines().find_map(|l| l.strip_prefix(name)).and_then(|l| l.split_whitespace().next()?.parse().ok()).unwrap_or(0)
}
/// Bytes to be had without swapping, free ones and the file cache's, and within the limits of the process's control groups: beyond those it would be killed.
fn free() -> usize {
    // not `MemAvailable`: the caches count there, and once they had to go the kernel swapped and moved pages while they were timed, and more lay badly in the end
    let all = number("/proc/meminfo", "MemFree:") << 10;
    let own = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let own = own.lines().find_map(|l| l.strip_prefix("0::/")).unwrap_or("");
    std::path::Path::new("/sys/fs/cgroup").join(own).ancestors().take_while(|a| a.starts_with("/sys/fs/cgroup")).fold(all, |least, a| {
        // no number: "max", or none is kept
        let read = |f: &str| std::fs::read_to_string(a.join(f)).ok()?.trim().parse::<usize>().ok();
        let used = read("memory.current").unwrap_or(0);
        ["memory.max", "memory.high"].into_iter().filter_map(read).fold(least, |l, m| l.min(m.saturating_sub(used)))
    })
}
/// Pages written to swap so far.
fn swapped() -> usize {
    number("/proc/vmstat", "pswpout ")
}
/// `f(i)` for each `i` below `n`, thread `i % t` on a processor of its own: the kernel keeps lists of free pages for each, so whoever gave pages back gets them first.
fn par(n: usize, t: usize, f: impl Fn(usize) + Sync) {
    std::thread::scope(|s| {
        for i in 0..t {
            let f = &f;
            s.spawn(move || {
                let mut set = [0u64; 16];
                set[i / 64 % 16] = 1 << (i % 64);
                // SAFETY: only this thread's; if it is refused the thread runs anywhere
                unsafe { sched_setaffinity(0, 128, set.as_ptr()) };
                (i..n).step_by(t).for_each(f);
            });
        }
    });
}
/// Memory taken so that nobody else gets it, in units.
struct Held {
    map: *mut u8,
    len: usize,
    n: usize,
}
impl Drop for Held {
    fn drop(&mut self) {
        // SAFETY: mapped by `new`, nobody else knows it
        unsafe { munmap(self.map, self.len) };
    }
}
impl Held {
    /// Room for `most` units, none taken yet. In small pages: in search of huge ones the kernel moves other pages about.
    fn new(most: usize) -> R<Held> {
        let len = (most * UNIT).max(UNIT);
        // SAFETY: a new mapping, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE
        let map = unsafe { mmap(std::ptr::null_mut(), len, 3, 0x4022, -1, 0) };
        if map as isize == -1 {
            return Err(format!("no addresses: {}", std::io::Error::last_os_error()));
        }
        // SAFETY: the mapping; MADV_NOHUGEPAGE
        unsafe { madvise(map, len, 15) };
        Ok(Held { map, len, n: 0 })
    }
    /// The addresses of `n` more units (fewer if there is no room left), with nothing behind them yet.
    fn room(&mut self, n: usize) -> Vec<usize> {
        let n = n.min(self.len / UNIT - self.n);
        self.n += n;
        (self.n - n..self.n).map(|k| self.map as usize + k * UNIT).collect()
    }
    /// The same with memory.
    fn take(&mut self, n: usize, t: usize) -> Vec<usize> {
        let v = self.room(n);
        // SAFETY: inside the mapping, every unit by one thread
        par(v.len(), t, |i| unsafe { touch(v[i]) });
        v
    }
}
/// Memory behind every page of a unit.
///
/// # Safety
/// The unit is writable and nobody else's.
unsafe fn touch(at: usize) {
    (0..UNIT).step_by(4096).for_each(|o| ((at + o) as *mut u8).write_volatile(1));
}
/// What `settle` did: slow units before and after; units moved (some more than once), units there are; units of free memory it looked at.
#[derive(Debug, Clone, Copy)]
pub struct Settled {
    pub before: usize,
    pub after: usize,
    pub moved: usize,
    pub of: usize,
    pub seen: usize,
}
/// Moves the slow units of `mem` to faster memory as far as there is some, with `t` threads that together keep the RAM busy. The bytes stay as they are. None: fewer than one in `least`
/// is slow, that is not worth the time (15 to 25 s for 48 GB, against 5 to see it).
///
/// # Safety
/// `mem` starts at a page and is all of a private anonymous mapping without huge pages or, with `file`, of a shared one of a file in a RAM file system. It is not page-locked, and no other
/// thread or process uses it.
unsafe fn settle(mem: &mut [u8], file: bool, t: usize, least: usize) -> R<Option<Settled>> {
    let n = mem.len() / UNIT;
    if t == 0 || n < 4 * BATCH {
        return Ok(None);
    }
    let at: Vec<usize> = (0..n).map(|k| mem.as_ptr() as usize + k * UNIT).collect();
    // pages this process has not mapped yet would be timed with their faults
    par(n, t, |i| (0..UNIT).step_by(4096).for_each(|o| { std::hint::black_box(((at[i] + o) as *const u8).read_volatile()); }));
    let mut us = times(&at, t, 1);
    // a second look at those that seem slow: something else may have been at work
    let mut level = fast(&us);
    let again: Vec<usize> = (0..n).filter(|&k| us[k] > SLOW * level).collect();
    times(&again.iter().map(|&k| at[k]).collect::<Vec<_>>(), t, 1).into_iter().zip(&again).for_each(|(u, &k)| us[k] = us[k].min(u));
    let slow = |us: &[f32], level: f32| (0..n).filter(|&k| us[k] > SLOW * level).collect::<Vec<_>>();
    if slow(&us, level).len() * least < n {
        return Ok(None);
    }
    let (from, before) = (Instant::now(), swapped());
    let mut done = Settled { before: 0, after: 0, moved: 0, of: n, seen: 0 };
    let mut out = Held::new(BATCH)?;
    let out = out.take(BATCH, t);
    let want = slow(&us, level).len() * 5 / 4;
    let most = free().saturating_sub(LEAVE) / UNIT;
    let (mut look, mut dead) = (Held::new(most)?, Held::new(3 * n)?);
    let mut good: Vec<(f32, usize)> = vec![];
    while good.iter().filter(|g| g.0 <= SLOW * level).count() < want && look.n + LOOK <= most && free() > LEAVE + LOOK * UNIT && swapped() < before + SWAP {
        let v = look.take(LOOK, t);
        good.extend(times(&v, t, 1).into_iter().zip(v));
    }
    done.seen = look.n;
    // all of the experts may lie in the slow part
    level = level.min(fast(&good.iter().map(|g| g.0).collect::<Vec<_>>()));
    good.retain(|g| g.0 <= SLOW * level);
    good.sort_by(|a, b| b.0.total_cmp(&a.0));
    done.before = slow(&us, level).len();
    while from.elapsed().as_secs() < 60 {
        let mut slow = slow(&us, level);
        slow.sort_by(|&a, &b| us[b].total_cmp(&us[a]));
        let gone = dead.room(BATCH.min(good.len()).min(slow.len()));
        slow.truncate(gone.len());
        // less would come out of the caches when it is timed
        if slow.len() < BATCH / 2 {
            break;
        }
        // A thread gives a unit's pages back and takes them again for `dead`, then gives back a fast unit's and writes the bytes anew: the kernel hands out first what the same processor
        // gave back last. A unit at a time, as its list for that is short.
        let m = slow.len();
        let back = good.split_off(good.len() - m);
        let bad = AtomicUsize::new(0);
        par(m, t, |i| unsafe {
            let p = at[slow[i]] as *mut u8;
            std::ptr::copy_nonoverlapping(p, out[i] as *mut u8, UNIT);
            // MADV_REMOVE for a file, or MADV_DONTNEED
            if madvise(p, UNIT, if file { 9 } else { 4 }) != 0 {
                bad.fetch_add(1, Relaxed);
                return;
            }
            touch(gone[i]);
            madvise(back[i].1 as *mut u8, UNIT, 4);
            std::ptr::copy_nonoverlapping(out[i] as *const u8, p, UNIT);
        });
        if bad.load(Relaxed) != 0 {
            break;
        }
        let now: Vec<usize> = slow.iter().map(|&k| at[k]).collect();
        times(&now, t, 1).into_iter().zip(&slow).for_each(|(u, &k)| us[k] = u);
        done.moved += m;
    }
    drop((look, dead));
    done.after = slow(&times(&at, t, 2), level).len();
    Ok(Some(done))
}
/// Memory of small pages that stays as it is until it goes.
pub struct Ram {
    ptr: *mut u8,
    len: usize,
    _file: Option<File>,
}
// SAFETY: plain memory
unsafe impl Send for Ram {}
unsafe impl Sync for Ram {}
impl std::ops::Deref for Ram {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: mapped as long as `self` lives
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}
impl Drop for Ram {
    fn drop(&mut self) {
        // SAFETY: mapped by `new`
        unsafe { munmap(self.ptr, self.len.next_multiple_of(4096)) };
    }
}
impl Ram {
    /// `len` bytes that `fill` writes (zero pages nobody has touched yet: its threads do so first). With `keep`, the name of a file in a RAM file system, they stay there for the next
    /// process, which then fills nothing; the caller names a file only for one content and length. `t` threads together keep the RAM busy; 0: the memory stays where it falls.
    pub fn new(len: usize, keep: Option<&str>, t: usize, fill: impl FnOnce(&mut [u8]) -> R<()>) -> R<Ram> {
        let size = len.max(1).next_multiple_of(4096);
        let ready = keep.is_some_and(|p| std::fs::metadata(p).is_ok_and(|m| m.len() == size as u64));
        let part = keep.map(|p| format!("{p}.part"));
        let file = match (keep, &part) {
            (Some(p), _) if ready => Some(File::options().read(true).write(true).open(p).map_err(|e| format!("{p}: {e}"))?),
            (Some(k), Some(p)) => {
                // one of another length has to go first: there is no room for two
                let _ = std::fs::remove_file(k);
                let f = File::options().read(true).write(true).create(true).truncate(true).open(p).map_err(|e| format!("{p}: {e}"))?;
                f.set_len(size as u64).map_err(|e| format!("{p}: {e}"))?;
                Some(f)
            }
            _ => None,
        };
        // SAFETY: a new mapping: PROT_READ | PROT_WRITE; MAP_SHARED on the file, or MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE
        let ptr = unsafe { mmap(std::ptr::null_mut(), size, 3, if file.is_some() { 1 } else { 0x4022 }, file.as_ref().map_or(-1, |f| f.as_raw_fd()), 0) };
        if ptr as isize == -1 {
            return Err(format!("no {len} bytes of RAM: {}", std::io::Error::last_os_error()));
        }
        let r = Ram { ptr, len, _file: file };
        if !ready {
            // SAFETY: the mapping is this function's alone
            if let Err(m) = fill(unsafe { std::slice::from_raw_parts_mut(ptr, len) }) {
                part.map(std::fs::remove_file);
                return Err(m);
            }
        }
        // LOCK_EX | LOCK_NB: no other engine uses the file
        let alone = r._file.as_ref().is_none_or(|f| unsafe { flock(f.as_raw_fd(), 6) } == 0);
        let name = |from: &str, to: &str| std::fs::rename(from, to).map_err(|e| format!("{to}: {e}"));
        let from = Instant::now();
        if alone && t > 0 {
            // whoever finds the file under its name takes it as complete: not while parts of it are elsewhere
            if let (true, Some(a), Some(b)) = (ready, keep, &part) {
                name(a, b)?;
            }
            // SAFETY: this mapping, which is as `settle` wants it
            if let Some(d) = unsafe { settle(std::slice::from_raw_parts_mut(ptr, size), r._file.is_some(), t, if ready { 10 } else { 33 })? } {
                let gb = |n: usize| (n * UNIT) as f64 / 1e9;
                eprintln!("[nemo] {:.1} of the experts' {:.1} GB lay in slow RAM, now {:.1}: {:.1} GB moved, {:.1} GB of free memory looked at, {:.1} s", gb(d.before), gb(d.of), gb(d.after), gb(d.moved), gb(d.seen),
                          from.elapsed().as_secs_f64());
            }
        }
        if let (true, Some(a), Some(b)) = (!ready || alone && t > 0, &part, keep) {
            name(a, b)?;
        }
        if let Some(f) = &r._file {
            // LOCK_SH, until the file is closed
            unsafe { flock(f.as_raw_fd(), 1) };
        }
        Ok(r)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    /// The bytes stay the same, whatever moves: of a file's from one opening to the next, and of memory without a file.
    #[test]
    fn bytes_stay_when_units_move() {
        let path = format!("/dev/shm/wm-ram-test-{}", std::process::id());
        let len = 5 * BATCH * UNIT + 12345;
        let word = |i: usize| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let write = |b: &mut [u8]| { b.chunks_exact_mut(8).enumerate().for_each(|(i, w)| w.copy_from_slice(&word(i).to_le_bytes())); Ok(()) };
        let check = |b: &[u8]| b.len() == len && b.chunks_exact(8).enumerate().all(|(i, w)| w == word(i).to_le_bytes());
        for t in [0, 4, 6] {
            let a = Ram::new(len, Some(&path), t, |b| if t == 0 { write(b) } else { panic!("it is there") }).unwrap();
            assert!(check(&a), "{t} threads");
        }
        // of another length: written anew
        assert!(Ram::new(len - 4096, Some(&path), 0, |b| { b[7] = 9; Ok(()) }).unwrap()[..9] == [0, 0, 0, 0, 0, 0, 0, 9, 0]);
        std::fs::remove_file(&path).unwrap();
        assert!(Ram::new(len, Some(&path), 0, |_| Err("no".into())).is_err() && std::fs::metadata(format!("{path}.part")).is_err());
        assert!(check(&Ram::new(len, None, 4, write).unwrap()));
    }
}
