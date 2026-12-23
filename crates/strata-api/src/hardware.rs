// The hardware behind `/metrics`: a sample a second of the graphics cards (NVML), the processors, the memory and the disks, with a minute of history
// (serve/telemetry.py: the same fields and rules, for NVIDIA cards on Linux). The sampler slows to one in ten seconds when nobody has read it for 15.
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void, CStr};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

const HISTORY: usize = 60;
const SERIES: [&str; 10] = ["gpu_util", "gpu_mem_used", "gpu_temp", "gpu_power", "gpu_pcie_rx_mb", "cpu", "ram_used", "disk_read_mb", "tok_s", "prefill_tok_s_mean"];
/// no link carries more: a counter that wrapped
const PCIE_KB_S_MAX: u32 = 150 << 20;
/// usable bandwidth of a lane per PCIe generation, GB/s: only their order matters
const PCIE_LANE_GBS: [f64; 7] = [0.0, 0.25, 0.5, 0.985, 1.969, 3.938, 7.563];

extern "C" {
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

type Device = *mut c_void;

/// The NVIDIA management library, opened when first needed and never closed.
struct Nvml(*mut c_void);
// SAFETY: a library handle; NVML's functions may be called from any thread.
unsafe impl Send for Nvml {}
unsafe impl Sync for Nvml {}

impl Nvml {
    fn open() -> Option<&'static Nvml> {
        static LIB: OnceLock<Option<Nvml>> = OnceLock::new();
        LIB.get_or_init(|| {
            [c"libnvidia-ml.so.1", c"libnvidia-ml.so"].iter().find_map(|name| {
                // SAFETY: a NUL-terminated name; 2 is RTLD_NOW.
                let lib = Nvml(unsafe { dlopen(name.as_ptr(), 2) });
                if lib.0.is_null() {
                    return None;
                }
                let init = lib.symbol(c"nvmlInit_v2")?;
                // SAFETY: nvmlInit_v2(void) -> int
                let init: extern "C" fn() -> c_int = unsafe { std::mem::transmute(init) };
                (init() == 0).then_some(lib)
            })
        })
        .as_ref()
    }

    fn symbol(&self, name: &CStr) -> Option<*mut c_void> {
        // SAFETY: an open library and a NUL-terminated name.
        let f = unsafe { dlsym(self.0, name.as_ptr()) };
        (!f.is_null()).then_some(f)
    }

    fn device(&self, index: u32) -> Option<Device> {
        let f = self.symbol(c"nvmlDeviceGetHandleByIndex_v2")?;
        // SAFETY: the documented signature.
        let f: extern "C" fn(c_uint, *mut Device) -> c_int = unsafe { std::mem::transmute(f) };
        let mut device = std::ptr::null_mut();
        (f(index, &mut device) == 0).then_some(device)
    }

    fn uint(&self, name: &CStr, device: Device) -> Option<u32> {
        let f = self.symbol(name)?;
        // SAFETY: every function read this way is `(device, unsigned int *) -> int`.
        let f: extern "C" fn(Device, *mut c_uint) -> c_int = unsafe { std::mem::transmute(f) };
        let mut value = 0;
        (f(device, &mut value) == 0).then_some(value)
    }

    fn uint_of(&self, name: &CStr, device: Device, which: u32) -> Option<u32> {
        let f = self.symbol(name)?;
        // SAFETY: every function read this way is `(device, enum, unsigned int *) -> int`.
        let f: extern "C" fn(Device, c_uint, *mut c_uint) -> c_int = unsafe { std::mem::transmute(f) };
        let mut value = 0;
        (f(device, which, &mut value) == 0).then_some(value)
    }

    fn name(&self, device: Device) -> Option<String> {
        let f = self.symbol(c"nvmlDeviceGetName")?;
        // SAFETY: `(device, char *, unsigned int length) -> int`, which ends the text with a NUL.
        let f: extern "C" fn(Device, *mut c_char, c_uint) -> c_int = unsafe { std::mem::transmute(f) };
        let mut text = [0 as c_char; 96];
        // SAFETY: the buffer is zeroed and one byte more than the length given.
        (f(device, text.as_mut_ptr(), 95) == 0).then(|| unsafe { CStr::from_ptr(text.as_ptr()) }.to_string_lossy().into_owned())
    }

    fn util(&self, device: Device) -> Option<u32> {
        let f = self.symbol(c"nvmlDeviceGetUtilizationRates")?;
        // SAFETY: `(device, struct {unsigned gpu, memory} *) -> int`
        let f: extern "C" fn(Device, *mut [c_uint; 2]) -> c_int = unsafe { std::mem::transmute(f) };
        let mut both = [0; 2];
        (f(device, &mut both) == 0).then_some(both[0])
    }

    /// (used, total) bytes
    fn memory(&self, device: Device) -> Option<(u64, u64)> {
        let f = self.symbol(c"nvmlDeviceGetMemoryInfo")?;
        // SAFETY: `(device, struct {unsigned long long total, free, used} *) -> int`
        let f: extern "C" fn(Device, *mut [c_ulonglong; 3]) -> c_int = unsafe { std::mem::transmute(f) };
        let mut m = [0; 3];
        (f(device, &mut m) == 0).then_some((m[2], m[0]))
    }

    fn pcie_mb(&self, device: Device, counter: u32) -> Option<f64> {
        let read = || self.uint_of(c"nvmlDeviceGetPcieThroughput", device, counter);
        let kb = read().and_then(|kb| if kb > PCIE_KB_S_MAX { read() } else { Some(kb) })?;
        (kb <= PCIE_KB_S_MAX).then_some(kb as f64 / 1024.0)
    }
}

/// Free memory of a card in MiB; `None` when it cannot be read (then nothing is refused for it).
pub fn free_vram_mib(index: u32) -> Option<u64> {
    let lib = Nvml::open()?;
    lib.memory(lib.device(index)?).map(|(used, total)| total.saturating_sub(used) >> 20)
}

#[derive(Default, Clone)]
struct Card {
    index: u32,
    name: Option<String>,
    util: Option<u32>,
    mem: Option<(u64, u64)>,
    temp: Option<u32>,
    power: Option<f64>,
    power_limit: Option<f64>,
    gen: Option<u32>,
    gen_max: Option<u32>,
    width: Option<u32>,
    width_max: Option<u32>,
    rx: Option<f64>,
    tx: Option<f64>,
}

impl Card {
    fn read(lib: &Nvml, device: Device, index: u32, name: Option<String>) -> Card {
        Card {
            index,
            name,
            util: lib.util(device),
            mem: lib.memory(device),
            temp: lib.uint_of(c"nvmlDeviceGetTemperature", device, 0),
            power: lib.uint(c"nvmlDeviceGetPowerUsage", device).map(|mw| mw as f64 / 1000.0),
            power_limit: lib.uint(c"nvmlDeviceGetEnforcedPowerLimit", device).map(|mw| mw as f64 / 1000.0),
            gen: lib.uint(c"nvmlDeviceGetCurrPcieLinkGeneration", device),
            gen_max: lib.uint(c"nvmlDeviceGetMaxPcieLinkGeneration", device),
            width: lib.uint(c"nvmlDeviceGetCurrPcieLinkWidth", device),
            width_max: lib.uint(c"nvmlDeviceGetMaxPcieLinkWidth", device),
            rx: lib.pcie_mb(device, 1),
            tx: lib.pcie_mb(device, 0),
        }
    }

    fn json(&self) -> Value {
        json!({
            "index": self.index, "name": self.name, "util": self.util, "mem_used": self.mem.map(|m| m.0), "mem_total": self.mem.map(|m| m.1),
            "temp": self.temp, "power": self.power, "power_limit": self.power_limit, "pcie_gen": self.gen, "pcie_gen_max": self.gen_max,
            "pcie_width": self.width, "pcie_width_max": self.width_max, "pcie_rx_mb": self.rx, "pcie_tx_mb": self.tx, "pcie_own_gen": null, "pcie_path": null,
        })
    }

    /// What the card's link can carry, GB/s.
    fn link(&self) -> Option<f64> {
        let lane = PCIE_LANE_GBS.get(self.gen_max.or(self.gen)? as usize).filter(|r| **r > 0.0)?;
        self.width.filter(|w| *w > 0).map(|w| lane * w as f64)
    }
}

/// The `gpu_*` readings: with several cards the memory, power and traffic are sums, the load a mean, the temperature the hottest; the link is the first
/// card's, and `gpu_pcie_bottleneck` names the one with the slowest.
fn cards_json(cards: &[Card], out: &mut Map<String, Value>) {
    let Some(first) = cards.first() else { return };
    let sum = |f: fn(&Card) -> Option<f64>| {
        let v: Vec<f64> = cards.iter().filter_map(f).collect();
        (!v.is_empty()).then(|| v.iter().sum::<f64>())
    };
    let bytes = |f: fn(&(u64, u64)) -> u64| {
        let v: Vec<u64> = cards.iter().filter_map(|c| c.mem.as_ref().map(f)).collect();
        (!v.is_empty()).then(|| v.iter().sum::<u64>())
    };
    let several = cards.len() > 1;
    if several {
        out.insert("gpus".into(), cards.iter().map(Card::json).collect());
    }
    let loads: Vec<f64> = cards.iter().filter_map(|c| c.util.map(f64::from)).collect();
    let util = if several { (!loads.is_empty()).then(|| json!(loads.iter().sum::<f64>() / loads.len() as f64)).unwrap_or(Value::Null) } else { json!(first.util) };
    let slowest = cards.iter().filter_map(|c| c.link().map(|l| (l, c))).reduce(|a, b| if b.0 < a.0 { b } else { a }).map(|(_, c)| c);
    let rows = [
        ("gpu_util", util),
        ("gpu_mem_used", json!(bytes(|m| m.0))),
        ("gpu_mem_total", json!(bytes(|m| m.1))),
        ("gpu_temp", json!(cards.iter().filter_map(|c| c.temp).max())),
        ("gpu_power", json!(sum(|c| c.power))),
        ("gpu_power_limit", json!(sum(|c| c.power_limit))),
        ("gpu_pcie_gen", json!(first.gen)),
        ("gpu_pcie_gen_max", json!(first.gen_max)),
        ("gpu_pcie_width", json!(first.width)),
        ("gpu_pcie_width_max", json!(first.width_max)),
        ("gpu_pcie_rx_mb", json!(sum(|c| c.rx))),
        ("gpu_pcie_tx_mb", json!(sum(|c| c.tx))),
        ("gpu_pcie_bottleneck", slowest.map_or(Value::Null, |c| json!({"card": c.index, "gen": c.gen, "gen_max": c.gen_max, "width": c.width, "width_max": c.width_max}))),
    ];
    out.extend(rows.into_iter().map(|(k, v)| (k.to_string(), v)));
}

fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

/// (busy, all) processor time since the start, in ticks: waiting for a disk is idle, and a guest's time is in the user's already.
fn cpu_times(stat: &str) -> Option<(f64, f64)> {
    let f: Vec<f64> = stat.lines().next()?.split_whitespace().skip(1).filter_map(|x| x.parse().ok()).collect();
    let all: f64 = f.iter().take(8).sum();
    (f.len() >= 5).then(|| (all - f[3] - f[4], all))
}

/// (used, total) bytes of memory: what is not available is used.
fn memory(meminfo: &str) -> Option<(u64, u64)> {
    let field = |name: &str| meminfo.lines().find_map(|l| l.strip_prefix(name)?.split_whitespace().next()?.parse::<u64>().ok()).map(|kb| kb * 1024);
    let (total, free) = (field("MemTotal:")?, field("MemAvailable:")?);
    Some((total.saturating_sub(free), total))
}

/// (read, written) bytes of all whole disks (`/proc/diskstats`; a partition has no entry of its own in /sys/block).
fn disk_bytes(diskstats: &str, is_disk: impl Fn(&str) -> bool) -> Option<(u64, u64)> {
    let mut sum = None;
    for line in diskstats.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if let (Some(name), Some(Ok(r)), Some(Ok(w))) = (f.get(2), f.get(5).map(|x| x.parse::<u64>()), f.get(9).map(|x| x.parse::<u64>())) {
            if is_disk(name) {
                let (a, b) = sum.unwrap_or((0, 0));
                sum = Some((a + r * 512, b + w * 512));
            }
        }
    }
    sum
}

/// (cores, sockets, NUMA nodes) of this computer.
fn topology() -> (Option<usize>, Option<usize>, Option<usize>) {
    let numbered = |dir: &str, stem: &str| -> Vec<String> {
        let entries = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.file_name().to_string_lossy().into_owned());
        entries.filter(|n| n.strip_prefix(stem).is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))).collect()
    };
    let (mut cores, mut sockets) = (std::collections::HashSet::new(), std::collections::HashSet::new());
    for cpu in numbered("/sys/devices/system/cpu", "cpu") {
        let at = |what: &str| read(&format!("/sys/devices/system/cpu/{cpu}/topology/{what}")).trim().to_string();
        let socket = at("physical_package_id");
        if !socket.is_empty() {
            cores.insert((socket.clone(), at("core_id")));
            sockets.insert(socket);
        }
    }
    let some = |n: usize| (n > 0).then_some(n);
    (some(cores.len()), some(sockets.len()), some(numbered("/sys/devices/system/node", "node").len()))
}

#[derive(Default)]
struct State {
    now: Map<String, Value>,
    history: Vec<VecDeque<Value>>,
    read_at: Option<Instant>,
    sleeping: bool,
}

pub struct Hardware {
    fixed: Value,
    state: Mutex<State>,
    wake: Condvar,
}

impl Hardware {
    /// `gpus`: the cards of the model, numbered as nvidia-smi numbers them. `extra`: the server's own series, added to each sample.
    pub fn start(gpus: &[u32], extra: impl Fn() -> Map<String, Value> + Send + 'static) -> Arc<Hardware> {
        let lib = Nvml::open();
        let cards: Vec<(u32, usize, Option<String>)> = lib
            .map(|lib| gpus.iter().filter_map(|i| lib.device(*i).map(|d| (*i, d as usize, lib.name(d)))).collect())
            .unwrap_or_default();
        let name = (!cards.is_empty()).then(|| cards.iter().map(|c| c.2.clone().unwrap_or("?".into())).collect::<Vec<_>>().join(" + "));
        let (cores, sockets, nodes) = topology();
        let cpuinfo = read("/proc/cpuinfo");
        let cpu = cpuinfo.lines().find(|l| l.starts_with("model name")).and_then(|l| l.split_once(':')).map(|p| p.1.trim().to_string());
        let fixed = json!({
            "gpu_name": name, "gpu_vram_total_mib": null, "gpu_count": cards.len().max(1), "gpu_note": null, "cpu_name": cpu, "cores": cores,
            "threads": cpuinfo.lines().filter(|l| l.starts_with("processor")).count(), "sockets": sockets, "numa_nodes": nodes, "psutil": true,
        });
        let hardware = Arc::new(Hardware { fixed, state: Mutex::new(State { history: vec![VecDeque::new(); SERIES.len()], read_at: Some(Instant::now()), ..State::default() }), wake: Condvar::new() });
        let weak = Arc::downgrade(&hardware);
        let _ = std::thread::Builder::new().name("strata-hardware".into()).spawn(move || {
            let (mut cpu, mut disk) = (cpu_times(&read("/proc/stat")), None);
            while let Some(hardware) = weak.upgrade() {
                let mut sample = Map::new();
                if let Some(lib) = lib {
                    let read: Vec<Card> = cards.iter().map(|(i, d, name)| Card::read(lib, *d as Device, *i, name.clone())).collect();
                    cards_json(&read, &mut sample);
                }
                let times = cpu_times(&read("/proc/stat"));
                let load = cpu.zip(times).filter(|(a, b)| b.1 > a.1).map(|(a, b)| round(((b.0 - a.0) / (b.1 - a.1) * 100.0).clamp(0.0, 100.0), 10.0));
                cpu = times;
                sample.insert("cpu".into(), json!(load.unwrap_or(0.0)));
                let ram = memory(&read("/proc/meminfo"));
                sample.insert("ram_used".into(), json!(ram.map(|r| r.0)));
                sample.insert("ram_total".into(), json!(ram.map(|r| r.1)));
                let was = std::mem::replace(&mut disk, disk_bytes(&read("/proc/diskstats"), |n| std::path::Path::new("/sys/block").join(n.replace('/', "!")).exists()).map(|b| (Instant::now(), b)));
                let rate = was.zip(disk).map(|((t0, a), (t1, b))| {
                    let mib = |x: u64, y: u64| y.saturating_sub(x) as f64 / t1.duration_since(t0).as_secs_f64().max(1e-3) / 1048576.0;
                    (mib(a.0, b.0), mib(a.1, b.1))
                });
                sample.insert("disk_read_mb".into(), json!(rate.map(|r| r.0)));
                sample.insert("disk_write_mb".into(), json!(rate.map(|r| r.1)));
                sample.extend(extra());
                hardware.keep(sample);
            }
        });
        hardware
    }

    /// Store a sample, then wait for the next: a second, or ten when nobody reads.
    fn keep(&self, sample: Map<String, Value>) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        for (series, name) in state.history.iter_mut().zip(SERIES) {
            let value = sample.get(name).cloned().unwrap_or(Value::Null);
            series.push_back(if value.is_f64() { json!(round(value.as_f64().unwrap(), 100.0)) } else { value });
            if series.len() > HISTORY {
                series.pop_front();
            }
        }
        state.now = sample;
        state.sleeping = state.read_at.is_none_or(|t| t.elapsed() > Duration::from_secs(15));
        let pause = Duration::from_secs(if state.sleeping { 10 } else { 1 });
        let (mut state, _) = self.wake.wait_timeout(state, pause).unwrap_or_else(|p| p.into_inner());
        state.sleeping = false;
    }

    /// `(hardware, hardware_static, history)` of `/metrics`.
    pub fn snapshot(&self) -> (Value, Value, Value) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.read_at = Some(Instant::now());
        if state.sleeping {
            self.wake.notify_all();
        }
        let history: Map<String, Value> = SERIES.iter().zip(&state.history).filter(|(_, v)| !v.is_empty()).map(|(k, v)| (k.to_string(), v.iter().cloned().collect())).collect();
        (state.now.clone().into(), self.fixed.clone(), history.into())
    }
}

fn round(x: f64, unit: f64) -> f64 {
    (x * unit).round() / unit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernels_files_are_read() {
        assert_eq!(cpu_times("cpu  10 0 5 80 5 0 0 0 3 0\ncpu0 1"), Some((15.0, 100.0)));
        assert_eq!(memory("MemTotal: 100 kB\nMemFree: 1 kB\nMemAvailable: 40 kB\n"), Some((60 * 1024, 100 * 1024)));
        let stats = " 259 0 nvme0n1 1 0 8 0 1 0 4 0 0 0 0\n 259 1 nvme0n1p1 1 0 8 0 1 0 4 0 0 0 0\n";
        assert_eq!(disk_bytes(stats, |n| n == "nvme0n1"), Some((4096, 2048)));
        assert_eq!(disk_bytes(stats, |_| false), None);
    }

    #[test]
    fn several_cards_add_up_and_the_slowest_link_is_named() {
        let card = |index, util, width| Card { index, util: Some(util), mem: Some((10, 100)), temp: Some(40 + index), gen: Some(1), gen_max: Some(3), width: Some(width), width_max: Some(16), power: Some(50.5), ..Card::default() };
        let mut out = Map::new();
        cards_json(&[card(0, 10, 16), card(1, 20, 8)], &mut out);
        assert_eq!((&out["gpu_util"], &out["gpu_mem_used"], &out["gpu_temp"], &out["gpu_power"]), (&json!(15.0), &json!(20), &json!(41), &json!(101.0)));
        assert_eq!(out["gpu_pcie_bottleneck"], json!({"card": 1, "gen": 1, "gen_max": 3, "width": 8, "width_max": 16}));
        assert_eq!((&out["gpu_pcie_width"], out["gpus"].as_array().unwrap().len(), &out["gpu_pcie_rx_mb"]), (&json!(16), 2, &Value::Null));
    }
}
