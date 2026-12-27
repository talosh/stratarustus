# hidden states of a read text for the drafter's training (tree-q only): nemo::taken() after a read gives, for each tap (block inputs of WM_NEMO_TAPS, then the final one), its rows in BF16
import sys
R=sys.argv[1]+"/crates/wm-engine/src/nemo/chunk.rs"; s=open(R).read()
def rep(a,b,n=1):
    global s
    assert s.count(a)==n,(a[:90],s.count(a)); s=s.replace(a,b)
rep("""                    if s + t == len {
                        copy(st.side[c].fin.as_mut_ptr(), d.x.add((t - 1) * DIM), DIM)?;
                    }
""","""                    if s + t == len {
                        copy(st.side[c].fin.as_mut_ptr(), d.x.add((t - 1) * DIM), DIM)?;
                    }
                    if c == 0 {
                        take(usize::MAX, d.x, t)?;
                    }
""")
rep("""        for b in 0..BLOCKS {
            let bl = [&en.cards[0].blocks[b], &en.cards[1].blocks[b]];
            match &bl[0].mix {
""","""        for b in 0..BLOCKS {
            let bl = [&en.cards[0].blocks[b], &en.cards[1].blocks[b]];
            if taps().contains(&b) {
                en.on(0)?;
                let d = &self.desk[0];
                for &(s, t) in &subs {
                    let mut x = cu::DeviceBuffer::<f32>::new(t * DIM).map_err(e)?;
                    k::read(d.h.add(s * STREAMS * DIM), bl[0].conn.read.as_ptr(), bl[0].norm.as_ptr(), x.as_mut_ptr(), null_mut(), t as i32, EPS).map_err(e)?;
                    take(b, x.as_ptr(), t)?;
                }
            }
            match &bl[0].mix {
""")
i=s.index("impl Reader") if "impl Reader" in s else s.index("impl<'a> Reader")
s=s[:i]+"""/// WM_NEMO_TAPS=13,22: the blocks whose inputs are taken too
fn taps() -> &'static [usize] {
    static V: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("WM_NEMO_TAPS").map(|v| v.split(',').filter_map(|v| v.parse().ok()).collect()).unwrap_or_default())
}
static TAKEN: Mutex<Vec<(usize, Vec<u16>)>> = Mutex::new(vec![]);
/// (block or usize::MAX, rows of DIM BF16 values) in the order they were read
pub fn taken() -> Vec<(usize, Vec<u16>)> {
    std::mem::take(&mut *TAKEN.lock().unwrap())
}
unsafe fn take(b: usize, x: *const f32, t: usize) -> R<()> {
    let mut v = vec![0f32; t * DIM];
    cu::copy_wait(v.as_mut_ptr().cast(), x.cast(), 4 * t * DIM).map_err(e)?;
    TAKEN.lock().unwrap().push((b, v.iter().map(|v| (v.to_bits() >> 16) as u16).collect()));
    Ok(())
}
"""+s[i:]
open(R,"w").write(s)
p=sys.argv[1]+"/crates/wm-engine/src/nemo.rs"; s=open(p).read()
if "pub use chunk::taken;" not in s:
    i=s.index("mod chunk;"); s=s[:i]+"pub use chunk::taken;\n"+s[i:]
    open(p,"w").write(s)
open(sys.argv[1]+"/crates/wm-engine/examples/nemo_dump.rs","w").write(r'''//! nemo_dump SEQS OUT SHARDS.. DRAFTER: hidden states at the positions of texts. SEQS: a line per text, "from-to[,from-to..] id id ..": which positions to store.
//! OUT.h: rows of BF16 [taps + 1][3072], OUT.t: a row's (text, position, token) as u32
use std::io::Write;
use wm_core::gguf::GgufFile;
use wm_engine::nemo::{taken, Nemo};
fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let files: Vec<GgufFile> = a[2..].iter().map(|x| GgufFile::open(x).map_err(|e| e.to_string())).collect::<Result<_, _>>()?;
    let en = Nemo::load(&files, [0, 1], 65536, &[])?;
    println!("{}", en.describe());
    let open = |x: &str| std::fs::File::options().create(true).append(true).open(format!("{}.{x}", a[1])).map(|f| std::io::BufWriter::with_capacity(16 << 20, f)).map_err(|e| e.to_string());
    let (mut h, mut o) = (open("h")?, open("t")?);
    let (t0, mut read, mut rows) = (std::time::Instant::now(), 0usize, 0usize);
    for (n, l) in std::fs::read_to_string(&a[0]).map_err(|e| e.to_string())?.lines().enumerate() {
        let mut w = l.split(' ');
        let keep: Vec<(usize, usize)> = w.next().unwrap().split(',').map(|r| r.split_once('-').map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap())).unwrap()).collect();
        let ids: Vec<u32> = w.map(|v| v.parse().unwrap()).collect();
        let mut st = en.new_state((ids.len() + 64).max(8192))?;
        taken();
        let mut at = 0;
        for c in ids.chunks(8192) {
            en.read(&mut st, c, 8192)?;
            let mut by: Vec<(usize, Vec<u16>)> = vec![];
            for (b, v) in taken() {
                match by.iter_mut().find(|x| x.0 == b) { Some(x) => x.1.extend(v), None => by.push((b, v)) }
            }
            by.sort_by_key(|x| x.0);
            assert!(by.iter().all(|x| x.1.len() == c.len() * 3072), "{:?} for {}", by.iter().map(|x| x.1.len() / 3072).collect::<Vec<_>>(), c.len());
            for i in 0..c.len() {
                if keep.iter().any(|r| (r.0..r.1).contains(&(at + i))) {
                    for (_, v) in &by {
                        let r = &v[i * 3072..][..3072];
                        // SAFETY: plain numbers
                        h.write_all(unsafe { std::slice::from_raw_parts(r.as_ptr().cast::<u8>(), 6144) }).map_err(|e| e.to_string())?;
                    }
                    for v in [n as u32, (at + i) as u32, c[i]] { o.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?; }
                    rows += 1;
                }
            }
            at += c.len();
        }
        read += ids.len();
        if n % 50 == 49 { println!("{} texts, {read} tokens read, {rows} rows stored, {:.0} s", n + 1, t0.elapsed().as_secs_f64()); }
    }
    println!("END {read} tokens read, {rows} rows stored, {:.0} s", t0.elapsed().as_secs_f64());
    Ok(())
}
''')
print("hidden states can be taken")
