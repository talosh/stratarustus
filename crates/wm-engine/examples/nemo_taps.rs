//! The residual streams after every block for the first N tokens of a text, for offline studies (routing prediction, trunk precision):
//! nemo_taps N OUT.f32 IDS.txt SHARDS.. DRAFTER.gguf   OUT: [token][block][3][3072] f32. With WM_NEMO_KEEP always name the drafter file too: without it the cache has another size and is written anew.
use std::io::Write;
use wm_core::gguf::GgufFile;
use wm_engine::nemo::{Ask, Nemo, WIN};
fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n: usize = a[0].parse().map_err(|e| format!("{e}"))?;
    let ids: Vec<u32> = std::fs::read_to_string(&a[2]).map_err(|e| e.to_string())?.split(|c: char| !c.is_ascii_digit()).filter_map(|v| v.parse().ok()).take(n).collect();
    let files = a[3..].iter().map(|f| GgufFile::open(f).map_err(|e| e.to_string())).collect::<Result<Vec<_>, _>>()?;
    let en = Nemo::load(&files, [0, 1], 8192, &[])?;
    let mut st = en.new_state(8192)?;
    st.taps = Some(vec![]);
    let mut out = std::io::BufWriter::with_capacity(1 << 24, std::fs::File::create(&a[1]).map_err(|e| e.to_string())?);
    for w in ids.chunks(WIN) {
        en.window(&mut st, w, Ask::default())?;
        let t = st.taps.as_ref().unwrap();
        for r in 0..w.len() {
            for b in t {
                let v = &b[0][r * 3 * 3072..][..3 * 3072];
                // SAFETY: f32 has no padding.
                out.write_all(unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) }).map_err(|e| e.to_string())?;
            }
        }
        st.keep(w.len());
    }
    println!("{} tokens", ids.len());
    Ok(())
}
