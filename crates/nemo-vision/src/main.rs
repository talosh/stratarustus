//! The picture reader for NemoChonk: the line protocol of upstream's `strata-vision`, so the server starts and asks it in the same way.
//!   start:  --mmproj FILE [--model FILE (unused)] [--gpu] [--max-tokens N] [--min-tokens N (unused)] [--threads N (unused)]; prints "READY 3072 nemo"
//!   line:   ENC <picture> <out>   ->  "OK <rows> <nx> <ny> <ms>" or "ERR <message>"; QUIT ends
//! The output is one SVE1 record: int32 'SVE1', n = nx * ny, nx, ny, 3072, then n x 3072 f32, row by row of the grid. The text model's [IMG_BREAK] and [IMG_END] are not part of it: they keep their
//! own token embeddings (the file's `v.token_embd.img_break` is that row of the text model). The card is CUDA_VISIBLE_DEVICES' first; there is no CPU path.
mod image;

use std::ffi::{c_char, c_int, CStr};
use std::io::{BufRead, Write};
use wm_core::gguf::{GgufFile, Value};

extern "C" {
    fn nv_error() -> *const c_char;
    fn nv_decode(data: *const u8, len: c_int, w: *mut c_int, h: *mut c_int) -> *mut u8;
    fn nv_decoded_free(p: *mut u8);
    fn nv_init(max_patches: c_int, base: f32, eps: f32, resident: c_int) -> c_int;
    fn nv_weight(which: c_int, data: *const u8, out: c_int, inp: c_int, bf16: c_int) -> c_int;
    fn nv_encode(pixels: *const f32, gh: c_int, gw: c_int, out: *mut f32) -> c_int;
}

const OUT: usize = 3072;
const LAYERS: usize = 30;

fn last_error() -> String {
    // SAFETY: nv_error returns a NUL-terminated string that lives until the next call on this thread
    unsafe { CStr::from_ptr(nv_error()) }.to_string_lossy().into_owned()
}

struct Reader {
    image_size: usize,
    max_tokens: usize,
    mean: [f32; 3],
    std: [f32; 3],
}

fn load(mmproj: &str, max_tokens: usize, resident: bool) -> Result<Reader, String> {
    let g = GgufFile::open(mmproj).map_err(|e| format!("{mmproj}: {e}"))?;
    let num = |k: &str| g.metadata.get(k).and_then(|v| v.as_u64()).ok_or(format!("{mmproj}: no {k}"));
    let float = |k: &str| g.metadata.get(k).and_then(|v| v.as_f64()).ok_or(format!("{mmproj}: no {k}"));
    let projector = g.metadata.get("clip.projector_type").and_then(|v| v.as_str()).unwrap_or("");
    for (k, want) in [("clip.vision.embedding_length", 2048), ("clip.vision.feed_forward_length", 6144), ("clip.vision.block_count", 30), ("clip.vision.attention.head_count", 16), ("clip.vision.patch_size", 14), ("clip.vision.spatial_merge_size", 2), ("clip.vision.projection_dim", 3072)] {
        if num(k)? != want {
            return Err(format!("{mmproj}: {k} is not {want}; this reader is for NemoChonk's vision tower"));
        }
    }
    if projector != "pixtral" {
        return Err(format!("{mmproj}: projector \"{projector}\", this reader takes pixtral"));
    }
    let triple = |k: &str| -> Result<[f32; 3], String> {
        let a = match g.metadata.get(k) {
            Some(Value::Array(a)) if a.len() == 3 => a,
            _ => return Err(format!("{mmproj}: no {k}")),
        };
        Ok(std::array::from_fn(|i| a[i].as_f64().unwrap_or(0.0) as f32))
    };
    let image_size = num("clip.vision.preproc_image_size").or_else(|_| num("clip.vision.image_size"))? as usize;
    // the reader's memory holds the largest picture it may read
    let max_patches = if max_tokens == 0 { (image_size / 28 + 1).pow(2) * 4 } else { max_tokens * 4 };
    // SAFETY: plain call; all buffers are owned by the library
    if unsafe { nv_init(max_patches as c_int, float("clip.rope.freq_base")? as f32, float("clip.vision.attention.layer_norm_epsilon")? as f32, resident as c_int) } != 0 {
        return Err(last_error());
    }
    let mut names: Vec<(String, usize, usize)> = [("v.patch_embd.weight", 2048, 588), ("v.pre_ln.weight", 1, 2048), ("mm.input_norm.weight", 1, 2048), ("mm.patch_merger.weight", 2048, 8192), ("mm.1.weight", 3072, 2048), ("mm.2.weight", 3072, 3072)]
        .iter()
        .map(|&(n, o, i)| (n.to_string(), o, i))
        .collect();
    for l in 0..LAYERS {
        for (n, o, i) in [("attn_q", 2048, 2048), ("attn_k", 2048, 2048), ("attn_v", 2048, 2048), ("attn_out", 2048, 2048), ("ln1", 1, 2048), ("ln2", 1, 2048), ("ffn_gate", 6144, 2048), ("ffn_up", 6144, 2048), ("ffn_down", 2048, 6144)] {
            names.push((format!("v.blk.{l}.{n}.weight"), o, i));
        }
    }
    for (which, (name, out, inp)) in names.iter().enumerate() {
        let t = g.tensor(name).ok_or(format!("{mmproj}: no tensor {name}"))?;
        let data = g.tensor_data(t);
        let bf16 = data.len() == out * inp * 2;
        if !bf16 && data.len() != out * inp * 4 {
            return Err(format!("{mmproj}: {name} has {} bytes, expected {out} x {inp} in BF16 or F32", data.len()));
        }
        // SAFETY: the slice holds out * inp values of the stated width; the call copies them to the card
        if unsafe { nv_weight(which as c_int, data.as_ptr(), *out as c_int, *inp as c_int, bf16 as c_int) } != 0 {
            return Err(format!("{name}: {}", last_error()));
        }
    }
    Ok(Reader { image_size, max_tokens, mean: triple("clip.vision.image_mean")?, std: triple("clip.vision.image_std")? })
}

impl Reader {
    fn encode(&self, input: &str, output: &str) -> Result<(usize, usize), String> {
        let data = std::fs::read(input).map_err(|e| format!("cannot read the picture: {e}"))?;
        let (mut w, mut h) = (0 as c_int, 0 as c_int);
        // SAFETY: the slice is valid for its length; a non-null result holds w * h RGBA pixels until freed
        let p = unsafe { nv_decode(data.as_ptr(), data.len().try_into().map_err(|_| "the picture file is too large")?, &mut w, &mut h) };
        if p.is_null() {
            return Err(format!("cannot decode the picture: {}", last_error()));
        }
        let (w, h) = (w as usize, h as usize);
        // SAFETY: as above
        let rgba = unsafe { std::slice::from_raw_parts(p, w * h * 4) };
        let (dw, dh) = image::target(w, h, self.image_size, self.max_tokens);
        let patches = image::patches(rgba, w, h, dw, dh, self.mean, self.std);
        // SAFETY: p came from nv_decode
        unsafe { nv_decoded_free(p) };
        let (nx, ny) = (dw / 28, dh / 28);
        let mut rows = vec![0f32; nx * ny * OUT];
        // SAFETY: patches holds (2 ny) * (2 nx) patches and rows has room for ny * nx rows
        if unsafe { nv_encode(patches.as_ptr(), 2 * ny as c_int, 2 * nx as c_int, rows.as_mut_ptr()) } != 0 {
            return Err(last_error());
        }
        if rows.iter().any(|v| !v.is_finite()) {
            return Err("the vision tower gave values that are not numbers".into());
        }
        let mut file = Vec::with_capacity(20 + rows.len() * 4);
        for v in [0x3145_5653_i32, (nx * ny) as i32, nx as i32, ny as i32, OUT as i32] {
            file.extend_from_slice(&v.to_le_bytes());
        }
        rows.iter().for_each(|v| file.extend_from_slice(&v.to_le_bytes()));
        std::fs::write(output, file).map_err(|e| format!("cannot write the embeddings: {e}"))?;
        Ok((nx, ny))
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let say = |s: String| {
        println!("{s}");
        let _ = std::io::stdout().flush();
    };
    let Some(mmproj) = value("--mmproj") else {
        say("ERR usage: nemo-vision --mmproj FILE [--max-tokens N] [--resident]".into());
        std::process::exit(2)
    };
    let max_tokens = value("--max-tokens").and_then(|v| v.parse().ok()).unwrap_or(1024);
    // the matrices stay in RAM unless asked: the card is shared
    let resident = args.iter().any(|a| a == "--resident");
    let reader = match load(&mmproj, max_tokens, resident) {
        Ok(r) => r,
        Err(e) => {
            say(format!("ERR {e}"));
            std::process::exit(1)
        }
    };
    say(format!("READY {OUT} nemo"));
    for line in std::io::stdin().lock().lines().map_while(Result::ok) {
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.as_slice() {
            ["ENC", input, output] => {
                let t = std::time::Instant::now();
                match reader.encode(input, output) {
                    Ok((nx, ny)) => say(format!("OK {} {nx} {ny} {}", nx * ny, t.elapsed().as_millis())),
                    Err(e) => say(format!("ERR {e}")),
                }
            }
            ["QUIT"] => break,
            [] => {}
            _ => say("ERR unknown command".into()),
        }
    }
}
