//! Hyper-connection GatedResidual (docs/QWEN4_MATH.md), scalar reference in f64.
//! h: [T][HC*D] f32. Returns (x [T][D], inj [T][HC] or empty).
use crate::q8_0;

pub const D: usize = 2048;
pub const HC: usize = 4;
pub const H: usize = HC * D;
pub const R: usize = 256;

fn deq(w: &[u8], rows: usize, k: usize) -> Vec<f32> {
    let rb = k / 32 * 34;
    (0..rows)
        .flat_map(|r| q8_0::dequantize_row(&w[r * rb..(r + 1) * rb], k))
        .collect()
}

pub struct GrWeights<'a> {
    /// GGUF `hc_*_norm`: gamma = 1 + w_HF (the converter folds the +1), applied as a plain multiply.
    pub norm: &'a [f32],          // [H]
    pub down: &'a [u8],           // Q8_0 [R rows][H]
    pub up: &'a [u8],             // Q8_0 [H rows][R]
    pub inject: Option<&'a [u8]>, // Q8_0 [HC rows][H]
    pub eps: f32,
}

/// The HF formula, f64 throughout (weights dequantised exactly).
pub fn gated_residual_ref(w: &GrWeights, h: &[f32], t: usize) -> (Vec<f32>, Vec<f32>) {
    let down = deq(w.down, R, H);
    let up = deq(w.up, H, R);
    let inj_w = w.inject.map(|b| deq(b, HC, H));
    let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
    let mut xs = vec![0f32; t * D];
    let mut injs = vec![];
    for tt in 0..t {
        let hv = &h[tt * H..(tt + 1) * H];
        let mut n = vec![0f64; H];
        for g in 0..HC {
            let s = &hv[g * D..(g + 1) * D];
            let ms = s.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / D as f64;
            let rs = 1.0 / (ms + w.eps as f64).sqrt();
            for i in 0..D {
                n[g * D + i] = s[i] as f64 * rs * w.norm[g * D + i] as f64;
            }
        }
        let tv: Vec<f64> = (0..R)
            .map(|r| {
                let a = down[r * H..(r + 1) * H]
                    .iter()
                    .zip(&n)
                    .map(|(&a, &b)| a as f64 * b)
                    .sum::<f64>()
                    / HC as f64;
                a * sig(a) // silu
            })
            .collect();
        for d in 0..D {
            let mut acc = 0f64;
            for s in 0..HC {
                let row = s * D + d;
                let gv = sig(up[row * R..(row + 1) * R]
                    .iter()
                    .zip(&tv)
                    .map(|(&a, &b)| a as f64 * b)
                    .sum::<f64>());
                acc += gv * n[row];
            }
            xs[tt * D + d] = (acc / HC as f64) as f32;
        }
        if let Some(iw) = &inj_w {
            for s in 0..HC {
                let a = iw[s * H..(s + 1) * H]
                    .iter()
                    .zip(&n)
                    .map(|(&a, &b)| a as f64 * b)
                    .sum::<f64>()
                    / HC as f64;
                injs.push((2.0 * sig(a)) as f32);
            }
        }
    }
    (xs, injs)
}
