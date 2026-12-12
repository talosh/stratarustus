//! ggml Q6_K quantisation (GGUF layout, 210-byte blocks of 256): ql[128] low nibbles, qh[64] high 2-bit pairs,
//! scales[16] (i8, one per 16 weights), d (f16). Element n = 128 h + 32 j + l of a block (h < 2, j < 4, l < 32):
//! q = ql[64 h + 32 (j & 1) + l] >> (4 (j >> 1)) & 15 | (qh[32 h + l] >> 2 j & 3) << 4, value d * scales[n / 16] * (q - 32).
//! E102: used to requantise the MTP drafter's Q8_0 experts (drafts only: verification stays exact).
use crate::q8_0::f32_to_f16;

pub const BLOCK_BYTES: usize = 210;

/// Best scale for 16 values with integer levels in [-32, 31]: a few candidates around max-abs, least squares error.
fn sub_scale(x: &[f32]) -> f32 {
    let (mut amax, mut mx) = (0f32, 0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            mx = v;
        }
    }
    if amax == 0.0 {
        return 0.0;
    }
    let mut best = (f32::INFINITY, -mx / 32.0);
    for i in -9..=9 {
        // the max-abs value at level -32 (ggml's sign trick) with small stretches either way
        let s = -mx / (32.0 + 0.1 * i as f32);
        let mut err = 0f32;
        for &v in x {
            let q = (v / s).round().clamp(-32.0, 31.0);
            let d = v - q * s;
            err += d * d;
        }
        if err < best.0 {
            best = (err, s);
        }
    }
    best.1
}

/// As `sub_scale`, with each candidate's scale refitted to its levels (s = sum x q / sum q^2, ggml's make_qx_quants
/// without importance weights): the candidate with the least squared error wins.
fn sub_scale_lsq(x: &[f32]) -> f32 {
    let mx = x.iter().fold(0f32, |a, &v| if v.abs() > a.abs() { v } else { a });
    if mx == 0.0 {
        return 0.0;
    }
    let (mut best, mut scale) = (f32::NEG_INFINITY, 0f32);
    for i in -9..=9 {
        let is = -(32.0 + 0.1 * i as f32) / mx;
        let (mut xq, mut qq) = (0f32, 0f32);
        for &v in x {
            let q = (v * is).round().clamp(-32.0, 31.0);
            xq += v * q;
            qq += q * q;
        }
        // residual = sum x^2 - (sum x q)^2 / sum q^2
        if qq > 0.0 && xq * xq / qq > best {
            best = xq * xq / qq;
            scale = xq / qq;
        }
    }
    scale
}

/// Quantize one row (len a multiple of 256) into GGUF Q6_K blocks.
pub fn quantize_row(x: &[f32], out: &mut Vec<u8>) {
    quantize_with(x, out, sub_scale)
}

/// `quantize_row` with refitted scales (tools/variant_trunk.py). The drafter keeps `quantize_row`: its bytes are pinned
/// by the acceptance measurements (E102).
pub fn quantize_row_lsq(x: &[f32], out: &mut Vec<u8>) {
    quantize_with(x, out, sub_scale_lsq)
}

fn quantize_with(x: &[f32], out: &mut Vec<u8>, sub_scale: fn(&[f32]) -> f32) {
    assert_eq!(x.len() % 256, 0);
    for blk in x.chunks_exact(256) {
        let mut sc = [0f32; 16];
        for (s, sb) in sc.iter_mut().zip(blk.chunks_exact(16)) {
            *s = sub_scale(sb);
        }
        let smax = sc.iter().fold(0f32, |a, &v| if v.abs() > a.abs() { v } else { a });
        let d = if smax != 0.0 { -smax / 128.0 } else { 0.0 };
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut si = [0i8; 16];
        for (q, &s) in si.iter_mut().zip(&sc) {
            *q = (s * id).round().clamp(-128.0, 127.0) as i8;
        }
        // f16 rounding of d is part of the stored scale: quantise against it
        let dh = f32_to_f16(d);
        let dq = crate::q8_0::f16_to_f32(dh);
        let mut q = [0u8; 256];
        for n in 0..256 {
            let s = dq * si[n / 16] as f32;
            let l = if s != 0.0 { (blk[n] / s).round().clamp(-32.0, 31.0) as i32 } else { 0 };
            q[n] = (l + 32) as u8;
        }
        let mut b = [0u8; BLOCK_BYTES];
        for h in 0..2 {
            for l in 0..32 {
                let at = |j: usize| q[128 * h + 32 * j + l];
                let (q1, q2, q3, q4) = (at(0), at(1), at(2), at(3));
                b[64 * h + l] = (q1 & 15) | ((q3 & 15) << 4);
                b[64 * h + 32 + l] = (q2 & 15) | ((q4 & 15) << 4);
                b[128 + 32 * h + l] = (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6);
            }
        }
        for (i, &s) in si.iter().enumerate() {
            b[192 + i] = s as u8;
        }
        b[208..210].copy_from_slice(&dh.to_le_bytes());
        out.extend_from_slice(&b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant::{dequant_row, Q6_K};

    #[test]
    fn round_trip() {
        let mut s = 12345u64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.2
        };
        let x: Vec<f32> = (0..2048).map(|_| rnd()).collect();
        let mut b = vec![];
        quantize_row(&x, &mut b);
        assert_eq!(b.len(), 8 * BLOCK_BYTES);
        let mut y = vec![0f32; 2048];
        dequant_row(Q6_K, &b, &mut y);
        let (mut e2, mut x2) = (0f64, 0f64);
        for (a, b) in x.iter().zip(&y) {
            e2 += ((a - b) as f64).powi(2);
            x2 += (*a as f64).powi(2);
        }
        let rel = (e2 / x2).sqrt();
        assert!(rel < 0.018, "relative rms error {rel}");
        eprintln!("q6_k round trip: relative rms error {rel:.4}");
    }
}
