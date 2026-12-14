//! ggml Q4_K (144 bytes) and Q5_K (176 bytes): blocks of 256 = 8 sub-blocks of 32, value = d * ls * q - dmin * lm.
//!   Q4_K: d (f16), dmin (f16), scales[12], qs[128]             q in 0..15
//!   Q5_K: d (f16), dmin (f16), scales[12], qh[32], qs[128]     q in 0..31, bit 4 in qh
//! scales[12] packs eight 6-bit scales `ls` and eight 6-bit mins `lm`. For the pair of sub-blocks (2 j, 2 j + 1), weight l
//! of sub-block 2 j is the low nibble of qs[32 j + l] (bit 4: qh[l] bit 2 j) and weight l of 2 j + 1 the high nibble
//! (bit 4: qh[l] bit 2 j + 1). Both sizes are multiples of 16 bytes, so the GPU kernels read GGUF bytes as they are.
//!
//! The quantisers are for test models (branch p40, docs/p40/PLAN.md): a plain least-squares fit without an importance
//! matrix. They are not meant to match ggml's or Unsloth's quality.
use crate::q8_0::{f16_to_f32, f32_to_f16};

pub const Q4K_BLOCK: usize = 144;
pub const Q5K_BLOCK: usize = 176;

/// The eight (scale, min) pairs of a block's 12 packed bytes.
pub fn unpack_scales(s: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut sc, mut mn) = ([0u8; 8], [0u8; 8]);
    for j in 0..4 {
        sc[j] = s[j] & 63;
        mn[j] = s[j + 4] & 63;
        sc[j + 4] = (s[j + 8] & 15) | ((s[j] >> 6) << 4);
        mn[j + 4] = (s[j + 8] >> 4) | ((s[j + 4] >> 6) << 4);
    }
    (sc, mn)
}

fn pack_scales(sc: &[u8; 8], mn: &[u8; 8]) -> [u8; 12] {
    let mut s = [0u8; 12];
    for j in 0..4 {
        s[j] = sc[j] | ((sc[j + 4] >> 4) << 6);
        s[j + 4] = mn[j] | ((mn[j + 4] >> 4) << 6);
        s[j + 8] = (sc[j + 4] & 15) | ((mn[j + 4] & 15) << 4);
    }
    s
}

/// Decode one block; `five`: Q5_K, else Q4_K. Same operations in the same order as ggml, so the same bits.
pub fn dequant_block(b: &[u8], five: bool, y: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
    let (sc, mn) = unpack_scales(&b[4..16]);
    let (qh, qs) = if five { (&b[16..48], &b[48..176]) } else { (&b[16..16], &b[16..144]) };
    for (sb, y) in y.chunks_exact_mut(32).enumerate() {
        let (d1, m1) = (d * sc[sb] as f32, dmin * mn[sb] as f32);
        for (l, y) in y.iter_mut().enumerate() {
            let mut q = (qs[32 * (sb / 2) + l] >> (4 * (sb & 1))) & 15;
            if five {
                q |= ((qh[l] >> sb) & 1) << 4;
            }
            *y = d1 * q as f32 - m1;
        }
    }
}

/// (scale, min) >= 0 with x ~ scale * q - min, q in 0..=nmax: least squares from a few starting scales.
fn fit(x: &[f32], nmax: f32) -> (f32, f32) {
    let lo = x.iter().fold(0f32, |a, &v| a.min(v));
    let hi = x.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v));
    if hi <= lo {
        return (0.0, -lo);
    }
    let mut best = (f32::INFINITY, 0.0, 0.0);
    for i in 0..12 {
        let (mut s, mut m) = ((hi - lo) / (nmax + 0.1 * i as f32 - 0.5), -lo);
        for _ in 0..2 {
            let (mut sq, mut sqq, mut sx, mut sxq) = (0f32, 0f32, 0f32, 0f32);
            let mut err = 0f32;
            for &v in x {
                let q = ((v + m) / s).round().clamp(0.0, nmax);
                let e = s * q - m - v;
                err += e * e;
                sq += q;
                sqq += q * q;
                sx += v;
                sxq += v * q;
            }
            if err < best.0 {
                best = (err, s, m);
            }
            let n = x.len() as f32;
            let det = n * sqq - sq * sq;
            if det <= 0.0 {
                break;
            }
            let mut s2 = (n * sxq - sx * sq) / det;
            let mut m2 = (sq * sxq - sqq * sx) / det;
            if m2 < 0.0 {
                // the format has no positive offset
                m2 = 0.0;
                s2 = sxq / sqq;
            }
            if s2 <= 0.0 || !s2.is_finite() {
                break;
            }
            (s, m) = (s2, m2);
        }
    }
    (best.1, best.2)
}

/// Quantise one row (length a multiple of 256) into Q4_K or Q5_K blocks, appended to `out`.
pub fn quantize_row(x: &[f32], five: bool, out: &mut Vec<u8>) {
    assert_eq!(x.len() % 256, 0);
    let nmax = if five { 31.0 } else { 15.0 };
    for blk in x.chunks_exact(256) {
        let (mut s, mut m) = ([0f32; 8], [0f32; 8]);
        for (j, sb) in blk.chunks_exact(32).enumerate() {
            (s[j], m[j]) = fit(sb, nmax);
        }
        let code = |v: &[f32; 8]| -> (u16, [u8; 8]) {
            let h = f32_to_f16(v.iter().fold(0f32, |a, &b| a.max(b)) / 63.0);
            let d = f16_to_f32(h);
            let mut c = [0u8; 8];
            if d > 0.0 {
                for (c, &v) in c.iter_mut().zip(v) {
                    *c = (v / d).round().clamp(0.0, 63.0) as u8;
                }
            }
            (h, c)
        };
        let ((hd, sc), (hm, mn)) = (code(&s), code(&m));
        let (d, dmin) = (f16_to_f32(hd), f16_to_f32(hm));
        let mut qh = [0u8; 32];
        let mut qs = [0u8; 128];
        for (sb, xs) in blk.chunks_exact(32).enumerate() {
            let (d1, m1) = (d * sc[sb] as f32, dmin * mn[sb] as f32);
            for (l, &v) in xs.iter().enumerate() {
                let q = if d1 > 0.0 { ((v + m1) / d1).round().clamp(0.0, nmax) as u8 } else { 0 };
                qs[32 * (sb / 2) + l] |= (q & 15) << (4 * (sb & 1));
                qh[l] |= (q >> 4) << sb;
            }
        }
        out.extend_from_slice(&hd.to_le_bytes());
        out.extend_from_slice(&hm.to_le_bytes());
        out.extend_from_slice(&pack_scales(&sc, &mn));
        if five {
            out.extend_from_slice(&qh);
        }
        out.extend_from_slice(&qs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_round_trip() {
        let sc = [0, 63, 17, 32, 48, 1, 62, 33];
        let mn = [63, 0, 5, 16, 15, 47, 31, 60];
        assert_eq!(unpack_scales(&pack_scales(&sc, &mn)), (sc, mn));
    }

    #[test]
    fn quantiser_round_trip() {
        let mut s = 777u64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.2
        };
        let x: Vec<f32> = (0..2048).map(|_| rnd()).collect();
        // uniform noise over 2 A, n levels: rms error = step / sqrt(12), relative 1 / (n - 1) of the range
        for (five, size, limit) in [(false, Q4K_BLOCK, 0.075), (true, Q5K_BLOCK, 0.038)] {
            let mut b = vec![];
            quantize_row(&x, five, &mut b);
            assert_eq!(b.len(), 8 * size);
            let (mut e2, mut x2) = (0f64, 0f64);
            for (b, x) in b.chunks_exact(size).zip(x.chunks_exact(256)) {
                let mut y = [0f32; 256];
                dequant_block(b, five, &mut y);
                for (a, b) in x.iter().zip(&y) {
                    e2 += ((a - b) as f64).powi(2);
                    x2 += (*a as f64).powi(2);
                }
            }
            let rel = (e2 / x2).sqrt();
            eprintln!("Q{}_K round trip: relative rms error {rel:.4}", 4 + five as u8);
            assert!(rel < limit, "five = {five}: relative rms error {rel}");
        }
    }

    #[test]
    fn degenerate_rows() {
        // all zero, constant positive, constant negative: finite, and exact where the format can say it
        for (v, tol) in [(0f32, 0f32), (0.25, 0.01), (-0.25, 0.01)] {
            for five in [false, true] {
                let mut b = vec![];
                quantize_row(&[v; 256], five, &mut b);
                let mut y = [0f32; 256];
                dequant_block(&b, five, &mut y);
                assert!(y.iter().all(|y| (y - v).abs() <= tol), "{v} five = {five}: {}", y[0]);
            }
        }
    }
}
