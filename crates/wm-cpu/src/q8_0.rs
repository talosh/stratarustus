//! ggml Q8_0: blocks of 32 weights = f16 scale `d` + 32 x i8. Value = d * q.

pub const QK: usize = 32;
pub const BLOCK_BYTES: usize = 34;

/// IEEE half -> f32 (no `half` crate: keep the dependency set minimal).
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            // subnormal: normalise
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xff << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// f32 -> IEEE half, round to nearest even (finite inputs within half range).
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7f_ffff;
    if e >= 31 {
        return s | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return s;
        }
        let m = m | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let r = m & ((1 << shift) - 1);
        let mut v = m >> shift;
        if r > half || (r == half && v & 1 == 1) {
            v += 1;
        }
        return s | v as u16;
    }
    let mut v = ((e as u32) << 10) | (m >> 13);
    let r = m & 0x1fff;
    if r > 0x1000 || (r == 0x1000 && v & 1 == 1) {
        v += 1;
    }
    s | v as u16
}

/// Quantize one row (len multiple of 32) the way ggml's reference does: d = amax / 127, q = round(x / d).
pub fn quantize_row(x: &[f32], out: &mut Vec<u8>) {
    assert_eq!(x.len() % QK, 0);
    for blk in x.chunks_exact(QK) {
        let amax = blk.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend(f32_to_f16(d).to_le_bytes());
        for &v in blk {
            out.push((v * id).round() as i8 as u8);
        }
    }
}

pub fn dequantize_row(b: &[u8], n: usize) -> Vec<f32> {
    let mut y = Vec::with_capacity(n);
    for blk in b.chunks_exact(BLOCK_BYTES).take(n / QK) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        y.extend(blk[2..].iter().map(|&q| d * (q as i8) as f32));
    }
    y
}

/// Reference matvec, f64 accumulation: y[t][r] = sum_k W[r][k] * x[t][k]. W is `rows` Q8_0 rows of `k` weights.
pub fn matvec_ref(w: &[u8], rows: usize, k: usize, x: &[f32], t: usize) -> Vec<f32> {
    let rb = k / QK * BLOCK_BYTES;
    let mut y = vec![0f32; t * rows];
    for r in 0..rows {
        let wr = dequantize_row(&w[r * rb..(r + 1) * rb], k);
        for tt in 0..t {
            let xs = &x[tt * k..(tt + 1) * k];
            y[tt * rows + r] = wr
                .iter()
                .zip(xs)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum::<f64>() as f32;
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn f16_roundtrip() {
        for &v in &[0.0f32, 1.0, -2.5, 0.000061035156, 65504.0, 1e-7, 0.33333334] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!(
                (back - v).abs() <= v.abs() * 1e-3 + 6e-8,
                "{v} -> {h:#x} -> {back}"
            );
        }
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f16_to_f32(0x3555), 0.333251953125);
    }
    #[test]
    fn quant_dequant() {
        let x: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) / 10.0).collect();
        let mut b = vec![];
        quantize_row(&x, &mut b);
        assert_eq!(b.len(), 2 * BLOCK_BYTES);
        let y = dequantize_row(&b, 64);
        for (a, c) in x.iter().zip(&y) {
            assert!((a - c).abs() < 0.02);
        }
    }
}
