//! Scalar row dequantisation for the types the Qwen4 GGUFs use (F32, F16, BF16, Q8_0, Q6_K). These are the reference
//! decoders: plain, unvectorised, written from ggml's definitions. M4 SIMD kernels and GPU kernels test against them.
use crate::q8_0::f16_to_f32;

/// ggml type ids (ggml.h).
pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q8_0: u32 = 8;
pub const Q6_K: u32 = 14;
pub const BF16: u32 = 30;

/// Q6_K: blocks of 256 = ql[128] (low 4 bits) + qh[64] (high 2 bits) + scales[16] (i8, one per 16) + d (f16).
pub const Q6K_BLOCK: usize = 210;

/// (weights per block, bytes per block) for a supported type.
pub fn block_shape(ty: u32) -> Option<(usize, usize)> {
    Some(match ty {
        F32 => (1, 4),
        F16 | BF16 => (1, 2),
        Q8_0 => (32, 34),
        Q6_K => (256, Q6K_BLOCK),
        _ => return None,
    })
}

/// Bytes of one row of `k` weights.
pub fn row_bytes(ty: u32, k: usize) -> usize {
    let (w, b) = block_shape(ty).expect("unsupported ggml type");
    assert!(k % w == 0, "row length {k} not a multiple of the block size {w}");
    k / w * b
}

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

fn dequant_q6_k_block(b: &[u8], y: &mut [f32]) {
    let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
    let d = f16_to_f32(u16::from_le_bytes([b[208], b[209]]));
    for n in 0..2 {
        let (ql, qh, sc, y) = (&ql[64 * n..], &qh[32 * n..], &sc[8 * n..], &mut y[128 * n..]);
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
            y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
            y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
            y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
        }
    }
}

/// Dequantise one row (`out.len()` weights) from its bytes.
pub fn dequant_row(ty: u32, b: &[u8], out: &mut [f32]) {
    let k = out.len();
    debug_assert_eq!(b.len(), row_bytes(ty, k));
    match ty {
        F32 => {
            for (o, c) in out.iter_mut().zip(b.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        F16 => {
            for (o, c) in out.iter_mut().zip(b.chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        BF16 => {
            for (o, c) in out.iter_mut().zip(b.chunks_exact(2)) {
                *o = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        Q8_0 => {
            for (blk, y) in b.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for i in 0..32 {
                    y[i] = d * (blk[2 + i] as i8) as f32;
                }
            }
        }
        Q6_K => {
            for (blk, y) in b.chunks_exact(Q6K_BLOCK).zip(out.chunks_exact_mut(256)) {
                dequant_q6_k_block(blk, y);
            }
        }
        _ => panic!("unsupported ggml type {ty}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q6_k_known_block() {
        // d = 1.0 (f16 0x3c00), all scales 1, ql = 0x21 (low nibble 1, high nibble 2), qh = 0b11_10_01_00:
        // q1 = 1 | 0<<4 = 1, q2 = 1 | 1<<4 = 17, q3 = 2 | 2<<4 = 34, q4 = 2 | 3<<4 = 50; minus 32 each.
        let mut b = vec![0u8; Q6K_BLOCK];
        b[0..128].fill(0x21);
        b[128..192].fill(0b1110_0100);
        b[192..208].fill(1);
        b[208] = 0x00;
        b[209] = 0x3c;
        let mut y = vec![0f32; 256];
        dequant_row(Q6_K, &b, &mut y);
        for n in 0..2 {
            assert_eq!(y[128 * n], -31.0);
            assert_eq!(y[128 * n + 32], -15.0);
            assert_eq!(y[128 * n + 64], 2.0);
            assert_eq!(y[128 * n + 96], 18.0);
        }
    }

    #[test]
    fn bf16_roundtrip() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc000), -2.0);
    }
}
