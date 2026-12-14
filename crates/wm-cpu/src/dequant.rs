//! Scalar row dequantisation for the types the Qwen4 GGUFs use: F32, F16, BF16, Q8_0, Q6_K, and for the Q4 / Q5 files
//! (branch p40) Q4_K, Q5_K and the 32-weight types of their host-side tables (token_embd, PLE). These are the reference
//! decoders: plain, unvectorised, written from ggml's definitions. M4 SIMD kernels and GPU kernels test against them.
//! `tests/ggml_fixtures.rs` holds the Q4 / Q5 decoders to ggml's own output, bit for bit.
use crate::q45_k::{self, Q4K_BLOCK, Q5K_BLOCK};
use crate::q8_0::f16_to_f32;

/// ggml type ids (ggml.h).
pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_0: u32 = 2;
pub const Q4_1: u32 = 3;
pub const Q5_0: u32 = 6;
pub const Q5_1: u32 = 7;
pub const Q8_0: u32 = 8;
pub const Q4_K: u32 = 12;
pub const Q5_K: u32 = 13;
pub const Q6_K: u32 = 14;
pub const IQ4_NL: u32 = 20;
pub const BF16: u32 = 30;

/// Q6_K: blocks of 256 = ql[128] (low 4 bits) + qh[64] (high 2 bits) + scales[16] (i8, one per 16) + d (f16).
pub const Q6K_BLOCK: usize = 210;

/// The 16 levels of IQ4_NL (ggml `kvalues_iq4nl`).
const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// (weights per block, bytes per block) for a supported type.
pub fn block_shape(ty: u32) -> Option<(usize, usize)> {
    Some(match ty {
        F32 => (1, 4),
        F16 | BF16 => (1, 2),
        Q8_0 => (32, 34),
        Q4_0 | IQ4_NL => (32, 18),
        Q4_1 => (32, 20),
        Q5_0 => (32, 22),
        Q5_1 => (32, 24),
        Q4_K => (256, Q4K_BLOCK),
        Q5_K => (256, Q5K_BLOCK),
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

/// One 32-weight block of Q4_0, Q4_1, Q5_0, Q5_1 or IQ4_NL: d (f16), [min (f16)], [bit 4 of each code, u32], 16 bytes of
/// nibbles (low: weights 0..16, high: 16..32).
fn dequant_small_block(ty: u32, b: &[u8], y: &mut [f32]) {
    let half = |i: usize| f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]));
    let d = half(0);
    let (min, at) = if matches!(ty, Q4_1 | Q5_1) { (Some(half(2)), 4) } else { (None, 2) };
    let five = matches!(ty, Q5_0 | Q5_1);
    let (qh, qs) = if five { (u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]), &b[at + 4..]) } else { (0, &b[at..]) };
    for (n, y) in y.iter_mut().enumerate() {
        let q = (qs[n % 16] >> (4 * (n / 16))) & 15;
        let q5 = (q as u32 | (((qh >> n) & 1) << 4)) as i32;
        *y = match (ty, min) {
            (_, Some(m)) => q5 as f32 * d + m,
            (IQ4_NL, _) => d * IQ4NL[q as usize] as f32,
            (Q4_0, _) => (q5 - 8) as f32 * d,
            _ => (q5 - 16) as f32 * d,
        };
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
        Q4_K | Q5_K => {
            let five = ty == Q5_K;
            for (blk, y) in b.chunks_exact(if five { Q5K_BLOCK } else { Q4K_BLOCK }).zip(out.chunks_exact_mut(256)) {
                q45_k::dequant_block(blk, five, y);
            }
        }
        Q4_0 | Q4_1 | Q5_0 | Q5_1 | IQ4_NL => {
            for (blk, y) in b.chunks_exact(block_shape(ty).unwrap().1).zip(out.chunks_exact_mut(32)) {
                dequant_small_block(ty, blk, y);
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
