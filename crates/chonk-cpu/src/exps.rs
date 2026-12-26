//! An expert's exponents in two bits each (NM71). A block of 32 weights has a power of two as its scale, and the blocks of one row lie within a factor of 8 of each other: a row
//! keeps its largest exponent, a block how far below that it is. No weight changes. [`INFO`] bytes stand behind the codes of the part of W1 or W2 that one card holds
//! ([`FF`] inner values):
//! - W1, 2048 rows of 24 blocks: 8 bytes a row (little endian): the largest exponent, then two bits a block.
//! - W2, 768 rows of 64 blocks: the rows' largest exponents, a byte each. Then the blocks by groups of 32 columns, [`STEP`] bytes each: 32 rows are 8 bytes, of which byte 2 k
//!   has rows 4 k .. 4 k + 3 and byte 2 k + 1 rows 16 + 4 k .. (a card's lane reads both at once). In a few experts some blocks are further away. They are listed behind that:
//!   a bit for every group that has any (8 bytes), their number, 4 bytes of nothing, then row | group << 10 | distance << 16 for each.
use crate::cols::ROWS;

/// Inner values of an expert on one card.
pub const FF: usize = 2048;
pub const INFO: usize = 8 * FF + ROWS;
pub(crate) const STEP: usize = ROWS / 4;
/// Where W2's list starts.
pub(crate) const LIST: usize = ROWS + FF / 32 * STEP;
/// Blocks it has room for.
pub const ROOM: usize = (INFO - LIST - 16) / 4;

/// Exponents `e(row, block)` of W1 on one card, `None` for a block of zeros.
pub fn rows(e: impl Fn(usize, usize) -> Option<u8>, out: &mut [u8]) -> Result<(), String> {
    assert!(out.len() == INFO);
    out.fill(0);
    for (r, o) in out[..8 * FF].chunks_exact_mut(8).enumerate() {
        let v: [Option<u8>; ROWS / 32] = std::array::from_fn(|b| e(r, b));
        let top = v.iter().flatten().max().copied().unwrap_or(0);
        let mut w = top as u64;
        for (b, v) in v.iter().enumerate() {
            let d = v.map_or(0, |v| top - v);
            if d > 3 {
                return Err(format!("row {r} of W1 has blocks whose scales differ by 2^{d}, two bits an exponent hold 2^3"));
            }
            w |= (d as u64) << (8 + 2 * b);
        }
        o.copy_from_slice(&w.to_le_bytes());
    }
    Ok(())
}
/// Exponents `e(row, group)` of W2 on one card.
pub fn cols(e: impl Fn(usize, usize) -> Option<u8>, out: &mut [u8]) -> Result<(), String> {
    assert!(out.len() == INFO);
    out.fill(0);
    let (mut some, mut n) = (0u64, 0);
    for r in 0..ROWS {
        let top = (0..FF / 32).filter_map(|g| e(r, g)).max().unwrap_or(0);
        out[r] = top;
        for g in 0..FF / 32 {
            let d = e(r, g).map_or(0, |v| top - v);
            out[ROWS + g * STEP + r / 32 * 8 + r % 16 / 4 * 2 + r % 32 / 16] |= d.min(3) << (r % 4 * 2);
            if d > 3 {
                if n == ROOM {
                    return Err(format!("W2 has more than {ROOM} blocks whose scales are over 2^3 below their row's largest"));
                }
                out[LIST + 16 + 4 * n..][..4].copy_from_slice(&(r as u32 | (g as u32) << 10 | (d as u32) << 16).to_le_bytes());
                (some, n) = (some | 1 << g, n + 1);
            }
        }
    }
    out[LIST..][..8].copy_from_slice(&some.to_le_bytes());
    out[LIST + 8..][..4].copy_from_slice(&(n as u32).to_le_bytes());
    Ok(())
}
/// Group `g`'s 768 exponents, a byte each.
pub fn group(info: &[u8], g: usize) -> [u8; ROWS] {
    let step = &info[ROWS + g * STEP..][..STEP];
    let mut e: [u8; ROWS] = std::array::from_fn(|r| info[r] - (step[r / 32 * 8 + r % 16 / 4 * 2 + r % 32 / 16] >> (r % 4 * 2) & 3));
    let word = |at: usize| u32::from_le_bytes(info[at..][..4].try_into().unwrap());
    for v in (0..word(LIST + 8) as usize).map(|i| word(LIST + 16 + 4 * i)).filter(|v| (v >> 10 & 63) as usize == g) {
        let r = (v & 1023) as usize;
        e[r] = info[r] - (v >> 16) as u8;
    }
    e
}
#[repr(C, align(16))]
pub(crate) struct Steps(pub [[i32; 4]; 256]);
/// The four distances in a byte.
pub(crate) static STEPS: Steps = Steps({
    let mut t = [[0; 4]; 256];
    let mut i = 0;
    while i < 1024 {
        t[i / 4][i % 4] = (i / 4 >> (i % 4 * 2) & 3) as i32;
        i += 1;
    }
    t
});

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exponents_come_back() {
        let mut s = 11u64;
        let mut r = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as u32 };
        let top: Vec<u8> = (0..FF).map(|_| 100 + (r() % 40) as u8).collect();
        let d: Vec<u8> = (0..FF * 64).map(|_| (r() % 4) as u8).collect();
        let mut o = vec![0; INFO];
        rows(|r, b| (b != 7).then(|| top[r] - d[r * 24 + b]), &mut o).unwrap();
        for r in 0..FF {
            let w = u64::from_le_bytes(o[8 * r..][..8].try_into().unwrap());
            (0..24).filter(|&b| b != 7).for_each(|b| assert_eq!(w as u8 - (w >> (8 + 2 * b) & 3) as u8, top[r] - d[r * 24 + b]));
        }
        assert!(rows(|r, b| Some(if (r, b) == (5, 3) { 90 } else { 94 }), &mut o).is_err());
        // none, a few, and as many outliers as there is room for
        for far in [0, 9, ROOM] {
            let e = |r: usize, g: usize| top[r] - if (r * 64 + g) % 48 == 5 && (r * 64 + g) / 48 < far { 4 + (r % 30) as u8 } else { d[r * 64 + g] };
            cols(|r, g| Some(e(r, g)), &mut o).unwrap();
            for g in 0..64 {
                let v = group(&o, g);
                (0..ROWS).for_each(|r| assert_eq!(v[r], e(r, g), "row {r} group {g}"));
            }
        }
        assert!(cols(|r, g| Some(if (r + g) % 40 == 5 { 90 } else { 99 }), &mut o).is_err());
    }
}
