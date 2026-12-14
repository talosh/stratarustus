//! P004: the Q4 / Q5 decoders against ggml, bit for bit. `fixtures/ggml_blocks.txt` was written by ggml's own
//! `quantize_row_*_ref` / `dequantize_row_*` (`ggml-quants.c` of the pinned upstream, MIT, The ggml authors; built
//! without FMA contraction): "<type id> <name> <case> <bytes of 256 weights, hex> <their f32 bits, hex>". Case "random"
//! is random bytes (every scale, min and code pattern) with finite f16 scales.
use wm_cpu::dequant::{dequant_row, row_bytes};

#[test]
fn decoders_match_ggml_bits() {
    let mut seen = vec![];
    for line in include_str!("fixtures/ggml_blocks.txt").lines() {
        let f: Vec<&str> = line.split(' ').collect();
        let (ty, what) = (f[0].parse::<u32>().unwrap(), format!("{} {}", f[1], f[2]));
        let b: Vec<u8> = (0..f[3].len() / 2).map(|i| u8::from_str_radix(&f[3][2 * i..2 * i + 2], 16).unwrap()).collect();
        let want: Vec<u32> = (0..256).map(|i| u32::from_str_radix(&f[4][8 * i..8 * i + 8], 16).unwrap()).collect();
        assert_eq!(b.len(), row_bytes(ty, 256), "{what}: block size");
        let g = wm_core::ggml::GgmlType::from_id(ty).unwrap();
        assert_eq!((g.name(), g.bytes_for(256)), (f[1], Some(b.len() as u64)), "{what}: wm-core's table");
        let mut y = vec![0f32; 256];
        dequant_row(ty, &b, &mut y);
        for (i, (y, w)) in y.iter().zip(&want).enumerate() {
            assert_eq!(y.to_bits(), *w, "{what}: weight {i}: {y} vs ggml {}", f32::from_bits(*w));
        }
        seen.push(ty);
    }
    assert_eq!(seen.len(), 14);
}
