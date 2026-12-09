//! ggml tensor types: id, name, block shape. Values from ggml `ggml.h` / `ggml.c` type_traits.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GgmlType {
    pub id: u32,
    name: &'static str,
    /// elements per block
    pub block: u64,
    /// bytes per block
    pub block_bytes: u64,
}

const TABLE: &[(u32, &str, u64, u64)] = &[
    (0, "F32", 1, 4),
    (1, "F16", 1, 2),
    (2, "Q4_0", 32, 18),
    (3, "Q4_1", 32, 20),
    (6, "Q5_0", 32, 22),
    (7, "Q5_1", 32, 24),
    (8, "Q8_0", 32, 34),
    (9, "Q8_1", 32, 36),
    (10, "Q2_K", 256, 84),
    (11, "Q3_K", 256, 110),
    (12, "Q4_K", 256, 144),
    (13, "Q5_K", 256, 176),
    (14, "Q6_K", 256, 210),
    (15, "Q8_K", 256, 292),
    (16, "IQ2_XXS", 256, 66),
    (17, "IQ2_XS", 256, 74),
    (18, "IQ3_XXS", 256, 98),
    (19, "IQ1_S", 256, 50),
    (20, "IQ4_NL", 32, 18),
    (21, "IQ3_S", 256, 110),
    (22, "IQ2_S", 256, 82),
    (23, "IQ4_XS", 256, 136),
    (24, "I8", 1, 1),
    (25, "I16", 1, 2),
    (26, "I32", 1, 4),
    (27, "I64", 1, 8),
    (28, "F64", 1, 8),
    (29, "IQ1_M", 256, 56),
    (30, "BF16", 1, 2),
    (34, "TQ1_0", 256, 54),
    (35, "TQ2_0", 256, 66),
    (39, "MXFP4", 32, 17),
];

impl GgmlType {
    pub fn from_id(id: u32) -> Option<Self> {
        TABLE
            .iter()
            .find(|e| e.0 == id)
            .map(|&(id, name, block, block_bytes)| GgmlType {
                id,
                name,
                block,
                block_bytes,
            })
    }
    pub fn name(&self) -> &'static str {
        self.name
    }
    /// Bytes for `n` elements, or None if `n` is not a whole number of blocks.
    pub fn bytes_for(&self, n: u64) -> Option<u64> {
        (n % self.block == 0).then(|| n / self.block * self.block_bytes)
    }
    pub fn bits_per_weight(&self) -> f64 {
        self.block_bytes as f64 * 8.0 / self.block as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sizes() {
        let q8 = GgmlType::from_id(8).unwrap();
        assert_eq!(q8.bytes_for(2048 * 512), Some(2048 * 512 / 32 * 34));
        assert_eq!(q8.bytes_for(33), None);
        assert!((GgmlType::from_id(14).unwrap().bits_per_weight() - 6.5625).abs() < 1e-9);
        assert!(GgmlType::from_id(4).is_none());
    }
}
