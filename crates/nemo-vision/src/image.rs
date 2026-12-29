//! A picture file to the tower's patches, as upstream nc_mmproj.hpp prepares it (commit 915679620f48): longer side at most `image_size`, each side rounded and then raised to a multiple of 28, bicubic
//! resize (a = -0.75, half-pixel centres, no anti-aliasing: the file's `bicubic_opencv`), mean and deviation from the file. Added here: transparency over white, and the token limit.

pub const PATCH: usize = 14;
const UNIT: usize = 2 * PATCH;

/// The size (width, height) a picture of `w` x `h` is read at; `max_tokens` 0: no limit but `image_size`.
pub fn target(w: usize, h: usize, image_size: usize, max_tokens: usize) -> (usize, usize) {
    let mut ratio = (w.max(h) as f64 / image_size as f64).max(1.0);
    loop {
        let side = |n: usize| ((n as f64 / ratio).round_ties_even() as usize).max(1).div_ceil(UNIT) * UNIT;
        let (dw, dh) = (side(w), side(h));
        if max_tokens == 0 || (dw / UNIT) * (dh / UNIT) <= max_tokens || (dw <= UNIT && dh <= UNIT) {
            return (dw, dh);
        }
        ratio *= (((dw / UNIT) * (dh / UNIT)) as f64 / max_tokens as f64).sqrt().max(1.005);
    }
}

fn taps(n: usize, m: usize) -> Vec<([usize; 4], [f32; 4])> {
    const A: f32 = -0.75;
    (0..m)
        .map(|i| {
            let z = (i as f64 + 0.5) * (n as f64 / m as f64) - 0.5;
            let b = z.floor() as isize;
            let x = (z - b as f64) as f32;
            let y = 1.0 - x;
            let p = std::array::from_fn(|j| (b + j as isize - 1).clamp(0, n as isize - 1) as usize);
            let w0 = A * x * y * y;
            let w1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
            let w2 = ((A + 2.0) * y - (A + 3.0)) * y * y + 1.0;
            (p, [w0, w1, w2, 1.0 - w0 - w1 - w2])
        })
        .collect()
}

/// [patches][3 * 14 * 14], patches row-major over the grid; `rgba` is h rows of w pixels.
pub fn patches(rgba: &[u8], w: usize, h: usize, dw: usize, dh: usize, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let rgb: Vec<[f32; 3]> = rgba
        .chunks_exact(4)
        .map(|p| {
            let a = p[3] as u32;
            std::array::from_fn(|c| ((p[c] as u32 * a + 255 * (255 - a) + 127) / 255) as f32)
        })
        .collect();
    let (tx, ty) = (taps(w, dw), taps(h, dh));
    // along x first, then y: the same sum as the 4 x 4 kernel
    let mut mid = vec![[0f32; 3]; dw * h];
    for y in 0..h {
        for (x, (p, k)) in tx.iter().enumerate() {
            mid[y * dw + x] = std::array::from_fn(|c| (0..4).map(|i| rgb[y * w + p[i]][c] * k[i]).sum());
        }
    }
    let (gw, gh) = (dw / PATCH, dh / PATCH);
    let mut out = vec![0f32; gw * gh * 3 * PATCH * PATCH];
    for y in 0..dh {
        let (p, k) = &ty[y];
        for x in 0..dw {
            let at = ((y / PATCH) * gw + x / PATCH) * 3 * PATCH * PATCH;
            for c in 0..3 {
                let v: f32 = (0..4).map(|j| mid[p[j] * dw + x][c] * k[j]).sum();
                out[at + (c * PATCH + y % PATCH) * PATCH + x % PATCH] = (v / 255.0 - mean[c]) / std[c];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert_eq!(target(1540, 1540, 1540, 0), (1540, 1540));
        assert_eq!(target(1, 1, 1540, 1024), (28, 28));
        assert_eq!(target(4000, 3000, 1540, 0), (1540, 1176));
        for (w, h) in [(4000, 3000), (1920, 1080), (300, 9000), (9000, 40)] {
            let (dw, dh) = target(w, h, 1540, 1024);
            assert!(dw % 28 == 0 && dh % 28 == 0 && (dw / 28) * (dh / 28) <= 1024, "{w}x{h} -> {dw}x{dh}");
        }
    }

    #[test]
    fn same_size_is_a_copy() {
        let (w, h) = (28, 28);
        let rgba: Vec<u8> = (0..w * h).flat_map(|i| [(i % 251) as u8, 7, 200, 255]).collect();
        let p = patches(&rgba, w, h, w, h, [0.0; 3], [1.0; 3]);
        // patch 1 starts at column 14 of row 0
        assert!((p[3 * 196] - 14.0 / 255.0).abs() < 1e-6 && (p[196] - 7.0 / 255.0).abs() < 1e-6);
    }
}
