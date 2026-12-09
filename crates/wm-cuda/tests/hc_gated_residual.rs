//! L0: fused GatedResidual kernels vs the f64 HF-formula reference (wm-cpu::hc). Needs WM_GPU_TESTS=1.
//! The kernels quantise n and t to int8 per 32-block (as upstream's Q8 HC read does), so the bound is a quantisation
//! bound, not float round-off.
use wm_cpu::{hc, q8_0};
use wm_cuda::*;

fn rng(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}
fn quant(rows: usize, k: usize, scale: f32, seed: &mut u64) -> Vec<u8> {
    let mut out = vec![];
    for _ in 0..rows {
        let r: Vec<f32> = (0..k).map(|_| rng(seed) * scale).collect();
        q8_0::quantize_row(&r, &mut out);
    }
    out
}
fn stats(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut d2, mut a2, mut ab, mut b2) = (0f64, 0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as f64, y as f64);
        d2 += (x - y) * (x - y);
        a2 += x * x;
        b2 += y * y;
        ab += x * y;
    }
    ((d2 / a2).sqrt(), ab / (a2.sqrt() * b2.sqrt()))
}

struct Case {
    norm: Vec<f32>,
    down: Vec<u8>,
    up: Vec<u8>,
    inj: Vec<u8>,
}
fn case(seed: &mut u64) -> Case {
    Case {
        norm: (0..hc::H).map(|_| 1.0 + rng(seed) * 0.2).collect(),
        // ~ 1/sqrt(K) so pre-activations are O(1)
        down: quant(hc::R, hc::H, 2.0 / (hc::H as f32).sqrt(), seed),
        up: quant(hc::H, hc::R, 4.0 / (hc::R as f32).sqrt(), seed),
        inj: quant(hc::HC, hc::H, 2.0 / (hc::H as f32).sqrt(), seed),
    }
}

#[test]
fn gated_residual_matches_reference() {
    let Some(dev) = gpu_tests_enabled() else {
        eprintln!("skipped: set WM_GPU_TESTS=1");
        return;
    };
    set_device(dev).unwrap();
    let mut seed = 11u64;
    let c = case(&mut seed);
    let w = hc::GrWeights {
        norm: &c.norm,
        down: &c.down,
        up: &c.up,
        inject: Some(&c.inj),
        eps: 1e-6,
    };
    let (dn, dd, du, di) = (
        DeviceBuffer::from_slice(&c.norm).unwrap(),
        DeviceBuffer::from_slice(&c.down).unwrap(),
        DeviceBuffer::from_slice(&c.up).unwrap(),
        DeviceBuffer::from_slice(&c.inj).unwrap(),
    );
    let mut sc = HcScratch::new().unwrap();
    for t in 1..=4 {
        // residual streams with different scales per stream, like a real hyper-connection state
        let h: Vec<f32> = (0..t * hc::H)
            .map(|i| rng(&mut seed) * (1.0 + ((i / hc::D) % 4) as f32))
            .collect();
        let (xr, ir) = hc::gated_residual_ref(&w, &h, t);
        let dh = DeviceBuffer::from_slice(&h).unwrap();
        let mut dx = DeviceBuffer::<f32>::new(t * hc::D).unwrap();
        hc_gated_residual(&dh, &dn, &dd, &du, Some(&di), &mut sc, &mut dx, t, 1e-6).unwrap();
        let x = dx.to_vec().unwrap();
        let inj = sc.inj.to_vec().unwrap();
        let (ex, cx) = stats(&xr, &x);
        let (ei, _) = stats(&ir, &inj[..t * 4]);
        eprintln!("T={t}: x rel L2 {ex:.2e} cos {cx:.6}, inj rel L2 {ei:.2e}");
        assert!(ex < 1e-2 && cx > 0.9999, "x: rel L2 {ex:e}, cos {cx}");
        assert!(ei < 1e-2, "inj: rel L2 {ei:e}");
    }
}

#[test]
fn gated_residual_bandwidth() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    set_device(dev).unwrap();
    let mut seed = 3u64;
    let c = case(&mut seed);
    let bytes = (c.down.len() + c.up.len() + c.inj.len()) as f64;
    let (dn, dd, du, di) = (
        DeviceBuffer::from_slice(&c.norm).unwrap(),
        DeviceBuffer::from_slice(&c.down).unwrap(),
        DeviceBuffer::from_slice(&c.up).unwrap(),
        DeviceBuffer::from_slice(&c.inj).unwrap(),
    );
    let mut sc = HcScratch::new().unwrap();
    for t in 1..=4 {
        let dh = DeviceBuffer::from_slice(&vec![0.5f32; t * hc::H]).unwrap();
        let mut dx = DeviceBuffer::<f32>::new(t * hc::D).unwrap();
        let ms = time_ms(50, || {
            hc_gated_residual(&dh, &dn, &dd, &du, Some(&di), &mut sc, &mut dx, t, 1e-6)
        })
        .unwrap();
        eprintln!(
            "hc GatedResidual T={t}: {:6.1} us for {:.2} MB of weights = {:4.0} GB/s",
            ms * 1e3,
            bytes / 1e6,
            bytes / ms as f64 / 1e6
        );
    }
}

/// As gated_residual_bandwidth, but rotating over 16 weight sets (72 MB, 36x the 2 MB L2): every call reads cold
/// weights, as one layer's GatedResidual does inside a decode step. Same method as upstream's fused_gr_bench cold sets.
#[test]
fn gated_residual_bandwidth_cold() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    set_device(dev).unwrap();
    const SETS: usize = 16;
    let mut seed = 9u64;
    let sets: Vec<_> = (0..SETS)
        .map(|_| {
            let c = case(&mut seed);
            (
                DeviceBuffer::from_slice(&c.norm).unwrap(),
                DeviceBuffer::from_slice(&c.down).unwrap(),
                DeviceBuffer::from_slice(&c.up).unwrap(),
                DeviceBuffer::from_slice(&c.inj).unwrap(),
                (c.down.len() + c.up.len() + c.inj.len()) as f64,
            )
        })
        .collect();
    let mut sc = HcScratch::new().unwrap();
    for t in 1..=4 {
        let dh = DeviceBuffer::from_slice(&vec![0.5f32; t * hc::H]).unwrap();
        let mut dx = DeviceBuffer::<f32>::new(t * hc::D).unwrap();
        let mut k = 0usize;
        let ms = time_ms(64, || {
            let (dn, dd, du, di, _) = &sets[k % SETS];
            k += 1;
            hc_gated_residual(&dh, dn, dd, du, Some(di), &mut sc, &mut dx, t, 1e-6)
        })
        .unwrap();
        let bytes = sets[0].4;
        eprintln!(
            "hc GatedResidual cold T={t}: {:6.1} us for {:.2} MB of weights = {:4.0} GB/s",
            ms * 1e3,
            bytes / 1e6,
            bytes / ms as f64 / 1e6
        );
    }
}

/// L0 on real weights: blk.<L>.hc_attn_* and output_hc_* (no inject) from the GGUF in WM_GGUF, against the reference.
/// Catches layout and convention errors that synthetic weights share with the reference (e.g. the folded +1 gamma).
#[test]
fn gated_residual_real_weights() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    let Ok(path) = std::env::var("WM_GGUF") else {
        eprintln!("skipped: set WM_GGUF=<qwen4 trunk gguf>");
        return;
    };
    set_device(dev).unwrap();
    let g = wm_core::gguf::GgufFile::open(&path).unwrap();
    let f32s = |b: &[u8]| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let get = |n: &str| g.tensor_data(g.tensor(n).unwrap_or_else(|| panic!("missing {n}")));
    let mut sc = HcScratch::new().unwrap();
    let mut seed = 5u64;
    for (pre, has_inj) in [("blk.0.hc_attn", true), ("blk.20.hc_ffn", true), ("blk.39.hc_attn", true), ("output_hc", false)] {
        let norm = f32s(get(&format!("{pre}_norm.weight")));
        let (down, up) = (get(&format!("{pre}_down.weight")), get(&format!("{pre}_up.weight")));
        let inj = has_inj.then(|| get(&format!("{pre}_inject.weight")));
        let w = hc::GrWeights { norm: &norm, down, up, inject: inj, eps: 1e-6 };
        let (dn, dd, du) = (
            DeviceBuffer::from_slice(&norm).unwrap(),
            DeviceBuffer::from_slice(down).unwrap(),
            DeviceBuffer::from_slice(up).unwrap(),
        );
        let di = inj.map(|b| DeviceBuffer::from_slice(b).unwrap());
        let bytes = (down.len() + up.len() + inj.map_or(0, |b| b.len())) as f64;
        for t in [1, 3] {
            let h: Vec<f32> = (0..t * hc::H).map(|i| rng(&mut seed) * (1.0 + ((i / hc::D) % 4) as f32)).collect();
            let (xr, ir) = hc::gated_residual_ref(&w, &h, t);
            let dh = DeviceBuffer::from_slice(&h).unwrap();
            let mut dx = DeviceBuffer::<f32>::new(t * hc::D).unwrap();
            hc_gated_residual(&dh, &dn, &dd, &du, di.as_ref(), &mut sc, &mut dx, t, 1e-6).unwrap();
            let (ex, cx) = stats(&xr, &dx.to_vec().unwrap());
            let ms = time_ms(50, || hc_gated_residual(&dh, &dn, &dd, &du, di.as_ref(), &mut sc, &mut dx, t, 1e-6)).unwrap();
            let mut line = format!("{pre:14} T={t}: x rel L2 {ex:.2e} cos {cx:.6}");
            if has_inj {
                let (ei, _) = stats(&ir, &sc.inj.to_vec().unwrap()[..t * 4]);
                line += &format!(", inj rel L2 {ei:.2e}");
                assert!(ei < 1e-2, "{pre} inj: rel L2 {ei:e}");
            }
            eprintln!("{line}; {:5.1} us = {:4.0} GB/s", ms * 1e3, bytes / ms as f64 / 1e6);
            assert!(ex < 2e-2 && cx > 0.9998, "{pre} x: rel L2 {ex:e}, cos {cx}");
        }
    }
}
