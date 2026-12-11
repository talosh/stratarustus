//! L0: fused GatedResidual kernels vs the f64 HF-formula reference (wm-cpu::hc). Needs WM_GPU_TESTS=1.
//! The kernels quantise n and t to int8 per 32-block (as upstream's Q8 HC read does), so the bound is a quantisation
//! bound, not float round-off.
use wm_cpu::{hc, q8_0};
use wm_cuda::*;

/// The gated-residual kernels keep their pre-pass scratch in a per-device global (one per stream slot), so the
/// tests of this file must not run concurrently on one device.
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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

/// E048: planar W_down / W_up give the same bits as the native layout (partials, rstd, inj, x) on real weights,
/// T = 1..4, with and without inject; then cold timing rotating through every layer's attn and ffn GatedResidual
/// (80 distinct weight sets, 352 MB: no L2 reuse), interleaved native / planar.
#[test]
fn gated_residual_planes_bit_identical_and_cold_time() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
    let bits = |v: Vec<f32>| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    struct W {
        n: DeviceBuffer<f32>,
        d: DeviceBuffer<u8>,
        u: DeviceBuffer<u8>,
        dp: DeviceBuffer<u8>,
        up: DeviceBuffer<u8>,
        i: Option<DeviceBuffer<u8>>,
    }
    let mut ws = vec![];
    let mut names: Vec<String> = (0..40).flat_map(|l| [format!("blk.{l}.hc_attn"), format!("blk.{l}.hc_ffn")]).collect();
    names.push("output_hc".into());
    for pre in &names {
        let (down, up) = (get(&format!("{pre}_down.weight")), get(&format!("{pre}_up.weight")));
        ws.push(W {
            n: DeviceBuffer::from_slice(&f32s(get(&format!("{pre}_norm.weight")))).unwrap(),
            d: DeviceBuffer::from_slice(down).unwrap(),
            u: DeviceBuffer::from_slice(up).unwrap(),
            dp: DeviceBuffer::from_slice(&q8_planes_pack(down)).unwrap(),
            up: DeviceBuffer::from_slice(&q8_planes_pack(up)).unwrap(),
            i: g.tensor(&format!("{pre}_inject.weight")).map(|t| DeviceBuffer::from_slice(g.tensor_data(t)).unwrap()),
        });
    }
    let mut seed = 9u64;
    let (mut s0, mut s1) = (HcScratch::new().unwrap(), HcScratch::new().unwrap());
    for (wi, w) in ws.iter().enumerate().filter(|(i, _)| [0usize, 1, 41, 79, 80].contains(i)) {
        for t in 1..=4 {
            let h: Vec<f32> = (0..t * hc::H).map(|i| rng(&mut seed) * (1.0 + ((i / hc::D) % 4) as f32)).collect();
            let dh = DeviceBuffer::from_slice(&h).unwrap();
            let (mut x0, mut x1) = (DeviceBuffer::<f32>::new(t * hc::D).unwrap(), DeviceBuffer::<f32>::new(t * hc::D).unwrap());
            hc_gated_residual_p(&dh, &w.n, &w.d, &w.u, w.i.as_ref(), &mut s0, &mut x0, t, 1e-6, false).unwrap();
            hc_gated_residual_p(&dh, &w.n, &w.dp, &w.up, w.i.as_ref(), &mut s1, &mut x1, t, 1e-6, true).unwrap();
            let what = format!("{} T={t}", names[wi]);
            // only the regions written for t rows (scratch is sized for T = 4 and not zeroed)
            let used = |b: &DeviceBuffer<f32>, n: usize| bits(b.to_vec().unwrap()[..n].to_vec());
            assert_eq!(used(&s0.pre, 4 * t * 256), used(&s1.pre, 4 * t * 256), "{what}: down partials");
            assert_eq!(used(&s0.rstd, t * 4), used(&s1.rstd, t * 4), "{what}: rstd");
            assert_eq!(bits(x0.to_vec().unwrap()), bits(x1.to_vec().unwrap()), "{what}: x");
            if w.i.is_some() {
                assert_eq!(used(&s0.inj_p, 4 * t * 4), used(&s1.inj_p, 4 * t * 4), "{what}: inj partials");
                assert_eq!(used(&s0.inj, t * 4), used(&s1.inj, t * 4), "{what}: inj");
            }
        }
    }
    eprintln!("bit-identical: 5 weight sets x T = 1..4");
    let h: Vec<f32> = (0..hc::H).map(|i| rng(&mut seed) * (1.0 + ((i / hc::D) % 4) as f32)).collect();
    let dh = DeviceBuffer::from_slice(&h).unwrap();
    let mut dx = DeviceBuffer::<f32>::new(hc::D).unwrap();
    let lw = &ws[..80];
    for pair in 0..4 {
        for planes in [pair % 2 == 1, pair % 2 == 0] {
            let mut k = 0usize;
            let ms = time_ms(80 * 5, || {
                let w = &lw[k % 80];
                k += 1;
                let (d, u) = if planes { (&w.dp, &w.up) } else { (&w.d, &w.u) };
                hc_gated_residual_p(&dh, &w.n, d, u, w.i.as_ref(), &mut s0, &mut dx, 1, 1e-6, planes)
            })
            .unwrap();
            eprintln!("pair {pair} planes={planes}: {:.2} us per GatedResidual (cold, T=1)", ms * 1e3);
        }
    }
}
