//! Two-card host-staged all-reduce (docs/M3_PLAN.md Amendment 2): bit-identical sums on both cards, and the cost per
//! exchange inside a stream of work. Needs WM_GPU_TESTS=1 and two devices (WM_GPUS=0,1).
use wm_cuda::*;

/// The two tests share each device's stream; xchg2's inject spins on the device, so running them concurrently can
/// deadlock (a spinning kernel ahead of the other test's cross-device wait). Serialise them.
static TWO_CARDS: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn devs() -> Option<[i32; 2]> {
    gpu_tests_enabled()?;
    let v: Vec<i32> = std::env::var("WM_GPUS").ok()?.split(',').filter_map(|s| s.parse().ok()).collect();
    (v.len() == 2).then(|| [v[0], v[1]])
}

#[test]
fn allreduce2_sums_and_cost() {
    let _g = TWO_CARDS.lock().unwrap_or_else(|e| e.into_inner());
    for mapped in [false, true] {
        run(mapped);
    }
}

fn run(mapped: bool) {
    let Some(d) = devs() else {
        eprintln!("skipped: set WM_GPU_TESTS=1 WM_GPUS=0,1");
        return;
    };
    let n = 2048;
    let mut ar = Allreduce2::new(d, n).unwrap();
    ar.mapped = mapped;
    eprintln!("mapped = {mapped}");
    let mut seed = 5u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    // correctness over many back-to-back exchanges (exercises slot reuse)
    let a: Vec<f32> = (0..n).map(|_| rnd()).collect();
    let b: Vec<f32> = (0..n).map(|_| rnd()).collect();
    set_device(d[0]).unwrap();
    let mut x0 = DeviceBuffer::from_slice(&a).unwrap();
    set_device(d[1]).unwrap();
    let mut x1 = DeviceBuffer::from_slice(&b).unwrap();
    let (mut ha, mut hb) = (a.clone(), b.clone());
    for _ in 0..20 {
        ar.run(&mut x0, &mut x1, n).unwrap();
        for i in 0..n {
            let s0 = ha[i] + hb[i];
            let s1 = hb[i] + ha[i];
            ha[i] = s0;
            hb[i] = s1;
        }
        // scale down so values stay finite, through a cheap device op on both
        for (c, x) in [(0, &mut x0), (1, &mut x1)] {
            set_device(d[c]).unwrap();
            let z = DeviceBuffer::from_slice(&vec![0f32; n]).unwrap();
            axpy(x, &z, 0.0, n).unwrap();
        }
    }
    set_device(d[0]).unwrap();
    let g0 = x0.to_vec().unwrap();
    set_device(d[1]).unwrap();
    let g1 = x1.to_vec().unwrap();
    assert!(g0.iter().zip(&g1).all(|(p, q)| p.to_bits() == q.to_bits()), "cards disagree");
    assert!(g0.iter().zip(&ha).all(|(p, q)| p.to_bits() == q.to_bits()), "device sum != host sum");

    // cost: N exchanges back to back, then N exchanges each after a ~W us kernel chain on both cards
    for &work in &[0usize, 20] {
        let ws: Vec<DeviceBuffer<f32>> = d
            .iter()
            .map(|&c| {
                set_device(c).unwrap();
                DeviceBuffer::from_slice(&vec![0f32; 1 << 16]).unwrap()
            })
            .collect();
        let reps = 400;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            for (c, x) in [(0, &mut x0), (1, &mut x1)] {
                set_device(d[c]).unwrap();
                for _ in 0..work / 2 {
                    axpy(x, &ws[c], 0.0, n).unwrap();
                }
            }
            ar.run(&mut x0, &mut x1, n).unwrap();
        }
        for &c in &d {
            set_device(c).unwrap();
            synchronize().unwrap();
        }
        let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        // the same work without exchanges
        let t = std::time::Instant::now();
        for _ in 0..reps {
            for (c, x) in [(0, &mut x0), (1, &mut x1)] {
                set_device(d[c]).unwrap();
                for _ in 0..work / 2 + 2 {
                    axpy(x, &ws[c], 0.0, n).unwrap();
                }
            }
        }
        for &c in &d {
            set_device(c).unwrap();
            synchronize().unwrap();
        }
        let base = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        eprintln!("8 KB all-reduce, {work} kernels between: {us:.1} us per step vs {base:.1} us without exchange -> {:.1} us per exchange", us - base);
    }
}

/// E042: device-synchronised exchange driven by one host thread per card: bit-identical to Allreduce2 + hc_inject,
/// and its cost per round.
#[test]
fn xchg2_two_threads() {
    let _g = TWO_CARDS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(d) = devs() else {
        return;
    };
    let n = 2048;
    let mut seed = 7u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let xs: Vec<Vec<f32>> = (0..2).map(|_| (0..n).map(|_| rnd()).collect()).collect();
    let h0: Vec<f32> = (0..4 * n).map(|_| rnd()).collect();
    let inj = vec![0.5f32, -0.25, 0.125, 1.0];
    let rounds = 30;
    // reference: host f32 with the same operation order
    let mut want = h0.clone();
    for _ in 0..rounds {
        for i in 0..n {
            let v = xs[0][i] + xs[1][i];
            for s in 0..4 {
                want[s * n + i] = inj[s].mul_add(v, want[s * n + i]);
            }
        }
    }
    let x = Xchg2::new(d, n).unwrap();
    let got: Vec<Vec<f32>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..2)
            .map(|c| {
                let (x, xs, h0, inj) = (&x, &xs, &h0, &inj);
                sc.spawn(move || {
                    set_device(d[c]).unwrap();
                    let own = DeviceBuffer::from_slice(&xs[c]).unwrap();
                    let mut h = DeviceBuffer::from_slice(h0).unwrap();
                    let dinj = DeviceBuffer::from_slice(inj).unwrap();
                    for _ in 0..rounds {
                        x.put(c, &own).unwrap();
                        x.inject(c, &mut h, &own, &dinj).unwrap();
                    }
                    let out = h.to_vec().unwrap();
                    // cost: many rounds back to back, then the same rounds without the exchange kernels
                    let reps = 2000;
                    synchronize().unwrap();
                    let t = std::time::Instant::now();
                    for _ in 0..reps {
                        x.put(c, &own).unwrap();
                        x.inject(c, &mut h, &own, &dinj).unwrap();
                    }
                    synchronize().unwrap();
                    let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
                    eprintln!("card {c}: put + wait + inject round {us:.1} us (both threads concurrently)");
                    out
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(got[0].iter().zip(&got[1]).all(|(p, q)| p.to_bits() == q.to_bits()), "cards disagree");
    let bad = got[0].iter().zip(&want).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
    assert_eq!(bad, 0, "{bad} values differ from the host reference");
}
