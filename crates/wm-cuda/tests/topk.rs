//! L0 (G2): device top-k per row + host merge == the host top-k of serve.rs `dist` (insertion scan, strict >, ties by
//! lower index) on the concatenated shards: random rows, heavy ties (also at the k-th place and across the shard
//! boundary), -0 / +0, -inf, all-equal rows, n < k, several rows per launch, NaN flags. Needs WM_GPU_TESTS=1.
use wm_cuda::*;

/// serve.rs `dist`'s top-k (kept in step with it).
fn host_topk(lg: &[f32], k: usize) -> Vec<(f32, u32)> {
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    for (i, &x) in lg.iter().enumerate() {
        if top.len() == k && !(x > top[k - 1].0) {
            continue;
        }
        let mut p = if top.len() < k {
            top.push((x, i as u32));
            top.len() - 1
        } else {
            k - 1
        };
        while p > 0 && top[p - 1].0 < x {
            top[p] = top[p - 1];
            p -= 1;
        }
        top[p] = (x, i as u32);
    }
    top
}

/// rows of x (each `n` long, split at `cut`) -> per row: Some(merged top-k) or None (NaN flagged)
fn dev_topk(x: &[f32], n: usize, rows: usize, cut: usize, k: usize) -> Vec<Option<Vec<(f32, u32)>>> {
    let mut per = vec![];
    for (lo, hi) in [(0, cut), (cut, n)] {
        let m = hi - lo;
        let part: Vec<f32> = (0..rows).flat_map(|r| x[r * n + lo..r * n + hi].to_vec()).collect();
        let d = DeviceBuffer::from_slice(&part).unwrap();
        let mut v = DeviceBuffer::<f32>::new(rows * k).unwrap();
        let mut i = DeviceBuffer::<i32>::new(rows * k).unwrap();
        let mut f = DeviceBuffer::<i32>::new(rows).unwrap();
        let mut ws = DeviceBuffer::<i32>::new(topk_ws_len(rows)).unwrap();
        topk_rows(&d, m, k, rows, &mut v, &mut i, &mut f, &mut ws).unwrap();
        per.push((v.to_vec().unwrap(), i.to_vec().unwrap(), f.to_vec().unwrap(), lo, m.min(k)));
    }
    (0..rows)
        .map(|r| {
            if per.iter().any(|p| p.2[r] != 0) {
                return None;
            }
            let sh: Vec<(&[f32], &[i32], usize)> = per.iter().map(|p| (&p.0[r * k..r * k + p.4], &p.1[r * k..r * k + p.4], p.3)).collect();
            Some(topk_merge(&sh, k))
        })
        .collect()
}

fn same(a: &[(f32, u32)], b: &[(f32, u32)]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.1 == y.1 && x.0 == y.0)
}

#[test]
fn device_topk_matches_host() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    set_device(dev).unwrap();
    let n = 248_320usize;
    let cut = n / 2;
    let mut seed = 11u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let base: Vec<f32> = (0..n).map(|_| rnd() * 12.0).collect();
    let mut cases: Vec<(&str, Vec<f32>)> = vec![("random", base.clone())];
    cases.push(("coarse ties", base.iter().map(|v| (v * 2.0).round() / 2.0).collect()));
    let mut c = base.clone();
    let top = 40.0;
    for &i in &[5usize, 77, cut - 1, cut, cut + 2, n - 1] {
        c[i] = top;
    }
    cases.push(("tied maxima across the boundary", c));
    let mut c = base.clone();
    for i in (0..n).step_by(997) {
        c[i] = 30.0; // 250 equal values: the k-th place falls inside the tie
    }
    cases.push(("tie at the k-th place", c));
    let mut c: Vec<f32> = base.iter().map(|v| if *v > 11.9 { 0.0 } else { *v - 12.0 }).collect();
    for i in (1..n).step_by(4093) {
        c[i] = -0.0;
    }
    cases.push(("-0 and +0", c));
    let mut c = vec![f32::NEG_INFINITY; n];
    c[cut + 3] = 1.0;
    c[9] = 2.0;
    cases.push(("mostly -inf", c));
    cases.push(("all equal", vec![1.5; n]));
    cases.push(("all -inf", vec![f32::NEG_INFINITY; n]));
    let mut c = base.clone();
    c[cut + 50] = 1e30;
    c[3] = -1e30;
    cases.push(("extremes", c));
    let mut bad = 0;
    for k in [1usize, 20, 64, 128] {
        for (name, c) in &cases {
            let d = dev_topk(c, n, 1, cut, k);
            let h = host_topk(c, k);
            let ok = d[0].as_ref().is_some_and(|d| same(d, &h));
            if !ok {
                bad += 1;
                eprintln!("MISMATCH k {k} {name}: dev {:?} host {:?}", d[0].as_ref().map(|v| &v[..v.len().min(6)]), &h[..h.len().min(6)]);
            }
        }
    }
    // several rows per launch (rows differ), and a NaN row among them
    let rows = 8;
    let mut x = vec![];
    for r in 0..rows {
        x.extend(base.iter().map(|v| (v + r as f32 * 0.37) * if r % 2 == 0 { 1.0 } else { -1.0 }));
    }
    x[5 * n + cut + 11] = f32::NAN;
    let d = dev_topk(&x, n, rows, cut, 64);
    for r in 0..rows {
        let ok = if r == 5 { d[r].is_none() } else { d[r].as_ref().is_some_and(|d| same(d, &host_topk(&x[r * n..(r + 1) * n], 64))) };
        if !ok {
            bad += 1;
            eprintln!("MISMATCH multi-row r {r}");
        }
    }
    // n < k
    let small: Vec<f32> = base[..40].to_vec();
    let d = dev_topk(&small, 40, 1, 25, 64);
    if !d[0].as_ref().is_some_and(|d| same(d, &host_topk(&small, 64))) {
        bad += 1;
        eprintln!("MISMATCH n < k");
    }
    assert_eq!(bad, 0);
}

#[test]
fn device_topk_timing() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    set_device(dev).unwrap();
    let n = 124_160usize;
    let mut seed = 5u64;
    let x: Vec<f32> = (0..8 * n)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) * 30.0 - 10.0
        })
        .collect();
    let d = DeviceBuffer::from_slice(&x).unwrap();
    let mut v = DeviceBuffer::<f32>::new(8 * 128).unwrap();
    let mut i = DeviceBuffer::<i32>::new(8 * 128).unwrap();
    let mut f = DeviceBuffer::<i32>::new(8).unwrap();
    let mut ws = DeviceBuffer::<i32>::new(topk_ws_len(8)).unwrap();
    for (rows, k) in [(1usize, 64usize), (1, 128), (4, 64), (8, 64)] {
        for _ in 0..3 {
            topk_rows(&d, n, k, rows, &mut v, &mut i, &mut f, &mut ws).unwrap();
        }
        stream_synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..50 {
            topk_rows(&d, n, k, rows, &mut v, &mut i, &mut f, &mut ws).unwrap();
        }
        stream_synchronize().unwrap();
        eprintln!("topk_rows n {n} rows {rows} k {k}: {:.1} us", t.elapsed().as_secs_f64() * 1e6 / 50.0);
        let t = std::time::Instant::now();
        for _ in 0..20 {
            let _ = d.slice(0, rows * n).to_vec().unwrap();
        }
        eprintln!("  full download of {rows} rows: {:.1} us", t.elapsed().as_secs_f64() * 1e6 / 20.0);
    }
}
