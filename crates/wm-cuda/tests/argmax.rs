//! L0 (E050): device greedy selection == wm_core::oracle::argmax on the concatenated shards, including ties inside
//! and across the shard boundary, NaN at element 0, NaNs elsewhere, an all-NaN shard and all -inf. Needs WM_GPU_TESTS=1.
use wm_cuda::*;

fn dev_argmax(x: &[f32], cut: usize) -> usize {
    let mut shards = vec![];
    for (part, off) in [(&x[..cut], 0usize), (&x[cut..], cut)] {
        let d = DeviceBuffer::from_slice(part).unwrap();
        let mut o = DeviceBuffer::<f32>::new(4).unwrap();
        argmax_shard(&d, part.len(), &mut o).unwrap();
        let v = o.to_vec().unwrap();
        shards.push(([v[0], v[1], v[2]], off));
    }
    argmax_combine(&shards)
}

#[test]
fn device_argmax_matches_cpu_scan() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    set_device(dev).unwrap();
    let n = 248_320usize;
    let cut = n / 2;
    let mut seed = 3u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let base: Vec<f32> = (0..n).map(|_| rnd() * 20.0).collect();
    let top = base.iter().cloned().fold(f32::MIN, f32::max) + 1.0;
    let mut cases: Vec<(&str, Vec<f32>)> = vec![("random", base.clone())];
    let mut c = base.clone();
    c[cut - 1] = top;
    c[cut] = top;
    cases.push(("tie across boundary", c));
    let mut c = base.clone();
    c[cut + 5] = top;
    c[n - 1] = top;
    cases.push(("tie inside shard 1", c));
    let mut c = base.clone();
    c[17] = top;
    c[900] = top;
    c[cut + 3] = top;
    cases.push(("tie shard 0 and 1", c));
    let mut c = base.clone();
    c[0] = f32::NAN;
    c[cut + 9] = top;
    cases.push(("NaN at 0", c));
    let mut c = base.clone();
    c[cut + 9] = f32::NAN;
    c[5] = f32::NAN;
    cases.push(("NaN elsewhere", c));
    let mut c = base.clone();
    for v in &mut c[cut..] {
        *v = f32::NAN;
    }
    cases.push(("all-NaN shard 1", c));
    let mut c = base.clone();
    for v in &mut c[..cut] {
        *v = f32::NAN;
    }
    c[0] = 1.0;
    cases.push(("shard 0 NaN except x0", c));
    cases.push(("all -inf", vec![f32::NEG_INFINITY; n]));
    let mut c = vec![f32::NEG_INFINITY; n];
    c[cut + 1] = -1e30;
    cases.push(("one finite in shard 1", c));
    cases.push(("max at last", { let mut c = base.clone(); c[n - 1] = top; c }));
    for (name, x) in &cases {
        let cpu = wm_core::oracle::argmax(x);
        let gpu = dev_argmax(x, cut);
        eprintln!("{name:24} cpu {cpu:7} gpu {gpu:7}");
        assert_eq!(cpu, gpu, "{name}");
    }
    let d = DeviceBuffer::from_slice(&base[..cut]).unwrap();
    let mut o = DeviceBuffer::<f32>::new(4).unwrap();
    let us = 1e3 * time_ms(100, || argmax_shard(&d, cut, &mut o)).unwrap();
    eprintln!("argmax_shard {cut} floats: {us:.1} us");
}
