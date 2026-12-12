//! L0 (A3): QSA indexer + sparse attention on the GPU vs wm-ref (`indexer_select`, `attn_core_sel`), random weights,
//! positions 0..N past the 2048 + 3 dense limit, in windows of 1..8 rows with rollbacks (groups that straddle a
//! rejected window are rewritten). Rows <= 2048 go through the dense kernels as in decode (`dense_skip`).
//! Checks: selections equal wm-ref's except for near-ties (score within 1e-5 relative of the 512th), attention
//! output rel L2 < 1e-4 vs wm-ref over the GPU's own selection.
use wm_cuda::*;

fn rnd(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}
fn bf16_bytes(v: &[f32]) -> (Vec<u8>, Vec<u16>) {
    let u: Vec<u16> = v.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
    (u.iter().flat_map(|x| x.to_le_bytes()).collect(), u)
}
fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut e2, mut n2) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        e2 += ((x - y) as f64).powi(2);
        n2 += (*y as f64).powi(2);
    }
    (e2 / n2.max(1e-30)).sqrt()
}

#[test]
fn qsa_matches_reference() {
    let Some(dev) = gpu_tests_enabled() else {
        return;
    };
    set_device(dev).unwrap();
    // V10: the kernels' key-storage flag (the engine sets it at load); without it they write f32 keys into the f16 buffer
    qsa_comp_init().unwrap();
    let n: usize = std::env::var("WM_QSA_N").ok().and_then(|s| s.parse().ok()).unwrap_or(2400);
    let (nh, nkv, d) = (16usize, 2usize, 2048usize);
    let mut seed = 11u64;
    // indexer weights (BF16), norms
    let wq: Vec<f32> = (0..512 * d).map(|_| rnd(&mut seed) * 0.05).collect();
    let wk: Vec<f32> = (0..128 * d).map(|_| rnd(&mut seed) * 0.05).collect();
    let (wq_b, wq_u) = bf16_bytes(&wq);
    let (wk_b, wk_u) = bf16_bytes(&wk);
    let iqn: Vec<f32> = (0..128).map(|_| 1.0 + 0.3 * rnd(&mut seed)).collect();
    let ikn: Vec<f32> = (0..128).map(|_| 1.0 + 0.3 * rnd(&mut seed)).collect();
    let idx = wm_ref::Indexer {
        q: wm_ref::Mat { data: &wq_b, ty: wm_cpu::dequant::BF16, k: d, rows: 512 },
        k: wm_ref::Mat { data: &wk_b, ty: wm_cpu::dequant::BF16, k: d, rows: 128 },
        q_norm: iqn.clone(),
        k_norm: ikn.clone(),
    };
    // WM_QSA_F32W=1: the f32-weight variant (MTP drafter) on the same values (BF16 widened exactly)
    let qw = if std::env::var("WM_QSA_F32W").as_deref() == Ok("1") {
        let w = |u: &[u16]| -> Vec<f32> { u.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect() };
        QsaWeights::f32(&w(&wq_u), &w(&wk_u), &iqn, &ikn).unwrap()
    } else {
        QsaWeights::bf16(&wq_u, &wk_u, &iqn, &ikn).unwrap()
    };
    let qn: Vec<f32> = (0..256).map(|_| 1.0 + 0.3 * rnd(&mut seed)).collect();
    let kn: Vec<f32> = (0..256).map(|_| 1.0 + 0.3 * rnd(&mut seed)).collect();
    let (dqn, dkn) = (DeviceBuffer::from_slice(&qn).unwrap(), DeviceBuffer::from_slice(&kn).unwrap());
    let cap = n + 16;
    let mut st = AttnDevState::with_heads_ctx(nh, nkv, cap).unwrap();
    let mut cache = QsaCache::new(cap).unwrap();
    let mut sc = QsaScratch::new(cap, 8, nh).unwrap();
    let mut kv = wm_ref::KvCache::default();
    let stride = nh * 512 + 2 * nkv * 256; // q|gate, k, v per row
    let (k_off, v_off) = (nh * 512, nh * 512 + nkv * 256);
    let mut o = DeviceBuffer::<f32>::new(8 * nh * 256).unwrap();
    let ts = [1usize, 3, 8, 5, 2, 7, 4, 6];
    let (mut pos, mut wi) = (0usize, 0usize);
    let (mut worst, mut rows_sparse, mut sel_rows, mut sel_diff, mut rollbacks) = (0f64, 0usize, 0usize, 0usize, 0usize);
    while pos < n {
        let t = ts[wi % ts.len()].min(n - pos);
        wi += 1;
        let xs: Vec<f32> = (0..t * d).map(|_| rnd(&mut seed)).collect();
        let qkv: Vec<f32> = (0..t * stride).map(|i| if i % stride >= v_off { rnd(&mut seed) } else { rnd(&mut seed) * 3.0 }).collect();
        let ps: Vec<i32> = (0..t).map(|j| (pos + j) as i32).collect();
        let (dx, dqkv, dpos) = (DeviceBuffer::from_slice(&xs).unwrap(), DeviceBuffer::from_slice(&qkv).unwrap(), DeviceBuffer::from_slice(&ps).unwrap());
        // GPU: dense rows, keys, selection, sparse rows (the decode order)
        attn_decode_rows(&dqkv, k_off, v_off, stride, &dqn, &dkn, &mut st, &mut o, nh * 256, &dpos, t, 64, 1e7, 1e-6).unwrap();
        qsa_keys(&qw, &mut cache, &dx, d, &dpos, t, 64, 1e7, 1e-6).unwrap();
        qsa_select(&qw, &cache, &mut sc, &dx, d, &dpos, t, 64, 1e7, 1e-6).unwrap();
        attn_sel_rows(&dqkv, k_off, v_off, stride, &dqn, &dkn, &mut st, &mut sc, &mut o, nh * 256, &dpos, t, 64, 1e7, 1e-6, false, true).unwrap();
        let got = o.to_vec().unwrap();
        let sel = sc.sel.to_vec().unwrap();
        // rollback: sometimes keep only part of the window (the reference forgets the rest; the GPU just rewrites)
        let keep = if wi % 5 == 0 && t > 1 { 1 + (wi % (t - 1)) } else { t };
        for j in 0..t {
            let p = pos + j;
            let x = &xs[j * d..(j + 1) * d];
            let r = &qkv[j * stride..(j + 1) * stride];
            let qv = wm_ref::matvec(&idx.q, x);
            let kr = wm_ref::matvec(&idx.k, x);
            let comp_before = kv.idx_comp.clone();
            let want_sel = wm_ref::indexer_select(&idx, &qv, &kr, p, 64, 1e7, &mut kv);
            let gsel: Vec<usize> = sel[j * QSA_SEL..(j + 1) * QSA_SEL].iter().filter(|&&v| v >= 0).map(|&v| v as usize).collect();
            match &want_sel {
                None => assert_eq!(gsel, (0..=p).collect::<Vec<_>>(), "pos {p}: dense row list"),
                Some(w) => {
                    sel_rows += 1;
                    if &gsel != w {
                        // allowed only for near-ties at the 512th score
                        let comp_now = &kv.idx_comp[..(p + 1) / 4 * 128];
                        let s = wm_ref::indexer_scores(&idx, &qv, p, 64, 1e7, comp_now);
                        let mut sorted = s.clone();
                        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
                        let thr = sorted[511];
                        let ws: std::collections::BTreeSet<usize> = w.iter().map(|&t| t / 4).collect();
                        let gs: std::collections::BTreeSet<usize> = gsel.iter().map(|&t| t / 4).collect();
                        for g in ws.symmetric_difference(&gs) {
                            if *g < s.len() {
                                // V10: f16 keys round each score by about 2^-11 of the row scale (ties at a zero threshold included)
                                let tie = if qsa_comp16() { 2e-3 * sorted[0].abs().max(thr.abs()) } else { 1e-5 * thr.abs() };
                                assert!((s[*g] - thr).abs() <= tie, "pos {p}: group {g} score {} vs threshold {thr}", s[*g]);
                            }
                        }
                        sel_diff += 1;
                    }
                    let _ = comp_before;
                }
            }
            let want = wm_ref::attn_core_sel(&qn, &kn, &r[..nh * 512], &r[k_off..k_off + nkv * 256], &r[v_off..], p, 64, 1e7, &mut kv, if want_sel.is_some() { Some(&gsel) } else { None });
            let rel = rel_l2(&got[j * nh * 256..(j + 1) * nh * 256], &want);
            if p + 1 > ATTN_MAX_CTX {
                rows_sparse += 1;
            }
            worst = worst.max(rel);
            // C3: f16 KV storage is the default; WM_KV=f32 is exact to 1e-4
            assert!(rel < if kv16() != 0 { 1e-3 } else { 1e-4 }, "pos {p}: attention rel L2 {rel}");
        }
        if keep < t {
            kv.truncate(pos + keep);
            rollbacks += 1;
        }
        pos += keep;
    }
    eprintln!(
        "qsa: {n} positions, {rows_sparse} sparse rows, {sel_rows} selecting rows ({sel_diff} with near-tie differences), {rollbacks} rollbacks; worst attention rel L2 {worst:.2e}"
    );
}
