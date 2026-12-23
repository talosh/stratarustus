//! T095-T100: prompt kernels whose block shape depends on the row count must give the same bits in any split of the rows.
//! The short calls take the older kernels (under 64 rows; GatedResidual: the 2048-row call does).
//! Needs WM_GPU_TESTS=1; no model.
use wm_cuda::*;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn v(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.f() * s).collect()
    }
}
fn buf(v: &[f32]) -> DeviceBuffer<f32> {
    DeviceBuffer::from_slice(v).unwrap()
}

/// T095 / T099: the router (257 rows) and a PLE-sized GEMM in every tile shape against calls of 48 rows (sgemm_k)
#[test]
fn float_gemm_rows_split() {
    let Some(dev) = gpu_tests_enabled() else { return };
    set_device(dev).unwrap();
    let mut r = Rng(5);
    let k = 2048usize;
    for rows in [257usize, 1024] {
        let (dw, dx) = (buf(&r.v(rows * k, 0.05)), buf(&r.v(2048 * k, 1.0)));
        let mut all = vec![];
        for j in (0..2048).step_by(48) {
            let n = 48.min(2048 - j);
            let mut y = buf(&vec![0f32; n * rows]);
            sgemm_f32(&dw, &dx.slice(j * k, n * k), &mut y, rows, k, n).unwrap();
            all.extend(bits(&y.to_vec().unwrap()));
        }
        for t in [2048usize, 1921, 1500, 1024, 700, 400, 256, 129, 128, 64] {
            let mut y = buf(&vec![0f32; t * rows]);
            sgemm_f32(&dw, &dx, &mut y, rows, k, t).unwrap();
            assert_eq!(bits(&y.to_vec().unwrap()), all[..t * rows], "{rows} rows, t {t}");
        }
    }
}

/// T100: the indexer projections in every tile shape against calls of 48 rows (bf16_gemm_k), BF16 and f32 weights
#[test]
fn indexer_rows_split() {
    let Some(dev) = gpu_tests_enabled() else { return };
    set_device(dev).unwrap();
    let mut r = Rng(8);
    let k = 2048usize;
    let x = buf(&r.v(2048 * k, 1.0));
    for f32w in [false, true] {
        let (q, kw, n) = (r.v(512 * k, 0.05), r.v(128 * k, 0.05), [1f32; 128]);
        let hi = |v: &[f32]| -> Vec<u16> { v.iter().map(|x| (x.to_bits() >> 16) as u16).collect() };
        let w = if f32w { QsaWeights::f32(&q, &kw, &n, &n) } else { QsaWeights::bf16(&hi(&q), &hi(&kw), &n, &n) }.unwrap();
        let run = |j: usize, t: usize| {
            let (mut a, mut b) = (buf(&vec![0f32; t * 128]), buf(&vec![0f32; t * 512]));
            qsa_proj(&w, &x.slice(j * k, t * k), k, t, &mut a, &mut b).unwrap();
            (bits(&a.to_vec().unwrap()), bits(&b.to_vec().unwrap()))
        };
        let mut all = (vec![], vec![]);
        for j in (0..2048).step_by(48) {
            let p = run(j, 48.min(2048 - j));
            all.0.extend(p.0);
            all.1.extend(p.1);
        }
        for t in [2048usize, 1921, 1024, 700, 400, 256, 129, 128, 64] {
            let p = run(0, t);
            assert_eq!(p.0, all.0[..t * 128], "keys, t {t}, f32 {f32w}");
            assert_eq!(p.1, all.1[..t * 512], "queries, t {t}, f32 {f32w}");
        }
    }
}

/// T098: 300 rows in one call (gdn_rec_keep_k from sm_75, else gdn_rec_pipe_k) against calls of 8 rows (gdn_rec_seq_k)
#[test]
fn gdn_rows_split() {
    let Some(dev) = gpu_tests_enabled() else { return };
    set_device(dev).unwrap();
    let mut r = Rng(6);
    let (nk, nv, t) = (8usize, 16usize, 300usize);
    let c = 128 * (2 * nk + nv);
    let (z, b, a) = (c, c + nv * 128, c + nv * 129);
    let ld = c + nv * 130;
    let neg: Vec<f32> = r.v(nv, 4.0).iter().map(|v| -v.abs() - 0.1).collect();
    let w = GdnWeights { conv_w: buf(&r.v(c * 4, 0.5)), a: buf(&neg), dt_bias: buf(&r.v(nv, 1.0)), norm: buf(&r.v(128, 1.0)) };
    let proj = r.v(t * ld, 2.0);
    let run = |step: usize| {
        let mut st = GdnDevState::with_heads(nk, nv).unwrap();
        let mut out = vec![];
        for p in proj.chunks(step * ld) {
            let n = p.len() / ld;
            let mut o = buf(&vec![0f32; n * nv * 128]);
            gdn_seq(&w, &mut st, &buf(p), ld, z, b, a, &mut o, nv * 128, n, 1e-6).unwrap();
            out.extend(o.to_vec().unwrap());
        }
        (bits(&out), bits(&st.s.to_vec().unwrap()), bits(&st.conv.to_vec().unwrap()))
    };
    let (one, small) = (run(t), run(8));
    assert!(one.0.iter().any(|v| *v != 0));
    assert_eq!(one.1, small.1, "state");
    assert_eq!(one.2, small.2, "conv state");
    assert_eq!(one.0, small.0, "outputs");
}

/// T096: GatedResidual over 512 rows (32-row tiles) against the same rows inside a call of 2048 (128-row tiles)
#[test]
fn gated_residual_rows_split() {
    let Some(dev) = gpu_tests_enabled() else { return };
    set_device(dev).unwrap();
    let mut r = Rng(7);
    let n = 256 * 8192usize;
    let mut planes = || {
        let mut v: Vec<u8> = (0..n).map(|_| (r.f() * 127.0) as i8 as u8).collect();
        v.extend((0..n / 32).flat_map(|_| (0x1c00u16 + (r.f().abs() * 1023.0) as u16).to_le_bytes()));
        DeviceBuffer::from_slice(&v).unwrap()
    };
    let (wd, wu) = (planes(), planes());
    let (h, nw) = (r.v(2048 * 8192, 1.0), buf(&r.v(8192, 1.0)));
    let dh = buf(&h);
    let run = |t: usize| {
        let mut s = GrChunk::new(t).unwrap();
        let (mut x, mut inj) = (buf(&vec![0f32; t * 2048]), buf(&vec![0f32; t * 4]));
        gr_chunk(&dh, &nw, &wd, &wu, None, &mut s, &mut x, &mut inj, t, 1e-6).unwrap();
        (bits(&s.pre.to_vec().unwrap()), bits(&x.to_vec().unwrap()))
    };
    let all = run(2048);
    for t in [64usize, 128, 129, 200, 512, 576, 577] {
        let part = run(t);
        assert_eq!(part.0, all.0[..t * 256], "down, t {t}");
        assert_eq!(part.1, all.1[..t * 2048], "x, t {t}");
    }
    assert!(all.1.iter().any(|v| *v != 0));
}
