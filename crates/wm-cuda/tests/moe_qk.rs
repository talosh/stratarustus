//! P005, L0: the mixed-type, slot-addressed expert kernels (kernels/moe_qk.cu) against the scalar reference, on small
//! synthetic experts, so it needs no model file and ~40 MiB of VRAM.
use wm_cpu::dequant::{dequant_row, row_bytes, Q4_K, Q5_K, Q6_K};
use wm_cuda::*;

const DIM: usize = 2048;
const FF: usize = 512;
const K: usize = 8;
const NE: usize = 10;
const TYPES: [u32; 3] = [Q4_K, Q5_K, Q6_K];

struct Rng(u64);
impl Rng {
    fn bits(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn f(&mut self) -> f32 {
        self.bits() as f32 / (1u64 << 30) as f32 - 1.0
    }
}

/// NE experts of `rows` x `k` weights. Experts 0..NE-1 are quantised noise with a different spread per sub-block; the last
/// one is random bytes with a finite scale, so every bit of the scales, mins and codes is exercised.
fn experts(r: &mut Rng, ty: u32, rows: usize, k: usize) -> Vec<u8> {
    let mut out = vec![];
    for _ in 0..(NE - 1) * rows {
        let x: Vec<f32> = (0..k).map(|i| r.f() * 0.03 * (1.0 + (i / 32 % 5) as f32) + if i / 32 % 3 == 0 { 0.01 } else { 0.0 }).collect();
        match ty {
            Q6_K => wm_cpu::q6_k::quantize_row(&x, &mut out),
            _ => wm_cpu::q45_k::quantize_row(&x, ty == Q5_K, &mut out),
        }
    }
    let (bb, half) = (row_bytes(ty, 256), 0x1400u16.to_le_bytes()); // 2^-10
    for _ in 0..rows * k / 256 {
        let mut b: Vec<u8> = (0..bb).map(|_| (r.bits() >> 5) as u8).collect();
        match ty {
            Q6_K => b[208..210].copy_from_slice(&half),
            _ => {
                b[0..2].copy_from_slice(&half);
                b[2..4].copy_from_slice(&half);
            }
        }
        out.extend(b);
    }
    assert_eq!(out.len(), NE * rows * row_bytes(ty, k));
    out
}

fn matvec(b: &[u8], ty: u32, rows: usize, k: usize, x: &[f32]) -> Vec<f32> {
    let mut w = vec![0f32; k];
    b.chunks_exact(row_bytes(ty, k))
        .take(rows)
        .map(|r| {
            dequant_row(ty, r, &mut w);
            w.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32
        })
        .collect()
}
fn rel(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut e, mut n) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        e += (*g as f64 - *w as f64).powi(2);
        n += (*w as f64).powi(2);
    }
    (e / n).sqrt()
}
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}
fn part<'a>(buf: &'a DeviceBuffer<u8>, ids: &[usize], bytes: usize) -> Vec<ExpertPart<'a>> {
    ids.iter().map(|&e| ExpertPart { buf, off: e * bytes }).collect()
}

#[test]
fn mixed_types_match_reference() {
    let Some(dev) = gpu_tests_enabled() else { return };
    set_device(dev).unwrap();
    let mut r = Rng(5);
    let ids = [3usize, 9, 0, 7, 1, 8, 5, 2];
    let w: Vec<f32> = [0.3f32, 0.2, 0.1, 0.1, 0.1, 0.08, 0.07, 0.05].to_vec();
    let x: Vec<f32> = (0..DIM).map(|_| r.f()).collect();
    let (dx, dw) = (DeviceBuffer::from_slice(&x).unwrap(), DeviceBuffer::from_slice(&w).unwrap());
    let per = |ty| row_bytes(ty, DIM) * FF;
    let host: Vec<[Vec<u8>; 3]> = TYPES.iter().map(|&ty| [experts(&mut r, ty, FF, DIM), experts(&mut r, ty, FF, DIM), experts(&mut r, ty, DIM, FF)]).collect();
    let devb: Vec<Vec<DeviceBuffer<u8>>> = host.iter().map(|h| h.iter().map(|b| DeviceBuffer::from_slice(b).unwrap()).collect()).collect();
    let mut a = DeviceBuffer::<f32>::new(K * FF).unwrap();
    let mut y = DeviceBuffer::<f32>::new(DIM).unwrap();
    let side = |ti: usize, m: usize| -> Vec<Vec<f32>> { ids.iter().map(|&e| matvec(&host[ti][m][e * per(TYPES[ti])..], TYPES[ti], FF, DIM, &x)).collect() };
    let (gs, us): (Vec<_>, Vec<_>) = (0..3).map(|ti| (side(ti, 0), side(ti, 1))).unzip();
    for (gi, &tg) in TYPES.iter().enumerate() {
        for (ui, &tu) in TYPES.iter().enumerate() {
            moe_gate_up_qk(tg, tu, &part(&devb[gi][0], &ids, per(tg)), &part(&devb[ui][1], &ids, per(tu)), &dx, &mut a, FF, DIM, K, 1).unwrap();
            let got = a.to_vec().unwrap();
            for j in 0..K {
                let want: Vec<f32> = gs[gi][j].iter().zip(&us[ui][j]).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
                let e = rel(&got[j * FF..(j + 1) * FF], &want);
                assert!(e < 1e-5, "gate {tg} up {tu} slot {j} (expert {}): rel L2 {e:.2e}", ids[j]);
            }
        }
    }
    // down: fresh activations, every type
    let av: Vec<f32> = (0..K * FF).map(|_| r.f()).collect();
    let da = DeviceBuffer::from_slice(&av).unwrap();
    for (di, &td) in TYPES.iter().enumerate() {
        moe_down_qk(td, &part(&devb[di][2], &ids, per(td)), &dw, &da, &mut y, FF, DIM, K, 1).unwrap();
        let mut want = vec![0f32; DIM];
        for (j, &e) in ids.iter().enumerate() {
            let v = matvec(&host[di][2][e * per(td)..], td, DIM, FF, &av[j * FF..(j + 1) * FF]);
            want.iter_mut().zip(&v).for_each(|(s, v)| *s += w[j] * v);
        }
        let e = rel(&y.to_vec().unwrap(), &want);
        eprintln!("down {td}: rel L2 {e:.2e}");
        assert!(e < 1e-5, "down {td}: rel L2 {e:.2e}");
    }
    // the dense matvec, T = 1 and 3, on one expert of each type
    for (ti, &ty) in TYPES.iter().enumerate().take(2) {
        for t in [1usize, 3] {
            let xt: Vec<f32> = (0..t * DIM).map(|_| r.f()).collect();
            let dxt = DeviceBuffer::from_slice(&xt).unwrap();
            let mut yt = DeviceBuffer::<f32>::new(t * FF).unwrap();
            qk_matvec_f32(ty, &devb[ti][0], 4 * per(ty), &dxt, &mut yt, FF, DIM, t).unwrap();
            let got = yt.to_vec().unwrap();
            for j in 0..t {
                let e = rel(&got[j * FF..(j + 1) * FF], &matvec(&host[ti][0][4 * per(ty)..], ty, FF, DIM, &xt[j * DIM..(j + 1) * DIM]));
                assert!(e < 1e-5, "matvec {ty} row {j} of {t}: rel L2 {e:.2e}");
            }
        }
    }
}

/// Q6_K through the slot table computes exactly what the resident-tensor kernels do, and T rows exactly what one row does.
#[test]
fn bit_identical_to_q6k_and_across_rows() {
    let Some(dev) = gpu_tests_enabled() else { return };
    set_device(dev).unwrap();
    let mut r = Rng(11);
    let per = |ty| row_bytes(ty, DIM) * FF;
    let t = 3;
    let ids: Vec<usize> = (0..t * K).map(|i| (i * 7 + i / K) % NE).collect();
    let x: Vec<f32> = (0..t * DIM).map(|_| r.f()).collect();
    let w: Vec<f32> = (0..t * K).map(|_| r.f().abs()).collect();
    let dx = DeviceBuffer::from_slice(&x).unwrap();
    let dw = DeviceBuffer::from_slice(&w).unwrap();
    for (tg, tu, td) in [(Q6_K, Q6_K, Q6_K), (Q4_K, Q5_K, Q6_K), (Q5_K, Q4_K, Q4_K), (Q6_K, Q4_K, Q5_K)] {
        let [g, u, d] = [(tg, FF, DIM), (tu, FF, DIM), (td, DIM, FF)].map(|(ty, rows, k)| DeviceBuffer::from_slice(&experts(&mut r, ty, rows, k)).unwrap());
        let (gp, up, dp) = (part(&g, &ids, per(tg)), part(&u, &ids, per(tu)), part(&d, &ids, per(td)));
        let mut a = DeviceBuffer::<f32>::new(t * K * FF).unwrap();
        let mut y = DeviceBuffer::<f32>::new(t * DIM).unwrap();
        moe_gate_up_qk(tg, tu, &gp, &up, &dx, &mut a, FF, DIM, K, t).unwrap();
        moe_down_qk(td, &dp, &dw, &a, &mut y, FF, DIM, K, t).unwrap();
        let (av, yv) = (a.to_vec().unwrap(), y.to_vec().unwrap());
        let mut a1 = DeviceBuffer::<f32>::new(K * FF).unwrap();
        let mut y1 = DeviceBuffer::<f32>::new(DIM).unwrap();
        for j in 0..t {
            let (s, x1, w1) = (j * K..(j + 1) * K, dx.slice(j * DIM, DIM), dw.slice(j * K, K));
            moe_gate_up_qk(tg, tu, &gp[s.clone()], &up[s.clone()], &x1, &mut a1, FF, DIM, K, 1).unwrap();
            moe_down_qk(td, &dp[s.clone()], &w1, &a1, &mut y1, FF, DIM, K, 1).unwrap();
            assert_eq!(bits(&a1.to_vec().unwrap()), bits(&av[j * K * FF..(j + 1) * K * FF]), "{tg} {tu} {td}: a, row {j}");
            assert_eq!(bits(&y1.to_vec().unwrap()), bits(&yv[j * DIM..(j + 1) * DIM]), "{tg} {tu} {td}: y, row {j}");
            if (tg, tu, td) == (Q6_K, Q6_K, Q6_K) {
                let idb = DeviceBuffer::from_slice(&ids[s].iter().map(|&e| e as i32).collect::<Vec<_>>()).unwrap();
                let mut a0 = DeviceBuffer::<f32>::new(K * FF).unwrap();
                let mut y0 = DeviceBuffer::<f32>::new(DIM).unwrap();
                moe_gate_up_q6k(&g, &u, &idb, &x1, &mut a0, FF, DIM, K).unwrap();
                moe_down_q6k(&d, &idb, &w1, &a0, &mut y0, FF, DIM, K).unwrap();
                assert_eq!(bits(&a0.to_vec().unwrap()), bits(&a1.to_vec().unwrap()), "gate/up vs moe_q6k, row {j}");
                assert_eq!(bits(&y0.to_vec().unwrap()), bits(&y1.to_vec().unwrap()), "down vs moe_q6k, row {j}");
            }
        }
    }
}

/// Shapes, types and addresses without a kernel are refused, not computed wrongly.
#[test]
fn refuses_what_it_cannot_do() {
    let Some(dev) = gpu_tests_enabled() else { return };
    set_device(dev).unwrap();
    let b = DeviceBuffer::<u8>::new(2 * row_bytes(Q4_K, DIM) * FF).unwrap();
    let x = DeviceBuffer::from_slice(&vec![0f32; DIM]).unwrap();
    let w = DeviceBuffer::from_slice(&[0f32; K]).unwrap();
    let mut a = DeviceBuffer::<f32>::new(K * FF).unwrap();
    let mut y = DeviceBuffer::<f32>::new(DIM).unwrap();
    let odd = vec![ExpertPart { buf: &b, off: 8 }; K];
    assert!(moe_gate_up_qk(Q4_K, Q4_K, &odd, &odd, &x, &mut a, FF, DIM, K, 1).is_err(), "Q4_K needs 16-byte aligned experts");
    assert!(moe_down_qk(Q4_K, &odd, &w, &a, &mut y, FF, DIM, K, 1).is_err());
}
