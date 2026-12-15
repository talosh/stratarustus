//! Shared body of the PS-1..5 / PS-7 L0 tests (ps_int8.rs, ps_x2f.rs, ps_x2.rs, ps_split.rs): the opt-in prompt kernels
//! against the kernels they replace, through the production entry points, bit for bit. Every output buffer carries guard
//! rows filled with a sentinel, compared too (a write past the last row, or a row not written, shows).
use wm_cuda::*;

const GUARD: f32 = -7.25e11;
pub struct Rng(pub u64);
impl Rng {
    pub fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn u(&mut self) -> u32 {
        self.f();
        (self.0 >> 33) as u32
    }
    /// activations with heavy tails, a zero block and tiny / huge blocks
    fn acts(&mut self, n: usize) -> Vec<f32> {
        let mut x: Vec<f32> = (0..n).map(|i| self.f() * if i % 997 == 5 { 40.0 } else { 1.0 }).collect();
        for (b, s) in [(1usize, 0f32), (5, 1e-30), (9, 3e8)] {
            if (b + 1) * 32 <= n {
                x[b * 32..(b + 1) * 32].iter_mut().for_each(|v| *v *= s);
            }
        }
        x
    }
    /// Q8_0 blocks with scales 2^-9 .. 2^-5 and one row of +-127
    fn q8(&mut self, rows: usize, k: usize) -> Vec<u8> {
        let mut b = Vec::with_capacity(rows * k / 32 * 34);
        for i in 0..rows * k / 32 {
            let d: u16 = ((6 + (self.f().abs() * 3.99) as u16) << 10) | ((self.f().abs() * 1023.0) as u16);
            b.extend_from_slice(&d.to_le_bytes());
            for j in 0..32 {
                b.push(if i < k / 32 { if j % 3 == 0 { -127i8 } else { 127 } } else { (self.f() * 127.0) as i8 } as u8);
            }
        }
        b
    }
}
fn guarded(n: usize, g: usize) -> DeviceBuffer<f32> {
    DeviceBuffer::from_slice(&vec![GUARD; n + g]).unwrap()
}
/// `b` (n results, then guards) equals `a` bit for bit, every result written and every guard intact
fn same(what: &str, a: &DeviceBuffer<f32>, b: &DeviceBuffer<f32>, n: usize) {
    let (a, b) = (a.to_vec().unwrap(), b.to_vec().unwrap());
    assert!(a[..n].iter().all(|v| v.to_bits() != GUARD.to_bits()), "{what}: the reference left a hole");
    let bad = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    if bad > 0 {
        let i = a.iter().zip(&b).position(|(x, y)| x.to_bits() != y.to_bits()).unwrap();
        panic!("{what}: {bad} of {} values differ, first at {i} (n {n}): {:e} vs {:e}", a.len(), a[i], b[i]);
    }
}
/// `mode`: WM_ACT (None = the int8 default); `split`: WM_ACT_PREFILL=x2 with the prompt phase entered
pub fn run(mode: Option<&str>, split: bool) {
    match mode {
        Some(m) => {
            std::env::set_var("WM_ACT", m);
            std::env::set_var("WM_ACT_PREFILL_TAIL", "64");
        }
        None => std::env::remove_var("WM_ACT"),
    }
    if split {
        std::env::set_var("WM_ACT_PREFILL", "x2");
    }
    // an sm_61 build has empty tensor-core bodies: on a newer card the DP4A path must be forced
    std::env::set_var("WM_TC", "0");
    let Some(dev) = gpu_tests_enabled() else {
        eprintln!("skipped: set WM_GPU_TESTS=1");
        return;
    };
    set_device(dev).unwrap();
    let phase = || if split { Some(PrefillPhase::enter(false)) } else { None };
    let mut r = Rng(5);
    let mut n_cmp = 0usize;
    // ---- plain GEMMs and SwiGLU: the dual tile (PS-2 / PS-3) and the rolled loops (PS-4)
    for &(rows, k) in &[(512usize, 2048usize), (1000, 2048), (256, 8192), (2048, 256), (192, 1024), (40, 64)] {
        let (wb, ub) = (r.q8(rows, k), r.q8(rows, k));
        let (w, u) = (Q8Planes::from_gguf(&wb).unwrap(), Q8Planes::from_gguf(&ub).unwrap());
        for &t in &[1usize, 31, 33, 64, 65, 100, 129, 300, 513, 1024] {
            if t > 600 && k > 4096 {
                continue;
            }
            let _ph = phase();
            let dx = DeviceBuffer::from_slice(&r.acts(t * k)).unwrap();
            let mut xq = DeviceBuffer::<i8>::new(t * k).unwrap();
            let _reg = qx_register(&xq).unwrap();
            let mut xd = DeviceBuffer::<f32>::new(t * k / 32).unwrap();
            quantize_x_q8(&dx, &mut xq, &mut xd, t * k).unwrap();
            ps_set(0, 0, 0, 0);
            let (mut y0, mut a0) = (guarded(t * rows, rows), guarded(t * rows, rows));
            w.gemm(&xq, &xd, &mut y0, rows, k, t).unwrap();
            w.gemm_swiglu(&u, &xq, &xd, &mut a0, rows, k, t).unwrap();
            for dual in [0, 8, 104, 106, 108] {
                for roll in [0, 1] {
                    if (dual, roll) == (0, 0) {
                        continue;
                    }
                    ps_set(dual, 0, roll, 0);
                    let n0 = ps_count();
                    let (mut y, mut a) = (guarded(t * rows, rows), guarded(t * rows, rows));
                    w.gemm(&xq, &xd, &mut y, rows, k, t).unwrap();
                    same(&format!("gemm {rows}x{k} t={t} dual={dual} roll={roll}"), &y0, &y, t * rows);
                    w.gemm_swiglu(&u, &xq, &xd, &mut a, rows, k, t).unwrap();
                    same(&format!("swiglu {rows}x{k} t={t} dual={dual} roll={roll}"), &a0, &a, t * rows);
                    // the switches really select the new kernels (the int8 SwiGLU has no rolled version of today's kernel)
                    let n1 = ps_count();
                    // (and the int8 256 x 8192 GEMM stays on today's kernel unless forced: mmq_dual_for)
                    let on = dual > 0 && t > 32;
                    let kept = on && dual == 8 && mode.is_none() && (rows, k) == (256, 8192);
                    assert_eq!(n1[0] - n0[0], if on && !kept { 2 } else { 0 }, "dual launches, {rows}x{k} t={t} dual={dual}");
                    let on = on && !kept;
                    assert_eq!(n1[2] - n0[2], if roll == 0 { 0 } else if on || mode.is_some() { 2 } else { 1 }, "rolled launches, t={t} dual={dual}");
                    n_cmp += 2;
                }
            }
        }
    }
    eprintln!("{mode:?} split={split}: GEMM / SwiGLU: {n_cmp} comparisons bitwise");
    // ---- GatedResidual chunk: up projection fused with the combine (PS-1), dual down projection
    let (d, h_, rr) = (2048usize, 8192usize, 256usize);
    let norm: Vec<f32> = (0..h_).map(|_| 1.0 + r.f() * 0.2).collect();
    let (down, up, inj) = (r.q8(rr, h_), r.q8(h_, rr), r.q8(4, h_));
    let dn = DeviceBuffer::from_slice(&norm).unwrap();
    let (dd, du) = (DeviceBuffer::from_slice(&q8_planes_pack(&down)).unwrap(), DeviceBuffer::from_slice(&q8_planes_pack(&up)).unwrap());
    let di = DeviceBuffer::from_slice(&inj).unwrap();
    let mut n_gr = 0usize;
    for &t in &[1usize, 3, 8, 33, 64, 100, 300, 513] {
        let h: Vec<f32> = (0..t * h_).map(|i| r.f() * (1.0 + ((i / d) % 4) as f32)).collect();
        let o = DeviceBuffer::from_slice(&(0..t * d).map(|_| r.f()).collect::<Vec<_>>()).unwrap();
        let ij0: Vec<f32> = (0..t * 4).map(|_| r.f()).collect();
        let go = |fused_inject: bool| {
            let _ph = phase();
            let mut gs = GrChunk::new(t).unwrap();
            let mut dh = DeviceBuffer::from_slice(&h).unwrap();
            let mut x = guarded(t * d, d);
            let mut ij = DeviceBuffer::from_slice(&ij0).unwrap();
            if fused_inject {
                gr_chunk_inj(&mut dh, &o, &dn, &dd, &du, Some(&di), &mut gs, &mut x, &mut ij, t, 1e-6).unwrap();
            } else {
                gr_chunk(&dh, &dn, &dd, &du, Some(&di), &mut gs, &mut x, &mut ij, t, 1e-6).unwrap();
            }
            (x, ij, dh)
        };
        for fi in [false, true] {
            ps_set(0, 0, 0, 0);
            assert!(gr_gl_needed());
            let (x0, i0, h0) = go(fi);
            for (dual, upc, roll) in [(0, 104, 0), (0, 106, 0), (0, 108, 0), (104, 0, 0), (106, 0, 0), (108, 0, 0), (8, 8, 0), (0, 104, 1), (104, 106, 1), (108, 108, 1), (8, 8, 1), (0, 0, 1)] {
                ps_set(dual, upc, roll, 0);
                assert_eq!(gr_gl_needed(), upc == 0);
                let n0 = ps_count();
                let (x, i, hh) = go(fi);
                let n1 = ps_count();
                assert_eq!((n1[0] - n0[0], n1[1] - n0[1]), ((dual > 0 && t > 32 && !(dual == 8 && mode.is_none())) as u64, (upc > 0) as u64), "GR launches, t={t} dual={dual} upc={upc}");
                let m = format!("gr chunk t={t} inject={fi} dual={dual} upc={upc} roll={roll}");
                same(&format!("{m}: x"), &x0, &x, t * d);
                same(&format!("{m}: inj"), &i0, &i, t * 4);
                same(&format!("{m}: h"), &h0, &hh, t * h_);
                n_gr += 1;
            }
        }
    }
    eprintln!("{mode:?} split={split}: GatedResidual chunk: {n_gr} comparisons bitwise (x, inj, h)");
    if mode.is_none() {
        experts(&mut r);
    } else {
        early_chunks(&mut r, split);
    }
    ps_set(-1, -1, -1, -1);
}
/// PS-5: the DP2A expert kernels on random Q6_K weights, skewed routing, tiles of 8 and 16 pairs, empty experts
fn experts(r: &mut Rng) {
    let (ff, dim, k, ne) = (256usize, 2048usize, 8usize, 256usize);
    let mut q6 = |blocks: usize| -> DeviceBuffer<u8> {
        let mut b: Vec<u8> = (0..blocks * 210).map(|_| r.u() as u8).collect();
        for (i, x) in b.chunks_exact_mut(210).enumerate() {
            if i % 97 == 3 {
                x[..192].fill(if i % 2 == 0 { 0 } else { 255 }); // q = -32 / 31 throughout: the largest sums
            }
            let d = 0x1000u16 + x[208] as u16;
            x[208..].copy_from_slice(&d.to_le_bytes());
        }
        DeviceBuffer::from_slice(&q6k_split8(&b)).unwrap()
    };
    let (gate, up, down) = (q6(ne * ff * dim / 256), q6(ne * ff * dim / 256), q6(ne * dim * ff / 256));
    for &t in &[1usize, 5, 37, 256, 383, 384, 600, 1024] {
        for skew in [false, true] {
            let mut ids = vec![];
            for _ in 0..t {
                let mut row: Vec<i32> = vec![];
                while row.len() < 8 {
                    let e = if skew && r.u() % 3 != 0 { (r.u() % 12 * 23) as i32 } else { (r.u() % 256) as i32 };
                    if !row.contains(&e) {
                        row.push(e);
                    }
                }
                ids.extend(row);
            }
            let di = DeviceBuffer::from_slice(&ids).unwrap();
            let w = DeviceBuffer::from_slice(&(0..t * 8).map(|i| 0.05 + (i % 8) as f32 * 0.02).collect::<Vec<_>>()).unwrap();
            let x = DeviceBuffer::from_slice(&r.acts(t * dim)).unwrap();
            let (mut offs, mut perm) = (DeviceBuffer::<i32>::new(257).unwrap(), DeviceBuffer::<i32>::new(moe_perm_len(t)).unwrap());
            moe_sort(&di, t, &mut offs, &mut perm).unwrap();
            let go = |dp2: i32| {
                ps_set(0, 0, 0, dp2);
                let n0 = ps_count()[3];
                let (mut a, mut yp, mut y) = (guarded(t * 8 * ff, ff), guarded(t * 8 * dim, dim), guarded(t * dim, dim));
                moe_gate_up_g(&gate, &up, &offs, &perm, &x, &mut a, ff, dim, t).unwrap();
                moe_down_g(&down, &offs, &perm, &w, &a, &mut yp, &mut y, ff, dim, k, t).unwrap();
                assert_eq!(ps_count()[3] - n0, 2 * dp2 as u64);
                (a, yp, y)
            };
            let (a0, p0, y0) = go(0);
            let (a1, p1, y1) = go(1);
            same(&format!("experts t={t} skew={skew}: act"), &a0, &a1, t * 8 * ff);
            same(&format!("experts t={t} skew={skew}: down"), &p0, &p1, t * 8 * dim);
            same(&format!("experts t={t} skew={skew}: y"), &y0, &y1, t * dim);
        }
    }
    eprintln!("experts: DP2A kernels bitwise");
}
/// PS-7: in the one-plane phase the chunk GEMM is the int8 default's, bit for bit, and reading such a buffer with two
/// planes afterwards is reported by the next `leave`
fn early_chunks(r: &mut Rng, split: bool) {
    assert_eq!(act_prefill_tail(), Some(64));
    let (rows, k, t) = (512usize, 2048usize, 300usize);
    let blocks = r.q8(rows, k);
    let w = Q8Planes::from_gguf(&blocks).unwrap();
    let packed = DeviceBuffer::from_slice(&q8_planes_pack(&blocks)).unwrap();
    // no tiny blocks here: the reference folds 1 / 256 into the scale, exact only for normal numbers
    let dx = DeviceBuffer::from_slice(&(0..t * k).map(|_| r.f()).collect::<Vec<_>>()).unwrap();
    let mut xq = DeviceBuffer::<i8>::new(t * k).unwrap();
    let _reg = qx_register(&xq).unwrap();
    let mut xd = DeviceBuffer::<f32>::new(t * k / 32).unwrap();
    let zero = DeviceBuffer::from_slice(&vec![0i8; t * k]).unwrap();
    for dual in [0, 8] {
        ps_set(dual, 0, 0, 0);
        let (mut y, mut y8, mut y2) = (guarded(t * rows, rows), guarded(t * rows, rows), guarded(t * rows, rows));
        let ph = PrefillPhase::enter(true);
        quantize_x_q8(&dx, &mut xq, &mut xd, t * k).unwrap();
        w.gemm(&xq, &xd, &mut y, rows, k, t).unwrap();
        // the int8 sum: one chain with a zero second plane (256 s) (d1 / 256)
        test_mmq_x2f(0, &packed, None, &xq, &zero, &xd, &mut y8, rows, k, t).unwrap();
        ph.leave().unwrap();
        same("early chunk = int8", &y8, &y, t * rows);
        // and a late chunk is not int8
        let ph = PrefillPhase::enter(false);
        quantize_x_q8(&dx, &mut xq, &mut xd, t * k).unwrap();
        w.gemm(&xq, &xd, &mut y2, rows, k, t).unwrap();
        ph.leave().unwrap();
        assert!(y2.to_vec().unwrap() != y8.to_vec().unwrap(), "late chunks must keep two planes");
    }
    let ph = PrefillPhase::enter(true);
    quantize_x_q8(&dx, &mut xq, &mut xd, t * k).unwrap();
    ph.leave().unwrap();
    let mut y = guarded(t * rows, rows);
    w.gemm(&xq, &xd, &mut y, rows, k, t).unwrap();
    assert!(PrefillPhase::enter(true).leave().is_err(), "a stale second plane was read unnoticed");
    eprintln!("split={split}: early chunks are the int8 default's, stale planes are reported");
}
