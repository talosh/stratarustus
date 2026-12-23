//! T101: fgemm_k<f32, 32, 32> and mmq_tc_k<false> (crates/wm-cuda/kernels/fgemm.cuh, tc.cuh) in plain Rust, built by rustc's own nvptx64 target.
//! rustc never contracts a * b + c, so every fma is written out in the order nvcc picks: the outputs are bitwise equal.
#![no_std]
#![feature(abi_ptx, stdarch_nvptx, asm_experimental_arch, gpu_intrinsics, core_intrinsics, portable_simd, f16, core_float_math)]
#![allow(internal_features)]
use core::arch::{asm, nvptx::*};
use core::intrinsics::gpu::gpu_launch_sized_workgroup_mem as shared;
use core::simd::{f32x4, i32x2, i32x4, f32x2};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! { unsafe { trap() } }

// `#pragma unroll`: rustc has none, so a loop body is written out N times with a constant index
macro_rules! unroll {
    (1, $i:ident, $b:block) => {{ { const $i: usize = 0; $b } }};
    (4, $i:ident, $b:block) => {{ { const $i: usize = 0; $b } { const $i: usize = 1; $b } { const $i: usize = 2; $b } { const $i: usize = 3; $b } }};
    (2, $i:ident, $b:block) => {{ { const $i: usize = 0; $b } { const $i: usize = 1; $b } }};
    (8, $i:ident, $b:block) => {{ { const $i: usize = 0; $b } { const $i: usize = 1; $b } { const $i: usize = 2; $b } { const $i: usize = 3; $b }
                                  { const $i: usize = 4; $b } { const $i: usize = 5; $b } { const $i: usize = 6; $b } { const $i: usize = 7; $b } }};
}
// ---- device primitives
#[inline(always)] unsafe fn ldg4(p: *const f32) -> f32x4 {
    let (a, b, c, d): (f32, f32, f32, f32);
    asm!("ld.global.nc.v4.b32 {{{0}, {1}, {2}, {3}}}, [{4}];", out(reg32) a, out(reg32) b, out(reg32) c, out(reg32) d, in(reg64) p, options(pure, readonly, nostack));
    f32x4::from_array([a, b, c, d])
}
#[inline(always)] unsafe fn ldg2i(p: *const i32) -> i32x2 {
    let (a, b): (i32, i32);
    asm!("ld.global.nc.v2.b32 {{{0}, {1}}}, [{2}];", out(reg32) a, out(reg32) b, in(reg64) p, options(pure, readonly, nostack));
    i32x2::from_array([a, b])
}
#[inline(always)] unsafe fn ldg4i(p: *const i32) -> i32x4 {
    let (a, b, c, d): (i32, i32, i32, i32);
    asm!("ld.global.nc.v4.b32 {{{0}, {1}, {2}, {3}}}, [{4}];", out(reg32) a, out(reg32) b, out(reg32) c, out(reg32) d, in(reg64) p, options(pure, readonly, nostack));
    i32x4::from_array([a, b, c, d])
}
#[inline(always)] unsafe fn mma8(c: &mut [i32; 2], a: i32, b: i32) {
    let [mut x, mut y] = *c;
    asm!("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{{0}, {1}}}, {{{2}}}, {{{3}}}, {{{0}, {1}}};", inout(reg32) x, inout(reg32) y, in(reg32) a, in(reg32) b, options(pure, nomem, nostack));
    *c = [x, y];
}
#[inline(always)] fn fma(a: f32, b: f32, c: f32) -> f32 { core::f32::math::mul_add(a, b, c) }
#[inline(always)] fn i2f(v: i32) -> f32 { f32::from_bits((0x4B400000 + v) as u32) - 12582912.0 }
// the order in which nvcc contracts a + (u.x v.x + u.y v.y + u.z v.z + u.w v.w)
#[inline(always)] fn add4(a: f32, u: f32x4, v: f32x4) -> f32 { a + fma(u[3], v[3], fma(u[2], v[2], fma(u[0], v[0], u[1] * v[1]))) }

// ---- float GEMM, tile TM rows x TN tokens
macro_rules! fgemm { ($name:ident, $tm:expr, $tn:expr) => {
#[no_mangle]
pub unsafe extern "ptx-kernel" fn $name(w: *const f32, x: *const f32, x_stride: i32, y: *mut f32, y_stride: i32, rows: i32, k: i32, t: i32) {
    const TM: i32 = $tm; const TN: i32 = $tn;
    const NR: usize = TM as usize / 16; const NC: usize = TN as usize / 16;
    const LW: usize = (TM as usize + 31) / 32; const LX: usize = (TN as usize + 31) / 32;
    let ws = shared::<f32x4>() as *mut f32; let xs = ws.add(TM as usize * 36);
    let tid = _thread_idx_x() as i32; let (tx, ty) = (tid & 15, tid >> 4);
    let r0 = _block_idx_x() as i32 * TM; let t0 = _block_idx_y() as i32 * TN;
    let z = f32x4::splat(0.0);
    let mut acc = [[0f32; NC]; NR];
    let fetch = |k0: i32| -> ([f32x4; LW], [f32x4; LX]) {
        let mut pw = [z; LW]; let mut px = [z; LX];
        let mut h = 0; while h < LW { let i = tid + 256 * h as i32; let (r, c) = (r0 + (i >> 3), (i & 7) * 4);
            if i < TM * 8 && r < rows { pw[h] = ldg4(w.offset(r as isize * k as isize + (k0 + c) as isize)); } h += 1; }
        let mut h = 0; while h < LX { let i = tid + 256 * h as i32; let (r, c) = (t0 + (i >> 3), (i & 7) * 4);
            if i < TN * 8 && r < t { px[h] = ldg4(x.offset(r as isize * x_stride as isize + (k0 + c) as isize)); } h += 1; }
        (pw, px)
    };
    let (mut pw, mut px) = fetch(0);
    let mut k0 = 0;
    while k0 < k {
        let mut h = 0; while h < LW { let i = tid + 256 * h as i32; if i < TM * 8 { *(ws.offset(((i >> 3) * 36 + (i & 7) * 4) as isize) as *mut f32x4) = pw[h]; } h += 1; }
        let mut h = 0; while h < LX { let i = tid + 256 * h as i32; if i < TN * 8 { *(xs.offset(((i >> 3) * 36 + (i & 7) * 4) as isize) as *mut f32x4) = px[h]; } h += 1; }
        _syncthreads();
        if k0 + 32 < k { (pw, px) = fetch(k0 + 32); }
        unroll!(8, C, {
            let c = 4 * C as i32;
            let mut xv = [z; NC];
            unroll!(2, J, { if J < NC { xv[J] = *(xs.offset(((tx + 16 * J as i32) * 36 + c) as isize) as *const f32x4); } });
            unroll!(2, I, { if I < NR {
                let wv = *(ws.offset(((ty + 16 * I as i32) * 36 + c) as isize) as *const f32x4);
                unroll!(2, J, { if J < NC { acc[I][J] = add4(acc[I][J], wv, xv[J]); } });
            } });
        });
        _syncthreads();
        k0 += 32;
    }
    let mut i = 0; while i < NR { let mut j = 0; while j < NC {
        let r = r0 + ty + 16 * i as i32; let tt = t0 + tx + 16 * j as i32;
        if r < rows && tt < t { *y.offset(tt as isize * y_stride as isize + r as isize) = acc[i][j]; }
        j += 1; } i += 1; }
}
}}
fgemm!(fgemm, 32, 32);

// ---- INT8 tensor-core GEMM: CTA tile 128 rows x 64 tokens, K step 64. $g token tiles (of 8, $n groups) start their first MMAs together
const TNT: usize = 8;
struct Next { w: [[i32x2; 2]; 2], wd: [[f32; 2]; 2], x: i32x4, xd: f32 }
macro_rules! mmq_tc { ($name:ident, $g:tt, $n:tt) => {
#[no_mangle]
pub unsafe extern "ptx-kernel" fn $name(w: *const u8, _u: *const u8, xq: *const i8, xd: *const f32, y: *mut f32, rows: i32, k: i32, t: i32) {
    let xs = shared::<i32x4>() as *mut i32; let xds = xs.add(2 * 64 * 8) as *mut f32;
    let tid = _thread_idx_x() as i32; let (lane, wid) = (tid & 31, tid >> 5); let (g, q) = (lane >> 2, lane & 3);
    let t0 = _block_idx_x() as i32 * 64; let r0 = _block_idx_y() as i32 * 128; let nb = k / 32;
    let row = [r0 + 16 * wid + g, r0 + 16 * wid + g + 8];
    let ok = [row[0] < rows, row[1] < rows];
    let mut acc = [[[0f32; 2]; TNT]; 2];
    let (lr, lc) = (tid >> 2, tid & 3);
    let fetch = |kk: i32| -> Next {
        let mut n = Next { w: [[i32x2::splat(0); 2]; 2], wd: [[0.0; 2]; 2], x: i32x4::splat(0), xd: 0.0 };
        let mut a = 0; while a < 2 { let mut b = 0; while b < 2 {
            if ok[a] {
                n.w[a][b] = ldg2i((w.offset(row[a] as isize * k as isize + (kk + 32 * b as i32) as isize) as *const i32).offset(2 * q as isize));
                n.wd[a][b] = *(w.offset(rows as isize * k as isize) as *const f16).offset(row[a] as isize * nb as isize + (kk / 32 + b as i32) as isize) as f32;
            }
            b += 1; } a += 1; }
        if t0 + lr < t { n.x = ldg4i((xq.offset((t0 + lr) as isize * k as isize + kk as isize) as *const i32).offset(4 * lc as isize)); }
        if tid < 128 && t0 + (tid >> 1) < t { n.xd = *xd.offset((t0 + (tid >> 1)) as isize * nb as isize + (kk / 32 + (tid & 1)) as isize); }
        n
    };
    let mut p = fetch(0);
    let mut k0 = 0;
    while k0 < k {
        *(xs.offset(((lc >> 1) * 512 + lr * 8 + 4 * (lc & 1)) as isize) as *mut i32x4) = p.x;
        if tid < 128 { *xds.offset(((tid & 1) * 64 + (tid >> 1)) as isize) = p.xd; }
        let (cw, cwd) = (p.w, p.wd);
        _syncthreads();
        if k0 + 64 < k { p = fetch(k0 + 64); }
        unroll!(2, B, { unroll!($n, H, {
            let mut c = [[[0i32; 2]; 2]; $g]; let mut xv = [i32x2::splat(0); $g];
            unroll!($g, I, { const J: usize = $g * H + I;
                xv[I] = *(xs.offset((B as i32 * 512 + (8 * J as i32 + g) * 8 + 2 * q) as isize) as *const i32x2);
                unroll!(2, A, { mma8(&mut c[I][A], cw[A][B][0], xv[I][0]); }); });
            unroll!($g, I, { unroll!(2, A, { mma8(&mut c[I][A], cw[A][B][1], xv[I][1]); }); });
            unroll!($g, I, { const J: usize = $g * H + I;
                let dx = *(xds.offset((B as i32 * 64 + 8 * J as i32 + 2 * q) as isize) as *const f32x2);
                unroll!(2, A, {
                    acc[A][J][0] = fma(cwd[A][B] * dx[0], i2f(c[I][A][0]), acc[A][J][0]);
                    acc[A][J][1] = fma(cwd[A][B] * dx[1], i2f(c[I][A][1]), acc[A][J][1]);
                }); });
        }); });
        _syncthreads();
        k0 += 64;
    }
    unroll!(8, J, { unroll!(2, I, {
        let tt = t0 + 8 * J as i32 + 2 * q + I as i32;
        if tt < t { unroll!(2, A, { if ok[A] { *y.offset(tt as isize * rows as isize + row[A] as isize) = acc[A][J][I]; } }); }
    }); });
}
}}
mmq_tc!(mmq_tc, 1, 8);
mmq_tc!(mmq_tc_g4, 4, 2);
