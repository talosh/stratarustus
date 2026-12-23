//! T101: fgemm_k<f32, 32, 32> and mmq_tc_k<false> (crates/wm-cuda/kernels/fgemm.cuh, tc.cuh) for Rust-CUDA (rustc_codegen_nvvm, libNVVM)
#![feature(asm_experimental_arch)]
#![allow(clippy::missing_safety_doc, improper_ctypes_definitions, static_mut_refs)]
use core::arch::asm;
use core::mem::MaybeUninit;
use cuda_std::prelude::*;
use cuda_std::{GpuFloat, address_space};

// `#pragma unroll`: rustc has none, so a loop body is written out N times with a constant index
macro_rules! unroll {
    (2, $i:ident, $b:block) => {{ { const $i: usize = 0; $b } { const $i: usize = 1; $b } }};
    (8, $i:ident, $b:block) => {{ { const $i: usize = 0; $b } { const $i: usize = 1; $b } { const $i: usize = 2; $b } { const $i: usize = 3; $b }
                                  { const $i: usize = 4; $b } { const $i: usize = 5; $b } { const $i: usize = 6; $b } { const $i: usize = 7; $b } }};
}
// ---- device primitives
#[repr(C, align(16))] #[derive(Clone, Copy)] pub struct F4([f32; 4]);
#[repr(C, align(16))] #[derive(Clone, Copy)] pub struct I4([i32; 4]);
#[repr(C, align(8))] #[derive(Clone, Copy)] pub struct F2([f32; 2]);
#[repr(C, align(8))] #[derive(Clone, Copy)] pub struct I2([i32; 2]);
#[inline(always)] unsafe fn ldg4i(p: *const i32) -> [i32; 4] {
    let (a, b, c, d): (i32, i32, i32, i32);
    unsafe { asm!("ld.global.nc.v4.b32 {{{0}, {1}, {2}, {3}}}, [{4}];", out(reg32) a, out(reg32) b, out(reg32) c, out(reg32) d, in(reg64) p, options(pure, readonly, nostack)); }
    [a, b, c, d]
}
#[inline(always)] unsafe fn ldg4(p: *const f32) -> [f32; 4] { let v = unsafe { ldg4i(p as *const i32) }; [f32::from_bits(v[0] as u32), f32::from_bits(v[1] as u32), f32::from_bits(v[2] as u32), f32::from_bits(v[3] as u32)] }
#[inline(always)] unsafe fn ldg2i(p: *const i32) -> [i32; 2] {
    let (a, b): (i32, i32);
    unsafe { asm!("ld.global.nc.v2.b32 {{{0}, {1}}}, [{2}];", out(reg32) a, out(reg32) b, in(reg64) p, options(pure, readonly, nostack)); }
    [a, b]
}
#[inline(always)] unsafe fn ldhalf(p: *const u16) -> f32 {
    let r: u32;
    unsafe { asm!("{{ .reg .b16 h; ld.global.nc.b16 h, [{1}]; cvt.f32.f16 {0}, h; }}", out(reg32) r, in(reg64) p, options(pure, readonly, nostack)); }
    f32::from_bits(r)
}
#[inline(always)] unsafe fn mma8(c: [i32; 2], a: i32, b: i32) -> [i32; 2] {
    let (x, y): (i32, i32);
    unsafe { asm!("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{{0}, {1}}}, {{{2}}}, {{{3}}}, {{{4}, {5}}};", out(reg32) x, out(reg32) y, in(reg32) a, in(reg32) b, in(reg32) c[0], in(reg32) c[1], options(nostack)); }
    [x, y]
}
#[inline(always)] fn fma(a: f32, b: f32, c: f32) -> f32 { GpuFloat::mul_add(a, b, c) }
#[inline(always)] fn i2f(v: i32) -> f32 { f32::from_bits(0x4B400000u32.wrapping_add(v as u32)) - 12582912.0 }
#[inline(always)] fn add4(a: f32, u: &[f32; 4], v: &[f32; 4]) -> f32 { a + fma(u[3], v[3], fma(u[2], v[2], fma(u[0], v[0], u[1] * v[1]))) }

const TM: i32 = 32; const TN: i32 = 32;
#[kernel]
pub unsafe fn fgemm(w: *const f32, x: *const f32, x_stride: i32, y: *mut f32, y_stride: i32, rows: i32, k: i32, t: i32) {
    #[address_space(shared)] static mut WS: [MaybeUninit<F4>; 288] = [const { MaybeUninit::uninit() }; 288];
    #[address_space(shared)] static mut XS: [MaybeUninit<F4>; 288] = [const { MaybeUninit::uninit() }; 288];
    unsafe {
        let ws = &raw mut WS as *mut F4; let xs = &raw mut XS as *mut F4;
        let tid = thread::thread_idx_x() as i32; let (tx, ty) = (tid & 15, tid >> 4);
        let r0 = thread::block_idx_x() as i32 * TM; let t0 = thread::block_idx_y() as i32 * TN;
        let (r, c) = (r0 + (tid >> 3), (tid & 7) * 4); let tr = t0 + (tid >> 3);
        let (okw, okx) = (r < rows, tr < t);
        let wp = w.offset(r as isize * k as isize + c as isize); let xp = x.offset(tr as isize * x_stride as isize + c as isize);
        let slot = ((tid >> 3) * 9 + (tid & 7)) as isize;
        let mut acc = [[0f32; 2]; 2];
        let mut pw = [0f32; 4]; let mut px = [0f32; 4];
        if okw { pw = ldg4(wp); }
        if okx { px = ldg4(xp); }
        let mut k0 = 0;
        while k0 < k {
            *ws.offset(slot) = F4(pw);
            *xs.offset(slot) = F4(px);
            thread::sync_threads();
            if k0 + 32 < k {
                pw = [0.0; 4]; px = [0.0; 4];
                if okw { pw = ldg4(wp.offset((k0 + 32) as isize)); }
                if okx { px = ldg4(xp.offset((k0 + 32) as isize)); }
            }
            unroll!(8, C, {
                let xv = [(*xs.offset((tx * 9) as isize).add(C)).0, (*xs.offset(((tx + 16) * 9) as isize).add(C)).0];
                let wv = [(*ws.offset((ty * 9) as isize).add(C)).0, (*ws.offset(((ty + 16) * 9) as isize).add(C)).0];
                unroll!(2, I, { unroll!(2, J, { acc[I][J] = add4(acc[I][J], &wv[I], &xv[J]); }); });
            });
            thread::sync_threads();
            k0 += 32;
        }
        unroll!(2, I, { unroll!(2, J, {
            let r = r0 + ty + 16 * I as i32; let tt = t0 + tx + 16 * J as i32;
            if r < rows && tt < t { *y.offset(tt as isize * y_stride as isize + r as isize) = acc[I][J]; }
        }); });
    }
}

#[kernel]
pub unsafe fn mmq_tc(w: *const u8, _u: *const u8, xq: *const i8, xd: *const f32, y: *mut f32, rows: i32, k: i32, t: i32) {
    #[address_space(shared)] static mut XQS: [MaybeUninit<I4>; 256] = [const { MaybeUninit::uninit() }; 256];
    #[address_space(shared)] static mut XDS: [MaybeUninit<F2>; 64] = [const { MaybeUninit::uninit() }; 64];
    unsafe {
        let xs = &raw mut XQS as *mut I4; let xds = &raw mut XDS as *mut F2;
        let tid = thread::thread_idx_x() as i32; let (lane, wid) = (tid & 31, tid >> 5); let (g, q) = (lane >> 2, lane & 3);
        let t0 = thread::block_idx_x() as i32 * 64; let r0 = thread::block_idx_y() as i32 * 128; let nb = k / 32;
        let row = [r0 + 16 * wid + g, r0 + 16 * wid + g + 8];
        let ok = [row[0] < rows, row[1] < rows];
        let (lr, lc) = (tid >> 2, tid & 3); let (okx, okd) = (t0 + lr < t, tid < 128 && t0 + (tid >> 1) < t);
        let wp = [(w.offset(row[0] as isize * k as isize) as *const i32).offset(2 * q as isize), (w.offset(row[1] as isize * k as isize) as *const i32).offset(2 * q as isize)];
        let sc = w.offset(rows as isize * k as isize) as *const u16;
        let sp = [sc.offset(row[0] as isize * nb as isize), sc.offset(row[1] as isize * nb as isize)];
        let xp = (xq.offset((t0 + lr) as isize * k as isize) as *const i32).offset(4 * lc as isize);
        let dp = xd.offset((t0 + (tid >> 1)) as isize * nb as isize + (tid & 1) as isize);
        let mut acc = [[[0f32; 2]; 8]; 2];
        let mut pw = [[[0i32; 2]; 2]; 2]; let mut pd = [[0f32; 2]; 2]; let mut px = [0i32; 4]; let mut pxd = 0f32;
        macro_rules! fetch { ($kk:expr) => {{ let kk: i32 = $kk;
            unroll!(2, A, { if ok[A] { unroll!(2, B, {
                pw[A][B] = ldg2i(wp[A].offset((kk / 4) as isize).add(8 * B));
                pd[A][B] = ldhalf(sp[A].offset((kk / 32) as isize).add(B));
            }); } });
            if okx { px = ldg4i(xp.offset((kk / 4) as isize)); }
            if okd { pxd = *dp.offset((kk / 32) as isize); }
        }} }
        fetch!(0);
        let mut k0 = 0;
        while k0 < k {
            *xs.offset(((lc >> 1) * 128 + lr * 2 + (lc & 1)) as isize) = I4(px);
            if tid < 128 { *(xds as *mut f32).offset(((tid & 1) * 64 + (tid >> 1)) as isize) = pxd; }
            let (cw, cd) = (pw, pd);
            thread::sync_threads();
            if k0 + 64 < k { fetch!(k0 + 64); }
            let xr = (xs as *const I2).offset((g * 4 + q) as isize); let dr = (xds as *const F2).offset(q as isize);
            unroll!(2, B, { unroll!(8, J, {
                let xv = (*xr.add(256 * B + 32 * J)).0;
                let dx = (*dr.add(32 * B + 4 * J)).0;
                unroll!(2, A, {
                    let c = mma8(mma8([0, 0], cw[A][B][0], xv[0]), cw[A][B][1], xv[1]);
                    acc[A][J][0] = fma(cd[A][B] * dx[0], i2f(c[0]), acc[A][J][0]);
                    acc[A][J][1] = fma(cd[A][B] * dx[1], i2f(c[1]), acc[A][J][1]);
                });
            }); });
            thread::sync_threads();
            k0 += 64;
        }
        unroll!(8, J, { unroll!(2, I, {
            let tt = t0 + 8 * J as i32 + 2 * q + I as i32;
            if tt < t { unroll!(2, A, { if ok[A] { *y.offset(tt as isize * rows as isize + row[A] as isize) = acc[A][J][I]; } }); }
        }); });
    }
}
