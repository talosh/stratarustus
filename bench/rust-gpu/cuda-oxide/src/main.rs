//! T101: fgemm_k<f32, 32, 32> and mmq_tc_k<false> (crates/wm-cuda/kernels/fgemm.cuh, tc.cuh) for NVIDIA's cuda-oxide
#![feature(f16)]
use cuda_host::cuda_module;

#[cuda_module]
mod kernels {
    use cuda_device::shared::SharedArray;
    use cuda_device::thread::{blockIdx_x, blockIdx_y, sync_threads, threadIdx_x};
    use cuda_device::vector::{F32x2, F32x4, U32x2, U32x4};
    use cuda_device::{device, kernel, ptx_asm};

    #[device] #[inline(always)] unsafe fn ldg4(p: *const f32) -> [f32; 4] {
        let (a, b, c, d): (f32, f32, f32, f32);
        unsafe { ptx_asm!("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];", out("=f") a, out("=f") b, out("=f") c, out("=f") d, in("l") p, options(register_only)); }
        [a, b, c, d]
    }
    #[device] #[inline(always)] unsafe fn ldg2i(p: *const i32) -> [i32; 2] {
        let (a, b): (i32, i32);
        unsafe { ptx_asm!("ld.global.nc.v2.s32 {%0, %1}, [%2];", out("=r") a, out("=r") b, in("l") p, options(register_only)); }
        [a, b]
    }
    #[device] #[inline(always)] unsafe fn ldg4i(p: *const i32) -> [i32; 4] {
        let (a, b, c, d): (i32, i32, i32, i32);
        unsafe { ptx_asm!("ld.global.nc.v4.s32 {%0, %1, %2, %3}, [%4];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("l") p, options(register_only)); }
        [a, b, c, d]
    }
    // c += a [8 rows][16] . b [16][8 columns], both 32-bit words of the warp's fragments
    #[device] #[inline(always)] unsafe fn mma8(c: [i32; 2], a: i32, b: i32) -> [i32; 2] {
        let (mut x, mut y) = (c[0], c[1]);
        unsafe { ptx_asm!("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};", inout("+r") x, inout("+r") y, in("r") a, in("r") b, options(register_only)); }
        [x, y]
    }
    #[device] #[inline(always)] fn i2f(v: i32) -> f32 { f32::from_bits(0x4B400000u32.wrapping_add(v as u32)) - 12582912.0 }
    #[device] #[inline(always)] fn add4(a: f32, u: &[f32; 4], v: &[f32; 4]) -> f32 { a + u[3].mul_add(v[3], u[2].mul_add(v[2], u[0].mul_add(v[0], u[1] * v[1]))) }

    const TM: i32 = 32; const TN: i32 = 32; const NR: usize = 2; const NC: usize = 2;

    #[kernel]
    pub unsafe fn fgemm(w: *const f32, x: *const f32, x_stride: i32, y: *mut f32, y_stride: i32, rows: i32, k: i32, t: i32) {
        static mut WS: SharedArray<F32x4, 288> = SharedArray::UNINIT;
        static mut XS: SharedArray<F32x4, 288> = SharedArray::UNINIT;
        unsafe {
            let ws = SharedArray::as_raw_mut_ptr(&raw mut WS); let xs = SharedArray::as_raw_mut_ptr(&raw mut XS);
            let tid = threadIdx_x() as i32; let (tx, ty) = (tid & 15, tid >> 4);
            let r0 = blockIdx_x() as i32 * TM; let t0 = blockIdx_y() as i32 * TN;
            let (r, c) = (r0 + (tid >> 3), (tid & 7) * 4); let tr = t0 + (tid >> 3);
            let (okw, okx) = (r < rows, tr < t);
            let wp = w.offset(r as isize * k as isize + c as isize); let xp = x.offset(tr as isize * x_stride as isize + c as isize);
            let slot = ((tid >> 3) * 9 + (tid & 7)) as isize;
            let mut acc = [[0f32; NC]; NR];
            let mut pw = [0f32; 4]; let mut px = [0f32; 4];
            if okw { pw = ldg4(wp); }
            if okx { px = ldg4(xp); }
            let mut k0 = 0;
            while k0 < k {
                *ws.offset(slot) = F32x4(pw);
                *xs.offset(slot) = F32x4(px);
                sync_threads();
                if k0 + 32 < k {
                    pw = [0.0; 4]; px = [0.0; 4];
                    if okw { pw = ldg4(wp.offset((k0 + 32) as isize)); }
                    if okx { px = ldg4(xp.offset((k0 + 32) as isize)); }
                }
                let mut c = 0usize;
                #[unroll]
                while c < 8 {
                    let xv = [(*xs.offset((tx * 9) as isize).add(c)).0, (*xs.offset(((tx + 16) * 9) as isize).add(c)).0];
                    let wv = [(*ws.offset((ty * 9) as isize).add(c)).0, (*ws.offset(((ty + 16) * 9) as isize).add(c)).0];
                    let mut i = 0usize;
                    #[unroll]
                    while i < NR {
                        let mut j = 0usize;
                        #[unroll]
                        while j < NC { acc[i][j] = add4(acc[i][j], &wv[i], &xv[j]); j += 1; }
                        i += 1;
                    }
                    c += 1;
                }
                sync_threads();
                k0 += 32;
            }
            let mut i = 0usize;
            #[unroll]
            while i < NR {
                let mut j = 0usize;
                #[unroll]
                while j < NC {
                    let r = r0 + ty + 16 * i as i32; let tt = t0 + tx + 16 * j as i32;
                    if r < rows && tt < t { *y.offset(tt as isize * y_stride as isize + r as isize) = acc[i][j]; }
                    j += 1;
                }
                i += 1;
            }
        }
    }

    #[kernel]
    pub unsafe fn mmq_tc(w: *const u8, _u: *const u8, xq: *const i8, xd: *const f32, y: *mut f32, rows: i32, k: i32, t: i32) {
        static mut XS: SharedArray<U32x4, 256> = SharedArray::UNINIT;
        static mut XDS: SharedArray<F32x2, 64> = SharedArray::UNINIT;
        unsafe {
            let xs = SharedArray::as_raw_mut_ptr(&raw mut XS); let xds = SharedArray::as_raw_mut_ptr(&raw mut XDS);
            let tid = threadIdx_x() as i32; let (lane, wid) = (tid & 31, tid >> 5); let (g, q) = (lane >> 2, lane & 3);
            let t0 = blockIdx_x() as i32 * 64; let r0 = blockIdx_y() as i32 * 128; let nb = k / 32;
            let row = [r0 + 16 * wid + g, r0 + 16 * wid + g + 8];
            let ok = [row[0] < rows, row[1] < rows];
            let (lr, lc) = (tid >> 2, tid & 3); let (okx, okd) = (t0 + lr < t, tid < 128 && t0 + (tid >> 1) < t);
            let wp = [w.offset(row[0] as isize * k as isize).cast::<i32>().offset(2 * q as isize), w.offset(row[1] as isize * k as isize).cast::<i32>().offset(2 * q as isize)];
            let sc = w.offset(rows as isize * k as isize).cast::<f16>();
            let sp = [sc.offset(row[0] as isize * nb as isize), sc.offset(row[1] as isize * nb as isize)];
            let xp = xq.offset((t0 + lr) as isize * k as isize).cast::<i32>().offset(4 * lc as isize);
            let dp = xd.offset((t0 + (tid >> 1)) as isize * nb as isize + (tid & 1) as isize);
            let mut acc = [[[0f32; 2]; 8]; 2];
            let mut pw = [[[0i32; 2]; 2]; 2]; let mut pd = [[0f32; 2]; 2]; let mut px = [0i32; 4]; let mut pxd = 0f32;
            let mut kk = 0; let mut k0 = -64;
            // k0 = -64: only the first request
            while k0 < k {
                let (cw, cd) = (pw, pd);
                if k0 >= 0 {
                    *xs.offset(((lc >> 1) * 128 + lr * 2 + (lc & 1)) as isize) = U32x4([px[0] as u32, px[1] as u32, px[2] as u32, px[3] as u32]);
                    if tid < 128 { *xds.cast::<f32>().offset(((tid & 1) * 64 + (tid >> 1)) as isize) = pxd; }
                    sync_threads();
                }
                if kk < k {
                    let mut a = 0usize;
                    #[unroll]
                    while a < 2 {
                        let mut b = 0usize;
                        #[unroll]
                        while b < 2 {
                            if ok[a] {
                                pw[a][b] = ldg2i(wp[a].offset((kk / 4) as isize).add(8 * b));
                                pd[a][b] = *sp[a].offset((kk / 32) as isize).add(b) as f32;
                            }
                            b += 1;
                        }
                        a += 1;
                    }
                    if okx { px = ldg4i(xp.offset((kk / 4) as isize)); }
                    if okd { pxd = *dp.offset((kk / 32) as isize); }
                }
                if k0 >= 0 {
                    let xr = xs.cast::<U32x2>().offset((g * 4 + q) as isize); let dr = xds.offset(q as isize);
                    let mut b = 0usize;
                    #[unroll]
                    while b < 2 {
                        let mut j = 0usize;
                        #[unroll]
                        while j < 8 {
                            let xv = (*xr.add(256 * b + 32 * j)).0;
                            let dx = (*dr.add(32 * b + 4 * j)).0;
                            let mut a = 0usize;
                            #[unroll]
                            while a < 2 {
                                let c = mma8(mma8([0, 0], cw[a][b][0], xv[0] as i32), cw[a][b][1], xv[1] as i32);
                                acc[a][j][0] = (cd[a][b] * dx[0]).mul_add(i2f(c[0]), acc[a][j][0]);
                                acc[a][j][1] = (cd[a][b] * dx[1]).mul_add(i2f(c[1]), acc[a][j][1]);
                                a += 1;
                            }
                            j += 1;
                        }
                        b += 1;
                    }
                    sync_threads();
                }
                k0 += 64; kk += 64;
            }
            let mut j = 0usize;
            #[unroll]
            while j < 8 {
                let mut i = 0usize;
                #[unroll]
                while i < 2 {
                    let tt = t0 + 8 * j as i32 + 2 * q + i as i32;
                    if tt < t {
                        if ok[0] { *y.offset(tt as isize * rows as isize + row[0] as isize) = acc[0][j][i]; }
                        if ok[1] { *y.offset(tt as isize * rows as isize + row[1] as isize) = acc[1][j][i]; }
                    }
                    i += 1;
                }
                j += 1;
            }
        }
    }
}
fn main() {}
