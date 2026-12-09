//! sm_61 kernels (kernels/*.cu, built by build.rs) and a minimal cudart wrapper.
//!
//! GPU tests run only with `WM_GPU_TESTS=1` (and `WM_GPU=<index>`, default 0), so `cargo test` stays safe while the
//! cards are busy with benchmarks.
use std::ffi::{c_void, CStr};
use std::os::raw::{c_char, c_int};

#[allow(non_snake_case)]
mod sys {
    use super::*;
    extern "C" {
        pub fn cudaSetDevice(d: c_int) -> c_int;
        pub fn cudaMalloc(p: *mut *mut c_void, n: usize) -> c_int;
        pub fn cudaFree(p: *mut c_void) -> c_int;
        pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, n: usize, kind: c_int) -> c_int;
        pub fn cudaDeviceSynchronize() -> c_int;
        pub fn cudaGetErrorString(e: c_int) -> *const c_char;
        pub fn cudaEventCreate(e: *mut *mut c_void) -> c_int;
        pub fn cudaEventRecord(e: *mut c_void, s: *mut c_void) -> c_int;
        pub fn cudaEventSynchronize(e: *mut c_void) -> c_int;
        pub fn cudaEventElapsedTime(ms: *mut f32, a: *mut c_void, b: *mut c_void) -> c_int;
        pub fn cudaEventDestroy(e: *mut c_void) -> c_int;
        pub fn wm_quantize_x_q8(
            x: *const f32,
            xq: *mut i8,
            xd: *mut f32,
            n: c_int,
            s: *mut c_void,
        ) -> c_int;
        pub fn wm_q8_0_matvec_dp4a(
            w: *const c_void,
            xq: *const i8,
            xd: *const f32,
            y: *mut f32,
            rows: c_int,
            k: c_int,
            t: c_int,
            s: *mut c_void,
        ) -> c_int;
        pub fn wm_hc_gr_a(
            h: *const f32,
            nw: *const f32,
            wd: *const c_void,
            wi: *const c_void,
            pre_p: *mut f32,
            inj_p: *mut f32,
            rstd: *mut f32,
            t: c_int,
            eps: f32,
            s: *mut c_void,
        ) -> c_int;
        pub fn wm_hc_gr_b(
            h: *const f32,
            nw: *const f32,
            rstd: *const f32,
            pre_p: *const f32,
            inj_p: *const f32,
            inj: *mut f32,
            wu: *const c_void,
            x: *mut f32,
            t: c_int,
            s: *mut c_void,
        ) -> c_int;
        pub fn wm_q8_0_matvec_f32(
            w: *const c_void,
            x: *const f32,
            y: *mut f32,
            rows: c_int,
            k: c_int,
            t: c_int,
            s: *mut c_void,
        ) -> c_int;
    }
}

#[derive(Debug)]
pub struct CudaError(pub i32, pub String);
impl std::fmt::Display for CudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cuda error {}: {}", self.0, self.1)
    }
}
impl std::error::Error for CudaError {}
pub type Result<T> = std::result::Result<T, CudaError>;

fn ck(e: c_int) -> Result<()> {
    if e == 0 {
        Ok(())
    } else {
        // SAFETY: cudart returns a static NUL-terminated string for any error code.
        let s = unsafe { CStr::from_ptr(sys::cudaGetErrorString(e)) }
            .to_string_lossy()
            .into_owned();
        Err(CudaError(e, s))
    }
}

pub fn set_device(d: i32) -> Result<()> {
    ck(unsafe { sys::cudaSetDevice(d) })
}
pub fn synchronize() -> Result<()> {
    ck(unsafe { sys::cudaDeviceSynchronize() })
}

/// A device allocation of `len` elements of T (plain-old-data only).
pub struct DeviceBuffer<T: Copy> {
    ptr: *mut c_void,
    len: usize,
    _t: std::marker::PhantomData<T>,
}

impl<T: Copy> DeviceBuffer<T> {
    pub fn new(len: usize) -> Result<Self> {
        let mut ptr = std::ptr::null_mut();
        ck(unsafe { sys::cudaMalloc(&mut ptr, len.max(1) * std::mem::size_of::<T>()) })?;
        Ok(DeviceBuffer {
            ptr,
            len,
            _t: std::marker::PhantomData,
        })
    }
    pub fn from_slice(h: &[T]) -> Result<Self> {
        let b = Self::new(h.len())?;
        ck(unsafe {
            sys::cudaMemcpy(
                b.ptr,
                h.as_ptr() as *const c_void,
                std::mem::size_of_val(h),
                1,
            )
        })?;
        Ok(b)
    }
    pub fn to_vec(&self) -> Result<Vec<T>> {
        let mut v = Vec::with_capacity(self.len);
        // SAFETY: cudaMemcpy fills exactly len elements before set_len; T is Copy (POD by contract).
        unsafe {
            ck(sys::cudaMemcpy(
                v.as_mut_ptr() as *mut c_void,
                self.ptr,
                self.len * std::mem::size_of::<T>(),
                2,
            ))?;
            v.set_len(self.len);
        }
        Ok(v)
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr as *mut T
    }
}

impl<T: Copy> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        unsafe { sys::cudaFree(self.ptr) };
    }
}

/// Times `f` on the default stream with CUDA events; returns the median of `reps` runs in ms (after one warm-up).
pub fn time_ms(reps: usize, mut f: impl FnMut() -> Result<()>) -> Result<f32> {
    let (mut a, mut b) = (std::ptr::null_mut(), std::ptr::null_mut());
    unsafe {
        ck(sys::cudaEventCreate(&mut a))?;
        ck(sys::cudaEventCreate(&mut b))?;
    }
    f()?;
    synchronize()?;
    let mut t = vec![];
    for _ in 0..reps {
        let mut ms = 0f32;
        unsafe {
            ck(sys::cudaEventRecord(a, std::ptr::null_mut()))?;
            f()?;
            ck(sys::cudaEventRecord(b, std::ptr::null_mut()))?;
            ck(sys::cudaEventSynchronize(b))?;
            ck(sys::cudaEventElapsedTime(&mut ms, a, b))?;
        }
        t.push(ms);
    }
    unsafe {
        sys::cudaEventDestroy(a);
        sys::cudaEventDestroy(b);
    }
    t.sort_by(|x, y| x.partial_cmp(y).unwrap());
    Ok(t[t.len() / 2])
}

/// y[t][rows] = W(Q8_0, rows x k) * x[t][k] for t in 1..=4 tokens. All pointers are device memory.
pub fn q8_0_matvec_f32(
    w: &DeviceBuffer<u8>,
    x: &DeviceBuffer<f32>,
    y: &mut DeviceBuffer<f32>,
    rows: usize,
    k: usize,
    t: usize,
) -> Result<()> {
    assert!(k % 32 == 0 && (1..=4).contains(&t));
    assert!(w.len() >= rows * k / 32 * 34 && x.len() >= t * k && y.len() >= t * rows);
    ck(unsafe {
        sys::wm_q8_0_matvec_f32(
            w.ptr as *const c_void,
            x.as_ptr(),
            y.as_mut_ptr(),
            rows as c_int,
            k as c_int,
            t as c_int,
            std::ptr::null_mut(),
        )
    })
}

/// Quantize f32 activations (len multiple of 32) to int8 per 32-block + f32 scales, for the DP4A kernels.
pub fn quantize_x_q8(
    x: &DeviceBuffer<f32>,
    xq: &mut DeviceBuffer<i8>,
    xd: &mut DeviceBuffer<f32>,
    n: usize,
) -> Result<()> {
    assert!(n % 32 == 0 && x.len() >= n && xq.len() >= n && xd.len() >= n / 32);
    ck(unsafe {
        sys::wm_quantize_x_q8(
            x.as_ptr(),
            xq.as_mut_ptr(),
            xd.as_mut_ptr(),
            n as c_int,
            std::ptr::null_mut(),
        )
    })
}

/// y[t][rows] = W(Q8_0) * dequant(xq[t]) with DP4A; xq/xd from `quantize_x_q8` over t*k values.
pub fn q8_0_matvec_dp4a(
    w: &DeviceBuffer<u8>,
    xq: &DeviceBuffer<i8>,
    xd: &DeviceBuffer<f32>,
    y: &mut DeviceBuffer<f32>,
    rows: usize,
    k: usize,
    t: usize,
) -> Result<()> {
    assert!(k % 32 == 0 && (1..=4).contains(&t));
    assert!(
        w.len() >= rows * k / 32 * 34
            && xq.len() >= t * k
            && xd.len() >= t * k / 32
            && y.len() >= t * rows
    );
    ck(unsafe {
        sys::wm_q8_0_matvec_dp4a(
            w.ptr as *const c_void,
            xq.as_ptr(),
            xd.as_ptr(),
            y.as_mut_ptr(),
            rows as c_int,
            k as c_int,
            t as c_int,
            std::ptr::null_mut(),
        )
    })
}

/// Scratch for the hyper-connection GatedResidual (Qwen4: D 2048, HC 4, R 256), T <= 4 tokens.
pub struct HcScratch {
    /// Split-K partials: pre [4][t][256], inj_p [4][t][4].
    pub pre: DeviceBuffer<f32>,
    pub inj_p: DeviceBuffer<f32>,
    pub inj: DeviceBuffer<f32>,
    pub rstd: DeviceBuffer<f32>,
}
impl HcScratch {
    pub fn new() -> Result<Self> {
        Ok(HcScratch {
            pre: DeviceBuffer::new(4 * 4 * 256)?,
            inj_p: DeviceBuffer::new(4 * 16)?,
            inj: DeviceBuffer::new(16)?,
            rstd: DeviceBuffer::new(16)?,
        })
    }
}

/// GatedResidual (docs/QWEN4_MATH.md): x [t][2048] from h [t][8192]; inj [t][4] in `sc.inj` when `w_inj` is given.
#[allow(clippy::too_many_arguments)]
pub fn hc_gated_residual(
    h: &DeviceBuffer<f32>,
    norm_w: &DeviceBuffer<f32>,
    w_down: &DeviceBuffer<u8>,
    w_up: &DeviceBuffer<u8>,
    w_inj: Option<&DeviceBuffer<u8>>,
    sc: &mut HcScratch,
    x: &mut DeviceBuffer<f32>,
    t: usize,
    eps: f32,
) -> Result<()> {
    assert!(
        (1..=4).contains(&t) && h.len() >= t * 8192 && norm_w.len() >= 8192 && x.len() >= t * 2048
    );
    assert!(w_down.len() >= 256 * 8192 / 32 * 34 && w_up.len() >= 8192 * 256 / 32 * 34);
    let wi = w_inj
        .map(|b| b.ptr as *const c_void)
        .unwrap_or(std::ptr::null());
    unsafe {
        ck(sys::wm_hc_gr_a(
            h.as_ptr(),
            norm_w.as_ptr(),
            w_down.ptr,
            wi,
            sc.pre.as_mut_ptr(),
            sc.inj_p.as_mut_ptr(),
            sc.rstd.as_mut_ptr(),
            t as c_int,
            eps,
            std::ptr::null_mut(),
        ))?;
        ck(sys::wm_hc_gr_b(
            h.as_ptr(),
            norm_w.as_ptr(),
            sc.rstd.as_ptr(),
            sc.pre.as_ptr(),
            if wi.is_null() { std::ptr::null() } else { sc.inj_p.as_ptr() },
            sc.inj.as_mut_ptr(),
            w_up.ptr,
            x.as_mut_ptr(),
            t as c_int,
            std::ptr::null_mut(),
        ))
    }
}

pub fn gpu_tests_enabled() -> Option<i32> {
    if std::env::var("WM_GPU_TESTS").ok().as_deref() == Some("1") {
        Some(
            std::env::var("WM_GPU")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
        )
    } else {
        None
    }
}
