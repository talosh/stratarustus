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
        pub fn cudaStreamCreateWithPriority(s: *mut *mut c_void, flags: u32, priority: c_int) -> c_int;
        pub fn cudaStreamSynchronize(s: *mut c_void) -> c_int;
        pub fn cudaStreamBeginCapture(s: *mut c_void, mode: c_int) -> c_int;
        pub fn cudaStreamEndCapture(s: *mut c_void, g: *mut *mut c_void) -> c_int;
        pub fn cudaGraphInstantiate(e: *mut *mut c_void, g: *mut c_void, flags: u64) -> c_int;
        pub fn cudaGraphLaunch(e: *mut c_void, s: *mut c_void) -> c_int;
        pub fn cudaGraphExecDestroy(e: *mut c_void) -> c_int;
        pub fn cudaGraphDestroy(g: *mut c_void) -> c_int;
        pub fn cudaMalloc(p: *mut *mut c_void, n: usize) -> c_int;
        pub fn cudaFree(p: *mut c_void) -> c_int;
        pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, n: usize, kind: c_int) -> c_int;
        pub fn cudaDeviceSynchronize() -> c_int;
        pub fn cudaGetErrorString(e: c_int) -> *const c_char;
        pub fn cudaGetLastError() -> c_int;
        pub fn cudaEventCreate(e: *mut *mut c_void) -> c_int;
        pub fn cudaEventRecord(e: *mut c_void, s: *mut c_void) -> c_int;
        pub fn cudaEventRecordWithFlags(e: *mut c_void, s: *mut c_void, flags: u32) -> c_int;
        pub fn cudaEventSynchronize(e: *mut c_void) -> c_int;
        pub fn cudaEventElapsedTime(ms: *mut f32, a: *mut c_void, b: *mut c_void) -> c_int;
        pub fn cudaEventDestroy(e: *mut c_void) -> c_int;
        pub fn cudaEventCreateWithFlags(e: *mut *mut c_void, flags: u32) -> c_int;
        pub fn cudaStreamWaitEvent(s: *mut c_void, e: *mut c_void, flags: u32) -> c_int;
        pub fn cudaHostAlloc(p: *mut *mut c_void, n: usize, flags: u32) -> c_int;
        pub fn wm_xchg_put(x: *const f32, slots: *mut f32, seq: *mut u32, done: *mut u32, n: c_int, s: *mut c_void) -> c_int;
        pub fn wm_xchg_inject(
            h: *mut f32, own: *const f32, other_slots: *const f32, own_seq: *const u32, other_seq: *const u32, inj: *const f32,
            n: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn wm_copy_f32(dst: *mut f32, src: *const f32, n: c_int, s: *mut c_void) -> c_int;
        pub fn wm_copy3(d0: *mut c_void, s0: *const c_void, n0: c_int, d1: *mut c_void, s1: *const c_void, n1: c_int, d2: *mut c_void, s2: *const c_void, n2: c_int, s: *mut c_void) -> c_int;
        pub fn wm_topk_sum(x: *const f32, n: c_int, k: c_int, val: *mut f32, idx: *mut i32, flag: *mut i32, ws: *mut i32, out: *mut f32, s: *mut c_void) -> c_int;
        pub fn wm_mtp_top_prob(x: *const f32, n: c_int, out: *mut f32, s: *mut c_void) -> c_int;
        pub fn wm_mtp_top_sum(x: *const f32, n: c_int, out: *mut f32, s: *mut c_void) -> c_int;
        pub fn wm_expand_streams(h: *mut f32, e: *const f32, rows: c_int, s: *mut c_void) -> c_int;
        pub fn wm_attn_scratch_slot(slot: c_int);
        pub fn cudaDeviceGetAttribute(v: *mut c_int, attr: c_int, dev: c_int) -> c_int;
        pub fn cudaGetDevice(d: *mut c_int) -> c_int;
        pub fn wm_qsa_keys(wk: *const c_void, wf32: c_int, kn: *const f32, x: *const f32, x_stride: c_int, raw: *mut f32, comp: *mut f32, pos: *const i32, t: c_int, rope_dims: c_int, base: f32, eps: f32, s: *mut c_void) -> c_int;
        pub fn wm_qsa_select(
            wq: *const c_void, wf32: c_int, qn: *const f32, x: *const f32, x_stride: c_int, comp: *const f32, qbuf: *mut f32, gs: *mut f32, gs_stride: c_int, sel: *mut i32,
            pos: *const i32, t: c_int, rope_dims: c_int, base: f32, eps: f32, sms: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn wm_attn_sel_rows(
            qg: *const f32, k: *const f32, v: *const f32, q_norm: *const f32, k_norm: *const f32, q: *mut f32, kc: *mut f32, vc: *mut f32, sel: *const i32,
            scs: *mut f32, part: *mut f32, o: *mut f32, pos: *const i32, rope_dims: c_int, base: f32, eps: f32, nh: c_int, nkv: c_int, t: c_int,
            in_stride: c_int, o_stride: c_int, prep: c_int, dense_skip: c_int, s: *mut c_void, pt: *const i32, hk: *const *mut c_void, hv: *const *mut c_void, ring: c_int,
        ) -> c_int;
        pub fn wm_ring_sel(pos: *const i32, t: c_int, ring: c_int, sel: *mut i32, s: *mut c_void) -> c_int;
        pub fn wm_qx_needs(planes: *mut c_int, f32: *mut c_int) -> c_int;
        pub fn wm_qx_register(q: *const i8, cap: usize, f: *mut f32, q2: *mut i8, d2: *mut f32, q3: *mut i8, d3: *mut f32) -> c_int;
        pub fn wm_qx_unregister(q: *const i8) -> c_int;
        pub fn wm_prec_tag(p: *const c_void, n: usize, tag: *const std::os::raw::c_char) -> c_int;
        pub fn wm_qx_count() -> c_int;
        pub fn wm_act_f32() -> c_int;
        pub fn wm_act_fixed() -> c_int;
        pub fn wm_act_split() -> c_int;
        pub fn wm_act_set_prefill_phase(on: c_int) -> c_int;
        pub fn wm_act_planes() -> c_int;
        pub fn wm_act_tail() -> c_int;
        pub fn wm_x2_weights(p: *const c_void, n: usize) -> c_int;
        pub fn wm_x2_reset();
        pub fn wm_gr_scratch_slot(slot: c_int);
        pub fn wm_mtp_rms_norm(x: *const f32, w: *const f32, y: *mut f32, n: c_int, rows: c_int, eps: f32, s: *mut c_void) -> c_int;
        pub fn wm_mtp_bcast_add(r: *mut f32, h2: *const f32, e: *const f32, rows: c_int, s: *mut c_void) -> c_int;
        pub fn wm_mtp_gate_up_q8(ex: *const c_void, blob: usize, ids: *const i32, xq: *const i8, xd: *const f32, a: *mut f32, ff: c_int, k: c_int, rows: c_int, s: *mut c_void) -> c_int;
        pub fn wm_mtp_down_q8(ex: *const c_void, blob: usize, ids: *const i32, w: *const f32, a: *const f32, y: *mut f32, ff: c_int, k: c_int, rows: c_int, s: *mut c_void) -> c_int;
        pub fn cudaFreeHost(p: *mut c_void) -> c_int;
        pub fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, n: usize, kind: c_int, s: *mut c_void) -> c_int;
        pub fn cudaDeviceCanAccessPeer(can: *mut c_int, dev: c_int, peer: c_int) -> c_int;
        pub fn cudaDeviceGetP2PAttribute(value: *mut c_int, attr: c_int, src: c_int, dst: c_int) -> c_int;
        pub fn cudaDeviceEnablePeerAccess(peer: c_int, flags: u32) -> c_int;
        pub fn cudaMemcpyPeerAsync(dst: *mut c_void, dst_dev: c_int, src: *const c_void, src_dev: c_int, n: usize, s: *mut c_void) -> c_int;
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
        pub fn wm_q8_planes_matvec(
            w: *const u8, xq: *const i8, xd: *const f32, y: *mut f32,
            rows: c_int, k: c_int, stream: *mut c_void,
        ) -> c_int;
        pub fn wm_q8_planes_matvec2(
            w: *const u8, xq: *const i8, xd: *const f32, y: *mut f32, y2: *mut f32, rows: c_int, k: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn wm_q8_planes_gather(
            w: *const u8, idx: *const i32, xq: *const i8, xd: *const f32, y: *mut f32, n: c_int, wrows: c_int, k: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn wm_q8_planes_matvec_t(
            w: *const u8, xq: *const i8, xd: *const f32, y: *mut f32, rows: c_int, k: c_int, t: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn wm_q8_planes_swiglu(
            gate: *const u8, up: *const u8, xq: *const i8, xd: *const f32, a: *mut f32,
            rows: c_int, k: c_int, stream: *mut c_void,
        ) -> c_int;
        pub fn wm_q8_planes_matvec_x(w: *const u8, gate: *const u8, x: *const f32, y: *mut f32, rows: c_int, k: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn wm_q8_planes_swiglu_t(gate: *const u8, up: *const u8, xq: *const i8, xd: *const f32, a: *mut f32, rows: c_int, k: c_int, t: c_int, s: *mut c_void) -> c_int;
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
            planes: c_int,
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
            planes: c_int,
            s: *mut c_void,
        ) -> c_int;
        pub fn wm_moe_route(logits: *const f32, n_exp: c_int, k: c_int, ids: *mut i32, w: *mut f32, s: *mut c_void) -> c_int;
        pub fn wm_moe_down_mix_p(down: *const c_void, bank: *const c_void, map: *const i32, dt: c_int, ids: *const i32, w: *const f32, a: *const f32, y: *mut f32, ff: c_int, dim: c_int, k: c_int, s: *mut c_void) -> c_int;
        pub fn wm_moe_route_forced(logits: *const f32, n_exp: c_int, k: c_int, forced: *const i32, ids: *mut i32, w: *mut f32, s: *mut c_void) -> c_int;
        pub fn wm_moe_gate_up_q6k(
            gate: *const c_void,
            up: *const c_void,
            ids: *const i32,
            x: *const f32,
            a: *mut f32,
            ff: c_int,
            dim: c_int,
            k: c_int,
            s: *mut c_void,
        ) -> c_int;
        pub fn wm_moe_gate_up_q6k_p(
            gate: *const c_void, up: *const c_void, ids: *const i32, x: *const f32, a: *mut f32,
            ff: c_int, dim: c_int, k: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn wm_moe_down_q6k_p(
            down: *const c_void, ids: *const i32, w: *const f32, a: *const f32, y: *mut f32,
            ff: c_int, dim: c_int, k: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn wm_moe_gate_up_route_q6k_p(
            gate: *const c_void, up: *const c_void, logits: *const f32, n_exp: c_int, k: c_int, ids: *mut i32, w: *mut f32,
            x: *const f32, a: *mut f32, ff: c_int, dim: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn wm_argmax_shard(x: *const f32, n: c_int, out: *mut f32, s: *mut c_void) -> c_int;
        pub fn wm_topk_rows(x: *const f32, n: c_int, k: c_int, rows: c_int, val: *mut f32, idx: *mut i32, flag: *mut i32, ws: *mut i32, s: *mut c_void) -> c_int;
        pub fn wm_topk_ws_ints(rows: c_int) -> c_int;
        pub fn wm_moe_gate_up_q8(ex: *const c_void, blob: usize, ids: *const i32, x: *const f32, a: *mut f32, ff: c_int, dim: c_int, k: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn wm_moe_down_q8(ex: *const c_void, blob: usize, ids: *const i32, w: *const f32, a: *const f32, y: *mut f32, ff: c_int, dim: c_int, k: c_int, t: c_int, s: *mut c_void) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub fn wm_moe_gate_up_sh_q8(ex: *const c_void, blob: usize, ids: *const i32, x: *const f32, a: *mut f32, ff: c_int, dim: c_int, t: c_int, sd: *const u8, sa: *const f32, o: *mut f32, s: *mut c_void) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub fn wm_moe_down_add_q8(ex: *const c_void, blob: usize, ids: *const i32, w: *const f32, a: *const f32, y: *mut f32, ff: c_int, dim: c_int, t: c_int, o: *const f32, lg: *const f32, rr: c_int, ne: c_int, put: *mut f32, s: *mut c_void) -> c_int;
        pub fn wm_moe_gate_up_q6k_pt(
            gate: *const c_void, up: *const c_void, ids: *const i32, x: *const f32, a: *mut f32, ff: c_int, dim: c_int, k: c_int, t: c_int,
            s: *mut c_void,
        ) -> c_int;
        pub fn wm_moe_down_q6k_pt(
            down: *const c_void, ids: *const i32, w: *const f32, a: *const f32, y: *mut f32, ff: c_int, dim: c_int, k: c_int, t: c_int,
            s: *mut c_void,
        ) -> c_int;
        // T124
        #[allow(clippy::too_many_arguments)]
        pub fn wm_moe_head_win(wr: *const f32, wg: *const u8, wu: *const u8, x: *const f32, lg: *mut f32, sa: *mut f32, ids: *mut c_int, w: *mut f32, cnt: *mut c_int, dim: c_int, t: c_int, s: *mut c_void) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub fn wm_moe_gate_up_sh_q6k_pt(
            gate: *const c_void, up: *const c_void, ids: *const c_int, x: *const f32, a: *mut f32, ff: c_int, dim: c_int, t: c_int, sd: *const u8, sa: *const f32, o: *mut f32, s: *mut c_void,
        ) -> c_int;
        pub fn wm_moe_down_add_q6k_pt(
            down: *const c_void, ids: *const i32, w: *const f32, a: *const f32, y: *mut f32, ff: c_int, dim: c_int, k: c_int, t: c_int, o: *const f32,
            lg: *const f32, rr: c_int, ne: c_int, put: *mut f32, s: *mut c_void,
        ) -> c_int;
        pub fn wm_moe_fused_init() -> c_int;
        pub fn wm_moe_fused_q6k_pt(
            gate: *const c_void, up: *const c_void, down: *const c_void, logits: *const f32, rr: c_int, n_exp: c_int, k: c_int, ids: *mut i32,
            w: *mut f32, x: *const f32, a: *mut f32, y: *mut f32, ff: c_int, dim: c_int, t: c_int, grid_cap: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn wm_f32_matvec_t(w: *const f32, x: *const f32, y: *mut f32, rows: c_int, k: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn wm_f32_matvec_v(w: *const f32, x: *const f32, y: *mut f32, rows: c_int, k: c_int, v: c_int, s: *mut c_void) -> c_int;
        pub fn wm_add_inject(h: *mut f32, o: *const f32, r: *const f32, inj: *const f32, s: *mut c_void) -> c_int;
        pub fn wm_add_inject_rows(h: *mut f32, o: *const f32, r: *const f32, inj: *const f32, t: c_int, s: *mut c_void) -> c_int;
        pub fn wm_gated_add_at(y: *mut f32, x: *const f32, gl: *const f32, n: c_int, s: *mut c_void) -> c_int;
        pub fn wm_moe_down_q6k(
            down: *const c_void,
            ids: *const i32,
            w: *const f32,
            a: *const f32,
            y: *mut f32,
            ff: c_int,
            dim: c_int,
            k: c_int,
            s: *mut c_void,
        ) -> c_int;
        pub fn wm_ple(
            key: *const f32,
            value: *const f32,
            gk: *const f32,
            gq: *const f32,
            gc: *const f32,
            conv_w: *const f32,
            gv: *mut f32,
            gvn: *mut f32,
            ring: *mut f32,
            h: *mut f32,
            pos: *const i32,
            eps: f32,
            s: *mut c_void,
        ) -> c_int;
        pub fn wm_f32_matvec(w: *const f32, x: *const f32, y: *mut f32, rows: c_int, k: c_int, s: *mut c_void) -> c_int;
        pub fn wm_hc_inject(h: *mut f32, o: *const f32, inj: *const f32, s: *mut c_void) -> c_int;
        pub fn wm_swiglu(g: *const f32, u: *const f32, a: *mut f32, n: c_int, s: *mut c_void) -> c_int;
        pub fn wm_axpy(y: *mut f32, x: *const f32, w: f32, n: c_int, s: *mut c_void) -> c_int;
        pub fn wm_gated_add(y: *mut f32, x: *const f32, gl: *const f32, n: c_int, s: *mut c_void) -> c_int;
        pub fn wm_stream_mean(h: *const f32, out: *mut f32, s: *mut c_void) -> c_int;
        pub fn wm_attn_set_score8(on: c_int) -> c_int;
        pub fn wm_attn_kv16() -> c_int;
        pub fn wm_attn_decode_rows(
            qg: *const f32, k: *const f32, v: *const f32, q_norm: *const f32, k_norm: *const f32, q: *mut f32, kc: *mut f32, vc: *mut f32,
            o: *mut f32, pos: *const i32, rope_dims: c_int, base: f32, eps: f32, nh: c_int, nkv: c_int, t: c_int, in_stride: c_int,
            o_stride: c_int, s: *mut c_void, pt: *const i32, hk: *const *mut c_void, hv: *const *mut c_void, ring: c_int, dense: c_int,
        ) -> c_int;
        pub fn wm_attn_decode(
            qg: *const f32,
            k: *const f32,
            v: *const f32,
            q_norm: *const f32,
            k_norm: *const f32,
            q: *mut f32,
            kc: *mut f32,
            vc: *mut f32,
            o: *mut f32,
            pos: *const i32,
            rope_dims: c_int,
            base: f32,
            eps: f32,
            nh: c_int,
            nkv: c_int,
            s: *mut c_void,
            pt: *const i32,
            hk: *const *mut c_void,
            hv: *const *mut c_void,
        ) -> c_int;
        pub fn wm_gdn_step_io(
            raw: *const f32, conv_w: *const f32, conv_in: *const f32, conv_out: *mut f32, c: *mut f32, z: *const f32, b: *const f32,
            a: *const f32, aa: *const f32, dt_bias: *const f32, norm: *const f32, s_in: *const f32, s_out: *mut f32, o: *mut f32,
            eps: f32, nk: c_int, nv: c_int, s: *mut c_void,
        ) -> c_int;
        pub fn wm_gdn_step(
            raw: *const f32,
            conv_w: *const f32,
            conv_state: *mut f32,
            c: *mut f32,
            z: *const f32,
            b: *const f32,
            a: *const f32,
            big_a: *const f32,
            dt_bias: *const f32,
            norm: *const f32,
            s_state: *mut f32,
            o: *mut f32,
            eps: f32,
            nk: c_int,
            nv: c_int,
            s: *mut c_void,
        ) -> c_int;
        pub fn wm_q6_k_matvec_f32(
            w: *const c_void,
            x: *const f32,
            y: *mut f32,
            rows: c_int,
            k: c_int,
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

thread_local! {
    static CUR_DEV: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
    /// E087: route this thread's launches to the current device's side stream
    static SIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
static STREAMS: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
static SIDE_STREAMS: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// E087: launch on the current device's side stream (`true`) or its main stream (`false`). The side stream also
/// selects the second slot of the per-device kernel scratch (attention scores, GatedResidual prepasses, grouped experts), so work on
/// the two streams can overlap.
/// cudaProfilerStart (`on`) / cudaProfilerStop, for nsys capture ranges.
pub fn profiler(on: bool) {
    extern "C" {
        fn cudaProfilerStart() -> c_int;
        fn cudaProfilerStop() -> c_int;
    }
    unsafe {
        if on { cudaProfilerStart() } else { cudaProfilerStop() };
    }
}
/// The device `set_device` last made current on this thread.
pub fn cur_device() -> i32 {
    CUR_DEV.with(|c| c.get())
}
/// Whether this thread launches on the side streams (`set_side`).
pub fn side() -> bool {
    SIDE.with(|c| c.get())
}
pub fn set_side(on: bool) {
    SIDE.with(|c| c.set(on));
    unsafe {
        sys::wm_attn_scratch_slot(on as c_int);
        sys::wm_gr_scratch_slot(on as c_int);
        sys_rel::wm_dp_scratch_slot(on as c_int);
    }
}

thread_local!(static FRONT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
static FRONT_STREAMS: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
/// This thread launches on a third stream of each device, whose kernels go before those of all others after `main_first`. Only for kernels without scratch of their own.
pub fn set_front(on: bool) {
    FRONT.with(|c| c.set(on));
}

/// The priority of all streams but the side ones made from now on, and of their kernels in graphs captured from now on; 0 unless `main_first`.
static FIRST: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
/// Kernels of the side streams (`set_side`) get only the room the others leave. To be called before any stream is made; `WM_FIRST=0`: no difference.
pub fn main_first() {
    if std::env::var("WM_FIRST").as_deref() != Ok("0") {
        FIRST.store(-1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The stream every wrapper launches on: one blocking stream per device (created on first use; it orders with the
/// legacy default stream, so synchronous copies stay correct), which unlike the legacy stream can be captured into a
/// CUDA graph. `WM_LEGACY_STREAM=1` uses the legacy default stream instead.
pub fn cur_stream() -> *mut c_void {
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *LEGACY.get_or_init(|| std::env::var("WM_LEGACY_STREAM").as_deref() == Ok("1")) {
        return std::ptr::null_mut();
    }
    let d = CUR_DEV.with(|c| c.get()) as usize;
    let (front, side) = (FRONT.with(|c| c.get()), SIDE.with(|c| c.get()));
    let mut v = if front { &FRONT_STREAMS } else if side { &SIDE_STREAMS } else { &STREAMS }.lock().unwrap();
    if v.len() <= d {
        v.resize(d + 1, 0);
    }
    if v[d] == 0 {
        let mut st = std::ptr::null_mut();
        let first = FIRST.load(std::sync::atomic::Ordering::Relaxed) * if front { 2 } else { !side as i32 };
        // SAFETY: creates a stream on the current device (set_device has made d current on this thread).
        unsafe { sys::cudaStreamCreateWithPriority(&mut st, 0, first) };
        v[d] = st as usize;
    }
    v[d] as *mut c_void
}

pub fn set_device(d: i32) -> Result<()> {
    ck(unsafe { sys::cudaSetDevice(d) })?;
    // V6: per-thread stack limit (`WM_STACK` bytes; the driver reserves it for every resident thread), once per device
    thread_local!(static LIMITED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) });
    if (0..64).contains(&d) && LIMITED.with(|l| l.get() & (1 << d) == 0) {
        LIMITED.with(|l| l.set(l.get() | (1 << d)));
        // default 256 bytes (largest kernel frame 120 B, `tools/check_stack.sh`); `WM_STACK=0` keeps the driver's 1 KiB
        let v = std::env::var("WM_STACK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256);
        if v > 0 {
            extern "C" {
                fn cudaDeviceSetLimit(limit: c_int, value: usize) -> c_int;
            }
            ck(unsafe { cudaDeviceSetLimit(0, v) })?;
        }
    }
    CUR_DEV.with(|c| c.set(d));
    Ok(())
}
/// A captured, instantiated CUDA graph (may span devices). Capture with `capture_begin` / `capture_end` on the
/// current device's wrapper stream; launch on the same stream.
pub struct Graph {
    exec: *mut c_void,
    g: *mut c_void,
}
// SAFETY: graph handles are process-wide CUDA objects.
unsafe impl Send for Graph {}
/// Start capturing the current device's wrapper stream (relaxed mode: other host threads / cudaSetDevice allowed).
pub fn capture_begin() -> Result<()> {
    ck(unsafe { sys::cudaStreamBeginCapture(cur_stream(), 2) })?;
    CAPTURING.with(|c| c.set(true));
    Ok(())
}
thread_local!(static CAPTURING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
/// T009: whether this thread is between `capture_begin` and `capture_end`.
pub fn capturing() -> bool {
    CAPTURING.with(|c| c.get())
}
/// T024: a change made for the RTX 6000: `var` forces it on (anything but 0) or off (0); unset, it is on from compute
/// capability 7.0, so the P5000 keeps RC2's path.
pub fn turing(var: &str) -> bool {
    std::env::var(var).map_or_else(|_| compute_capability() >= 70, |v| v != "0")
}
/// A change that gains on every card (measured on sm_61 too): on unless `var` is 0.
pub fn on(var: &str) -> bool {
    std::env::var(var).map_or(true, |v| v != "0")
}
/// Compute capability of the current device as major * 10 + minor (cached per device).
pub fn compute_capability() -> i32 {
    // T024: WM_CC=61 runs the Pascal path on any card (kernels/cc.cuh reads it too)
    static FORCE: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    if let Some(v) = *FORCE.get_or_init(|| std::env::var("WM_CC").ok().and_then(|v| v.parse().ok()).filter(|&v| v > 0)) {
        return v;
    }
    static CC: std::sync::Mutex<[i32; 64]> = std::sync::Mutex::new([0; 64]);
    let d = cur_device().clamp(0, 63);
    let mut v = CC.lock().unwrap();
    if v[d as usize] == 0 {
        extern "C" {
            fn cudaDeviceGetAttribute(v: *mut c_int, attr: c_int, dev: c_int) -> c_int;
        }
        let (mut a, mut b) = (0, 0);
        // SAFETY: plain attribute queries (75 / 76: compute capability major / minor)
        unsafe {
            cudaDeviceGetAttribute(&mut a, 75, d);
            cudaDeviceGetAttribute(&mut b, 76, d);
        }
        v[d as usize] = a * 10 + b;
    }
    v[d as usize]
}
/// End the capture started on the current device's stream and instantiate it.
pub fn capture_end() -> Result<Graph> {
    CAPTURING.with(|c| c.set(false));
    let mut g = std::ptr::null_mut();
    ck(unsafe { sys::cudaStreamEndCapture(cur_stream(), &mut g) })?;
    let mut exec = std::ptr::null_mut();
    // 8 = cudaGraphInstantiateFlagUseNodePriority: a captured kernel has its stream's
    let flags = if FIRST.load(std::sync::atomic::Ordering::Relaxed) != 0 { 8 } else { 0 };
    ck(unsafe { sys::cudaGraphInstantiate(&mut exec, g, flags) })?;
    Ok(Graph { exec, g })
}
impl Graph {
    /// Launch on the current device's wrapper stream (the capture's origin device).
    pub fn launch(&self) -> Result<()> {
        ck(unsafe { sys::cudaGraphLaunch(self.exec, cur_stream()) })
    }
}
impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            sys::cudaGraphExecDestroy(self.exec);
            sys::cudaGraphDestroy(self.g);
        }
    }
}

/// Wait for all work on the current device's wrapper stream.
pub fn stream_synchronize() -> Result<()> {
    ck(unsafe { sys::cudaStreamSynchronize(cur_stream()) })
}
pub fn synchronize() -> Result<()> {
    ck(unsafe { sys::cudaDeviceSynchronize() })
}

// SAFETY: a device allocation is just an address valid in any host thread (the CUDA runtime is thread-safe); Rust's
// &/&mut rules still govern which thread may enqueue work that writes it.
unsafe impl<T: Copy> Send for DeviceBuffer<T> {}
unsafe impl<T: Copy> Sync for DeviceBuffer<T> {}
// SAFETY: page-locked memory is ordinary memory of the process, freed once; what the cards write there is ordered by events, as before
unsafe impl<T: Copy + Send> Send for PinnedHost<T> {}
unsafe impl<T: Copy + Sync> Sync for PinnedHost<T> {}

/// A device allocation of `len` elements of T (plain-old-data only).
pub mod mem;
pub mod nemo;

pub struct DeviceBuffer<T: Copy> {
    ptr: *mut c_void,
    len: usize,
    /// Memory inventory (`mem::`): device << 8 | tag of an owning allocation; `mem::VIEW` for views.
    acct: u16,
    _t: std::marker::PhantomData<T>,
}

impl<T: Copy> DeviceBuffer<T> {
    pub fn new(len: usize) -> Result<Self> {
        let mut ptr = std::ptr::null_mut();
        let bytes = len.max(1) * std::mem::size_of::<T>();
        if mem::arena_on() {
            if let Some(p) = mem::arena_alloc(bytes) {
                return Ok(DeviceBuffer { ptr: p, len, acct: mem::add_dev(bytes) | mem::ARENA_BIT, _t: std::marker::PhantomData });
            }
        }
        let rc = unsafe { sys::cudaMalloc(&mut ptr, bytes) };
        if rc != 0 {
            // C10: a failed allocation the caller recovers from (a fallback size, a demotion) must not leave the error in
            // cudart's last-error slot: the kernel wrappers return cudaGetLastError() and would report it as theirs
            unsafe { sys::cudaGetLastError() };
        }
        ck(rc)?;
        Ok(DeviceBuffer {
            ptr,
            len,
            acct: mem::add_dev(bytes),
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
    /// A buffer inside memory somebody else owns; dropping it frees nothing.
    /// # Safety
    /// `ptr` holds `len` elements of T for as long as the buffer is used.
    pub unsafe fn view(ptr: *mut T, len: usize) -> Self {
        DeviceBuffer { ptr: ptr.cast(), len, acct: mem::VIEW, _t: std::marker::PhantomData }
    }
    /// Host -> device copy into the start of this buffer.
    pub fn copy_from(&mut self, h: &[T]) -> Result<()> {
        assert!(h.len() <= self.len);
        ck(unsafe { sys::cudaMemcpy(self.ptr, h.as_ptr() as *const c_void, std::mem::size_of_val(h), 1) })
    }
    /// All bytes zero, on the current device's default stream.
    pub fn zero_async(&mut self) -> Result<()> {
        extern "C" {
            fn cudaMemsetAsync(p: *mut c_void, v: c_int, n: usize, s: *mut c_void) -> c_int;
        }
        // SAFETY: the allocation holds len elements of T; T is Copy (POD by contract)
        ck(unsafe { cudaMemsetAsync(self.ptr, 0, self.len * std::mem::size_of::<T>(), cur_stream()) })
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

/// A non-owning view of part of a `DeviceBuffer` (E049: one projection output read by several consumers).
pub struct DeviceSlice<'a, T: Copy> {
    b: std::mem::ManuallyDrop<DeviceBuffer<T>>,
    _l: std::marker::PhantomData<&'a DeviceBuffer<T>>,
}
impl<T: Copy> std::ops::Deref for DeviceSlice<'_, T> {
    type Target = DeviceBuffer<T>;
    fn deref(&self) -> &DeviceBuffer<T> {
        &self.b
    }
}
/// A non-owning mutable view of part of a `DeviceBuffer`.
pub struct DeviceSliceMut<'a, T: Copy> {
    b: std::mem::ManuallyDrop<DeviceBuffer<T>>,
    _l: std::marker::PhantomData<&'a mut DeviceBuffer<T>>,
}
impl<T: Copy> std::ops::Deref for DeviceSliceMut<'_, T> {
    type Target = DeviceBuffer<T>;
    fn deref(&self) -> &DeviceBuffer<T> {
        &self.b
    }
}
impl<T: Copy> std::ops::DerefMut for DeviceSliceMut<'_, T> {
    fn deref_mut(&mut self) -> &mut DeviceBuffer<T> {
        &mut self.b
    }
}
impl<T: Copy> DeviceBuffer<T> {
    /// Two writable views into disjoint ranges of this allocation.
    pub fn split_at_mut(&mut self, mid: usize) -> (DeviceSliceMut<'_, T>, DeviceSliceMut<'_, T>) {
        assert!(mid <= self.len);
        let ptr = self.ptr.cast::<T>();
        let view = |ptr: *mut T, len| DeviceSliceMut {
            b: std::mem::ManuallyDrop::new(DeviceBuffer { ptr: ptr.cast(), len, acct: mem::VIEW, _t: std::marker::PhantomData }),
            _l: std::marker::PhantomData,
        };
        // SAFETY: mid is in bounds, the two ranges cannot overlap, and the
        // views cannot outlive the exclusive borrow of the owning allocation.
        (view(ptr, mid), view(unsafe { ptr.add(mid) }, self.len - mid))
    }

    /// Elements off..off + len as a writable buffer (never freed through the view).
    pub fn slice_mut(&mut self, off: usize, len: usize) -> DeviceSliceMut<'_, T> {
        assert!(off + len <= self.len, "slice_mut {off}+{len} of {}", self.len);
        let ptr = unsafe { (self.ptr as *mut T).add(off) } as *mut c_void;
        DeviceSliceMut { b: std::mem::ManuallyDrop::new(DeviceBuffer { ptr, len, acct: mem::VIEW, _t: std::marker::PhantomData }), _l: std::marker::PhantomData }
    }
    /// Elements off..off + len as a read-only buffer (never freed through the view).
    pub fn slice(&self, off: usize, len: usize) -> DeviceSlice<'_, T> {
        assert!(off + len <= self.len, "slice {off}+{len} of {}", self.len);
        let ptr = unsafe { (self.ptr as *mut T).add(off) } as *mut c_void;
        DeviceSlice { b: std::mem::ManuallyDrop::new(DeviceBuffer { ptr, len, acct: mem::VIEW, _t: std::marker::PhantomData }), _l: std::marker::PhantomData }
    }
}

impl<T: Copy> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if self.acct == mem::VIEW {
            return;
        }
        mem::sub_dev(self.acct, self.len.max(1) * std::mem::size_of::<T>());
        if self.acct & mem::ARENA_BIT != 0 {
            mem::arena_free(self.ptr);
        } else {
            unsafe { sys::cudaFree(self.ptr) };
        }
    }
}

// ---- pinned host memory, events, async copies: the host-staged card-to-card exchange (HARDWARE.md: never peer access
// on the P5000s, whose only path is PCIe)

static PEERS: std::sync::Mutex<Vec<([i32; 2], bool)>> = std::sync::Mutex::new(Vec::new());
/// T108: the drafter's hand-overs go straight into the other card's memory where the cards have NVLink (`WM_MTP_PEER=0`: through the host).
/// Conversations share those buffers, ordered by card 0's one stream: not beside drafter passes on its side stream (`WM_MTP_SIDE=1`).
pub fn mtp_peer_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WM_MTP_PEER").as_deref() != Ok("0") && std::env::var("WM_MTP_SIDE").as_deref() != Ok("1"))
}
/// The card `d` exchanges with directly, once `peer_link` said yes.
pub(crate) fn peer_of(d: i32) -> Option<i32> {
    PEERS.lock().unwrap().iter().find(|(p, on)| *on && p.contains(&d)).map(|(p, _)| if p[0] == d { p[1] } else { p[0] })
}
/// NV1: whether the two cards exchange partials by writing straight into each other's memory over NVLink, instead of
/// through pinned host memory over PCIe. On when both directions report peer access with native atomics (NVLink; PCIe
/// peer access has no atomics) and `WM_NVLINK` is not `0`. Enables peer access on both cards the first time it says yes.
pub fn peer_link(devs: [i32; 2]) -> Result<bool> {
    let mut g = PEERS.lock().unwrap();
    if let Some(&(_, on)) = g.iter().find(|(d, _)| *d == devs) {
        return Ok(on);
    }
    // never on Pascal: the P5000s report peer access over PCIe, and using it is about 2000x slower (HARDWARE.md)
    let mut on = devs[0] != devs[1] && compute_capability() >= 70 && std::env::var("WM_NVLINK").as_deref() != Ok("0");
    for c in 0..2 {
        if on {
            let (mut access, mut atomics) = (0, 0);
            ck(unsafe { sys::cudaDeviceCanAccessPeer(&mut access, devs[c], devs[1 - c]) })?;
            // cudaDevP2PAttrNativeAtomicSupported = 3 (only asked when access is there: it errors otherwise)
            if access != 0 {
                ck(unsafe { sys::cudaDeviceGetP2PAttribute(&mut atomics, 3, devs[c], devs[1 - c]) })?;
            }
            on = access != 0 && atomics != 0;
        }
    }
    if on {
        let cur = cur_device();
        for c in 0..2 {
            set_device(devs[c])?;
            let r = unsafe { sys::cudaDeviceEnablePeerAccess(devs[1 - c], 0) };
            // 704: cudaErrorPeerAccessAlreadyEnabled
            if r != 0 && r != 704 {
                ck(r)?;
            }
        }
        set_device(cur)?;
        eprintln!("[nvlink] cards {} and {} exchange directly (peer writes)", devs[0], devs[1]);
    }
    g.push((devs, on));
    Ok(on)
}

/// Page-locked host memory, usable from every device (cudaHostAllocPortable).
pub struct PinnedHost<T: Copy> {
    ptr: *mut c_void,
    len: usize,
    acct: u16,
    _t: std::marker::PhantomData<T>,
}
impl<T: Copy> PinnedHost<T> {
    pub fn new(len: usize) -> Result<Self> {
        let mut ptr = std::ptr::null_mut();
        // portable | mapped: usable by DMA from every device, and addressable from kernels (UVA: same pointer)
        let bytes = len.max(1) * std::mem::size_of::<T>();
        ck(unsafe { sys::cudaHostAlloc(&mut ptr, bytes, 3) })?;
        Ok(PinnedHost { ptr, len, acct: mem::add_host(bytes), _t: std::marker::PhantomData })
    }
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: ptr owns len elements of T for the lifetime of self; callers synchronise before reading.
        unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.len) }
    }
    /// Host writes; callers make sure no pending device copy reads the buffer.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.len) }
    }
}
impl<T: Copy> Drop for PinnedHost<T> {
    fn drop(&mut self) {
        mem::sub_host(self.acct, self.len.max(1) * std::mem::size_of::<T>());
        unsafe { sys::cudaFreeHost(self.ptr) };
    }
}

/// Memory that is made first and page-locked afterwards: for tens of GiB much faster than `PinnedHost`, whose pages one thread zeroes.
pub struct LockedRam<M: std::ops::Deref<Target = [u8]>>(M);
extern "C" {
    fn cudaHostRegister(p: *mut c_void, bytes: usize, flags: std::os::raw::c_uint) -> c_int;
    fn cudaHostUnregister(p: *mut c_void) -> c_int;
}
impl<M: std::ops::Deref<Target = [u8]>> LockedRam<M> {
    /// Whole pages are locked, so `m` should start at one and have the last for itself.
    pub fn new(m: M) -> Result<Self> {
        // portable
        ck(unsafe { cudaHostRegister(m.as_ptr() as *mut c_void, m.len().max(1).next_multiple_of(4096), 1) })?;
        Ok(LockedRam(m))
    }
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }
    /// Async copy of `n` bytes from `off` to device memory `dst` on stream `s`.
    /// # Safety
    /// `dst` has room for them and stays allocated until the stream has run the copy; so does this memory.
    pub unsafe fn copy_to(&self, s: *mut c_void, dst: *mut u8, off: usize, n: usize) -> Result<()> {
        assert!(off + n <= self.0.len());
        ck(sys::cudaMemcpyAsync(dst.cast(), self.0.as_ptr().add(off) as *const c_void, n, 1, s))
    }
}
impl<M: std::ops::Deref<Target = [u8]>> Drop for LockedRam<M> {
    fn drop(&mut self) {
        unsafe { cudaHostUnregister(self.0.as_ptr() as *mut c_void) };
    }
}

/// A CUDA event without timing (for ordering, possibly across devices).
pub struct Event(*mut c_void);
impl Event {
    /// Created on the current device.
    pub fn new() -> Result<Self> {
        let mut e = std::ptr::null_mut();
        ck(unsafe { sys::cudaEventCreateWithFlags(&mut e, 2) })?;
        Ok(Event(e))
    }
    /// Record on the current device's default stream (the event must belong to the current device).
    pub fn record(&self) -> Result<()> {
        ck(unsafe { sys::cudaEventRecord(self.0, cur_stream()) })
    }
    /// RC2-G12: during stream capture, a record node that records this (real) event each time the graph runs, so work
    /// outside the graph can wait for the captured stream's work (`cudaEventRecordExternal`).
    pub fn record_external(&self) -> Result<()> {
        ck(unsafe { sys::cudaEventRecordWithFlags(self.0, cur_stream(), 1) })
    }
    /// Make the current device's default stream wait for the last record (the event may be another device's).
    pub fn wait(&self) -> Result<()> {
        ck(unsafe { sys::cudaStreamWaitEvent(cur_stream(), self.0, 0) })
    }
    pub fn synchronize(&self) -> Result<()> {
        ck(unsafe { sys::cudaEventSynchronize(self.0) })
    }
    /// Whether the last record has been reached (never blocks).
    pub fn reached(&self) -> Result<bool> {
        extern "C" {
            fn cudaEventQuery(e: *mut c_void) -> c_int;
        }
        // 600: cudaErrorNotReady
        match unsafe { cudaEventQuery(self.0) } {
            600 => Ok(false),
            rc => ck(rc).map(|_| true),
        }
    }
    /// Record on stream `s` (C2: the KV copy stream).
    pub fn record_on(&self, s: *mut c_void) -> Result<()> {
        ck(unsafe { sys::cudaEventRecord(self.0, s) })
    }
    /// Make stream `s` wait for the last record.
    pub fn wait_on(&self, s: *mut c_void) -> Result<()> {
        ck(unsafe { sys::cudaStreamWaitEvent(s, self.0, 0) })
    }
}
/// A stream of its own on the current device (C2: KV staging copies beside the compute stream). Never destroyed
/// while the process runs prompts; cheap.
pub fn stream_new() -> Result<*mut c_void> {
    let mut st = std::ptr::null_mut();
    ck(unsafe { sys::cudaStreamCreateWithPriority(&mut st, 0, FIRST.load(std::sync::atomic::Ordering::Relaxed)) })?;
    Ok(st)
}
/// Streams of their own on the current device, created once: 0 = `PipeXchg` uploads (T019), 1 = prompt staging (T020), 2 = what the CPU's experts read (NM84).
pub fn aux_stream(k: usize) -> Result<*mut c_void> {
    static AS: std::sync::Mutex<[Vec<usize>; 3]> = std::sync::Mutex::new([Vec::new(), Vec::new(), Vec::new()]);
    let d = CUR_DEV.with(|c| c.get()) as usize;
    let mut g = AS.lock().unwrap();
    let v = &mut g[k];
    if v.len() <= d {
        v.resize(d + 1, 0);
    }
    if v[d] == 0 {
        v[d] = stream_new()? as usize;
    }
    Ok(v[d] as *mut c_void)
}
/// The current device's KV copy stream (created once).
pub fn kv_copy_stream() -> Result<*mut c_void> {
    static CS: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let d = CUR_DEV.with(|c| c.get()) as usize;
    let mut v = CS.lock().unwrap();
    if v.len() <= d {
        v.resize(d + 1, 0);
    }
    if v[d] == 0 {
        v[d] = stream_new()? as usize;
    }
    Ok(v[d] as *mut c_void)
}
impl Drop for Event {
    fn drop(&mut self) {
        unsafe { sys::cudaEventDestroy(self.0) };
    }
}

/// Async device -> pinned host copy of `n` elements at element offset `off` of `dst`, on the default stream.
pub fn copy_d2h_async<T: Copy>(dst: &PinnedHost<T>, off: usize, src: &DeviceBuffer<T>, n: usize) -> Result<()> {
    assert!(off + n <= dst.len && n <= src.len);
    let sz = std::mem::size_of::<T>();
    ck(unsafe { sys::cudaMemcpyAsync((dst.ptr as *mut u8).add(off * sz) as *mut c_void, src.ptr, n * sz, 2, cur_stream()) })
}
/// Async pinned host -> device copy of `n` elements from element offset `off` of `src`, on the default stream.
pub fn copy_h2d_async<T: Copy>(dst: &mut DeviceBuffer<T>, src: &PinnedHost<T>, off: usize, n: usize) -> Result<()> {
    assert!(off + n <= src.len && n <= dst.len);
    let sz = std::mem::size_of::<T>();
    ck(unsafe { sys::cudaMemcpyAsync(dst.ptr, (src.ptr as *const u8).add(off * sz) as *const c_void, n * sz, 1, cur_stream()) })
}

/// `copy_h2d_async` on stream `s`.
pub fn copy_h2d_on<T: Copy>(s: *mut c_void, dst: &mut DeviceBuffer<T>, src: &PinnedHost<T>, off: usize, n: usize) -> Result<()> {
    assert!(off + n <= src.len && n <= dst.len);
    let sz = std::mem::size_of::<T>();
    ck(unsafe { sys::cudaMemcpyAsync(dst.ptr, (src.ptr as *const u8).add(off * sz) as *const c_void, n * sz, 1, s) })
}

/// `n` elements from element `off` of `src` to the same place of `dst`, in pieces of a MiB on stream `s`, so that small copies of other streams get in between.
pub fn copy_d2h_pieces<T: Copy>(dst: &PinnedHost<T>, src: &DeviceBuffer<T>, n: usize, s: *mut c_void) -> Result<()> {
    assert!(n <= dst.len && n <= src.len);
    let (sz, mut at) = (std::mem::size_of::<T>(), 0);
    while at < n * sz {
        let m = (n * sz - at).min(1 << 20);
        ck(unsafe { sys::cudaMemcpyAsync((dst.ptr as *mut u8).add(at) as *mut c_void, (src.ptr as *const u8).add(at) as *const c_void, m, 2, s) })?;
        at += m;
    }
    Ok(())
}
/// Async device -> device copy of `src` (whole) to element `off` of `dst`, on the default stream.
pub fn copy_d2d_to<T: Copy>(dst: &DeviceBuffer<T>, off: usize, src: &DeviceBuffer<T>) -> Result<()> {
    assert!(off + src.len <= dst.len);
    let sz = std::mem::size_of::<T>();
    ck(unsafe { sys::cudaMemcpyAsync((dst.ptr as *mut u8).add(off * sz) as *mut c_void, src.ptr, src.len * sz, 3, cur_stream()) })
}
/// Async device -> device copy of `src` (whole buffer) into `dst`, on the default stream (capturable).
pub fn copy_d2d_async<T: Copy>(dst: &mut DeviceBuffer<T>, src: &DeviceBuffer<T>) -> Result<()> {
    assert!(src.len <= dst.len);
    let sz = std::mem::size_of::<T>();
    ck(unsafe { sys::cudaMemcpyAsync(dst.ptr, src.ptr, src.len * sz, 3, cur_stream()) })
}

/// Async copy of `n` bytes between any two memories the runtime knows (page-locked host, this card, a peer card), on the current device's stream.
/// # Safety
/// Both ends are that large and stay as they are until the stream has run the copy.
pub unsafe fn copy_raw(dst: *mut c_void, src: *const c_void, n: usize) -> Result<()> {
    ck(sys::cudaMemcpyAsync(dst, src, n, 4, cur_stream()))
}

/// Copies `n` bytes between any two memories, plain host memory included, and waits for them.
/// # Safety
/// Both ends are that large.
pub unsafe fn copy_wait(dst: *mut c_void, src: *const c_void, n: usize) -> Result<()> {
    ck(sys::cudaMemcpy(dst, src, n, 4))
}

/// `copy_raw` on stream `s`.
/// # Safety
/// As for `copy_raw`.
pub unsafe fn copy_on(s: *mut c_void, dst: *mut c_void, src: *const c_void, n: usize) -> Result<()> {
    ck(sys::cudaMemcpyAsync(dst, src, n, 4, s))
}
/// Two-card exchange synchronised on the devices (E042, kernels/xchg.cu): `put` on card c publishes its partial,
/// `inject` on card c waits for the other card's partial and applies the hyper-connection write
/// `h[s] += inj[s] * (own + other)`. No host events: each card may be driven by its own host thread. Bit-identical
/// to `Allreduce2` + `hc_inject`.
pub struct Xchg2 {
    devs: [i32; 2],
    slots: [PinnedHost<f32>; 2],
    seq: [PinnedHost<u32>; 2],
    done: [DeviceBuffer<u32>; 2], // per-card count of put blocks finished (reset by the last one)
    n: usize,
}
// SAFETY: the raw pointers are device / pinned allocations owned by the struct; all mutation happens in kernels on
// the owning card's stream, ordered by the device-side protocol above.
unsafe impl Send for Xchg2 {}
unsafe impl Sync for Xchg2 {}
impl Xchg2 {
    pub fn new(devs: [i32; 2], n: usize) -> Result<Self> {
        let _m = mem::scope(mem::Tag::Xchg);
        let host0 = |len: usize| -> Result<PinnedHost<u32>> {
            let h = PinnedHost::<u32>::new(len)?;
            // SAFETY: freshly allocated, len elements, no device work uses it yet.
            unsafe { std::ptr::write_bytes(h.ptr as *mut u32, 0, len) };
            Ok(h)
        };
        let mut gets = vec![];
        for &d in &devs {
            set_device(d)?;
            gets.push(DeviceBuffer::from_slice(&[0u32])?);
        }
        let g1 = gets.pop().unwrap();
        let g0 = gets.pop().unwrap();
        Ok(Xchg2 { devs, slots: [PinnedHost::new(2 * n)?, PinnedHost::new(2 * n)?], seq: [host0(1)?, host0(1)?], done: [g0, g1], n })
    }
    pub fn devices(&self) -> [i32; 2] {
        self.devs
    }
    /// On card c (current device = devs[c]).
    pub fn put(&self, c: usize, x: &DeviceBuffer<f32>) -> Result<()> {
        assert!(x.len() >= self.n);
        ck(unsafe {
            sys::wm_xchg_put(x.as_ptr(), self.slots[c].ptr as *mut f32, self.seq[c].ptr as *mut u32, self.done[c].ptr as *mut u32, self.n as c_int, cur_stream())
        })
    }
    /// On card c (current device = devs[c]): h [4][n] += inj[s] * (own + other card's last put).
    pub fn inject(&self, c: usize, h: &mut DeviceBuffer<f32>, own: &DeviceBuffer<f32>, inj: &DeviceBuffer<f32>) -> Result<()> {
        assert!(h.len() >= 4 * self.n && own.len() >= self.n && inj.len() >= 4);
        let o = 1 - c;
        ck(unsafe {
            sys::wm_xchg_inject(
                h.as_mut_ptr(),
                own.as_ptr(),
                self.slots[o].ptr as *const f32,
                self.seq[c].ptr as *const u32,
                self.seq[o].ptr as *const u32,
                inj.as_ptr(),
                self.n as c_int,
                cur_stream(),
            )
        })
    }
}

/// Sum of two partial vectors living on two devices, left on both: `x_c = x_c + x_other` (f32 addition commutes, so
/// both cards end with the same bits). Host-staged with cross-device event waits: the CPU never blocks. Two host
/// slots per card suffice: card c reaches exchange i + 1's copy only after waiting for the other card's copy at i,
/// which its stream orders after its read of exchange i - 1's slot.
pub struct Allreduce2 {
    devs: [i32; 2],
    host: [PinnedHost<f32>; 2],
    ready: [Event; 2],
    recv: [DeviceBuffer<f32>; 2],
    cap: usize,
    n_calls: usize,
    /// Kernels read and write the mapped host slots directly instead of D2H / H2D copies (`WM_AR_MAPPED=1` default).
    pub mapped: bool,
    /// NV1 (mapped mode over NVLink, `peer_link`): card c's partial goes to slots in the other card's memory
    /// (`peer[c]`, owned by card 1 - c, written by card c over the link, read by card 1 - c from its own memory).
    peer: Option<[DeviceBuffer<f32>; 2]>,
    spin: Option<XSpin>,
}
/// T115: the slots of exchanges without events (kernels/xspin.cuh): `rx[c]` in card c's memory, written by the other card, empty between uses.
struct XSpin {
    rx: [DeviceBuffer<f32>; 2],
    /// T119: the GatedResiduals' slots, three each: the mixers', the experts' and the head's
    gr: Option<[DeviceBuffer<i64>; 2]>,
    /// set by a card whose wait ran out
    late: PinnedHost<i32>,
    n: usize,
}
/// A wait has run out in this process: events from then on.
static XSPIN_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `WM_XSPIN`: 0: windows exchange with events; 1: the injection waits for the other card's values itself (T115); 2 (default, over NVLink only): the mixers'
/// output projections also inject (T118).
fn xspin() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    // the route dump waits for one card in the middle of a window, before the kernels the other card waits for are launched
    *V.get_or_init(|| if std::env::var_os("WM_ROUTE_DUMP").is_some() { 0 } else { std::env::var("WM_XSPIN").ok().and_then(|v| v.parse().ok()).unwrap_or(2) })
}
/// What a kernel needs for its part in such an exchange: where its partial goes, where the other card's arrives, and `late`.
#[derive(Clone, Copy)]
pub struct XSlot {
    pub put: *mut f32,
    rx: *mut f32,
    late: *mut i32,
}
/// T119: card `c`'s ends of the exchange of a GatedResidual the two cards compute together, number `e` of its window.
#[derive(Clone, Copy)]
pub struct GrSlot {
    c: usize,
    e: usize,
    put: *mut i64,
    rx: *const i64,
    late: *mut i32,
}
impl Allreduce2 {
    /// T115: with slots for exchanges without events, where the cards are linked.
    pub fn with_spin(mut self) -> Result<Self> {
        if self.peer.is_some() && xspin() > 0 {
            let _m = mem::scope(mem::Tag::Xchg);
            let mk = |d: i32| -> Result<DeviceBuffer<f32>> {
                set_device(d)?;
                let b = DeviceBuffer::new(2 * self.cap)?;
                ck(unsafe { sys_rows::wm_xspin_clear(b.ptr as *mut f32, 2 * self.cap as c_int, cur_stream()) })?;
                stream_synchronize()?;
                Ok(b)
            };
            let mut late = PinnedHost::new(1)?;
            late.as_mut_slice()[0] = 0;
            let rx = [mk(self.devs[0])?, mk(self.devs[1])?];
            let gr = if self.cap == 8 * 2048 && turing("WM_GR_SPLIT") {
                let n = 3 * unsafe { sys_rows::wm_hc_gr_slot() } as usize;
                let mk = |d: i32| -> Result<DeviceBuffer<i64>> {
                    set_device(d)?;
                    DeviceBuffer::from_slice(&vec![0i64; n]) // tag 0: no window has it
                };
                Some([mk(self.devs[0])?, mk(self.devs[1])?])
            } else {
                None
            };
            self.spin = Some(XSpin { rx, gr, late, n: 0 });
        }
        Ok(self)
    }
    pub fn spins(&self) -> bool {
        self.spin.is_some() && !XSPIN_OFF.load(std::sync::atomic::Ordering::Relaxed)
    }
    /// Before a window's exchanges, of which there is an even number: they start with the first slot.
    pub fn spin_start(&mut self) {
        if let Some(s) = &mut self.spin {
            s.n = 0;
        }
    }
    pub fn spin_slot(&self, c: usize) -> XSlot {
        let s = self.spin.as_ref().unwrap();
        // SAFETY: the slots hold 2 * cap values; peer access is on (`peer_link`)
        let at = |c: usize| unsafe { (s.rx[c].ptr as *mut f32).add((s.n % 2) * self.cap) };
        XSlot { put: at(1 - c), rx: at(c), late: s.late.ptr as *mut i32 }
    }
    pub fn spin_next(&mut self) {
        self.spin.as_mut().unwrap().n += 1;
    }
    /// T119 (`WM_GR_SPLIT=0` reverts): each card computes half of a window's GatedResiduals and stores it in the other's memory too.
    pub fn gr_splits(&self) -> bool {
        self.spins() && self.spin.as_ref().is_some_and(|s| s.gr.is_some())
    }
    /// The slots of the window's GatedResidual number `e` (< 256) for card `c`; `k`: 0 before a mixer, 1 before the experts, 2 before the head. The three take
    /// turns, so a slot is written again only when the other card has been through another exchange since it read it.
    pub fn gr_slot(&self, c: usize, e: usize, k: usize) -> GrSlot {
        let s = self.spin.as_ref().unwrap();
        let g = s.gr.as_ref().unwrap();
        assert!(c < 2 && e < 256 && k < 3);
        // SAFETY: three slots per buffer; peer access is on (`peer_link`)
        let at = |c: usize| unsafe { (g[c].ptr as *mut i64).add(g[c].len / 3 * k) };
        GrSlot { c, e, put: at(1 - c), rx: at(c), late: s.late.ptr as *mut i32 }
    }
    /// Card c's end of an exchange (the current device) behind a producer that stored its partial `o` at `XSlot::put` too: as in `run_inject_rows`.
    pub fn spin_inject(&self, c: usize, o: &DeviceBuffer<f32>, h: &mut DeviceBuffer<f32>, inj: &DeviceBuffer<f32>, t: usize) -> Result<()> {
        assert!(t * 2048 <= self.cap && o.len() >= t * 2048 && h.len() >= 4 * t * 2048 && inj.len() >= 4 * t);
        let s = self.spin_slot(c);
        ck(unsafe { sys_rows::wm_add_inject_spin(h.as_mut_ptr(), o.as_ptr(), s.rx, inj.as_ptr(), t as c_int, s.late, cur_stream()) })
    }
    /// Whether a wait has run out: what the window computed is wrong. No window of this process exchanges this way again.
    pub fn spin_late(&self) -> bool {
        let late = self.spin.as_ref().is_some_and(|s| unsafe { std::ptr::read_volatile(s.late.ptr as *const i32) } != 0);
        if late {
            XSPIN_OFF.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        late
    }
    pub fn new(devs: [i32; 2], cap: usize) -> Result<Self> {
        let _m = mem::scope(mem::Tag::Xchg);
        let mk = |d: i32| -> Result<(Event, DeviceBuffer<f32>)> {
            set_device(d)?;
            Ok((Event::new()?, DeviceBuffer::new(cap)?))
        };
        let (e0, r0) = mk(devs[0])?;
        let (e1, r1) = mk(devs[1])?;
        let mapped = std::env::var("WM_AR_MAPPED").as_deref() != Ok("0");
        let peer = if mapped && peer_link(devs)? {
            let at = |d: i32| -> Result<DeviceBuffer<f32>> {
                set_device(d)?;
                DeviceBuffer::new(2 * cap)
            };
            Some([at(devs[1])?, at(devs[0])?])
        } else {
            None
        };
        // (the host slots stay: copy mode, which `mapped` can be switched to, uses them)
        Ok(Allreduce2 { devs, host: [PinnedHost::new(2 * cap)?, PinnedHost::new(2 * cap)?], ready: [e0, e1], recv: [r0, r1], cap, n_calls: 0, mapped, peer, spin: None })
    }
    /// Where card c puts its partial at offset `off` (< 2 * cap) in mapped mode: in pinned host memory, or in the
    /// other card's memory (NVLink). Ordered by the events either way.
    fn slot(&self, c: usize, off: usize) -> *mut f32 {
        // SAFETY: slots hold 2 * cap f32 and callers keep off + n <= 2 * cap; pinned mapped memory and peer-enabled
        // device memory are both addressable from kernels on either card (UVA)
        unsafe {
            match &self.peer {
                Some(p) => (p[c].ptr as *mut f32).add(off),
                None => (self.host[c].ptr as *mut f32).add(off),
            }
        }
    }
    pub fn devices(&self) -> [i32; 2] {
        self.devs
    }
    /// E051 (mapped mode): card c's host slot for the next `run_staged` call. A producer that writes its partial
    /// there (as well as to its own buffer) replaces the staging copy; it must run on card c's stream right where
    /// that copy would have run, so the two-slot ordering argument of `run` is unchanged.
    pub fn is_mapped(&self) -> bool {
        self.mapped
    }
    /// The slots are in the other card's memory (NVLink), not in host memory.
    pub fn linked(&self) -> bool {
        self.peer.is_some()
    }
    pub fn next_slot(&self, c: usize, n: usize) -> *mut f32 {
        assert!(self.mapped && n <= self.cap);
        let off = (self.n_calls % 2) * self.cap;
        self.slot(c, off)
    }
    /// `run` for partials already written to `next_slot(0)` / `next_slot(1)` by their producers (mapped mode only).
    pub fn run_staged(&mut self, x0: &mut DeviceBuffer<f32>, x1: &mut DeviceBuffer<f32>, n: usize) -> Result<()> {
        assert!(self.mapped && n <= self.cap && x0.len() >= n && x1.len() >= n);
        let off = (self.n_calls % 2) * self.cap;
        self.n_calls += 1;
        let (s0, s1) = (self.slot(0, off), self.slot(1, off));
        set_device(self.devs[0])?;
        self.ready[0].record()?;
        set_device(self.devs[1])?;
        self.ready[1].record()?;
        set_device(self.devs[0])?;
        self.ready[1].wait()?;
        ck(unsafe { sys::wm_axpy(x0.as_mut_ptr(), s1, 1.0, n as c_int, cur_stream()) })?;
        set_device(self.devs[1])?;
        self.ready[0].wait()?;
        ck(unsafe { sys::wm_axpy(x1.as_mut_ptr(), s0, 1.0, n as c_int, cur_stream()) })
    }
    /// E061: the all-reduce of the two partials o0 / o1 (2048 each) fused with the hyper-connection inject on both
    /// cards: h_c [4][2048] += (o_c + o_peer) * inj_c [4]. o_c is left unreduced (callers only inject it). Same
    /// operations, in the same order, as `run` followed by `hc_inject` (bit-identical); copy mode falls back to them.
    #[allow(clippy::too_many_arguments)]
    pub fn run_inject(
        &mut self,
        o0: &mut DeviceBuffer<f32>,
        o1: &mut DeviceBuffer<f32>,
        h0: &mut DeviceBuffer<f32>,
        h1: &mut DeviceBuffer<f32>,
        inj0: &DeviceBuffer<f32>,
        inj1: &DeviceBuffer<f32>,
    ) -> Result<()> {
        const N: usize = 2048;
        assert!(o0.len() >= N && o1.len() >= N && h0.len() >= 4 * N && h1.len() >= 4 * N && inj0.len() >= 4 && inj1.len() >= 4);
        if !self.mapped {
            self.run(o0, o1, N)?;
            set_device(self.devs[0])?;
            hc_inject(h0, o0, inj0)?;
            set_device(self.devs[1])?;
            return hc_inject(h1, o1, inj1);
        }
        let off = (self.n_calls % 2) * self.cap;
        self.n_calls += 1;
        let (s0, s1) = (self.slot(0, off), self.slot(1, off));
        set_device(self.devs[0])?;
        ck(unsafe { sys::wm_copy_f32(s0, o0.as_ptr(), N as c_int, cur_stream()) })?;
        self.ready[0].record()?;
        set_device(self.devs[1])?;
        ck(unsafe { sys::wm_copy_f32(s1, o1.as_ptr(), N as c_int, cur_stream()) })?;
        self.ready[1].record()?;
        set_device(self.devs[0])?;
        self.ready[1].wait()?;
        ck(unsafe { sys::wm_add_inject(h0.as_mut_ptr(), o0.as_ptr(), s1, inj0.as_ptr(), cur_stream()) })?;
        set_device(self.devs[1])?;
        self.ready[0].wait()?;
        ck(unsafe { sys::wm_add_inject(h1.as_mut_ptr(), o1.as_ptr(), s0, inj1.as_ptr(), cur_stream()) })
    }
    /// RC2-G3: `run_inject` for t rows (o [t][2048], h [t][4][2048], inj [t][4]); same operations per row. `staged` (mapped
    /// mode): the producers already wrote their partials to `next_slot`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_inject_rows(
        &mut self,
        o0: &mut DeviceBuffer<f32>,
        o1: &mut DeviceBuffer<f32>,
        h0: &mut DeviceBuffer<f32>,
        h1: &mut DeviceBuffer<f32>,
        inj0: &DeviceBuffer<f32>,
        inj1: &DeviceBuffer<f32>,
        t: usize,
        staged: bool,
    ) -> Result<()> {
        const N: usize = 2048;
        let n = t * N;
        assert!(n <= self.cap && o0.len() >= n && o1.len() >= n && h0.len() >= 4 * n && h1.len() >= 4 * n && inj0.len() >= 4 * t && inj1.len() >= 4 * t);
        if !self.mapped {
            self.run(o0, o1, n)?;
            set_device(self.devs[0])?;
            hc_inject_rows(h0, o0, inj0, t)?;
            set_device(self.devs[1])?;
            return hc_inject_rows(h1, o1, inj1, t);
        }
        let off = (self.n_calls % 2) * self.cap;
        self.n_calls += 1;
        let (s0, s1) = (self.slot(0, off), self.slot(1, off));
        set_device(self.devs[0])?;
        if !staged {
            ck(unsafe { sys::wm_copy_f32(s0, o0.as_ptr(), n as c_int, cur_stream()) })?;
        }
        self.ready[0].record()?;
        set_device(self.devs[1])?;
        if !staged {
            ck(unsafe { sys::wm_copy_f32(s1, o1.as_ptr(), n as c_int, cur_stream()) })?;
        }
        self.ready[1].record()?;
        set_device(self.devs[0])?;
        self.ready[1].wait()?;
        ck(unsafe { sys::wm_add_inject_rows(h0.as_mut_ptr(), o0.as_ptr(), s1, inj0.as_ptr(), t as c_int, cur_stream()) })?;
        set_device(self.devs[1])?;
        self.ready[0].wait()?;
        ck(unsafe { sys::wm_add_inject_rows(h1.as_mut_ptr(), o1.as_ptr(), s0, inj1.as_ptr(), t as c_int, cur_stream()) })
    }
    /// Enqueue; leaves the current device set to devs[1].
    pub fn run(&mut self, x0: &mut DeviceBuffer<f32>, x1: &mut DeviceBuffer<f32>, n: usize) -> Result<()> {
        assert!(n <= self.cap && x0.len() >= n && x1.len() >= n);
        let off = (self.n_calls % 2) * self.cap;
        self.n_calls += 1;
        if self.mapped {
            let (s0, s1) = (self.slot(0, off), self.slot(1, off));
            set_device(self.devs[0])?;
            ck(unsafe { sys::wm_copy_f32(s0, x0.as_ptr(), n as c_int, cur_stream()) })?;
            self.ready[0].record()?;
            set_device(self.devs[1])?;
            ck(unsafe { sys::wm_copy_f32(s1, x1.as_ptr(), n as c_int, cur_stream()) })?;
            self.ready[1].record()?;
            set_device(self.devs[0])?;
            self.ready[1].wait()?;
            ck(unsafe { sys::wm_axpy(x0.as_mut_ptr(), s1, 1.0, n as c_int, cur_stream()) })?;
            set_device(self.devs[1])?;
            self.ready[0].wait()?;
            return ck(unsafe { sys::wm_axpy(x1.as_mut_ptr(), s0, 1.0, n as c_int, cur_stream()) });
        }
        set_device(self.devs[0])?;
        copy_d2h_async(&self.host[0], off, x0, n)?;
        self.ready[0].record()?;
        set_device(self.devs[1])?;
        copy_d2h_async(&self.host[1], off, x1, n)?;
        self.ready[1].record()?;
        set_device(self.devs[0])?;
        self.ready[1].wait()?;
        copy_h2d_async(&mut self.recv[0], &self.host[1], off, n)?;
        axpy(x0, &self.recv[0], 1.0, n)?;
        set_device(self.devs[1])?;
        self.ready[0].wait()?;
        copy_h2d_async(&mut self.recv[1], &self.host[0], off, n)?;
        axpy(x1, &self.recv[1], 1.0, n)
    }
}

/// E101: pipelined two-card exchange for the chunked prefill. The partials of one row half go through pinned host
/// slots as DMA copies on each card's side stream (copy engines, no SMs), ordered by events, so one half's exchange
/// overlaps the other half's compute. `start(h, ..)` after the main stream enqueued the producers of half h;
/// `finish(h, ..)` before its consumers: x_c += x_peer on the main stream (same sum as `Allreduce2::run`).
/// T019: a call goes in up to `PIPE_PIECES` pieces, downloads on the side stream and uploads on a stream of their own, so
/// the upload of piece i overlaps the peer's download of piece i + 1 (PCIe is full duplex) instead of waiting for the
/// whole half. Default on every card (S2P-1); `WM_PF_XPIECES=1`: RC2's exchange (whole, one stream both ways), N > 1 forces pieces.
/// Slot safety: card c writes slot k % NS only after the peer's uploads of the previous call of the same half (`recvd`,
/// at least two calls back as the halves alternate, on the peer's serial upload stream) are done; NS = 4 > 2. A half's
/// receive buffer is rewritten only after the main stream's `used` record of the previous `finish` on it. `finish` writes
/// x only after both the peer's partial has arrived and this card's own x has left.
pub struct PipeXchg {
    devs: [i32; 2],
    host: [PinnedHost<f32>; 2],
    recv: [[DeviceBuffer<f32>; 2]; 2],
    prod: [[Event; 2]; 2],
    sent: [[Vec<Event>; 2]; 2],
    recvd: [[Event; 2]; 2],
    used: [[Event; 2]; 2],
    cap: usize,
    calls: usize,
    pieces: usize,
    /// T019: uploads on a stream of their own; else, as in RC2, behind the downloads on the side stream
    own_up: bool,
    /// per half: the last piece of its latest `start`
    last: [usize; 2],
    /// NV1: over NVLink (`peer_link`) each card copies its partial straight into the other's receive buffer
    peer: bool,
    /// AQ12, per card and half: a card's share of x is made / has reached the other card
    made: [[Event; 2]; 2],
    there: [[Event; 2]; 2],
}
const PIPE_NS: usize = 4;
const PIPE_PIECES: usize = 4;
impl PipeXchg {
    /// cap: floats per half (rows of a half x 2048).
    pub fn new(devs: [i32; 2], cap: usize) -> Result<Self> {
        let _m = mem::scope(mem::Tag::Xchg);
        set_device(devs[0])?;
        let set: Option<usize> = std::env::var("WM_PF_XPIECES").ok().and_then(|v| v.parse().ok());
        let own_up = set.is_none_or(|p| p > 1);
        let pieces = set.unwrap_or(if own_up { PIPE_PIECES } else { 1 }).clamp(1, 16);
        let ev = |d: i32| -> Result<([[Event; 2]; 3], [Vec<Event>; 2])> {
            set_device(d)?;
            let many = || (0..pieces).map(|_| Event::new()).collect::<Result<Vec<_>>>();
            Ok(([[Event::new()?, Event::new()?], [Event::new()?, Event::new()?], [Event::new()?, Event::new()?]], [many()?, many()?]))
        };
        let ([p0, r0, u0], s0) = ev(devs[0])?;
        let ([p1, r1, u1], s1) = ev(devs[1])?;
        set_device(devs[0])?;
        let rv0 = [DeviceBuffer::new(cap)?, DeviceBuffer::new(cap)?];
        set_device(devs[1])?;
        let rv1 = [DeviceBuffer::new(cap)?, DeviceBuffer::new(cap)?];
        let peer = peer_link(devs)?;
        let n_host = if peer { 1 } else { PIPE_NS * cap };
        let two = |d: i32| -> Result<([Event; 2], [Event; 2])> {
            set_device(d)?;
            Ok(([Event::new()?, Event::new()?], [Event::new()?, Event::new()?]))
        };
        let ((m0, t0), (m1, t1)) = (two(devs[0])?, two(devs[1])?);
        Ok(PipeXchg {
            made: [m0, m1],
            there: [t0, t1],
            devs,
            host: [PinnedHost::new(n_host)?, PinnedHost::new(n_host)?],
            recv: [rv0, rv1],
            prod: [p0, p1],
            sent: [s0, s1],
            recvd: [r0, r1],
            used: [u0, u1],
            cap,
            calls: 0,
            pieces,
            own_up,
            last: [0; 2],
            peer,
        })
    }
    pub fn start(&mut self, h: usize, x0: &DeviceBuffer<f32>, x1: &DeviceBuffer<f32>, n: usize) -> Result<()> {
        assert!(h < 2 && n <= self.cap && x0.len() >= n && x1.len() >= n);
        if self.peer {
            // NV1: one DMA copy per card on its side stream, into the peer's receive buffer of this half, once the peer
            // has used what that buffer held (its `used` record of the previous finish)
            let xs = [x0, x1];
            for c in 0..2 {
                set_device(self.devs[c])?;
                self.prod[c][h].record()?;
                set_side(true);
                let down = cur_stream();
                set_side(false);
                self.prod[c][h].wait_on(down)?;
                self.used[1 - c][h].wait_on(down)?;
                // SAFETY: n <= cap, within x and the peer's receive buffer; ordered by the events
                ck(unsafe { sys::cudaMemcpyPeerAsync(self.recv[1 - c][h].ptr.cast(), self.devs[1 - c], xs[c].ptr.cast_const().cast(), self.devs[c], n * 4, down) })?;
                self.sent[c][h][0].record_on(down)?;
            }
            return Ok(());
        }
        let off = (self.calls % PIPE_NS) * self.cap;
        self.calls += 1;
        // piece boundaries on 4 Ki elements
        let step = n.div_ceil(self.pieces).next_multiple_of(4096);
        let parts: Vec<(usize, usize)> = (0..self.pieces).map(|i| (i * step, n.min((i + 1) * step))).filter(|(a, b)| a < b).collect();
        self.last[h] = parts.len().saturating_sub(1);
        let xs = [x0, x1];
        for c in 0..2 {
            set_device(self.devs[c])?;
            self.prod[c][h].record()?;
            set_side(true);
            let down = cur_stream();
            set_side(false);
            self.prod[c][h].wait_on(down)?;
            self.recvd[1 - c][h].wait_on(down)?;
            for (i, &(a, b)) in parts.iter().enumerate() {
                // SAFETY: a < b <= n, within x (checked above) and the slot (n <= cap); ordered by the events.
                ck(unsafe { sys::cudaMemcpyAsync(self.host[c].ptr.cast::<f32>().add(off + a) as *mut c_void, xs[c].ptr.cast::<f32>().add(a) as *const c_void, (b - a) * 4, 2, down) })?;
                self.sent[c][h][i].record_on(down)?;
            }
        }
        for c in 0..2 {
            set_device(self.devs[c])?;
            let up = if self.own_up {
                aux_stream(0)?
            } else {
                set_side(true);
                let s = cur_stream();
                set_side(false);
                s
            };
            self.used[c][h].wait_on(up)?;
            for (i, &(a, b)) in parts.iter().enumerate() {
                self.sent[1 - c][h][i].wait_on(up)?;
                // SAFETY: as above; recv holds cap >= n elements.
                ck(unsafe { sys::cudaMemcpyAsync(self.recv[c][h].ptr.cast::<f32>().add(a) as *mut c_void, self.host[1 - c].ptr.cast::<f32>().add(off + a) as *const c_void, (b - a) * 4, 1, up) })?;
            }
            self.recvd[c][h].record_on(up)?;
        }
        Ok(())
    }
    /// Whether the cards can split a prompt's GatedResiduals (AQ12: `start_split`, `share`): over NVLink only.
    pub fn splits(&self) -> bool {
        self.peer
    }
    /// AQ12: `start` where card 0 needs the sum of the first `cut` values only and card 1 that of the others: each card sends the other's part of its partial.
    pub fn start_split(&mut self, h: usize, x0: &DeviceBuffer<f32>, x1: &DeviceBuffer<f32>, cut: usize, n: usize) -> Result<()> {
        assert!(self.peer && h < 2 && cut <= n && n <= self.cap && x0.len() >= n && x1.len() >= n);
        let (xs, own) = ([x0, x1], [(0, cut), (cut, n)]);
        for c in 0..2 {
            set_device(self.devs[c])?;
            self.prod[c][h].record()?;
            set_side(true);
            let down = cur_stream();
            set_side(false);
            self.prod[c][h].wait_on(down)?;
            self.used[1 - c][h].wait_on(down)?;
            let (a, b) = own[1 - c];
            // SAFETY: a..b within x, b - a <= cap; ordered by the events as in `start`
            ck(unsafe { sys::cudaMemcpyPeerAsync(self.recv[1 - c][h].ptr.cast(), self.devs[1 - c], xs[c].ptr.cast::<f32>().add(a).cast_const().cast(), self.devs[c], (b - a) * 4, down) })?;
            self.sent[c][h][0].record_on(down)?;
        }
        Ok(())
    }
    /// The end of `start_split`: each card's own part holds the sum.
    pub fn finish_split(&mut self, h: usize, x0: &mut DeviceBuffer<f32>, x1: &mut DeviceBuffer<f32>, cut: usize, n: usize) -> Result<()> {
        assert!(self.peer && h < 2 && cut <= n && n <= self.cap && x0.len() >= n && x1.len() >= n);
        for (c, (x, (a, b))) in [(x0, (0, cut)), (x1, (cut, n))].into_iter().enumerate() {
            set_device(self.devs[c])?;
            self.sent[1 - c][h][0].wait()?;
            self.sent[c][h][0].wait()?;
            axpy(&mut x.slice_mut(a, b - a), &self.recv[c][h], 1.0, b - a)?;
            self.used[c][h].record()?;
        }
        Ok(())
    }
    /// AQ12: card 0 has made the first `cut` values of x, card 1 the others: each writes its part into the other's x. `shared` before x is read. A card's launches
    /// that read the x before this one come earlier in its main stream, so the copies wait for both cards' streams.
    pub fn share(&mut self, h: usize, x0: &mut DeviceBuffer<f32>, x1: &mut DeviceBuffer<f32>, cut: usize, n: usize) -> Result<()> {
        assert!(self.peer && h < 2 && cut <= n && x0.len() >= n && x1.len() >= n);
        let (xs, own) = ([x0.ptr.cast::<f32>(), x1.ptr.cast::<f32>()], [(0, cut), (cut, n)]);
        for c in 0..2 {
            set_device(self.devs[c])?;
            self.made[c][h].record()?;
        }
        for c in 0..2 {
            set_device(self.devs[c])?;
            set_side(true);
            let down = cur_stream();
            set_side(false);
            self.made[0][h].wait_on(down)?;
            self.made[1][h].wait_on(down)?;
            let (a, b) = own[c];
            // SAFETY: a..b within both x; ordered by the events
            ck(unsafe { sys::cudaMemcpyPeerAsync(xs[1 - c].add(a).cast(), self.devs[1 - c], xs[c].add(a).cast_const().cast(), self.devs[c], (b - a) * 4, down) })?;
            self.there[c][h].record_on(down)?;
        }
        Ok(())
    }
    /// AQ12: values a..b of card 1's `x1` into card 0's `x0`, before card 0 goes on.
    pub fn gather(&mut self, h: usize, x0: &mut DeviceBuffer<f32>, x1: &DeviceBuffer<f32>, a: usize, b: usize) -> Result<()> {
        assert!(self.peer && h < 2 && a <= b && x0.len() >= b && x1.len() >= b);
        for c in 0..2 {
            set_device(self.devs[c])?;
            self.made[c][h].record()?;
        }
        set_side(true);
        let down = cur_stream();
        set_side(false);
        self.made[0][h].wait_on(down)?;
        self.made[1][h].wait_on(down)?;
        // SAFETY: a..b within both; ordered by the events
        ck(unsafe { sys::cudaMemcpyPeerAsync(x0.ptr.cast::<f32>().add(a).cast(), self.devs[0], x1.ptr.cast::<f32>().add(a).cast_const().cast(), self.devs[1], (b - a) * 4, down) })?;
        self.there[1][h].record_on(down)?;
        for c in 0..2 {
            set_device(self.devs[c])?;
            self.there[1][h].wait()?;
        }
        Ok(())
    }
    pub fn shared(&mut self, h: usize) -> Result<()> {
        for c in 0..2 {
            set_device(self.devs[c])?;
            self.there[0][h].wait()?;
            self.there[1][h].wait()?;
        }
        Ok(())
    }
    pub fn finish(&mut self, h: usize, x0: &mut DeviceBuffer<f32>, x1: &mut DeviceBuffer<f32>, n: usize) -> Result<()> {
        assert!(h < 2 && n <= self.cap && x0.len() >= n && x1.len() >= n);
        let xs = [x0, x1];
        for (c, x) in xs.into_iter().enumerate() {
            set_device(self.devs[c])?;
            if self.peer {
                // NV1: the peer's partial has arrived, and this card's own x has left (x changes in place)
                self.sent[1 - c][h][0].wait()?;
                self.sent[c][h][0].wait()?;
                axpy(x, &self.recv[c][h], 1.0, n)?;
                self.used[c][h].record()?;
                continue;
            }
            self.recvd[c][h].wait()?;
            // T022: x changes in place, so this card's own copy of it must have left too (the uploads' own stream no
            // longer implies that); the downloads are serial, the last piece covers all
            if self.own_up {
                self.sent[c][h][self.last[h]].wait()?;
            }
            axpy(x, &self.recv[c][h], 1.0, n)?;
            self.used[c][h].record()?;
        }
        Ok(())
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
            ck(sys::cudaEventRecord(a, cur_stream()))?;
            f()?;
            ck(sys::cudaEventRecord(b, cur_stream()))?;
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
            cur_stream(),
        )
    })
}

/// Bytes of one position's K and V with `nkv` heads, as `AttnDevState` stores them.
pub fn kv_row_bytes(nkv: usize) -> usize {
    nkv * (kv_words() + kv_vwords()) * 4
}

/// Attention layer state on the device: f32 KV cache [cap][nkv][256] each, plus scratch.
pub struct AttnDevState {
    pub k: DeviceBuffer<f32>,
    pub v: DeviceBuffer<f32>,
    pub q: DeviceBuffer<f32>,
    pub nh: usize,
    pub nkv: usize,
    /// Position for `attn_decode` (uploaded by it); `attn_decode_at` takes a caller-owned one instead.
    pub pos: DeviceBuffer<i32>,
    /// KV capacity in tokens (A3: `--max-context`; `ATTN_MAX_CTX` by default).
    pub cap: usize,
    /// C2: host-backed paged KV (k / v are then the page pool, `paged.n_slots * 4` rows); None: fully resident.
    pub paged: Option<KvPaged>,
    /// C5: ring cache of `ring` slots (position p at slot p % ring; the MTP drafter); 0: indexed by position.
    pub ring: usize,
}
/// E109: f32 words per KV head row: 256 (f32 cache, default) or 128 (`WM_KV=f16`, opt-in, lossy).
pub fn kv_words() -> usize {
    if matches!(kv16(), 1 | 3) { 128 } else { 256 }
}
/// f32 words per V head row: 128 when V is stored f16 (`f16` default since C3, `v16`), else 256.
pub fn kv_vwords() -> usize {
    if matches!(kv16(), 1 | 2) { 128 } else { 256 }
}
/// C3: 1: f16 K and V (default since 2026-12-11; f32 scores, softmax, accumulation); 0: f32 (`WM_KV=f32`, exact);
/// 2: f16 V only (`WM_KV=v16`); 3: f16 K only (`WM_KV=k16`)
pub fn kv16() -> i32 {
    unsafe { sys::wm_attn_kv16() }
}
/// The dense attention kernels' limit (shared-memory score row); rows past it take the A3 sparse path.
pub const ATTN_MAX_CTX: usize = 2048;
impl AttnDevState {
    /// The whole layer: 16 q heads, 2 kv heads.
    pub fn new() -> Result<Self> {
        Self::with_heads(16, 2)
    }
    /// A shard of the layer (H2: 8 q heads, 1 kv head per card).
    pub fn with_heads(nh: usize, nkv: usize) -> Result<Self> {
        Self::with_heads_ctx(nh, nkv, ATTN_MAX_CTX)
    }
    /// A3: KV capacity `cap` tokens.
    pub fn with_heads_ctx(nh: usize, nkv: usize, cap: usize) -> Result<Self> {
        let _m = mem::scope(mem::Tag::KvMain);
        Ok(AttnDevState {
            // E109: WM_KV=f16 stores the cache as f16 pairs in the same f32 buffers (half the length)
            k: DeviceBuffer::new(cap * nkv * kv_words())?,
            v: DeviceBuffer::new(cap * nkv * kv_vwords())?,
            // E070: room for 8 window rows; E093: 64 (prefill QSA batches) past ATTN_MAX_CTX
            q: DeviceBuffer::new(64 * nh * 256)?,
            nh,
            nkv,
            pos: DeviceBuffer::from_slice(&[0i32])?,
            cap,
            paged: None,
            ring: 0,
        })
    }
    /// C2: logical capacity `cap`, host-backed, with a pool of `n_slots` 4-row pages (slots below `KV_FIXED` hold
    /// positions < ATTN_MAX_CTX permanently). SC144-6: `pool == false` leaves the pool unallocated (`pool_alloc`
    /// before the first decode step).
    pub fn with_heads_paged(nh: usize, nkv: usize, cap: usize, n_slots: usize, pool: bool) -> Result<Self> {
        let cap = cap.div_ceil(4) * 4;
        let mut st = Self::with_heads_ctx(nh, nkv, 4)?;
        st.cap = cap;
        st.paged = Some(KvPaged::new(cap, n_slots)?);
        if pool {
            st.pool_alloc()?;
        }
        Ok(st)
    }
    /// (page table, host K segment table, host V segment table) for the prep kernels; nulls when resident.
    fn pg(&self) -> (*const i32, *const *mut c_void, *const *mut c_void) {
        match &self.paged {
            Some(p) => (p.map.as_ptr(), p.hk_tab.as_ptr() as *const *mut c_void, p.hv_tab.as_ptr() as *const *mut c_void),
            None => (std::ptr::null(), std::ptr::null(), std::ptr::null()),
        }
    }
    /// C2: (re)allocate the page pool (after a prompt released it). Pointers change: captured graphs must go.
    pub fn pool_alloc(&mut self) -> Result<()> {
        let p = self.paged.as_ref().expect("paged");
        let rows = p.n_slots * 4 * self.nkv;
        let _m = mem::scope(mem::Tag::KvPool);
        self.k = DeviceBuffer::new(1)?;
        self.v = DeviceBuffer::new(1)?;
        self.k = DeviceBuffer::new(rows * kv_words())?;
        self.v = DeviceBuffer::new(rows * kv_vwords())?;
        Ok(())
    }
    /// C2: release the page pool (the prompt path stages whole layers instead).
    pub fn pool_release(&mut self) -> Result<()> {
        self.k = DeviceBuffer::new(1)?;
        self.v = DeviceBuffer::new(1)?;
        Ok(())
    }
    /// Bytes per position of K and of V (this card's heads, the cache element type).
    pub fn row_bytes(&self) -> (usize, usize) {
        (self.nkv * kv_words() * 4, self.nkv * kv_vwords() * 4)
    }
}

// ---- C2: host-backed paged KV (kernels/kv_page.cu, docs/CONTEXT_256K.md) ----
/// Pool slots that permanently hold positions < ATTN_MAX_CTX (identity pages; the dense kernels address them directly).
pub const KV_FIXED: usize = ATTN_MAX_CTX / 4;
/// Positions per host segment (allocated as the context grows).
pub const KV_SEG: usize = 1 << 14;
mod sys_kv {
    use std::os::raw::{c_int, c_void};
    extern "C" {
        pub fn wm_kv_resolve(a: *const *mut i32, n_slots: c_int, fixed: c_int, sel: *const i32, t: c_int, hk: *const *mut c_void, hv: *const *mut c_void, pk: *mut c_void, pv: *mut c_void, kpage: c_int, vpage: c_int, s: *mut c_void) -> c_int;
        pub fn wm_kv_reset(a: *const *mut i32, n_slots: c_int, fixed: c_int, n_blocks: c_int, s: *mut c_void) -> c_int;
        pub fn wm_kv_warm(a: *const *mut i32, n_slots: c_int, fixed: c_int, b0: c_int, n: c_int, s: *mut c_void) -> c_int;
    }
}
pub struct KvPaged {
    pub cap: usize,
    pub n_slots: usize,
    /// pt [cap / 4] | slot_block [S] | slot_stamp [S] | slot_ref [S] | ctl [16] | miss_block [S] | miss_slot [S]
    map: DeviceBuffer<i32>,
    hk_tab: DeviceBuffer<u64>,
    hv_tab: DeviceBuffer<u64>,
    host_k: Vec<PinnedHost<u8>>,
    host_v: Vec<PinnedHost<u8>>,
}
// SAFETY: device / pinned allocations owned by the struct, used from the engine thread that owns the state.
unsafe impl Send for KvPaged {}
impl KvPaged {
    fn new(cap: usize, n_slots: usize) -> Result<Self> {
        assert!(n_slots > KV_FIXED, "the pool needs dynamic slots");
        let _m = mem::scope(mem::Tag::KvPool);
        let nb = cap / 4;
        let nseg = cap.div_ceil(KV_SEG);
        let p = KvPaged {
            cap,
            n_slots,
            map: DeviceBuffer::new(nb.div_ceil(4) * 4 + 5 * n_slots.div_ceil(4) * 4 + 16)?,
            hk_tab: DeviceBuffer::from_slice(&vec![0u64; nseg])?,
            hv_tab: DeviceBuffer::from_slice(&vec![0u64; nseg])?,
            host_k: vec![],
            host_v: vec![],
        };
        p.reset()?;
        Ok(p)
    }
    fn arrays(&self) -> [*mut i32; 7] {
        // every array 16-byte aligned (the ctl block holds 64-bit counters; an odd page count misaligned them)
        let (nb, s) = ((self.cap / 4).div_ceil(4) * 4, self.n_slots.div_ceil(4) * 4);
        let b = self.map.as_ptr() as *mut i32;
        // SAFETY: offsets inside `map` (nb + 5 S + 16 ints, padded)
        unsafe { [b, b.add(nb), b.add(nb + s), b.add(nb + 2 * s), b.add(nb + 3 * s), b.add(nb + 3 * s + 16), b.add(nb + 4 * s + 16)] }
    }
    /// Every dynamic slot free, pages < KV_FIXED identity, counters zero.
    pub fn reset(&self) -> Result<()> {
        ck(unsafe { sys_kv::wm_kv_reset(self.arrays().as_ptr(), self.n_slots as c_int, KV_FIXED as c_int, (self.cap / 4) as c_int, cur_stream()) })
    }
    /// Dynamic slots [KV_FIXED, KV_FIXED + n) now hold pages [b0, b0 + n) (the caller fills their rows).
    pub fn warm(&self, b0: usize, n: usize) -> Result<()> {
        assert!(n <= self.n_slots - KV_FIXED && b0 >= KV_FIXED && b0 + n <= self.cap / 4);
        ck(unsafe { sys_kv::wm_kv_warm(self.arrays().as_ptr(), self.n_slots as c_int, KV_FIXED as c_int, b0 as c_int, n as c_int, cur_stream()) })
    }
    /// Host segments for positions [0, upto) (pinned, mapped; allocated on demand, 0.55 ms per MiB measured).
    pub fn ensure_host(&mut self, upto: usize, row_bytes: (usize, usize)) -> Result<()> {
        let need = upto.min(self.cap).div_ceil(KV_SEG);
        if need <= self.host_k.len() {
            return Ok(());
        }
        let _m = mem::scope(mem::Tag::KvMain);
        while self.host_k.len() < need {
            self.host_k.push(PinnedHost::new(KV_SEG * row_bytes.0)?);
            self.host_v.push(PinnedHost::new(KV_SEG * row_bytes.1)?);
        }
        let tk: Vec<u64> = self.host_k.iter().map(|h| h.ptr as u64).collect();
        let tv: Vec<u64> = self.host_v.iter().map(|h| h.ptr as u64).collect();
        self.hk_tab.copy_from(&tk)?;
        self.hv_tab.copy_from(&tv)
    }
    pub fn host_positions(&self) -> usize {
        self.host_k.len() * KV_SEG
    }
    /// Async copies of rows [p0, p1) between a device buffer in identity row layout (`d` row p at p * row bytes) and
    /// the host segments, on the current stream; `to_host` picks the direction. `k`: the K (true) or V arrays.
    pub fn copy_rows(&self, d: *mut c_void, p0: usize, p1: usize, row: usize, k: bool, to_host: bool) -> Result<()> {
        self.copy_rows_on(d, p0, p1, row, k, to_host, cur_stream())
    }
    /// `copy_rows` on stream `st`.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_rows_on(&self, d: *mut c_void, p0: usize, p1: usize, row: usize, k: bool, to_host: bool, st: *mut c_void) -> Result<()> {
        let (hk, hv) = self.host_segments();
        kv_copy_rows(if k { &hk } else { &hv }, d, p0, p1, row, to_host, st)
    }
    /// The host segment addresses (K, V); stable until the next `ensure_host` grows them.
    pub fn host_segments(&self) -> (Vec<usize>, Vec<usize>) {
        (self.host_k.iter().map(|h| h.ptr as usize).collect(), self.host_v.iter().map(|h| h.ptr as usize).collect())
    }
}
/// `KvPaged::copy_rows_on` over saved segment addresses `hs` (C4: another layer's host copy).
pub fn kv_copy_rows(hs: &[usize], d: *mut c_void, p0: usize, p1: usize, row: usize, to_host: bool, st: *mut c_void) -> Result<()> {
    {
        let mut p = p0;
        while p < p1 {
            let seg = p / KV_SEG;
            let e = p1.min((seg + 1) * KV_SEG);
            let h = unsafe { (hs[seg] as *mut u8).add((p % KV_SEG) * row) } as *mut c_void;
            let dd = unsafe { (d as *mut u8).add(p * row) } as *mut c_void;
            let n = (e - p) * row;
            ck(unsafe { if to_host { sys::cudaMemcpyAsync(h, dd, n, 2, st) } else { sys::cudaMemcpyAsync(dd, h, n, 1, st) } })?;
            p = e;
        }
        Ok(())
    }
}
impl KvPaged {
    /// Counters: (pages fetched, page lookups, resolve calls, overflowing calls). Synchronous.
    pub fn counters(&self) -> Result<(u64, u64, u64, u32)> {
        let a = self.arrays();
        let mut c = [0i32; 16];
        ck(unsafe { sys::cudaMemcpy(c.as_mut_ptr() as *mut c_void, a[4] as *const c_void, 64, 2) })?;
        let u = |i: usize| (c[i] as u32 as u64) | ((c[i + 1] as u32 as u64) << 32);
        Ok((u(4), u(6), u(8), c[3] as u32))
    }
}
/// C5: the ring lists of t rows (positions `pos`) into `sc.sel` for `attn_sel_rows` (dense_skip: rows past 2048).
pub fn ring_sel(pos: &DeviceBuffer<i32>, t: usize, ring: usize, sc: &mut QsaScratch) -> Result<()> {
    assert!(t <= sc.rows && ring > QSA_SEL);
    ck(unsafe { sys::wm_ring_sel(pos.as_ptr(), t as c_int, ring as c_int, sc.sel.as_mut_ptr(), cur_stream()) })
}
/// C2: make every page rows [r0, r0 + t) of `sc.sel` name resident in `st`'s pool, then rewrite those rows' lists to
/// pool rows. Rows of one call must fit the dynamic slots (t * 514 <= n_slots - KV_FIXED): the caller tiles.
pub fn kv_resolve(st: &mut AttnDevState, sc: &mut QsaScratch, r0: usize, t: usize) -> Result<()> {
    let (kr, vr) = st.row_bytes();
    let p = st.paged.as_ref().expect("paged");
    assert!(t * 514 <= p.n_slots - KV_FIXED && r0 + t <= sc.rows);
    let a = p.arrays();
    ck(unsafe {
        sys_kv::wm_kv_resolve(
            a.as_ptr(), p.n_slots as c_int, KV_FIXED as c_int, sc.sel.as_ptr().add(r0 * QSA_SEL), t as c_int, p.hk_tab.as_ptr() as *const *mut c_void, p.hv_tab.as_ptr() as *const *mut c_void,
            st.k.as_mut_ptr() as *mut c_void, st.v.as_mut_ptr() as *mut c_void, (4 * kr) as c_int, (4 * vr) as c_int, cur_stream(),
        )
    })
}

// ---- A3: QSA indexer (docs/mvp/CTX_STATUS.md) ----
/// Indexer constants (HF config): budget 2048 tokens = 512 groups of 4, 4 heads x 128, one key head.
pub const QSA_GROUP: usize = 4;
pub const QSA_HD: usize = 128;
pub const QSA_SEL: usize = 2051;
pub const QSA_RING: usize = 1024;
const QSA_SEL_STRIDE: usize = 2052;
const QSA_NSPLIT: usize = 9;

/// Indexer weights of one attention layer: q [512][2048], k [128][2048] as BF16 (the GGUF's type) or f32 (the MTP
/// drafter's Q8_0, widened at load); f32 accumulation in the kernels.
pub struct QsaWeights {
    q: DeviceBuffer<u8>,
    k: DeviceBuffer<u8>,
    f32w: bool,
    pub q_norm: DeviceBuffer<f32>,
    pub k_norm: DeviceBuffer<f32>,
}
impl QsaWeights {
    pub fn bf16(q: &[u16], k: &[u16], q_norm: &[f32], k_norm: &[f32]) -> Result<Self> {
        assert!(q.len() == 512 * 2048 && k.len() == 128 * 2048 && q_norm.len() == 128 && k_norm.len() == 128);
        let by = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        Ok(QsaWeights { q: DeviceBuffer::from_slice(&by(q))?, k: DeviceBuffer::from_slice(&by(k))?, f32w: false, q_norm: DeviceBuffer::from_slice(q_norm)?, k_norm: DeviceBuffer::from_slice(k_norm)? })
    }
    pub fn f32(q: &[f32], k: &[f32], q_norm: &[f32], k_norm: &[f32]) -> Result<Self> {
        assert!(q.len() == 512 * 2048 && k.len() == 128 * 2048 && q_norm.len() == 128 && k_norm.len() == 128);
        let by = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        Ok(QsaWeights { q: DeviceBuffer::from_slice(&by(q))?, k: DeviceBuffer::from_slice(&by(k))?, f32w: true, q_norm: DeviceBuffer::from_slice(q_norm)?, k_norm: DeviceBuffer::from_slice(k_norm)? })
    }
    pub fn bytes(&self) -> usize {
        self.q.len() + self.k.len() + 4 * (self.q_norm.len() + self.k_norm.len())
    }
}
/// Indexer key caches of one attention layer on one card.
pub struct QsaCache {
    /// Ring [QSA_RING][128] of raw keys (W_ik x, before the norm), slot pos % QSA_RING.
    pub raw: DeviceBuffer<f32>,
    /// [cap / 4][128] compressed keys of the complete groups (f32, or f16 pairs under V10).
    pub comp: DeviceBuffer<f32>,
    /// cap / 4
    pub groups: usize,
}
/// V10: compressed indexer keys stored as f16 (default; `WM_QSA_COMP=f32` keeps f32). Scores stay f32.
pub fn qsa_comp16() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WM_QSA_COMP").as_deref() != Ok("f32"))
}
/// V10: set the kernels' key storage flag on the current device (once per device, at load).
pub fn qsa_comp_init() -> Result<()> {
    extern "C" {
        fn wm_qsa_set_comp16(on: c_int) -> c_int;
    }
    ck(unsafe { wm_qsa_set_comp16(qsa_comp16() as c_int) })
}
impl QsaCache {
    pub fn new(cap: usize) -> Result<Self> {
        let raw = {
            let _m = mem::scope(mem::Tag::QsaRaw);
            DeviceBuffer::new(QSA_RING * QSA_HD)?
        };
        let _m = mem::scope(mem::Tag::QsaComp);
        // V10: f16 keys take half the f32 words (`WM_QSA_COMP=f16`)
        let words = cap.div_ceil(QSA_GROUP) * QSA_HD;
        Ok(QsaCache { raw, comp: DeviceBuffer::new(if qsa_comp16() { words / 2 } else { words })?, groups: cap.div_ceil(QSA_GROUP) })
    }
    pub fn bytes(&self) -> usize {
        4 * (self.raw.len() + self.comp.len())
    }
    /// Q6F-Q1: a compressed-key buffer for `rows` positions (the kernels index it by group, so it can be grown by
    /// copying the prefix into a larger one).
    pub fn comp_buffer(rows: usize) -> Result<DeviceBuffer<f32>> {
        let _m = mem::scope(mem::Tag::QsaComp);
        let words = rows.div_ceil(QSA_GROUP) * QSA_HD;
        DeviceBuffer::new(if qsa_comp16() { words / 2 } else { words })
    }
}
/// Per-card scratch of the selection and the sparse attention, for up to `rows` rows (shared by the layers).
pub struct QsaScratch {
    pub rows: usize,
    pub qbuf: DeviceBuffer<f32>, // [rows][512]
    pub gs: DeviceBuffer<f32>,   // [rows][cap / 4]
    pub gs_stride: usize,
    /// [rows][QSA_SEL]: token positions per row, ascending, -1 padded (the output of `qsa_select`).
    pub sel: DeviceBuffer<i32>,
    pub scs: DeviceBuffer<f32>,  // [rows][nh][2052]
    pub part: DeviceBuffer<f32>, // [rows][nh][9][258]
    sms: i32,
}
impl QsaScratch {
    pub fn new(cap: usize, rows: usize, nh: usize) -> Result<Self> {
        let _m = mem::scope(mem::Tag::QsaScratch);
        let gs_stride = cap.div_ceil(QSA_GROUP).max(1);
        let (mut sms, mut dev) = (0, 0);
        ck(unsafe { sys::cudaGetDevice(&mut dev) })?;
        ck(unsafe { sys::cudaDeviceGetAttribute(&mut sms, 16, dev) })?; // cudaDevAttrMultiProcessorCount
        if let Some(n) = std::env::var("WM_SMS").ok().and_then(|v| v.parse().ok()).filter(|n| (1..sms).contains(n)) {
            sms = n; // as `wm_sms()`
        }
        Ok(QsaScratch {
            rows,
            qbuf: DeviceBuffer::new(rows * 4 * QSA_HD)?,
            gs: DeviceBuffer::new(rows * gs_stride)?,
            gs_stride,
            sel: DeviceBuffer::new(rows * QSA_SEL)?,
            scs: DeviceBuffer::new(rows * nh * QSA_SEL_STRIDE)?,
            part: DeviceBuffer::new(rows * nh * QSA_NSPLIT * 258)?,
            sms,
        })
    }
    pub fn bytes(&self) -> usize {
        4 * (self.qbuf.len() + self.gs.len() + self.sel.len() + self.scs.len() + self.part.len())
    }
}
/// Raw indexer keys of t rows (row j: x at x + j * x_stride, position pos[j]) into the ring, then the compressed key of
/// every group a row completes. Rollback-safe (a re-run position rewrites its slot and group).
pub fn qsa_keys(w: &QsaWeights, c: &mut QsaCache, x: &DeviceBuffer<f32>, x_stride: usize, pos: &DeviceBuffer<i32>, t: usize, rope_dims: usize, base: f32, eps: f32) -> Result<()> {
    assert!(t >= 1 && t + QSA_GROUP - 1 <= QSA_RING && pos.len() >= t && x.len() >= (t - 1) * x_stride + 2048);
    ck(unsafe {
        sys::wm_qsa_keys(w.k.as_ptr() as *const c_void, w.f32w as c_int, w.k_norm.as_ptr(), x.as_ptr(), x_stride as c_int, c.raw.as_mut_ptr(), c.comp.as_mut_ptr(), pos.as_ptr(), t as c_int, rope_dims as c_int, base, eps, cur_stream())
    })
}
mod sys_qw {
    use std::os::raw::{c_int, c_void};
    extern "C" {
        pub fn wm_qsa_window(
            wk: *const c_void, wq: *const c_void, wf32: c_int, kn: *const f32, qn: *const f32, x: *const f32, x_stride: c_int, raw: *mut f32, comp: *mut f32, qbuf: *mut f32, gs: *mut f32,
            gs_stride: c_int, sel: *mut i32, pos: *const i32, t: c_int, rope_dims: c_int, base: f32, eps: f32, s: *mut c_void,
        ) -> c_int;
    }
}
/// T104 (`WM_QSA_V3`, on from sm_75): `qsa_keys` and `qsa_select` of a decode window as one chain, the same results; false: not run (off, or not for these shapes).
#[allow(clippy::too_many_arguments)]
pub fn qsa_window(w: &QsaWeights, c: &mut QsaCache, sc: &mut QsaScratch, x: &DeviceBuffer<f32>, x_stride: usize, pos: &DeviceBuffer<i32>, t: usize, rope_dims: usize, base: f32, eps: f32) -> Result<bool> {
    assert!(t >= 1 && t <= sc.rows && t + QSA_GROUP - 1 <= QSA_RING && pos.len() >= t && x.len() >= (t - 1) * x_stride + 2048);
    assert!(c.groups <= sc.gs_stride, "scratch smaller than the cache capacity");
    let r = unsafe {
        sys_qw::wm_qsa_window(
            w.k.as_ptr() as *const c_void, w.q.as_ptr() as *const c_void, w.f32w as c_int, w.k_norm.as_ptr(), w.q_norm.as_ptr(), x.as_ptr(), x_stride as c_int, c.raw.as_mut_ptr(), c.comp.as_mut_ptr(),
            sc.qbuf.as_mut_ptr(), sc.gs.as_mut_ptr(), sc.gs_stride as c_int, sc.sel.as_mut_ptr(), pos.as_ptr(), t as c_int, rope_dims as c_int, base, eps, cur_stream(),
        )
    };
    if r == 100 {
        return Ok(false);
    }
    ck(r).map(|_| true)
}
/// The selection of t rows into `sc.sel` (after `qsa_keys` of the same rows): see docs/mvp/CTX_STATUS.md.
#[allow(clippy::too_many_arguments)]
pub fn qsa_select(w: &QsaWeights, c: &QsaCache, sc: &mut QsaScratch, x: &DeviceBuffer<f32>, x_stride: usize, pos: &DeviceBuffer<i32>, t: usize, rope_dims: usize, base: f32, eps: f32) -> Result<()> {
    assert!(t >= 1 && t <= sc.rows && pos.len() >= t && x.len() >= (t - 1) * x_stride + 2048);
    assert!(c.groups <= sc.gs_stride, "scratch smaller than the cache capacity");
    ck(unsafe {
        sys::wm_qsa_select(
            w.q.as_ptr() as *const c_void, w.f32w as c_int, w.q_norm.as_ptr(), x.as_ptr(), x_stride as c_int, c.comp.as_ptr(), sc.qbuf.as_mut_ptr(), sc.gs.as_mut_ptr(), sc.gs_stride as c_int,
            sc.sel.as_mut_ptr(), pos.as_ptr(), t as c_int, rope_dims as c_int, base, eps, sc.sms, cur_stream(),
        )
    })
}
mod sys_qp {
    use std::os::raw::{c_int, c_void};
    extern "C" {
        pub fn wm_qsa_proj(wk: *const c_void, wq: *const c_void, wf32: c_int, x: *const f32, x_stride: c_int, raw_all: *mut f32, q_all: *mut f32, t: c_int, s: *mut c_void) -> c_int;
        pub fn wm_qsa_keys_pre(raw_rows: *const f32, kn: *const f32, raw: *mut f32, comp: *mut f32, pos: *const i32, t: c_int, rope_dims: c_int, base: f32, eps: f32, s: *mut c_void) -> c_int;
        pub fn wm_qsa_select_pre(
            q_rows: *mut f32, qn: *const f32, comp: *const f32, gs: *mut f32, gs_stride: c_int, sel: *mut i32, pos: *const i32, t: c_int, rope_dims: c_int, base: f32, eps: f32, sms: c_int,
            s: *mut c_void,
        ) -> c_int;
    }
}
/// E106: both indexer projections of t prefill rows (x [t][x_stride]) at once: raw_all [t][128], q_all [t][512].
pub fn qsa_proj(w: &QsaWeights, x: &DeviceBuffer<f32>, x_stride: usize, t: usize, raw_all: &mut DeviceBuffer<f32>, q_all: &mut DeviceBuffer<f32>) -> Result<()> {
    assert!(t >= 1 && x.len() >= (t - 1) * x_stride + 2048 && raw_all.len() >= t * QSA_HD && q_all.len() >= t * 512);
    ck(unsafe { sys_qp::wm_qsa_proj(w.k.as_ptr() as *const c_void, w.q.as_ptr() as *const c_void, w.f32w as c_int, x.as_ptr(), x_stride as c_int, raw_all.as_mut_ptr(), q_all.as_mut_ptr(), t as c_int, cur_stream()) })
}
/// E106: `qsa_keys` from precomputed raw key rows [t][128].
#[allow(clippy::too_many_arguments)]
pub fn qsa_keys_pre(w: &QsaWeights, c: &mut QsaCache, raw_rows: &DeviceBuffer<f32>, pos: &DeviceBuffer<i32>, t: usize, rope_dims: usize, base: f32, eps: f32) -> Result<()> {
    assert!(t >= 1 && t + QSA_GROUP - 1 <= QSA_RING && pos.len() >= t && raw_rows.len() >= t * QSA_HD);
    ck(unsafe { sys_qp::wm_qsa_keys_pre(raw_rows.as_ptr(), w.k_norm.as_ptr(), c.raw.as_mut_ptr(), c.comp.as_mut_ptr(), pos.as_ptr(), t as c_int, rope_dims as c_int, base, eps, cur_stream()) })
}
/// E106: `qsa_select` from precomputed indexer q rows [t][512] (normalised and roped in place).
#[allow(clippy::too_many_arguments)]
pub fn qsa_select_pre(w: &QsaWeights, c: &QsaCache, sc: &mut QsaScratch, q_rows: &mut DeviceBuffer<f32>, pos: &DeviceBuffer<i32>, t: usize, rope_dims: usize, base: f32, eps: f32) -> Result<()> {
    assert!(t >= 1 && t <= sc.rows && pos.len() >= t && q_rows.len() >= t * 512);
    assert!(c.groups <= sc.gs_stride, "scratch smaller than the cache capacity");
    ck(unsafe {
        sys_qp::wm_qsa_select_pre(
            q_rows.as_mut_ptr(), w.q_norm.as_ptr(), c.comp.as_ptr(), sc.gs.as_mut_ptr(), sc.gs_stride as c_int, sc.sel.as_mut_ptr(), pos.as_ptr(), t as c_int, rope_dims as c_int, base, eps, sc.sms,
            cur_stream(),
        )
    })
}
/// Attention of t rows over `sc.sel` (split-K). Inputs / outputs as `attn_decode_rows`. `prep`: also run the q/k norm,
/// RoPE and K/V append (false when `attn_decode_rows` already did, in the same stream). `dense_skip`: leave rows that
/// see <= ATTN_MAX_CTX tokens to the dense kernels (decode: bitwise unchanged there).
#[allow(clippy::too_many_arguments)]
pub fn attn_sel_rows(
    qkv: &DeviceBuffer<f32>,
    k_off: usize,
    v_off: usize,
    in_stride: usize,
    q_norm: &DeviceBuffer<f32>,
    k_norm: &DeviceBuffer<f32>,
    st: &mut AttnDevState,
    sc: &mut QsaScratch,
    o: &mut DeviceBuffer<f32>,
    o_stride: usize,
    pos: &DeviceBuffer<i32>,
    t: usize,
    rope_dims: usize,
    base: f32,
    eps: f32,
    prep: bool,
    dense_skip: bool,
) -> Result<()> {
    attn_sel_rows_at(qkv, k_off, v_off, in_stride, q_norm, k_norm, st, sc, 0, o, o_stride, pos, t, rope_dims, base, eps, prep, dense_skip)
}
/// `attn_sel_rows` reading the selection rows from `sel_r0` on (C2: one tile of a paged call).
#[allow(clippy::too_many_arguments)]
pub fn attn_sel_rows_at(
    qkv: &DeviceBuffer<f32>,
    k_off: usize,
    v_off: usize,
    in_stride: usize,
    q_norm: &DeviceBuffer<f32>,
    k_norm: &DeviceBuffer<f32>,
    st: &mut AttnDevState,
    sc: &mut QsaScratch,
    sel_r0: usize,
    o: &mut DeviceBuffer<f32>,
    o_stride: usize,
    pos: &DeviceBuffer<i32>,
    t: usize,
    rope_dims: usize,
    base: f32,
    eps: f32,
    prep: bool,
    dense_skip: bool,
) -> Result<()> {
    let (nh, nkv) = (st.nh, st.nkv);
    assert!(sel_r0 + t <= sc.rows);
    assert!(t >= 1 && t <= sc.rows && pos.len() >= t && st.q.len() >= t * nh * 256 && sc.scs.len() >= t * nh * QSA_SEL_STRIDE);
    assert!(qkv.len() >= (t - 1) * in_stride + v_off + nkv * 256 && o.len() >= (t - 1) * o_stride + nh * 256);
    let b = qkv.as_ptr();
    let pg = st.pg();
    ck(unsafe {
        sys::wm_attn_sel_rows(
            b, b.add(k_off), b.add(v_off), q_norm.as_ptr(), k_norm.as_ptr(), st.q.as_mut_ptr(), st.k.as_mut_ptr(), st.v.as_mut_ptr(), sc.sel.as_ptr().add(sel_r0 * QSA_SEL),
            sc.scs.as_mut_ptr(), sc.part.as_mut_ptr(), o.as_mut_ptr(), pos.as_ptr(), rope_dims as c_int, base, eps, nh as c_int, nkv as c_int, t as c_int,
            in_stride as c_int, o_stride as c_int, prep as c_int, dense_skip as c_int, cur_stream(), pg.0, pg.1, pg.2, st.ring as c_int,
        )
    })
}
/// E095: attention of t consecutive prompt rows that see <= ATTN_MAX_CTX tokens (implicit list 0..pos; rows past it
/// are left to the QSA path), with the prep (q/k norm, RoPE, K/V written at pos). The many-row kernels of E093.
#[allow(clippy::too_many_arguments)]
pub fn attn_dense_rows(
    qkv: &DeviceBuffer<f32>, k_off: usize, v_off: usize, in_stride: usize, q_norm: &DeviceBuffer<f32>, k_norm: &DeviceBuffer<f32>, st: &mut AttnDevState, sc: &mut QsaScratch,
    o: &mut DeviceBuffer<f32>, o_stride: usize, pos: &DeviceBuffer<i32>, t: usize, rope_dims: usize, base: f32, eps: f32,
) -> Result<()> {
    let (nh, nkv) = (st.nh, st.nkv);
    assert!(t >= 1 && t <= sc.rows && pos.len() >= t && st.q.len() >= t * nh * 256 && sc.scs.len() >= t * nh * QSA_SEL_STRIDE);
    assert!(qkv.len() >= (t - 1) * in_stride + v_off + nkv * 256 && o.len() >= (t - 1) * o_stride + nh * 256);
    let b = qkv.as_ptr();
    let pg = st.pg();
    ck(unsafe {
        sys::wm_attn_sel_rows(
            b, b.add(k_off), b.add(v_off), q_norm.as_ptr(), k_norm.as_ptr(), st.q.as_mut_ptr(), st.k.as_mut_ptr(), st.v.as_mut_ptr(), std::ptr::null(),
            sc.scs.as_mut_ptr(), sc.part.as_mut_ptr(), o.as_mut_ptr(), pos.as_ptr(), rope_dims as c_int, base, eps, nh as c_int, nkv as c_int, t as c_int,
            in_stride as c_int, o_stride as c_int, 1, 0, cur_stream(), pg.0, pg.1, pg.2, st.ring as c_int,
        )
    })
}
/// Attention decode for the token at `pos` (M3 v0): o [16 x 256] from the projections; appends K/V at `pos`.
/// Attention decode for the token at `pos` (uploads `pos` into the state, then `attn_decode_at`).
#[allow(clippy::too_many_arguments)]
pub fn attn_decode(
    qg: &DeviceBuffer<f32>,
    k: &DeviceBuffer<f32>,
    v: &DeviceBuffer<f32>,
    q_norm: &DeviceBuffer<f32>,
    k_norm: &DeviceBuffer<f32>,
    st: &mut AttnDevState,
    o: &mut DeviceBuffer<f32>,
    pos: usize,
    rope_dims: usize,
    base: f32,
    eps: f32,
) -> Result<()> {
    assert!(pos < ATTN_MAX_CTX);
    let mut p = std::mem::replace(&mut st.pos, DeviceBuffer::new(1)?);
    p.copy_from(&[pos as i32])?;
    let r = attn_decode_at(qg, k, v, q_norm, k_norm, st, o, &p, rope_dims, base, eps);
    st.pos = p;
    r
}
/// Attention decode with the position in device memory (graph-safe). The caller keeps pos < ATTN_MAX_CTX.
#[allow(clippy::too_many_arguments)]
/// E071: attention scores by `attn_score8_k` (K tile shared by the 8 q heads of a kv head; bit-identical). Process-wide
/// switch; allocates the current device's score scratch, so call it for every device before any capture.
pub fn attn_set_score8(on: bool) -> Result<()> {
    ck(unsafe { sys::wm_attn_set_score8(on as c_int) })
}
/// E070: `attn_decode_at` for t window rows in one prep + one attention launch. Row j's q|gate at qkv + j * in_stride,
/// its k at + k_off, v at + v_off (same stride), output at o + j * o_stride, position pos[j]. Per row bit-identical.
/// `dense` false (T125): only the prep launch, for rows that all lie past `ATTN_MAX_CTX` (the dense kernels skip those).
#[allow(clippy::too_many_arguments)]
pub fn attn_decode_rows(
    qkv: &DeviceBuffer<f32>,
    k_off: usize,
    v_off: usize,
    in_stride: usize,
    q_norm: &DeviceBuffer<f32>,
    k_norm: &DeviceBuffer<f32>,
    st: &mut AttnDevState,
    o: &mut DeviceBuffer<f32>,
    o_stride: usize,
    pos: &DeviceBuffer<i32>,
    t: usize,
    rope_dims: usize,
    base: f32,
    eps: f32,
    dense: bool,
) -> Result<()> {
    let (nh, nkv) = (st.nh, st.nkv);
    assert!((1..=8).contains(&t) && pos.len() >= t && st.q.len() >= t * nh * 256);
    assert!(qkv.len() >= (t - 1) * in_stride + v_off + nkv * 256 && k_off + nkv * 256 <= v_off.max(k_off + nkv * 256) && o.len() >= (t - 1) * o_stride + nh * 256);
    let base_ptr = qkv.as_ptr();
    let pg = st.pg();
    ck(unsafe {
        sys::wm_attn_decode_rows(
            base_ptr,
            base_ptr.add(k_off),
            base_ptr.add(v_off),
            q_norm.as_ptr(),
            k_norm.as_ptr(),
            st.q.as_mut_ptr(),
            st.k.as_mut_ptr(),
            st.v.as_mut_ptr(),
            o.as_mut_ptr(),
            pos.as_ptr(),
            rope_dims as c_int,
            base,
            eps,
            nh as c_int,
            nkv as c_int,
            t as c_int,
            in_stride as c_int,
            o_stride as c_int,
            cur_stream(),
            pg.0,
            pg.1,
            pg.2,
            st.ring as c_int,
            dense as c_int,
        )
    })
}
pub fn attn_decode_at(
    qg: &DeviceBuffer<f32>,
    k: &DeviceBuffer<f32>,
    v: &DeviceBuffer<f32>,
    q_norm: &DeviceBuffer<f32>,
    k_norm: &DeviceBuffer<f32>,
    st: &mut AttnDevState,
    o: &mut DeviceBuffer<f32>,
    pos: &DeviceBuffer<i32>,
    rope_dims: usize,
    base: f32,
    eps: f32,
) -> Result<()> {
    let (nh, nkv) = (st.nh, st.nkv);
    assert!(qg.len() >= nh * 512 && k.len() >= nkv * 256 && v.len() >= nkv * 256 && o.len() >= nh * 256);
    let pg = st.pg();
    ck(unsafe {
        sys::wm_attn_decode(
            qg.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            q_norm.as_ptr(),
            k_norm.as_ptr(),
            st.q.as_mut_ptr(),
            st.k.as_mut_ptr(),
            st.v.as_mut_ptr(),
            o.as_mut_ptr(),
            pos.as_ptr(),
            rope_dims as c_int,
            base,
            eps,
            nh as c_int,
            nkv as c_int,
            cur_stream(),
            pg.0,
            pg.1,
            pg.2,
        )
    })
}

/// GDN weights that stay on the device (f32).
pub struct GdnWeights {
    pub conv_w: DeviceBuffer<f32>,
    pub a: DeviceBuffer<f32>,
    pub dt_bias: DeviceBuffer<f32>,
    pub norm: DeviceBuffer<f32>,
}
/// GDN per-layer state on the device.
pub struct GdnDevState {
    pub conv: DeviceBuffer<f32>,
    pub s: DeviceBuffer<f32>,
    pub c: DeviceBuffer<f32>,
    pub nk: usize,
    pub nv: usize,
    /// E057: per-row (conv, S) banks for verify windows, allocated on first use.
    pub bank: Vec<(DeviceBuffer<f32>, DeviceBuffer<f32>)>,
    /// T038: the pending window's log instead of banks.
    pub log: Option<GdnLog>,
    /// T112: the lazy state's rows of the last two windows (`gdn_lazy`; layout: gdn_step.cu, `Bank`).
    pub lazy: Option<DeviceBuffer<f32>>,
}
/// T038: what a partly accepted window is replayed from: the state before it and, per row, the conv inputs (`hist`, after
/// the old conv state), k, delta and decay; `c`: scratch for the rows' conv outputs.
pub struct GdnLog {
    c: DeviceBuffer<f32>,
    hist: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    d: DeviceBuffer<f32>,
    dc: DeviceBuffer<f32>,
    s0: DeviceBuffer<f32>,
}
impl GdnLog {
    const ROWS: usize = 8;
    /// f32 values of the log of a layer with `nk` K and `nv` V heads.
    pub fn values(nk: usize, nv: usize) -> usize {
        let (c, t) = (128 * (2 * nk + nv), Self::ROWS);
        (2 * t + 3) * c + t * (nk * 128 + nv * 128 + nv) + nv * 128 * 128
    }
}
/// T038: verify windows run the recurrent core in one pass (`WM_GDN_WIN=0`: row by row through banks). On from sm_70, not
/// measured on the P5000.
pub fn gdn_win() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| turing("WM_GDN_WIN"))
}
impl GdnDevState {
    /// The whole layer: 16 K heads, 32 V heads.
    pub fn new() -> Result<Self> {
        Self::with_heads(16, 32)
    }
    /// A shard (H2: 8 K, 16 V heads per card). Channels C = 128 (2 nk + nv).
    pub fn with_heads(nk: usize, nv: usize) -> Result<Self> {
        let _m = mem::scope(mem::Tag::Gdn);
        let c = 128 * (2 * nk + nv);
        Ok(GdnDevState {
            conv: DeviceBuffer::from_slice(&vec![0f32; 3 * c])?,
            s: DeviceBuffer::from_slice(&vec![0f32; nv * 128 * 128])?,
            c: DeviceBuffer::new(c)?,
            nk,
            nv,
            bank: vec![],
            log: None,
            lazy: None,
        })
    }
    /// T038: make sure the window log exists.
    pub fn ensure_log(&mut self) -> Result<()> {
        if self.log.is_none() {
            let _m = mem::scope(mem::Tag::GdnBank);
            let (c, t) = (128 * (2 * self.nk + self.nv), GdnLog::ROWS);
            self.log = Some(GdnLog {
                c: DeviceBuffer::new(t * c)?,
                hist: DeviceBuffer::new((t + 3) * c)?,
                k: DeviceBuffer::new(t * self.nk * 128)?,
                d: DeviceBuffer::new(t * self.nv * 128)?,
                dc: DeviceBuffer::new(t * self.nv)?,
                s0: DeviceBuffer::new(self.s.len())?,
            });
        }
        Ok(())
    }
    /// T112: make sure the lazy state's banks exist (zeroed: the kernels tell a window's exchange values by its tag).
    pub fn ensure_lazy(&mut self) -> Result<()> {
        if self.lazy.is_none() {
            let _m = mem::scope(mem::Tag::GdnBank);
            let mut b = DeviceBuffer::new(gdn_lazy_values(self.nk, self.nv))?;
            b.zero_async()?;
            self.lazy = Some(b);
        }
        Ok(())
    }
    /// T112: `s` and `conv` become the state after the first `rows` rows of bank `bank`.
    pub fn settle(&mut self, bank: usize, rows: usize) -> Result<()> {
        let l = self.lazy.as_ref().expect("no lazy state");
        ck(unsafe { sys_rows::wm_gdn_settle(self.s.as_mut_ptr(), self.conv.as_mut_ptr(), self.nk as c_int, self.nv as c_int, l.as_ptr(), bank as c_int, rows as c_int, cur_stream()) })
    }
    /// T038: the live state becomes the one after the first `keep` rows of the logged window.
    pub fn replay(&mut self, keep: usize) -> Result<()> {
        let l = self.log.as_mut().expect("no window log");
        ck(unsafe {
            sys_gseq::wm_gdn_replay(
                self.s.as_mut_ptr(), self.conv.as_mut_ptr(), self.nk as c_int, self.nv as c_int, keep as c_int, l.hist.as_mut_ptr(), l.k.as_mut_ptr(), l.d.as_mut_ptr(), l.dc.as_mut_ptr(),
                l.s0.as_mut_ptr(), cur_stream(),
            )
        })
    }
    /// Make sure `n` (conv, S) banks exist (E057).
    pub fn ensure_banks(&mut self, n: usize) -> Result<()> {
        let _m = mem::scope(mem::Tag::GdnBank);
        while self.bank.len() < n {
            self.bank.push((DeviceBuffer::new(self.conv.len())?, DeviceBuffer::new(self.s.len())?));
        }
        Ok(())
    }
    /// T004: make bank `i`'s values the live state by device copies (the live buffers keep their addresses, so
    /// captured graphs stay valid). Same bits as `commit_bank`; bank `i` keeps its copy, rewritten before any read.
    pub fn commit_bank_copy(&mut self, i: usize) -> Result<()> {
        let (cv, sv) = &self.bank[i];
        copy_d2d_async(&mut self.conv, cv)?;
        copy_d2d_async(&mut self.s, sv)
    }
    /// Make bank `i` the live state (pointer swap, no copy): the state after verify-window row i.
    pub fn commit_bank(&mut self, i: usize) {
        let (cv, sv) = &mut self.bank[i];
        std::mem::swap(&mut self.conv, cv);
        std::mem::swap(&mut self.s, sv);
    }
}

/// E057: `gdn_step` reading the live state (`src = None`) or bank `src`, writing bank `dst` (V12: or the live state,
/// `dst = None`, for a window's last row when an earlier row has read it). Same arithmetic as `gdn_step`.
/// V12: whether a verify window's last row writes the live state (one bank fewer per layer; `WM_GDN_LIVE_LAST=0` reverts).
pub fn gdn_live_last() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WM_GDN_LIVE_LAST").as_deref() != Ok("0"))
}
#[allow(clippy::too_many_arguments)]
pub fn gdn_step_bank(
    w: &GdnWeights,
    st: &mut GdnDevState,
    src: Option<usize>,
    dst: Option<usize>,
    raw: &DeviceBuffer<f32>,
    z: &DeviceBuffer<f32>,
    b: &DeviceBuffer<f32>,
    a: &DeviceBuffer<f32>,
    o: &mut DeviceBuffer<f32>,
    eps: f32,
) -> Result<()> {
    let (nk, nv) = (st.nk, st.nv);
    let c = 128 * (2 * nk + nv);
    assert!(raw.len() >= c && z.len() >= nv * 128 && b.len() >= nv && a.len() >= nv && o.len() >= nv * 128);
    // in place is never asked for: the live state is written only from a bank
    assert!(dst.is_none_or(|d| d < st.bank.len()) && src.is_none_or(|s| s < st.bank.len() && Some(s) != dst) && (src.is_some() || dst.is_some()));
    let (ci, si) = match src {
        None => (st.conv.as_ptr(), st.s.as_ptr()),
        Some(i) => (st.bank[i].0.as_ptr(), st.bank[i].1.as_ptr()),
    };
    let (co, so) = match dst {
        Some(d) => (st.bank[d].0.as_mut_ptr(), st.bank[d].1.as_mut_ptr()),
        None => (st.conv.as_mut_ptr(), st.s.as_mut_ptr()),
    };
    ck(unsafe {
        sys::wm_gdn_step_io(
            raw.as_ptr(),
            w.conv_w.as_ptr(),
            ci,
            co,
            st.c.as_mut_ptr(),
            z.as_ptr(),
            b.as_ptr(),
            a.as_ptr(),
            w.a.as_ptr(),
            w.dt_bias.as_ptr(),
            w.norm.as_ptr(),
            si,
            so,
            o.as_mut_ptr(),
            eps,
            nk as c_int,
            nv as c_int,
            cur_stream(),
        )
    })
}
/// One GDN decode step (M3 v0): o [4096] from the projections raw [8192], z [4096], b, a [32]; updates the state.
#[allow(clippy::too_many_arguments)]
pub fn gdn_step(
    w: &GdnWeights,
    st: &mut GdnDevState,
    raw: &DeviceBuffer<f32>,
    z: &DeviceBuffer<f32>,
    b: &DeviceBuffer<f32>,
    a: &DeviceBuffer<f32>,
    o: &mut DeviceBuffer<f32>,
    eps: f32,
) -> Result<()> {
    let (nk, nv) = (st.nk, st.nv);
    let c = 128 * (2 * nk + nv);
    assert!(raw.len() >= c && z.len() >= nv * 128 && b.len() >= nv && a.len() >= nv && o.len() >= nv * 128 && w.conv_w.len() >= 4 * c);
    ck(unsafe {
        sys::wm_gdn_step(
            raw.as_ptr(),
            w.conv_w.as_ptr(),
            st.conv.as_mut_ptr(),
            st.c.as_mut_ptr(),
            z.as_ptr(),
            b.as_ptr(),
            a.as_ptr(),
            w.a.as_ptr(),
            w.dt_bias.as_ptr(),
            w.norm.as_ptr(),
            st.s.as_mut_ptr(),
            o.as_mut_ptr(),
            eps,
            nk as c_int,
            nv as c_int,
            cur_stream(),
        )
    })
}

/// Q6_K matvec with f32 activations (M3 v0 expert kernel): y [t][rows] = W . x. `w_off` is a byte offset into `w`
/// (one expert of a 3D tensor).
pub fn q6_k_matvec_f32(
    w: &DeviceBuffer<u8>,
    w_off: usize,
    x: &DeviceBuffer<f32>,
    y: &mut DeviceBuffer<f32>,
    rows: usize,
    k: usize,
    t: usize,
) -> Result<()> {
    assert!(k % 256 == 0 && (1..=4).contains(&t));
    assert!(w.len() >= w_off + rows * k / 256 * 210 && x.len() >= t * k && y.len() >= t * rows);
    ck(unsafe {
        sys::wm_q6_k_matvec_f32(
            (w.ptr as *const u8).add(w_off) as *const c_void,
            x.as_ptr(),
            y.as_mut_ptr(),
            rows as c_int,
            k as c_int,
            t as c_int,
            cur_stream(),
        )
    })
}

/// Quantize f32 activations (len multiple of 32) to int8 per 32-block + f32 scales, for the DP4A kernels.
/// E089 (`WM_ACT=f32`): give an int8 activation buffer its f32 copy (the DP4A matvecs then read unrounded x).
/// PP-4: the buffers the current activation mode adds to an int8 activation buffer (E089 f32 copy, E091 / PP-3
/// residual planes), owned here and unregistered on drop (before they are freed). Hold it as long as the buffer is used;
/// declare it before the buffer so it drops first. Allocated on the current device. `None` in the int8 mode.
pub struct QxReg {
    q: *const i8,
    _f: Option<DeviceBuffer<f32>>,
    _planes: Vec<(DeviceBuffer<i8>, DeviceBuffer<f32>)>,
}
// the pointer is only a registry key (the buffers are owned here)
unsafe impl Send for QxReg {}
unsafe impl Sync for QxReg {}
impl Drop for QxReg {
    fn drop(&mut self) {
        unsafe { sys::wm_qx_unregister(self.q) };
    }
}
impl QxReg {
    /// The registered buffer's plane 2 (residual) quants, when the mode has one (tests and diagnostics).
    pub fn plane2(&self) -> Option<&DeviceBuffer<i8>> {
        self._planes.first().map(|(q, _)| q)
    }
}
pub fn qx_register(q: &DeviceBuffer<i8>) -> Result<Option<QxReg>> {
    let (mut np, mut f32) = (0, 0);
    unsafe { sys::wm_qx_needs(&mut np, &mut f32) };
    if np == 0 && f32 == 0 {
        return Ok(None);
    }
    let cap = q.len();
    let f = if f32 != 0 { Some(DeviceBuffer::<f32>::new(cap)?) } else { None };
    let mut planes = vec![];
    for _ in 0..np {
        planes.push((DeviceBuffer::<i8>::new(cap)?, DeviceBuffer::<f32>::new(cap / 32 + 1)?));
    }
    let pp = |i: usize| planes.get(i).map_or((std::ptr::null_mut(), std::ptr::null_mut()), |(a, b): &(DeviceBuffer<i8>, DeviceBuffer<f32>)| (a.ptr as *mut i8, b.ptr as *mut f32));
    let ((q2, d2), (q3, d3)) = (pp(0), pp(1));
    ck(unsafe { sys::wm_qx_register(q.as_ptr(), cap, f.as_ref().map_or(std::ptr::null_mut(), |b| b.ptr as *mut f32), q2, d2, q3, d3) })?;
    Ok(Some(QxReg { q: q.as_ptr(), _f: f, _planes: planes }))
}
/// PP-3d: name a weight buffer for `WM_PREC_TRACE` / `WM_PREC_STRICT` (family, layer, device).
pub fn prec_tag<T: Copy>(b: &DeviceBuffer<T>, tag: &str) -> Result<()> {
    let c = std::ffi::CString::new(tag).unwrap();
    ck(unsafe { sys::wm_prec_tag(b.ptr as *const c_void, b.len * std::mem::size_of::<T>(), c.as_ptr()) })
}
/// PP-4: registered activation buffers (leak check).
pub fn qx_count() -> usize {
    unsafe { sys::wm_qx_count() as usize }
}
/// PP-Next 1: clear the x2 weight filter (ranges and on / off).
pub fn x2_reset() {
    unsafe { sys::wm_x2_reset() }
}
/// X2P-4 (`WM_X2_ONLY`): turn the per-weight x2 filter on (`None`) or add a weight buffer to the x2 set.
pub fn x2_weights<T: Copy>(b: Option<&DeviceBuffer<T>>) -> Result<()> {
    let (p, n) = b.map_or((std::ptr::null(), 0), |b| (b.ptr as *const c_void, b.len * std::mem::size_of::<T>()));
    ck(unsafe { sys::wm_x2_weights(p, n) })
}
/// PP-3: `WM_ACT=x2f` (two activation planes at the fixed residual scale d1 / 256).
pub fn act_fixed() -> bool {
    unsafe { sys::wm_act_fixed() != 0 }
}
/// PP-15: `WM_ACT=x2f WM_ACT_PREFILL=x2` (adaptive x2 in the prompt chunks, x2f elsewhere).
pub fn act_split() -> bool {
    unsafe { sys::wm_act_split() != 0 }
}
/// PS-7 (`WM_ACT_PREFILL_TAIL=N`, two-plane modes only, opt-in, changes the output): prompt chunks that end at least N
/// rows before the prompt's end run one int8 plane. None = off.
pub fn act_prefill_tail() -> Option<usize> {
    usize::try_from(unsafe { sys::wm_act_tail() }).ok()
}
/// PP-15: the prompt-chunk phase for as long as the guard lives (a no-op without the split or an early chunk).
/// `PrefillPhase::leave` ends it and returns an error if any consumer read planes quantised in the other mode.
pub struct PrefillPhase(bool);
impl PrefillPhase {
    /// `early`: PS-7, this chunk runs one int8 plane whatever the mode.
    pub fn enter(early: bool) -> Self {
        let ph = if early { 2 } else { act_split() as i32 };
        if ph != 0 {
            unsafe { sys::wm_act_set_prefill_phase(ph) };
        }
        PrefillPhase(ph != 0)
    }
    pub fn leave(mut self) -> std::result::Result<(), String> {
        if !self.0 {
            return Ok(());
        }
        self.0 = false;
        match unsafe { sys::wm_act_set_prefill_phase(0) } {
            0 => Ok(()),
            n => Err(format!("PP-15: {n} activation-plane reads in the wrong scale mode")),
        }
    }
}
impl Drop for PrefillPhase {
    fn drop(&mut self) {
        if self.0 {
            unsafe { sys::wm_act_set_prefill_phase(0) };
        }
    }
}
/// Activation planes of the process's mode (1 int8, 2 x2 / x2f, 3 x3): what buffers must hold, in every prompt phase.
pub fn act_passes() -> usize {
    unsafe { sys::wm_act_planes() as usize }
}
pub fn act_f32() -> bool {
    unsafe { sys::wm_act_f32() != 0 }
}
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
            cur_stream(),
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
            cur_stream(),
        )
    })
}

/// Dense T=1 DP4A weights, with contiguous quant and scale planes in one device allocation.
pub struct Q8Planes(DeviceBuffer<u8>);

impl Q8Planes {
    /// The packed planes (X2P-4: weight-range registration).
    pub fn buf(&self) -> &DeviceBuffer<u8> {
        &self.0
    }
    pub fn from_gguf(blocks: &[u8]) -> Result<Self> {
        Ok(Self(DeviceBuffer::from_slice(&q8_planes_pack(blocks))?))
    }

    fn check_shape(&self, xq: &DeviceBuffer<i8>, xd: &DeviceBuffer<f32>, y: &DeviceBuffer<f32>, rows: usize, k: usize) {
        assert!((1..=i32::MAX as usize - 3).contains(&rows) && (1..=i32::MAX as usize).contains(&k));
        assert!(k % 32 == 0 && self.0.len() == rows * (k / 32) * 34);
        assert!(xq.len() >= k && xd.len() >= k / 32 && y.len() >= rows);
    }

    pub fn matvec(&self, xq: &DeviceBuffer<i8>, xd: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, rows: usize, k: usize) -> Result<()> {
        self.check_shape(xq, xd, y, rows, k);
        ck(unsafe {
            sys::wm_q8_planes_matvec(self.0.as_ptr(), xq.as_ptr(), xd.as_ptr(), y.as_mut_ptr(), rows as c_int, k as c_int, cur_stream())
        })
    }

    /// T = 1..4 rows at once: xq [t][k], xd [t][k/32], y [t][rows]; each row bit-identical to `matvec`.
    pub fn matvec_t(&self, xq: &DeviceBuffer<i8>, xd: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, rows: usize, k: usize, t: usize) -> Result<()> {
        assert!((1..=8).contains(&t) && k % 32 == 0 && self.0.len() == rows * (k / 32) * 34);
        assert!(xq.len() >= t * k && xd.len() >= t * k / 32 && y.len() >= t * rows);
        ck(unsafe {
            sys::wm_q8_planes_matvec_t(self.0.as_ptr(), xq.as_ptr(), xd.as_ptr(), y.as_mut_ptr(), rows as c_int, k as c_int, t as c_int, cur_stream())
        })
    }

    /// T012: quantise x [t][k] and multiply in one launch, y [t][rows] (`gate`: silu(gate . x) * (self . x)), bit-identical
    /// to `quantize_x_q8` + `matvec_t` / `swiglu_t`. Ok(false): not for this device, mode or shape; nothing was launched.
    pub fn matvec_x(&self, gate: Option<&Self>, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, rows: usize, k: usize, t: usize) -> Result<bool> {
        assert!(k % 32 == 0 && self.0.len() == rows * (k / 32) * 34 && x.len() >= t * k && y.len() >= t * rows);
        assert!(gate.is_none_or(|g| g.0.len() == self.0.len()));
        let g = gate.map_or(std::ptr::null(), |g| g.0.as_ptr());
        match unsafe { sys::wm_q8_planes_matvec_x(self.0.as_ptr(), g, x.as_ptr(), y.as_mut_ptr(), rows as c_int, k as c_int, t as c_int, cur_stream()) } {
            100 => Ok(false),
            r => ck(r).map(|_| true),
        }
    }

    /// T111: y [t][rows] = W x, also stored at `put` (the exchange slot), bit-identical to `matvec_t`; `x` (quantised here, t <= 2) or its
    /// codes. Ok(false): not for this device, mode or shape; nothing was launched.
    #[allow(clippy::too_many_arguments)]
    pub fn rows_put(&self, x: Option<&DeviceBuffer<f32>>, xq: &DeviceBuffer<i8>, xd: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, put: *mut f32, rows: usize, k: usize, t: usize) -> Result<bool> {
        assert!(k % 32 == 0 && self.0.len() == rows * (k / 32) * 34 && y.len() >= t * rows && !put.is_null());
        assert!(x.map_or(xq.len() >= t * k && xd.len() >= t * k / 32, |x| x.len() >= t * k));
        let xp = x.map_or(std::ptr::null(), |x| x.as_ptr());
        match unsafe { sys_rows::wm_q8_planes_rows_put(self.0.as_ptr(), xp, xq.as_ptr(), xd.as_ptr(), y.as_mut_ptr(), put, rows as c_int, k as c_int, t as c_int, cur_stream()) } {
            100 => Ok(false),
            r => ck(r).map(|_| true),
        }
    }

    /// T118: `rows_put` that finishes the exchange in the same launch: h [t][4][rows] += (y + the other card's y) * inj [t][4]; y itself is not kept.
    #[allow(clippy::too_many_arguments)]
    pub fn rows_inj(
        &self, x: Option<&DeviceBuffer<f32>>, xq: &DeviceBuffer<i8>, xd: &DeviceBuffer<f32>, s: &XSlot, h: &mut DeviceBuffer<f32>, inj: &DeviceBuffer<f32>, rows: usize, k: usize, t: usize,
    ) -> Result<bool> {
        assert!(k % 32 == 0 && self.0.len() == rows * (k / 32) * 34 && h.len() >= 4 * t * rows && inj.len() >= 4 * t);
        assert!(x.map_or(xq.len() >= t * k && xd.len() >= t * k / 32, |x| x.len() >= t * k));
        if xspin() < 2 {
            return Ok(false);
        }
        let xp = x.map_or(std::ptr::null(), |x| x.as_ptr());
        let r = unsafe {
            sys_rows::wm_q8_planes_rows_inj(
                self.0.as_ptr(), xp, xq.as_ptr(), xd.as_ptr(), s.put, s.rx, h.as_mut_ptr(), inj.as_ptr(), s.late, rows as c_int, k as c_int, t as c_int, cur_stream(),
            )
        };
        if r == 100 {
            return Ok(false);
        }
        ck(r).map(|_| true)
    }

    /// V5: y[i] = row idx[i] . x for i < n (rows = this matrix's row count); bit-identical to the native Q8_0
    /// kernel on a copy of those rows. Default int8 activations only (errors otherwise).
    pub fn gather(&self, idx: &DeviceBuffer<i32>, xq: &DeviceBuffer<i8>, xd: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, n: usize, rows: usize, k: usize) -> Result<()> {
        assert!(k % 32 == 0 && self.0.len() == rows * (k / 32) * 34 && idx.len() >= n && y.len() >= n && xq.len() >= k);
        ck(unsafe {
            sys::wm_q8_planes_gather(self.0.as_ptr(), idx.as_ptr(), xq.as_ptr(), xd.as_ptr(), y.as_mut_ptr(), n as c_int, rows as c_int, k as c_int, cur_stream())
        })
    }

    /// `matvec` that also stores every output to `y2` (E051: an `Allreduce2::next_slot`); y2 must hold `rows` f32.
    pub fn matvec2(&self, xq: &DeviceBuffer<i8>, xd: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, y2: *mut f32, rows: usize, k: usize) -> Result<()> {
        self.check_shape(xq, xd, y, rows, k);
        ck(unsafe {
            sys::wm_q8_planes_matvec2(self.0.as_ptr(), xq.as_ptr(), xd.as_ptr(), y.as_mut_ptr(), y2, rows as c_int, k as c_int, cur_stream())
        })
    }

    /// RC2-G3: `swiglu` for t rows (xq [t][k], xd [t][k / 32], a [t][rows]); each row bit-identical to `swiglu`.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_t(&self, up: &Self, xq: &DeviceBuffer<i8>, xd: &DeviceBuffer<f32>, a: &mut DeviceBuffer<f32>, rows: usize, k: usize, t: usize) -> Result<()> {
        assert!((1..=8).contains(&t) && xq.len() >= t * k && xd.len() >= t * k / 32 && a.len() >= t * rows);
        assert_eq!(self.0.len(), up.0.len());
        ck(unsafe { sys::wm_q8_planes_swiglu_t(self.0.as_ptr(), up.0.as_ptr(), xq.as_ptr(), xd.as_ptr(), a.as_mut_ptr(), rows as c_int, k as c_int, t as c_int, cur_stream()) })
    }
    /// silu(gate * x) * (up * x), with the same reductions as two T=1 matvecs.
    pub fn swiglu(&self, up: &Self, xq: &DeviceBuffer<i8>, xd: &DeviceBuffer<f32>, a: &mut DeviceBuffer<f32>, rows: usize, k: usize) -> Result<()> {
        self.check_shape(xq, xd, a, rows, k);
        assert_eq!(self.0.len(), up.0.len());
        ck(unsafe {
            sys::wm_q8_planes_swiglu(self.0.as_ptr(), up.0.as_ptr(), xq.as_ptr(), xd.as_ptr(), a.as_mut_ptr(),
                                     rows as c_int, k as c_int, cur_stream())
        })
    }
}

/// Scratch for the hyper-connection GatedResidual (Qwen4: D 2048, HC 4, R 256), T <= 8 tokens.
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
            // E067: room for T <= 8 (prefill windows)
            pre: DeviceBuffer::new(4 * 8 * 256)?,
            inj_p: DeviceBuffer::new(4 * 32)?,
            inj: DeviceBuffer::new(32)?,
            rstd: DeviceBuffer::new(32)?,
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
    hc_gated_residual_p(h, norm_w, w_down, w_up, w_inj, sc, x, t, eps, false)
}

/// Pack Q8_0 blocks into the planes layout (E035): all 32-byte quant payloads, then all fp16 scales. Same bytes.
pub fn q8_planes_pack(blocks: &[u8]) -> Vec<u8> {
    assert_eq!(blocks.len() % 34, 0);
    let mut packed = vec![0; blocks.len()];
    let (quants, scales) = packed.split_at_mut(blocks.len() / 34 * 32);
    for ((block, q), d) in blocks.chunks_exact(34).zip(quants.chunks_exact_mut(32)).zip(scales.chunks_exact_mut(2)) {
        q.copy_from_slice(&block[2..]);
        d.copy_from_slice(&block[..2]);
    }
    packed
}

/// `hc_gated_residual` with W_down / W_up optionally in the planes layout (`q8_planes_pack`, E048); W_inj native.
#[allow(clippy::too_many_arguments)]
pub fn hc_gated_residual_p(
    h: &DeviceBuffer<f32>,
    norm_w: &DeviceBuffer<f32>,
    w_down: &DeviceBuffer<u8>,
    w_up: &DeviceBuffer<u8>,
    w_inj: Option<&DeviceBuffer<u8>>,
    sc: &mut HcScratch,
    x: &mut DeviceBuffer<f32>,
    t: usize,
    eps: f32,
    planes: bool,
) -> Result<()> {
    assert!(
        (1..=8).contains(&t) && h.len() >= t * 8192 && norm_w.len() >= 8192 && x.len() >= t * 2048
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
            planes as c_int,
            cur_stream(),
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
            planes as c_int,
            cur_stream(),
        ))
    }
}

/// T119: `hc_gated_residual_p` of a residual both linked cards hold, card `s.c`'s part: half of W_down's rows and of x's columns, the other halves from the
/// other card, which makes the same call. Bit-identical. `ctl[3]`: the window's tag (never one of an earlier window). false: does not apply, nothing launched.
#[allow(clippy::too_many_arguments)]
pub fn hc_gated_residual_split(
    h: &DeviceBuffer<f32>, norm_w: &DeviceBuffer<f32>, w_down: &DeviceBuffer<u8>, w_up: &DeviceBuffer<u8>, w_inj: Option<&DeviceBuffer<u8>>, sc: &mut HcScratch, x: &mut DeviceBuffer<f32>, t: usize,
    eps: f32, planes: bool, ctl: &DeviceBuffer<i32>, s: &GrSlot,
) -> Result<bool> {
    assert!((1..=8).contains(&t) && h.len() >= t * 8192 && norm_w.len() >= 8192 && x.len() >= t * 2048 && ctl.len() >= 4);
    assert!(w_down.len() >= 256 * 8192 / 32 * 34 && w_up.len() >= 8192 * 256 / 32 * 34);
    let wi = w_inj.map_or(std::ptr::null(), |b| b.ptr as *const c_void);
    let rc = unsafe {
        sys_rows::wm_hc_gr_split(
            h.as_ptr(), norm_w.as_ptr(), w_down.ptr, wi, w_up.ptr, sc.pre.as_mut_ptr(), sc.inj_p.as_mut_ptr(), sc.rstd.as_mut_ptr(), sc.inj.as_mut_ptr(), x.as_mut_ptr(), t as c_int, eps,
            planes as c_int, s.c as c_int, ctl.as_ptr(), s.e as c_int, s.put, s.rx, s.late, cur_stream(),
        )
    };
    if rc == 100 { Ok(false) } else { ck(rc).map(|_| true) }
}

// ---- routed MoE on the device (kernels/moe_q6k.cu): no host sync
/// Softmax + top-k + renormalise: ids [k], w [k] (wm-ref::route on the device).
pub fn moe_route(logits: &DeviceBuffer<f32>, n_exp: usize, k: usize, ids: &mut DeviceBuffer<i32>, w: &mut DeviceBuffer<f32>) -> Result<()> {
    assert!(logits.len() >= n_exp && ids.len() >= k && w.len() >= k);
    ck(unsafe { sys::wm_moe_route(logits.as_ptr(), n_exp as c_int, k as c_int, ids.as_mut_ptr(), w.as_mut_ptr(), cur_stream()) })
}
/// PP-14: `moe_down_q6k_p` with a donor bank: experts with map[e] >= 0 read their down rows from `bank` slot map[e]
/// ([slot][dim][ff], ggml type `dt`: 8 = Q8_0, 30 = BF16). ff = 256 (this card's half), k = 8.
#[allow(clippy::too_many_arguments)]
pub fn moe_down_mix_p(down: &DeviceBuffer<u8>, bank: &DeviceBuffer<u8>, map: &DeviceBuffer<i32>, dt: u32, ids: &DeviceBuffer<i32>, w: &DeviceBuffer<f32>, a: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, ff: usize, dim: usize, k: usize) -> Result<()> {
    assert!(map.len() >= 256 && ids.len() >= k && w.len() >= k && a.len() >= k * ff && y.len() >= dim);
    ck(unsafe { sys::wm_moe_down_mix_p(down.ptr, bank.ptr, map.as_ptr(), dt as c_int, ids.as_ptr(), w.as_ptr(), a.as_ptr(), y.as_mut_ptr(), ff as c_int, dim as c_int, k as c_int, cur_stream()) })
}
/// PP-12 (route replay): ids = `forced` (device, k entries, in order), weights by the native routing arithmetic
/// (bit-identical to `moe_route` when `forced` equals its ordered ids). 256 experts only.
pub fn moe_route_forced(logits: &DeviceBuffer<f32>, n_exp: usize, k: usize, forced: &DeviceBuffer<i32>, ids: &mut DeviceBuffer<i32>, w: &mut DeviceBuffer<f32>) -> Result<()> {
    assert!(logits.len() >= n_exp && forced.len() >= k && ids.len() >= k && w.len() >= k);
    ck(unsafe { sys::wm_moe_route_forced(logits.as_ptr(), n_exp as c_int, k as c_int, forced.as_ptr(), ids.as_mut_ptr(), w.as_mut_ptr(), cur_stream()) })
}
/// a [k][ff] = silu(gate_e x) * (up_e x) for e = ids[j]; gate/up: resident Q6_K [n_exp][ff][dim].
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_q6k(
    gate: &DeviceBuffer<u8>,
    up: &DeviceBuffer<u8>,
    ids: &DeviceBuffer<i32>,
    x: &DeviceBuffer<f32>,
    a: &mut DeviceBuffer<f32>,
    ff: usize,
    dim: usize,
    k: usize,
) -> Result<()> {
    assert!(x.len() >= dim && a.len() >= k * ff && ids.len() >= k);
    ck(unsafe {
        sys::wm_moe_gate_up_q6k(gate.ptr, up.ptr, ids.as_ptr(), x.as_ptr(), a.as_mut_ptr(), ff as c_int, dim as c_int, k as c_int, cur_stream())
    })
}
/// y [dim] = sum_j w[j] down_{ids[j]} a[j]; down: resident Q6_K [n_exp][dim][ff].
#[allow(clippy::too_many_arguments)]
pub fn moe_down_q6k(
    down: &DeviceBuffer<u8>,
    ids: &DeviceBuffer<i32>,
    w: &DeviceBuffer<f32>,
    a: &DeviceBuffer<f32>,
    y: &mut DeviceBuffer<f32>,
    ff: usize,
    dim: usize,
    k: usize,
) -> Result<()> {
    assert!(y.len() >= dim && a.len() >= k * ff && ids.len() >= k && w.len() >= k);
    ck(unsafe {
        sys::wm_moe_down_q6k(down.ptr, ids.as_ptr(), w.as_ptr(), a.as_ptr(), y.as_mut_ptr(), ff as c_int, dim as c_int, k as c_int, cur_stream())
    })
}

// ---- PLE (kernels/ple.cu)
/// PLE weights on the device (norm gammas folded, conv f32 [8192][4]).
pub struct PleWeights {
    pub norm_key: DeviceBuffer<f32>,
    pub norm_query: DeviceBuffer<f32>,
    pub norm_conv: DeviceBuffer<f32>,
    pub conv: DeviceBuffer<f32>,
}
/// PLE state: the conv ring [9][8192] (zeros at start) and scratch.
pub struct PleDevState {
    pub ring: DeviceBuffer<f32>,
    pub gv: DeviceBuffer<f32>,
    pub gvn: DeviceBuffer<f32>,
    pub pos: DeviceBuffer<i32>,
}
impl PleDevState {
    pub fn new() -> Result<Self> {
        Ok(PleDevState { ring: DeviceBuffer::from_slice(&vec![0f32; 16 * 8192])?, gv: DeviceBuffer::new(8192)?, gvn: DeviceBuffer::new(8192)?, pos: DeviceBuffer::from_slice(&[0i32])? })
    }
}
/// h [8192] += PLE(h) for the token at `pos`, given key = W_k emb [8192] and value = W_v emb [2048].
pub fn ple(w: &PleWeights, st: &mut PleDevState, key: &DeviceBuffer<f32>, value: &DeviceBuffer<f32>, h: &mut DeviceBuffer<f32>, pos: usize, eps: f32) -> Result<()> {
    let mut p = std::mem::replace(&mut st.pos, DeviceBuffer::new(1)?);
    p.copy_from(&[pos as i32])?;
    let r = ple_at(w, st, key, value, h, &p, eps);
    st.pos = p;
    r
}
/// `ple` with the position in device memory (graph-safe).
pub fn ple_at(w: &PleWeights, st: &mut PleDevState, key: &DeviceBuffer<f32>, value: &DeviceBuffer<f32>, h: &mut DeviceBuffer<f32>, pos: &DeviceBuffer<i32>, eps: f32) -> Result<()> {
    assert!(key.len() >= 8192 && value.len() >= 2048 && h.len() >= 8192);
    ck(unsafe {
        sys::wm_ple(
            key.as_ptr(),
            value.as_ptr(),
            w.norm_key.as_ptr(),
            w.norm_query.as_ptr(),
            w.norm_conv.as_ptr(),
            w.conv.as_ptr(),
            st.gv.as_mut_ptr(),
            st.gvn.as_mut_ptr(),
            st.ring.as_mut_ptr(),
            h.as_mut_ptr(),
            pos.as_ptr(),
            eps,
            cur_stream(),
        )
    })
}

mod sys_ple {
    use std::os::raw::{c_int, c_void};
    extern "C" {
        #[allow(clippy::too_many_arguments)]
        pub fn wm_ple_rows(
            key: *const f32, value: *const f32, gk: *const f32, gq: *const f32, gc: *const f32, conv_w: *const f32, ring: *mut f32, h: *mut f32, pos: *const i32, eps: f32, t: c_int, s: *mut c_void,
        ) -> c_int;
    }
}
/// T018: `ple_at` over t consecutive rows (key [t][8192], value [t][2048], h [t][8192], pos: the first row's position)
/// in three launches; bitwise equal to t `ple_at` calls.
#[allow(clippy::too_many_arguments)]
pub fn ple_rows(w: &PleWeights, st: &mut PleDevState, key: &DeviceBuffer<f32>, value: &DeviceBuffer<f32>, h: &mut DeviceBuffer<f32>, pos: &DeviceBuffer<i32>, t: usize, eps: f32) -> Result<()> {
    assert!(t >= 1 && key.len() >= t * 8192 && value.len() >= t * 2048 && h.len() >= t * 8192 && pos.len() >= 1);
    ck(unsafe {
        sys_ple::wm_ple_rows(
            key.as_ptr(), value.as_ptr(), w.norm_key.as_ptr(), w.norm_query.as_ptr(), w.norm_conv.as_ptr(), w.conv.as_ptr(), st.ring.as_mut_ptr(), h.as_mut_ptr(), pos.as_ptr(), eps, t as c_int,
            cur_stream(),
        )
    })
}

/// V7: Q6_K bytes in the split layout of the `_p` MoE kernels: groups of 8 blocks, the 8 208-byte bodies (ql, qh,
/// scales) then the 8 fp16 d (1680 bytes per group; same size as the GGUF bytes). Block count a multiple of 8.
pub fn q6k_split8(b: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; b.len()];
    q6k_split8_into(b, &mut out);
    out
}
/// `q6k_split8` into `out` (same length), groups across up to 12 threads.
pub fn q6k_split8_into(b: &[u8], out: &mut [u8]) {
    const G: usize = 8 * 210;
    assert!(b.len() % G == 0 && out.len() == b.len(), "Q6_K split layout needs a multiple of 8 blocks");
    let per = (b.len() / G).div_ceil(12).max(1) * G;
    std::thread::scope(|sc| {
        for (src, dst) in b.chunks(per).zip(out.chunks_mut(per)) {
            sc.spawn(move || {
                for (gs, gd) in src.chunks_exact(G).zip(dst.chunks_exact_mut(G)) {
                    for (i, blk) in gs.chunks_exact(210).enumerate() {
                        gd[i * 208..i * 208 + 208].copy_from_slice(&blk[..208]);
                        gd[1664 + 2 * i..1666 + 2 * i].copy_from_slice(&blk[208..]);
                    }
                }
            });
        }
    });
}
/// `moe_gate_up_q6k` on `q6k_split8` experts.
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_q6k_p(
    gate: &DeviceBuffer<u8>,
    up: &DeviceBuffer<u8>,
    ids: &DeviceBuffer<i32>,
    x: &DeviceBuffer<f32>,
    a: &mut DeviceBuffer<f32>,
    ff: usize,
    dim: usize,
    k: usize,
) -> Result<()> {
    assert!(x.len() >= dim && a.len() >= k * ff && ids.len() >= k);
    ck(unsafe {
        sys::wm_moe_gate_up_q6k_p(gate.ptr, up.ptr, ids.as_ptr(), x.as_ptr(), a.as_mut_ptr(), ff as c_int, dim as c_int, k as c_int, cur_stream())
    })
}
/// `moe_route` + `moe_gate_up_q6k_p` in one launch (E044, bit-identical routing). Writes ids / w for `moe_down_q6k_p`.
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_route_q6k_p(
    gate: &DeviceBuffer<u8>,
    up: &DeviceBuffer<u8>,
    logits: &DeviceBuffer<f32>,
    n_exp: usize,
    k: usize,
    ids: &mut DeviceBuffer<i32>,
    w: &mut DeviceBuffer<f32>,
    x: &DeviceBuffer<f32>,
    a: &mut DeviceBuffer<f32>,
    ff: usize,
    dim: usize,
) -> Result<()> {
    assert!(logits.len() >= n_exp && ids.len() >= k && w.len() >= k && x.len() >= dim && a.len() >= k * ff);
    ck(unsafe {
        sys::wm_moe_gate_up_route_q6k_p(
            gate.ptr,
            up.ptr,
            logits.as_ptr(),
            n_exp as c_int,
            k as c_int,
            ids.as_mut_ptr(),
            w.as_mut_ptr(),
            x.as_ptr(),
            a.as_mut_ptr(),
            ff as c_int,
            dim as c_int,
            cur_stream(),
        )
    })
}
/// E050: reduce x[..n] to [max value, lowest index of the max (i32 bits), isnan(x[0])] in `out` (3 floats).
pub fn argmax_shard(x: &DeviceBuffer<f32>, n: usize, out: &mut DeviceBuffer<f32>) -> Result<()> {
    assert!(x.len() >= n && n > 0 && out.len() >= 3);
    ck(unsafe { sys::wm_argmax_shard(x.as_ptr(), n as c_int, out.as_mut_ptr(), cur_stream()) })
}
/// G2: per row r < rows of x (stride n): the k <= 128 largest (value, index) pairs, value descending, ties by lower
/// index, into val / idx [rows][k] (k = min(k, n) valid); flag[r] = 1 when the row holds a NaN (the lists are then
/// meaningless). `ws`: scratch of `topk_ws_len(rows)` ints.
#[allow(clippy::too_many_arguments)]
pub fn topk_rows(x: &DeviceBuffer<f32>, n: usize, k: usize, rows: usize, val: &mut DeviceBuffer<f32>, idx: &mut DeviceBuffer<i32>, flag: &mut DeviceBuffer<i32>, ws: &mut DeviceBuffer<i32>) -> Result<()> {
    assert!((1..=128).contains(&k) && rows >= 1 && n > 0 && x.len() >= rows * n && val.len() >= rows * k && idx.len() >= rows * k && flag.len() >= rows && ws.len() >= topk_ws_len(rows));
    ck(unsafe { sys::wm_topk_rows(x.as_ptr(), n as c_int, k as c_int, rows as c_int, val.as_mut_ptr(), idx.as_mut_ptr(), flag.as_mut_ptr(), ws.as_mut_ptr(), cur_stream()) })
}
/// G2: scratch ints `topk_rows` needs for `rows` rows.
pub fn topk_ws_len(rows: usize) -> usize {
    unsafe { sys::wm_topk_ws_ints(rows as c_int) as usize }
}
/// G2: merge per-shard `topk_rows` lists (each sorted; global index = offset + idx) into the k best of the union:
/// value descending, ties by lower global index (exact top-k of the concatenation when every list holds its shard's
/// min(k, len) best).
pub fn topk_merge(shards: &[(&[f32], &[i32], usize)], k: usize) -> Vec<(f32, u32)> {
    let mut all: Vec<(f32, u32)> = shards.iter().flat_map(|(v, i, off)| v.iter().zip(i.iter()).map(move |(&v, &i)| (v, (off + i as usize) as u32))).collect();
    all.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
    all.truncate(k);
    all
}
/// Combine `argmax_shard` results of consecutive shards (offsets ascending) into the index `wm_core::oracle::argmax`
/// returns for the concatenation: NaN at element 0 -> 0; otherwise the first maximum, NaNs skipped.
pub fn argmax_combine(shards: &[([f32; 3], usize)]) -> usize {
    if shards.first().is_some_and(|(r, _)| r[2] != 0.0) {
        return 0;
    }
    let mut best: Option<(f32, usize)> = None;
    for (r, off) in shards {
        let i = r[1].to_bits() as i32;
        if i == i32::MAX {
            continue; // shard without a non-NaN element
        }
        if best.is_none_or(|(bv, _)| r[0] > bv) {
            best = Some((r[0], off + i as usize));
        }
    }
    best.map_or(0, |b| b.1)
}
/// E059: `moe_gate_up_q6k_p` for t token rows (ids [t][k], x [t][dim], a [t][k][ff]); each expert's weights are
/// read once for all rows that selected it; bit-identical per (row, slot).
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_q6k_pt(gate: &DeviceBuffer<u8>, up: &DeviceBuffer<u8>, ids: &DeviceBuffer<i32>, x: &DeviceBuffer<f32>, a: &mut DeviceBuffer<f32>, ff: usize, dim: usize, k: usize, t: usize) -> Result<()> {
    assert!(ids.len() >= t * k && x.len() >= t * dim && a.len() >= t * k * ff);
    ck(unsafe { sys::wm_moe_gate_up_q6k_pt(gate.ptr, up.ptr, ids.as_ptr(), x.as_ptr(), a.as_mut_ptr(), ff as c_int, dim as c_int, k as c_int, t as c_int, cur_stream()) })
}
/// E059: `moe_down_q6k_p` for t token rows (y [t][dim]); bit-identical per row.
#[allow(clippy::too_many_arguments)]
pub fn moe_down_q6k_pt(down: &DeviceBuffer<u8>, ids: &DeviceBuffer<i32>, w: &DeviceBuffer<f32>, a: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, ff: usize, dim: usize, k: usize, t: usize) -> Result<()> {
    assert!(ids.len() >= t * k && w.len() >= t * k && a.len() >= t * k * ff && y.len() >= t * dim);
    ck(unsafe { sys::wm_moe_down_q6k_pt(down.ptr, ids.as_ptr(), w.as_ptr(), a.as_ptr(), y.as_mut_ptr(), ff as c_int, dim as c_int, k as c_int, t as c_int, cur_stream()) })
}
/// AQ1: a [t][k][ff] = silu(gate_e x_t) * (up_e x_t), e = ids[t * k + j]; `ex`: Q8_0 experts of `blob` bytes each (gate, up, down; one card's half).
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_q8(ex: &DeviceBuffer<u8>, blob: usize, ids: &DeviceBuffer<i32>, x: &DeviceBuffer<f32>, a: &mut DeviceBuffer<f32>, ff: usize, dim: usize, k: usize, t: usize) -> Result<()> {
    assert!(ids.len() >= t * k && x.len() >= t * dim && a.len() >= t * k * ff && blob == 3 * ff * dim / 32 * 34 && ex.len() % blob == 0);
    ck(unsafe { sys::wm_moe_gate_up_q8(ex.ptr, blob, ids.as_ptr(), x.as_ptr(), a.as_mut_ptr(), ff as c_int, dim as c_int, k as c_int, t as c_int, cur_stream()) })
}
/// AQ1: y [t][dim] = sum_j w[t][j] down_e a[t][j]; k = 8.
#[allow(clippy::too_many_arguments)]
pub fn moe_down_q8(ex: &DeviceBuffer<u8>, blob: usize, ids: &DeviceBuffer<i32>, w: &DeviceBuffer<f32>, a: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, ff: usize, dim: usize, k: usize, t: usize) -> Result<()> {
    assert!(ids.len() >= t * k && w.len() >= t * k && a.len() >= t * k * ff && y.len() >= t * dim && blob == 3 * ff * dim / 32 * 34 && ex.len() % blob == 0);
    ck(unsafe { sys::wm_moe_down_q8(ex.ptr, blob, ids.as_ptr(), w.as_ptr(), a.as_ptr(), y.as_mut_ptr(), ff as c_int, dim as c_int, k as c_int, t as c_int, cur_stream()) })
}
/// AQ5: `n_exp` Q8_0 experts as the windows' and the prompt's kernels read them: per expert the codes of gate, up and down, then their fp16 scales, those of blocks a quarter row
/// apart together (q8_layout.cuh). Rows of gate and up have `dim` codes, those of down `ff`.
pub fn q8_experts(parts: [&[u8]; 3], n_exp: usize, dim: usize, ff: usize) -> (Vec<u8>, usize) {
    let blob = parts.iter().map(|p| p.len() / n_exp).sum::<usize>();
    let codes = blob / 34 * 32;
    let mut all = vec![0u8; blob * n_exp];
    let per = n_exp.div_ceil(12);
    std::thread::scope(|sc| {
        for (i, out) in all.chunks_mut(per * blob).enumerate() {
            sc.spawn(move || {
                for (j, o) in out.chunks_exact_mut(blob).enumerate() {
                    let (q, d) = o.split_at_mut(codes);
                    let mut at = 0;
                    for (p, k) in parts.iter().zip([dim, dim, ff]) {
                        let (n, s) = (p.len() / n_exp, k / 32); // s: blocks of a row
                        for row in p[(i * per + j) * n..][..n].chunks_exact(s * 34) {
                            for (x, b) in row.chunks_exact(34).enumerate() {
                                q[32 * (at + x)..][..32].copy_from_slice(&b[2..]);
                                d[2 * (at + x % (s / 4) * 4 + x / (s / 4))..][..2].copy_from_slice(&b[..2]);
                            }
                            at += s;
                        }
                    }
                }
            });
        }
    });
    (all, blob)
}
/// AQ5: `moe_gate_up_q8` (k = 8) and the shared expert's down rows o = sd . sa in one launch, as `moe_gate_up_sh_q6k_pt`; Ok(false): does not apply.
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_sh_q8(ex: &DeviceBuffer<u8>, blob: usize, ids: &DeviceBuffer<i32>, x: &DeviceBuffer<f32>, a: &mut DeviceBuffer<f32>, ff: usize, dim: usize, t: usize, sd: &Q8Planes, sa: &DeviceBuffer<f32>, o: &mut DeviceBuffer<f32>) -> Result<bool> {
    assert!(ids.len() >= t * 8 && x.len() >= t * dim && a.len() >= t * 8 * ff && blob == 3 * ff * dim / 32 * 34 && ex.len() % blob == 0);
    assert!(sd.0.len() == dim * 8 * 34 && sa.len() >= t * 256 && o.len() >= t * dim);
    match unsafe { sys::wm_moe_gate_up_sh_q8(ex.ptr, blob, ids.as_ptr(), x.as_ptr(), a.as_mut_ptr(), ff as c_int, dim as c_int, t as c_int, sd.0.as_ptr(), sa.as_ptr(), o.as_mut_ptr(), cur_stream()) } {
        100 => Ok(false),
        r => ck(r).map(|_| true),
    }
}
/// AQ5: `moe_down_q8` and `gated_add_rows_put(y, o, lg, ..)` in one launch; Ok(false): does not apply.
#[allow(clippy::too_many_arguments)]
pub fn moe_down_add_q8(
    ex: &DeviceBuffer<u8>, blob: usize, ids: &DeviceBuffer<i32>, w: &DeviceBuffer<f32>, a: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, ff: usize, dim: usize, t: usize, o: &DeviceBuffer<f32>,
    lg: &DeviceBuffer<f32>, rr: usize, ne: usize, put: *mut f32,
) -> Result<bool> {
    assert!(ids.len() >= t * 8 && w.len() >= t * 8 && a.len() >= t * 8 * ff && y.len() >= t * dim && blob == 3 * ff * dim / 32 * 34 && ex.len() % blob == 0);
    assert!(o.len() >= t * dim && lg.len() >= t * rr && ne < rr);
    match unsafe {
        sys::wm_moe_down_add_q8(ex.ptr, blob, ids.as_ptr(), w.as_ptr(), a.as_ptr(), y.as_mut_ptr(), ff as c_int, dim as c_int, t as c_int, o.as_ptr(), lg.as_ptr(), rr as c_int, ne as c_int, put, cur_stream())
    } {
        100 => Ok(false),
        r => ck(r).map(|_| true),
    }
}
/// T113: the experts' down kernel of a window also adds the gated shared expert and fills the exchange slot (`WM_MOE_JOIN=0` reverts).
pub fn moe_join() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| turing("WM_MOE_JOIN"))
}
/// T113: `moe_down_q6k_pt` and `gated_add_rows_put(y, o, lg, ..)` in one launch; bit-identical.
#[allow(clippy::too_many_arguments)]
pub fn moe_down_add_q6k_pt(
    down: &DeviceBuffer<u8>, ids: &DeviceBuffer<i32>, w: &DeviceBuffer<f32>, a: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, ff: usize, dim: usize, k: usize, t: usize, o: &DeviceBuffer<f32>,
    lg: &DeviceBuffer<f32>, rr: usize, ne: usize, put: *mut f32,
) -> Result<()> {
    assert!(ids.len() >= t * k && w.len() >= t * k && a.len() >= t * k * ff && y.len() >= t * dim && o.len() >= t * dim && lg.len() >= t * rr && ne < rr);
    ck(unsafe {
        sys::wm_moe_down_add_q6k_pt(
            down.ptr, ids.as_ptr(), w.as_ptr(), a.as_ptr(), y.as_mut_ptr(), ff as c_int, dim as c_int, k as c_int, t as c_int, o.as_ptr(), lg.as_ptr(), rr as c_int, ne as c_int, put, cur_stream(),
        )
    })
}
/// T124: the first launch of a window's expert block without a graph branch: router logits [t][257] (`wr`: the merged f32 router), the shared expert's
/// activations sa [t][256] and the routing (ids, w [t][8]); bit-identical to the separate launches. `cnt`: one i32, 0 between launches.
/// Ok(false): not for this device or size (`WM_MOE_CHAIN=0` reverts); nothing was launched.
#[allow(clippy::too_many_arguments)]
pub fn moe_head_win(
    wr: &DeviceBuffer<f32>, gate: &Q8Planes, up: &Q8Planes, x: &DeviceBuffer<f32>, lg: &mut DeviceBuffer<f32>, sa: &mut DeviceBuffer<f32>, ids: &mut DeviceBuffer<i32>, w: &mut DeviceBuffer<f32>,
    cnt: &mut DeviceBuffer<i32>, dim: usize, t: usize,
) -> Result<bool> {
    let planes = 256 * (dim / 32) * 34;
    assert!(wr.len() >= 257 * dim && gate.0.len() == planes && up.0.len() == planes && x.len() >= t * dim && lg.len() >= t * 257 && sa.len() >= t * 256 && ids.len() >= t * 8 && w.len() >= t * 8 && cnt.len() == 1);
    match unsafe {
        sys::wm_moe_head_win(
            wr.as_ptr(), gate.0.as_ptr(), up.0.as_ptr(), x.as_ptr(), lg.as_mut_ptr(), sa.as_mut_ptr(), ids.as_mut_ptr(), w.as_mut_ptr(), cnt.as_mut_ptr(), dim as c_int, t as c_int, cur_stream(),
        )
    } {
        100 => Ok(false),
        r => ck(r).map(|_| true),
    }
}
/// T124: `moe_gate_up_q6k_pt` with the shared expert's down rows, o [t][dim] = sd . sa, on the SMs that whole rows leave free; bit-identical.
/// Ok(false): no SMs to spare at this size; nothing was launched.
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_sh_q6k_pt(
    gate: &DeviceBuffer<u8>, up: &DeviceBuffer<u8>, ids: &DeviceBuffer<i32>, x: &DeviceBuffer<f32>, a: &mut DeviceBuffer<f32>, ff: usize, dim: usize, t: usize, sd: &Q8Planes, sa: &DeviceBuffer<f32>,
    o: &mut DeviceBuffer<f32>,
) -> Result<bool> {
    assert!(ids.len() >= t * 8 && x.len() >= t * dim && a.len() >= t * 8 * ff && sd.0.len() == dim * 8 * 34 && sa.len() >= t * 256 && o.len() >= t * dim);
    match unsafe {
        sys::wm_moe_gate_up_sh_q6k_pt(
            gate.ptr, up.ptr, ids.as_ptr(), x.as_ptr(), a.as_mut_ptr(), ff as c_int, dim as c_int, t as c_int, sd.0.as_ptr(), sa.as_ptr(), o.as_mut_ptr(), cur_stream(),
        )
    } {
        100 => Ok(false),
        r => ck(r).map(|_| true),
    }
}
/// T046: counters of the fused window expert block on the current device (call outside graph capture).
pub fn moe_fused_init() -> Result<()> {
    ck(unsafe { sys::wm_moe_fused_init() })
}
/// T046: `moe_route_rows` + `moe_gate_up_q6k_pt` + `moe_down_q6k_pt` in one persistent launch; bit-identical. `grid_cap`
/// limits the grid (0: all CTAs the card holds at once).
#[allow(clippy::too_many_arguments)]
pub fn moe_fused_q6k_pt(
    gate: &DeviceBuffer<u8>, up: &DeviceBuffer<u8>, down: &DeviceBuffer<u8>, logits: &DeviceBuffer<f32>, rr: usize, n_exp: usize, k: usize,
    ids: &mut DeviceBuffer<i32>, w: &mut DeviceBuffer<f32>, x: &DeviceBuffer<f32>, a: &mut DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, ff: usize,
    dim: usize, t: usize, grid_cap: usize,
) -> Result<()> {
    assert!(logits.len() >= t * rr && ids.len() >= t * 8 && w.len() >= t * 8 && x.len() >= t * dim && a.len() >= t * k * ff && y.len() >= t * dim);
    ck(unsafe {
        sys::wm_moe_fused_q6k_pt(
            gate.ptr, up.ptr, down.ptr, logits.as_ptr(), rr as c_int, n_exp as c_int, k as c_int, ids.as_mut_ptr(), w.as_mut_ptr(), x.as_ptr(),
            a.as_mut_ptr(), y.as_mut_ptr(), ff as c_int, dim as c_int, t as c_int, grid_cap as c_int, cur_stream(),
        )
    })
}
/// E062 test hook: f32 matvec kernel variant v (0 original, 1 / 2 register-batched k = 2048 with 4 / 2 rows per CTA).
pub fn f32_matvec_v(w: &DeviceBuffer<f32>, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, rows: usize, k: usize, v: i32) -> Result<()> {
    assert!(w.len() >= rows * k && x.len() >= k && y.len() >= rows);
    ck(unsafe { sys::wm_f32_matvec_v(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), rows as c_int, k as c_int, v, cur_stream()) })
}
/// E059: f32 matvec over t rows (x [t][k], y [t][rows]); per row bit-identical to `f32_matvec`.
pub fn f32_matvec_t(w: &DeviceBuffer<f32>, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, rows: usize, k: usize, t: usize) -> Result<()> {
    assert!(w.len() >= rows * k && x.len() >= t * k && y.len() >= t * rows && (1..=8).contains(&t));
    ck(unsafe { sys::wm_f32_matvec_t(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), rows as c_int, k as c_int, t as c_int, cur_stream()) })
}
/// y += sigmoid(gl[off]) * x (the shared-expert gate logit stored inside another vector, e.g. the router output).
pub fn gated_add_at(y: &mut DeviceBuffer<f32>, x: &DeviceBuffer<f32>, gl: &DeviceBuffer<f32>, off: usize, n: usize) -> Result<()> {
    assert!(y.len() >= n && x.len() >= n && gl.len() > off);
    ck(unsafe { sys::wm_gated_add_at(y.as_mut_ptr(), x.as_ptr(), gl.as_ptr().add(off), n as c_int, cur_stream()) })
}
/// `moe_down_q6k` on `q6k_split8` experts.
#[allow(clippy::too_many_arguments)]
pub fn moe_down_q6k_p(
    down: &DeviceBuffer<u8>,
    ids: &DeviceBuffer<i32>,
    w: &DeviceBuffer<f32>,
    a: &DeviceBuffer<f32>,
    y: &mut DeviceBuffer<f32>,
    ff: usize,
    dim: usize,
    k: usize,
) -> Result<()> {
    assert!(y.len() >= dim && a.len() >= k * ff && ids.len() >= k && w.len() >= k);
    ck(unsafe {
        sys::wm_moe_down_q6k_p(down.ptr, ids.as_ptr(), w.as_ptr(), a.as_ptr(), y.as_mut_ptr(), ff as c_int, dim as c_int, k as c_int, cur_stream())
    })
}

// ---- small ops (kernels/elementwise.cu); all on the default stream
/// V11: `f32_matvec` / `f32_matvec_t` / `sgemm_f32` with BF16 weights (widened exactly in the kernels: same results).
pub fn bf16_matvec(w: &DeviceBuffer<u16>, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, rows: usize, k: usize) -> Result<()> {
    assert!(w.len() >= rows * k && x.len() >= k && y.len() >= rows);
    ck(unsafe { sys_bf::wm_bf16_matvec(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), rows as c_int, k as c_int, cur_stream()) })
}
pub fn bf16_matvec_t(w: &DeviceBuffer<u16>, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, rows: usize, k: usize, t: usize) -> Result<()> {
    assert!(w.len() >= rows * k && x.len() >= t * k && y.len() >= t * rows && (1..=8).contains(&t));
    ck(unsafe { sys_bf::wm_bf16_matvec_t(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), rows as c_int, k as c_int, t as c_int, cur_stream()) })
}
pub fn sgemm_bf16(w: &DeviceBuffer<u16>, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, rows: usize, k: usize, t: usize) -> Result<()> {
    assert!(w.len() >= rows * k && x.len() >= t * k && y.len() >= t * rows && k % 4 == 0);
    ck(unsafe { sys_bf::wm_sgemm_bf16(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), rows as c_int, k as c_int, t as c_int, cur_stream()) })
}
mod sys_bf {
    use std::os::raw::{c_int, c_void};
    extern "C" {
        pub fn wm_bf16_matvec(w: *const u16, x: *const f32, y: *mut f32, rows: c_int, k: c_int, s: *mut c_void) -> c_int;
        pub fn wm_bf16_matvec_t(w: *const u16, x: *const f32, y: *mut f32, rows: c_int, k: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn wm_sgemm_bf16(w: *const u16, x: *const f32, y: *mut f32, rows: c_int, k: c_int, t: c_int, s: *mut c_void) -> c_int;
    }
}
pub fn f32_matvec(w: &DeviceBuffer<f32>, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, rows: usize, k: usize) -> Result<()> {
    assert!(w.len() >= rows * k && x.len() >= k && y.len() >= rows);
    ck(unsafe { sys::wm_f32_matvec(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), rows as c_int, k as c_int, cur_stream()) })
}
/// h [4][2048] += o [2048] * inj [4]
pub fn hc_inject(h: &mut DeviceBuffer<f32>, o: &DeviceBuffer<f32>, inj: &DeviceBuffer<f32>) -> Result<()> {
    assert!(h.len() >= 8192 && o.len() >= 2048 && inj.len() >= 4);
    ck(unsafe { sys::wm_hc_inject(h.as_mut_ptr(), o.as_ptr(), inj.as_ptr(), cur_stream()) })
}
pub fn swiglu(g: &DeviceBuffer<f32>, u: &DeviceBuffer<f32>, a: &mut DeviceBuffer<f32>, n: usize) -> Result<()> {
    assert!(g.len() >= n && u.len() >= n && a.len() >= n);
    ck(unsafe { sys::wm_swiglu(g.as_ptr(), u.as_ptr(), a.as_mut_ptr(), n as c_int, cur_stream()) })
}
pub fn axpy(y: &mut DeviceBuffer<f32>, x: &DeviceBuffer<f32>, w: f32, n: usize) -> Result<()> {
    assert!(y.len() >= n && x.len() >= n);
    ck(unsafe { sys::wm_axpy(y.as_mut_ptr(), x.as_ptr(), w, n as c_int, cur_stream()) })
}
/// y += sigmoid(gl[0]) * x
pub fn gated_add(y: &mut DeviceBuffer<f32>, x: &DeviceBuffer<f32>, gl: &DeviceBuffer<f32>, n: usize) -> Result<()> {
    assert!(y.len() >= n && x.len() >= n && !gl.is_empty());
    ck(unsafe { sys::wm_gated_add(y.as_mut_ptr(), x.as_ptr(), gl.as_ptr(), n as c_int, cur_stream()) })
}
pub fn stream_mean(h: &DeviceBuffer<f32>, out: &mut DeviceBuffer<f32>) -> Result<()> {
    assert!(h.len() >= 8192 && out.len() >= 2048);
    ck(unsafe { sys::wm_stream_mean(h.as_ptr(), out.as_mut_ptr(), cur_stream()) })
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

// ---- E078: GPU MTP drafter (kernels/mtp.cu)
/// dst[..n] = src[..n] on the current stream.
pub fn copy_f32(dst: &mut DeviceBuffer<f32>, src: &DeviceBuffer<f32>, n: usize) -> Result<()> {
    assert!(dst.len() >= n && src.len() >= n);
    ck(unsafe { sys::wm_copy_f32(dst.as_mut_ptr(), src.as_ptr(), n as c_int, cur_stream()) })
}
/// T108: dst[..n] = src[..n] by a kernel of the current card, bits kept; `dst` may lie in the other card's memory once `peer_link` said yes.
pub fn put<T: Copy>(dst: &mut DeviceBuffer<T>, src: &DeviceBuffer<T>, n: usize) -> Result<()> {
    let b = n * std::mem::size_of::<T>();
    assert!(dst.len() >= n && src.len() >= n && b % 4 == 0);
    ck(unsafe { sys::wm_copy_f32(dst.as_mut_ptr().cast(), src.as_ptr().cast(), (b / 4) as c_int, cur_stream()) })
}
/// One range of `put3`: dst[..n] = src[..n], whole 32-bit words.
pub struct Put(*mut c_void, *const c_void, usize);
impl Put {
    pub fn new<T: Copy>(dst: &mut DeviceBuffer<T>, src: &DeviceBuffer<T>, n: usize) -> Put {
        let b = n * std::mem::size_of::<T>();
        assert!(dst.len() >= n && src.len() >= n && b % 4 == 0);
        Put(dst.as_mut_ptr().cast(), src.as_ptr().cast(), b / 4)
    }
    pub fn none() -> Put {
        Put(std::ptr::null_mut(), std::ptr::null(), 0)
    }
}
/// T125: up to three `put`s in one launch.
pub fn put3(p: [Put; 3]) -> Result<()> {
    let [a, b, c] = p;
    ck(unsafe { sys::wm_copy3(a.0, a.1, a.2 as c_int, b.0, b.1, b.2 as c_int, c.0, c.1, c.2 as c_int, cur_stream()) })
}
/// T125: `argmax_shard` + `mtp_top_sum` (out [4]) and `topk_rows` for one row in three launches that write straight to pinned host memory, same bits.
/// `ws` (`topk_ws_len(1)` ints) starts as zeros and belongs to this call alone; `flag[0]` is set once a NaN was seen.
#[allow(clippy::too_many_arguments)]
pub fn topk_sum(x: &DeviceBuffer<f32>, n: usize, k: usize, val: &PinnedHost<f32>, idx: &PinnedHost<i32>, flag: &mut DeviceBuffer<i32>, ws: &mut DeviceBuffer<i32>, out: &PinnedHost<f32>) -> Result<()> {
    assert!((1..=128).contains(&k) && k <= n && x.len() >= n && val.len >= k && idx.len >= k && !flag.is_empty() && ws.len() >= topk_ws_len(1) && out.len >= 4);
    ck(unsafe { sys::wm_topk_sum(x.as_ptr(), n as c_int, k as c_int, val.ptr.cast(), idx.ptr.cast(), flag.as_mut_ptr(), ws.as_mut_ptr(), out.ptr.cast(), cur_stream()) })
}
/// Per row of n values: y = x * rsqrt(mean(x^2) + eps) * w.
pub fn mtp_rms_norm(x: &DeviceBuffer<f32>, w: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, n: usize, rows: usize, eps: f32) -> Result<()> {
    assert!(x.len() >= rows * n && w.len() >= n && y.len() >= rows * n && rows >= 1);
    ck(unsafe { sys::wm_mtp_rms_norm(x.as_ptr(), w.as_ptr(), y.as_mut_ptr(), n as c_int, rows as c_int, eps, cur_stream()) })
}
/// Per row: r [4][2048] = h2 [4][2048] + e [2048].
pub fn mtp_bcast_add(r: &mut DeviceBuffer<f32>, h2: &DeviceBuffer<f32>, e: &DeviceBuffer<f32>, rows: usize) -> Result<()> {
    assert!(r.len() >= rows * 8192 && h2.len() >= rows * 8192 && e.len() >= rows * 2048 && rows >= 1);
    ck(unsafe { sys::wm_mtp_bcast_add(r.as_mut_ptr(), h2.as_ptr(), e.as_ptr(), rows as c_int, cur_stream()) })
}
/// Per token row r: a [r][k][ff] = silu(gate_e x_r) * up_e x_r for e = ids[r * 8 + j]; experts: native Q8_0 blobs of
/// `blob` bytes (gate, up, down).
#[allow(clippy::too_many_arguments)]
pub fn mtp_gate_up_q8(ex: &DeviceBuffer<u8>, blob: usize, ids: &DeviceBuffer<i32>, xq: &DeviceBuffer<i8>, xd: &DeviceBuffer<f32>, a: &mut DeviceBuffer<f32>, ff: usize, k: usize, rows: usize) -> Result<()> {
    assert!(k <= 8 && rows >= 1 && ids.len() >= (rows - 1) * 8 + k && xq.len() >= rows * 2048 && xd.len() >= rows * 64 && a.len() >= rows * k * ff && ex.len() % blob == 0);
    ck(unsafe { sys::wm_mtp_gate_up_q8(ex.as_ptr() as *const c_void, blob, ids.as_ptr(), xq.as_ptr(), xd.as_ptr(), a.as_mut_ptr(), ff as c_int, k as c_int, rows as c_int, cur_stream()) })
}
/// Per token row r: y [r][2048] = sum_j w[r * 8 + j] * down_{ids[r * 8 + j]} a[r][j].
#[allow(clippy::too_many_arguments)]
pub fn mtp_down_q8(ex: &DeviceBuffer<u8>, blob: usize, ids: &DeviceBuffer<i32>, w: &DeviceBuffer<f32>, a: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, ff: usize, k: usize, rows: usize) -> Result<()> {
    assert!(k <= 8 && rows >= 1 && ids.len() >= (rows - 1) * 8 + k && w.len() >= (rows - 1) * 8 + k && a.len() >= rows * k * ff && y.len() >= rows * 2048);
    ck(unsafe { sys::wm_mtp_down_q8(ex.as_ptr() as *const c_void, blob, ids.as_ptr(), w.as_ptr(), a.as_ptr(), y.as_mut_ptr(), ff as c_int, k as c_int, rows as c_int, cur_stream()) })
}
/// E080: out[3] = the softmax probability of the maximum out[0] (after `argmax_shard` into the same `out`).
pub fn mtp_top_prob(x: &DeviceBuffer<f32>, n: usize, out: &mut DeviceBuffer<f32>) -> Result<()> {
    assert!(x.len() >= n && out.len() >= 4);
    ck(unsafe { sys::wm_mtp_top_prob(x.as_ptr(), n as c_int, out.as_mut_ptr(), cur_stream()) })
}
/// RC2-G13: out[3] = sum_i exp(x_i - out[0]) over this vocabulary part (out[0]: its max, from `argmax_shard`).
pub fn mtp_top_sum(x: &DeviceBuffer<f32>, n: usize, out: &mut DeviceBuffer<f32>) -> Result<()> {
    assert!(x.len() >= n && out.len() >= 4);
    ck(unsafe { sys::wm_mtp_top_sum(x.as_ptr(), n as c_int, out.as_mut_ptr(), cur_stream()) })
}
/// E084: h [rows][4][2048] = e [rows][2048] copied into every hyper-connection stream.
pub fn expand_streams(h: &mut DeviceBuffer<f32>, e: &DeviceBuffer<f32>, rows: usize) -> Result<()> {
    assert!(rows >= 1 && h.len() >= rows * 8192 && e.len() >= rows * 2048);
    ck(unsafe { sys::wm_expand_streams(h.as_mut_ptr(), e.as_ptr(), rows as c_int, cur_stream()) })
}

// ---- A4 chunked prefill (kernels/prefill.cu, moe_q6k.cu)
mod sys_pf {
    use std::os::raw::{c_int, c_void};
    extern "C" {
        pub fn wm_ps_set(dual: c_int, upc: c_int, roll: c_int, dp2: c_int);
        pub fn wm_ps_count(i: c_int) -> std::os::raw::c_ulonglong;
        pub fn wm_gr_gl_needed() -> c_int;
        pub fn wm_mmq_q8p(w: *const u8, xq: *const i8, xd: *const f32, y: *mut f32, rows: c_int, k: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn wm_test_mmq_x2f(mode: c_int, w: *const u8, u: *const u8, q1: *const i8, q2: *const i8, xd: *const f32, y: *mut f32, rows: c_int, k: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn wm_mmq_q8p_swiglu(g: *const u8, u: *const u8, xq: *const i8, xd: *const f32, a: *mut f32, rows: c_int, k: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn wm_moe_route_rows(logits: *const f32, rr: c_int, n_exp: c_int, k: c_int, ids: *mut i32, w: *mut f32, t: c_int, s: *mut c_void) -> c_int;
        pub fn wm_moe_sort3(ids: *const i32, t: c_int, offs: *mut i32, perm: *mut i32, scratch: *mut i32, s: *mut c_void) -> c_int;
        pub fn wm_moe_sort(ids: *const i32, t: c_int, offs: *mut i32, perm: *mut i32, s: *mut c_void) -> c_int;
        pub fn wm_moe_gate_up_g(g: *const c_void, u: *const c_void, offs: *const i32, perm: *const i32, x: *const f32, a: *mut f32, ff: c_int, dim: c_int, max_pairs: c_int, s: *mut c_void) -> c_int;
        pub fn wm_moe_down_g(d: *const c_void, offs: *const i32, perm: *const i32, a: *const f32, yp: *mut f32, ff: c_int, dim: c_int, max_pairs: c_int, s: *mut c_void) -> c_int;
        pub fn wm_moe_combine(yp: *const f32, w: *const f32, y: *mut f32, t: c_int, dim: c_int, k: c_int, s: *mut c_void) -> c_int;
        pub fn wm_sgemm_f32(w: *const f32, x: *const f32, y: *mut f32, rows: c_int, k: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn wm_hc_inject_rows(h: *mut f32, o: *const f32, inj: *const f32, t: c_int, s: *mut c_void) -> c_int;
        pub fn wm_gated_add_rows(y: *mut f32, x: *const f32, lg: *const f32, rr: c_int, ne: c_int, t: c_int, put: *mut f32, s: *mut c_void) -> c_int;
    }
}

/// PS-1..5 switches in-process, for tests and benches: `WM_MMQ_DUAL`, `WM_GR_UPC` (0 off, at most 4 / 6 / 8 tokens per thread,
/// 104 / 106 / 108 exactly so many), `WM_ROLL`, `WM_MOE_DP2` (0 / 1); -1 = from the environment.
pub fn ps_set(dual: i32, upc: i32, roll: i32, dp2: i32) {
    unsafe { sys_pf::wm_ps_set(dual, upc, roll, dp2) }
}
/// Launches so far of the PS kernels: dual GEMM / SwiGLU, fused GatedResidual up, rolled loops, DP2A experts.
pub fn ps_count() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| unsafe { sys_pf::wm_ps_count(i) } as u64)
}
/// PS-1: whether `gr_chunk` uses `GrChunk::gl` (not when the up projection writes x itself).
pub fn gr_gl_needed() -> bool {
    unsafe { sys_pf::wm_gr_gl_needed() != 0 }
}

/// PP-11 test hook: the fixed-scale two-plane GEMM in an explicit mode (0 one DP4A chain, 1 two chains, 3 DP2A on
/// q16 packed at staging) on raw planes `q1` / `q2` [t][k] with `xd` = d1 [t][k / 32]; SwiGLU when `u` is given.
/// `w` / `u` in the planes layout. For kernel tests only (bypasses WM_ACT and the dispatch switches).
#[allow(clippy::too_many_arguments)]
pub fn test_mmq_x2f(mode: i32, w: &DeviceBuffer<u8>, u: Option<&DeviceBuffer<u8>>, q1: &DeviceBuffer<i8>, q2: &DeviceBuffer<i8>, xd: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, rows: usize, k: usize, t: usize) -> Result<()> {
    assert!(w.len() >= rows * k / 32 * 34 && q1.len() >= t * k && q2.len() >= t * k && xd.len() >= t * k / 32 && y.len() >= t * rows);
    ck(unsafe {
        sys_pf::wm_test_mmq_x2f(mode as c_int, w.as_ptr(), u.map_or(std::ptr::null(), |u| u.as_ptr()), q1.as_ptr(), q2.as_ptr(), xd.as_ptr(), y.as_mut_ptr(), rows as c_int, k as c_int, t as c_int, cur_stream())
    })
}

impl Q8Planes {
    /// A4: y [t][rows] = W x_t for a chunk of t rows (DP4A GEMM; same quantised operands as `matvec_t`).
    pub fn gemm(&self, xq: &DeviceBuffer<i8>, xd: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, rows: usize, k: usize, t: usize) -> Result<()> {
        assert!(k % 64 == 0 && self.0.len() == rows * (k / 32) * 34);
        assert!(xq.len() >= t * k && xd.len() >= t * k / 32 && y.len() >= t * rows);
        ck(unsafe { sys_pf::wm_mmq_q8p(self.0.as_ptr(), xq.as_ptr(), xd.as_ptr(), y.as_mut_ptr(), rows as c_int, k as c_int, t as c_int, cur_stream()) })
    }
    /// A4: a [t][rows] = silu(gate x_t) * (up x_t).
    pub fn gemm_swiglu(&self, up: &Q8Planes, xq: &DeviceBuffer<i8>, xd: &DeviceBuffer<f32>, a: &mut DeviceBuffer<f32>, rows: usize, k: usize, t: usize) -> Result<()> {
        assert!(k % 64 == 0 && self.0.len() == rows * (k / 32) * 34 && up.0.len() == self.0.len());
        assert!(xq.len() >= t * k && xd.len() >= t * k / 32 && a.len() >= t * rows);
        ck(unsafe {
            sys_pf::wm_mmq_q8p_swiglu(self.0.as_ptr(), up.0.as_ptr(), xq.as_ptr(), xd.as_ptr(), a.as_mut_ptr(), rows as c_int, k as c_int, t as c_int, cur_stream())
        })
    }
}
/// A4: routing for t rows of router logits [t][rr] (first 256 = experts): ids / w [t][8].
pub fn moe_route_rows(logits: &DeviceBuffer<f32>, rr: usize, n_exp: usize, k: usize, ids: &mut DeviceBuffer<i32>, w: &mut DeviceBuffer<f32>, t: usize) -> Result<()> {
    assert!(logits.len() >= t * rr && ids.len() >= t * 8 && w.len() >= t * 8);
    ck(unsafe { sys_pf::wm_moe_route_rows(logits.as_ptr(), rr as c_int, n_exp as c_int, k as c_int, ids.as_mut_ptr(), w.as_mut_ptr(), t as c_int, cur_stream()) })
}
/// T016: the whole-card sort, default on every card (S2P-1); `WM_MOE_SORT=1` keeps the one-CTA kernel.
pub fn moe_sort3_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WM_MOE_SORT").map_or(true, |v| v != "1"))
}
/// Length of `moe_sort`'s `perm` for up to t rows, its scratch included.
pub fn moe_perm_len(t: usize) -> usize {
    t * 8 + (t * 8).next_multiple_of(256)
}
/// A4: (row, slot) pairs grouped by expert: offs [257], perm [t * 8].
pub fn moe_sort(ids: &DeviceBuffer<i32>, t: usize, offs: &mut DeviceBuffer<i32>, perm: &mut DeviceBuffer<i32>) -> Result<()> {
    assert!(ids.len() >= t * 8 && offs.len() >= 257 && perm.len() >= t * 8);
    // T016: past a few blocks, the whole-card sort with the second half of a `moe_perm_len` buffer as scratch; same output
    if t >= 128 && moe_sort3_on() && perm.len() >= moe_perm_len(t) {
        let p = perm.as_mut_ptr();
        // SAFETY: the scratch starts past the t * 8 outputs and fits (checked above).
        return ck(unsafe { sys_pf::wm_moe_sort3(ids.as_ptr(), t as c_int, offs.as_mut_ptr(), p, p.add(t * 8), cur_stream()) });
    }
    ck(unsafe { sys_pf::wm_moe_sort(ids.as_ptr(), t as c_int, offs.as_mut_ptr(), perm.as_mut_ptr(), cur_stream()) })
}
/// A4: a [t * 8][ff] per pair (grouped by expert).
#[allow(clippy::too_many_arguments)]
pub fn moe_gate_up_g(gate: &DeviceBuffer<u8>, up: &DeviceBuffer<u8>, offs: &DeviceBuffer<i32>, perm: &DeviceBuffer<i32>, x: &DeviceBuffer<f32>, a: &mut DeviceBuffer<f32>, ff: usize, dim: usize, t: usize) -> Result<()> {
    assert!(x.len() >= t * dim && a.len() >= t * 8 * ff);
    if unsafe { sys_dp::wm_moe_dp4a_on() } != 0 {
        return ck(unsafe { sys_dp::wm_moe_gate_up_dp(gate.as_ptr() as _, up.as_ptr() as _, offs.as_ptr(), perm.as_ptr(), x.as_ptr(), a.as_mut_ptr(), ff as c_int, dim as c_int, t as c_int, cur_stream()) });
    }
    ck(unsafe {
        sys_pf::wm_moe_gate_up_g(gate.as_ptr() as _, up.as_ptr() as _, offs.as_ptr(), perm.as_ptr(), x.as_ptr(), a.as_mut_ptr(), ff as c_int, dim as c_int, t as c_int, cur_stream())
    })
}
/// A4: yp [t * 8][dim] per pair, then y [t][dim] = sum over slots of w * yp.
#[allow(clippy::too_many_arguments)]
pub fn moe_down_g(down: &DeviceBuffer<u8>, offs: &DeviceBuffer<i32>, perm: &DeviceBuffer<i32>, w: &DeviceBuffer<f32>, a: &DeviceBuffer<f32>, yp: &mut DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, ff: usize, dim: usize, k: usize, t: usize) -> Result<()> {
    assert!(a.len() >= t * 8 * ff && yp.len() >= t * 8 * dim && y.len() >= t * dim && w.len() >= t * 8);
    if unsafe { sys_dp::wm_moe_dp4a_on() } != 0 {
        ck(unsafe { sys_dp::wm_moe_down_dp(down.as_ptr() as _, offs.as_ptr(), perm.as_ptr(), a.as_ptr(), yp.as_mut_ptr(), ff as c_int, dim as c_int, t as c_int, cur_stream()) })?;
        return ck(unsafe { sys_pf::wm_moe_combine(yp.as_ptr(), w.as_ptr(), y.as_mut_ptr(), t as c_int, dim as c_int, k as c_int, cur_stream()) });
    }
    ck(unsafe { sys_pf::wm_moe_down_g(down.as_ptr() as _, offs.as_ptr(), perm.as_ptr(), a.as_ptr(), yp.as_mut_ptr(), ff as c_int, dim as c_int, t as c_int, cur_stream()) })?;
    ck(unsafe { sys_pf::wm_moe_combine(yp.as_ptr(), w.as_ptr(), y.as_mut_ptr(), t as c_int, dim as c_int, k as c_int, cur_stream()) })
}
/// E100: the drafter's Q8_0 expert blobs, grouped by expert (`moe_sort` offs / perm, 256 experts, top-8):
/// a [t * 8][ff] = silu(gate x) * up x, then yp [t * 8][dim] and y [t][dim] = sum over slots of w * yp.
#[allow(clippy::too_many_arguments)]
pub fn moe_q8_grouped(ex: &DeviceBuffer<u8>, planar: bool, blob: usize, offs: &DeviceBuffer<i32>, perm: &DeviceBuffer<i32>, x: &DeviceBuffer<f32>, w: &DeviceBuffer<f32>, a: &mut DeviceBuffer<f32>, yp: &mut DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, ff: usize, dim: usize, t: usize) -> Result<()> {
    assert!(x.len() >= t * dim && a.len() >= t * 8 * ff && yp.len() >= t * 8 * dim && y.len() >= t * dim && w.len() >= t * 8 && ex.len() % blob == 0);
    ck(unsafe { sys_rel::wm_moe_q8_gate_up_dp(ex.as_ptr() as _, blob, offs.as_ptr(), perm.as_ptr(), x.as_ptr(), a.as_mut_ptr(), ff as c_int, dim as c_int, t as c_int, planar as c_int, cur_stream()) })?;
    ck(unsafe { sys_rel::wm_moe_q8_down_dp(ex.as_ptr() as _, blob, offs.as_ptr(), perm.as_ptr(), a.as_ptr(), yp.as_mut_ptr(), ff as c_int, dim as c_int, t as c_int, planar as c_int, cur_stream()) })?;
    ck(unsafe { sys_pf::wm_moe_combine(yp.as_ptr(), w.as_ptr(), y.as_mut_ptr(), t as c_int, dim as c_int, 8, cur_stream()) })
}
/// A4: y [t][rows] = W x_t for f32 weights.
pub fn sgemm_f32(w: &DeviceBuffer<f32>, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, rows: usize, k: usize, t: usize) -> Result<()> {
    assert!(w.len() >= rows * k && x.len() >= t * k && y.len() >= t * rows);
    ck(unsafe { sys_pf::wm_sgemm_f32(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), rows as c_int, k as c_int, t as c_int, cur_stream()) })
}
/// A4: h [t][4][2048] += o [t][2048] * inj [t][4] (bitwise `hc_inject` per row).
pub fn hc_inject_rows(h: &mut DeviceBuffer<f32>, o: &DeviceBuffer<f32>, inj: &DeviceBuffer<f32>, t: usize) -> Result<()> {
    assert!(h.len() >= t * 8192 && o.len() >= t * 2048 && inj.len() >= t * 4);
    ck(unsafe { sys_pf::wm_hc_inject_rows(h.as_mut_ptr(), o.as_ptr(), inj.as_ptr(), t as c_int, cur_stream()) })
}
/// A4: y [t][2048] += sigmoid(lg[t][ne]) * x [t] (bitwise `gated_add_at` per row).
pub fn gated_add_rows(y: &mut DeviceBuffer<f32>, x: &DeviceBuffer<f32>, lg: &DeviceBuffer<f32>, rr: usize, ne: usize, t: usize) -> Result<()> {
    gated_add_rows_put(y, x, lg, rr, ne, t, std::ptr::null_mut())
}
/// T040: whether a window's expert block writes its partial into the exchange slot itself (`WM_AR_PUT=0` reverts).
pub fn ar_put() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| turing("WM_AR_PUT"))
}
/// T040: `gated_add_rows` that also stores the sums at `put` (an `Allreduce2::next_slot`, or null).
#[allow(clippy::too_many_arguments)]
pub fn gated_add_rows_put(y: &mut DeviceBuffer<f32>, x: &DeviceBuffer<f32>, lg: &DeviceBuffer<f32>, rr: usize, ne: usize, t: usize, put: *mut f32) -> Result<()> {
    assert!(y.len() >= t * 2048 && x.len() >= t * 2048 && lg.len() >= t * rr && ne < rr);
    ck(unsafe { sys_pf::wm_gated_add_rows(y.as_mut_ptr(), x.as_ptr(), lg.as_ptr(), rr as c_int, ne as c_int, t as c_int, put, cur_stream()) })
}

mod sys_gr {
    use std::os::raw::{c_int, c_void};
    extern "C" {
        pub fn wm_gr_chunk(
            h: *const f32, nw: *const f32, wd: *const u8, wu: *const u8, wi: *const u8, xq: *mut i8, xd: *mut f32, rstd: *mut f32, pre: *mut f32, tq: *mut i8, td: *mut f32,
            gl: *mut f32, x: *mut f32, inj: *mut f32, t: c_int, eps: f32, s: *mut c_void,
        ) -> c_int;
        pub fn wm_gr_chunk_inj(
            h: *mut f32, o: *const f32, nw: *const f32, wd: *const u8, wu: *const u8, wi: *const u8, xq: *mut i8, xd: *mut f32, rstd: *mut f32, pre: *mut f32, tq: *mut i8,
            td: *mut f32, gl: *mut f32, x: *mut f32, inj: *mut f32, t: c_int, eps: f32, s: *mut c_void,
        ) -> c_int;
    }
}
/// A4 scratch for `gr_chunk` (t rows).
pub struct GrChunk {
    pub xq: DeviceBuffer<i8>,
    pub xd: DeviceBuffer<f32>,
    pub rstd: DeviceBuffer<f32>,
    pub pre: DeviceBuffer<f32>,
    pub tq: DeviceBuffer<i8>,
    pub td: DeviceBuffer<f32>,
    pub gl: DeviceBuffer<f32>,
}
impl GrChunk {
    pub fn new(t: usize) -> Result<Self> {
        // PP-3 (`WM_ACT=x2f`): xq and tq hold plane 2 after plane 1's rows (Rust-owned, freed with the scratch);
        // PP-7 (`WM_ACT=x2`): the adaptive plane-2 scales likewise after plane 1's in xd and td
        let np = if act_passes() == 2 { 2 } else { 1 };
        let nd = if np == 2 && (!act_fixed() || act_split()) { 2 } else { 1 };
        Ok(GrChunk {
            xq: DeviceBuffer::new(np * t * 8192)?,
            xd: DeviceBuffer::new(nd * t * 256)?,
            rstd: DeviceBuffer::new(t * 4)?,
            pre: DeviceBuffer::new(t * 256)?,
            tq: DeviceBuffer::new(np * t * 256)?,
            td: DeviceBuffer::new(nd * t * 8)?,
            gl: DeviceBuffer::new(if gr_gl_needed() { t * 8192 } else { 1 })?,
        })
    }
}
/// A4: hyper-connection GatedResidual over t rows (planes-layout down / up, native inject): x [t][2048], inj [t][4].
#[allow(clippy::too_many_arguments)]
pub fn gr_chunk(h: &DeviceBuffer<f32>, norm_w: &DeviceBuffer<f32>, w_down: &DeviceBuffer<u8>, w_up: &DeviceBuffer<u8>, w_inj: Option<&DeviceBuffer<u8>>, s: &mut GrChunk, x: &mut DeviceBuffer<f32>, inj: &mut DeviceBuffer<f32>, t: usize, eps: f32) -> Result<()> {
    assert!(t >= 1 && s.xq.len() >= t * 8192 && h.len() >= t * 8192 && x.len() >= t * 2048 && inj.len() >= t * 4);
    assert!(s.gl.len() >= t * 8192 || !gr_gl_needed());
    assert!(w_down.len() == 256 * 8192 / 32 * 34 && w_up.len() == 8192 * 256 / 32 * 34);
    ck(unsafe {
        sys_gr::wm_gr_chunk(
            h.as_ptr(), norm_w.as_ptr(), w_down.as_ptr(), w_up.as_ptr(), w_inj.map_or(std::ptr::null(), |w| w.as_ptr()), s.xq.as_mut_ptr(), s.xd.as_mut_ptr(),
            s.rstd.as_mut_ptr(), s.pre.as_mut_ptr(), s.tq.as_mut_ptr(), s.td.as_mut_ptr(), s.gl.as_mut_ptr(), x.as_mut_ptr(), inj.as_mut_ptr(), t as c_int, eps, cur_stream(),
        )
    })
}

/// E112: `hc_inject_rows(h, o, inj)` then `gr_chunk(h, ..)` in one pass over h (bitwise the two calls). `inj` holds
/// the previous sub-layer's inject weights on entry and this GatedResidual's on return.
#[allow(clippy::too_many_arguments)]
pub fn gr_chunk_inj(h: &mut DeviceBuffer<f32>, o: &DeviceBuffer<f32>, norm_w: &DeviceBuffer<f32>, w_down: &DeviceBuffer<u8>, w_up: &DeviceBuffer<u8>, w_inj: Option<&DeviceBuffer<u8>>, s: &mut GrChunk, x: &mut DeviceBuffer<f32>, inj: &mut DeviceBuffer<f32>, t: usize, eps: f32) -> Result<()> {
    assert!(t >= 1 && s.xq.len() >= t * 8192 && h.len() >= t * 8192 && o.len() >= t * 2048 && x.len() >= t * 2048 && inj.len() >= t * 4);
    assert!(s.gl.len() >= t * 8192 || !gr_gl_needed());
    assert!(w_down.len() == 256 * 8192 / 32 * 34 && w_up.len() == 8192 * 256 / 32 * 34);
    ck(unsafe {
        sys_gr::wm_gr_chunk_inj(
            h.as_mut_ptr(), o.as_ptr(), norm_w.as_ptr(), w_down.as_ptr(), w_up.as_ptr(), w_inj.map_or(std::ptr::null(), |w| w.as_ptr()), s.xq.as_mut_ptr(), s.xd.as_mut_ptr(),
            s.rstd.as_mut_ptr(), s.pre.as_mut_ptr(), s.tq.as_mut_ptr(), s.td.as_mut_ptr(), s.gl.as_mut_ptr(), x.as_mut_ptr(), inj.as_mut_ptr(), t as c_int, eps, cur_stream(),
        )
    })
}

mod sys_dp {
    use std::os::raw::{c_int, c_void};
    extern "C" {
        pub fn wm_moe_dp4a_on() -> c_int;
        pub fn wm_moe_gate_up_dp(gate: *const c_void, up: *const c_void, offs: *const i32, perm: *const i32, x: *const f32, a: *mut f32, ff: c_int, dim: c_int, t: c_int, s: *mut c_void) -> c_int;
        pub fn wm_moe_down_dp(down: *const c_void, offs: *const i32, perm: *const i32, a: *const f32, yp: *mut f32, ff: c_int, dim: c_int, t: c_int, s: *mut c_void) -> c_int;
    }
}

mod sys_gseq {
    use std::os::raw::{c_int, c_void};
    extern "C" {
        pub fn wm_gdn_seq(
            raw: *const f32, z: *const f32, b: *const f32, a: *const f32, ld: c_int, conv_w: *const f32, conv_state: *mut f32, aa: *const f32, dt_bias: *const f32,
            norm: *const f32, s: *mut f32, o: *mut f32, ldo: c_int, eps: f32, nk: c_int, nv: c_int, t: c_int, stream: *mut c_void,
        ) -> c_int;
        pub fn wm_gdn_window(
            p: *const f32, ld: c_int, zo: c_int, bo: c_int, ao: c_int, conv_w: *const f32, conv: *mut f32, c: *mut f32, a: *const f32, dt_bias: *const f32, norm: *const f32, s: *mut f32, o: *mut f32,
            ldo: c_int, eps: f32, nk: c_int, nv: c_int, t: c_int, hist: *mut f32, lk: *mut f32, lgd: *mut f32, ldc: *mut f32, s0: *mut f32, stream: *mut c_void,
        ) -> c_int;
        pub fn wm_gdn_replay(
            s: *mut f32, conv: *mut f32, nk: c_int, nv: c_int, keep: c_int, hist: *mut f32, lk: *mut f32, lgd: *mut f32, ldc: *mut f32, s0: *mut f32, stream: *mut c_void,
        ) -> c_int;
    }
}
mod sys_rows {
    use std::os::raw::{c_int, c_void};
    extern "C" {
        pub fn wm_rows_ok() -> c_int;
        pub fn wm_xspin_clear(p: *mut f32, n: c_int, stream: *mut c_void) -> c_int;
        pub fn wm_hc_gr_slot() -> c_int;
        pub fn wm_hc_gr_split(
            h: *const f32, norm_w: *const f32, w_down: *const c_void, w_inj: *const c_void, w_up: *const c_void, pre_p: *mut f32, inj_p: *mut f32, rstd: *mut f32, inj: *mut f32, x: *mut f32, t: c_int,
            eps: f32, planes: c_int, card: c_int, ctl: *const i32, e: c_int, put: *mut i64, rx: *const i64, late: *mut i32, stream: *mut c_void,
        ) -> c_int;
        pub fn wm_add_inject_spin(h: *mut f32, o: *const f32, r: *mut f32, inj: *const f32, t: c_int, late: *mut i32, stream: *mut c_void) -> c_int;
        pub fn wm_q8_planes_rows_inj(
            w: *const u8, x: *const f32, xq: *const i8, xd: *const f32, put: *mut f32, rx: *mut f32, h: *mut f32, inj: *const f32, late: *mut i32, rows: c_int, k: c_int, t: c_int, stream: *mut c_void,
        ) -> c_int;
        pub fn wm_q8_planes_rows_put(w: *const u8, x: *const f32, xq: *const i8, xd: *const f32, y: *mut f32, put: *mut f32, rows: c_int, k: c_int, t: c_int, stream: *mut c_void) -> c_int;
        pub fn wm_q8_planes_rows_conv(
            w: *const u8, x: *const f32, xq: *const i8, xd: *const f32, y: *mut f32, rows: c_int, k: c_int, t: c_int, conv_w: *const f32, conv: *const f32, log: *mut f32, bank: usize, ctl: *const i32,
            c: c_int, stream: *mut c_void,
        ) -> c_int;
        pub fn wm_gdn_log_values(nk: c_int, nv: c_int) -> usize;
        pub fn wm_gdn_bank_values(nk: c_int, nv: c_int) -> usize;
        pub fn wm_gdn_window2(
            p: *const f32, ld: c_int, zo: c_int, bo: c_int, ao: c_int, a: *const f32, dt_bias: *const f32, norm: *const f32, s: *mut f32, xq: *mut i8, xd: *mut f32, eps: f32, nk: c_int, nv: c_int, t: c_int,
            log: *mut f32, ctl: *const i32, stream: *mut c_void,
        ) -> c_int;
        pub fn wm_gdn_settle(s: *mut f32, conv: *mut f32, nk: c_int, nv: c_int, log: *const f32, bank: c_int, rows: c_int, stream: *mut c_void) -> c_int;
    }
}
/// T111: a mixer's output projection stores its partial in the exchange slot itself (`WM_MIX_PUT=0`: a copy launch does).
pub fn mix_put() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| turing("WM_MIX_PUT"))
}
/// T112 (`WM_GDN_LAZY=0` reverts): verify windows leave the recurrent state behind by the rows of the last window; the next
/// window applies the ones that were kept while it loads the state. On from sm_70, for the default activations.
pub fn gdn_lazy() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| gdn_win() && turing("WM_GDN_LAZY") && unsafe { sys_rows::wm_rows_ok() } != 0)
}
/// T112: f32 values of a layer's lazy state (`GdnDevState::lazy`).
pub fn gdn_lazy_values(nk: usize, nv: usize) -> usize {
    unsafe { sys_rows::wm_gdn_log_values(nk as c_int, nv as c_int) }
}
/// T111: store the first `n` values of `x` at `p` (a mapped exchange slot).
pub fn copy_to(p: *mut f32, x: &DeviceBuffer<f32>, n: usize) -> Result<()> {
    assert!(x.len() >= n && !p.is_null());
    ck(unsafe { sys::wm_copy_f32(p, x.as_ptr(), n as c_int, cur_stream()) })
}
/// T112: the packed projection of a recurrent layer over `t` rows with the causal conv behind it, y [t][rows]: convolved values where the
/// raw ones were, z / beta / alpha after them. `x` (t <= 2) or its codes. `ctl`: gdn_step.cu, gdn_win2_k.
#[allow(clippy::too_many_arguments)]
pub fn gdn_proj_conv(p: &Q8Planes, w: &GdnWeights, st: &mut GdnDevState, x: Option<&DeviceBuffer<f32>>, xq: &DeviceBuffer<i8>, xd: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, rows: usize, k: usize, t: usize, ctl: &DeviceBuffer<i32>) -> Result<()> {
    let c = 128 * (2 * st.nk + st.nv);
    assert!(p.0.len() == rows * (k / 32) * 34 && y.len() >= t * rows && x.is_none_or(|x| x.len() >= t * k) && xq.len() >= t * k && xd.len() >= t * k / 32 && w.conv_w.len() >= 4 * c && ctl.len() >= 4);
    let log = st.lazy.as_mut().expect("no lazy state");
    ck(unsafe {
        sys_rows::wm_q8_planes_rows_conv(
            p.0.as_ptr(), x.map_or(std::ptr::null(), |x| x.as_ptr()), xq.as_ptr(), xd.as_ptr(), y.as_mut_ptr(), rows as c_int, k as c_int, t as c_int, w.conv_w.as_ptr(), st.conv.as_ptr(), log.as_mut_ptr(),
            sys_rows::wm_gdn_bank_values(st.nk as c_int, st.nv as c_int), ctl.as_ptr(), c as c_int, cur_stream(),
        )
    })
}
/// T112: the recurrent core over `t` rows of `gdn_proj_conv`'s output; its result as the codes `quantize_x_q8` would make of it.
#[allow(clippy::too_many_arguments)]
pub fn gdn_window_lazy(w: &GdnWeights, st: &mut GdnDevState, proj: &DeviceBuffer<f32>, ld: usize, z_off: usize, b_off: usize, a_off: usize, xq: &mut DeviceBuffer<i8>, xd: &mut DeviceBuffer<f32>, t: usize, eps: f32, ctl: &DeviceBuffer<i32>) -> Result<()> {
    let (nk, nv) = (st.nk, st.nv);
    assert!((1..=GdnLog::ROWS).contains(&t) && proj.len() >= (t - 1) * ld + a_off + nv && xq.len() >= t * nv * 128 && xd.len() >= t * nv * 4 && ctl.len() >= 4);
    let log = st.lazy.as_mut().expect("no lazy state");
    ck(unsafe {
        sys_rows::wm_gdn_window2(
            proj.as_ptr(), ld as c_int, z_off as c_int, b_off as c_int, a_off as c_int, w.a.as_ptr(), w.dt_bias.as_ptr(), w.norm.as_ptr(), st.s.as_mut_ptr(), xq.as_mut_ptr(), xd.as_mut_ptr(), eps, nk as c_int,
            nv as c_int, t as c_int, log.as_mut_ptr(), ctl.as_ptr(), cur_stream(),
        )
    })
}
/// T038: the recurrent core over a verify window's `t` rows (packed projection as in `gdn_seq`); the live state becomes the one
/// after row t - 1 and the log (t >= 2, `ensure_log`) can take it back to any earlier row. Bitwise equal to t `gdn_step` calls.
#[allow(clippy::too_many_arguments)]
pub fn gdn_window(w: &GdnWeights, st: &mut GdnDevState, proj: &DeviceBuffer<f32>, ld: usize, z_off: usize, b_off: usize, a_off: usize, o: &mut DeviceBuffer<f32>, ldo: usize, t: usize, eps: f32) -> Result<()> {
    let (nk, nv) = (st.nk, st.nv);
    assert!((1..=GdnLog::ROWS).contains(&t) && proj.len() >= (t - 1) * ld + a_off + nv && o.len() >= (t - 1) * ldo + nv * 128 && w.conv_w.len() >= 4 * 128 * (2 * nk + nv));
    let null = std::ptr::null_mut();
    let (c, lg) = match (t, st.log.as_mut()) {
        (1, _) => (st.c.as_mut_ptr(), [null; 5]),
        (_, Some(l)) => (l.c.as_mut_ptr(), [l.hist.as_mut_ptr(), l.k.as_mut_ptr(), l.d.as_mut_ptr(), l.dc.as_mut_ptr(), l.s0.as_mut_ptr()]),
        _ => panic!("gdn_window: no log"),
    };
    ck(unsafe {
        sys_gseq::wm_gdn_window(
            proj.as_ptr(), ld as c_int, z_off as c_int, b_off as c_int, a_off as c_int, w.conv_w.as_ptr(), st.conv.as_mut_ptr(), c, w.a.as_ptr(), w.dt_bias.as_ptr(), w.norm.as_ptr(), st.s.as_mut_ptr(),
            o.as_mut_ptr(), ldo as c_int, eps, nk as c_int, nv as c_int, t as c_int, lg[0], lg[1], lg[2], lg[3], lg[4], cur_stream(),
        )
    })
}
/// E094: GDN over t consecutive rows of a packed projection `proj` [t][ld] (raw at 0, z at `z_off`, b at `b_off`,
/// a at `a_off`) into o [t][ldo]; bitwise equal to t `gdn_step` calls.
#[allow(clippy::too_many_arguments)]
pub fn gdn_seq(w: &GdnWeights, st: &mut GdnDevState, proj: &DeviceBuffer<f32>, ld: usize, z_off: usize, b_off: usize, a_off: usize, o: &mut DeviceBuffer<f32>, ldo: usize, t: usize, eps: f32) -> Result<()> {
    let (nk, nv) = (st.nk, st.nv);
    assert!(t >= 1 && proj.len() >= (t - 1) * ld + a_off + nv && o.len() >= (t - 1) * ldo + nv * 128);
    let p = proj.as_ptr();
    ck(unsafe {
        sys_gseq::wm_gdn_seq(
            p, p.add(z_off), p.add(b_off), p.add(a_off), ld as c_int, w.conv_w.as_ptr(), st.conv.as_mut_ptr(), w.a.as_ptr(), w.dt_bias.as_ptr(), w.norm.as_ptr(),
            st.s.as_mut_ptr(), o.as_mut_ptr(), ldo as c_int, eps, nk as c_int, nv as c_int, t as c_int, cur_stream(),
        )
    })
}

mod sys_mem {
    extern "C" {
        pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    }
}
/// Free and total bytes on the current device.
/// In-process guests on a device (the embedding service) whose memory the engine may ask back when it is short
/// (prefill chunk plan, KV promotion). The callback frees and returns the bytes it gave back.
type Guest = (i32, Box<dyn Fn() -> usize + Send + Sync>);
static GUESTS: std::sync::Mutex<Vec<Guest>> = std::sync::Mutex::new(Vec::new());
pub fn guest_register(dev: i32, release: Box<dyn Fn() -> usize + Send + Sync>) {
    GUESTS.lock().unwrap().push((dev, release));
}
/// Ask the guests on `dev` to free their memory; returns the bytes freed (0: none held any). Restores the
/// calling thread's current device (the guests run on their own threads).
pub fn guest_release(dev: i32) -> usize {
    let g = GUESTS.lock().unwrap();
    let n: usize = g.iter().filter(|(d, _)| *d == dev).map(|(_, f)| f()).sum();
    if n > 0 && std::env::var("WM_MEM_LOG").is_ok() {
        eprintln!("[mem] guest memory on device {dev} released: {:.1} MiB", n as f64 / 1048576.0);
    }
    n
}
pub fn mem_info() -> (usize, usize) {
    let (mut f, mut t) = (0usize, 0usize);
    unsafe { sys_mem::cudaMemGetInfo(&mut f, &mut t) };
    (f, t)
}
/// `WM_MEM_LOG=1`: free MiB on devices `devs` at a labelled point (stderr).
pub fn mem_log(label: &str, devs: &[i32]) {
    if !matches!(std::env::var("WM_MEM_LOG").as_deref(), Ok("1") | Ok("2")) {
        return;
    }
    let mut cur = 0;
    unsafe { sys::cudaGetDevice(&mut cur) };
    let v: Vec<String> = devs.iter().map(|&d| { let _ = set_device(d); format!("{:.0}", mem_info().0 as f64 / 1048576.0) }).collect();
    let _ = set_device(cur);
    eprintln!("[mem] {label}: free MiB {}", v.join(" / "));
    mem::report(label, devs);
}
mod sys_rel {
    use std::os::raw::{c_int, c_void};
    extern "C" {
        pub fn wm_dp_release();
        pub fn wm_dp_scratch_slot(slot: c_int);
        pub fn wm_moe_q8_gate_up_dp(ex: *const c_void, blob: usize, offs: *const i32, perm: *const i32, x: *const f32, a: *mut f32, ff: c_int, dim: c_int, t: c_int, planar: c_int, s: *mut c_void) -> c_int;
        pub fn wm_moe_q8_down_dp(ex: *const c_void, blob: usize, offs: *const i32, perm: *const i32, a: *const f32, yp: *mut f32, ff: c_int, dim: c_int, t: c_int, planar: c_int, s: *mut c_void) -> c_int;
        pub fn wm_gdn_seq_release();
    }
}
/// E097: release the prefill kernels' grow-on-demand scratch on the current device.
pub fn prefill_scratch_release_dev() {
    unsafe {
        sys_rel::wm_dp_release();
        sys_rel::wm_gdn_seq_release();
    }
}
/// Visible CUDA devices.
pub fn device_count() -> Result<i32> {
    let mut n = 0;
    ck(unsafe { sys_dev::cudaGetDeviceCount(&mut n) })?;
    Ok(n)
}
/// E097: on every device that holds prefill scratch (0..8).
pub fn prefill_scratch_release() {
    let mut cur = 0;
    unsafe { sys::cudaGetDevice(&mut cur) };
    let mut n = 0;
    unsafe { sys_dev::cudaGetDeviceCount(&mut n) };
    for d in 0..n {
        if set_device(d).is_ok() {
            prefill_scratch_release_dev();
        }
    }
    let _ = set_device(cur);
}
mod sys_dev {
    extern "C" {
        pub fn cudaGetDeviceCount(n: *mut i32) -> i32;
    }
}

/// V1 (vision): one device's interleaved M-RoPE table, int32 [cells][3] (t, h, w), read by the rotary kernels
/// (attn_decode.cu `attn_prep_k`, qsa.cu `norm_rope128`) in place of the cell index. While no table is active the
/// kernels rotate by the cell exactly as before. Dropping the table clears the kernels' pointer first.
pub struct MropeTable {
    dev: i32,
    buf: DeviceBuffer<i32>,
    active: bool,
}
extern "C" {
    fn wm_mrope_set_attn(tab: *const i32) -> c_int;
    fn wm_mrope_set_qsa(tab: *const i32) -> c_int;
}
fn mrope_point(dev: i32, tab: *const i32) -> Result<()> {
    set_device(dev)?;
    // SAFETY: sets this device's __device__ pointer (cudaMemcpyToSymbol on the legacy stream: ordered after the
    // kernels already queued on the blocking streams); `tab` is null or a live device buffer on `dev`
    ck(unsafe { wm_mrope_set_attn(tab) })?;
    ck(unsafe { wm_mrope_set_qsa(tab) })
}
impl MropeTable {
    pub fn new(dev: i32, cells: usize) -> Result<Self> {
        set_device(dev)?;
        let _m = mem::scope(mem::Tag::ScratchDecode);
        Ok(MropeTable { dev, buf: DeviceBuffer::new(cells * 3)?, active: false })
    }
    pub fn cells(&self) -> usize {
        self.buf.len() / 3
    }
    /// Uploads `tab` (at most `cells()` rows of (t, h, w)) and points this device's kernels at it.
    pub fn activate(&mut self, tab: &[i32]) -> Result<()> {
        assert!(tab.len() % 3 == 0 && tab.len() <= self.buf.len());
        set_device(self.dev)?;
        self.buf.copy_from(tab)?;
        mrope_point(self.dev, self.buf.as_ptr())?;
        self.active = true;
        Ok(())
    }
    /// Back to the identity (the kernels rotate by the cell index).
    pub fn deactivate(&mut self) -> Result<()> {
        if self.active {
            mrope_point(self.dev, std::ptr::null())?;
            self.active = false;
        }
        Ok(())
    }
    pub fn is_active(&self) -> bool {
        self.active
    }
}
impl Drop for MropeTable {
    fn drop(&mut self) {
        let _ = self.deactivate();
    }
}
