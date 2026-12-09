//! wm-engine: the stratarustus decode engine. M3 v0 (docs/M3_PLAN.md amendment 1): one card, one token per step,
//! every dense weight resident, routed experts copied from the host per token, PLE on the host (wm-ref). Correct
//! first: every op is L0-tested against wm-ref, and this engine's layers are compared with wm-ref's (L1).
use wm_core::gguf::GgufFile;
use wm_cpu::dequant::{self, dequant_row, row_bytes};
use wm_cuda as cu;
use wm_cuda::DeviceBuffer;

const D: usize = 2048;
const H: usize = 8192;
const EPS: f32 = 1e-6;

type R<T> = Result<T, String>;
fn e(x: cu::CudaError) -> String {
    x.to_string()
}

/// A weight matrix [rows][k] on the device: Q8_0 and Q6_K stay in their GGUF layout, everything else becomes f32.
pub enum DevMat {
    Q8(DeviceBuffer<u8>, usize, usize),
    Q6K(DeviceBuffer<u8>, usize, usize),
    F32(DeviceBuffer<f32>, usize, usize),
}

impl DevMat {
    fn upload(files: &[GgufFile], name: &str) -> R<Self> {
        let (f, t) = files.iter().find_map(|f| f.tensor(name).map(|t| (f, t))).ok_or(format!("missing tensor {name}"))?;
        let k = t.dims[0] as usize;
        let rows = t.dims[1..].iter().product::<u64>() as usize;
        let b = f.tensor_data(t);
        Ok(match t.type_id {
            dequant::Q8_0 => DevMat::Q8(DeviceBuffer::from_slice(b).map_err(e)?, rows, k),
            dequant::Q6_K => DevMat::Q6K(DeviceBuffer::from_slice(b).map_err(e)?, rows, k),
            ty => {
                let mut v = vec![0f32; rows * k];
                let rb = row_bytes(ty, k);
                for r in 0..rows {
                    dequant_row(ty, &b[r * rb..(r + 1) * rb], &mut v[r * k..(r + 1) * k]);
                }
                DevMat::F32(DeviceBuffer::from_slice(&v).map_err(e)?, rows, k)
            }
        })
    }
    fn rows(&self) -> usize {
        match self {
            DevMat::Q8(_, r, _) | DevMat::Q6K(_, r, _) | DevMat::F32(_, r, _) => *r,
        }
    }
    fn bytes(&self) -> usize {
        match self {
            DevMat::Q8(b, ..) | DevMat::Q6K(b, ..) => b.len(),
            DevMat::F32(b, ..) => b.len() * 4,
        }
    }
    /// y = W x (one token).
    fn mv(&self, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>) -> R<()> {
        match self {
            DevMat::Q8(w, r, k) => cu::q8_0_matvec_f32(w, x, y, *r, *k, 1),
            DevMat::Q6K(w, r, k) => cu::q6_k_matvec_f32(w, 0, x, y, *r, *k, 1),
            DevMat::F32(w, r, k) => cu::f32_matvec(w, x, y, *r, *k),
        }
        .map_err(e)
    }
}

fn dev_f32(files: &[GgufFile], name: &str) -> R<DeviceBuffer<f32>> {
    match DevMat::upload(files, name)? {
        DevMat::F32(b, ..) => Ok(b),
        _ => Err(format!("{name}: expected a float tensor")),
    }
}
fn q8(files: &[GgufFile], name: &str) -> R<DeviceBuffer<u8>> {
    match DevMat::upload(files, name)? {
        DevMat::Q8(b, ..) => Ok(b),
        _ => Err(format!("{name}: expected Q8_0 (the GatedResidual kernel reads the GGUF's Q8_0)")),
    }
}

struct Gr {
    norm: DeviceBuffer<f32>,
    down: DeviceBuffer<u8>,
    up: DeviceBuffer<u8>,
    inject: Option<DeviceBuffer<u8>>,
}
impl Gr {
    fn load(files: &[GgufFile], p: &str, inject: bool) -> R<Self> {
        Ok(Gr {
            norm: dev_f32(files, &format!("{p}_norm.weight"))?,
            down: q8(files, &format!("{p}_down.weight"))?,
            up: q8(files, &format!("{p}_up.weight"))?,
            inject: if inject { Some(q8(files, &format!("{p}_inject.weight"))?) } else { None },
        })
    }
}

enum Mixer {
    Gdn { qkv: DevMat, z: DevMat, beta: DevMat, alpha: DevMat, w: cu::GdnWeights, out: DevMat },
    Attn { q: DevMat, k: DevMat, v: DevMat, q_norm: DeviceBuffer<f32>, k_norm: DeviceBuffer<f32>, out: DevMat },
}

/// Host-side expert tensor: the GGUF bytes of [k, rows, n_expert].
struct HostExperts<'a> {
    data: &'a [u8],
    ty: u32,
    rows: usize,
    k: usize,
}
impl<'a> HostExperts<'a> {
    fn get(files: &'a [GgufFile], name: &str) -> R<Self> {
        let (f, t) = files.iter().find_map(|f| f.tensor(name).map(|t| (f, t))).ok_or(format!("missing tensor {name}"))?;
        Ok(HostExperts { data: f.tensor_data(t), ty: t.type_id, k: t.dims[0] as usize, rows: t.dims[1] as usize })
    }
    fn expert(&self, e: usize) -> &'a [u8] {
        let n = self.rows * row_bytes(self.ty, self.k);
        &self.data[e * n..(e + 1) * n]
    }
}

struct Layer<'a> {
    attn_hc: Gr,
    ffn_hc: Gr,
    mixer: Mixer,
    router: DevMat,
    sh_inp: DevMat,
    sh_gate: DevMat,
    sh_up: DevMat,
    sh_down: DevMat,
    gate_exps: HostExperts<'a>,
    up_exps: HostExperts<'a>,
    down_exps: HostExperts<'a>,
}

enum LayerState {
    Gdn(cu::GdnDevState),
    Attn(cu::AttnDevState),
}

/// Scratch buffers for one token.
struct Scratch {
    h: DeviceBuffer<f32>,
    x: DeviceBuffer<f32>,
    o: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    big: DeviceBuffer<f32>,  // qkv / q+gate projection [8192]
    mid: DeviceBuffer<f32>,  // GDN z [4096], or the attention core output [4096]
    core: DeviceBuffer<f32>, // GDN core output [4096]
    k: DeviceBuffer<f32>,    // attn k [512] / GDN beta
    v: DeviceBuffer<f32>,    // attn v [512] / GDN alpha
    g: DeviceBuffer<f32>,    // expert gate [512]
    u: DeviceBuffer<f32>,    // expert up [512]
    a: DeviceBuffer<f32>,    // swiglu [512]
    logits_r: DeviceBuffer<f32>,
    gl: DeviceBuffer<f32>,
    ew: [DeviceBuffer<u8>; 3], // expert staging: gate, up, down
    hc: cu::HcScratch,
    tap: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
}

pub struct Engine<'a> {
    pub reference: wm_ref::Model<'a>,
    layers: Vec<Layer<'a>>,
    out_hc: Gr,
    head: DevMat,
    rope_dims: usize,
    rope_base: f32,
    pub resident_bytes: usize,
}

pub struct EngineState {
    layers: Vec<LayerState>,
    ple: wm_ref::State,
    sc: Scratch,
    pub pos: usize,
}

/// What one token's forward produced (same meaning as wm_ref::Step).
pub struct Step {
    pub taps: Vec<Vec<f32>>,
    pub logits: Vec<f32>,
    pub routing: Vec<Vec<(usize, f32)>>,
}

impl<'a> Engine<'a> {
    /// Load on the current device. `files`: the trunk GGUF plus the PLE shard.
    pub fn load(files: &'a [GgufFile]) -> R<Self> {
        let reference = wm_ref::Model::load(files)?;
        let meta_u = |k: &str| files.iter().find_map(|f| f.meta_u64(k)).ok_or(format!("missing {k}"));
        let n_layer = meta_u("qwen4exp.block_count")? as usize;
        let mut layers = vec![];
        let mut bytes = 0usize;
        for l in 0..n_layer {
            let b = |s: &str| format!("blk.{l}.{s}");
            let has = |s: &str| files.iter().any(|f| f.tensor(&b(s)).is_some());
            let mixer = if has("ssm_out.weight") {
                Mixer::Gdn {
                    qkv: DevMat::upload(files, &b("attn_qkv.weight"))?,
                    z: DevMat::upload(files, &b("attn_gate.weight"))?,
                    beta: DevMat::upload(files, &b("ssm_beta.weight"))?,
                    alpha: DevMat::upload(files, &b("ssm_alpha.weight"))?,
                    w: cu::GdnWeights {
                        conv_w: dev_f32(files, &b("ssm_conv1d.weight"))?,
                        a: dev_f32(files, &b("ssm_a"))?,
                        dt_bias: dev_f32(files, &b("ssm_dt.bias"))?,
                        norm: dev_f32(files, &b("ssm_norm.weight"))?,
                    },
                    out: DevMat::upload(files, &b("ssm_out.weight"))?,
                }
            } else {
                Mixer::Attn {
                    q: DevMat::upload(files, &b("attn_q.weight"))?,
                    k: DevMat::upload(files, &b("attn_k.weight"))?,
                    v: DevMat::upload(files, &b("attn_v.weight"))?,
                    q_norm: dev_f32(files, &b("attn_q_norm.weight"))?,
                    k_norm: dev_f32(files, &b("attn_k_norm.weight"))?,
                    out: DevMat::upload(files, &b("attn_output.weight"))?,
                }
            };
            bytes += match &mixer {
                Mixer::Gdn { qkv, z, beta, alpha, out, .. } => qkv.bytes() + z.bytes() + beta.bytes() + alpha.bytes() + out.bytes(),
                Mixer::Attn { q, k, v, out, .. } => q.bytes() + k.bytes() + v.bytes() + out.bytes(),
            };
            let layer = Layer {
                attn_hc: Gr::load(files, &b("hc_attn"), true)?,
                ffn_hc: Gr::load(files, &b("hc_ffn"), true)?,
                mixer,
                router: DevMat::upload(files, &b("ffn_gate_inp.weight"))?,
                sh_inp: DevMat::upload(files, &b("ffn_gate_inp_shexp.weight"))?,
                sh_gate: DevMat::upload(files, &b("ffn_gate_shexp.weight"))?,
                sh_up: DevMat::upload(files, &b("ffn_up_shexp.weight"))?,
                sh_down: DevMat::upload(files, &b("ffn_down_shexp.weight"))?,
                gate_exps: HostExperts::get(files, &b("ffn_gate_exps.weight"))?,
                up_exps: HostExperts::get(files, &b("ffn_up_exps.weight"))?,
                down_exps: HostExperts::get(files, &b("ffn_down_exps.weight"))?,
            };
            for g in [&layer.attn_hc, &layer.ffn_hc] {
                bytes += g.down.len() + g.up.len() + g.inject.as_ref().map_or(0, |b| b.len()) + g.norm.len() * 4;
            }
            bytes += layer.router.bytes() + layer.sh_gate.bytes() + layer.sh_up.bytes() + layer.sh_down.bytes();
            for x in [&layer.gate_exps, &layer.up_exps, &layer.down_exps] {
                if x.ty != dequant::Q6_K && x.ty != dequant::Q8_0 {
                    return Err(format!("blk.{l}: expert type {} not supported by M3 v0 (Q6_K, Q8_0)", x.ty));
                }
            }
            layers.push(layer);
        }
        let head = DevMat::upload(files, "output.weight")?;
        bytes += head.bytes();
        Ok(Engine {
            layers,
            out_hc: Gr::load(files, "output_hc", false)?,
            head,
            rope_dims: meta_u("qwen4exp.rope.dimension_count")? as usize,
            rope_base: 1e7,
            resident_bytes: bytes,
            reference,
        })
        .map(|mut en| {
            if let Some(v) = files.iter().find_map(|f| f.metadata.get("qwen4exp.rope.freq_base")).and_then(|v| v.as_f64()) {
                en.rope_base = v as f32;
            }
            en
        })
    }

    pub fn new_state(&self) -> R<EngineState> {
        let nb = |n| DeviceBuffer::<f32>::new(n).map_err(e);
        let ex = &self.layers[0];
        let eb = |x: &HostExperts| DeviceBuffer::<u8>::new(x.rows * row_bytes(x.ty, x.k)).map_err(e);
        Ok(EngineState {
            layers: self
                .layers
                .iter()
                .map(|l| {
                    Ok(match l.mixer {
                        Mixer::Gdn { .. } => LayerState::Gdn(cu::GdnDevState::new().map_err(e)?),
                        Mixer::Attn { .. } => LayerState::Attn(cu::AttnDevState::new().map_err(e)?),
                    })
                })
                .collect::<R<_>>()?,
            ple: wm_ref::State::new(&self.reference),
            sc: Scratch {
                h: nb(H)?,
                x: nb(D)?,
                o: nb(D)?,
                y: nb(D)?,
                big: nb(H)?,
                mid: nb(4096)?,
                core: nb(4096)?,
                k: nb(512)?,
                v: nb(512)?,
                g: nb(512)?,
                u: nb(512)?,
                a: nb(512)?,
                logits_r: nb(ex.router.rows())?,
                gl: nb(1)?,
                ew: [eb(&ex.gate_exps)?, eb(&ex.up_exps)?, eb(&ex.down_exps)?],
                hc: cu::HcScratch::new().map_err(e)?,
                tap: nb(D)?,
                logits: nb(self.head.rows())?,
            },
            pos: 0,
        })
    }

    fn gr(&self, g: &Gr, sc: &mut Scratch) -> R<()> {
        cu::hc_gated_residual(&sc.h, &g.norm, &g.down, &g.up, g.inject.as_ref(), &mut sc.hc, &mut sc.x, 1, EPS).map_err(e)
    }

    fn moe(&self, l: &Layer, sc: &mut Scratch) -> R<Vec<(usize, f32)>> {
        l.router.mv(&sc.x, &mut sc.logits_r)?;
        let chosen = wm_ref::route(&sc.logits_r.to_vec().map_err(e)?, self.reference.n_used());
        sc.y.copy_from(&[0f32; D]).map_err(e)?;
        let ff = l.gate_exps.rows;
        for &(ei, w) in &chosen {
            sc.ew[0].copy_from(l.gate_exps.expert(ei)).map_err(e)?;
            sc.ew[1].copy_from(l.up_exps.expert(ei)).map_err(e)?;
            sc.ew[2].copy_from(l.down_exps.expert(ei)).map_err(e)?;
            let mv = |ty: u32, w: &DeviceBuffer<u8>, x: &DeviceBuffer<f32>, y: &mut DeviceBuffer<f32>, rows: usize, k: usize| {
                if ty == dequant::Q6_K {
                    cu::q6_k_matvec_f32(w, 0, x, y, rows, k, 1)
                } else {
                    cu::q8_0_matvec_f32(w, x, y, rows, k, 1)
                }
                .map_err(e)
            };
            mv(l.gate_exps.ty, &sc.ew[0], &sc.x, &mut sc.g, ff, D)?;
            mv(l.up_exps.ty, &sc.ew[1], &sc.x, &mut sc.u, ff, D)?;
            cu::swiglu(&sc.g, &sc.u, &mut sc.a, ff).map_err(e)?;
            mv(l.down_exps.ty, &sc.ew[2], &sc.a, &mut sc.o, D, ff)?;
            cu::axpy(&mut sc.y, &sc.o, w, D).map_err(e)?;
        }
        l.sh_inp.mv(&sc.x, &mut sc.gl)?;
        l.sh_gate.mv(&sc.x, &mut sc.g)?;
        l.sh_up.mv(&sc.x, &mut sc.u)?;
        let sff = l.sh_gate.rows();
        cu::swiglu(&sc.g, &sc.u, &mut sc.a, sff).map_err(e)?;
        l.sh_down.mv(&sc.a, &mut sc.o)?;
        cu::gated_add(&mut sc.y, &sc.o, &sc.gl, D).map_err(e)?;
        Ok(chosen)
    }

    /// One token at `st.pos`.
    pub fn forward(&self, st: &mut EngineState, token: u32) -> R<Step> {
        let pos = st.pos;
        st.ple.push_token(token);
        st.ple.pos = pos;
        let emb = self.reference.embedding(token);
        let mut h0 = Vec::with_capacity(H);
        for _ in 0..4 {
            h0.extend_from_slice(&emb);
        }
        let sc = &mut st.sc;
        sc.h.copy_from(&h0).map_err(e)?;
        let mut taps = vec![];
        let mut routing = vec![];
        for (li, l) in self.layers.iter().enumerate() {
            if self.reference.has_ple(li) {
                let hv = sc.h.to_vec().map_err(e)?;
                let add = wm_ref::ple_add(&self.reference, li, &mut st.ple, &hv).unwrap();
                let nh: Vec<f32> = hv.iter().zip(&add).map(|(x, y)| x + y).collect();
                sc.h.copy_from(&nh).map_err(e)?;
            }
            self.gr(&l.attn_hc, sc)?;
            match (&l.mixer, &mut st.layers[li]) {
                (Mixer::Gdn { qkv, z, beta, alpha, w, out }, LayerState::Gdn(gs)) => {
                    qkv.mv(&sc.x, &mut sc.big)?;
                    z.mv(&sc.x, &mut sc.mid)?;
                    beta.mv(&sc.x, &mut sc.k)?;
                    alpha.mv(&sc.x, &mut sc.v)?;
                    cu::gdn_step(w, gs, &sc.big, &sc.mid, &sc.k, &sc.v, &mut sc.core, EPS).map_err(e)?;
                    out.mv(&sc.core, &mut sc.o)?;
                }
                (Mixer::Attn { q, k, v, q_norm, k_norm, out }, LayerState::Attn(ast)) => {
                    q.mv(&sc.x, &mut sc.big)?;
                    k.mv(&sc.x, &mut sc.k)?;
                    v.mv(&sc.x, &mut sc.v)?;
                    cu::attn_decode(&sc.big, &sc.k, &sc.v, q_norm, k_norm, ast, &mut sc.mid, pos, self.rope_dims, self.rope_base, EPS)
                        .map_err(e)?;
                    out.mv(&sc.mid, &mut sc.o)?;
                }
                _ => unreachable!(),
            }
            cu::hc_inject(&mut sc.h, &sc.o, &sc.hc.inj).map_err(e)?;
            self.gr(&l.ffn_hc, sc)?;
            // keep this half's inject weights: the MoE below doesn't touch sc.hc
            routing.push(self.moe(l, sc)?);
            cu::hc_inject(&mut sc.h, &sc.y, &sc.hc.inj).map_err(e)?;
            cu::stream_mean(&sc.h, &mut sc.tap).map_err(e)?;
            taps.push(sc.tap.to_vec().map_err(e)?);
        }
        self.gr(&self.out_hc, sc)?;
        self.head.mv(&sc.x, &mut sc.logits)?;
        let logits = sc.logits.to_vec().map_err(e)?;
        st.pos += 1;
        Ok(Step { taps, logits, routing })
    }
}
