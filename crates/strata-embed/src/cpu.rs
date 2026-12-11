//! CPU forward: the f32 fallback (SSE4.2 only; multi-threaded over output rows) and, with
//! `f64` accumulation, the reference the GPU path is tested against.
use crate::model::{Mat, Model, Pooling};

pub struct Cpu {
    pub threads: usize,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // 8 independent lanes: lane-wise f32 sums the compiler vectorises with SSE
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for j in 0..8 {
            acc[j] += x[j] * y[j];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x as f64 * std::f64::consts::FRAC_1_SQRT_2) as f32)
}

/// erf to ~1e-15 (no libm erf in std): Abramowitz–Stegun 7.1.26 is too coarse, so use the
/// series for small |x| and the continued fraction for large.
pub fn erf(x: f64) -> f64 {
    let a = x.abs();
    let r = if a < 2.5 {
        // Maclaurin series: 2/sqrt(pi) * sum (-1)^n x^(2n+1) / (n! (2n+1))
        let (mut term, mut sum, x2) = (a, a, a * a);
        let mut n = 0.0;
        loop {
            n += 1.0;
            term *= -x2 / n;
            let t = term / (2.0 * n + 1.0);
            sum += t;
            if t.abs() <= 1e-17 * sum.abs() || n > 300.0 {
                break;
            }
        }
        sum * std::f64::consts::FRAC_2_SQRT_PI
    } else {
        // erfc continued fraction (Lentz), accurate for a >= 2.5
        let mut f = a;
        let tiny = 1e-300;
        let (mut c, mut d) = (f, 0.0);
        for k in 1..200 {
            let an = k as f64 / 2.0;
            d = a + an * d;
            d = if d.abs() < tiny { tiny } else { d };
            c = a + an / c;
            c = if c.abs() < tiny { tiny } else { c };
            d = 1.0 / d;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        1.0 - (-a * a).exp() / (f * std::f64::consts::PI.sqrt())
    };
    if x < 0.0 {
        -r
    } else {
        r
    }
}

fn layer_norm(x: &mut [f32], g: &[f32], b: &[f32], eps: f32) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
    let rstd = 1.0 / (var + eps as f64).sqrt();
    for ((v, &gg), &bb) in x.iter_mut().zip(g).zip(b) {
        *v = ((*v as f64 - mean) * rstd) as f32 * gg + bb;
    }
}

impl Cpu {
    /// y[t, n] = x[t, :] . W[n, :] + bias[n] (optionally GELU), threads split over n.
    fn linear(&self, x: &[f32], t: usize, w: &Mat, bias: &[f32], act: bool) -> Vec<f32> {
        let (n_out, k) = (w.rows, w.cols);
        let mut y = vec![0f32; t * n_out];
        let nt = self.threads.max(1).min(n_out);
        let per = n_out.div_ceil(nt);
        // each thread fills its column range into a private buffer, merged below
        let parts: Vec<(usize, Vec<f32>)> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..nt)
                .map(|ti| {
                    s.spawn(move || {
                        let (a, b) = (ti * per, ((ti + 1) * per).min(n_out));
                        let mut out = vec![0f32; t * (b - a)];
                        let mut row = vec![0f32; k];
                        for n in a..b {
                            w.row_f32(n, &mut row);
                            for r in 0..t {
                                let mut v = dot(&x[r * k..(r + 1) * k], &row) + bias[n];
                                if act {
                                    v = gelu(v);
                                }
                                out[r * (b - a) + (n - a)] = v;
                            }
                        }
                        (a, out)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (a, out) in parts {
            let w = out.len() / t.max(1);
            for r in 0..t {
                y[r * n_out + a..r * n_out + a + w].copy_from_slice(&out[r * w..(r + 1) * w]);
            }
        }
        y
    }

    /// Embeddings of each sequence (ids include [CLS]/[SEP]); `normalize` = L2.
    pub fn embed(&self, m: &Model, seqs: &[Vec<u32>], normalize: bool) -> Vec<Vec<f32>> {
        seqs.iter().map(|ids| self.embed_one(m, ids, normalize)).collect()
    }

    fn embed_one(&self, m: &Model, ids: &[u32], normalize: bool) -> Vec<f32> {
        let hp = &m.hp;
        let (h, t, nh, d) = (hp.hidden, ids.len(), hp.heads, hp.head_dim());
        let mut x = vec![0f32; t * h];
        m.embed_rows(ids, &mut x);
        for r in x.chunks_exact_mut(h) {
            layer_norm(r, &m.emb_ln_g, &m.emb_ln_b, hp.eps);
        }
        let scale = 1.0 / (d as f32).sqrt();
        for l in &m.layers {
            let qkv = self.linear(&x, t, &l.qkv, &l.qkv_b, false);
            let mut att = vec![0f32; t * h];
            let mut p = vec![0f32; t];
            for hd in 0..nh {
                for i in 0..t {
                    let q = &qkv[i * 3 * h + hd * d..][..d];
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..t {
                        let k = &qkv[j * 3 * h + h + hd * d..][..d];
                        p[j] = dot(q, k) * scale;
                        mx = mx.max(p[j]);
                    }
                    let mut sum = 0f32;
                    for v in p.iter_mut() {
                        *v = (*v - mx).exp();
                        sum += *v;
                    }
                    let o = &mut att[i * h + hd * d..][..d];
                    for (j, &pj) in p.iter().enumerate() {
                        let v = &qkv[j * 3 * h + 2 * h + hd * d..][..d];
                        for (oo, &vv) in o.iter_mut().zip(v) {
                            *oo += pj * vv;
                        }
                    }
                    for oo in o.iter_mut() {
                        *oo /= sum;
                    }
                }
            }
            let o = self.linear(&att, t, &l.o, &l.o_b, false);
            for (r, (xr, or)) in x.chunks_exact_mut(h).zip(o.chunks_exact(h)).enumerate() {
                let _ = r;
                for (a, &b) in xr.iter_mut().zip(or) {
                    *a += b;
                }
                layer_norm(xr, &l.ln1_g, &l.ln1_b, hp.eps);
            }
            let f = self.linear(&x, t, &l.up, &l.up_b, true);
            let dn = self.linear(&f, t, &l.down, &l.down_b, false);
            for (xr, dr) in x.chunks_exact_mut(h).zip(dn.chunks_exact(h)) {
                for (a, &b) in xr.iter_mut().zip(dr) {
                    *a += b;
                }
                layer_norm(xr, &l.ln2_g, &l.ln2_b, hp.eps);
            }
        }
        let mut out = match hp.pooling {
            Pooling::Cls => x[..h].to_vec(),
            Pooling::Mean => {
                let mut o = vec![0f32; h];
                for r in x.chunks_exact(h) {
                    for (a, &b) in o.iter_mut().zip(r) {
                        *a += b;
                    }
                }
                o.iter_mut().for_each(|v| *v /= t as f32);
                o
            }
        };
        if normalize {
            l2(&mut out);
        }
        out
    }
}

pub fn l2(v: &mut [f32]) {
    let n = v.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt().max(1e-12);
    v.iter_mut().for_each(|a| *a = (*a as f64 / n) as f32);
}

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        ab += x as f64 * y as f64;
        aa += x as f64 * x as f64;
        bb += y as f64 * y as f64;
    }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-300)
}

#[cfg(test)]
mod tests {
    #[test]
    fn erf_values() {
        // reference values from tables (Abramowitz & Stegun 7.1)
        for (x, e) in [(0.0, 0.0), (0.5, 0.5204998778130465), (1.0, 0.8427007929497149), (2.0, 0.9953222650189527), (3.0, 0.9999779095030014), (-1.0, -0.8427007929497149)] {
            assert!((super::erf(x) - e).abs() < 1e-13, "erf({x}) = {} vs {e}", super::erf(x));
        }
    }
}
