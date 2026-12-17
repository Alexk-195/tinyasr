//! Zapformer (`zapformer_v10`, causal) encoder for tinyasr.
//!
//! Shares the TZF weight format, SIMD `Linear` / `gemm` kernels, Fbank front-end, and TDT + LSTM
//! decoder/joiner with Zipformer2. Activations are row-major `t x channels`.
//!
//! "Causal" means the convolutions, the weighted means and the sequence norm only read past frames.
//! Attention is causal only at chunk granularity when streaming (`chunk_size > 0`: a frame sees its own
//! chunk and up to `left_chunks` earlier chunks). In full-context mode it is unmasked over the whole input.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
use crate::compat::{F32Ext, F64Ext};
use crate::kernels::{Linear, Packed, QuantF, Weight, exp, gemm, gemm_into, ln, map, sigmoid};
use crate::model::{Data, R, SHAPE, Tensors};
use crate::pool::{copy, give, zeros};

const FW: usize = 19; // frequency width after the 3 front-end 3x3 convolutions
const C3: usize = 128; // channels out of conv.5 / into ConvNeXt
const NUM_FREQS: usize = 64; // complex frequencies in the relative-position basis (cos and sin columns each)

/// Numerically stable softplus, `ln(1 + e^x)`, computed as `max(x, 0) + ln(1 + e^-|x|)`.
#[inline(always)]
fn softplus(x: f32) -> f32 {
    x.max(0.0) + ln(1.0 + exp(-x.abs()))
}

/// Swash(x) = 0.25 * softplus(4*x - 1.0) - 0.08 * x - 0.07831542, in place (the code literal is 0.078_315_42).
/// Used by the front-end convolutions and ConvNeXt; the attention and FFN blocks use SiLU.
fn swash(x: &mut [f32]) {
    map(x, |v| 0.25 * softplus(4.0 * v - 1.0) - 0.08 * v - 0.078_315_42);
}

/// SiLU(x) = x * sigmoid(x), in place.
fn silu(x: &mut [f32]) {
    map(x, |v| v * sigmoid(v));
}

#[inline(always)]
fn add(a: &mut [f32], b: &[f32]) {
    for (x, &y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

/// Row-major transpose: `x` is `rows x cols`, the result is `cols x rows`.
fn transpose_2d(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut y = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            y[c * rows + r] = x[r * cols + c];
        }
    }
    y
}

/// Depthwise tap accumulation: `a[c] = bias[c] + sum_k w_k[c] * x_k[c]`.
fn taps<'a>(a: &mut [f32], b: Option<&[f32]>, it: impl Iterator<Item = (&'a [f32], &'a [f32])>) {
    match b {
        Some(bias) => a.copy_from_slice(bias),
        None => a.fill(0.0),
    }
    for (w, x) in it {
        for ((o, &wi), &xi) in a.iter_mut().zip(w).zip(x) {
            *o += wi * xi;
        }
    }
}

// ---------------------------------------------------------------------------------------------- norms

/// RMS normalisation over each row of length `d`: `y = scale * x / sqrt(mean(x^2) + eps^2)`.
/// `scale` and `eps` are scalars from the file; `eps` is stored unsquared.
struct RmsNorm {
    scale: f32,
    eps2: f32,
}

impl RmsNorm {
    fn load(w: &mut Tensors, k: &str) -> R<Self> {
        let scale = w.scalar(&format!("{k}.scale"))?;
        let eps = w.scalar(&format!("{k}.eps"))?;
        if !scale.is_finite() || !eps.is_finite() {
            return Err(SHAPE);
        }
        // the 1e-12 floor keeps eps2 positive even when the file's eps is 0
        Ok(Self { scale, eps2: (eps * eps).max(1e-12) })
    }

    fn apply(&self, x: &mut [f32], d: usize) {
        let inv_d = 1.0 / d as f32;
        for row in x.chunks_exact_mut(d) {
            let mut s = 0.0f32;
            for &v in row.iter() {
                s += v * v;
            }
            let mult = self.scale / (s * inv_d + self.eps2).sqrt();
            for v in row.iter_mut() {
                *v *= mult;
            }
        }
    }
}

/// Causal sequence norm with a ballast prior. Frame `t` of a sequence is multiplied by
/// `scale * sqrt(L / S) + offset`, where `S = ballast_sum + sum of mean(x^2)` over frames `0..=t` and
/// `L = ballast_frames + t + 1`; that is `scale / RMS + offset` with the RMS taken over the ballast and the frames so far.
/// The running sums restart at the first frame of each `apply` call, so streamed output depends on the window start.
struct CausalSeqNorm {
    scale: f32,
    offset: f32,
    ballast_frames: f32,
    ballast_sum: f32,
}

impl CausalSeqNorm {
    fn load(w: &mut Tensors, k: &str) -> R<Self> {
        let scale = w.scalar(&format!("{k}.scale"))?;
        let offset = w.scalar(&format!("{k}.offset"))?;
        let ballast_rms = w.scalar(&format!("{k}.ballast_rms"))?;
        let bf_raw = w.scalar(&format!("{k}.ballast_frames"))?;
        if !scale.is_finite() || !offset.is_finite() || !ballast_rms.is_finite() || !bf_raw.is_finite() {
            return Err(SHAPE);
        }
        // the file stores the ballast length divided by 100 (sign ignored)
        let ballast_frames = 100.0 * bf_raw.abs();
        let ballast_sum = ballast_frames * ballast_rms * ballast_rms;
        Ok(Self { scale, offset, ballast_frames, ballast_sum })
    }

    fn apply(&self, x: &mut [f32], d: usize) {
        let inv_d = 1.0 / d as f32;
        let mut run = self.ballast_sum;
        for (t, row) in x.chunks_exact_mut(d).enumerate() {
            let mut s = 0.0f32;
            for &v in row.iter() {
                s += v * v;
            }
            run += s * inv_d;
            let len = self.ballast_frames + (t + 1) as f32;
            let mult = self.scale * (len / run.max(1e-12)).sqrt() + self.offset;
            for v in row.iter_mut() {
                *v *= mult;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------- frontend

/// Front end: three 3x3 convolutions (`c0`..`c2`, swash after each), a ConvNeXt block (depthwise 7x7 with
/// `dw_w`/`dw_b`, then `pw1`, swash, `pw2`, residual add of the conv output), and the output linear `out` to d0.
struct ZapEmbed {
    c0: Linear,     // 1 -> 16, 3x3 stride (1,1) pad (0,1)
    c1: Linear,     // 16 -> 64, 3x3 stride (2,2) pad (0,0)
    c2: Linear,     // 64 -> 128, 3x3 stride (1,2) pad (0,0)
    dw_w: Vec<f32>, // 7 x 7 x 128 (tap-major)
    dw_b: Vec<f32>,
    pw1: Linear,
    pw2: Linear,
    out: Linear, // input order (f, c) permuted at load from PyTorch's (c, f)
}

/// 3x3 convolution over a `t x f x CIN` buffer, implemented as im2col plus `lin`, then swash. Stride is `(st, sf)`
/// in (time, freq), frequency padding is `pf` (out-of-range taps read zeros), and `pad` zero rows are added at each
/// end in time. Returns `(buffer, t_out, f_out)`, with the buffer `(t_out + 2*pad) x f_out x n` and the `pad` rows
/// at the start and end left as zeros.
#[allow(clippy::too_many_arguments)]
fn conv3_swash<const CIN: usize>(
    x: &[f32],
    t: usize,
    f: usize,
    lin: &Linear,
    st: usize,
    sf: usize,
    pf: usize,
    pad: usize,
) -> (Vec<f32>, usize, usize) {
    let cin = CIN;
    let to = (t - 3) / st + 1;
    let fo = (f + 2 * pf - 3) / sf + 1;
    // output rows per parallel block: keeps each im2col buffer near 2^18 floats
    let tb = ((1 << 18) / (fo * 9 * cin)).max(1);
    let n = lin.n();
    let mut y = zeros((to + 2 * pad) * fo * n);
    crate::par::chunks_mut(&mut y[pad * fo * n..(pad + to) * fo * n], tb * fo * n, to * fo * 9 * cin * n, |blk, yo| {
        let (i0, nb) = (blk * tb, yo.len() / (fo * n));
        let mut col = zeros(nb * fo * 9 * cin);
        for i in i0..i0 + nb {
            for j in 0..fo {
                let row = &mut col[((i - i0) * fo + j) * 9 * cin..((i - i0) * fo + j + 1) * 9 * cin];
                for a in 0..3 {
                    for b in 0..3 {
                        let (tt, ff) = (i * st + a, (j * sf + b) as isize - pf as isize);
                        let d: &mut [f32; CIN] = (&mut row[(a * 3 + b) * cin..(a * 3 + b + 1) * cin]).try_into().unwrap();
                        *d = if ff >= 0 && (ff as usize) < f {
                            let s0 = (tt * f + ff as usize) * cin;
                            x[s0..s0 + cin].try_into().unwrap()
                        } else {
                            [0.0; CIN]
                        };
                    }
                }
            }
        }
        let mut yb = lin.apply(&col, nb * fo);
        swash(&mut yb);
        yo.copy_from_slice(&yb);
        give(col);
        give(yb);
    });
    (y, to, fo)
}

impl ZapEmbed {
    fn load(w: &mut Tensors, d0: usize) -> R<Self> {
        let (od, odata) = w.take("encoder_embed.out.weight")?;
        let ok = FW * C3;
        if od.first() != Some(&d0) || od[1..].iter().product::<usize>() != ok {
            return Err(SHAPE);
        }
        let perm = |p: usize| (p % C3) * FW + p / C3;
        let out_w = match odata {
            Data::Int(q) if q.per_row(ok) => Weight::I8(QuantF::new(d0, ok, |j, p| q.code(j, perm(p)), |j| q.scale(j, 0))),
            data => {
                let ow = data.f32(&od);
                let ow2: Vec<f32> = (0..d0 * ok).map(|i| ow[(i / ok) * ok + perm(i % ok)]).collect();
                Weight::F32(Packed::from_rows(&ow2, d0, ok))
            }
        };
        let pw1 = w.linear("encoder_embed.convnext.pointwise_conv1", true, None, C3)?;
        Ok(Self {
            c0: w.conv_linear("encoder_embed.conv.0", 16, 1)?,
            c1: w.conv_linear("encoder_embed.conv.3", 64, 16)?,
            c2: w.conv_linear("encoder_embed.conv.5", C3, 64)?,
            dw_w: transpose_2d(&w.vec("encoder_embed.convnext.depthwise_conv.weight", C3 * 49)?, C3, 49),
            dw_b: w.vec("encoder_embed.convnext.depthwise_conv.bias", C3)?,
            pw2: w.linear("encoder_embed.convnext.pointwise_conv2", true, Some(C3), pw1.n())?,
            pw1,
            out: Linear { w: out_w, b: Some(w.vec("encoder_embed.out.bias", d0)?) },
        })
    }

    /// Features (t x 80) -> (t' x d0), t' = (t - 7) / 2 (floor; needs t >= 7). The output is scaled by 0.15 and has
    /// no norm. The language vector is added by the caller, not here.
    fn forward(&self, feats: &[f32], t: usize) -> (Vec<f32>, usize) {
        let (x0, t0, f0) = conv3_swash::<1>(feats, t, 80, &self.c0, 1, 1, 1, 0);
        let (x1, t1, f1) = conv3_swash::<16>(&x0, t0, f0, &self.c1, 2, 2, 0, 0);
        give(x0);
        // ConvNeXt uses symmetric padding (3, 3) in time and freq.
        let (rows, tc, _) = conv3_swash::<64>(&x1, t1, f1, &self.c2, 1, 2, 0, 3);
        give(x1);

        let row = FW * C3;
        let tb = (128 / FW).max(1);
        let mut z = zeros(tc * row);
        let work = tc * FW * (2 * C3 * self.pw1.n() + 49 * C3);
        crate::par::chunks_mut(&mut z, tb * row, work, |blk, zo| {
            let (i0, nb) = (blk * tb, zo.len() / row);
            let mut y = zeros(nb * row);
            for i in i0..i0 + nb {
                for f in 0..FW {
                    let a = &mut y[(i - i0) * row + f * C3..(i - i0) * row + (f + 1) * C3];
                    // frequency taps outside 0..FW are zero padding (3 per side): only df in f0..f1 are summed
                    let (f0, f1) = (3usize.saturating_sub(f), 7.min(FW + 3 - f));
                    let tap = |dt: usize, df: usize| {
                        let ff = f + df - 3;
                        (
                            &self.dw_w[(dt * 7 + df) * C3..(dt * 7 + df + 1) * C3],
                            &rows[(i + dt) * row + ff * C3..(i + dt) * row + (ff + 1) * C3],
                        )
                    };
                    taps(a, Some(&self.dw_b), (0..7).flat_map(|dt| (f0..f1).map(move |df| (dt, df))).map(|(dt, df)| tap(dt, df)));
                }
            }
            let mut h = self.pw1.apply(&y, nb * FW);
            swash(&mut h);
            let mut zb = self.pw2.apply(&h, nb * FW);
            // residual: the conv output for these rows (the buffer starts with 3 zero pad rows)
            add(&mut zb, &rows[(3 + i0) * row..(3 + i0 + nb) * row]);
            zo.copy_from_slice(&zb);
            [y, h, zb].into_iter().for_each(give);
        });
        give(rows);

        let mut out = self.out.apply(&z, tc);
        give(z);
        // fixed output scale of the reference model
        for v in out.iter_mut() {
            *v *= 0.15;
        }
        (out, tc)
    }
}

// ---------------------------------------------------------------------------------------------- relpos basis

/// Relative-position basis for lags `-(t-1)..=(t-1)`; the lag unit is one frame of the sequence passed in.
/// Returns row-major `(2*t - 1) x (2 * NUM_FREQS)`. Row `idx` is lag `idx - (t - 1)` and holds `[re[0..64], im[0..64]]`.
/// Frequency `k` is `freqs[k] = pi * (e^a - 0.001)` with `a` log-spaced over `[ln 0.001, ln 1.001]`, in radians per
/// frame. So `freqs[0] = 0`, and the grid is dense at low frequencies. Each column is the transform of a triangular
/// spectral window peaked at `freqs[k]` (half-widths `wl[k]`, `wr[k]` reaching the neighbouring frequencies), divided
/// by its mean width `sf[k]`. Hence lag 0 is `(1, 0)`, which the `dt == 0` branch sets directly.
fn angular_freq_basis(t: usize) -> Vec<f32> {
    let low = 0.001f64;
    let lo = low.ln();
    let hi = (1.0 + low).ln();
    let mut freqs = [0.0f64; NUM_FREQS];
    for k in 1..NUM_FREQS {
        let a = lo + (hi - lo) * (k as f64) / ((NUM_FREQS - 1) as f64);
        freqs[k] = core::f64::consts::PI * (core::f64::consts::E.powf(a) - low);
    }
    let mut wl = [0.0f64; NUM_FREQS];
    let mut wr = [0.0f64; NUM_FREQS];
    let mut sf = [0.0f64; NUM_FREQS];
    for k in 0..NUM_FREQS {
        wl[k] = if k == 0 { freqs[1] - freqs[0] } else { freqs[k] - freqs[k - 1] };
        wr[k] = if k + 1 == NUM_FREQS { freqs[NUM_FREQS - 1] - freqs[NUM_FREQS - 2] } else { freqs[k + 1] - freqs[k] };
        sf[k] = 0.5 * (wl[k] + wr[k]);
    }

    let n_lags = 2 * t - 1;
    let nf2 = 2 * NUM_FREQS;
    let mut basis = vec![0.0f32; n_lags * nf2];
    for idx in 0..n_lags {
        let dt = (idx as isize - (t as isize - 1)) as f64;
        let row = &mut basis[idx * nf2..(idx + 1) * nf2];
        if dt == 0.0 {
            for k in 0..NUM_FREQS {
                row[k] = 1.0;
                row[NUM_FREQS + k] = 0.0;
            }
        } else {
            let t2 = dt * dt;
            for k in 0..NUM_FREQS {
                let c = freqs[k];
                let ang = c * dt;
                let ang_r = (c - wr[k]) * dt;
                let ang_l = (c + wl[k]) * dt;
                let inv_sf = 1.0 / sf[k];
                let re = ((ang.cos() - ang_r.cos()) / (wr[k] * t2) + (ang.cos() - ang_l.cos()) / (wl[k] * t2)) * inv_sf;
                let im = ((ang.sin() - ang_r.sin()) / (wr[k] * t2) + (ang.sin() - ang_l.sin()) / (wl[k] * t2)) * inv_sf;
                row[k] = re as f32;
                row[NUM_FREQS + k] = im as f32;
            }
        }
    }
    basis
}

// ---------------------------------------------------------------------------------------------- blocks

/// Feed-forward block `out_proj(SiLU(in_proj(x)))`. The caller adds the result to the residual.
struct ZapFfn {
    in_proj: Linear,
    out_proj: Linear, // ActivationAndLinear(SiLU)
}

impl ZapFfn {
    fn load(w: &mut Tensors, p: &str, dim: usize) -> R<Self> {
        let in_proj = w.linear(&format!("{p}.in_proj"), true, None, dim)?;
        let out_proj = w.linear(&format!("{p}.out_proj"), true, Some(dim), in_proj.n())?;
        Ok(Self { in_proj, out_proj })
    }

    fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut h = self.in_proj.apply(x, t);
        silu(&mut h);
        let y = self.out_proj.apply(&h, t);
        give(h);
        y
    }
}

/// Causal convolution module. `in_proj` gives a value half and a sigmoid gate. The value half goes through a causal
/// depthwise conv of length `kernel` (zero history at the start of the sequence) plus a per-channel causal running
/// mean, is multiplied by the gate, then SiLU and `out_proj`. `kernel` is the stack's `cnn_module_kernel`.
struct ZapConv {
    in_proj: Linear,
    dw_w: Vec<f32>, // kernel x dim (tap-major)
    wm_w: Vec<f32>, // per-channel weight of the causal running mean
    out_proj: Linear, // ActivationAndLinear(SiLU)
    dim: usize,
    kernel: usize,
}

impl ZapConv {
    fn load(w: &mut Tensors, p: &str, dim: usize, kernel: usize) -> R<Self> {
        Ok(Self {
            in_proj: w.linear(&format!("{p}.in_proj"), true, Some(2 * dim), dim)?,
            dw_w: transpose_2d(&w.vec(&format!("{p}.depthwise_conv.weight"), dim * kernel)?, dim, kernel),
            wm_w: w.vec(&format!("{p}.weighted_mean.weights"), dim)?,
            out_proj: w.linear(&format!("{p}.out_proj"), true, Some(dim), dim)?,
            dim,
            kernel,
        })
    }

    fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let d = self.dim;
        let k = self.kernel;
        let left_pad = k - 1;
        // fixed input scale of the reference model, applied before in_proj
        let mut xs = copy(x);
        for v in xs.iter_mut() {
            *v *= 3.0;
        }
        let xy = self.in_proj.apply(&xs, t);
        give(xs);

        // Split into the value half x_part and the sigmoid gate y_gate
        let mut x_part = zeros(t * d);
        let mut y_gate = zeros(t * d);
        for i in 0..t {
            let src = &xy[i * 2 * d..(i + 1) * 2 * d];
            x_part[i * d..(i + 1) * d].copy_from_slice(&src[..d]);
            let yg = &mut y_gate[i * d..(i + 1) * d];
            for c in 0..d {
                yg[c] = sigmoid(src[d + c]);
            }
        }
        give(xy);

        // Causal depthwise conv1d + causal weighted mean, then multiply by y_gate
        let mut h = zeros(t * d);
        let mut cumsum = vec![0.0f32; d];
        for i in 0..t {
            let cur = &x_part[i * d..(i + 1) * d];
            for c in 0..d {
                cumsum[c] += cur[c];
            }
            let inv_n = 1.0 / (i + 1) as f32;
            let dst = &mut h[i * d..(i + 1) * d];
            // tap j in 0..k reads time (i + j - left_pad); valid when i + j >= left_pad
            let j0 = left_pad.saturating_sub(i);
            taps(
                dst,
                None,
                (j0..k).map(|j| {
                    let ti = i + j - left_pad;
                    (&self.dw_w[j * d..(j + 1) * d], &x_part[ti * d..(ti + 1) * d])
                }),
            );
            let yg = &y_gate[i * d..(i + 1) * d];
            for c in 0..d {
                dst[c] = (dst[c] + cumsum[c] * inv_n * self.wm_w[c]) * yg[c];
            }
        }
        give(x_part);
        give(y_gate);

        silu(&mut h);
        let out = self.out_proj.apply(&h, t);
        give(h);
        out
    }
}

/// Multi-head relative-position attention with a value/gate branch and a causal weighted mean.
/// Q, K and the relative-position query P come from `qkp_in_proj(in_norm(x_qkp))`, laid out per frame as
/// `[Q | K | P]` (`heads*qd`, `heads*qd`, `heads*pd`). K is scaled by `1/sqrt(qd)`; P is not. The value/gate branch
/// reads `x_vg` with no norm; `vg_in_proj` gives `[V | v-gate | out-gate]` (`heads*vd` each), and V is multiplied
/// by sigmoid(v-gate). The output is `out_proj((attn + weighted_mean(V)) * sigmoid(out-gate))`.
struct ZapAttn {
    in_norm: RmsNorm,
    qkp_in_proj: Linear,
    rel_w: Vec<f32>, // (heads, pd, 2*NUM_FREQS) row-major: coefficients over the relative-position basis
    vg_in_proj: Linear,
    wm_w: Vec<f32>, // heads * vd
    out_proj: Linear,
    heads: usize,
    qd: usize,
    pd: usize,
    vd: usize,
}

impl ZapAttn {
    fn load(w: &mut Tensors, p: &str, dim: usize, heads: usize, qd: usize, pd: usize, vd: usize) -> R<Self> {
        let nf2 = 2 * NUM_FREQS;
        Ok(Self {
            in_norm: RmsNorm::load(w, &format!("{p}.in_norm"))?,
            qkp_in_proj: w.linear(&format!("{p}.qkp_in_proj"), true, Some(heads * (2 * qd + pd)), dim)?,
            rel_w: w.vec(&format!("{p}.rel_pos.weight"), heads * pd * nf2)?,
            vg_in_proj: w.linear(&format!("{p}.vg_in_proj"), true, Some(3 * heads * vd), dim)?,
            wm_w: w.vec(&format!("{p}.weighted_mean.weights"), heads * vd)?,
            out_proj: w.linear(&format!("{p}.out_proj"), true, Some(dim), heads * vd)?,
            heads,
            qd,
            pd,
            vd,
        })
    }

    /// `x_qkp`: the layer input before FF1 (t x dim), used for Q/K/P. `x_vg`: the input after FF1 (t x dim), used for
    /// V and the gates. Returns t x dim.
    fn forward(
        &self,
        x_qkp: &[f32],
        x_vg: &[f32],
        t: usize,
        dim: usize,
        basis: &[f32], // (2*t - 1) x (2*NUM_FREQS)
        chunk_s: usize, // 0 = full context, >0 = chunk size at this stack's rate
        left_chunks: usize, // left-context chunks a query may see (used only when chunk_s > 0)
    ) -> Vec<f32> {
        let (h, qd, pd, vd) = (self.heads, self.qd, self.pd, self.vd);
        let qdim = h * qd;
        let vdim = h * vd;
        let qkp_dim = 2 * qdim + h * pd;
        let nf2 = 2 * NUM_FREQS;
        let n_lags = 2 * t - 1;

        let mut xq = copy(x_qkp);
        self.in_norm.apply(&mut xq, dim);
        let qkp = self.qkp_in_proj.apply(&xq, t);
        give(xq);

        // Precompute rel_w_basis = rel_w @ basis.T: (h * pd) x n_lags
        // gemm(a (m x k), m, Packed(n x k), None) -> (m x n)
        let basis_p = Packed::from_rows(basis, n_lags, nf2);
        let rwb = gemm(&self.rel_w, h * pd, &basis_p, None);

        // Value & gates: vg_in_proj(x_vg) -> (t x 3*vdim)
        let vg = self.vg_in_proj.apply(x_vg, t);
        let mut v_all = zeros(t * vdim);
        let mut g_out = zeros(t * vdim);
        for i in 0..t {
            let src = &vg[i * 3 * vdim..(i + 1) * 3 * vdim];
            let vd_dst = &mut v_all[i * vdim..(i + 1) * vdim];
            let go_dst = &mut g_out[i * vdim..(i + 1) * vdim];
            for c in 0..vdim {
                vd_dst[c] = src[c] * sigmoid(src[vdim + c]);
                go_dst[c] = sigmoid(src[2 * vdim + c]);
            }
        }
        give(vg);

        // Causal weighted mean over gated v_all
        let mut wm = zeros(t * vdim);
        let mut cumsum = vec![0.0f32; vdim];
        for i in 0..t {
            let vrow = &v_all[i * vdim..(i + 1) * vdim];
            let wrow = &mut wm[i * vdim..(i + 1) * vdim];
            let inv_n = 1.0 / (i + 1) as f32;
            for c in 0..vdim {
                cumsum[c] += vrow[c];
                wrow[c] = cumsum[c] * inv_n * self.wm_w[c];
            }
        }

        // Per-head Q, K*scale, P, V -> attention -> out_v (t x vdim)
        let k_scale = 1.0 / (qd as f32).sqrt();
        let mut out_v = zeros(t * vdim);

        // Heads are independent; they run in parallel via par::chunks_mut, one head per slot of head_outs
        let mut head_outs = vec![vec![0.0f32; t * vd]; h];
        crate::par::chunks_mut(&mut head_outs, 1, h * t * t * (qd + vd), |hi, slice| {
            let out_h = &mut slice[0];
            let mut qh = zeros(t * qd);
            let mut kh = zeros(t * qd);
            let mut ph = zeros(t * pd);
            let mut vh = zeros(t * vd);
            for i in 0..t {
                let row = &qkp[i * qkp_dim..(i + 1) * qkp_dim];
                qh[i * qd..(i + 1) * qd].copy_from_slice(&row[hi * qd..(hi + 1) * qd]);
                let ks = &row[qdim + hi * qd..qdim + (hi + 1) * qd];
                let kd = &mut kh[i * qd..(i + 1) * qd];
                for c in 0..qd {
                    kd[c] = ks[c] * k_scale;
                }
                ph[i * pd..(i + 1) * pd].copy_from_slice(&row[2 * qdim + hi * pd..2 * qdim + (hi + 1) * pd]);
                vh[i * vd..(i + 1) * vd].copy_from_slice(&v_all[i * vdim + hi * vd..i * vdim + (hi + 1) * vd]);
            }

            // scores = qh @ kh^T: (t x t)
            let kh_p = Packed::from_rows(&kh, t, qd);
            let mut scores = gemm(&qh, t, &kh_p, None);

            // pos_all = ph @ rwb_h: ph is (t x pd), rwb_h is (pd x n_lags) -> transpose rwb_h to (n_lags x pd)
            let rwb_h = &rwb[hi * pd * n_lags..(hi + 1) * pd * n_lags];
            let rwb_ht = transpose_2d(rwb_h, pd, n_lags);
            let rwb_p = Packed::from_rows(&rwb_ht, n_lags, pd);
            let pos_all = gemm(&ph, t, &rwb_p, None);

            // Add the relative-position scores (read diagonally from pos_all: lag = key - query), mask keys outside
            // the chunk window when streaming, softmax each row
            for i in 0..t {
                let srow = &mut scores[i * t..(i + 1) * t];
                let prow = &pos_all[i * n_lags + (t - 1 - i)..i * n_lags + (t - 1 - i) + t];
                let (lo_j, hi_j) = if chunk_s > 0 {
                    let tc = i / chunk_s;
                    let lo_c = tc.saturating_sub(left_chunks);
                    (lo_c * chunk_s, ((tc + 1) * chunk_s).min(t))
                } else {
                    (0, t)
                };
                let mut mx = f32::NEG_INFINITY;
                for j in 0..t {
                    let mut v = srow[j] + prow[j];
                    // -1000 instead of -inf: exp(-1000 - max) underflows to 0 after the max shift
                    if j < lo_j || j >= hi_j {
                        v = -1000.0;
                    }
                    srow[j] = v;
                    if v > mx {
                        mx = v;
                    }
                }
                let mut sum = 0.0f32;
                for j in 0..t {
                    let e = exp(srow[j] - mx);
                    srow[j] = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                for j in 0..t {
                    srow[j] *= inv;
                }
            }

            // out_h = scores (t x t) @ vh (t x vd) -> gemm needs vh^T (vd x t)
            let vht = transpose_2d(&vh, t, vd);
            let vht_p = Packed::from_rows(&vht, vd, t);
            gemm_into(&scores, t, &vht_p, None, out_h);

            [qh, kh, ph, vh, scores, pos_all].into_iter().for_each(give);
        });

        for hi in 0..h {
            let oh = &head_outs[hi];
            for i in 0..t {
                out_v[i * vdim + hi * vd..i * vdim + (hi + 1) * vd].copy_from_slice(&oh[i * vd..(i + 1) * vd]);
            }
        }
        give(qkp);
        give(rwb);
        give(v_all);

        // attention output plus causal weighted mean, times the output gate
        for i in 0..t * vdim {
            out_v[i] = (out_v[i] + wm[i]) * g_out[i];
        }
        give(wm);
        give(g_out);

        let y = self.out_proj.apply(&out_v, t);
        give(out_v);
        y
    }
}

/// One Zapformer layer: FF1, attention, then (only when the stack has a conv module) conv and FF2. The block sum is
/// mixed with the input as `src_orig + 0.25 * delta`, then `CausalSeqNorm` and a clamp to [-5, 5] are applied.
struct ZapLayer {
    ff1: ZapFfn,
    attn: ZapAttn,
    conv: Option<ZapConv>,
    ff2: Option<ZapFfn>,
    norm: CausalSeqNorm,
}

impl ZapLayer {
    /// Updates `src` (t x dim) in place. `basis` is from `angular_freq_basis(t)`; `chunk_s` and `left_chunks` are
    /// passed to the attention as in `ZapAttn::forward`.
    fn forward(
        &self,
        src: &mut [f32],
        t: usize,
        dim: usize,
        basis: &[f32],
        chunk_s: usize,
        left_chunks: usize,
    ) {
        let src_orig = copy(src);

        // ff1
        let f1 = self.ff1.forward(src, t);
        add(src, &f1);
        give(f1);

        // self_attn(src_pre_ff1 = src_orig, src)
        let sa = self.attn.forward(&src_orig, src, t, dim, basis, chunk_s, left_chunks);
        add(src, &sa);
        give(sa);

        // optional conv + ff2
        if let Some(conv) = &self.conv {
            let cv = conv.forward(src, t);
            add(src, &cv);
            give(cv);
            if let Some(ff2) = &self.ff2 {
                let f2 = ff2.forward(src, t);
                add(src, &f2);
                give(f2);
            }
        }

        // src = src_orig + 0.25 * (src - src_orig)
        for (s, &o) in src.iter_mut().zip(&src_orig) {
            *s = o + 0.25 * (*s - o);
        }
        give(src_orig);

        self.norm.apply(src, dim);
        for v in src.iter_mut() {
            *v = v.clamp(-5.0, 5.0);
        }
    }
}

/// One stack at downsampling `ds`. `x_full` (t_pad x d0) is viewed as t x (d0*ds) and projected to `dim` by `proj`.
/// The layers run on that projection (scaled by `input_scale`). Their outputs are summed with `residual_scales`
/// into a bypass, which `proj_t` maps back up to d0*ds and adds to the stack input.
struct ZapStack {
    ds: usize,
    dim: usize,
    proj: Linear,   // (dim x d0*ds)
    proj_t: Linear, // (d0*ds x dim): transpose of proj, not a separate tensor in the file
    input_scale: f32,
    residual_scales: Vec<f32>, // nl + 1: bypass weight of the projected input, then one per layer output
    layers: Vec<ZapLayer>,
}

impl ZapStack {
    /// Adds this stack's output to `x_full` (t_pad x d0, in place). `chunk_size` is in 50 Hz frames (0 = full context)
    /// and `left_chunks` is the number of left-context chunks. `encode` pads `t_pad` to a multiple of `ds_max`.
    fn forward(&self, x_full: &mut [f32], t_pad: usize, d0: usize, chunk_size: usize, left_chunks: usize) {
        let t = t_pad / self.ds;
        let full_dim = d0 * self.ds;
        let dim = self.dim;
        // chunk size at this stack's rate, floored. Below ds the chunk mask is silently disabled (full context).
        let chunk_s = if chunk_size >= self.ds { chunk_size / self.ds } else { 0 };

        // Zero-copy downsample_by: x_full (t_pad x d0) is ALREADY row-major (t x (ds * d0))!
        let mut src = self.proj.apply(x_full, t);
        let mut bypass = vec![0.0f32; t * dim];
        let r0 = self.residual_scales[0];
        let isc = self.input_scale;
        // the bypass keeps the unscaled projection; the layers see it multiplied by input_scale
        for i in 0..t * dim {
            bypass[i] = r0 * src[i];
            src[i] *= isc;
        }

        let basis = angular_freq_basis(t);
        for (l, layer) in self.layers.iter().enumerate() {
            layer.forward(&mut src, t, dim, &basis, chunk_s, left_chunks);
            let rl = self.residual_scales[l + 1];
            for (b, &s) in bypass.iter_mut().zip(&src) {
                *b += rl * s;
            }
        }
        give(src);

        let delta = self.proj_t.apply(&bypass, t);
        debug_assert_eq!(delta.len(), t * full_dim);
        add(x_full, &delta);
        give(delta);
        // Zero-copy upsample_by: x_full is back to (t_pad x d0)!
    }
}

// ---------------------------------------------------------------------------------------------- encoder

/// Zapformer encoder: 50 Hz fbank features in, frames of `enc_dim` out at 100 / (2 * out_ds) Hz (25 Hz for out_ds = 2).
/// Built with `load`; `encode` is the only entry point, called by `Model::encode_full` and by the streaming path.
pub struct ZapEncoder {
    embed: ZapEmbed,
    stacks: Vec<ZapStack>,
    out_norm: RmsNorm,
    /// Front-end width and the width of the stack input rows (`encoder_dim.0`).
    pub d0: usize,
    /// Output frame width, `d0 * out_ds`.
    pub enc_dim: usize,
    /// Largest stack downsampling factor; `encode` pads the input to a multiple of it.
    ds_max: usize,
    /// Final output downsampling; each output frame is `out_ds` consecutive d0-wide rows.
    out_ds: usize,
}

impl ZapEncoder {
    /// Reads the config (`n_stacks`, `encoder_dim.{s}`, `num_encoder_layers.{s}`, `downsampling_factor.{s}`,
    /// `num_heads.{s}`, `query_head_dim.{s}`, `value_head_dim.{s}`, `pos_head_dim.{s}`, `cnn_module_kernel.{s}`;
    /// `output_downsampling_factor` defaults to 2) and the tensors under `encoder_embed.*`, `encoder.encoders.{s}.*`
    /// and `encoder.out_norm`. A stack with `cnn_module_kernel` 0 has no conv module and no FF2.
    pub(crate) fn load(w: &mut Tensors) -> R<Self> {
        let ns = w.c("n_stacks", 1, 16)?;
        let d0 = w.c("encoder_dim.0", 4, 4096)?;
        let out_ds = if w.cfg.contains_key("output_downsampling_factor") {
            w.c("output_downsampling_factor", 1, 16)?
        } else {
            2
        };
        let enc_dim = d0.checked_mul(out_ds).ok_or(SHAPE)?;

        let mut stacks = Vec::with_capacity(ns);
        let mut ds_max = 1usize;
        for s in 0..ns {
            let g = |w: &Tensors, k: &str, lo, hi| w.c(&format!("{k}.{s}"), lo, hi);
            let dim = g(w, "encoder_dim", 4, 4096)?;
            let nl = g(w, "num_encoder_layers", 1, 64)?;
            let ds = g(w, "downsampling_factor", 1, 64)?;
            let heads = g(w, "num_heads", 1, 64)?;
            let qd = g(w, "query_head_dim", 1, 1024)?;
            let vd = g(w, "value_head_dim", 1, 1024)?;
            let pd = g(w, "pos_head_dim", 1, 1024)?;
            let kernel = g(w, "cnn_module_kernel", 0, 255)?;
            ds_max = ds_max.max(ds);

            let base = format!("encoder.encoders.{s}");
            let full_dim = d0.checked_mul(ds).ok_or(SHAPE)?;
            // Load proj.weight once as f32 (or dequantized) and pack BOTH proj and proj_t
            let (pd_dims, pdata) = w.take(&format!("{base}.proj.weight"))?;
            if pd_dims.first() != Some(&dim) || pd_dims[1..].iter().product::<usize>() != full_dim {
                return Err(SHAPE);
            }
            let pw_f32 = pdata.f32(&pd_dims);
            let pwt_f32 = transpose_2d(&pw_f32, dim, full_dim);
            let proj = Linear { w: Weight::F32(Packed::from_rows(&pw_f32, dim, full_dim)), b: None };
            let proj_t = Linear { w: Weight::F32(Packed::from_rows(&pwt_f32, full_dim, dim)), b: None };

            let input_scale = w.scalar(&format!("{base}.input_scale"))?;
            if !input_scale.is_finite() {
                return Err(SHAPE);
            }
            let residual_scales = w.vec(&format!("{base}.residual_scales"), nl + 1)?;

            let mut layers = Vec::with_capacity(nl);
            for l in 0..nl {
                let p = format!("{base}.layers.{l}");
                let ff1 = ZapFfn::load(w, &format!("{p}.feed_forward1"), dim)?;
                let attn = ZapAttn::load(w, &format!("{p}.self_attn"), dim, heads, qd, pd, vd)?;
                let (conv, ff2) = if kernel > 0 {
                    (
                        Some(ZapConv::load(w, &format!("{p}.conv_module"), dim, kernel)?),
                        Some(ZapFfn::load(w, &format!("{p}.feed_forward2"), dim)?),
                    )
                } else {
                    (None, None)
                };
                let norm = CausalSeqNorm::load(w, &format!("{p}.norm"))?;
                layers.push(ZapLayer { ff1, attn, conv, ff2, norm });
            }

            stacks.push(ZapStack { ds, dim, proj, proj_t, input_scale, residual_scales, layers });
        }

        if ds_max % out_ds != 0 {
            return Err(SHAPE);
        }
        // Every stack's factor must divide ds_max: `encode` pads to a multiple of ds_max and each stack reshapes by its own
        // ds, so a mixed set (e.g. 2 and 3) would misalign silently.
        if stacks.iter().any(|s| ds_max % s.ds != 0) {
            return Err(SHAPE);
        }
        let out_norm = RmsNorm::load(w, "encoder.out_norm")?;
        let embed = ZapEmbed::load(w, d0)?;

        Ok(Self { embed, stacks, out_norm, d0, enc_dim, ds_max, out_ds })
    }

    /// Encode fbank features `(t x 80)` -> `(t_out x enc_dim)`, with `t_out = ceil(t' / out_ds)` and `t' = (t - 7) / 2`.
    /// Returns an empty result for `t < 9` (7 and 8 would give no frames anyway), a short `feats`, or a `lang_vec` not `d0` long.
    /// `chunk_size == 0` runs full-context. `chunk_size > 0` runs chunk-causal attention, with `chunk_size` and
    /// `left_frames` both in 50 Hz frames, so `left_frames / chunk_size` chunks of left context.
    pub fn encode(&self, feats: &[f32], t: usize, lang_vec: &[f32], chunk_size: usize, left_frames: usize) -> (Vec<f32>, usize) {
        // t < 9, not 7: t = 7 or 8 leaves 2 rows after the first two convolutions, and the third (`t - 3` in `conv3_swash`)
        // underflowed (panic in debug, a huge allocation in release) before the `tc == 0` check could return. 9 is the first t with tc >= 1.
        if t < 9 || feats.len() < t * 80 || lang_vec.len() != self.d0 {
            return (Vec::new(), 0);
        }
        let (mut e, tc) = self.embed.forward(feats, t);
        if tc == 0 {
            return (Vec::new(), 0);
        }
        let d0 = self.d0;
        e.chunks_exact_mut(d0).for_each(|r| add(r, lang_vec));

        // Pad to multiple of ds_max by repeating the last frame. The padded rows are not masked and take part in attention.
        let t_pad = tc.div_ceil(self.ds_max) * self.ds_max;
        if t_pad > tc {
            let last = e[(tc - 1) * d0..tc * d0].to_vec();
            e.resize(t_pad * d0, 0.0);
            for i in tc..t_pad {
                e[i * d0..(i + 1) * d0].copy_from_slice(&last);
            }
        }

        let left_chunks = if chunk_size > 0 { left_frames / chunk_size } else { 0 };
        for st in &self.stacks {
            st.forward(&mut e, t_pad, d0, chunk_size, left_chunks);
        }

        // Output downsample_by(out_ds) + truncate to ceil(tc / out_ds) + out_norm
        let t_out = tc.div_ceil(self.out_ds);
        let enc_dim = self.enc_dim;
        e.truncate(t_out * enc_dim);
        self.out_norm.apply(&mut e, enc_dim);
        (e, t_out)
    }
}
