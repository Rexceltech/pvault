//! Pure-Rust `State3Di-v2` Wider Heteroscedastic VQ-VAE Trainer (`18 -> 64 -> 64 -> D -> 20 centroids`)
//! with `AdamW`, Cosine LR Decay, EMA Codebook Updates, and Unbiased Half-Bit Log-Odds Substitution
//! Matrix Compiler (`pvault_3d_train::vqvae`).

use super::{Compiled3DiCodebook, HomologousDescriptorPair, SplitMix64};
pub use pvault_3d::state3di::Z_CLAMP;
use pvault_3d::state3di::encode_descriptor_with_transposed_weights;
use pvault_3d::state3di_weights::{
    AlignedTransposedVqVaeWeights, DEFAULT_3DI_VQVAE_WEIGHTS, NUM_3DI_FEATURES, VQVAE_HIDDEN_DIM,
    VQVAE_LATENT_DIM, VQVAE_NUM_CENTROIDS, VqVaeEncoderWeights,
};
use rayon::prelude::*;

/// Cohesive hyperparameter configuration for `State3Di-v2` heteroscedastic VQ-VAE training.
#[derive(Copy, Clone, Debug)]
pub struct VqVaeTrainHyperparams {
    pub batch_size: usize,
    pub warmup_steps: usize,
    pub vq_steps: usize,
    pub peak_lr: f32,
    pub min_lr: f32,
    pub commitment_beta: f32,
    pub ema_gamma: f32,
    pub adam_beta1: f32,
    pub adam_beta2: f32,
    pub adam_eps: f32,
    pub weight_decay: f32,
}

impl Default for VqVaeTrainHyperparams {
    fn default() -> Self {
        Self {
            batch_size: 512,
            warmup_steps: 1_000,
            vq_steps: 11_000,
            peak_lr: 2.0e-3,
            min_lr: 1.0e-4,
            commitment_beta: 0.25,
            ema_gamma: 0.99,
            adam_beta1: 0.9,
            adam_beta2: 0.999,
            adam_eps: 1.0e-8,
            weight_decay: 1.0e-4,
        }
    }
}

#[inline]
fn standardize_descriptor(
    raw: &[f32; NUM_3DI_FEATURES],
    mean: &[f32; NUM_3DI_FEATURES],
    inv_std: &[f32; NUM_3DI_FEATURES],
) -> [f32; NUM_3DI_FEATURES] {
    let mut out = [0.0f32; NUM_3DI_FEATURES];
    for k in 0..NUM_3DI_FEATURES {
        let v = (raw[k] - mean[k]) * inv_std[k];
        out[k] = if v.is_finite() {
            v.clamp(-Z_CLAMP, Z_CLAMP)
        } else {
            0.0
        };
    }
    out
}

/// Full trainable heteroscedastic VQ-VAE model (`Encoder 18->64->64->D` + `Codebook 20xD` +
/// `Decoder D->64->64->(18 mu, 18 log_var)`) matching van Kempen et al. (2024) Eq. 3.
struct TrainableVqVae {
    weights: VqVaeEncoderWeights,
    dec_w1: [[f32; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM],
    dec_b1: [f32; VQVAE_HIDDEN_DIM],
    dec_w2: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
    dec_b2: [f32; VQVAE_HIDDEN_DIM],
    dec_w3_mu: [[f32; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES],
    dec_b3_mu: [f32; NUM_3DI_FEATURES],
    dec_w3_lv: [[f32; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES],
    dec_b3_lv: [f32; NUM_3DI_FEATURES],
    ema_count: [f32; VQVAE_NUM_CENTROIDS],
    ema_sum: [[f32; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS],
}

fn fill_he_matrix<const ROWS: usize, const COLS: usize>(
    mat: &mut [[f32; COLS]; ROWS],
    scale: f32,
    rng: &mut SplitMix64,
) {
    for row in mat.iter_mut() {
        for slot in row.iter_mut() {
            *slot = rng.next_f32_signed() * scale;
        }
    }
}

impl TrainableVqVae {
    fn new_boxed(
        seed: u64,
        feature_mean: [f32; NUM_3DI_FEATURES],
        feature_inv_std: [f32; NUM_3DI_FEATURES],
    ) -> Box<Self> {
        let mut rng = SplitMix64::new(seed);
        let scale_in = (2.0 / (NUM_3DI_FEATURES as f32)).sqrt();
        let scale_hid = (2.0 / (VQVAE_HIDDEN_DIM as f32)).sqrt();
        let scale_lat = (2.0 / (VQVAE_LATENT_DIM as f32)).sqrt();

        let mut model = Box::new(Self {
            weights: VqVaeEncoderWeights {
                feature_mean,
                feature_inv_std,
                w1: [[0.0; NUM_3DI_FEATURES]; VQVAE_HIDDEN_DIM],
                b1: [0.02; VQVAE_HIDDEN_DIM],
                w2: [[0.0; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
                b2: [0.02; VQVAE_HIDDEN_DIM],
                w3: [[0.0; VQVAE_HIDDEN_DIM]; VQVAE_LATENT_DIM],
                b3: [0.0; VQVAE_LATENT_DIM],
                centroids: [[0.0; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS],
            },
            dec_w1: [[0.0; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM],
            dec_b1: [0.02; VQVAE_HIDDEN_DIM],
            dec_w2: [[0.0; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
            dec_b2: [0.02; VQVAE_HIDDEN_DIM],
            dec_w3_mu: [[0.0; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES],
            dec_b3_mu: [0.0; NUM_3DI_FEATURES],
            dec_w3_lv: [[0.0; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES],
            dec_b3_lv: [0.0; NUM_3DI_FEATURES],
            ema_count: [10.0; VQVAE_NUM_CENTROIDS],
            ema_sum: [[0.0; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS],
        });

        fill_he_matrix(&mut model.weights.w1, scale_in, &mut rng);
        fill_he_matrix(&mut model.weights.w2, scale_hid, &mut rng);
        fill_he_matrix(&mut model.weights.w3, scale_hid * 0.7, &mut rng);
        fill_he_matrix(&mut model.dec_w1, scale_lat, &mut rng);
        fill_he_matrix(&mut model.dec_w2, scale_hid, &mut rng);
        fill_he_matrix(&mut model.dec_w3_mu, scale_hid * 0.7, &mut rng);
        fill_he_matrix(&mut model.dec_w3_lv, scale_hid * 0.25, &mut rng);
        model
    }

    #[inline]
    fn forward_encoder(
        &self,
        x_norm: &[f32; NUM_3DI_FEATURES],
    ) -> (
        [f32; VQVAE_HIDDEN_DIM],
        [f32; VQVAE_HIDDEN_DIM],
        [f32; VQVAE_LATENT_DIM],
    ) {
        let mut h1 = [0.0f32; VQVAE_HIDDEN_DIM];
        for ((dst, row), &bias) in h1
            .iter_mut()
            .zip(self.weights.w1.iter())
            .zip(self.weights.b1.iter())
        {
            let mut acc = bias;
            for (&w, &x) in row.iter().zip(x_norm.iter()) {
                acc = w.mul_add(x, acc);
            }
            *dst = acc.max(0.0);
        }
        let mut h2 = [0.0f32; VQVAE_HIDDEN_DIM];
        for ((dst, row), &bias) in h2
            .iter_mut()
            .zip(self.weights.w2.iter())
            .zip(self.weights.b2.iter())
        {
            let mut acc = bias;
            for (&w, &x) in row.iter().zip(h1.iter()) {
                acc = w.mul_add(x, acc);
            }
            *dst = acc.max(0.0);
        }
        let mut z = [0.0f32; VQVAE_LATENT_DIM];
        for ((dst, row), &bias) in z
            .iter_mut()
            .zip(self.weights.w3.iter())
            .zip(self.weights.b3.iter())
        {
            let mut acc = bias;
            for (&w, &x) in row.iter().zip(h2.iter()) {
                acc = w.mul_add(x, acc);
            }
            *dst = acc;
        }
        (h1, h2, z)
    }

    #[inline]
    fn forward_decoder(
        &self,
        z_in: &[f32; VQVAE_LATENT_DIM],
    ) -> (
        [f32; VQVAE_HIDDEN_DIM],
        [f32; VQVAE_HIDDEN_DIM],
        [f32; NUM_3DI_FEATURES],
        [f32; NUM_3DI_FEATURES],
    ) {
        let mut dh1 = [0.0f32; VQVAE_HIDDEN_DIM];
        for ((dst, row), &bias) in dh1
            .iter_mut()
            .zip(self.dec_w1.iter())
            .zip(self.dec_b1.iter())
        {
            let mut acc = bias;
            for (&w, &x) in row.iter().zip(z_in.iter()) {
                acc = w.mul_add(x, acc);
            }
            *dst = acc.max(0.0);
        }
        let mut dh2 = [0.0f32; VQVAE_HIDDEN_DIM];
        for ((dst, row), &bias) in dh2
            .iter_mut()
            .zip(self.dec_w2.iter())
            .zip(self.dec_b2.iter())
        {
            let mut acc = bias;
            for (&w, &x) in row.iter().zip(dh1.iter()) {
                acc = w.mul_add(x, acc);
            }
            *dst = acc.max(0.0);
        }
        let mut mu = [0.0f32; NUM_3DI_FEATURES];
        let mut log_var = [0.0f32; NUM_3DI_FEATURES];
        for (((dst_mu, row_mu), &b_mu), ((dst_lv, row_lv), &b_lv)) in mu
            .iter_mut()
            .zip(self.dec_w3_mu.iter())
            .zip(self.dec_b3_mu.iter())
            .zip(
                log_var
                    .iter_mut()
                    .zip(self.dec_w3_lv.iter())
                    .zip(self.dec_b3_lv.iter()),
            )
        {
            let mut acc_mu = b_mu;
            let mut acc_lv = b_lv;
            for ((&wm, &wl), &x) in row_mu.iter().zip(row_lv.iter()).zip(dh2.iter()) {
                acc_mu = wm.mul_add(x, acc_mu);
                acc_lv = wl.mul_add(x, acc_lv);
            }
            *dst_mu = acc_mu;
            *dst_lv = acc_lv;
        }
        (dh1, dh2, mu, log_var)
    }

    #[inline]
    fn nearest_centroid(
        &self,
        z: &[f32; VQVAE_LATENT_DIM],
    ) -> (usize, [f32; VQVAE_LATENT_DIM], f32) {
        let mut best_k = 0usize;
        let mut best_d2 = f32::MAX;
        for (k, c) in self.weights.centroids.iter().enumerate() {
            let mut dist2 = 0.0f32;
            for (&zv, &cv) in z.iter().zip(c.iter()) {
                let d = zv - cv;
                dist2 = d.mul_add(d, dist2);
            }
            if dist2 < best_d2 {
                best_d2 = dist2;
                best_k = k;
            }
        }
        (best_k, self.weights.centroids[best_k], best_d2)
    }

    fn init_kmeans_plus_plus(&mut self, corpus: &[HomologousDescriptorPair], seed: u64) {
        let mut rng = SplitMix64::new(seed ^ 0xA5A5_5A5A_F0F0_0F0F);
        let sample_count = corpus.len().min(32_768);
        if sample_count == 0 {
            return;
        }
        let step = corpus.len() / sample_count;
        let mut latents = Vec::with_capacity(sample_count);
        for idx in 0..sample_count {
            let u_norm = standardize_descriptor(
                &corpus[idx * step].u.0,
                &self.weights.feature_mean,
                &self.weights.feature_inv_std,
            );
            let (_, _, z) = self.forward_encoder(&u_norm);
            latents.push(z);
        }

        self.weights.centroids[0] = latents[rng.next_usize(latents.len())];
        let mut min_dist_sq = vec![f32::MAX; latents.len()];

        for k in 1..VQVAE_NUM_CENTROIDS {
            let prev_c = self.weights.centroids[k - 1];
            let mut sum_d2 = 0.0f64;
            for (z, d2_slot) in latents.iter().zip(min_dist_sq.iter_mut()) {
                let mut dist2 = 0.0f32;
                for (&zv, &cv) in z.iter().zip(prev_c.iter()) {
                    let d = zv - cv;
                    dist2 = d.mul_add(d, dist2);
                }
                if dist2 < *d2_slot {
                    *d2_slot = dist2;
                }
                sum_d2 += f64::from(*d2_slot);
            }
            if sum_d2 <= 1e-12 {
                self.weights.centroids[k] = latents[rng.next_usize(latents.len())];
                continue;
            }
            #[expect(
                clippy::cast_precision_loss,
                reason = "53-bit mantissa random threshold in [0, sum_d2)"
            )]
            let threshold = ((rng.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)) * sum_d2;
            let mut acc = 0.0f64;
            let mut chosen = latents.len() - 1;
            for (idx, &d2) in min_dist_sq.iter().enumerate() {
                acc += f64::from(d2);
                if acc >= threshold {
                    chosen = idx;
                    break;
                }
            }
            self.weights.centroids[k] = latents[chosen];
        }

        for _ in 0..12 {
            let mut counts = [0u32; VQVAE_NUM_CENTROIDS];
            let mut sums = [[0.0f64; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS];
            for z in &latents {
                let (k, _, _) = self.nearest_centroid(z);
                counts[k] += 1;
                for (s_slot, &zv) in sums[k].iter_mut().zip(z.iter()) {
                    *s_slot += f64::from(zv);
                }
            }
            for k in 0..VQVAE_NUM_CENTROIDS {
                if counts[k] > 0 {
                    let inv = 1.0 / f64::from(counts[k]);
                    for (c_slot, &s_val) in self.weights.centroids[k].iter_mut().zip(sums[k].iter())
                    {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "Latent centroid coordinate fits in f32"
                        )]
                        {
                            *c_slot = (s_val * inv) as f32;
                        }
                    }
                }
            }
        }

        for k in 0..VQVAE_NUM_CENTROIDS {
            self.ema_count[k] = 20.0;
            for d in 0..VQVAE_LATENT_DIM {
                self.ema_sum[k][d] = self.weights.centroids[k][d] * 20.0;
            }
        }
    }

    fn update_ema_and_revive_dead_centroids(
        &mut self,
        batch_counts: &[f32; VQVAE_NUM_CENTROIDS],
        batch_sums: &[[f32; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS],
        ema_gamma: f32,
        rng: &mut SplitMix64,
    ) {
        let one_minus = 1.0 - ema_gamma;
        for k in 0..VQVAE_NUM_CENTROIDS {
            self.ema_count[k] = ema_gamma * self.ema_count[k] + one_minus * batch_counts[k];
            let inv_count = 1.0 / self.ema_count[k].max(1e-3);
            for ((ema_s, &b_s), c_slot) in self.ema_sum[k]
                .iter_mut()
                .zip(batch_sums[k].iter())
                .zip(self.weights.centroids[k].iter_mut())
            {
                *ema_s = ema_gamma * (*ema_s) + one_minus * b_s;
                *c_slot = (*ema_s) * inv_count;
            }
        }
        for k in 0..VQVAE_NUM_CENTROIDS {
            if self.ema_count[k] < 1.0 {
                let mut max_k = 0usize;
                for m in 1..VQVAE_NUM_CENTROIDS {
                    if self.ema_count[m] > self.ema_count[max_k] {
                        max_k = m;
                    }
                }
                if self.ema_count[max_k] > 8.0 && k != max_k {
                    let half_n = 0.5 * self.ema_count[max_k];
                    self.ema_count[max_k] = half_n;
                    self.ema_count[k] = half_n;
                    for d in 0..VQVAE_LATENT_DIM {
                        let jitter = rng.next_f32_signed() * 0.08;
                        let base_c = self.weights.centroids[max_k][d];
                        self.weights.centroids[k][d] = base_c + jitter;
                        self.weights.centroids[max_k][d] = base_c - jitter;
                        self.ema_sum[k][d] = self.weights.centroids[k][d] * half_n;
                        self.ema_sum[max_k][d] = self.weights.centroids[max_k][d] * half_n;
                    }
                }
            }
        }
    }
}

/// Dense gradient / moment buffer matching all trainable encoder + heteroscedastic decoder tensors.
#[derive(Clone)]
struct ParamTensorSet {
    w1: [[f32; NUM_3DI_FEATURES]; VQVAE_HIDDEN_DIM],
    b1: [f32; VQVAE_HIDDEN_DIM],
    w2: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
    b2: [f32; VQVAE_HIDDEN_DIM],
    w3: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_LATENT_DIM],
    b3: [f32; VQVAE_LATENT_DIM],
    dw1: [[f32; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM],
    db1: [f32; VQVAE_HIDDEN_DIM],
    dw2: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
    db2: [f32; VQVAE_HIDDEN_DIM],
    dw3_mu: [[f32; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES],
    db3_mu: [f32; NUM_3DI_FEATURES],
    dw3_lv: [[f32; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES],
    db3_lv: [f32; NUM_3DI_FEATURES],
}

impl ParamTensorSet {
    fn new_zeroed_box() -> Box<Self> {
        Box::new(Self {
            w1: [[0.0; NUM_3DI_FEATURES]; VQVAE_HIDDEN_DIM],
            b1: [0.0; VQVAE_HIDDEN_DIM],
            w2: [[0.0; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
            b2: [0.0; VQVAE_HIDDEN_DIM],
            w3: [[0.0; VQVAE_HIDDEN_DIM]; VQVAE_LATENT_DIM],
            b3: [0.0; VQVAE_LATENT_DIM],
            dw1: [[0.0; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM],
            db1: [0.0; VQVAE_HIDDEN_DIM],
            dw2: [[0.0; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
            db2: [0.0; VQVAE_HIDDEN_DIM],
            dw3_mu: [[0.0; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES],
            db3_mu: [0.0; NUM_3DI_FEATURES],
            dw3_lv: [[0.0; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES],
            db3_lv: [0.0; NUM_3DI_FEATURES],
        })
    }

    fn zero(&mut self) {
        for r in &mut self.w1 {
            r.fill(0.0);
        }
        self.b1.fill(0.0);
        for r in &mut self.w2 {
            r.fill(0.0);
        }
        self.b2.fill(0.0);
        for r in &mut self.w3 {
            r.fill(0.0);
        }
        self.b3.fill(0.0);
        for r in &mut self.dw1 {
            r.fill(0.0);
        }
        self.db1.fill(0.0);
        for r in &mut self.dw2 {
            r.fill(0.0);
        }
        self.db2.fill(0.0);
        for r in &mut self.dw3_mu {
            r.fill(0.0);
        }
        self.db3_mu.fill(0.0);
        for r in &mut self.dw3_lv {
            r.fill(0.0);
        }
        self.db3_lv.fill(0.0);
    }
}

struct AdamStepParams {
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    inv_bias1: f32,
    inv_bias2: f32,
    inv_batch: f32,
    weight_decay: f32,
}

#[inline]
fn adamw_update_slice(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    st: &AdamStepParams,
    apply_wd: bool,
) {
    let one_m_b1 = 1.0 - st.beta1;
    let one_m_b2 = 1.0 - st.beta2;
    let wd_scale = if apply_wd {
        1.0 - st.lr * st.weight_decay
    } else {
        1.0
    };
    for (((p, &g_raw), m_s), v_s) in params
        .iter_mut()
        .zip(grads.iter())
        .zip(m.iter_mut())
        .zip(v.iter_mut())
    {
        let g = (g_raw * st.inv_batch).clamp(-5.0, 5.0);
        *m_s = st.beta1 * (*m_s) + one_m_b1 * g;
        *v_s = st.beta2 * (*v_s) + one_m_b2 * g * g;
        let m_hat = (*m_s) * st.inv_bias1;
        let v_hat = (*v_s) * st.inv_bias2;
        *p = (*p) * wd_scale - st.lr * m_hat / (v_hat.sqrt() + st.eps);
    }
}

#[inline]
fn adamw_update_matrix<const ROWS: usize, const COLS: usize>(
    params: &mut [[f32; COLS]; ROWS],
    grads: &[[f32; COLS]; ROWS],
    m: &mut [[f32; COLS]; ROWS],
    v: &mut [[f32; COLS]; ROWS],
    st: &AdamStepParams,
) {
    for (((p_row, g_row), m_row), v_row) in params
        .iter_mut()
        .zip(grads.iter())
        .zip(m.iter_mut())
        .zip(v.iter_mut())
    {
        adamw_update_slice(p_row, g_row, m_row, v_row, st, true);
    }
}

struct VqVaeAdamState {
    m: Box<ParamTensorSet>,
    v: Box<ParamTensorSet>,
    g: Box<ParamTensorSet>,
    batch_counts: [f32; VQVAE_NUM_CENTROIDS],
    batch_sums: [[f32; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS],
    batch_loss: f64,
}

impl VqVaeAdamState {
    fn new() -> Self {
        Self {
            m: ParamTensorSet::new_zeroed_box(),
            v: ParamTensorSet::new_zeroed_box(),
            g: ParamTensorSet::new_zeroed_box(),
            batch_counts: [0.0; VQVAE_NUM_CENTROIDS],
            batch_sums: [[0.0; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS],
            batch_loss: 0.0,
        }
    }

    fn reset_batch(&mut self) {
        self.g.zero();
        self.batch_counts.fill(0.0);
        for row in &mut self.batch_sums {
            row.fill(0.0);
        }
        self.batch_loss = 0.0;
    }

    fn accumulate_decoder_backward(
        &mut self,
        model: &TrainableVqVae,
        z_q: &[f32; VQVAE_LATENT_DIM],
        dh1: &[f32; VQVAE_HIDDEN_DIM],
        dh2: &[f32; VQVAE_HIDDEN_DIM],
        d_mu: &[f32; NUM_3DI_FEATURES],
        d_lv: &[f32; NUM_3DI_FEATURES],
    ) -> [f32; VQVAE_LATENT_DIM] {
        let mut d_dh2 = [0.0f32; VQVAE_HIDDEN_DIM];
        for o in 0..NUM_3DI_FEATURES {
            let gm = d_mu[o];
            let gl = d_lv[o];
            self.g.db3_mu[o] += gm;
            self.g.db3_lv[o] += gl;
            for i in 0..VQVAE_HIDDEN_DIM {
                let h = dh2[i];
                if h > 0.0 {
                    self.g.dw3_mu[o][i] += gm * h;
                    self.g.dw3_lv[o][i] += gl * h;
                }
                d_dh2[i] += gm * model.dec_w3_mu[o][i] + gl * model.dec_w3_lv[o][i];
            }
        }
        let mut d_dh1 = [0.0f32; VQVAE_HIDDEN_DIM];
        for o in 0..VQVAE_HIDDEN_DIM {
            if dh2[o] <= 0.0 {
                continue;
            }
            let go = d_dh2[o];
            self.g.db2[o] += go;
            for i in 0..VQVAE_HIDDEN_DIM {
                if dh1[i] > 0.0 {
                    self.g.dw2[o][i] += go * dh1[i];
                }
                d_dh1[i] += go * model.dec_w2[o][i];
            }
        }
        let mut d_z = [0.0f32; VQVAE_LATENT_DIM];
        for o in 0..VQVAE_HIDDEN_DIM {
            if dh1[o] <= 0.0 {
                continue;
            }
            let go = d_dh1[o];
            self.g.db1[o] += go;
            for i in 0..VQVAE_LATENT_DIM {
                self.g.dw1[o][i] += go * z_q[i];
                d_z[i] += go * model.dec_w1[o][i];
            }
        }
        d_z
    }

    fn accumulate_encoder_backward(
        &mut self,
        model: &TrainableVqVae,
        x_in: &[f32; NUM_3DI_FEATURES],
        h1: &[f32; VQVAE_HIDDEN_DIM],
        h2: &[f32; VQVAE_HIDDEN_DIM],
        d_z: &[f32; VQVAE_LATENT_DIM],
    ) {
        let mut d_h2 = [0.0f32; VQVAE_HIDDEN_DIM];
        for (o, &go) in d_z.iter().enumerate() {
            self.g.b3[o] += go;
            for i in 0..VQVAE_HIDDEN_DIM {
                if h2[i] > 0.0 {
                    self.g.w3[o][i] += go * h2[i];
                }
                d_h2[i] += go * model.weights.w3[o][i];
            }
        }
        let mut d_h1 = [0.0f32; VQVAE_HIDDEN_DIM];
        for o in 0..VQVAE_HIDDEN_DIM {
            if h2[o] <= 0.0 {
                continue;
            }
            let go = d_h2[o];
            self.g.b2[o] += go;
            for i in 0..VQVAE_HIDDEN_DIM {
                if h1[i] > 0.0 {
                    self.g.w2[o][i] += go * h1[i];
                }
                d_h1[i] += go * model.weights.w2[o][i];
            }
        }
        for o in 0..VQVAE_HIDDEN_DIM {
            if h1[o] <= 0.0 {
                continue;
            }
            let go = d_h1[o];
            self.g.b1[o] += go;
            for (gw, &xi) in self.g.w1[o].iter_mut().zip(x_in.iter()) {
                *gw += go * xi;
            }
        }
    }

    fn accumulate_sample_backward(
        &mut self,
        model: &TrainableVqVae,
        x_in: &[f32; NUM_3DI_FEATURES],
        y_tgt: &[f32; NUM_3DI_FEATURES],
        commitment_beta: f32,
        use_vq: bool,
    ) {
        let (h1, h2, z_e) = model.forward_encoder(x_in);
        let (z_q, commit_grad, vq_d2) = if use_vq {
            let (k_idx, c_k, d2) = model.nearest_centroid(&z_e);
            self.batch_counts[k_idx] += 1.0;
            for (sum_slot, &zv) in self.batch_sums[k_idx].iter_mut().zip(z_e.iter()) {
                *sum_slot += zv;
            }
            let cg: [f32; VQVAE_LATENT_DIM] =
                core::array::from_fn(|d| 2.0 * commitment_beta * (z_e[d] - c_k[d]));
            (c_k, cg, d2)
        } else {
            let cg: [f32; VQVAE_LATENT_DIM] = core::array::from_fn(|d| 0.01 * z_e[d]);
            (z_e, cg, 0.0)
        };

        let (dh1, dh2, mu, raw_lv) = model.forward_decoder(&z_q);

        // Heteroscedastic Gaussian NLL (van Kempen et al., 2024 Eq. 3):
        // L = 0.5 * sum_m ( (y_m - mu_m)^2 * exp(-lv_m) + lv_m ), lv_m clamped to [-3.0, 2.0]
        let mut d_mu = [0.0f32; NUM_3DI_FEATURES];
        let mut d_lv = [0.0f32; NUM_3DI_FEATURES];
        for k in 0..NUM_3DI_FEATURES {
            let lv_clamped = raw_lv[k].clamp(-3.0, 2.0);
            let iv = (-lv_clamped).exp();
            let diff = mu[k] - y_tgt[k];
            let sq_term = diff * diff * iv;
            self.batch_loss += 0.5 * f64::from(sq_term + lv_clamped);
            d_mu[k] = (diff * iv).clamp(-4.0, 4.0);
            let grad_lv = 0.5 * (1.0 - sq_term);
            // Zero gradient when saturated against the clamp boundary in the outward direction
            let blocked =
                (raw_lv[k] <= -3.0 && grad_lv > 0.0) || (raw_lv[k] >= 2.0 && grad_lv < 0.0);
            d_lv[k] = if blocked {
                0.0
            } else {
                grad_lv.clamp(-2.0, 2.0)
            };
        }
        self.batch_loss += f64::from(commitment_beta * vq_d2);

        let mut d_z = self.accumulate_decoder_backward(model, &z_q, &dh1, &dh2, &d_mu, &d_lv);
        for d in 0..VQVAE_LATENT_DIM {
            d_z[d] = (d_z[d] + commit_grad[d]).clamp(-4.0, 4.0);
        }
        self.accumulate_encoder_backward(model, x_in, &h1, &h2, &d_z);
    }

    fn apply_adamw_encoder_step(&mut self, model: &mut TrainableVqVae, st: &AdamStepParams) {
        adamw_update_matrix(
            &mut model.weights.w1,
            &self.g.w1,
            &mut self.m.w1,
            &mut self.v.w1,
            st,
        );
        adamw_update_matrix(
            &mut model.weights.w2,
            &self.g.w2,
            &mut self.m.w2,
            &mut self.v.w2,
            st,
        );
        adamw_update_matrix(
            &mut model.weights.w3,
            &self.g.w3,
            &mut self.m.w3,
            &mut self.v.w3,
            st,
        );
        adamw_update_slice(
            &mut model.weights.b1,
            &self.g.b1,
            &mut self.m.b1,
            &mut self.v.b1,
            st,
            false,
        );
        adamw_update_slice(
            &mut model.weights.b2,
            &self.g.b2,
            &mut self.m.b2,
            &mut self.v.b2,
            st,
            false,
        );
        adamw_update_slice(
            &mut model.weights.b3,
            &self.g.b3,
            &mut self.m.b3,
            &mut self.v.b3,
            st,
            false,
        );
    }

    fn apply_adamw_decoder_step(&mut self, model: &mut TrainableVqVae, st: &AdamStepParams) {
        adamw_update_matrix(
            &mut model.dec_w1,
            &self.g.dw1,
            &mut self.m.dw1,
            &mut self.v.dw1,
            st,
        );
        adamw_update_matrix(
            &mut model.dec_w2,
            &self.g.dw2,
            &mut self.m.dw2,
            &mut self.v.dw2,
            st,
        );
        adamw_update_matrix(
            &mut model.dec_w3_mu,
            &self.g.dw3_mu,
            &mut self.m.dw3_mu,
            &mut self.v.dw3_mu,
            st,
        );
        adamw_update_matrix(
            &mut model.dec_w3_lv,
            &self.g.dw3_lv,
            &mut self.m.dw3_lv,
            &mut self.v.dw3_lv,
            st,
        );
        adamw_update_slice(
            &mut model.dec_b1,
            &self.g.db1,
            &mut self.m.db1,
            &mut self.v.db1,
            st,
            false,
        );
        adamw_update_slice(
            &mut model.dec_b2,
            &self.g.db2,
            &mut self.m.db2,
            &mut self.v.db2,
            st,
            false,
        );
        adamw_update_slice(
            &mut model.dec_b3_mu,
            &self.g.db3_mu,
            &mut self.m.db3_mu,
            &mut self.v.db3_mu,
            st,
            false,
        );
        adamw_update_slice(
            &mut model.dec_b3_lv,
            &self.g.db3_lv,
            &mut self.m.db3_lv,
            &mut self.v.db3_lv,
            st,
            false,
        );
    }

    fn apply_adamw_step(&mut self, model: &mut TrainableVqVae, st: &AdamStepParams) {
        self.apply_adamw_encoder_step(model, st);
        self.apply_adamw_decoder_step(model, st);
    }
}

/// Trains a single heteroscedastic VQ-VAE model seed using `AdamW` with cosine LR decay,
/// straight-through estimator, commitment loss, and EMA codebook updates + dead-centroid revival.
pub(super) fn train_single_vqvae_seed_with_params(
    seed_idx: usize,
    corpus: &[HomologousDescriptorPair],
    feature_mean: [f32; NUM_3DI_FEATURES],
    feature_inv_std: [f32; NUM_3DI_FEATURES],
    hp: VqVaeTrainHyperparams,
) -> (VqVaeEncoderWeights, f64) {
    let seed = 0x517C_C1B7_2722_0A95u64.wrapping_add((seed_idx as u64) * 0x9E37_79B9_7F4A_7C15);
    if corpus.is_empty() {
        return (DEFAULT_3DI_VQVAE_WEIGHTS, 0.0);
    }

    let mut model = TrainableVqVae::new_boxed(seed, feature_mean, feature_inv_std);
    let mut rng = SplitMix64::new(seed ^ 0xDEAD_BEEF_CAFE_BABEu64);
    let mut opt = VqVaeAdamState::new();
    let total_steps = hp.warmup_steps.saturating_add(hp.vq_steps).max(1);
    let batch_size = hp.batch_size.max(1);
    #[expect(
        clippy::cast_precision_loss,
        reason = "batch_size <= 4096 is exact in f32"
    )]
    let inv_batch = 1.0 / (batch_size as f32);
    let mut running_loss = 0.0f64;
    let mut b1_pow = 1.0f32;
    let mut b2_pow = 1.0f32;

    for step in 0..total_steps {
        if step == hp.warmup_steps {
            model.init_kmeans_plus_plus(corpus, seed);
        }
        let use_vq = step >= hp.warmup_steps;
        #[expect(
            clippy::cast_precision_loss,
            reason = "training step counts fit cleanly in f32"
        )]
        let lr = if step < 100 {
            hp.peak_lr * (((step + 1) as f32) / 100.0)
        } else {
            let progress =
                ((step - 100) as f32) / ((total_steps.saturating_sub(100).max(1)) as f32);
            let cos_decay = f32::midpoint(1.0, (core::f32::consts::PI * progress).cos());
            hp.min_lr + (hp.peak_lr - hp.min_lr) * cos_decay
        };

        opt.reset_batch();
        for _ in 0..batch_size {
            let pair = &corpus[rng.next_usize(corpus.len())];
            let (in_raw, tgt_raw) = if (rng.next_u64() & 1) == 0 {
                (&pair.u.0, &pair.v.0)
            } else {
                (&pair.v.0, &pair.u.0)
            };
            let x_in = standardize_descriptor(in_raw, &feature_mean, &feature_inv_std);
            let y_tgt = standardize_descriptor(tgt_raw, &feature_mean, &feature_inv_std);
            opt.accumulate_sample_backward(&model, &x_in, &y_tgt, hp.commitment_beta, use_vq);
        }

        b1_pow *= hp.adam_beta1;
        b2_pow *= hp.adam_beta2;
        let step_params = AdamStepParams {
            lr,
            beta1: hp.adam_beta1,
            beta2: hp.adam_beta2,
            eps: hp.adam_eps,
            inv_bias1: 1.0 / (1.0 - b1_pow).max(1e-6),
            inv_bias2: 1.0 / (1.0 - b2_pow).max(1e-6),
            inv_batch,
            weight_decay: hp.weight_decay,
        };
        opt.apply_adamw_step(&mut model, &step_params);

        if use_vq {
            model.update_ema_and_revive_dead_centroids(
                &opt.batch_counts,
                &opt.batch_sums,
                hp.ema_gamma,
                &mut rng,
            );
        }

        let avg_step_loss = opt.batch_loss / (batch_size as f64);
        running_loss = if step == hp.warmup_steps || step == 0 {
            avg_step_loss
        } else {
            0.98 * running_loss + 0.02 * avg_step_loss
        };
    }

    (model.weights, running_loss)
}

/// Convenience entrypoint using [`VqVaeTrainHyperparams::default`].
pub(super) fn train_single_vqvae_seed(
    seed_idx: usize,
    corpus: &[HomologousDescriptorPair],
    feature_mean: [f32; NUM_3DI_FEATURES],
    feature_inv_std: [f32; NUM_3DI_FEATURES],
) -> (VqVaeEncoderWeights, f64) {
    train_single_vqvae_seed_with_params(
        seed_idx,
        corpus,
        feature_mean,
        feature_inv_std,
        VqVaeTrainHyperparams::default(),
    )
}

const GROUP_OFFSETS: [(usize, usize); 8] = [
    (0, 3),
    (3, 5),
    (5, 7),
    (7, 10),
    (10, 13),
    (13, 15),
    (15, 17),
    (17, 20),
];

fn within_group_affinity_score(
    perm: &[usize; VQVAE_NUM_CENTROIDS],
    raw_log_odds: &[[f64; VQVAE_NUM_CENTROIDS]; VQVAE_NUM_CENTROIDS],
) -> f64 {
    let mut total = 0.0f64;
    for &(start, end) in &GROUP_OFFSETS {
        for i in start..end {
            for j in (i + 1)..end {
                total += raw_log_odds[perm[i]][perm[j]];
            }
        }
    }
    total
}

/// Orders the 20 learned centroids into the 8 `Structural3DiGroup` buckets (`[3,2,2,3,3,2,2,3]`)
/// via greedy seeding followed by deterministic pairwise-swap hill-climbing maximizing total
/// within-group log-odds affinity (`INV-3DI-GROUP-ORDER-3`).
fn order_centroids_into_groups(
    raw_log_odds: &[[f64; VQVAE_NUM_CENTROIDS]; VQVAE_NUM_CENTROIDS],
) -> [usize; VQVAE_NUM_CENTROIDS] {
    const GROUP_SIZES: [usize; 8] = [3, 2, 2, 3, 3, 2, 2, 3];
    let mut used = [false; VQVAE_NUM_CENTROIDS];
    let mut perm = [0usize; VQVAE_NUM_CENTROIDS];
    let mut cursor = 0usize;

    for &g_size in &GROUP_SIZES {
        let mut seed_state = 0usize;
        let mut best_self = f64::NEG_INFINITY;
        for s in 0..VQVAE_NUM_CENTROIDS {
            if !used[s] && raw_log_odds[s][s] > best_self {
                best_self = raw_log_odds[s][s];
                seed_state = s;
            }
        }
        used[seed_state] = true;
        let g_start = cursor;
        perm[cursor] = seed_state;
        cursor += 1;

        while cursor - g_start < g_size {
            let mut best_cand = 0usize;
            let mut best_aff = f64::NEG_INFINITY;
            for cand in 0..VQVAE_NUM_CENTROIDS {
                if used[cand] {
                    continue;
                }
                let aff: f64 = perm[g_start..cursor]
                    .iter()
                    .map(|&m| raw_log_odds[m][cand])
                    .sum();
                if aff > best_aff {
                    best_aff = aff;
                    best_cand = cand;
                }
            }
            used[best_cand] = true;
            perm[cursor] = best_cand;
            cursor += 1;
        }
    }

    // Deterministic pairwise-swap local search across distinct buckets
    let mut cur_score = within_group_affinity_score(&perm, raw_log_odds);
    for _pass in 0..32 {
        let mut best_delta = 1e-9f64;
        let mut best_swap: Option<(usize, usize)> = None;
        for (g1, &(s1, e1)) in GROUP_OFFSETS.iter().enumerate() {
            for &(s2, e2) in GROUP_OFFSETS.iter().skip(g1 + 1) {
                for i in s1..e1 {
                    for j in s2..e2 {
                        perm.swap(i, j);
                        let cand_score = within_group_affinity_score(&perm, raw_log_odds);
                        let delta = cand_score - cur_score;
                        if delta > best_delta {
                            best_delta = delta;
                            best_swap = Some((i, j));
                        }
                        perm.swap(i, j);
                    }
                }
            }
        }
        if let Some((i, j)) = best_swap {
            perm.swap(i, j);
            cur_score += best_delta;
        } else {
            break;
        }
    }
    perm
}

fn accumulate_empirical_pair_counts(
    weights: &VqVaeEncoderWeights,
    corpus: &[HomologousDescriptorPair],
) -> (
    [[f64; VQVAE_NUM_CENTROIDS]; VQVAE_NUM_CENTROIDS],
    [f64; VQVAE_NUM_CENTROIDS],
    f64,
) {
    let trans = AlignedTransposedVqVaeWeights::from_weights(weights);
    let (joint_raw, marg_raw, obs_raw) = corpus
        .par_chunks(16_384)
        .map(|chunk| {
            let mut j_loc = [[0.0f64; VQVAE_NUM_CENTROIDS]; VQVAE_NUM_CENTROIDS];
            let mut m_loc = [0.0f64; VQVAE_NUM_CENTROIDS];
            let mut o_loc = 0.0f64;
            for pair in chunk {
                let sa =
                    encode_descriptor_with_transposed_weights(&pair.u, weights, &trans).as_usize();
                let sb =
                    encode_descriptor_with_transposed_weights(&pair.v, weights, &trans).as_usize();
                if sa < VQVAE_NUM_CENTROIDS && sb < VQVAE_NUM_CENTROIDS {
                    j_loc[sa][sb] += 1.0;
                    j_loc[sb][sa] += 1.0;
                    m_loc[sa] += 1.0;
                    m_loc[sb] += 1.0;
                    o_loc += 2.0;
                }
            }
            (j_loc, m_loc, o_loc)
        })
        .reduce(
            || {
                (
                    [[0.0f64; VQVAE_NUM_CENTROIDS]; VQVAE_NUM_CENTROIDS],
                    [0.0f64; VQVAE_NUM_CENTROIDS],
                    0.0f64,
                )
            },
            |(mut ja, mut ma, oa), (jb, mb, ob)| {
                for a in 0..VQVAE_NUM_CENTROIDS {
                    ma[a] += mb[a];
                    for b in 0..VQVAE_NUM_CENTROIDS {
                        ja[a][b] += jb[a][b];
                    }
                }
                (ja, ma, oa + ob)
            },
        );

    let mut joint = [[1.0f64; VQVAE_NUM_CENTROIDS]; VQVAE_NUM_CENTROIDS];
    let mut marg = [20.0f64; VQVAE_NUM_CENTROIDS];
    let total_obs = 400.0 + obs_raw;
    for a in 0..VQVAE_NUM_CENTROIDS {
        marg[a] += marg_raw[a];
        for b in 0..VQVAE_NUM_CENTROIDS {
            joint[a][b] += joint_raw[a][b];
        }
    }
    (joint, marg, total_obs)
}

fn build_permuted_half_bit_matrix(
    raw_log_odds: &[[f64; VQVAE_NUM_CENTROIDS]; VQVAE_NUM_CENTROIDS],
    perm: &[usize; VQVAE_NUM_CENTROIDS],
) -> ([[i8; 21]; 21], i8) {
    let mut mat = [[0i8; 21]; 21];
    let mut max_diag = i8::MIN;
    for new_a in 0..VQVAE_NUM_CENTROIDS {
        let old_a = perm[new_a];
        for new_b in 0..new_a {
            let old_b = perm[new_b];
            let half_bit = (2.0 * raw_log_odds[old_a][old_b])
                .round()
                .clamp(-14.0, 11.0);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "half_bit is clamped to [-14.0, 11.0] before i8 cast"
            )]
            let score = half_bit as i8;
            mat[new_a][new_b] = score;
            mat[new_b][new_a] = score;
        }
        let diag_half_bit = (2.0 * raw_log_odds[old_a][old_a]).round().clamp(1.0, 11.0);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "diag_half_bit is clamped to [1.0, 11.0] before i8 cast"
        )]
        let diag = diag_half_bit as i8;
        mat[new_a][new_a] = diag;
        max_diag = max_diag.max(diag);
    }
    (mat, max_diag)
}

/// Compiles the unbiased symmetric `21 x 21` half-bit log-odds substitution matrix
/// `S(a, b) = round(2 * log2(P(a, b) / (P(a) * P(b))))` in `[-14, +11]`
/// (diagonal clamped to `[+1, +11]`, `Unknown = 0`), computes mutual information `I(A; B)` in bits
/// and Karlin-Altschul expected background score `E[S]`, and permutes the 20 centroids
/// into the 8 `Structural3DiGroup` buckets (`INV-3DI-GROUP-ORDER-3`).
#[must_use]
pub fn compile_substitution_matrix_and_order_groups(
    mut weights: VqVaeEncoderWeights,
    corpus: &[HomologousDescriptorPair],
) -> Compiled3DiCodebook {
    let (joint, marg, total_obs) = accumulate_empirical_pair_counts(&weights, corpus);

    let mut raw_log_odds = [[0.0f64; VQVAE_NUM_CENTROIDS]; VQVAE_NUM_CENTROIDS];
    let mut mi_bits = 0.0f64;
    let mut min_occ_pct = 100.0f64;
    let mut max_occ_pct = 0.0f64;

    for a in 0..VQVAE_NUM_CENTROIDS {
        let pa = marg[a] / total_obs;
        let occ = pa * 100.0;
        min_occ_pct = min_occ_pct.min(occ);
        max_occ_pct = max_occ_pct.max(occ);
        for b in 0..VQVAE_NUM_CENTROIDS {
            let pb = marg[b] / total_obs;
            let pab = joint[a][b] / total_obs;
            let log2_ratio = (pab / (pa * pb).max(1e-15)).log2();
            raw_log_odds[a][b] = log2_ratio;
            if pab > 0.0 {
                mi_bits += pab * log2_ratio;
            }
        }
    }

    let perm = order_centroids_into_groups(&raw_log_odds);
    let old_centroids = weights.centroids;
    let mut marginal_probs = [0.0f64; VQVAE_NUM_CENTROIDS];
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        weights.centroids[new_idx] = old_centroids[old_idx];
        marginal_probs[new_idx] = marg[old_idx] / total_obs;
    }

    let (mat, max_diag) = build_permuted_half_bit_matrix(&raw_log_odds, &perm);

    let mut expected_bg_score = 0.0f64;
    for a in 0..VQVAE_NUM_CENTROIDS {
        for b in 0..VQVAE_NUM_CENTROIDS {
            expected_bg_score += marginal_probs[a] * marginal_probs[b] * f64::from(mat[a][b]);
        }
    }

    Compiled3DiCodebook {
        weights,
        substitution_matrix: mat,
        marginal_probs,
        expected_bg_score,
        max_diag,
        mutual_information_bits: mi_bits,
        min_occupancy_pct: min_occ_pct,
        max_occupancy_pct: max_occ_pct,
    }
}
