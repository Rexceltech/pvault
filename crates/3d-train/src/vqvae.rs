//! Pure-Rust `State3Di-v2` 4D VQ-VAE Trainer (`18 -> 16 -> 16 -> 4 -> 20 centroids`) and
//! Empirical $21 \times 21$ Log-Odds Substitution Matrix Compiler (`pvault_storage::p3d::train_3di::vqvae`).

use super::{Compiled3DiCodebook, HomologousDescriptorPair, SplitMix64};
pub use pvault_3d::state3di::Z_CLAMP;
use pvault_3d::state3di_weights::{
    DEFAULT_3DI_VQVAE_WEIGHTS, NUM_3DI_FEATURES, VQVAE_HIDDEN_DIM, VQVAE_LATENT_DIM,
    VQVAE_NUM_CENTROIDS, VqVaeEncoderWeights,
};

const COMMITMENT_BETA: f32 = 0.25;
const EMA_GAMMA: f32 = 0.99;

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

/// Full trainable VQ-VAE model (`Encoder 18->16->16->4` + `Codebook 20x4` + `Decoder 4->16->16->18`)
/// with EMA codebook accumulators.
#[derive(Clone)]
pub(super) struct TrainableVqVae {
    pub(super) weights: VqVaeEncoderWeights,
    // Decoder: 4 -> 16 (ReLU) -> 16 (ReLU) -> 18 (predicted standardized partner v)
    dec_w1: [[f32; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM],
    dec_b1: [f32; VQVAE_HIDDEN_DIM],
    dec_w2: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
    dec_b2: [f32; VQVAE_HIDDEN_DIM],
    dec_w3_mu: [[f32; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES],
    dec_b3_mu: [f32; NUM_3DI_FEATURES],
    dec_log_var: [f32; NUM_3DI_FEATURES],
    // EMA codebook accumulators
    ema_count: [f32; VQVAE_NUM_CENTROIDS],
    ema_sum: [[f32; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS],
}

impl TrainableVqVae {
    pub(super) fn new_seeded(
        seed: u64,
        feature_mean: [f32; NUM_3DI_FEATURES],
        feature_inv_std: [f32; NUM_3DI_FEATURES],
    ) -> Self {
        let mut rng = SplitMix64::new(seed);
        let scale_18 = (2.0 / 18.0f32).sqrt();
        let scale_16 = (2.0 / 16.0f32).sqrt();
        let scale_4 = (2.0 / 4.0f32).sqrt();

        let mut w1 = [[0.0f32; NUM_3DI_FEATURES]; VQVAE_HIDDEN_DIM];
        for row in &mut w1 {
            for w in row {
                *w = rng.next_f32_signed() * scale_18;
            }
        }
        let mut w2 = [[0.0f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM];
        for row in &mut w2 {
            for w in row {
                *w = rng.next_f32_signed() * scale_16;
            }
        }
        let mut w3 = [[0.0f32; VQVAE_HIDDEN_DIM]; VQVAE_LATENT_DIM];
        for row in &mut w3 {
            for w in row {
                *w = rng.next_f32_signed() * (scale_16 * 0.7);
            }
        }

        let mut dec_w1 = [[0.0f32; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM];
        for row in &mut dec_w1 {
            for w in row {
                *w = rng.next_f32_signed() * scale_4;
            }
        }
        let mut dec_w2 = [[0.0f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM];
        for row in &mut dec_w2 {
            for w in row {
                *w = rng.next_f32_signed() * scale_16;
            }
        }
        let mut dec_w3_mu = [[0.0f32; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES];
        for row in &mut dec_w3_mu {
            for w in row {
                *w = rng.next_f32_signed() * (scale_16 * 0.7);
            }
        }

        let centroids = [[0.0f32; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS];
        Self {
            weights: VqVaeEncoderWeights {
                feature_mean,
                feature_inv_std,
                w1,
                b1: [0.05; VQVAE_HIDDEN_DIM],
                w2,
                b2: [0.05; VQVAE_HIDDEN_DIM],
                w3,
                b3: [0.0; VQVAE_LATENT_DIM],
                centroids,
            },
            dec_w1,
            dec_b1: [0.05; VQVAE_HIDDEN_DIM],
            dec_w2,
            dec_b2: [0.05; VQVAE_HIDDEN_DIM],
            dec_w3_mu,
            dec_b3_mu: [0.0; NUM_3DI_FEATURES],
            dec_log_var: [0.0; NUM_3DI_FEATURES],
            ema_count: [10.0; VQVAE_NUM_CENTROIDS],
            ema_sum: [[0.0; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS],
        }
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
        for ((dst, row), &bias) in mu
            .iter_mut()
            .zip(self.dec_w3_mu.iter())
            .zip(self.dec_b3_mu.iter())
        {
            let mut acc = bias;
            for (&w, &x) in row.iter().zip(dh2.iter()) {
                acc = w.mul_add(x, acc);
            }
            *dst = acc;
        }
        (dh1, dh2, mu)
    }

    #[inline]
    fn nearest_centroid(
        &self,
        z: &[f32; VQVAE_LATENT_DIM],
    ) -> (usize, [f32; VQVAE_LATENT_DIM], f32) {
        let mut best_k = 0usize;
        let mut best_d2 = f32::MAX;
        for (k, c) in self.weights.centroids.iter().enumerate() {
            let d0 = z[0] - c[0];
            let d1 = z[1] - c[1];
            let d2 = z[2] - c[2];
            let d3 = z[3] - c[3];
            let dist2 = d0.mul_add(d0, d1.mul_add(d1, d2.mul_add(d2, d3 * d3)));
            if dist2 < best_d2 {
                best_d2 = dist2;
                best_k = k;
            }
        }
        (best_k, self.weights.centroids[best_k], best_d2)
    }

    /// Initializes the 20 4D centroids via K-Means++ over projected latent vectors `z(u)`
    /// after warm-up pretraining.
    fn init_kmeans_plus_plus(&mut self, corpus: &[HomologousDescriptorPair], seed: u64) {
        let mut rng = SplitMix64::new(seed ^ 0xA5A5_5A5A_F0F0_0F0F);
        let sample_count = corpus.len().min(16_384);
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
                let d0 = z[0] - prev_c[0];
                let d1 = z[1] - prev_c[1];
                let d2 = z[2] - prev_c[2];
                let d3 = z[3] - prev_c[3];
                let dist2 = d0.mul_add(d0, d1.mul_add(d1, d2.mul_add(d2, d3 * d3)));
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

        // Run 8 Lloyd K-Means refinement iterations
        for _ in 0..8 {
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
                            reason = "4D centroid coordinate fits in f32"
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

    /// Updates EMA codebook centroids and performs dead-centroid variance splitting (`n_k < 1.0`,
    /// `INV-3DI-VQVAE-DETERMINISTIC-4`).
    fn update_ema_and_revive_dead_centroids(
        &mut self,
        batch_counts: &[f32; VQVAE_NUM_CENTROIDS],
        batch_sums: &[[f32; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS],
        rng: &mut SplitMix64,
    ) {
        for k in 0..VQVAE_NUM_CENTROIDS {
            self.ema_count[k] = EMA_GAMMA * self.ema_count[k] + (1.0 - EMA_GAMMA) * batch_counts[k];
            let inv_count = 1.0 / self.ema_count[k].max(1e-3);
            for ((ema_s, &b_s), c_slot) in self.ema_sum[k]
                .iter_mut()
                .zip(batch_sums[k].iter())
                .zip(self.weights.centroids[k].iter_mut())
            {
                *ema_s = EMA_GAMMA * (*ema_s) + (1.0 - EMA_GAMMA) * b_s;
                *c_slot = (*ema_s) * inv_count;
            }
        }
        // Dead-centroid variance splitting (`n_k < 1.0`)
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

struct VqVaeOptimizerState {
    v_w1: [[f32; NUM_3DI_FEATURES]; VQVAE_HIDDEN_DIM],
    v_b1: [f32; VQVAE_HIDDEN_DIM],
    v_w2: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
    v_b2: [f32; VQVAE_HIDDEN_DIM],
    v_w3: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_LATENT_DIM],
    v_b3: [f32; VQVAE_LATENT_DIM],
    v_dw1: [[f32; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM],
    v_db1: [f32; VQVAE_HIDDEN_DIM],
    v_dw2: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
    v_db2: [f32; VQVAE_HIDDEN_DIM],
    v_dw3: [[f32; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES],
    v_db3: [f32; NUM_3DI_FEATURES],
    v_log_var: [f32; NUM_3DI_FEATURES],

    g_w1: [[f32; NUM_3DI_FEATURES]; VQVAE_HIDDEN_DIM],
    g_b1: [f32; VQVAE_HIDDEN_DIM],
    g_w2: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
    g_b2: [f32; VQVAE_HIDDEN_DIM],
    g_w3: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_LATENT_DIM],
    g_b3: [f32; VQVAE_LATENT_DIM],
    g_dw1: [[f32; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM],
    g_db1: [f32; VQVAE_HIDDEN_DIM],
    g_dw2: [[f32; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
    g_db2: [f32; VQVAE_HIDDEN_DIM],
    g_dw3: [[f32; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES],
    g_db3: [f32; NUM_3DI_FEATURES],
    g_log_var: [f32; NUM_3DI_FEATURES],

    batch_counts: [f32; VQVAE_NUM_CENTROIDS],
    batch_sums: [[f32; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS],
    batch_loss: f64,
}

impl VqVaeOptimizerState {
    const fn new() -> Self {
        Self {
            v_w1: [[0.0; NUM_3DI_FEATURES]; VQVAE_HIDDEN_DIM],
            v_b1: [0.0; VQVAE_HIDDEN_DIM],
            v_w2: [[0.0; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
            v_b2: [0.0; VQVAE_HIDDEN_DIM],
            v_w3: [[0.0; VQVAE_HIDDEN_DIM]; VQVAE_LATENT_DIM],
            v_b3: [0.0; VQVAE_LATENT_DIM],
            v_dw1: [[0.0; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM],
            v_db1: [0.0; VQVAE_HIDDEN_DIM],
            v_dw2: [[0.0; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
            v_db2: [0.0; VQVAE_HIDDEN_DIM],
            v_dw3: [[0.0; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES],
            v_db3: [0.0; NUM_3DI_FEATURES],
            v_log_var: [0.0; NUM_3DI_FEATURES],

            g_w1: [[0.0; NUM_3DI_FEATURES]; VQVAE_HIDDEN_DIM],
            g_b1: [0.0; VQVAE_HIDDEN_DIM],
            g_w2: [[0.0; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
            g_b2: [0.0; VQVAE_HIDDEN_DIM],
            g_w3: [[0.0; VQVAE_HIDDEN_DIM]; VQVAE_LATENT_DIM],
            g_b3: [0.0; VQVAE_LATENT_DIM],
            g_dw1: [[0.0; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM],
            g_db1: [0.0; VQVAE_HIDDEN_DIM],
            g_dw2: [[0.0; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM],
            g_db2: [0.0; VQVAE_HIDDEN_DIM],
            g_dw3: [[0.0; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES],
            g_db3: [0.0; NUM_3DI_FEATURES],
            g_log_var: [0.0; NUM_3DI_FEATURES],

            batch_counts: [0.0; VQVAE_NUM_CENTROIDS],
            batch_sums: [[0.0; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS],
            batch_loss: 0.0,
        }
    }

    fn reset_batch_accumulators(&mut self) {
        self.g_w1 = [[0.0; NUM_3DI_FEATURES]; VQVAE_HIDDEN_DIM];
        self.g_b1 = [0.0; VQVAE_HIDDEN_DIM];
        self.g_w2 = [[0.0; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM];
        self.g_b2 = [0.0; VQVAE_HIDDEN_DIM];
        self.g_w3 = [[0.0; VQVAE_HIDDEN_DIM]; VQVAE_LATENT_DIM];
        self.g_b3 = [0.0; VQVAE_LATENT_DIM];
        self.g_dw1 = [[0.0; VQVAE_LATENT_DIM]; VQVAE_HIDDEN_DIM];
        self.g_db1 = [0.0; VQVAE_HIDDEN_DIM];
        self.g_dw2 = [[0.0; VQVAE_HIDDEN_DIM]; VQVAE_HIDDEN_DIM];
        self.g_db2 = [0.0; VQVAE_HIDDEN_DIM];
        self.g_dw3 = [[0.0; VQVAE_HIDDEN_DIM]; NUM_3DI_FEATURES];
        self.g_db3 = [0.0; NUM_3DI_FEATURES];
        self.g_log_var = [0.0; NUM_3DI_FEATURES];
        self.batch_counts = [0.0; VQVAE_NUM_CENTROIDS];
        self.batch_sums = [[0.0; VQVAE_LATENT_DIM]; VQVAE_NUM_CENTROIDS];
        self.batch_loss = 0.0;
    }

    fn accumulate_sample_backward(
        &mut self,
        model: &TrainableVqVae,
        x_in: &[f32; NUM_3DI_FEATURES],
        y_tgt: &[f32; NUM_3DI_FEATURES],
        inv_vars: &[f32; NUM_3DI_FEATURES],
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
                core::array::from_fn(|d| 2.0 * COMMITMENT_BETA * (z_e[d] - c_k[d]));
            // Straight-through estimator: forward uses c_k, backward flows to z_e
            (c_k, cg, d2)
        } else {
            // During warmup, add slight L2 regularization on z_e to keep latent space compact
            let cg: [f32; VQVAE_LATENT_DIM] = core::array::from_fn(|d| 0.02 * z_e[d]);
            (z_e, cg, 0.0)
        };

        let (dh1, dh2, mu) = model.forward_decoder(&z_q);

        // Also include contrastive homologous latent alignment pull (z(u) <-> z(v))
        let (_, _, z_partner) = model.forward_encoder(y_tgt);

        let mut d_mu = [0.0f32; NUM_3DI_FEATURES];
        for k in 0..NUM_3DI_FEATURES {
            let diff = mu[k] - y_tgt[k];
            let iv = inv_vars[k];
            let nll_k = f32::midpoint(diff * diff * iv, model.dec_log_var[k].clamp(-3.0, 3.0));
            self.batch_loss += f64::from(nll_k);
            d_mu[k] = (diff * iv).clamp(-4.0, 4.0);
            self.g_log_var[k] += 0.5 * (1.0 - diff * diff * iv).clamp(-2.0, 2.0);
        }
        self.batch_loss += f64::from(COMMITMENT_BETA * vq_d2);

        // Backprop Decoder layer 3 (dh2 -> mu)
        let mut d_dh2 = [0.0f32; VQVAE_HIDDEN_DIM];
        for (o, &go) in d_mu.iter().enumerate() {
            self.g_db3[o] += go;
            for i in 0..VQVAE_HIDDEN_DIM {
                self.g_dw3[o][i] += go * dh2[i];
                d_dh2[i] += go * model.dec_w3_mu[o][i];
            }
        }
        // ReLU dh2 & Backprop Decoder layer 2 (dh1 -> dh2)
        let mut d_dh1 = [0.0f32; VQVAE_HIDDEN_DIM];
        for o in 0..VQVAE_HIDDEN_DIM {
            if dh2[o] <= 0.0 {
                continue;
            }
            let go = d_dh2[o];
            self.g_db2[o] += go;
            for i in 0..VQVAE_HIDDEN_DIM {
                self.g_dw2[o][i] += go * dh1[i];
                d_dh1[i] += go * model.dec_w2[o][i];
            }
        }
        // ReLU dh1 & Backprop Decoder layer 1 (z_q -> dh1)
        let mut d_z = commit_grad;
        for o in 0..VQVAE_HIDDEN_DIM {
            if dh1[o] <= 0.0 {
                continue;
            }
            let go = d_dh1[o];
            self.g_db1[o] += go;
            for i in 0..VQVAE_LATENT_DIM {
                self.g_dw1[o][i] += go * z_q[i];
                d_z[i] += go * model.dec_w1[o][i];
            }
        }
        // Add homologous latent coherence gradient: pull z_e toward z_partner
        for d in 0..VQVAE_LATENT_DIM {
            let pair_diff = (z_e[d] - z_partner[d]).clamp(-3.0, 3.0);
            d_z[d] = (d_z[d] + 0.15 * pair_diff).clamp(-4.0, 4.0);
        }

        // Backprop Encoder layer 3 (h2 -> z_e)
        let mut d_h2 = [0.0f32; VQVAE_HIDDEN_DIM];
        for (o, &go) in d_z.iter().enumerate() {
            self.g_b3[o] += go;
            for i in 0..VQVAE_HIDDEN_DIM {
                self.g_w3[o][i] += go * h2[i];
                d_h2[i] += go * model.weights.w3[o][i];
            }
        }
        // ReLU h2 & Backprop Encoder layer 2 (h1 -> h2)
        let mut d_h1 = [0.0f32; VQVAE_HIDDEN_DIM];
        for o in 0..VQVAE_HIDDEN_DIM {
            if h2[o] <= 0.0 {
                continue;
            }
            let go = d_h2[o];
            self.g_b2[o] += go;
            for i in 0..VQVAE_HIDDEN_DIM {
                self.g_w2[o][i] += go * h1[i];
                d_h1[i] += go * model.weights.w2[o][i];
            }
        }
        // ReLU h1 & Backprop Encoder layer 1 (x_in -> h1)
        for o in 0..VQVAE_HIDDEN_DIM {
            if h1[o] <= 0.0 {
                continue;
            }
            let go = d_h1[o];
            self.g_b1[o] += go;
            for (gw, &xi) in self.g_w1[o].iter_mut().zip(x_in.iter()) {
                *gw += go * xi;
            }
        }
    }

    fn apply_momentum_updates(
        &mut self,
        model: &mut TrainableVqVae,
        lr: f32,
        momentum: f32,
        inv_batch: f32,
    ) {
        for o in 0..VQVAE_HIDDEN_DIM {
            self.v_b1[o] = momentum * self.v_b1[o] + self.g_b1[o] * inv_batch;
            model.weights.b1[o] -= lr * self.v_b1[o];
            for i in 0..NUM_3DI_FEATURES {
                self.v_w1[o][i] = momentum * self.v_w1[o][i] + self.g_w1[o][i] * inv_batch;
                model.weights.w1[o][i] -= lr * self.v_w1[o][i];
            }
            self.v_b2[o] = momentum * self.v_b2[o] + self.g_b2[o] * inv_batch;
            model.weights.b2[o] -= lr * self.v_b2[o];
            for i in 0..VQVAE_HIDDEN_DIM {
                self.v_w2[o][i] = momentum * self.v_w2[o][i] + self.g_w2[o][i] * inv_batch;
                model.weights.w2[o][i] -= lr * self.v_w2[o][i];
            }
            self.v_db1[o] = momentum * self.v_db1[o] + self.g_db1[o] * inv_batch;
            model.dec_b1[o] -= lr * self.v_db1[o];
            for i in 0..VQVAE_LATENT_DIM {
                self.v_dw1[o][i] = momentum * self.v_dw1[o][i] + self.g_dw1[o][i] * inv_batch;
                model.dec_w1[o][i] -= lr * self.v_dw1[o][i];
            }
            self.v_db2[o] = momentum * self.v_db2[o] + self.g_db2[o] * inv_batch;
            model.dec_b2[o] -= lr * self.v_db2[o];
            for i in 0..VQVAE_HIDDEN_DIM {
                self.v_dw2[o][i] = momentum * self.v_dw2[o][i] + self.g_dw2[o][i] * inv_batch;
                model.dec_w2[o][i] -= lr * self.v_dw2[o][i];
            }
        }
        for o in 0..VQVAE_LATENT_DIM {
            self.v_b3[o] = momentum * self.v_b3[o] + self.g_b3[o] * inv_batch;
            model.weights.b3[o] -= lr * self.v_b3[o];
            for i in 0..VQVAE_HIDDEN_DIM {
                self.v_w3[o][i] = momentum * self.v_w3[o][i] + self.g_w3[o][i] * inv_batch;
                model.weights.w3[o][i] -= lr * self.v_w3[o][i];
            }
        }
        for o in 0..NUM_3DI_FEATURES {
            self.v_db3[o] = momentum * self.v_db3[o] + self.g_db3[o] * inv_batch;
            model.dec_b3_mu[o] -= lr * self.v_db3[o];
            self.v_log_var[o] = momentum * self.v_log_var[o] + self.g_log_var[o] * inv_batch;
            model.dec_log_var[o] =
                (model.dec_log_var[o] - lr * 0.2 * self.v_log_var[o]).clamp(-3.0, 2.0);
            for i in 0..VQVAE_HIDDEN_DIM {
                self.v_dw3[o][i] = momentum * self.v_dw3[o][i] + self.g_dw3[o][i] * inv_batch;
                model.dec_w3_mu[o][i] -= lr * self.v_dw3[o][i];
            }
        }
    }
}

/// Trains a single VQ-VAE model seed using mini-batch stochastic gradient descent with momentum,
/// straight-through estimator, commitment loss ($\beta = 0.25$), and EMA codebook updates + dead-centroid revival.
pub(super) fn train_single_vqvae_seed(
    seed_idx: usize,
    corpus: &[HomologousDescriptorPair],
    feature_mean: [f32; NUM_3DI_FEATURES],
    feature_inv_std: [f32; NUM_3DI_FEATURES],
) -> (VqVaeEncoderWeights, f64) {
    const BATCH_SIZE: usize = 512;
    const WARMUP_STEPS: usize = 600;
    const VQVAE_STEPS: usize = 2_400;

    let seed = 0x517C_C1B7_2722_0A95u64.wrapping_add((seed_idx as u64) * 0x9E37_79B9_7F4A_7C15);
    let mut model = TrainableVqVae::new_seeded(seed, feature_mean, feature_inv_std);
    let mut rng = SplitMix64::new(seed ^ 0xDEAD_BEEF_CAFE_BABEu64);

    if corpus.is_empty() {
        return (DEFAULT_3DI_VQVAE_WEIGHTS, 0.0);
    }

    let mut opt = VqVaeOptimizerState::new();
    let total_steps = WARMUP_STEPS + VQVAE_STEPS;
    let inv_batch = 1.0 / (BATCH_SIZE as f32);
    let mut running_loss = 0.0f64;

    for step in 0..total_steps {
        if step == WARMUP_STEPS {
            model.init_kmeans_plus_plus(corpus, seed);
        }
        let use_vq = step >= WARMUP_STEPS;
        let progress = (step as f32) / (total_steps as f32);
        let lr = 0.008 * f32::midpoint(1.0, (core::f32::consts::PI * progress).cos()).max(0.05);
        let momentum = 0.90f32;

        opt.reset_batch_accumulators();
        let inv_vars: [f32; NUM_3DI_FEATURES] =
            core::array::from_fn(|k| (-model.dec_log_var[k].clamp(-3.0, 3.0)).exp());

        for _ in 0..BATCH_SIZE {
            let pair = &corpus[rng.next_usize(corpus.len())];
            // Symmetrize u <-> v 50% of the time
            let (in_raw, tgt_raw) = if (rng.next_u64() & 1) == 0 {
                (&pair.u.0, &pair.v.0)
            } else {
                (&pair.v.0, &pair.u.0)
            };
            let x_in = standardize_descriptor(in_raw, &feature_mean, &feature_inv_std);
            let y_tgt = standardize_descriptor(tgt_raw, &feature_mean, &feature_inv_std);
            opt.accumulate_sample_backward(&model, &x_in, &y_tgt, &inv_vars, use_vq);
        }

        opt.apply_momentum_updates(&mut model, lr, momentum, inv_batch);

        if use_vq {
            model.update_ema_and_revive_dead_centroids(
                &opt.batch_counts,
                &opt.batch_sums,
                &mut rng,
            );
        }

        let avg_step_loss = opt.batch_loss / (BATCH_SIZE as f64);
        running_loss = if step == WARMUP_STEPS {
            avg_step_loss
        } else {
            0.98 * running_loss + 0.02 * avg_step_loss
        };
    }

    (model.weights, running_loss)
}

fn order_centroids_into_groups(
    raw_log_odds: &[[f64; VQVAE_NUM_CENTROIDS]; VQVAE_NUM_CENTROIDS],
) -> Vec<usize> {
    const GROUP_SIZES: [usize; 8] = [3, 2, 2, 3, 3, 2, 2, 3];
    let mut used = [false; VQVAE_NUM_CENTROIDS];
    let mut perm = Vec::with_capacity(VQVAE_NUM_CENTROIDS);

    for &g_size in &GROUP_SIZES {
        // Pick the unused seed state with highest self-conservation (or lowest index)
        let mut seed_state = 0usize;
        let mut best_self = f64::NEG_INFINITY;
        for s in 0..VQVAE_NUM_CENTROIDS {
            if !used[s] && raw_log_odds[s][s] > best_self {
                best_self = raw_log_odds[s][s];
                seed_state = s;
            }
        }
        used[seed_state] = true;
        let mut group_members = vec![seed_state];

        while group_members.len() < g_size {
            let mut best_cand = 0usize;
            let mut best_aff = f64::NEG_INFINITY;
            for cand in 0..VQVAE_NUM_CENTROIDS {
                if used[cand] {
                    continue;
                }
                let aff: f64 = group_members.iter().map(|&m| raw_log_odds[m][cand]).sum();
                if aff > best_aff {
                    best_aff = aff;
                    best_cand = cand;
                }
            }
            used[best_cand] = true;
            group_members.push(best_cand);
        }
        perm.extend(group_members);
    }
    perm
}

/// Compiles the empirical $21 \times 21$ log-odds substitution matrix
/// $S(a, b) = \text{round}(2 \cdot \text{log2}(P(a, b) / (P(a) P(b)))) \in [-8, +9]$,
/// computes mutual information $I(A; B)$ in bits, and reorders the 20 centroids (`S0..=S19`)
/// into the 8 `Structural3DiGroup` buckets (`[3, 2, 2, 3, 3, 2, 2, 3]`, `INV-3DI-GROUP-ORDER-3`).
#[must_use]
pub fn compile_substitution_matrix_and_order_groups(
    mut weights: VqVaeEncoderWeights,
    corpus: &[HomologousDescriptorPair],
) -> Compiled3DiCodebook {
    let mut joint = [[1.0f64; VQVAE_NUM_CENTROIDS]; VQVAE_NUM_CENTROIDS]; // Laplace pseudocount
    let mut marg = [20.0f64; VQVAE_NUM_CENTROIDS];
    let mut total_obs = 400.0f64;

    for pair in corpus {
        let sa = pvault_3d::state3di::encode_descriptor_with_weights(&pair.u, &weights).as_usize();
        let sb = pvault_3d::state3di::encode_descriptor_with_weights(&pair.v, &weights).as_usize();
        if sa < VQVAE_NUM_CENTROIDS && sb < VQVAE_NUM_CENTROIDS {
            joint[sa][sb] += 1.0;
            joint[sb][sa] += 1.0;
            marg[sa] += 1.0;
            marg[sb] += 1.0;
            total_obs += 2.0;
        }
    }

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
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        weights.centroids[new_idx] = old_centroids[old_idx];
    }

    let mut mat = [[0i8; 21]; 21];
    for new_a in 0..VQVAE_NUM_CENTROIDS {
        let old_a = perm[new_a];
        for new_b in 0..new_a {
            let old_b = perm[new_b];
            let half_bit = (2.0 * raw_log_odds[old_a][old_b]).round().clamp(-8.0, 9.0);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "half_bit is clamped to [-8.0, 9.0] before i8 cast"
            )]
            let score = half_bit as i8;
            mat[new_a][new_b] = score;
            mat[new_b][new_a] = score;
        }
        let diag_half_bit = (2.0 * raw_log_odds[old_a][old_a]).round().clamp(4.0, 9.0);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "diag_half_bit is clamped to [4.0, 9.0] before i8 cast"
        )]
        {
            mat[new_a][new_a] = diag_half_bit as i8;
        }
    }

    Compiled3DiCodebook {
        weights,
        substitution_matrix: mat,
        mutual_information_bits: mi_bits,
        min_occupancy_pct: min_occ_pct,
        max_occupancy_pct: max_occ_pct,
    }
}
