//! Superposition-Free lDDT & Quaternion Kabsch / TM-Score Engine (`pvault_3d::metrics`).

use crate::nerf::{BackboneResidueAtoms, dist_sq};
use crate::state3di::{CA_BLOCK_LEN, CA_BLOCK_MIN_CHAIN_LEN, CaBlockAabb};

/// Validated $C_\alpha$ inclusion radius (`[4.0, 30.0]` Å) for superposition-free lDDT (`4 bytes`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LddtInclusionRadius(f32);

impl Default for LddtInclusionRadius {
    #[inline]
    fn default() -> Self {
        Self(15.0)
    }
}

impl LddtInclusionRadius {
    /// Constructs a validated `LddtInclusionRadius` if `r_angstroms` is finite and in `[4.0, 30.0]`.
    #[inline]
    #[must_use]
    pub fn new(r_angstroms: f32) -> Option<Self> {
        (r_angstroms.is_finite() && (4.0..=30.0).contains(&r_angstroms))
            .then_some(Self(r_angstroms))
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> f32 {
        self.0
    }
}

/// Structural fold similarity classification based on Zhang-Skolnick TM-score (`1 byte`, non-zero niche).
#[repr(u8)]
#[derive(
    Copy,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    serde::Deserialize,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum FoldSimilarityClass {
    /// $\text{TM} < 0.17$: indistinguishable from random unrelated chains.
    RandomTopology = 1,
    /// $0.17 \le \text{TM} < 0.50$: motif/local similarity in the structural twilight zone.
    TwilightZone = 2,
    /// $\text{TM} \ge 0.50$: high-confidence shared global fold ($p < 10^{-5}$).
    #[default]
    SameGlobalFold = 3,
}

const _: () = assert!(core::mem::size_of::<Option<FoldSimilarityClass>>() == 1);

impl FoldSimilarityClass {
    #[inline]
    #[must_use]
    pub fn from_tm_score(tm_score: f32) -> Self {
        if tm_score >= 0.50 {
            Self::SameGlobalFold
        } else if tm_score >= 0.17 {
            Self::TwilightZone
        } else {
            Self::RandomTopology
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RandomTopology => "random_topology",
            Self::TwilightZone => "twilight_zone",
            Self::SameGlobalFold => "same_global_fold",
        }
    }
}

/// Xu & Zhang (*Bioinformatics* 2010, 26(7):889–895, Table 1 / Fig. 4) empirical **CATH**
/// topology posterior 50% crossing midpoint ($\text{TM}_0 = 0.528$, matching CATH posterior
/// $P(F = 1 \mid \text{TM} = 0.50) \approx 0.37$ and $P(F = 1 \mid \text{TM} = 0.60) \approx 0.80$;
/// `D1-M2`).
const SAME_FOLD_PROB_MIDPOINT_TM: f64 = 0.528;
/// Logistic phase-transition steepness ($k = 19.2$, derived from the exact Xu & Zhang 2010 CATH
/// two-point logit slope $(\operatorname{logit}(0.80) - \operatorname{logit}(0.37)) / (0.60 - 0.50)
/// = 19.185$; `D1-M2`).
const SAME_FOLD_PROB_SLOPE: f64 = 19.2;

/// Estimates the posterior probability $P(F = 1 \mid \text{TM}) \in [0, 1]$ that two protein
/// structures share the same global fold given their Zhang–Skolnick `tm_score`
/// (`INV-3DI-RECALL-FOLD-PROB-3`, `D1-M2`).
///
/// Implements a smooth logistic phase-transition parameterization calibrated directly to the
/// **Xu & Zhang (*Bioinformatics* 2010, 26(7):889–895, Table 1 / Fig. 4, DOI
/// `10.1093/bioinformatics/btq066`)** empirical **CATH** topology posterior curve
/// ($P(0.17) < 0.01$, $P(0.50) \approx 0.37$, $P(0.528) = 0.50$, $P(0.60) \approx 0.80$,
/// $P(0.65) > 0.90$, $P(0.80) > 0.99$):
/// $$P(F = 1 \mid \text{TM}) = \frac{1}{1 + \exp\bigl(-19.2 \cdot (\min(\text{TM}, 1.0) - 0.528)\bigr)}$$
///
/// Non-finite (`NaN`, `±Inf`) or non-positive (`<= 0.0`) inputs fail closed to `0.0`.
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Posterior probability is bounded in [0.0, 1.0]; f64 -> f32 preserves full 24-bit mantissa"
)]
pub fn compute_same_fold_probability(tm_score: f32) -> f32 {
    if !tm_score.is_finite() || tm_score <= 0.0 {
        return 0.0;
    }
    let tm = f64::from(tm_score.min(1.0));
    let p = 1.0 / (1.0 + (-SAME_FOLD_PROB_SLOPE * (tm - SAME_FOLD_PROB_MIDPOINT_TM)).exp());
    (p as f32).clamp(0.0, 1.0)
}

/// Unit quaternion `[w, x, y, z]` with $\|q\|_2 = 1$, guaranteed to parameterize a proper
/// rotation matrix $R(q) \in SO(3)$ with $\det(R) = +1$ (`16 bytes`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct UnitQuaternion([f32; 4]);

impl Default for UnitQuaternion {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl UnitQuaternion {
    pub const IDENTITY: Self = Self([1.0, 0.0, 0.0, 0.0]);

    #[inline]
    #[must_use]
    pub const fn components(self) -> [f32; 4] {
        self.0
    }

    /// Converts the unit quaternion into a $3 \times 3$ proper rotation matrix $R \in SO(3)$.
    #[inline]
    #[must_use]
    pub fn to_rotation_matrix(self) -> [[f32; 3]; 3] {
        let [w, x, y, z] = self.0;
        let ww = w * w;
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let wx = w * x;
        let wy = w * y;
        let wz = w * z;
        let xy = x * y;
        let xz = x * z;
        let yz = y * z;
        [
            [ww + xx - yy - zz, 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), ww - xx + yy - zz, 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), ww - xx - yy + zz],
        ]
    }

    /// Normalizes a 4-component `[w, x, y, z]` array into a canonical `UnitQuaternion` (`w >= 0`).
    #[inline]
    #[must_use]
    pub fn from_unnormalized(raw: [f32; 4]) -> Self {
        let norm_sq = raw[0].mul_add(
            raw[0],
            raw[1].mul_add(raw[1], raw[2].mul_add(raw[2], raw[3] * raw[3])),
        );
        if !norm_sq.is_finite() || norm_sq < 1e-24 {
            return Self::IDENTITY;
        }
        let inv_norm = 1.0 / norm_sq.sqrt();
        let sign = if raw[0] < 0.0 { -inv_norm } else { inv_norm };
        Self([raw[0] * sign, raw[1] * sign, raw[2] * sign, raw[3] * sign])
    }

    /// Extracts a `UnitQuaternion` from a $3 \times 3$ proper rotation matrix $R \in SO(3)$
    /// via Shepperd's branch-stable trace/diagonal method (`Shepperd, 1978`).
    #[inline]
    #[must_use]
    pub fn from_rotation_matrix(r: [[f32; 3]; 3]) -> Self {
        let trace = r[0][0] + r[1][1] + r[2][2];
        let raw = if trace > 0.0 {
            let s = (trace + 1.0).sqrt() * 2.0;
            [
                0.25 * s,
                (r[2][1] - r[1][2]) / s,
                (r[0][2] - r[2][0]) / s,
                (r[1][0] - r[0][1]) / s,
            ]
        } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
            let s = (1.0 + r[0][0] - r[1][1] - r[2][2])
                .max(0.0)
                .sqrt()
                .max(1e-12)
                * 2.0;
            [
                (r[2][1] - r[1][2]) / s,
                0.25 * s,
                (r[0][1] + r[1][0]) / s,
                (r[0][2] + r[2][0]) / s,
            ]
        } else if r[1][1] > r[2][2] {
            let s = (1.0 + r[1][1] - r[0][0] - r[2][2])
                .max(0.0)
                .sqrt()
                .max(1e-12)
                * 2.0;
            [
                (r[0][2] - r[2][0]) / s,
                (r[0][1] + r[1][0]) / s,
                0.25 * s,
                (r[1][2] + r[2][1]) / s,
            ]
        } else {
            let s = (1.0 + r[2][2] - r[0][0] - r[1][1])
                .max(0.0)
                .sqrt()
                .max(1e-12)
                * 2.0;
            [
                (r[1][0] - r[0][1]) / s,
                (r[0][2] + r[2][0]) / s,
                (r[1][2] + r[2][1]) / s,
                0.25 * s,
            ]
        };
        Self::from_unnormalized(raw)
    }

    /// Spherical linear interpolation (`slerp`) along the shortest geodesic arc on $SO(3)$
    /// (`qa . qb >= 0`), with normalized linear (`nlerp`) small-angle guard when `qa . qb > 0.9995`.
    #[inline]
    #[must_use]
    pub fn slerp(self, other: Self, alpha: f32) -> Self {
        let t = if alpha.is_nan() {
            0.0
        } else {
            alpha.clamp(0.0, 1.0)
        };
        if t <= 0.0 {
            return self;
        }
        if t >= 1.0 {
            return other;
        }
        let qa = self.0;
        let mut qb = other.0;
        let mut cos_omega = qa[0].mul_add(
            qb[0],
            qa[1].mul_add(qb[1], qa[2].mul_add(qb[2], qa[3] * qb[3])),
        );
        if cos_omega < 0.0 {
            qb = [-qb[0], -qb[1], -qb[2], -qb[3]];
            cos_omega = -cos_omega;
        }
        let (wa, wb) = if cos_omega > 0.9995 {
            (1.0 - t, t)
        } else {
            let omega = cos_omega.clamp(-1.0, 1.0).acos();
            let sin_omega = omega.sin().max(1e-12);
            (
                ((1.0 - t) * omega).sin() / sin_omega,
                (t * omega).sin() / sin_omega,
            )
        };
        Self::from_unnormalized([
            wa.mul_add(qa[0], wb * qb[0]),
            wa.mul_add(qa[1], wb * qb[1]),
            wa.mul_add(qa[2], wb * qb[2]),
            wa.mul_add(qa[3], wb * qb[3]),
        ])
    }
}

/// Superposition-free $C_\alpha$ Local Distance Difference Test (lDDT) report.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LddtReport {
    pub global_lddt: f32,
    pub min_residue_lddt: f32,
    pub per_residue_lddt: Vec<f32>,
}

/// Optimal rigid-body Kabsch superposition and Zhang-Skolnick TM-score report.
///
/// `superposed_rmsd` is the all-aligned-pair $C_\alpha$ RMSD under the exact returned
/// TM-optimal rigid transform `(rotation, translation)`, guaranteeing 100% self-consistency
/// across the returned transform tuple. `global_rmsd` reports the minimum-RMSD global
/// single-Kabsch fit across all aligned pairs before iterative TM-score refinement.
#[derive(Copy, Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct KabschTmReport {
    pub superposed_rmsd: f32,
    pub global_rmsd: f32,
    pub tm_score: f32,
    pub fold_class: FoldSimilarityClass,
    pub rotation: UnitQuaternion,
    pub translation: [f32; 3],
}

/// Per-residue lDDT threshold accumulator (`8 bytes`) used for symmetric upper-triangle evaluation.
#[derive(Copy, Clone, Debug, Default)]
struct ResidueLddtAccumulator {
    preserved: u32,
    total_checks: u32,
}

/// Complete pair-weighted lDDT counts across aligned-aligned, aligned-unaligned, and
/// unaligned-unaligned reference $C_\alpha$ pairs (`Mariani et al., 2013`, `INV-S1B-4`).
struct AccumulatedLddtCounts {
    accumulators: Vec<ResidueLddtAccumulator>,
    total_au_checks: u64,
    total_uu_ordered_checks: u64,
}

#[inline]
fn accumulate_ca_lddt_span(
    ca_q_i: [f32; 3],
    ca_t_i: [f32; 3],
    acc_i: &mut ResidueLddtAccumulator,
    q_slice: &[[f32; 3]],
    t_slice: &[[f32; 3]],
    acc_tail: &mut [ResidueLddtAccumulator],
    (r0_sq, max_d_b_sq): (f32, f32),
) {
    for ((&ca_q_j, &ca_t_j), acc_j) in q_slice.iter().zip(t_slice).zip(acc_tail) {
        let d_q_sq = dist_sq(ca_q_i, ca_q_j);
        if d_q_sq < r0_sq {
            acc_i.total_checks += 4;
            acc_j.total_checks += 4;

            let d_t_sq = dist_sq(ca_t_i, ca_t_j);
            if d_t_sq >= max_d_b_sq {
                continue;
            }
            let diff = (d_q_sq.sqrt() - d_t_sq.sqrt()).abs();
            let inc = if diff < 0.5 {
                4
            } else if diff < 1.0 {
                3
            } else if diff < 2.0 {
                2
            } else {
                u32::from(diff < 4.0)
            };
            acc_i.preserved += inc;
            acc_j.preserved += inc;
        }
    }
}

#[inline]
fn count_unaligned_within_r0(
    ca_q_i: [f32; 3],
    unaligned_ca_q: &[[f32; 3]],
    unaligned_blocks: Option<&[CaBlockAabb]>,
    r0_sq: f32,
) -> u32 {
    if unaligned_ca_q.is_empty() {
        return 0;
    }
    let mut checks = 0u32;
    if let Some(blocks) = unaligned_blocks {
        let n_unali = unaligned_ca_q.len();
        for (b, blk) in blocks.iter().enumerate() {
            if blk.min_dist_sq_to_point(ca_q_i) > r0_sq {
                continue;
            }
            let u_start = b * CA_BLOCK_LEN;
            let u_end = ((b + 1) * CA_BLOCK_LEN).min(n_unali);
            for &ca_u in &unaligned_ca_q[u_start..u_end] {
                if dist_sq(ca_q_i, ca_u) < r0_sq {
                    checks += 4;
                }
            }
        }
    } else {
        for &ca_u in unaligned_ca_q {
            if dist_sq(ca_q_i, ca_u) < r0_sq {
                checks += 4;
            }
        }
    }
    checks
}

/// Counts ordered reference checks (`8` per unordered pair `{u1, u2}`) among unaligned query
/// residues satisfying `dist_sq(ca_u1, ca_u2) < r0_sq` (`INV-S1B-4`, `INV-3D-BLOCK-AABB-LEX-ORDER-1`).
fn count_unaligned_internal_pairs_within_r0(
    unaligned_ca_q: &[[f32; 3]],
    unaligned_blocks: Option<&[CaBlockAabb]>,
    r0_sq: f32,
) -> u64 {
    let n_unali = unaligned_ca_q.len();
    if n_unali < 2 {
        return 0;
    }
    let mut ordered_checks = 0u64;
    if let Some(blocks) = unaligned_blocks {
        for (i, &ca_i) in unaligned_ca_q.iter().enumerate() {
            let start_blk = (i + 1) / CA_BLOCK_LEN;
            for (b, blk) in blocks.iter().enumerate().skip(start_blk) {
                if blk.min_dist_sq_to_point(ca_i) > r0_sq {
                    continue;
                }
                let u_start = (b * CA_BLOCK_LEN).max(i + 1);
                let u_end = ((b + 1) * CA_BLOCK_LEN).min(n_unali);
                for &ca_j in &unaligned_ca_q[u_start..u_end] {
                    if dist_sq(ca_i, ca_j) < r0_sq {
                        ordered_checks += 8;
                    }
                }
            }
        }
    } else {
        for (i, &ca_i) in unaligned_ca_q.iter().enumerate() {
            for &ca_j in &unaligned_ca_q[(i + 1)..n_unali] {
                if dist_sq(ca_i, ca_j) < r0_sq {
                    ordered_checks += 8;
                }
            }
        }
    }
    ordered_checks
}

fn accumulate_ca_lddt_pairs(
    aligned_ca_q: &[[f32; 3]],
    aligned_ca_t: &[[f32; 3]],
    unaligned_ca_q: &[[f32; 3]],
    radius: LddtInclusionRadius,
) -> AccumulatedLddtCounts {
    let r0 = radius.get();
    let r0_sq = r0 * r0;
    let max_d_b = r0 + 4.0;
    let max_d_b_sq = max_d_b * max_d_b;
    let n_aligned = aligned_ca_q.len();
    let mut accumulators = vec![ResidueLddtAccumulator::default(); n_aligned];
    let mut total_au_checks = 0u64;
    let unaligned_blocks =
        (unaligned_ca_q.len() >= 32).then(|| CaBlockAabb::from_ca_slice(unaligned_ca_q));

    if n_aligned < CA_BLOCK_MIN_CHAIN_LEN {
        for a_idx in 0..n_aligned {
            let ca_q_i = aligned_ca_q[a_idx];
            let ca_t_i = aligned_ca_t[a_idx];
            let (acc_head, acc_tail) = accumulators.split_at_mut(a_idx + 1);
            let acc_i = &mut acc_head[a_idx];
            accumulate_ca_lddt_span(
                ca_q_i,
                ca_t_i,
                acc_i,
                &aligned_ca_q[(a_idx + 1)..n_aligned],
                &aligned_ca_t[(a_idx + 1)..n_aligned],
                acc_tail,
                (r0_sq, max_d_b_sq),
            );
            let au = count_unaligned_within_r0(
                ca_q_i,
                unaligned_ca_q,
                unaligned_blocks.as_deref(),
                r0_sq,
            );
            acc_i.total_checks += au;
            total_au_checks += u64::from(au);
        }
    } else {
        let aligned_blocks = CaBlockAabb::from_ca_slice(aligned_ca_q);
        for a_idx in 0..n_aligned {
            let ca_q_i = aligned_ca_q[a_idx];
            let ca_t_i = aligned_ca_t[a_idx];
            let (acc_head, acc_tail) = accumulators.split_at_mut(a_idx + 1);
            let acc_i = &mut acc_head[a_idx];
            let start_blk = (a_idx + 1) / CA_BLOCK_LEN;
            for (b, blk) in aligned_blocks.iter().enumerate().skip(start_blk) {
                if blk.min_dist_sq_to_point(ca_q_i) > r0_sq {
                    continue;
                }
                let b_start = (b * CA_BLOCK_LEN).max(a_idx + 1);
                let b_end = ((b + 1) * CA_BLOCK_LEN).min(n_aligned);
                let rel_start = b_start - (a_idx + 1);
                let rel_end = b_end - (a_idx + 1);
                accumulate_ca_lddt_span(
                    ca_q_i,
                    ca_t_i,
                    acc_i,
                    &aligned_ca_q[b_start..b_end],
                    &aligned_ca_t[b_start..b_end],
                    &mut acc_tail[rel_start..rel_end],
                    (r0_sq, max_d_b_sq),
                );
            }
            let au = count_unaligned_within_r0(
                ca_q_i,
                unaligned_ca_q,
                unaligned_blocks.as_deref(),
                r0_sq,
            );
            acc_i.total_checks += au;
            total_au_checks += u64::from(au);
        }
    }

    let total_uu_ordered_checks = count_unaligned_internal_pairs_within_r0(
        unaligned_ca_q,
        unaligned_blocks.as_deref(),
        r0_sq,
    );
    AccumulatedLddtCounts {
        accumulators,
        total_au_checks,
        total_uu_ordered_checks,
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "lDDT ratios are clamped to [0.0, 1.0]; u64 pair check sums convert cleanly to f64"
)]
fn finalize_pair_weighted_lddt(
    total_preserved: u64,
    total_aligned_checks: u64,
    counts: &AccumulatedLddtCounts,
    min_res: f32,
    any_scored: bool,
    per_residue_lddt: Vec<f32>,
) -> LddtReport {
    let total_ref_checks = total_aligned_checks
        .saturating_add(counts.total_au_checks)
        .saturating_add(counts.total_uu_ordered_checks);
    let global_lddt = if total_ref_checks == 0 {
        0.0
    } else {
        ((total_preserved as f64) / (total_ref_checks as f64)).clamp(0.0, 1.0) as f32
    };
    LddtReport {
        global_lddt,
        min_residue_lddt: if any_scored { min_res } else { 0.0 },
        per_residue_lddt,
    }
}

/// Computes the canonical pair-weighted superposition-free $C_\alpha$ Local Distance Difference
/// Test (`lDDT`, Mariani et al., *Bioinformatics* 2013) across thresholds $\{0.5, 1.0, 2.0, 4.0\}$ Å
/// within strict inclusion radius `d_ref < radius`, over all reference residue pairs $(i, j)$
/// ($i \neq j$) in `a` (`l_ref = a.len()`).
///
/// Global lDDT is `total_preserved_checks / total_ref_checks` (`0.0` when `total_ref_checks == 0`;
/// zero synthetic `1.0` injection). Any trailing unaligned reference residues (`b.len()..a.len()`)
/// contribute `0` preserved checks and `0.0` per-residue lDDT while all their reference pairs
/// remain in `total_ref_checks` (`INV-S1B-4`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Per-residue lDDT ratio is clamped to [0.0, 1.0] before f32 cast"
)]
pub fn compute_ca_lddt(
    a: &[BackboneResidueAtoms],
    b: &[BackboneResidueAtoms],
    radius: LddtInclusionRadius,
) -> LddtReport {
    let l_ref = a.len();
    let n_ali = l_ref.min(b.len());
    if l_ref == 0 {
        return LddtReport {
            global_lddt: 0.0,
            min_residue_lddt: 0.0,
            per_residue_lddt: Vec::new(),
        };
    }
    if l_ref == 1 {
        return LddtReport {
            global_lddt: 0.0,
            min_residue_lddt: 0.0,
            per_residue_lddt: vec![0.0],
        };
    }

    let ca_a: Vec<[f32; 3]> = a.iter().map(|r| r.ca).collect();
    let ca_b: Vec<[f32; 3]> = b.iter().take(n_ali).map(|r| r.ca).collect();
    let counts = accumulate_ca_lddt_pairs(&ca_a[..n_ali], &ca_b, &ca_a[n_ali..l_ref], radius);

    let mut per_residue_lddt = Vec::with_capacity(l_ref);
    let mut total_preserved = 0u64;
    let mut total_aligned_checks = 0u64;
    let mut min_res = 1.0f32;
    let mut any_scored = false;

    for &acc in &counts.accumulators {
        total_preserved += u64::from(acc.preserved);
        total_aligned_checks += u64::from(acc.total_checks);
        let res_score = if acc.total_checks == 0 {
            0.0f32
        } else {
            let s = (f64::from(acc.preserved) / f64::from(acc.total_checks)).clamp(0.0, 1.0) as f32;
            if s < min_res {
                min_res = s;
            }
            any_scored = true;
            s
        };
        per_residue_lddt.push(res_score);
    }

    if n_ali < l_ref {
        min_res = 0.0;
        any_scored = true;
        per_residue_lddt.resize(l_ref, 0.0);
    }

    finalize_pair_weighted_lddt(
        total_preserved,
        total_aligned_checks,
        &counts,
        min_res,
        any_scored,
        per_residue_lddt,
    )
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Per-residue lDDT ratio is clamped to [0.0, 1.0] before f32 cast"
)]
fn finalize_lddt_report(
    l_ref: usize,
    query_to_target: &[u32],
    counts: &AccumulatedLddtCounts,
) -> LddtReport {
    let mut per_residue_lddt = Vec::with_capacity(l_ref);
    let mut total_preserved = 0u64;
    let mut total_aligned_checks = 0u64;
    let mut min_res = 1.0f32;
    let mut any_scored = false;
    let mut a_pos = 0usize;

    for &t_mapped in query_to_target {
        let res_score = if t_mapped == u32::MAX {
            min_res = 0.0;
            any_scored = true;
            0.0f32
        } else {
            let acc = counts.accumulators[a_pos];
            a_pos += 1;
            total_preserved += u64::from(acc.preserved);
            total_aligned_checks += u64::from(acc.total_checks);
            if acc.total_checks == 0 {
                0.0f32
            } else {
                let s =
                    (f64::from(acc.preserved) / f64::from(acc.total_checks)).clamp(0.0, 1.0) as f32;
                if s < min_res {
                    min_res = s;
                }
                any_scored = true;
                s
            }
        };
        per_residue_lddt.push(res_score);
    }

    finalize_pair_weighted_lddt(
        total_preserved,
        total_aligned_checks,
        counts,
        min_res,
        any_scored,
        per_residue_lddt,
    )
}

/// Computes the canonical pair-weighted full-chain reference normalized $C_\alpha$ lDDT
/// (`Mariani et al., 2013`, `INV-S1B-4`) over an arbitrary gapped sequence/structural alignment
/// `aligned_pairs: &[(u16, u16)]` (`(query_idx, target_idx)`).
///
/// Every ordered intra-molecular reference pair $(i, j)$ ($i \neq j$) in `full_query` with strict
/// `d_ref < radius` (`15.0 Å` default) enters the global denominator (`total_ref_checks`), while
/// unaligned query residues and unaligned spatial partner residues contribute `0` preserved
/// thresholds (`INV-LDDT-FULL-QUERY-DENOMINATOR`).
#[must_use]
pub fn compute_ca_lddt_normalized(
    full_query: &[BackboneResidueAtoms],
    full_target: &[BackboneResidueAtoms],
    aligned_pairs: &[(u16, u16)],
    radius: LddtInclusionRadius,
) -> LddtReport {
    let l_ref = full_query.len();
    let l_tgt = full_target.len();
    if l_ref == 0 {
        return LddtReport {
            global_lddt: 0.0,
            min_residue_lddt: 0.0,
            per_residue_lddt: Vec::new(),
        };
    }

    let mut query_to_target = vec![u32::MAX; l_ref];
    let mut target_used = vec![false; l_tgt];
    for &(qp, tp) in aligned_pairs {
        let q_idx = usize::from(qp);
        let t_idx = usize::from(tp);
        if q_idx < l_ref
            && t_idx < l_tgt
            && query_to_target[q_idx] == u32::MAX
            && !target_used[t_idx]
        {
            query_to_target[q_idx] = u32::from(tp);
            target_used[t_idx] = true;
        }
    }

    if l_ref == 1 {
        return LddtReport {
            global_lddt: 0.0,
            min_residue_lddt: 0.0,
            per_residue_lddt: vec![0.0],
        };
    }

    let max_ali = aligned_pairs.len().min(l_ref);
    let mut aligned_ca_q = Vec::with_capacity(max_ali);
    let mut aligned_ca_t = Vec::with_capacity(max_ali);
    let mut unaligned_ca_q = Vec::new();
    for (q_idx, &t_mapped) in query_to_target.iter().enumerate() {
        if t_mapped == u32::MAX {
            unaligned_ca_q.push(full_query[q_idx].ca);
        } else {
            aligned_ca_q.push(full_query[q_idx].ca);
            aligned_ca_t.push(full_target[t_mapped as usize].ca);
        }
    }

    let counts = accumulate_ca_lddt_pairs(&aligned_ca_q, &aligned_ca_t, &unaligned_ca_q, radius);
    finalize_lddt_report(l_ref, &query_to_target, &counts)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Unit quaternion components are in [-1.0, 1.0] when converted from f64 to f32"
)]
fn solve_horn_unit_quaternion(cov: &[[f64; 3]; 3]) -> (UnitQuaternion, [[f64; 3]; 3]) {
    const IDENTITY_ROT: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

    if cov.iter().flatten().any(|v| !v.is_finite()) {
        return (UnitQuaternion::IDENTITY, IDENTITY_ROT);
    }

    let ([s00, s01, s02], [s10, s11, s12], [s20, s21, s22]) = (cov[0], cov[1], cov[2]);
    let mut f_mat = [
        [s00 + s11 + s22, s21 - s12, s02 - s20, s10 - s01],
        [s21 - s12, s00 - s11 - s22, s01 + s10, s02 + s20],
        [s02 - s20, s01 + s10, -s00 + s11 - s22, s12 + s21],
        [s10 - s01, s02 + s20, s12 + s21, -s00 - s11 + s22],
    ];
    let mut v_mat = [
        [1.0f64, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    for _sweep in 0..10 {
        for &(row_p, col_q) in &PAIRS {
            let apq = f_mat[row_p][col_q];
            if apq.abs() < 1e-15 {
                continue;
            }
            let (app, aqq) = (f_mat[row_p][row_p], f_mat[col_q][col_q]);
            let tau = (aqq - app) / (2.0 * apq);
            let tan_val = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
            let cos_val = 1.0 / (1.0 + tan_val * tan_val).sqrt();
            let sin_val = tan_val * cos_val;
            f_mat[row_p][row_p] = app - tan_val * apq;
            f_mat[col_q][col_q] = aqq + tan_val * apq;
            f_mat[row_p][col_q] = 0.0;
            f_mat[col_q][row_p] = 0.0;

            for idx in 0..4 {
                if idx != row_p && idx != col_q {
                    let (arp, arq) = (f_mat[idx][row_p], f_mat[idx][col_q]);
                    f_mat[idx][row_p] = cos_val * arp - sin_val * arq;
                    f_mat[row_p][idx] = f_mat[idx][row_p];
                    f_mat[idx][col_q] = sin_val * arp + cos_val * arq;
                    f_mat[col_q][idx] = f_mat[idx][col_q];
                }
                let (vrp, vrq) = (v_mat[idx][row_p], v_mat[idx][col_q]);
                v_mat[idx][row_p] = cos_val * vrp - sin_val * vrq;
                v_mat[idx][col_q] = sin_val * vrp + cos_val * vrq;
            }
        }
    }

    let mut best_col = 0usize;
    for col in 1..4 {
        if f_mat[col][col] > f_mat[best_col][best_col] {
            best_col = col;
        }
    }
    let mut quat = [
        v_mat[0][best_col],
        v_mat[1][best_col],
        v_mat[2][best_col],
        v_mat[3][best_col],
    ];
    let q_norm_sq = quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3];
    if !q_norm_sq.is_finite() || q_norm_sq < 1e-30 {
        return (UnitQuaternion::IDENTITY, IDENTITY_ROT);
    }
    let q_norm = q_norm_sq.sqrt();
    let sign = if quat[0] < 0.0 { -1.0 } else { 1.0 };
    for comp in &mut quat {
        *comp = (*comp / q_norm) * sign;
    }

    let unit_q = UnitQuaternion([
        quat[0] as f32,
        quat[1] as f32,
        quat[2] as f32,
        quat[3] as f32,
    ]);
    let rot = [
        [
            quat[0] * quat[0] + quat[1] * quat[1] - quat[2] * quat[2] - quat[3] * quat[3],
            2.0 * (quat[1] * quat[2] - quat[0] * quat[3]),
            2.0 * (quat[1] * quat[3] + quat[0] * quat[2]),
        ],
        [
            2.0 * (quat[1] * quat[2] + quat[0] * quat[3]),
            quat[0] * quat[0] - quat[1] * quat[1] + quat[2] * quat[2] - quat[3] * quat[3],
            2.0 * (quat[2] * quat[3] - quat[0] * quat[1]),
        ],
        [
            2.0 * (quat[1] * quat[3] - quat[0] * quat[2]),
            2.0 * (quat[2] * quat[3] + quat[0] * quat[1]),
            quat[0] * quat[0] - quat[1] * quat[1] - quat[2] * quat[2] + quat[3] * quat[3],
        ],
    ];
    (unit_q, rot)
}

const MAX_TM_INLINE_WORDS: usize = 64;
const MAX_TM_BITSET_RES: usize = u16::MAX as usize;
const TM_CUTOFF_MULTIPLIERS: [f64; 4] = [4.0, 2.0, 1.0, 0.5];
const MAX_TM_ITERATIONS: usize = 20;

#[derive(Copy, Clone)]
struct RigidSuperposition {
    unit_q: UnitQuaternion,
    rot: [[f64; 3]; 3],
    trans: [f64; 3],
}

impl RigidSuperposition {
    #[inline]
    fn transform_point(&self, pt: [f32; 3]) -> [f64; 3] {
        let bx = f64::from(pt[0]);
        let by = f64::from(pt[1]);
        let bz = f64::from(pt[2]);
        [
            self.rot[0][0] * bx + self.rot[0][1] * by + self.rot[0][2] * bz + self.trans[0],
            self.rot[1][0] * bx + self.rot[1][1] * by + self.rot[1][2] * bz + self.trans[1],
            self.rot[2][0] * bx + self.rot[2][1] * by + self.rot[2][2] * bz + self.trans[2],
        ]
    }
}

/// Hybrid inline-64-word (`512 B` stack fast path covering `0..4,096` with `0 B` heap allocation)
/// + lazy overflow bitset up to `MAX_SEQ_LEN = 65,535` (`INV-TMSCORE-UNBOUNDED-MASK-1`).
struct AlignmentSubsetMask {
    inline_words: [u64; MAX_TM_INLINE_WORDS],
    overflow_words: Vec<u64>,
    active_words: usize,
    count: usize,
}

impl AlignmentSubsetMask {
    fn with_capacity_for_residues(num_res: usize) -> Self {
        let capped = num_res.min(MAX_TM_BITSET_RES);
        let active_words = capped.div_ceil(64);
        let overflow_len = active_words.saturating_sub(MAX_TM_INLINE_WORDS);
        let overflow_words = if overflow_len == 0 {
            Vec::new()
        } else {
            vec![0; overflow_len]
        };
        Self {
            inline_words: [0; MAX_TM_INLINE_WORDS],
            overflow_words,
            active_words,
            count: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        let inline_n = self.active_words.min(MAX_TM_INLINE_WORDS);
        self.inline_words[..inline_n].fill(0);
        self.overflow_words.fill(0);
        self.count = 0;
    }

    #[inline]
    fn insert(&mut self, idx: usize) {
        let word_idx = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if word_idx < MAX_TM_INLINE_WORDS {
            if (self.inline_words[word_idx] & bit) == 0 {
                self.inline_words[word_idx] |= bit;
                self.count += 1;
            }
        } else if let Some(slot) = self.overflow_words.get_mut(word_idx - MAX_TM_INLINE_WORDS)
            && (*slot & bit) == 0
        {
            *slot |= bit;
            self.count += 1;
        }
    }

    #[inline]
    fn equals(&self, other: &Self) -> bool {
        if self.count != other.count || self.active_words != other.active_words {
            return false;
        }
        let inline_n = self.active_words.min(MAX_TM_INLINE_WORDS);
        self.inline_words[..inline_n] == other.inline_words[..inline_n]
            && self.overflow_words == other.overflow_words
    }

    #[inline]
    fn for_each_index<F: FnMut(usize)>(&self, limit: usize, mut visit: F) {
        let inline_n = self.active_words.min(MAX_TM_INLINE_WORDS);
        for (w_idx, &raw_word) in self.inline_words[..inline_n].iter().enumerate() {
            let mut word = raw_word;
            let base = w_idx << 6;
            while word != 0 {
                let idx = base + (word.trailing_zeros() as usize);
                if idx >= limit {
                    return;
                }
                visit(idx);
                word &= word - 1;
            }
        }
        for (ov_idx, &raw_word) in self.overflow_words.iter().enumerate() {
            let mut word = raw_word;
            let base = (MAX_TM_INLINE_WORDS + ov_idx) << 6;
            while word != 0 {
                let idx = base + (word.trailing_zeros() as usize);
                if idx >= limit {
                    return;
                }
                visit(idx);
                word &= word - 1;
            }
        }
    }
}

struct TmRefineContext {
    d0: f64,
    d0_sq: f64,
    prev_mask: AlignmentSubsetMask,
    curr_mask: AlignmentSubsetMask,
    best_sum_tm: f64,
    best_sup: RigidSuperposition,
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Alignment length fits well within 53-bit f64 mantissa"
)]
fn fit_kabsch_slice(
    aligned_q: &[BackboneResidueAtoms],
    aligned_t: &[BackboneResidueAtoms],
) -> RigidSuperposition {
    let n = aligned_q.len().min(aligned_t.len());
    let inv_n = 1.0 / (n as f64);
    let mut mean_a = [0.0f64; 3];
    let mut mean_b = [0.0f64; 3];
    for idx in 0..n {
        for axis in 0..3 {
            mean_a[axis] += f64::from(aligned_q[idx].ca[axis]);
            mean_b[axis] += f64::from(aligned_t[idx].ca[axis]);
        }
    }
    for axis in 0..3 {
        mean_a[axis] *= inv_n;
        mean_b[axis] *= inv_n;
    }

    let mut cov = [[0.0f64; 3]; 3];
    for idx in 0..n {
        let xa = [
            f64::from(aligned_q[idx].ca[0]) - mean_a[0],
            f64::from(aligned_q[idx].ca[1]) - mean_a[1],
            f64::from(aligned_q[idx].ca[2]) - mean_a[2],
        ];
        let yb = [
            f64::from(aligned_t[idx].ca[0]) - mean_b[0],
            f64::from(aligned_t[idx].ca[1]) - mean_b[1],
            f64::from(aligned_t[idx].ca[2]) - mean_b[2],
        ];
        for row_p in 0..3 {
            for col_q in 0..3 {
                cov[row_p][col_q] += xa[row_p] * yb[col_q];
            }
        }
    }

    let (unit_q, rot) = solve_horn_unit_quaternion(&cov);
    let mut trans = [0.0f64; 3];
    for row in 0..3 {
        trans[row] = mean_a[row]
            - (rot[row][0] * mean_b[0] + rot[row][1] * mean_b[1] + rot[row][2] * mean_b[2]);
    }
    RigidSuperposition { unit_q, rot, trans }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Subset count <= 65535 fits well within 53-bit f64 mantissa"
)]
fn fit_kabsch_masked(
    aligned_q: &[BackboneResidueAtoms],
    aligned_t: &[BackboneResidueAtoms],
    mask: &AlignmentSubsetMask,
) -> Option<RigidSuperposition> {
    if mask.count < 3 {
        return None;
    }
    let limit = aligned_q.len().min(aligned_t.len()).min(MAX_TM_BITSET_RES);
    let inv_n = 1.0 / (mask.count as f64);
    let mut mean_a = [0.0f64; 3];
    let mut mean_b = [0.0f64; 3];
    mask.for_each_index(limit, |idx| {
        for axis in 0..3 {
            mean_a[axis] += f64::from(aligned_q[idx].ca[axis]);
            mean_b[axis] += f64::from(aligned_t[idx].ca[axis]);
        }
    });
    for axis in 0..3 {
        mean_a[axis] *= inv_n;
        mean_b[axis] *= inv_n;
    }

    let mut cov = [[0.0f64; 3]; 3];
    mask.for_each_index(limit, |idx| {
        let xa = [
            f64::from(aligned_q[idx].ca[0]) - mean_a[0],
            f64::from(aligned_q[idx].ca[1]) - mean_a[1],
            f64::from(aligned_q[idx].ca[2]) - mean_a[2],
        ];
        let yb = [
            f64::from(aligned_t[idx].ca[0]) - mean_b[0],
            f64::from(aligned_t[idx].ca[1]) - mean_b[1],
            f64::from(aligned_t[idx].ca[2]) - mean_b[2],
        ];
        for row_p in 0..3 {
            for col_q in 0..3 {
                cov[row_p][col_q] += xa[row_p] * yb[col_q];
            }
        }
    });

    let (unit_q, rot) = solve_horn_unit_quaternion(&cov);
    let mut trans = [0.0f64; 3];
    for row in 0..3 {
        trans[row] = mean_a[row]
            - (rot[row][0] * mean_b[0] + rot[row][1] * mean_b[1] + rot[row][2] * mean_b[2]);
    }
    Some(RigidSuperposition { unit_q, rot, trans })
}

#[inline]
fn evaluate_tm_and_collect_subset(
    aligned_q: &[BackboneResidueAtoms],
    aligned_t: &[BackboneResidueAtoms],
    sup: &RigidSuperposition,
    d0_sq: f64,
    cutoff_sq: f64,
    out_mask: &mut AlignmentSubsetMask,
) -> f64 {
    let num_res = aligned_q.len().min(aligned_t.len()).min(MAX_TM_BITSET_RES);
    out_mask.clear();
    let mut sum_tm = 0.0f64;
    for idx in 0..num_res {
        let b_rot = sup.transform_point(aligned_t[idx].ca);
        let dx = f64::from(aligned_q[idx].ca[0]) - b_rot[0];
        let dy = f64::from(aligned_q[idx].ca[1]) - b_rot[1];
        let dz = f64::from(aligned_q[idx].ca[2]) - b_rot[2];
        let d_sq = dx * dx + dy * dy + dz * dz;
        sum_tm += 1.0 / (1.0 + d_sq / d0_sq);
        if d_sq < cutoff_sq {
            out_mask.insert(idx);
        }
    }
    sum_tm
}

fn refine_seed_superposition(
    aligned_q: &[BackboneResidueAtoms],
    aligned_t: &[BackboneResidueAtoms],
    seed_sup: RigidSuperposition,
    ctx: &mut TmRefineContext,
) {
    for mult in TM_CUTOFF_MULTIPLIERS {
        let cutoff = mult * ctx.d0;
        let cutoff_sq = cutoff * cutoff;
        let mut sup = seed_sup;
        ctx.prev_mask.clear();
        for _iter in 0..MAX_TM_ITERATIONS {
            let sum_tm = evaluate_tm_and_collect_subset(
                aligned_q,
                aligned_t,
                &sup,
                ctx.d0_sq,
                cutoff_sq,
                &mut ctx.curr_mask,
            );
            if sum_tm > ctx.best_sum_tm {
                ctx.best_sum_tm = sum_tm;
                ctx.best_sup = sup;
            }
            if ctx.curr_mask.count < 3 || ctx.curr_mask.equals(&ctx.prev_mask) {
                break;
            }
            let Some(next_sup) = fit_kabsch_masked(aligned_q, aligned_t, &ctx.curr_mask) else {
                break;
            };
            core::mem::swap(&mut ctx.prev_mask, &mut ctx.curr_mask);
            sup = next_sup;
        }
    }
}

/// Computes optimal proper rigid-body $C_\alpha$ superposition (`target_b` rotated/translated onto `ref_a`)
/// via Horn's $4 \times 4$ symmetric quaternion eigensystem (`10` fixed Jacobi sweeps on the stack,
/// zero heap allocations) alongside the Zhang-Skolnick TM-score normalized by `target_b.len().max(ref_a.len())`.
#[inline]
#[must_use]
pub fn compute_kabsch_tm_score(
    ref_a: &[BackboneResidueAtoms],
    target_b: &[BackboneResidueAtoms],
) -> KabschTmReport {
    compute_kabsch_tm_score_normalized(ref_a, target_b, target_b.len().max(ref_a.len()))
}

fn refine_multiscale_tm_superposition(
    aligned_q: &[BackboneResidueAtoms],
    aligned_t: &[BackboneResidueAtoms],
    initial_sup: RigidSuperposition,
    initial_sum_tm: f64,
    d0: f64,
) -> (f64, RigidSuperposition) {
    let num_res = aligned_q.len();
    let mut ctx = TmRefineContext {
        d0,
        d0_sq: d0 * d0,
        prev_mask: AlignmentSubsetMask::with_capacity_for_residues(num_res),
        curr_mask: AlignmentSubsetMask::with_capacity_for_residues(num_res),
        best_sum_tm: initial_sum_tm,
        best_sup: initial_sup,
    };
    let raw_lengths = [
        num_res,
        (num_res / 2).max(4),
        (num_res / 4).max(4),
        (num_res / 8).max(4),
        (num_res / 16).max(4),
        4,
    ];
    let mut seed_lengths = [0usize; 6];
    let mut num_seed_lengths = 0usize;
    for len in raw_lengths {
        let clamped = len.min(num_res);
        if clamped >= 4 && !seed_lengths[..num_seed_lengths].contains(&clamped) {
            seed_lengths[num_seed_lengths] = clamped;
            num_seed_lengths += 1;
        }
    }

    for &seed_len in &seed_lengths[..num_seed_lengths] {
        let stride = (seed_len / 4).max(num_res / 32).max(1);
        let max_start = num_res - seed_len;
        let mut start = 0usize;
        loop {
            let seed_sup = if start == 0 && seed_len == num_res {
                initial_sup
            } else {
                fit_kabsch_slice(
                    &aligned_q[start..start + seed_len],
                    &aligned_t[start..start + seed_len],
                )
            };
            refine_seed_superposition(aligned_q, aligned_t, seed_sup, &mut ctx);
            if start >= max_start {
                break;
            }
            start = (start + stride).min(max_start);
        }
    }
    (ctx.best_sum_tm, ctx.best_sup)
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Coordinates and RMSD are converted from f64 accumulator precision to f32"
)]
fn compute_superposed_ca_rmsd(
    aligned_q: &[BackboneResidueAtoms],
    aligned_t: &[BackboneResidueAtoms],
    sup: &RigidSuperposition,
) -> f32 {
    let num_res = aligned_q.len().min(aligned_t.len());
    if num_res == 0 {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for idx in 0..num_res {
        let b_rot = sup.transform_point(aligned_t[idx].ca);
        let dx = f64::from(aligned_q[idx].ca[0]) - b_rot[0];
        let dy = f64::from(aligned_q[idx].ca[1]) - b_rot[1];
        let dz = f64::from(aligned_q[idx].ca[2]) - b_rot[2];
        sum_sq += dx * dx + dy * dy + dz * dz;
    }
    (sum_sq / (num_res as f64)).max(0.0).sqrt() as f32
}

/// Computes optimal proper rigid-body $C_\alpha$ superposition over the $L_{\text{ali}}$ aligned pairs
/// (`aligned_q`, `aligned_t`), exposing both the global single-Kabsch RMSD (`global_rmsd`) and the
/// self-consistent RMSD (`superposed_rmsd`) of the exact returned TM-optimal `(rotation, translation)`
/// maximizing fixed-alignment `tm_score` via Zhang & Skolnick (2004) iterative distance-filtered Kabsch superposition
/// normalized by `d_0(L_target) = max(0.5, 1.24 * cbrt(max(L_target, 15) - 15) - 1.8)`
/// and outer `1 / L_target` sum by `target_norm_len.max(L_ali)` (`Zhang & Skolnick, 2004`, `INV-TMSCORE-TARGET-NORM`).
///
/// Note: optimizes rigid-body superposition on a fixed residue pairing (TM-score, Zhang & Skolnick 2004),
/// unlike TM-align (Zhang & Skolnick 2005) which re-runs Needleman-Wunsch alignment per iteration.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Coordinates and TM-score/RMSD outputs are converted from f64 accumulator precision to f32"
)]
pub fn compute_kabsch_tm_score_normalized(
    aligned_q: &[BackboneResidueAtoms],
    aligned_t: &[BackboneResidueAtoms],
    target_norm_len: usize,
) -> KabschTmReport {
    let num_res = aligned_q.len().min(aligned_t.len());
    if num_res == 0 {
        return KabschTmReport {
            superposed_rmsd: 0.0,
            global_rmsd: 0.0,
            tm_score: 0.0,
            fold_class: FoldSimilarityClass::RandomTopology,
            rotation: UnitQuaternion::IDENTITY,
            translation: [0.0; 3],
        };
    }

    let inv_n = 1.0 / (num_res as f64);
    let initial_sup = fit_kabsch_slice(&aligned_q[..num_res], &aligned_t[..num_res]);

    // Zhang-Skolnick length scale d_0(L_target) and outer 1 / L_target normalization
    let norm_len = target_norm_len.max(num_res);
    let inv_norm_len = 1.0 / (norm_len as f64);
    let l_eff = (norm_len.max(15) as f64) - 15.0;
    let d0 = (1.24 * l_eff.cbrt() - 1.8).max(0.5);
    let d0_sq = d0 * d0;

    let mut sum_sq_err = 0.0f64;
    let mut best_sum_tm = 0.0f64;
    for idx in 0..num_res {
        let b_rot = initial_sup.transform_point(aligned_t[idx].ca);
        let dx = f64::from(aligned_q[idx].ca[0]) - b_rot[0];
        let dy = f64::from(aligned_q[idx].ca[1]) - b_rot[1];
        let dz = f64::from(aligned_q[idx].ca[2]) - b_rot[2];
        let d_sq = dx * dx + dy * dy + dz * dz;
        sum_sq_err += d_sq;
        best_sum_tm += 1.0 / (1.0 + d_sq / d0_sq);
    }

    let global_rmsd = (sum_sq_err * inv_n).max(0.0).sqrt() as f32;
    let initial_sum_tm = best_sum_tm;
    let mut best_sup = initial_sup;

    // Zhang & Skolnick (2004) iterative distance-filtered fixed-alignment superposition over multi-scale seed fragments
    if num_res >= 4 && sum_sq_err > 1e-10 {
        (best_sum_tm, best_sup) = refine_multiscale_tm_superposition(
            &aligned_q[..num_res],
            &aligned_t[..num_res],
            initial_sup,
            best_sum_tm,
            d0,
        );
    }

    let superposed_rmsd = if best_sum_tm > initial_sum_tm {
        compute_superposed_ca_rmsd(&aligned_q[..num_res], &aligned_t[..num_res], &best_sup)
    } else {
        global_rmsd
    };

    let tm_score = (best_sum_tm * inv_norm_len).clamp(0.0, 1.0) as f32;
    let fold_class = FoldSimilarityClass::from_tm_score(tm_score);

    KabschTmReport {
        superposed_rmsd,
        global_rmsd,
        tm_score,
        fold_class,
        rotation: best_sup.unit_q,
        translation: [
            best_sup.trans[0] as f32,
            best_sup.trans[1] as f32,
            best_sup.trans[2] as f32,
        ],
    }
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Test harness synthetic residue indices and angles"
)]
mod tests {
    use super::*;
    use crate::nerf::synthesize_ideal_backbone;
    use pvault_core::types::Residue;
    use std::f32::consts::PI;

    fn build_synthetic_chain(len: usize, seed_offset: usize) -> Vec<BackboneResidueAtoms> {
        let seq: Vec<Residue> = (0..len)
            .map(|i| Residue::ALL[(i + seed_offset) % 20])
            .collect();
        let angles: Vec<(f32, f32, f32)> = (0..len)
            .map(|i| {
                let k = (i + seed_offset) % 40;
                let (phi_d, psi_d) = if k < 18 {
                    (-57.0, -47.0)
                } else if k < 30 {
                    (-128.0, 124.0)
                } else {
                    (-75.0 + (k as f32 * 4.0), 20.0)
                };
                (phi_d * PI / 180.0, psi_d * PI / 180.0, PI)
            })
            .collect();
        synthesize_ideal_backbone(&seq, &angles)
    }

    #[test]
    fn test_rm53_full_chain_self_alignment_vs_local_motif_normalization() {
        let len_full = 400usize;
        let query_400 = build_synthetic_chain(len_full, 0);
        let target_400 = build_synthetic_chain(len_full, 17);

        // (a) Full-chain self-alignment achieves TM-score == 1.0 and lDDT == 1.0
        let full_pairs: Vec<(u16, u16)> = (0..len_full as u16).map(|i| (i, i)).collect();
        let tm_self = compute_kabsch_tm_score_normalized(&query_400, &query_400, len_full);
        let lddt_self = compute_ca_lddt_normalized(
            &query_400,
            &query_400,
            &full_pairs,
            LddtInclusionRadius::default(),
        );
        assert!(
            (tm_self.tm_score - 1.0).abs() < 1e-6,
            "Expected full self TM-score == 1.0, got {}",
            tm_self.tm_score
        );
        assert_eq!(tm_self.fold_class, FoldSimilarityClass::SameGlobalFold);
        assert!(
            (lddt_self.global_lddt - 1.0).abs() < 1e-6,
            "Expected full self lDDT == 1.0, got {}",
            lddt_self.global_lddt
        );

        // (b) 12-residue local helix match embedded in a 400-residue chain yields TM-score < 0.05 and lDDT < 0.15
        let local_len = 12usize;
        let q_start = 120usize;
        let t_start = 240usize;
        let paired_q = &query_400[q_start..q_start + local_len];
        // Even when the 12-residue segment is an exact rigid copy of query_400[q_start..q_start+12]:
        let paired_t = &query_400[q_start..q_start + local_len];
        let local_pairs: Vec<(u16, u16)> = (0..local_len)
            .map(|k| ((q_start + k) as u16, (t_start + k) as u16))
            .collect();

        let tm_local = compute_kabsch_tm_score_normalized(paired_q, paired_t, target_400.len());
        assert!(
            tm_local.tm_score < 0.05,
            "Expected 12-residue local match in 400-aa target to have TM-score < 0.05, got {}",
            tm_local.tm_score
        );
        assert_eq!(tm_local.fold_class, FoldSimilarityClass::RandomTopology);

        let lddt_local = compute_ca_lddt_normalized(
            &query_400,
            &target_400,
            &local_pairs,
            LddtInclusionRadius::default(),
        );
        assert!(
            lddt_local.global_lddt < 0.15,
            "Expected 12-residue local match in 400-aa query to have lDDT < 0.15, got {}",
            lddt_local.global_lddt
        );

        // Also verify direct unequal-slice call compute_ca_lddt(&query_400, paired_t, ...)
        let lddt_slice = compute_ca_lddt(&query_400, paired_t, LddtInclusionRadius::default());
        assert!(
            lddt_slice.global_lddt < 0.15,
            "Expected unequal-slice compute_ca_lddt(400, 12) to have lDDT < 0.15, got {}",
            lddt_slice.global_lddt
        );
    }

    #[test]
    fn empty_chain_tm_score_returns_zero_random_topology() {
        let empty: &[BackboneResidueAtoms] = &[];
        let rep0 = compute_kabsch_tm_score_normalized(empty, empty, 0);
        assert_eq!(rep0.tm_score, 0.0);
        assert_eq!(rep0.fold_class, FoldSimilarityClass::RandomTopology);
        let rep_full = compute_kabsch_tm_score(empty, empty);
        assert_eq!(rep_full.tm_score, 0.0);
        assert_eq!(rep_full.fold_class, FoldSimilarityClass::RandomTopology);
        let rep_norm = compute_kabsch_tm_score_normalized(empty, empty, 100);
        assert_eq!(rep_norm.tm_score, 0.0);
        assert_eq!(rep_norm.fold_class, FoldSimilarityClass::RandomTopology);
    }

    #[test]
    fn test_unit_quaternion_from_rotation_matrix_and_slerp() {
        let q_orig = UnitQuaternion::from_unnormalized([0.45, -0.62, 0.31, 0.56]);
        let r_mat = q_orig.to_rotation_matrix();
        let q_roundtrip = UnitQuaternion::from_rotation_matrix(r_mat);
        let r_roundtrip = q_roundtrip.to_rotation_matrix();
        for row in 0..3 {
            for col in 0..3 {
                assert!(
                    (r_mat[row][col] - r_roundtrip[row][col]).abs() < 1e-5,
                    "Matrix mismatch at ({row}, {col}): {} vs {}",
                    r_mat[row][col],
                    r_roundtrip[row][col]
                );
            }
        }

        // Shortest-arc slerp invariance under antipodal sign flip (-q represents same SO(3) rotation)
        let q_a = UnitQuaternion::from_unnormalized([0.8, 0.3, -0.4, 0.2]);
        let q_b = UnitQuaternion::from_unnormalized([0.2, -0.7, 0.5, 0.4]);
        let q_b_neg = UnitQuaternion([-q_b.0[0], -q_b.0[1], -q_b.0[2], -q_b.0[3]]);
        let mid_pos = q_a.slerp(q_b, 0.5).to_rotation_matrix();
        let mid_neg = q_a.slerp(q_b_neg, 0.5).to_rotation_matrix();
        for row in 0..3 {
            for col in 0..3 {
                assert!((mid_pos[row][col] - mid_neg[row][col]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_iterative_tm_align_hinged_domains_exceeds_single_kabsch() {
        let len = 80usize;
        let ref_chain = build_synthetic_chain(len, 0);

        // Identical structures preserve superposed_rmsd == 0.0 and tm_score == 1.0
        let self_report = compute_kabsch_tm_score(&ref_chain, &ref_chain);
        assert!(self_report.superposed_rmsd < 1e-5);
        assert!((self_report.tm_score - 1.0).abs() < 1e-6);

        // Construct a two-domain variant where Domain 1 (residues 0..56) is intact
        // and Domain 2 / C-terminal flexible hinge (residues 56..80) is displaced by a rigid hinge rotation + shift.
        let mut hinged_chain = ref_chain.clone();
        let pivot = ref_chain[55].ca;
        let (sin_h, cos_h) = (0.85f32).sin_cos();
        for atom in &mut hinged_chain[56..] {
            for pt in [
                &mut atom.n,
                &mut atom.ca,
                &mut atom.c,
                &mut atom.o,
                &mut atom.cb,
            ] {
                let dx = pt[0] - pivot[0];
                let dy = pt[1] - pivot[1];
                let dz = pt[2] - pivot[2];
                pt[0] = pivot[0] + dx * cos_h - dy * sin_h + 14.0;
                pt[1] = pivot[1] + dx * sin_h + dy * cos_h - 11.0;
                pt[2] = pivot[2] + dz + 9.0;
            }
        }

        // Compute the single unweighted all-pair Kabsch TM-score baseline
        let single_sup = fit_kabsch_slice(&ref_chain, &hinged_chain);
        let l_eff = (len.max(15) as f64) - 15.0;
        let d0 = (1.24 * l_eff.cbrt() - 1.8).max(0.5);
        let d0_sq = d0 * d0;
        let mut single_sum_sq = 0.0f64;
        let mut single_sum_tm = 0.0f64;
        for idx in 0..len {
            let b_rot = single_sup.transform_point(hinged_chain[idx].ca);
            let dx = f64::from(ref_chain[idx].ca[0]) - b_rot[0];
            let dy = f64::from(ref_chain[idx].ca[1]) - b_rot[1];
            let dz = f64::from(ref_chain[idx].ca[2]) - b_rot[2];
            let d_sq = dx * dx + dy * dy + dz * dz;
            single_sum_sq += d_sq;
            single_sum_tm += 1.0 / (1.0 + d_sq / d0_sq);
        }
        let expected_rmsd = (single_sum_sq / (len as f64)).sqrt() as f32;
        let single_kabsch_tm = (single_sum_tm / (len as f64)) as f32;

        let report = compute_kabsch_tm_score(&ref_chain, &hinged_chain);
        assert!(
            (report.global_rmsd - expected_rmsd).abs() < 1e-5,
            "Global all-pair Kabsch RMSD must be preserved: expected {expected_rmsd}, got {}",
            report.global_rmsd
        );
        // Verify 100% self-consistency between returned (rotation, translation) and superposed_rmsd
        let rot = report.rotation.to_rotation_matrix();
        let tr = report.translation;
        let mut xform_sum_sq = 0.0f64;
        for idx in 0..len {
            let ca_t = hinged_chain[idx].ca;
            let rx =
                f64::from(rot[0][0] * ca_t[0] + rot[0][1] * ca_t[1] + rot[0][2] * ca_t[2] + tr[0]);
            let ry =
                f64::from(rot[1][0] * ca_t[0] + rot[1][1] * ca_t[1] + rot[1][2] * ca_t[2] + tr[1]);
            let rz =
                f64::from(rot[2][0] * ca_t[0] + rot[2][1] * ca_t[1] + rot[2][2] * ca_t[2] + tr[2]);
            let dx = f64::from(ref_chain[idx].ca[0]) - rx;
            let dy = f64::from(ref_chain[idx].ca[1]) - ry;
            let dz = f64::from(ref_chain[idx].ca[2]) - rz;
            xform_sum_sq += dx * dx + dy * dy + dz * dz;
        }
        let expected_superposed_rmsd = (xform_sum_sq / (len as f64)).sqrt() as f32;
        assert!(
            (report.superposed_rmsd - expected_superposed_rmsd).abs() < 1e-4,
            "superposed_rmsd ({}) must match RMSD of returned (rotation, translation) ({expected_superposed_rmsd})",
            report.superposed_rmsd
        );
        assert!(
            report.superposed_rmsd >= report.global_rmsd - 1e-5,
            "TM-optimal rigid transform RMSD ({}) must be >= global minimum Kabsch RMSD ({})",
            report.superposed_rmsd,
            report.global_rmsd
        );
        assert!(
            report.tm_score > single_kabsch_tm + 0.12,
            "Iterative TM-align ({}) must strictly exceed single unweighted Kabsch TM-score ({single_kabsch_tm}) on hinged multi-domain structure",
            report.tm_score
        );
        assert!(
            report.tm_score >= 0.70,
            "70% intact domain should achieve TM-score >= 0.70 when locked onto Domain 1, got {}",
            report.tm_score
        );
    }

    #[test]
    fn test_ca_lddt_block_aabb_bit_exact_equivalence() {
        let radius = LddtInclusionRadius::default();
        let r0_sq = radius.get() * radius.get();
        let max_d_b_sq = (radius.get() + 4.0) * (radius.get() + 4.0);

        for len in [0usize, 1, 32, 47, 48, 250, 393] {
            let q_chain = build_synthetic_chain(len, 0);
            let mut t_chain = build_synthetic_chain(len, 1);
            for (idx, atom) in t_chain.iter_mut().enumerate() {
                #[expect(clippy::cast_precision_loss, reason = "test length <= 393 fits in f32")]
                let fidx = idx as f32;
                atom.ca[0] += (fidx * 0.13).sin() * 0.9;
                atom.ca[1] -= (fidx * 0.11).cos() * 0.7;
            }

            // Leave ~20% of residues unaligned (spanning > 32 residues at len = 250, 393)
            #[expect(
                clippy::cast_possible_truncation,
                reason = "test length <= 393 fits in u16"
            )]
            let aligned_pairs: Vec<(u16, u16)> = (0..len)
                .filter(|&i| i % 5 != 3)
                .map(|i| (i as u16, i as u16))
                .collect();

            let rep = compute_ca_lddt_normalized(&q_chain, &t_chain, &aligned_pairs, radius);
            if len <= 1 {
                continue;
            }

            let aligned_ca_q: Vec<[f32; 3]> = aligned_pairs
                .iter()
                .map(|&(qp, _)| q_chain[usize::from(qp)].ca)
                .collect();
            let aligned_ca_t: Vec<[f32; 3]> = aligned_pairs
                .iter()
                .map(|&(_, tp)| t_chain[usize::from(tp)].ca)
                .collect();
            let unaligned_ca_q: Vec<[f32; 3]> = (0..len)
                .filter(|&i| i % 5 == 3)
                .map(|i| q_chain[i].ca)
                .collect();

            let acc_pruned =
                accumulate_ca_lddt_pairs(&aligned_ca_q, &aligned_ca_t, &unaligned_ca_q, radius);
            let n_ali = aligned_ca_q.len();
            let mut acc_ref = vec![ResidueLddtAccumulator::default(); n_ali];
            let mut ref_au = 0u64;
            for a_idx in 0..n_ali {
                let ca_q_i = aligned_ca_q[a_idx];
                let ca_t_i = aligned_ca_t[a_idx];
                let (head, tail) = acc_ref.split_at_mut(a_idx + 1);
                accumulate_ca_lddt_span(
                    ca_q_i,
                    ca_t_i,
                    &mut head[a_idx],
                    &aligned_ca_q[(a_idx + 1)..n_ali],
                    &aligned_ca_t[(a_idx + 1)..n_ali],
                    tail,
                    (r0_sq, max_d_b_sq),
                );
                let au = count_unaligned_within_r0(ca_q_i, &unaligned_ca_q, None, r0_sq);
                head[a_idx].total_checks += au;
                ref_au += u64::from(au);
            }
            let ref_uu = count_unaligned_internal_pairs_within_r0(&unaligned_ca_q, None, r0_sq);
            for (pruned, exact) in acc_pruned.accumulators.iter().zip(acc_ref.iter()) {
                assert_eq!(pruned.preserved, exact.preserved);
                assert_eq!(pruned.total_checks, exact.total_checks);
            }
            assert_eq!(acc_pruned.total_au_checks, ref_au);
            assert_eq!(acc_pruned.total_uu_ordered_checks, ref_uu);
            assert!(rep.global_lddt.is_finite());
        }
    }

    #[test]
    fn test_pair_weighted_mariani_global_lddt_core_vs_tail_and_strict_boundary() {
        let mk = |ca: [f32; 3]| BackboneResidueAtoms {
            n: [ca[0] - 1.0, ca[1], ca[2]],
            ca,
            c: [ca[0] + 1.0, ca[1], ca[2]],
            o: [ca[0] + 1.0, ca[1] + 1.0, ca[2]],
            cb: [ca[0], ca[1] - 1.0, ca[2]],
        };

        // Analytical Mariani et al. (2013) pair-weighted vs unweighted-mean discriminator:
        // - 60-aa core on a circle of radius R = 10.35 Å: every core residue has exactly 30
        //   neighbors within R0 = 15.0 Å (chord(15) = 14.64 Å < 15.0 < chord(16) = 15.38 Å)
        //   and identical target coords -> per-residue lDDT = 1.00.
        // - 40-aa tail 200 Å away on a zig-zag circle (R = 28.0 Å, z_k = (-1)^k * 3.3 Å):
        //   every tail residue has exactly 6 neighbors within 15.0 Å (d(1) = 7.93 Å,
        //   d(2) = 8.76 Å, d(3) = 14.64 Å < 15.0 < d(4) = 17.31 Å). Scaling target tail
        //   coords by 1.26x shifts every tail pair distance by 2.06..3.81 Å (in [2.0, 4.0) ->
        //   exact 1/4 = 0.25 per-residue lDDT).
        let mut ref_atoms = Vec::with_capacity(100);
        let mut mod_atoms = Vec::with_capacity(100);
        let r_core = 10.35_f32;
        for k in 0..60usize {
            #[expect(clippy::cast_precision_loss, reason = "k < 60 exact in f32")]
            let theta = 2.0 * PI * (k as f32) / 60.0;
            let pt = [r_core * theta.cos(), r_core * theta.sin(), 0.0];
            ref_atoms.push(mk(pt));
            mod_atoms.push(mk(pt));
        }
        let r_tail = 28.0_f32;
        for k in 0..40usize {
            #[expect(clippy::cast_precision_loss, reason = "k < 40 exact in f32")]
            let theta = 2.0 * PI * (k as f32) / 40.0;
            let z = if k % 2 == 0 { 3.3_f32 } else { -3.3_f32 };
            let x = r_tail * theta.cos();
            let y = r_tail * theta.sin();
            ref_atoms.push(mk([200.0 + x, y, z]));
            mod_atoms.push(mk([200.0 + 1.26 * x, 1.26 * y, 1.26 * z]));
        }

        let rep = compute_ca_lddt(&ref_atoms, &mod_atoms, LddtInclusionRadius::default());
        // Verify exact per-residue scores: 60 core residues at 1.00, 40 tail residues at 0.25
        for (i, &s) in rep.per_residue_lddt.iter().enumerate().take(60) {
            assert!((s - 1.0).abs() < 1e-6, "core residue {i} lDDT = {s}");
        }
        for (i, &s) in rep.per_residue_lddt.iter().enumerate().skip(60) {
            assert!((s - 0.25).abs() < 1e-6, "tail residue {i} lDDT = {s}");
        }
        // Unweighted mean would be (60*1.0 + 40*0.25)/100 = 0.700;
        // Canonical Mariani et al. (2013) pair-weighted global lDDT = (60*30*1.0 + 40*6*0.25)/(60*30 + 40*6) = 1860/2040 = 0.911765!
        let expected = 1860.0_f32 / 2040.0_f32;
        assert!(
            (rep.global_lddt - expected).abs() < 1e-5,
            "Expected pair-weighted global lDDT = {expected:.6} (~0.912, NOT 0.700), got {:.6}",
            rep.global_lddt
        );
        assert!((rep.min_residue_lddt - 0.25).abs() < 1e-6);

        // Strict `< r0_sq` boundary & zero synthetic `1.0` when `total_checks == 0`:
        // Two residues separated by EXACTLY 15.0 Å have 0 reference pairs under strict `d < 15.0`.
        let exact_r0 = [mk([0.0, 0.0, 0.0]), mk([15.0, 0.0, 0.0])];
        let rep_boundary = compute_ca_lddt(&exact_r0, &exact_r0, LddtInclusionRadius::default());
        assert_eq!(rep_boundary.global_lddt, 0.0);
        assert_eq!(rep_boundary.min_residue_lddt, 0.0);
        assert_eq!(rep_boundary.per_residue_lddt, vec![0.0, 0.0]);

        // Isolated outlier residue (total_checks == 0) must NOT inject synthetic 1.0 into global lDDT:
        let with_outlier_ref = [
            mk([0.0, 0.0, 0.0]),
            mk([5.0, 0.0, 0.0]),
            mk([500.0, 0.0, 0.0]),
        ];
        let mut with_outlier_mod = [
            mk([0.0, 0.0, 0.0]),
            mk([20.0, 0.0, 0.0]),
            mk([500.0, 0.0, 0.0]),
        ];
        let rep_out = compute_ca_lddt(
            &with_outlier_ref,
            &with_outlier_mod,
            LddtInclusionRadius::default(),
        );
        assert_eq!(
            rep_out.global_lddt, 0.0,
            "Isolated zero-neighbor residue must not inject synthetic 1.0 into global lDDT"
        );
        // When the scored pair is perfectly preserved, isolated outlier contributes 0/0 to global
        // and does not corrupt min_residue_lddt of scored residues.
        with_outlier_mod[1] = with_outlier_ref[1];
        let rep_out_ok = compute_ca_lddt(
            &with_outlier_ref,
            &with_outlier_mod,
            LddtInclusionRadius::default(),
        );
        assert!((rep_out_ok.global_lddt - 1.0).abs() < 1e-6);
        assert!((rep_out_ok.min_residue_lddt - 1.0).abs() < 1e-6);
        assert_eq!(rep_out_ok.per_residue_lddt[2], 0.0);
    }

    #[test]
    fn test_titin_scale_4500aa_iterative_tm_score_includes_tail_beyond_4096() {
        let len = 4_500usize;
        let ref_chain = build_synthetic_chain(len, 3);
        let mut target_chain = ref_chain.clone();

        // Displace N-terminal 300-residue domain (0..300) wildly while keeping the 4,200-residue
        // rigid core (300..4,500 — spanning 404 residues past 4,096!) intact up to a global rigid rotation + shift.
        let pivot = ref_chain[300].ca;
        for atom in &mut target_chain[..300] {
            for pt in [
                &mut atom.n,
                &mut atom.ca,
                &mut atom.c,
                &mut atom.o,
                &mut atom.cb,
            ] {
                let dx = pt[0] - pivot[0];
                let dy = pt[1] - pivot[1];
                pt[0] = pivot[0] - dy + 180.0;
                pt[1] = pivot[1] + dx - 140.0;
                pt[2] += 95.0;
            }
        }
        let rot_global =
            UnitQuaternion::from_unnormalized([0.78, -0.35, 0.42, 0.29]).to_rotation_matrix();
        for atom in &mut target_chain {
            for pt in [
                &mut atom.n,
                &mut atom.ca,
                &mut atom.c,
                &mut atom.o,
                &mut atom.cb,
            ] {
                let [x, y, z] = *pt;
                pt[0] = rot_global[0][0] * x + rot_global[0][1] * y + rot_global[0][2] * z + 37.5;
                pt[1] = rot_global[1][0] * x + rot_global[1][1] * y + rot_global[1][2] * z - 22.0;
                pt[2] = rot_global[2][0] * x + rot_global[2][1] * y + rot_global[2][2] * z + 11.25;
            }
        }

        let report = compute_kabsch_tm_score(&ref_chain, &target_chain);
        let r = report.rotation.to_rotation_matrix();
        let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        assert!(
            (det - 1.0).abs() < 1e-6,
            "proper SO(3) rotation must satisfy det(R) = +1, got {det}"
        );
        assert!(
            report.tm_score > 0.90,
            "4,200 / 4,500 intact rigid core must achieve TM > 0.90, got {}",
            report.tm_score
        );

        // Compare directly against an explicit unmasked Kabsch oracle fit over the 300..4,500 rigid core!
        let oracle_sup = fit_kabsch_slice(&ref_chain[300..], &target_chain[300..]);
        let l_eff = (len as f64) - 15.0;
        let d0 = (1.24 * l_eff.cbrt() - 1.8).max(0.5);
        let d0_sq = d0 * d0;
        let mut oracle_sum_tm = 0.0f64;
        for idx in 0..len {
            let b_rot = oracle_sup.transform_point(target_chain[idx].ca);
            let dx = f64::from(ref_chain[idx].ca[0]) - b_rot[0];
            let dy = f64::from(ref_chain[idx].ca[1]) - b_rot[1];
            let dz = f64::from(ref_chain[idx].ca[2]) - b_rot[2];
            let d_sq = dx * dx + dy * dy + dz * dz;
            oracle_sum_tm += 1.0 / (1.0 + d_sq / d0_sq);
        }
        let oracle_tm = (oracle_sum_tm / (len as f64)) as f32;
        assert!(
            (report.tm_score - oracle_tm).abs() < 1e-5,
            "Iterative TM-score ({}) must match full 300..4,500 rigid-core Kabsch oracle ({oracle_tm}) within 1e-5",
            report.tm_score
        );
    }

    #[test]
    fn test_horn_quaternion_non_finite_covariance_returns_identity() {
        let identity_rot = [[1.0f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let cov = [[1.0, bad, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let (q, rot) = solve_horn_unit_quaternion(&cov);
            assert_eq!(q, UnitQuaternion::IDENTITY);
            assert_eq!(rot, identity_rot);
        }

        // End-to-end Kabsch TM-score with a NaN coordinate produces finite identity rotation
        let mut chain_a = build_synthetic_chain(10, 1);
        let chain_b = build_synthetic_chain(10, 1);
        chain_a[0].ca[0] = f32::NAN;
        let report = compute_kabsch_tm_score(&chain_a, &chain_b);
        assert_eq!(report.rotation, UnitQuaternion::IDENTITY);
        assert!(report.rotation.components().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_f9_ca_lddt_normalized_deduplicates_duplicate_target_and_query_indices() {
        let chain = build_synthetic_chain(12, 1);
        // Construct an alignment where t_idx = 4 is duplicated across q_idx = 4 and q_idx = 5,
        // and q_idx = 2 is duplicated with two different target indices (first-wins must keep (2, 2)).
        let raw_pairs: Vec<(u16, u16)> = vec![
            (0, 0),
            (1, 1),
            (2, 2),
            (2, 9),
            (3, 3),
            (4, 4),
            (5, 4),
            (6, 6),
            (7, 7),
        ];
        let canonical_injective_pairs: Vec<(u16, u16)> =
            vec![(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (6, 6), (7, 7)];

        let rep_raw =
            compute_ca_lddt_normalized(&chain, &chain, &raw_pairs, LddtInclusionRadius::default());
        let rep_inj = compute_ca_lddt_normalized(
            &chain,
            &chain,
            &canonical_injective_pairs,
            LddtInclusionRadius::default(),
        );
        assert_eq!(
            rep_raw.global_lddt.to_bits(),
            rep_inj.global_lddt.to_bits(),
            "Duplicate q_idx/t_idx pairs must deduplicate bit-identically to the first-wins injective map"
        );
        assert_eq!(rep_raw.per_residue_lddt, rep_inj.per_residue_lddt);
        assert_eq!(
            rep_raw.per_residue_lddt[5], 0.0,
            "Rejected duplicate t_idx=4 on q_idx=5 must remain unaligned (0.0 per-residue lDDT)"
        );

        // Degenerate all-duplicate target alignment (every q_idx mapped to t_idx = 0): only q_idx=0
        // is admitted, so zero aligned-aligned pairs exist and global_lddt must be 0.0 (never inflated).
        let collapsed: Vec<(u16, u16)> = (0..12).map(|q| (q, 0)).collect();
        let rep_collapsed =
            compute_ca_lddt_normalized(&chain, &chain, &collapsed, LddtInclusionRadius::default());
        assert_eq!(rep_collapsed.global_lddt, 0.0);
        assert!(rep_collapsed.per_residue_lddt.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn compute_same_fold_probability_monotonic_bounded_and_xu_zhang_anchors() {
        // Non-finite and non-positive inputs fail closed to 0.0.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.5, 0.0] {
            let p = compute_same_fold_probability(bad);
            assert_eq!(p, 0.0, "expected 0.0 for input {bad:?}, got {p}");
        }

        // Canonical Xu & Zhang (2010) CATH posterior anchor checkpoints (Table 1 / Fig. 4).
        let p_rand = compute_same_fold_probability(0.17);
        assert!(
            p_rand > 0.0 && p_rand < 0.01,
            "P(0.17) should be < 0.01, got {p_rand}"
        );
        let p_half = compute_same_fold_probability(0.50);
        assert!(
            (p_half - 0.37).abs() < 0.01,
            "CATH P(0.50) must match Xu & Zhang (2010) ~0.37, got {p_half}"
        );
        let p_55 = compute_same_fold_probability(0.55);
        assert!(
            p_55 > 0.55 && p_55 < 0.65,
            "CATH P(0.55) should exceed 0.55 (~0.60), got {p_55}"
        );
        let p_60 = compute_same_fold_probability(0.60);
        assert!(
            (p_60 - 0.80).abs() < 0.01,
            "CATH P(0.60) must match Xu & Zhang (2010) ~0.80, got {p_60}"
        );
        let p_65 = compute_same_fold_probability(0.65);
        assert!(
            p_65 > 0.85 && p_65 <= 1.0,
            "CATH P(0.65) should exceed 0.85 (~0.91), got {p_65}"
        );
        let p_high = compute_same_fold_probability(0.80);
        assert!(
            p_high > 0.98 && p_high <= 1.0,
            "CATH P(0.80) should exceed 0.98 (~0.995), got {p_high}"
        );
        let p_one = compute_same_fold_probability(1.0);
        let p_over = compute_same_fold_probability(1.5);
        assert_eq!(p_one.to_bits(), p_over.to_bits());
        assert!(p_one <= 1.0);

        // Dense monotonicity sweep over [0.00, 1.00].
        let mut prev = compute_same_fold_probability(0.0);
        for step in 1u16..=100 {
            let tm = f32::from(step) / 100.0;
            let cur = compute_same_fold_probability(tm);
            assert!(cur.is_finite() && (0.0..=1.0).contains(&cur));
            assert!(
                cur >= prev,
                "fold probability must be monotonically non-decreasing: P({tm})={cur} < {prev}"
            );
            prev = cur;
        }
    }
}
