//! Superposition-Free lDDT & Quaternion Kabsch / TM-Score Engine (`pvault_3d::metrics`).

use crate::nerf::{BackboneResidueAtoms, dist_sq};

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
}

/// Superposition-free $C_\alpha$ Local Distance Difference Test (lDDT) report.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LddtReport {
    pub global_lddt: f32,
    pub min_residue_lddt: f32,
    pub per_residue_lddt: Vec<f32>,
}

/// Optimal rigid-body Kabsch superposition and Zhang-Skolnick TM-score report.
#[derive(Copy, Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct KabschTmReport {
    pub superposed_rmsd: f32,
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

/// Computes the superposition-free $C_\alpha$ Local Distance Difference Test (lDDT, Mariani et al. 2013)
/// across thresholds $\{0.5, 1.0, 2.0, 4.0\}$ Å within inclusion radius `radius`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "lDDT ratios are in [0.0, 1.0] and residue counts fit in f32/f64"
)]
pub fn compute_ca_lddt(
    a: &[BackboneResidueAtoms],
    b: &[BackboneResidueAtoms],
    radius: LddtInclusionRadius,
) -> LddtReport {
    let n = a.len().min(b.len());
    if n <= 1 {
        return LddtReport {
            global_lddt: 1.0,
            min_residue_lddt: 1.0,
            per_residue_lddt: vec![1.0; n],
        };
    }

    let r0 = radius.get();
    let r0_sq = r0 * r0;
    let max_d_b = r0 + 4.0;
    let max_d_b_sq = max_d_b * max_d_b;
    let mut accumulators = vec![ResidueLddtAccumulator::default(); n];

    for i in 0..n {
        let ca_a_i = a[i].ca;
        let ca_b_i = b[i].ca;

        for j in (i + 1)..n {
            let d_a_sq = dist_sq(ca_a_i, a[j].ca);
            if d_a_sq <= r0_sq {
                accumulators[i].total_checks += 4;
                accumulators[j].total_checks += 4;

                let d_b_sq = dist_sq(ca_b_i, b[j].ca);
                if d_b_sq >= max_d_b_sq {
                    continue;
                }
                let diff = (d_a_sq.sqrt() - d_b_sq.sqrt()).abs();
                let inc = if diff < 0.5 {
                    4
                } else if diff < 1.0 {
                    3
                } else if diff < 2.0 {
                    2
                } else {
                    u32::from(diff < 4.0)
                };
                accumulators[i].preserved += inc;
                accumulators[j].preserved += inc;
            }
        }
    }

    let mut per_residue_lddt = Vec::with_capacity(n);
    let mut sum_lddt = 0.0f64;
    let mut min_res = 1.0f32;

    for acc in accumulators {
        let res_score = if acc.total_checks == 0 {
            1.0f32
        } else {
            (f64::from(acc.preserved) / f64::from(acc.total_checks)).clamp(0.0, 1.0) as f32
        };
        if res_score < min_res {
            min_res = res_score;
        }
        sum_lddt += f64::from(res_score);
        per_residue_lddt.push(res_score);
    }

    let global_lddt = (sum_lddt / (n as f64)).clamp(0.0, 1.0) as f32;
    LddtReport {
        global_lddt,
        min_residue_lddt: min_res,
        per_residue_lddt,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Unit quaternion components are in [-1.0, 1.0] when converted from f64 to f32"
)]
fn solve_horn_unit_quaternion(cov: &[[f64; 3]; 3]) -> (UnitQuaternion, [[f64; 3]; 3]) {
    const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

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
    let q_norm = (quat[0] * quat[0] + quat[1] * quat[1] + quat[2] * quat[2] + quat[3] * quat[3])
        .sqrt()
        .max(1e-15);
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

/// Computes optimal proper rigid-body $C_\alpha$ superposition (`target_b` rotated/translated onto `ref_a`)
/// via Horn's $4 \times 4$ symmetric quaternion eigensystem (`10` fixed Jacobi sweeps on the stack,
/// zero heap allocations) alongside the length-normalized Zhang-Skolnick TM-score.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Coordinates and TM-score/RMSD outputs are converted from f64 accumulator precision to f32"
)]
pub fn compute_kabsch_tm_score(
    ref_a: &[BackboneResidueAtoms],
    target_b: &[BackboneResidueAtoms],
) -> KabschTmReport {
    let num_res = ref_a.len().min(target_b.len());
    if num_res == 0 {
        return KabschTmReport {
            superposed_rmsd: 0.0,
            tm_score: 1.0,
            fold_class: FoldSimilarityClass::SameGlobalFold,
            rotation: UnitQuaternion::IDENTITY,
            translation: [0.0; 3],
        };
    }

    let inv_n = 1.0 / (num_res as f64);
    let mut mean_a = [0.0f64; 3];
    let mut mean_b = [0.0f64; 3];
    for idx in 0..num_res {
        for axis in 0..3 {
            mean_a[axis] += f64::from(ref_a[idx].ca[axis]);
            mean_b[axis] += f64::from(target_b[idx].ca[axis]);
        }
    }
    for axis in 0..3 {
        mean_a[axis] *= inv_n;
        mean_b[axis] *= inv_n;
    }

    let mut cov = [[0.0f64; 3]; 3];
    for idx in 0..num_res {
        let xa = [
            f64::from(ref_a[idx].ca[0]) - mean_a[0],
            f64::from(ref_a[idx].ca[1]) - mean_a[1],
            f64::from(ref_a[idx].ca[2]) - mean_a[2],
        ];
        let yb = [
            f64::from(target_b[idx].ca[0]) - mean_b[0],
            f64::from(target_b[idx].ca[1]) - mean_b[1],
            f64::from(target_b[idx].ca[2]) - mean_b[2],
        ];
        for row_p in 0..3 {
            for col_q in 0..3 {
                cov[row_p][col_q] += xa[row_p] * yb[col_q];
            }
        }
    }

    let (unit_q, rot) = solve_horn_unit_quaternion(&cov);

    // Translation t = mean_a - R * mean_b
    let mut trans_f64 = [0.0f64; 3];
    for row in 0..3 {
        trans_f64[row] = mean_a[row]
            - (rot[row][0] * mean_b[0] + rot[row][1] * mean_b[1] + rot[row][2] * mean_b[2]);
    }

    // Zhang-Skolnick length scale d_0(L)
    let l_eff = (num_res.max(15) as f64) - 15.0;
    let d0 = (1.24 * l_eff.cbrt() - 1.8).max(0.5);
    let d0_sq = d0 * d0;

    let mut sum_sq_err = 0.0f64;
    let mut sum_tm = 0.0f64;
    for idx in 0..num_res {
        let bx = f64::from(target_b[idx].ca[0]);
        let by = f64::from(target_b[idx].ca[1]);
        let bz = f64::from(target_b[idx].ca[2]);
        let b_rot = [
            rot[0][0] * bx + rot[0][1] * by + rot[0][2] * bz + trans_f64[0],
            rot[1][0] * bx + rot[1][1] * by + rot[1][2] * bz + trans_f64[1],
            rot[2][0] * bx + rot[2][1] * by + rot[2][2] * bz + trans_f64[2],
        ];
        let dx = f64::from(ref_a[idx].ca[0]) - b_rot[0];
        let dy = f64::from(ref_a[idx].ca[1]) - b_rot[1];
        let dz = f64::from(ref_a[idx].ca[2]) - b_rot[2];
        let d_sq = dx * dx + dy * dy + dz * dz;
        sum_sq_err += d_sq;
        sum_tm += 1.0 / (1.0 + d_sq / d0_sq);
    }

    let superposed_rmsd = (sum_sq_err * inv_n).max(0.0).sqrt() as f32;
    let tm_score = (sum_tm * inv_n).clamp(0.0, 1.0) as f32;
    let fold_class = FoldSimilarityClass::from_tm_score(tm_score);

    KabschTmReport {
        superposed_rmsd,
        tm_score,
        fold_class,
        rotation: unit_q,
        translation: [
            trans_f64[0] as f32,
            trans_f64[1] as f32,
            trans_f64[2] as f32,
        ],
    }
}
