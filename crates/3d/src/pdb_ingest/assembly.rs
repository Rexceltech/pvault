//! Biological Assembly 1 `SE(3)` Kinematics, Horn Quaternion Kabsch Superposition, and
//! `mmCIF` `_pdbx_struct_oper_list` / `_pdbx_struct_assembly_gen` Resolution
//! (`pvault_3d::pdb_ingest::assembly`).

use crate::nerf::BackboneResidueAtoms;
use pvault_core::types::{MAX_ASSEMBLY1_EXPANDED_OPS_PER_EXPR, RawAssemblyOp, Residue, SeqHash64};

/// Proper rigid-body $SE(3)$ transformation ($x' = R x + t$) held in `f64` for exact
/// composition and anchor pullback prior to `f32` serialization (`INV-ASM-5`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Se3Transform {
    /// Row-major $3 \times 3$ proper orthogonal rotation matrix $R \in SO(3)$.
    pub rot_3x3: [f64; 9],
    /// Translation vector $t$ in Angstroms.
    pub trans: [f64; 3],
}

impl Default for Se3Transform {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Se3Transform {
    pub const IDENTITY: Self = Self {
        rot_3x3: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        trans: [0.0, 0.0, 0.0],
    };

    /// Constructs a validated proper $SE(3)$ transform (`None` if non-finite, reflection, or non-orthogonal).
    #[inline]
    #[must_use]
    pub fn from_row_major_f64(rot_3x3: [f64; 9], trans: [f64; 3]) -> Option<Self> {
        let cand = Self { rot_3x3, trans };
        cand.is_valid_proper_se3().then_some(cand)
    }

    /// Validates finiteness, $\det(R) \in [0.95, 1.05]$, and $\|R^T R - I\|_F \le 0.05$.
    #[inline]
    #[must_use]
    pub fn is_valid_proper_se3(&self) -> bool {
        if !self.rot_3x3.iter().all(|v| v.is_finite()) || !self.trans.iter().all(|v| v.is_finite())
        {
            return false;
        }
        let r = &self.rot_3x3;
        let det = r[0] * (r[4] * r[8] - r[5] * r[7]) - r[1] * (r[3] * r[8] - r[5] * r[6])
            + r[2] * (r[3] * r[7] - r[4] * r[6]);
        if !det.is_finite() || !(0.95..=1.05).contains(&det) {
            return false;
        }
        let mut frob_sq = 0.0f64;
        for c0 in 0..3 {
            for c1 in 0..3 {
                let dot = r[c0] * r[c1] + r[3 + c0] * r[3 + c1] + r[6 + c0] * r[6 + c1];
                let diff = dot - if c0 == c1 { 1.0 } else { 0.0 };
                frob_sq += diff * diff;
            }
        }
        frob_sq.is_finite() && frob_sq <= 0.05 * 0.05
    }

    /// Composes `lhs ∘ rhs` (`apply rhs first, then lhs`: `R = R_a * R_b`, `t = R_a * t_b + t_a`).
    #[inline]
    #[must_use]
    pub fn compose(lhs: Self, rhs: Self) -> Self {
        let a = &lhs.rot_3x3;
        let b = &rhs.rot_3x3;
        let mut r = [0.0f64; 9];
        for row in 0..3 {
            for col in 0..3 {
                r[row * 3 + col] =
                    a[row * 3] * b[col] + a[row * 3 + 1] * b[3 + col] + a[row * 3 + 2] * b[6 + col];
            }
        }
        let t = [
            a[0] * rhs.trans[0] + a[1] * rhs.trans[1] + a[2] * rhs.trans[2] + lhs.trans[0],
            a[3] * rhs.trans[0] + a[4] * rhs.trans[1] + a[5] * rhs.trans[2] + lhs.trans[1],
            a[6] * rhs.trans[0] + a[7] * rhs.trans[1] + a[8] * rhs.trans[2] + lhs.trans[2],
        ];
        Self {
            rot_3x3: r,
            trans: t,
        }
    }

    /// Returns the rigid inverse $T^{-1} = (R^T, -R^T t)$ for orthogonal $R \in SO(3)$.
    #[inline]
    #[must_use]
    pub fn inverse(self) -> Self {
        let r = &self.rot_3x3;
        let rt = [r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]];
        let t = self.trans;
        let inv_t = [
            -(rt[0] * t[0] + rt[1] * t[1] + rt[2] * t[2]),
            -(rt[3] * t[0] + rt[4] * t[1] + rt[5] * t[2]),
            -(rt[6] * t[0] + rt[7] * t[1] + rt[8] * t[2]),
        ];
        Self {
            rot_3x3: rt,
            trans: inv_t,
        }
    }

    /// Applies this rigid transform to an `f64` 3D point.
    #[inline]
    #[must_use]
    pub fn apply_point(self, pt: [f64; 3]) -> [f64; 3] {
        let r = &self.rot_3x3;
        [
            r[0] * pt[0] + r[1] * pt[1] + r[2] * pt[2] + self.trans[0],
            r[3] * pt[0] + r[4] * pt[1] + r[5] * pt[2] + self.trans[1],
            r[6] * pt[0] + r[7] * pt[1] + r[8] * pt[2] + self.trans[2],
        ]
    }

    /// Returns Frobenius norm `||R_a - R_b||_F` between two rotation matrices.
    #[inline]
    #[must_use]
    pub fn rotation_frobenius_diff(self, other: Self) -> f64 {
        let mut sum_sq = 0.0f64;
        for i in 0..9 {
            let d = self.rot_3x3[i] - other.rot_3x3[i];
            sum_sq += d * d;
        }
        sum_sq.sqrt()
    }

    /// Translation-origin-invariant identity check around `centroid` (`INV-ASM-5`).
    #[inline]
    #[must_use]
    pub fn is_near_identity_for_centroid(
        self,
        centroid: [f64; 3],
        rot_tol: f64,
        pos_tol: f64,
    ) -> bool {
        if self.rotation_frobenius_diff(Self::IDENTITY) >= rot_tol {
            return false;
        }
        let mapped = self.apply_point(centroid);
        let dx = mapped[0] - centroid[0];
        let dy = mapped[1] - centroid[1];
        let dz = mapped[2] - centroid[2];
        (dx * dx + dy * dy + dz * dz) < pos_tol * pos_tol
    }

    /// Translation-origin-invariant duplicate check against `other` for a source chain centered at `src_centroid`.
    #[inline]
    #[must_use]
    pub fn is_near_duplicate(self, other: Self, src_centroid: [f64; 3]) -> bool {
        if self.rotation_frobenius_diff(other) >= 1e-2 {
            return false;
        }
        let p1 = self.apply_point(src_centroid);
        let p2 = other.apply_point(src_centroid);
        let dx = p1[0] - p2[0];
        let dy = p1[1] - p2[1];
        let dz = p1[2] - p2[2];
        (dx * dx + dy * dy + dz * dz) < 0.5 * 0.5
    }

    /// Materializes `(rot_3x3, trans)` in `f32` and validates exact `RawAssemblyOp::is_valid_proper_se3` parity.
    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "f64 SE(3) matrix/translation values are explicitly validated finite and orthogonal in f32 immediately after cast"
    )]
    pub fn to_raw_f32_checked(self) -> Option<([f32; 9], [f32; 3])> {
        let mut rot_f32 = [0.0f32; 9];
        for (dst, &src) in rot_f32.iter_mut().zip(&self.rot_3x3) {
            *dst = src as f32;
        }
        let trans_f32 = [
            self.trans[0] as f32,
            self.trans[1] as f32,
            self.trans[2] as f32,
        ];
        let probe = RawAssemblyOp {
            rot_3x3: rot_f32,
            trans: trans_f32,
            ..RawAssemblyOp::default()
        };
        probe.is_valid_proper_se3().then_some((rot_f32, trans_f32))
    }
}

/// Computes the $C_\alpha$ centroid and bounding radius `max_i ||x_i - c||_2` in $O(N)$ (`INV-ASM-5`).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "Chain length <= 65535 fits exactly in f64 mantissa"
)]
pub fn compute_ca_bounding_sphere(atoms: &[BackboneResidueAtoms]) -> ([f64; 3], f64) {
    if atoms.is_empty() {
        return ([0.0; 3], 0.0);
    }
    let mut sum = [0.0f64; 3];
    for bb in atoms {
        sum[0] += f64::from(bb.ca[0]);
        sum[1] += f64::from(bb.ca[1]);
        sum[2] += f64::from(bb.ca[2]);
    }
    let inv_n = 1.0 / (atoms.len() as f64);
    let centroid = [sum[0] * inv_n, sum[1] * inv_n, sum[2] * inv_n];
    let mut max_sq = 0.0f64;
    for bb in atoms {
        let dx = f64::from(bb.ca[0]) - centroid[0];
        let dy = f64::from(bb.ca[1]) - centroid[1];
        let dz = f64::from(bb.ca[2]) - centroid[2];
        let d_sq = dx * dx + dy * dy + dz * dz;
        if d_sq > max_sq {
            max_sq = d_sq;
        }
    }
    (centroid, max_sq.sqrt())
}

/// Solves Horn's (1987) $4 \times 4$ symmetric quaternion eigensystem for covariance `S = sum y_i x_i^T`
/// (10 fixed Jacobi sweeps on the stack, zero heap allocation, guaranteed $\det(R) = +1$).
fn solve_horn_rotation_f64(cov: &[[f64; 3]; 3]) -> [f64; 9] {
    const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let (s00, s01, s02) = (cov[0][0], cov[0][1], cov[0][2]);
    let (s10, s11, s12) = (cov[1][0], cov[1][1], cov[1][2]);
    let (s20, s21, s22) = (cov[2][0], cov[2][1], cov[2][2]);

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

    for _ in 0..10 {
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

    let mut best = 0usize;
    for col in 1..4 {
        if f_mat[col][col] > f_mat[best][best] {
            best = col;
        }
    }
    let mut q = [
        v_mat[0][best],
        v_mat[1][best],
        v_mat[2][best],
        v_mat[3][best],
    ];
    let norm_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !norm_sq.is_finite() || norm_sq < 1e-30 {
        return Se3Transform::IDENTITY.rot_3x3;
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    let sign = if q[0] < 0.0 { -inv_norm } else { inv_norm };
    for comp in &mut q {
        *comp *= sign;
    }
    [
        q[0] * q[0] + q[1] * q[1] - q[2] * q[2] - q[3] * q[3],
        2.0 * (q[1] * q[2] - q[0] * q[3]),
        2.0 * (q[1] * q[3] + q[0] * q[2]),
        2.0 * (q[1] * q[2] + q[0] * q[3]),
        q[0] * q[0] - q[1] * q[1] + q[2] * q[2] - q[3] * q[3],
        2.0 * (q[2] * q[3] - q[0] * q[1]),
        2.0 * (q[1] * q[3] - q[0] * q[2]),
        2.0 * (q[2] * q[3] + q[0] * q[1]),
        q[0] * q[0] - q[1] * q[1] - q[2] * q[2] + q[3] * q[3],
    ]
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Point pair count fits exactly in f64 mantissa"
)]
fn fit_horn_point_pairs(src_pts: &[[f64; 3]], tgt_pts: &[[f64; 3]]) -> Option<Se3Transform> {
    let n = src_pts.len();
    if n < 3 || n != tgt_pts.len() {
        return None;
    }
    let mut mean_src = [0.0f64; 3];
    let mut mean_tgt = [0.0f64; 3];
    for (s, t) in src_pts.iter().zip(tgt_pts) {
        if !s.iter().all(|v| v.is_finite()) || !t.iter().all(|v| v.is_finite()) {
            return None;
        }
        for axis in 0..3 {
            mean_src[axis] += s[axis];
            mean_tgt[axis] += t[axis];
        }
    }
    let inv_n = 1.0 / (n as f64);
    for axis in 0..3 {
        mean_src[axis] *= inv_n;
        mean_tgt[axis] *= inv_n;
    }
    let mut cov = [[0.0f64; 3]; 3];
    for (s, t) in src_pts.iter().zip(tgt_pts) {
        let ds = [s[0] - mean_src[0], s[1] - mean_src[1], s[2] - mean_src[2]];
        let dt = [t[0] - mean_tgt[0], t[1] - mean_tgt[1], t[2] - mean_tgt[2]];
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += dt[r] * ds[c];
            }
        }
    }
    let rot_3x3 = solve_horn_rotation_f64(&cov);
    let trans = [
        mean_tgt[0]
            - (rot_3x3[0] * mean_src[0] + rot_3x3[1] * mean_src[1] + rot_3x3[2] * mean_src[2]),
        mean_tgt[1]
            - (rot_3x3[3] * mean_src[0] + rot_3x3[4] * mean_src[1] + rot_3x3[5] * mean_src[2]),
        mean_tgt[2]
            - (rot_3x3[6] * mean_src[0] + rot_3x3[7] * mean_src[1] + rot_3x3[8] * mean_src[2]),
    ];
    Se3Transform::from_row_major_f64(rot_3x3, trans)
}

/// Computes optimal proper $SE(3)$ rigid-body superposition mapping `source_a` onto `target_b`
/// (`x_B ~= R * x_A + t`, $\det(R) = +1$) and returns `(transform, global_ca_rmsd_angstroms)` (`INV-ASM-5`).
///
/// Uses $C_\alpha$ coordinates for $N \ge 3$ residues and the 6 non-collinear $(N, C_\alpha, C)$
/// backbone atoms for $N = 2$ residues. Returns `None` on length mismatch, $N < 2$, or non-finite inputs.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Chain length fits exactly in f64 and RMSD is returned in f32 precision"
)]
pub fn fit_rigid_se3_kabsch(
    source_a: &[BackboneResidueAtoms],
    target_b: &[BackboneResidueAtoms],
) -> Option<(Se3Transform, f32)> {
    let n = source_a.len();
    if n < 2 || n != target_b.len() {
        return None;
    }
    let transform = if n == 2 {
        let mut s_pts = [[0.0f64; 3]; 6];
        let mut t_pts = [[0.0f64; 3]; 6];
        for r in 0..2 {
            let sa = [source_a[r].n, source_a[r].ca, source_a[r].c];
            let tb = [target_b[r].n, target_b[r].ca, target_b[r].c];
            for k in 0..3 {
                s_pts[r * 3 + k] = [
                    f64::from(sa[k][0]),
                    f64::from(sa[k][1]),
                    f64::from(sa[k][2]),
                ];
                t_pts[r * 3 + k] = [
                    f64::from(tb[k][0]),
                    f64::from(tb[k][1]),
                    f64::from(tb[k][2]),
                ];
            }
        }
        fit_horn_point_pairs(&s_pts, &t_pts)?
    } else {
        let mut mean_src = [0.0f64; 3];
        let mut mean_tgt = [0.0f64; 3];
        for (a, b) in source_a.iter().zip(target_b) {
            if !a.ca.iter().all(|v| v.is_finite()) || !b.ca.iter().all(|v| v.is_finite()) {
                return None;
            }
            for axis in 0..3 {
                mean_src[axis] += f64::from(a.ca[axis]);
                mean_tgt[axis] += f64::from(b.ca[axis]);
            }
        }
        let inv_n = 1.0 / (n as f64);
        for axis in 0..3 {
            mean_src[axis] *= inv_n;
            mean_tgt[axis] *= inv_n;
        }
        let mut cov = [[0.0f64; 3]; 3];
        for (a, b) in source_a.iter().zip(target_b) {
            let ds = [
                f64::from(a.ca[0]) - mean_src[0],
                f64::from(a.ca[1]) - mean_src[1],
                f64::from(a.ca[2]) - mean_src[2],
            ];
            let dt = [
                f64::from(b.ca[0]) - mean_tgt[0],
                f64::from(b.ca[1]) - mean_tgt[1],
                f64::from(b.ca[2]) - mean_tgt[2],
            ];
            for r in 0..3 {
                for c in 0..3 {
                    cov[r][c] += dt[r] * ds[c];
                }
            }
        }
        let rot_3x3 = solve_horn_rotation_f64(&cov);
        let trans = [
            mean_tgt[0]
                - (rot_3x3[0] * mean_src[0] + rot_3x3[1] * mean_src[1] + rot_3x3[2] * mean_src[2]),
            mean_tgt[1]
                - (rot_3x3[3] * mean_src[0] + rot_3x3[4] * mean_src[1] + rot_3x3[5] * mean_src[2]),
            mean_tgt[2]
                - (rot_3x3[6] * mean_src[0] + rot_3x3[7] * mean_src[1] + rot_3x3[8] * mean_src[2]),
        ];
        Se3Transform::from_row_major_f64(rot_3x3, trans)?
    };

    let mut sum_sq = 0.0f64;
    for (a, b) in source_a.iter().zip(target_b) {
        let mapped =
            transform.apply_point([f64::from(a.ca[0]), f64::from(a.ca[1]), f64::from(a.ca[2])]);
        let dx = mapped[0] - f64::from(b.ca[0]);
        let dy = mapped[1] - f64::from(b.ca[1]);
        let dz = mapped[2] - f64::from(b.ca[2]);
        sum_sq += dx * dx + dy * dy + dz * dz;
    }
    let rmsd = (sum_sq / (n as f64)).max(0.0).sqrt();
    if !rmsd.is_finite() {
        return None;
    }
    Some((transform, rmsd as f32))
}

/// Validated operator parsed from `mmCIF` `_pdbx_struct_oper_list`.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedAssemblyOper {
    pub id: String,
    pub transform: Se3Transform,
}

/// Single `_pdbx_struct_assembly_gen` rule for `assembly_id == "1"`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedAssemblyGenRule {
    pub oper_expression: String,
    pub asym_ids: Vec<String>,
}

/// Non-loop key-value accumulator for single-row `_pdbx_struct_oper_list`.
#[derive(Clone, Debug, Default)]
pub(super) struct PendingKvOperList {
    pub(super) id: String,
    pub(super) rot: [Option<f64>; 9],
    pub(super) trans: [Option<f64>; 3],
}

impl PendingKvOperList {
    pub(super) fn into_oper(self) -> Option<ParsedAssemblyOper> {
        if self.id.is_empty() {
            return None;
        }
        let mut rot_3x3 = [0.0f64; 9];
        for (dst, src) in rot_3x3.iter_mut().zip(self.rot) {
            *dst = src?;
        }
        let trans = [self.trans[0]?, self.trans[1]?, self.trans[2]?];
        let transform = Se3Transform::from_row_major_f64(rot_3x3, trans)?;
        Some(ParsedAssemblyOper {
            id: self.id,
            transform,
        })
    }
}

/// Non-loop key-value accumulator for single-row `_pdbx_struct_assembly_gen`.
#[derive(Clone, Debug, Default)]
pub(super) struct PendingKvAssemblyGen {
    pub(super) assembly_id: String,
    pub(super) oper_expression: String,
    pub(super) asym_id_list: String,
}

impl PendingKvAssemblyGen {
    pub(super) fn into_assembly1_rule(self) -> Option<ParsedAssemblyGenRule> {
        if self.assembly_id != "1"
            || self.oper_expression.is_empty()
            || self.asym_id_list.is_empty()
        {
            return None;
        }
        let asym_ids: Vec<String> = self
            .asym_id_list
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        if asym_ids.is_empty() {
            return None;
        }
        Some(ParsedAssemblyGenRule {
            oper_expression: self.oper_expression,
            asym_ids,
        })
    }
}

/// Result of expanding a single `_pdbx_struct_assembly_gen.oper_expression` (`INV-ASM-5`, `INV-ASM-6`).
#[derive(Clone, Debug, Default)]
pub struct ExpandedOperExpression {
    pub ops: Vec<(String, Se3Transform)>,
    pub exact_total_count: u16,
    pub truncated: bool,
}

fn resolve_oper_group_tokens<'a>(
    group_body: &str,
    oper_list: &'a [ParsedAssemblyOper],
) -> Vec<&'a ParsedAssemblyOper> {
    let mut resolved: Vec<&'a ParsedAssemblyOper> = Vec::new();
    for raw_item in group_body.split(',') {
        let item = raw_item.trim();
        if item.is_empty() {
            continue;
        }
        if let Some(exact) = oper_list.iter().find(|o| o.id == item) {
            resolved.push(exact);
            continue;
        }
        if let Some((lhs_s, rhs_s)) = item.split_once('-')
            && let (Ok(lo), Ok(hi)) = (lhs_s.trim().parse::<u32>(), rhs_s.trim().parse::<u32>())
            && lo <= hi
        {
            // Strictly O(|oper_list|) intersection against parsed numeric operator keys (`INV-ASM-5`).
            let mut range_matches: Vec<(u32, &'a ParsedAssemblyOper)> = oper_list
                .iter()
                .filter_map(|op| {
                    let num = op.id.parse::<u32>().ok()?;
                    (lo..=hi).contains(&num).then_some((num, op))
                })
                .collect();
            range_matches.sort_unstable_by_key(|(num, _)| *num);
            for (_, op) in range_matches {
                resolved.push(op);
            }
        }
    }
    resolved
}

fn parse_oper_expression_groups(expr: &str) -> Option<Vec<&str>> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return None;
    }
    if !trimmed.contains('(') && !trimmed.contains(')') {
        return Some(vec![trimmed]);
    }
    let mut groups = Vec::new();
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] != b'(' {
            return None;
        }
        let start = i + 1;
        i += 1;
        while i < bytes.len() && bytes[i] != b')' {
            if bytes[i] == b'(' {
                return None;
            }
            i += 1;
        }
        if i >= bytes.len() {
            return None;
        }
        groups.push(&trimmed[start..i]);
        i += 1;
    }
    (!groups.is_empty()).then_some(groups)
}

/// Evaluates a wwPDB `mmCIF` `_pdbx_struct_assembly_gen.oper_expression` right-to-left
/// (`(A)(B) => T_a ∘ T_b`) in $O(|\text{oper\_list}|)$ per numeric range, capping
/// expanded matrices at `MAX_ASSEMBLY1_EXPANDED_OPS_PER_EXPR` while preserving exact
/// pre-truncation `u16`-saturated cardinality (`INV-ASM-5`, `INV-ASM-6`).
#[must_use]
pub fn expand_oper_expression(
    expr: &str,
    oper_list: &[ParsedAssemblyOper],
) -> ExpandedOperExpression {
    let Some(raw_groups) = parse_oper_expression_groups(expr) else {
        return ExpandedOperExpression::default();
    };
    let mut resolved_groups: Vec<Vec<&ParsedAssemblyOper>> = Vec::with_capacity(raw_groups.len());
    let mut exact_prod = 1usize;
    for g in raw_groups {
        let items = resolve_oper_group_tokens(g, oper_list);
        if items.is_empty() {
            return ExpandedOperExpression::default();
        }
        exact_prod = exact_prod.saturating_mul(items.len());
        resolved_groups.push(items);
    }

    let exact_total_count = u16::try_from(exact_prod).unwrap_or(u16::MAX);
    let mut truncated = exact_prod > MAX_ASSEMBLY1_EXPANDED_OPS_PER_EXPR;
    let mut acc: Vec<(String, Se3Transform)> = vec![(String::new(), Se3Transform::IDENTITY)];

    for group in resolved_groups.iter().rev() {
        let cap = acc
            .len()
            .saturating_mul(group.len())
            .min(MAX_ASSEMBLY1_EXPANDED_OPS_PER_EXPR);
        let mut next: Vec<(String, Se3Transform)> = Vec::with_capacity(cap);
        'outer: for lhs in group {
            for (rhs_label, rhs_tf) in &acc {
                if next.len() >= MAX_ASSEMBLY1_EXPANDED_OPS_PER_EXPR {
                    truncated = true;
                    break 'outer;
                }
                let combined_label = if rhs_label.is_empty() {
                    lhs.id.clone()
                } else {
                    format!("{}x{rhs_label}", lhs.id)
                };
                let combined_tf = Se3Transform::compose(lhs.transform, *rhs_tf);
                next.push((combined_label, combined_tf));
            }
        }
        acc = next;
    }

    ExpandedOperExpression {
        ops: acc,
        exact_total_count,
        truncated,
    }
}

/// Per-chain Biological Assembly 1 annotations attached to [`super::ParsedStructureChain`].
#[derive(Clone, Debug, Default)]
pub struct ParsedChainAssembly1Info {
    pub has_assembly1_meta: bool,
    pub in_assembly1: bool,
    pub ops_truncated: bool,
    pub entity_id: Option<String>,
    pub label_asym_ids: Vec<String>,
    pub assembly1_biomt_ops: Vec<(String, Se3Transform)>,
    pub assembly1_homomer_copies: u16,
    pub assembly1_total_chains: u16,
}

/// Minimal per-chain snapshot used to resolve entry-wide Assembly 1 stoichiometry inside `pvault-3d`.
pub(super) struct ChainAssemblyInputSnapshot<'a> {
    pub(super) chain_label: &'a str,
    pub(super) entity_id: Option<String>,
    pub(super) label_asym_ids: Vec<String>,
    pub(super) residues: &'a [Residue],
}

fn chain_matches_asym_list(snap: &ChainAssemblyInputSnapshot<'_>, asym_ids: &[String]) -> bool {
    if snap.label_asym_ids.is_empty() {
        asym_ids.iter().any(|target| target == snap.chain_label)
    } else {
        snap.label_asym_ids
            .iter()
            .any(|la| asym_ids.iter().any(|target| target == la))
    }
}

/// Resolves Biological Assembly 1 operators and entity-level pre-truncation stoichiometry across
/// all parsed polypeptide chains in an entry (`INV-ASM-5`, `INV-ASM-6`).
pub(super) fn resolve_entry_assembly1_info(
    snaps: &[ChainAssemblyInputSnapshot<'_>],
    oper_list: &[ParsedAssemblyOper],
    gen_rules: &[ParsedAssemblyGenRule],
) -> Vec<ParsedChainAssembly1Info> {
    let mut out: Vec<ParsedChainAssembly1Info> = snaps
        .iter()
        .map(|s| ParsedChainAssembly1Info {
            entity_id: s.entity_id.clone(),
            label_asym_ids: s.label_asym_ids.clone(),
            ..ParsedChainAssembly1Info::default()
        })
        .collect();
    if gen_rules.is_empty() || oper_list.is_empty() || snaps.is_empty() {
        return out;
    }

    let mut per_chain_exact_copies: Vec<u16> = vec![0; snaps.len()];
    let mut total_polypeptide_chains: u16 = 0;
    let mut any_expr_truncated = false;

    for rule in gen_rules {
        let expanded = expand_oper_expression(&rule.oper_expression, oper_list);
        if expanded.exact_total_count == 0 || expanded.ops.is_empty() {
            continue;
        }
        for (idx, snap) in snaps.iter().enumerate() {
            if !chain_matches_asym_list(snap, &rule.asym_ids) {
                continue;
            }
            per_chain_exact_copies[idx] =
                per_chain_exact_copies[idx].saturating_add(expanded.exact_total_count);
            total_polypeptide_chains =
                total_polypeptide_chains.saturating_add(expanded.exact_total_count);
            if expanded.truncated {
                any_expr_truncated = true;
            }
            let dest = &mut out[idx].assembly1_biomt_ops;
            for (op_id, tf) in &expanded.ops {
                if dest.len() >= MAX_ASSEMBLY1_EXPANDED_OPS_PER_EXPR {
                    any_expr_truncated = true;
                    break;
                }
                dest.push((op_id.clone(), *tf));
            }
        }
    }

    // Zero-polypeptide guard (`INV-ASM-6`): nucleic-acid/ligand-only Assembly 1 degrades cleanly.
    if total_polypeptide_chains == 0 {
        for info in &mut out {
            info.assembly1_biomt_ops.clear();
        }
        return out;
    }

    let seq_keys: Vec<(SeqHash64, usize)> = snaps
        .iter()
        .map(|s| (SeqHash64::compute(s.residues), s.residues.len()))
        .collect();

    for idx in 0..snaps.len() {
        let info = &mut out[idx];
        info.has_assembly1_meta = true;
        info.assembly1_total_chains = total_polypeptide_chains;
        if per_chain_exact_copies[idx] == 0 {
            continue;
        }
        info.in_assembly1 = true;
        info.ops_truncated = any_expr_truncated;
        let mut homomer_copies: u16 = 0;
        for (j, other) in snaps.iter().enumerate() {
            if per_chain_exact_copies[j] == 0 {
                continue;
            }
            let same_entity = match (&snaps[idx].entity_id, &other.entity_id) {
                (Some(a), Some(b)) => a == b,
                (None, None) => seq_keys[idx] == seq_keys[j],
                _ => false,
            };
            if same_entity {
                homomer_copies = homomer_copies.saturating_add(per_chain_exact_copies[j]);
            }
        }
        info.assembly1_homomer_copies = homomer_copies;
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_oper(id: &str, rot: [f64; 9], trans: [f64; 3]) -> ParsedAssemblyOper {
        ParsedAssemblyOper {
            id: id.to_owned(),
            transform: Se3Transform::from_row_major_f64(rot, trans).expect("valid SE(3)"),
        }
    }

    #[test]
    fn test_oper_expression_grammar_composition_and_dos_bounds() {
        // 1 = identity, 2 = 180 deg around Z, 3 = shift +10 X, 4 = shift +20 Y
        let rot_z180 = [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0];
        let id_rot = Se3Transform::IDENTITY.rot_3x3;
        let ops = vec![
            make_oper("1", id_rot, [0.0, 0.0, 0.0]),
            make_oper("2", rot_z180, [0.0, 0.0, 0.0]),
            make_oper("3", id_rot, [10.0, 0.0, 0.0]),
            make_oper("4", id_rot, [0.0, 20.0, 0.0]),
            make_oper("5", id_rot, [0.0, 0.0, 30.0]),
            make_oper("P", id_rot, [100.0, 0.0, 0.0]),
        ];

        assert_eq!(expand_oper_expression("1", &ops).exact_total_count, 1);
        assert_eq!(expand_oper_expression("(1)", &ops).exact_total_count, 1);
        assert_eq!(expand_oper_expression("(1,2,3)", &ops).exact_total_count, 3);
        assert_eq!(expand_oper_expression("(1-4)", &ops).exact_total_count, 4);
        assert_eq!(expand_oper_expression("(1-3,5)", &ops).exact_total_count, 4);

        // Right-to-left Cartesian product `(1,2)(3,4)`: T_2 ∘ T_3 maps (0,0,0) -> R_2*(10,0,0) = (-10,0,0)
        let tet = expand_oper_expression("(1,2)(3,4)", &ops);
        assert_eq!(tet.exact_total_count, 4);
        assert_eq!(tet.ops.len(), 4);
        assert!(!tet.truncated);
        let t2_t3 = tet
            .ops
            .iter()
            .find(|(lbl, _)| lbl == "2x3")
            .expect("2x3 present");
        let mapped = t2_t3.1.apply_point([0.0, 0.0, 0.0]);
        assert!((mapped[0] - (-10.0)).abs() < 1e-6);
        assert!(mapped[1].abs() < 1e-6);

        // Point-frame `(P)(1-2)`
        let pf = expand_oper_expression("(P)(1-2)", &ops);
        assert_eq!(pf.exact_total_count, 2);
        assert_eq!(pf.ops.len(), 2);

        // Hostile range `(1-4294967295)` resolves instantaneously in O(|oper_list|)
        let hostile = expand_oper_expression("(1-4294967295)", &ops);
        assert_eq!(hostile.exact_total_count, 5);
        assert_eq!(hostile.ops.len(), 5);
        assert!(!hostile.truncated);

        // Large Cartesian product `(1-64)(1-64)` preserves exact_total_count=4096 while capping expansion at 2048
        let many_ops: Vec<ParsedAssemblyOper> = (1..=64u32)
            .map(|i| make_oper(&i.to_string(), id_rot, [f64::from(i), 0.0, 0.0]))
            .collect();
        let big = expand_oper_expression("(1-64)(1-64)", &many_ops);
        assert_eq!(big.exact_total_count, 4_096);
        assert_eq!(big.ops.len(), MAX_ASSEMBLY1_EXPANDED_OPS_PER_EXPR);
        assert!(big.truncated);
    }

    #[test]
    fn test_kabsch_se3_recovery_for_n3_n2_reflection_and_high_rmsd() {
        let chain_a = vec![
            BackboneResidueAtoms {
                n: [0.0, 0.0, 0.0],
                ca: [1.45, 0.0, 0.0],
                c: [2.0, 1.4, 0.0],
                o: [2.0, 2.0, 1.0],
                cb: [1.9, -0.8, 1.2],
            },
            BackboneResidueAtoms {
                n: [2.5, 1.9, -1.0],
                ca: [3.2, 3.2, -1.0],
                c: [4.6, 3.1, -0.4],
                o: [5.0, 2.1, 0.1],
                cb: [2.5, 4.3, -0.3],
            },
            BackboneResidueAtoms {
                n: [5.3, 4.2, -0.5],
                ca: [6.7, 4.4, 0.0],
                c: [7.2, 5.8, 0.3],
                o: [6.5, 6.8, 0.2],
                cb: [7.5, 3.5, -0.9],
            },
            BackboneResidueAtoms {
                n: [8.5, 5.9, 0.7],
                ca: [9.2, 7.2, 1.1],
                c: [10.6, 6.9, 1.6],
                o: [11.2, 5.9, 1.3],
                cb: [8.5, 8.1, 2.1],
            },
        ];
        // Arbitrary proper rotation (60 deg around normalized axis (1, 2, 3)) + shift
        let angle = std::f64::consts::FRAC_PI_3;
        let norm = (1.0f64 + 4.0 + 9.0).sqrt();
        let (ux, uy, uz) = (1.0 / norm, 2.0 / norm, 3.0 / norm);
        let (c, s) = (angle.cos(), angle.sin());
        let omc = 1.0 - c;
        let rot = [
            c + ux * ux * omc,
            ux * uy * omc - uz * s,
            ux * uz * omc + uy * s,
            uy * ux * omc + uz * s,
            c + uy * uy * omc,
            uy * uz * omc - ux * s,
            uz * ux * omc - uy * s,
            uz * uy * omc + ux * s,
            c + uz * uz * omc,
        ];
        let tf_true = Se3Transform::from_row_major_f64(rot, [25.0, -14.5, 8.25]).expect("proper");
        let (rot_f32, trans_f32) = tf_true.to_raw_f32_checked().expect("f32");
        let raw_true = RawAssemblyOp {
            rot_3x3: rot_f32,
            trans: trans_f32,
            ..RawAssemblyOp::default()
        };
        let xform_pt = |pt: [f32; 3]| -> [f32; 3] { raw_true.transform_point(pt) };
        let chain_b: Vec<BackboneResidueAtoms> = chain_a
            .iter()
            .map(|bb| BackboneResidueAtoms {
                n: xform_pt(bb.n),
                ca: xform_pt(bb.ca),
                c: xform_pt(bb.c),
                o: xform_pt(bb.o),
                cb: xform_pt(bb.cb),
            })
            .collect();

        // N >= 3 exact recovery
        let (fit_tf, rmsd) = fit_rigid_se3_kabsch(&chain_a, &chain_b).expect("fit n=4");
        assert!(rmsd < 1e-4, "expected <1e-4 A RMSD, got {rmsd}");
        assert!(fit_tf.is_valid_proper_se3());
        assert!(fit_tf.rotation_frobenius_diff(tf_true) < 1e-4);

        // N = 2 backbone triad exact recovery
        let (fit2, rmsd2) = fit_rigid_se3_kabsch(&chain_a[..2], &chain_b[..2]).expect("fit n=2");
        assert!(rmsd2 < 1e-4, "expected <1e-4 A RMSD on n=2, got {rmsd2}");
        assert!(fit2.is_valid_proper_se3());

        // Reflection produces proper det=+1 rotation (never improper reflection) and non-zero RMSD
        let reflected: Vec<BackboneResidueAtoms> = chain_a
            .iter()
            .map(|bb| BackboneResidueAtoms {
                n: [-bb.n[0], bb.n[1], bb.n[2]],
                ca: [-bb.ca[0], bb.ca[1], bb.ca[2]],
                c: [-bb.c[0], bb.c[1], bb.c[2]],
                o: [-bb.o[0], bb.o[1], bb.o[2]],
                cb: [-bb.cb[0], bb.cb[1], bb.cb[2]],
            })
            .collect();
        let (refl_tf, _) = fit_rigid_se3_kabsch(&chain_a, &reflected).expect("fit reflected");
        assert!(refl_tf.is_valid_proper_se3());

        // Domain-swapped high RMSD > 1.5 A detected
        let mut swapped = chain_b;
        swapped[3].ca = [
            swapped[3].ca[0] + 12.0,
            swapped[3].ca[1] - 9.0,
            swapped[3].ca[2],
        ];
        let (_, swap_rmsd) = fit_rigid_se3_kabsch(&chain_a, &swapped).expect("fit swapped");
        assert!(swap_rmsd > 1.5, "expected >1.5 A RMSD, got {swap_rmsd}");
    }
}
