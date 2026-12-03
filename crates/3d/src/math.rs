//! Shared Inline 3D Euclidean Vector, Distance & Orthonormal Basis Primitives (`pvault_3d::math`).

/// Returns `true` iff all three Cartesian coordinates of `p` are finite (neither `NaN` nor `+/-Inf`).
#[inline]
#[must_use]
pub const fn is_finite_xyz(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

/// Computes the squared Euclidean distance between two 3D points, returning `None` if either
/// point contains non-finite coordinates or the squared distance overflows to infinity.
#[inline]
#[must_use]
pub fn dist_sq_finite(a: [f32; 3], b: [f32; 3]) -> Option<f32> {
    if !is_finite_xyz(a) || !is_finite_xyz(b) {
        return None;
    }
    let sq = dist_sq(a, b);
    sq.is_finite().then_some(sq)
}

/// Subtracts two 3D vectors (`a - b`).
#[inline]
#[must_use]
pub fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Computes the 3D dot product using fused multiply-add.
#[inline]
#[must_use]
pub fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

/// Computes the 3D cross product (`a x b`) using fused multiply-add.
#[inline]
#[must_use]
pub fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1].mul_add(b[2], -(a[2] * b[1])),
        a[2].mul_add(b[0], -(a[0] * b[2])),
        a[0].mul_add(b[1], -(a[1] * b[0])),
    ]
}

/// Computes the squared Euclidean distance between two 3D points.
#[inline]
#[must_use]
pub fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub(a, b);
    dot(d, d)
}

/// Computes the Euclidean distance between two 3D points.
#[inline]
#[must_use]
pub fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    dist_sq(a, b).sqrt()
}

/// Normalizes a 3D vector to unit length, clamping the denominator at `1e-12`.
#[inline]
#[must_use]
pub fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = dot(v, v).sqrt().max(1e-12);
    [v[0] / len, v[1] / len, v[2] / len]
}

/// Constructs a unit vector orthogonal to `unit_dir` using the well-conditioned
/// `[1,0,0]` / `[0,1,0]` coordinate-axis selection (`|unit_dir[0]| < 0.9`).
#[inline]
#[must_use]
pub fn orthogonal_unit_axis(unit_dir: [f32; 3]) -> [f32; 3] {
    let axis = if unit_dir[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    normalize(cross(unit_dir, axis))
}

/// Constructs a unit vector orthogonal to `unit_dir`, returning `fallback` when `unit_dir` is
/// degenerate (`dot(ortho, ortho) <= 1e-6`).
#[inline]
#[must_use]
pub fn orthogonal_unit_axis_checked(unit_dir: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let axis = if unit_dir[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let ortho = cross(unit_dir, axis);
    if dot(ortho, ortho) > 1e-6 {
        normalize(ortho)
    } else {
        fallback
    }
}

/// Builds a right-handed orthonormal triad basis matrix `[e1, e2, e3]` from `(N, Ca, C)`.
#[inline]
#[must_use]
pub(crate) fn triad_orthonormal_basis(n: [f32; 3], ca: [f32; 3], c: [f32; 3]) -> [[f32; 3]; 3] {
    let e1 = normalize(sub(c, ca));
    let vn = normalize(sub(n, ca));
    let w = cross(e1, vn);
    let w_len_sq = dot(w, w);
    let e3 = if w_len_sq > 1e-12 {
        let inv = w_len_sq.sqrt().recip();
        [w[0] * inv, w[1] * inv, w[2] * inv]
    } else {
        orthogonal_unit_axis(e1)
    };
    let e2 = normalize(cross(e3, e1));
    [
        [e1[0], e2[0], e3[0]],
        [e1[1], e2[1], e3[1]],
        [e1[2], e2[2], e3[2]],
    ]
}

/// Computes `A * B^T` for `3x3` row-major rotation matrices.
#[inline]
#[must_use]
pub(crate) fn mul_mat3_transpose_b(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut out = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0].mul_add(b[c][0], a[r][1].mul_add(b[c][1], a[r][2] * b[c][2]));
        }
    }
    out
}

/// Applies an $SE(3)$ rigid transform `(rot, pivot_0 -> pivot_1)` to `pt`.
#[inline]
#[must_use]
pub(crate) fn apply_se3_point(
    rot: [[f32; 3]; 3],
    pivot_0: [f32; 3],
    pivot_1: [f32; 3],
    pt: [f32; 3],
) -> [f32; 3] {
    let d = sub(pt, pivot_0);
    [
        rot[0][0].mul_add(
            d[0],
            rot[0][1].mul_add(d[1], rot[0][2].mul_add(d[2], pivot_1[0])),
        ),
        rot[1][0].mul_add(
            d[0],
            rot[1][1].mul_add(d[1], rot[1][2].mul_add(d[2], pivot_1[1])),
        ),
        rot[2][0].mul_add(
            d[0],
            rot[2][1].mul_add(d[1], rot[2][2].mul_add(d[2], pivot_1[2])),
        ),
    ]
}

#[inline]
fn normalize_f64_checked(v: [f64; 3]) -> Option<[f64; 3]> {
    let sq = v[0].mul_add(v[0], v[1].mul_add(v[1], v[2] * v[2]));
    if !sq.is_finite() || sq <= 1e-18 {
        return None;
    }
    let inv = sq.sqrt().recip();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

struct JacobiSweepResult {
    diag: [[f64; 3]; 3],
    vecs: [[f64; 3]; 3],
}

/// Core deterministic $3\times 3$ symmetric cyclic Jacobi sweep. When `COMPUTE_VECS` is `false`,
/// all eigenvector rotations are elided at compile time.
fn jacobi_sweep_sym3x3<const COMPUTE_VECS: bool>(
    mut mat: [[f64; 3]; 3],
) -> Option<JacobiSweepResult> {
    if !mat.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    let mut vecs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..15 {
        let mut max_off = 0.0_f64;
        for (r, c) in [(0, 1), (0, 2), (1, 2)] {
            let off = mat[r][c];
            if off.abs() > max_off {
                max_off = off.abs();
            }
            if off.abs() <= 1e-12 {
                continue;
            }
            let tau = (mat[c][c] - mat[r][r]) / (2.0 * off);
            let tan = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let cos = 1.0 / (1.0 + tan * tan).sqrt();
            let sin = tan * cos;
            let dr = mat[r][r];
            let dc = mat[c][c];
            mat[r][r] = dr - tan * off;
            mat[c][c] = dc + tan * off;
            mat[r][c] = 0.0;
            mat[c][r] = 0.0;
            let other = 3 - r - c;
            let mor = mat[other][r];
            let moc = mat[other][c];
            mat[other][r] = cos * mor - sin * moc;
            mat[r][other] = mat[other][r];
            mat[other][c] = sin * mor + cos * moc;
            mat[c][other] = mat[other][c];
            if COMPUTE_VECS {
                for row in &mut vecs {
                    let vr = row[r];
                    let vc = row[c];
                    row[r] = cos * vr - sin * vc;
                    row[c] = sin * vr + cos * vc;
                }
            }
        }
        if max_off <= 1e-12 {
            break;
        }
    }
    Some(JacobiSweepResult { diag: mat, vecs })
}

/// Exact deterministic $3\times 3$ symmetric cyclic Jacobi eigensolver returning sorted descending
/// eigenvalues `[λ1, λ2, λ3]` and their corresponding normalized eigenvectors `[e0, e1, e2]`.
///
/// Fails closed (`None`) if any input entry or converged eigenvalue is non-finite.
#[must_use]
pub fn jacobi_eigenvectors_sym3x3(mat: [[f64; 3]; 3]) -> Option<([f64; 3], [[f64; 3]; 3])> {
    let JacobiSweepResult { diag, vecs } = jacobi_sweep_sym3x3::<true>(mat)?;
    let mut pairs = [
        (diag[0][0], [vecs[0][0], vecs[1][0], vecs[2][0]]),
        (diag[1][1], [vecs[0][1], vecs[1][1], vecs[2][1]]),
        (diag[2][2], [vecs[0][2], vecs[1][2], vecs[2][2]]),
    ];
    for (val, _) in &pairs {
        if !val.is_finite() {
            return None;
        }
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let e0 = normalize_f64_checked(pairs[0].1)?;
    let e1 = normalize_f64_checked(pairs[1].1)?;
    let e2 = normalize_f64_checked(pairs[2].1)?;
    Some(([pairs[0].0, pairs[1].0, pairs[2].0], [e0, e1, e2]))
}

/// Exact deterministic $3\times 3$ symmetric cyclic Jacobi eigensolver returning signed eigenvalues
/// `[λ1, λ2, λ3]` sorted descending (`λ1 >= λ2 >= λ3`), skipping eigenvector matrix rotations.
///
/// Preserves true signed eigenvalues (exact parity with [`jacobi_eigenvectors_sym3x3`]); callers
/// with positive semi-definite inputs (e.g. gyration tensors) should clamp roundoff (`.max(0.0)`)
/// before taking `.sqrt()`. Fails closed (`None`) on any non-finite input or converged eigenvalue.
#[must_use]
pub fn sym3x3_eigenvalues_desc(mat: [[f64; 3]; 3]) -> Option<[f64; 3]> {
    let JacobiSweepResult { diag, .. } = jacobi_sweep_sym3x3::<false>(mat)?;
    let mut vals = [diag[0][0], diag[1][1], diag[2][2]];
    for &v in &vals {
        if !v.is_finite() {
            return None;
        }
    }
    vals.sort_by(|a, b| b.total_cmp(a));
    Some(vals)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orthonormal_axis_helpers_preserve_unit_length_and_orthogonality() {
        for dir in [
            [1.0_f32, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            normalize([0.95, 0.2, -0.1]),
            normalize([-0.3, 0.7, 0.6]),
        ] {
            let ortho = orthogonal_unit_axis(dir);
            assert!(dot(ortho, dir).abs() < 1e-6);
            assert!((dot(ortho, ortho) - 1.0).abs() < 1e-6);
        }
        assert_eq!(
            orthogonal_unit_axis_checked([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            [0.0, 1.0, 0.0]
        );
    }

    #[test]
    fn dist_sq_and_triad_basis_are_well_conditioned() {
        assert!((dist_sq([1.0, 2.0, 3.0], [4.0, 6.0, 3.0]) - 25.0).abs() < 1e-6);
        assert!((dist([1.0, 2.0, 3.0], [4.0, 6.0, 3.0]) - 5.0).abs() < 1e-6);
        let col_basis = triad_orthonormal_basis([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]);
        let e1 = [col_basis[0][0], col_basis[1][0], col_basis[2][0]];
        let e2 = [col_basis[0][1], col_basis[1][1], col_basis[2][1]];
        let e3 = [col_basis[0][2], col_basis[1][2], col_basis[2][2]];
        assert!(dot(e1, e2).abs() < 1e-6);
        assert!(dot(e1, e3).abs() < 1e-6);
        assert!(dot(e2, e3).abs() < 1e-6);
    }

    #[test]
    fn sym3x3_eigenvalues_desc_matches_full_jacobi_eigenvectors() {
        let matrices = [
            // Zero matrix
            [[0.0_f64; 3]; 3],
            // Diagonal with repeated eigenvalues
            [[5.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 5.0]],
            // PSD gyration-like matrix
            [[14.2, -3.1, 2.4], [-3.1, 8.7, -1.5], [2.4, -1.5, 4.9]],
            // Indefinite symmetric matrix with negative eigenvalues
            [[-6.0, 2.5, -1.2], [2.5, 3.0, 4.1], [-1.2, 4.1, -2.0]],
        ];

        for mat in matrices {
            let (full_vals, vecs) =
                jacobi_eigenvectors_sym3x3(mat).expect("finite symmetric matrix must converge");
            let fast_vals =
                sym3x3_eigenvalues_desc(mat).expect("eigenvalue-only path must converge");
            assert!(full_vals[0] >= full_vals[1] && full_vals[1] >= full_vals[2]);
            for k in 0..3 {
                assert!(
                    (full_vals[k] - fast_vals[k]).abs() <= 1e-12,
                    "eigenvalue parity mismatch at k={k}: full={} fast={}",
                    full_vals[k],
                    fast_vals[k]
                );
                // Verify A * v_k == lambda_k * v_k
                let v = vecs[k];
                for r in 0..3 {
                    let av = mat[r][0] * v[0] + mat[r][1] * v[1] + mat[r][2] * v[2];
                    assert!(
                        (av - full_vals[k] * v[r]).abs() <= 1e-9,
                        "eigenpair residual too large at k={k}, r={r}"
                    );
                }
            }
            // Verify eigenvector orthonormality
            for i in 0..3 {
                for j in 0..3 {
                    let d =
                        vecs[i][0] * vecs[j][0] + vecs[i][1] * vecs[j][1] + vecs[i][2] * vecs[j][2];
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!((d - expected).abs() <= 1e-10);
                }
            }
        }

        // Indefinite matrix must preserve its negative eigenvalue without clamping
        let indef = [[-6.0, 2.5, -1.2], [2.5, 3.0, 4.1], [-1.2, 4.1, -2.0]];
        let vals = sym3x3_eigenvalues_desc(indef).expect("indefinite");
        assert!(vals[2] < -4.0, "negative eigenvalue must not be clamped");

        // Fail closed on NaN / Inf
        let nan_mat = [[1.0, f64::NAN, 0.0], [f64::NAN, 2.0, 0.0], [0.0, 0.0, 3.0]];
        assert!(sym3x3_eigenvalues_desc(nan_mat).is_none());
        assert!(jacobi_eigenvectors_sym3x3(nan_mat).is_none());
        let inf_mat = [[1.0, 0.0, 0.0], [0.0, f64::INFINITY, 0.0], [0.0, 0.0, 3.0]];
        assert!(sym3x3_eigenvalues_desc(inf_mat).is_none());
        assert!(jacobi_eigenvectors_sym3x3(inf_mat).is_none());
    }

    #[test]
    fn is_finite_xyz_and_dist_sq_finite_fail_closed_on_nan_and_inf() {
        assert!(is_finite_xyz([1.0, -2.5, 0.0]));
        assert!(!is_finite_xyz([f32::NAN, 0.0, 0.0]));
        assert!(!is_finite_xyz([0.0, f32::INFINITY, 0.0]));
        assert!(!is_finite_xyz([0.0, 0.0, f32::NEG_INFINITY]));

        assert_eq!(dist_sq_finite([0.0, 0.0, 0.0], [3.0, 4.0, 0.0]), Some(25.0));
        assert_eq!(dist_sq_finite([f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0]), None);
        assert_eq!(
            dist_sq_finite([0.0, 0.0, 0.0], [f32::INFINITY, 0.0, 0.0]),
            None
        );
        assert_eq!(
            dist_sq_finite([-f32::MAX, 0.0, 0.0], [f32::MAX, 0.0, 0.0]),
            None
        );
    }
}
