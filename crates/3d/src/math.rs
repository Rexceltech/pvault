//! Shared Inline 3D Euclidean Vector, Distance & Orthonormal Basis Primitives (`pvault_3d::math`).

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
}
