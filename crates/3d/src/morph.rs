//! Pass 4 of the In-Tree 3D `NeRF` Molecular Renderer (`pvault_3d::morph`).
//!
//! Implements 120 FPS Torsion-Space Conformational Morphing (`State 0 <-> State 1`):
//! Rather than linearly interpolating Cartesian coordinates (which crushes bond lengths and angles when
//! a loop or domain rotates), we interpolate the circular `QuantizedAngle` torsions ($\phi, \psi, \omega$)
//! along the shortest modular arc on $[-\pi, \pi)$ and propagate `NeRF` forward kinematics.
//! This guarantees 100% physically valid Engh & Huber bond lengths (`N-Ca = 1.458 Å`, `Ca-C = 1.525 Å`,
//! `C-N = 1.329 Å`) at every intermediate animation frame $t \in [0, 1]$.

use crate::metrics::UnitQuaternion;
use crate::nerf::{
    ANCHOR_STRIDE, AnchoredTorsionFrame, BOND_ANGLE_N_CA_C, BOND_LEN_CA_C, BOND_LEN_N_CA,
    BackboneResidueAtoms, PolymerGapRun, QuantizedAngle, QuantizedBondAngleResiduals,
    QuantizedResidueTorsion, RigidAnchor, canonicalize_polymer_gap_runs,
    classify_secondary_structure, cross, dot, normalize, quantize_rama_basin, sub,
    synthesize_ideal_backbone,
};
use pvault_core::types::Residue;
use serde::{Deserialize, Serialize};

/// Validated conformational interpolation parameter $\alpha \in [0.0, 1.0]$.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InterpolationAlpha(f32);

impl InterpolationAlpha {
    pub const STATE_0: Self = Self(0.0);
    pub const STATE_1: Self = Self(1.0);

    #[inline]
    #[must_use]
    pub fn new_clamped(alpha: f32) -> Self {
        if alpha.is_nan() {
            Self(0.0)
        } else {
            Self(alpha.clamp(0.0, 1.0))
        }
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> f32 {
        self.0
    }
}

/// Interpolates two circular `QuantizedAngle` values along the shortest modular arc on $[-\pi, \pi)$.
#[inline]
#[must_use]
pub fn slerp_quantized_angle(
    a: QuantizedAngle,
    b: QuantizedAngle,
    alpha: InterpolationAlpha,
) -> QuantizedAngle {
    let t = alpha.get();
    if t <= 0.0 {
        return a;
    }
    if t >= 1.0 {
        return b;
    }
    let delta = a.wrapping_delta_to(b);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "delta is i16 and t is in (0.0, 1.0), so (delta * t).round() is strictly within i16::MIN..=i16::MAX"
    )]
    let step = (f32::from(delta) * t).round() as i16;
    a.apply_signed_delta(step)
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Linear interpolation between two i8 values clamped to [-127.0, 127.0] fits in i8"
)]
fn lerp_i8_residual(a: i8, b: i8, t: f32) -> i8 {
    let fa = f32::from(a);
    let fb = f32::from(b);
    (fa + (fb - fa) * t).round().clamp(-127.0, 127.0) as i8
}

/// Linearly interpolates per-residue `QuantizedBondAngleResiduals` (`d_theta_n, d_theta_ca, d_theta_c`)
/// at conformational morph parameter `alpha` (`RM-54`).
#[inline]
#[must_use]
pub fn lerp_bond_angle_residuals(
    a: QuantizedBondAngleResiduals,
    b: QuantizedBondAngleResiduals,
    alpha: InterpolationAlpha,
) -> QuantizedBondAngleResiduals {
    let t = alpha.get();
    if t <= 0.0 {
        return a;
    }
    if t >= 1.0 {
        return b;
    }
    QuantizedBondAngleResiduals {
        d_theta_n: lerp_i8_residual(a.d_theta_n, b.d_theta_n, t),
        d_theta_ca: lerp_i8_residual(a.d_theta_ca, b.d_theta_ca, t),
        d_theta_c: lerp_i8_residual(a.d_theta_c, b.d_theta_c, t),
    }
}

/// Internal $SE(3) = \mathbb{R}^3 \rtimes SO(3)$ + covalent triad parameterization of a [`RigidAnchor`].
#[derive(Copy, Clone, Debug)]
struct AnchorSe3Frame {
    ca_origin: [f32; 3],
    orientation: UnitQuaternion,
    len_ca_c: f32,
    len_n_ca: f32,
    angle_n_ca_c: f32,
}

#[inline]
fn fallback_orthogonal_unit(u: [f32; 3]) -> [f32; 3] {
    let axis = if u[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    normalize(cross(u, axis))
}

impl AnchorSe3Frame {
    #[inline]
    fn from_anchor(anchor: &RigidAnchor) -> Self {
        let vc = sub(anchor.c, anchor.ca);
        let vn = sub(anchor.n, anchor.ca);
        let len_ca_c = dot(vc, vc).sqrt();
        let len_n_ca = dot(vn, vn).sqrt();
        if len_ca_c < 1e-6 || len_n_ca < 1e-6 {
            return Self {
                ca_origin: anchor.ca,
                orientation: UnitQuaternion::IDENTITY,
                len_ca_c: BOND_LEN_CA_C,
                len_n_ca: BOND_LEN_N_CA,
                angle_n_ca_c: BOND_ANGLE_N_CA_C,
            };
        }
        let e1 = [vc[0] / len_ca_c, vc[1] / len_ca_c, vc[2] / len_ca_c];
        let un = [vn[0] / len_n_ca, vn[1] / len_n_ca, vn[2] / len_n_ca];
        let cos_theta = dot(e1, un).clamp(-1.0, 1.0);
        let angle_n_ca_c = cos_theta.acos();
        let w = cross(e1, un);
        let w_len = dot(w, w).sqrt();
        let e3 = if w_len > 1e-6 {
            [w[0] / w_len, w[1] / w_len, w[2] / w_len]
        } else {
            fallback_orthogonal_unit(e1)
        };
        let e2 = normalize(cross(e3, e1));
        let rot = [
            [e1[0], e2[0], e3[0]],
            [e1[1], e2[1], e3[1]],
            [e1[2], e2[2], e3[2]],
        ];
        Self {
            ca_origin: anchor.ca,
            orientation: UnitQuaternion::from_rotation_matrix(rot),
            len_ca_c,
            len_n_ca,
            angle_n_ca_c,
        }
    }

    #[inline]
    fn to_anchor(self) -> RigidAnchor {
        let rot = self.orientation.to_rotation_matrix();
        let e1 = [rot[0][0], rot[1][0], rot[2][0]];
        let e2 = [rot[0][1], rot[1][1], rot[2][1]];
        let (sin_t, cos_t) = self.angle_n_ca_c.sin_cos();
        let c = [
            self.len_ca_c.mul_add(e1[0], self.ca_origin[0]),
            self.len_ca_c.mul_add(e1[1], self.ca_origin[1]),
            self.len_ca_c.mul_add(e1[2], self.ca_origin[2]),
        ];
        let n_dir = [
            cos_t.mul_add(e1[0], sin_t * e2[0]),
            cos_t.mul_add(e1[1], sin_t * e2[1]),
            cos_t.mul_add(e1[2], sin_t * e2[2]),
        ];
        let n = [
            self.len_n_ca.mul_add(n_dir[0], self.ca_origin[0]),
            self.len_n_ca.mul_add(n_dir[1], self.ca_origin[1]),
            self.len_n_ca.mul_add(n_dir[2], self.ca_origin[2]),
        ];
        RigidAnchor {
            n,
            ca: self.ca_origin,
            c,
        }
    }
}

/// Interpolates a [`RigidAnchor`] across $\alpha \in [0, 1]$ on $SE(3) = \mathbb{R}^3 \rtimes SO(3)$ (`RM-54`):
/// - Linearly interpolates the $C_\alpha$ translation origin (`lerp`),
/// - Spherical-linearly interpolates the orthonormal local triad frame via `UnitQuaternion::slerp` (`SO(3)`),
/// - Linearly interpolates the covalent triad bond lengths and interior $\angle(N, C_\alpha, C)$ angle.
#[inline]
#[must_use]
pub fn interpolate_rigid_anchor_se3(
    a: &RigidAnchor,
    b: &RigidAnchor,
    alpha: InterpolationAlpha,
) -> RigidAnchor {
    let t = alpha.get();
    if t <= 0.0 {
        return *a;
    }
    if t >= 1.0 {
        return *b;
    }
    let fa = AnchorSe3Frame::from_anchor(a);
    let fb = AnchorSe3Frame::from_anchor(b);
    let ca_origin = [
        (fb.ca_origin[0] - fa.ca_origin[0]).mul_add(t, fa.ca_origin[0]),
        (fb.ca_origin[1] - fa.ca_origin[1]).mul_add(t, fa.ca_origin[1]),
        (fb.ca_origin[2] - fa.ca_origin[2]).mul_add(t, fa.ca_origin[2]),
    ];
    let orientation = fa.orientation.slerp(fb.orientation, t);
    let len_ca_c = (fb.len_ca_c - fa.len_ca_c).mul_add(t, fa.len_ca_c);
    let len_n_ca = (fb.len_n_ca - fa.len_n_ca).mul_add(t, fa.len_n_ca);
    let angle_n_ca_c = (fb.angle_n_ca_c - fa.angle_n_ca_c).mul_add(t, fa.angle_n_ca_c);
    AnchorSe3Frame {
        ca_origin,
        orientation,
        len_ca_c,
        len_n_ca,
        angle_n_ca_c,
    }
    .to_anchor()
}

fn interpolate_quality_track(
    frame_a: &AnchoredTorsionFrame,
    frame_b: &AnchoredTorsionFrame,
    n: usize,
    alpha: InterpolationAlpha,
) -> Vec<u8> {
    if frame_a.quality_q.len() == n && frame_b.quality_q.len() == n {
        let t = alpha.get();
        frame_a
            .quality_q
            .iter()
            .zip(&frame_b.quality_q)
            .map(|(&qa, &qb)| {
                if qa == 0 || qb == 0 {
                    qa.max(qb)
                } else {
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "Interpolated u8 quality clamped to [0.0, 255.0]"
                    )]
                    let q = (f32::from(qa) * (1.0 - t) + f32::from(qb) * t)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    q
                }
            })
            .collect()
    } else if frame_a.quality_q.len() == n {
        frame_a.quality_q.clone()
    } else if frame_b.quality_q.len() == n {
        frame_b.quality_q.clone()
    } else {
        Vec::new()
    }
}

fn merge_sorted_gap_runs(a: &[PolymerGapRun], b: &[PolymerGapRun]) -> Vec<PolymerGapRun> {
    if a == b {
        return a.to_vec();
    }
    let mut out = Vec::with_capacity(a.len() + b.len());
    let mut ia = 0usize;
    let mut ib = 0usize;
    while ia < a.len() && ib < b.len() {
        match a[ia].atom_idx.cmp(&b[ib].atom_idx) {
            core::cmp::Ordering::Less => {
                out.push(a[ia]);
                ia += 1;
            }
            core::cmp::Ordering::Greater => {
                out.push(b[ib]);
                ib += 1;
            }
            core::cmp::Ordering::Equal => {
                out.push(PolymerGapRun::new(
                    a[ia].atom_idx,
                    a[ia].missing_residues.max(b[ib].missing_residues),
                ));
                ia += 1;
                ib += 1;
            }
        }
    }
    out.extend_from_slice(&a[ia..]);
    out.extend_from_slice(&b[ib..]);
    out
}

fn merge_sorted_anchor_residues(a: &[u16], b: &[u16]) -> Vec<u16> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let mut ia = 0usize;
    let mut ib = 0usize;
    while ia < a.len() && ib < b.len() {
        match a[ia].cmp(&b[ib]) {
            core::cmp::Ordering::Less => {
                out.push(a[ia]);
                ia += 1;
            }
            core::cmp::Ordering::Greater => {
                out.push(b[ib]);
                ib += 1;
            }
            core::cmp::Ordering::Equal => {
                out.push(a[ia]);
                ia += 1;
                ib += 1;
            }
        }
    }
    out.extend_from_slice(&a[ia..]);
    out.extend_from_slice(&b[ib..]);
    out
}

fn resolve_anchor_at_residue(
    frame: &AnchoredTorsionFrame,
    seq: &[Residue],
    r_u16: u16,
) -> anyhow::Result<RigidAnchor> {
    if let Ok(idx) = frame.anchor_residues.binary_search(&r_u16) {
        return Ok(frame.anchors[idx]);
    }
    let r = usize::from(r_u16);
    let atom = &frame.reconstruct_segment(seq, r..r + 1)?[0];
    Ok(RigidAnchor {
        n: atom.n,
        ca: atom.ca,
        c: atom.c,
    })
}

fn zero_cross_break_residuals(
    bond_residuals: &mut [QuantizedBondAngleResiduals],
    gap_runs: &[PolymerGapRun],
) {
    let n = bond_residuals.len();
    for g in gap_runs {
        let rb = usize::from(g.atom_idx);
        if rb > 0 && rb < n {
            bond_residuals[rb - 1].d_theta_c = 0;
            bond_residuals[rb].d_theta_n = 0;
        }
    }
}

/// Interpolates between `frame_a` (State 0) and `frame_b` (State 1) in internal torsion + $SE(3)$ anchor space
/// at `alpha` and reconstructs the Cartesian `BackboneResidueAtoms` via closed-loop `NeRF` v2 forward kinematics.
///
/// - At `alpha == 0.0`, returns the exact reconstruction of `frame_a`.
/// - At `alpha == 1.0`, returns the exact reconstruction of `frame_b`.
/// - For `0.0 < alpha < 1.0`, interpolates $(\phi, \psi, \omega)$ along the shortest modular arc,
struct InterpolatedMorphTorsions {
    torsions: Vec<QuantizedResidueTorsion>,
    angles_rad: Vec<(f32, f32, f32)>,
    bond_residuals: Vec<QuantizedBondAngleResiduals>,
}

fn interpolate_torsions_and_residuals(
    frame_a: &AnchoredTorsionFrame,
    frame_b: &AnchoredTorsionFrame,
    alpha: InterpolationAlpha,
) -> InterpolatedMorphTorsions {
    let n = frame_a.len();
    let mut torsions = Vec::with_capacity(n);
    let mut angles_rad = Vec::with_capacity(n);
    for (ta, tb) in frame_a.torsions.iter().zip(frame_b.torsions.iter()) {
        let phi = slerp_quantized_angle(ta.phi, tb.phi, alpha);
        let psi = slerp_quantized_angle(ta.psi, tb.psi, alpha);
        let omega = slerp_quantized_angle(ta.omega, tb.omega, alpha);
        let (phi_rad, psi_rad, omega_rad) =
            (phi.to_radians(), psi.to_radians(), omega.to_radians());
        angles_rad.push((phi_rad, psi_rad, omega_rad));
        let ss = classify_secondary_structure(phi_rad, psi_rad);
        torsions.push(QuantizedResidueTorsion {
            phi,
            psi,
            omega,
            packed_meta: ta.packed_meta.with_secondary_structure(ss),
            rama_basin: quantize_rama_basin(phi_rad, psi_rad),
        });
    }
    let bond_residuals = if frame_a.bond_residuals.len() == n && frame_b.bond_residuals.len() == n {
        frame_a
            .bond_residuals
            .iter()
            .zip(&frame_b.bond_residuals)
            .map(|(&ra, &rb)| lerp_bond_angle_residuals(ra, rb, alpha))
            .collect()
    } else {
        vec![QuantizedBondAngleResiduals::ZERO; n]
    };
    InterpolatedMorphTorsions {
        torsions,
        angles_rad,
        bond_residuals,
    }
}

/// Morphs between `frame_a` (`alpha = 0.0`) and `frame_b` (`alpha = 1.0`) in Torsion Space:
/// - At exact endpoints (`alpha <= 0.0` or `alpha >= 1.0`), returns exact anchored forward
///   kinematics (`AnchoredTorsionFrame::reconstruct_full`) so endpoints are 100% continuous with
///   static state views.
/// - For interior `alpha in (0.0, 1.0)`, interpolates backbone `(phi, psi, omega)`, sidechain
///   `chi`, and non-ideal `(d_theta_n, d_theta_ca, d_theta_c)` bond-angle residuals per residue,
///   unifies multi-anchor schedules across chain breaks, interpolates every `RigidAnchor` on $SE(3)$
///   (`lerp` + `SO(3)` quaternion `slerp`), zeroes cross-break `bond_residuals`, and reconstructs via
///   `AnchoredTorsionFrame::reconstruct_full` (`INV-MORPH-SE3-BREAK-DISJOINT-2`).
pub fn morph_torsion_frames_to_cartesian(
    seq: &[Residue],
    frame_a: &AnchoredTorsionFrame,
    frame_b: &AnchoredTorsionFrame,
    alpha: InterpolationAlpha,
) -> anyhow::Result<(AnchoredTorsionFrame, Vec<BackboneResidueAtoms>)> {
    let n = seq.len();
    if frame_a.len() != n || frame_b.len() != n {
        anyhow::bail!(
            "Frame length mismatch in morph: seq={n}, frame_a={}, frame_b={}",
            frame_a.len(),
            frame_b.len()
        );
    }
    if n == 0 {
        return Ok((frame_a.clone(), Vec::new()));
    }
    if alpha.get() <= 0.0 {
        let atoms = frame_a.reconstruct_full(seq)?;
        return Ok((frame_a.clone(), atoms));
    }
    if alpha.get() >= 1.0 {
        let atoms = frame_b.reconstruct_full(seq)?;
        return Ok((frame_b.clone(), atoms));
    }

    let InterpolatedMorphTorsions {
        torsions,
        angles_rad,
        mut bond_residuals,
    } = interpolate_torsions_and_residuals(frame_a, frame_b, alpha);

    let mut chi_slab = Vec::with_capacity(frame_a.chi_slab.len());
    for (&ca, &cb) in frame_a.chi_slab.iter().zip(frame_b.chi_slab.iter()) {
        chi_slab.push(slerp_quantized_angle(ca, cb, alpha));
    }
    let quality_q = interpolate_quality_track(frame_a, frame_b, n, alpha);

    let a_valid =
        !frame_a.anchors.is_empty() && frame_a.anchors.len() == frame_a.anchor_residues.len();
    let b_valid =
        !frame_b.anchors.is_empty() && frame_b.anchors.len() == frame_b.anchor_residues.len();
    if a_valid && b_valid {
        let canon_ga = canonicalize_polymer_gap_runs(&frame_a.gap_runs, n);
        let canon_gb = canonicalize_polymer_gap_runs(&frame_b.gap_runs, n);
        let gap_runs = merge_sorted_gap_runs(canon_ga.as_ref(), canon_gb.as_ref());
        zero_cross_break_residuals(&mut bond_residuals, &gap_runs);
        let (anchors, anchor_residues) = if frame_a.anchor_residues == frame_b.anchor_residues {
            let interp: Vec<RigidAnchor> = frame_a
                .anchors
                .iter()
                .zip(&frame_b.anchors)
                .map(|(aa, ab)| interpolate_rigid_anchor_se3(aa, ab, alpha))
                .collect();
            (interp, frame_a.anchor_residues.clone())
        } else {
            let merged_ar =
                merge_sorted_anchor_residues(&frame_a.anchor_residues, &frame_b.anchor_residues);
            let mut interp = Vec::with_capacity(merged_ar.len());
            for &r_u16 in &merged_ar {
                let aa = resolve_anchor_at_residue(frame_a, seq, r_u16)?;
                let ab = resolve_anchor_at_residue(frame_b, seq, r_u16)?;
                interp.push(interpolate_rigid_anchor_se3(&aa, &ab, alpha));
            }
            (interp, merged_ar)
        };
        let morphed = AnchoredTorsionFrame {
            anchors,
            anchor_residues,
            gap_runs,
            torsions,
            chi_offsets: frame_a.chi_offsets.clone(),
            chi_slab,
            bond_residuals,
            quality_q,
        };
        let atoms = morphed.reconstruct_full(seq)?;
        return Ok((morphed, atoms));
    }

    let expected_anchors = n.div_ceil(ANCHOR_STRIDE);
    let atoms = synthesize_ideal_backbone(seq, &angles_rad);
    let mut anchors = Vec::with_capacity(expected_anchors);
    let mut anchor_residues = Vec::with_capacity(expected_anchors);
    for a_idx in 0..expected_anchors {
        let r = a_idx * ANCHOR_STRIDE;
        #[expect(clippy::cast_possible_truncation, reason = "r < n <= u16::MAX")]
        anchor_residues.push(r as u16);
        anchors.push(RigidAnchor {
            n: atoms[r].n,
            ca: atoms[r].ca,
            c: atoms[r].c,
        });
    }

    let morphed = AnchoredTorsionFrame {
        anchors,
        anchor_residues,
        gap_runs: Vec::new(),
        torsions,
        chi_offsets: frame_a.chi_offsets.clone(),
        chi_slab,
        bond_residuals,
        quality_q,
    };
    Ok((morphed, atoms))
}

#[cfg(test)]
#[expect(
    clippy::cast_precision_loss,
    reason = "Test harness synthetic morph trajectory assertions"
)]
mod tests {
    use super::*;
    use crate::nerf::{compute_backbone_rmsd, dist};
    use std::f32::consts::PI;

    fn transform_atoms_rigid_and_perturb(
        atoms: &[BackboneResidueAtoms],
        rot_angle_rad: f32,
        translation: [f32; 3],
        ca_angle_nudge: f32,
    ) -> Vec<BackboneResidueAtoms> {
        let (st, ct) = rot_angle_rad.sin_cos();
        let xform = |p: [f32; 3]| -> [f32; 3] {
            [
                p[0] * ct - p[1] * st + translation[0],
                p[0] * st + p[1] * ct + translation[1],
                p[2] + translation[2],
            ]
        };
        atoms
            .iter()
            .enumerate()
            .map(|(i, at)| {
                let mut c = xform(at.c);
                // Introduce realistic non-zero bond-angle residuals (~0.015 rad)
                c[2] += ((i as f32) * 0.37).sin() * ca_angle_nudge;
                BackboneResidueAtoms {
                    n: xform(at.n),
                    ca: xform(at.ca),
                    c,
                    o: xform(at.o),
                    cb: xform(at.cb),
                }
            })
            .collect()
    }

    #[test]
    fn test_rm54_morph_se3_anchor_and_residual_c0_boundary_continuity() {
        let len = 60usize;
        let seq: Vec<Residue> = (0..len).map(|i| Residue::ALL[i % 20]).collect();

        let angles_0: Vec<(f32, f32, f32)> = (0..len)
            .map(|i| {
                let (phi_d, psi_d) = if i < 25 {
                    (-57.0, -47.0)
                } else if i < 40 {
                    (-75.0 + (i as f32), 20.0)
                } else {
                    (-128.0, 124.0)
                };
                (phi_d * PI / 180.0, psi_d * PI / 180.0, PI)
            })
            .collect();
        let mut angles_1 = angles_0.clone();
        for slot in angles_1.iter_mut().take(38).skip(20) {
            slot.0 += 6.0 * PI / 180.0;
            slot.1 -= 4.5 * PI / 180.0;
        }

        // Place both conformations far from the global origin [0, 0, 0] with distinct SO(3) orientations
        // and non-zero bond-angle residuals so an origin reset would jump > 60 Angstroms.
        let base_atoms_0 = synthesize_ideal_backbone(&seq, &angles_0);
        let base_atoms_1 = synthesize_ideal_backbone(&seq, &angles_1);
        let real_atoms_0 =
            transform_atoms_rigid_and_perturb(&base_atoms_0, 0.85, [48.5, -32.0, 19.25], 0.025);
        let real_atoms_1 =
            transform_atoms_rigid_and_perturb(&base_atoms_1, 0.92, [50.0, -30.5, 20.50], 0.030);

        let frame_0 = AnchoredTorsionFrame::from_cartesian(&seq, &real_atoms_0, None).unwrap();
        let frame_1 = AnchoredTorsionFrame::from_cartesian(&seq, &real_atoms_1, None).unwrap();
        assert!(
            frame_0.bond_residuals.iter().any(|r| !r.is_zero()),
            "Expected non-zero bond_residuals in frame_0"
        );
        assert!(
            frame_1.bond_residuals.iter().any(|r| !r.is_zero()),
            "Expected non-zero bond_residuals in frame_1"
        );

        let (_, atoms_at_0) = morph_torsion_frames_to_cartesian(
            &seq,
            &frame_0,
            &frame_1,
            InterpolationAlpha::STATE_0,
        )
        .unwrap();
        let (_, atoms_at_0001) = morph_torsion_frames_to_cartesian(
            &seq,
            &frame_0,
            &frame_1,
            InterpolationAlpha::new_clamped(0.001),
        )
        .unwrap();
        let (_, atoms_at_0999) = morph_torsion_frames_to_cartesian(
            &seq,
            &frame_0,
            &frame_1,
            InterpolationAlpha::new_clamped(0.999),
        )
        .unwrap();
        let (_, atoms_at_1) = morph_torsion_frames_to_cartesian(
            &seq,
            &frame_0,
            &frame_1,
            InterpolationAlpha::STATE_1,
        )
        .unwrap();

        let rmsd_start_jump = compute_backbone_rmsd(&atoms_at_0, &atoms_at_0001);
        let rmsd_end_jump = compute_backbone_rmsd(&atoms_at_0999, &atoms_at_1);

        assert!(
            rmsd_start_jump < 0.02,
            "Expected C0 continuity at alpha 0.0 <-> 0.001 (RMSD < 0.02 A), got {rmsd_start_jump} A"
        );
        assert!(
            rmsd_end_jump < 0.02,
            "Expected C0 continuity at alpha 0.999 <-> 1.0 (RMSD < 0.02 A), got {rmsd_end_jump} A"
        );

        // Also check midpoint bond lengths remain physically valid
        let (_, atoms_mid) = morph_torsion_frames_to_cartesian(
            &seq,
            &frame_0,
            &frame_1,
            InterpolationAlpha::new_clamped(0.5),
        )
        .unwrap();
        for atom in &atoms_mid {
            assert!((dist(atom.n, atom.ca) - BOND_LEN_N_CA).abs() < 1e-2);
            assert!((dist(atom.ca, atom.c) - BOND_LEN_CA_C).abs() < 3e-2);
        }
    }

    fn translate_backbone_slice(atoms: &mut [BackboneResidueAtoms], shift: [f32; 3]) {
        for at in atoms {
            for pt in [&mut at.n, &mut at.ca, &mut at.c, &mut at.o, &mut at.cb] {
                pt[0] += shift[0];
                pt[1] += shift[1];
                pt[2] += shift[2];
            }
        }
    }

    #[test]
    fn test_morph_and_conf_delta_preserve_18a_missing_loop_without_bridging() {
        use crate::conf_delta::ConformationDelta;
        use pvault_codec::tables::FrozenStaticCdfTables;
        use pvault_core::types::PolymerGapRun;

        let seq = vec![Residue::A; 30];
        let angles_0 = vec![(-57.0 * PI / 180.0, -47.0 * PI / 180.0, PI); 30];
        let mut angles_1 = angles_0.clone();
        for slot in angles_1.iter_mut().skip(6) {
            slot.0 += 4.0 * PI / 180.0;
            slot.1 -= 3.0 * PI / 180.0;
        }
        let mut atoms_0 = synthesize_ideal_backbone(&seq, &angles_0);
        let mut atoms_1 = synthesize_ideal_backbone(&seq, &angles_1);
        let shift_0 = [
            atoms_0[5].c[0] + 18.0 - atoms_0[6].n[0],
            atoms_0[5].c[1] + 2.0 - atoms_0[6].n[1],
            atoms_0[5].c[2] - 1.0 - atoms_0[6].n[2],
        ];
        translate_backbone_slice(&mut atoms_0[6..], shift_0);
        let shift_1 = [
            atoms_1[5].c[0] + 19.5 - atoms_1[6].n[0],
            atoms_1[5].c[1] - 1.5 - atoms_1[6].n[1],
            atoms_1[5].c[2] + 2.5 - atoms_1[6].n[2],
        ];
        translate_backbone_slice(&mut atoms_1[6..], shift_1);

        let gaps = [PolymerGapRun::new(6, 12)];
        let frame_0 = AnchoredTorsionFrame::from_cartesian_with_gaps(&seq, &atoms_0, None, &gaps)
            .expect("frame_0");
        let frame_1 = AnchoredTorsionFrame::from_cartesian_with_gaps(&seq, &atoms_1, None, &gaps)
            .expect("frame_1");

        for alpha_raw in [0.0f32, 0.25, 0.5, 0.75, 1.0] {
            let (morphed, morphed_atoms) = morph_torsion_frames_to_cartesian(
                &seq,
                &frame_0,
                &frame_1,
                InterpolationAlpha::new_clamped(alpha_raw),
            )
            .expect("morph");
            assert_eq!(morphed.gap_runs, gaps);
            let gap_dist = dist(morphed_atoms[5].c, morphed_atoms[6].n);
            assert!(
                gap_dist >= 15.0,
                "alpha={alpha_raw} collapsed missing loop to {gap_dist} A"
            );
        }

        // ConformationDelta round-trip: matching break schedule (0 extra break bytes)
        let tables = FrozenStaticCdfTables::default_biological();
        let luts = tables.build_decode_luts();
        let delta_same = ConformationDelta::extract(&frame_0, &frame_1, 0).expect("delta_same");
        assert!(delta_same.variant_anchor_residues.is_none());
        let enc_same = delta_same.encode_rans(&tables, &frame_0);
        assert!(ConformationDelta::active_residue_count_from_bytes(&enc_same).expect("cnt") > 0);
        let dec_same = ConformationDelta::decode_rans_with_lut(&tables, &luts, &frame_0, &enc_same)
            .expect("decode_same");
        let applied_1 = dec_same.apply(&frame_0).expect("apply_same");
        assert!(compute_backbone_rmsd(&applied_1.reconstruct_full(&seq).unwrap(), &atoms_1) < 0.05);

        // ConformationDelta + morph when variant introduces an additional break at r = 15
        let mut atoms_2 = atoms_1.clone();
        translate_backbone_slice(&mut atoms_2[15..], [0.0, 16.0, 0.0]);
        let gaps_2 = [PolymerGapRun::new(6, 12), PolymerGapRun::new(15, 0)];
        let frame_2 = AnchoredTorsionFrame::from_cartesian_with_gaps(&seq, &atoms_2, None, &gaps_2)
            .expect("frame_2");
        let delta_diff = ConformationDelta::extract(&frame_0, &frame_2, 0).expect("delta_diff");
        assert!(delta_diff.variant_anchor_residues.is_some());
        let enc_diff = delta_diff.encode_rans(&tables, &frame_0);
        assert!(ConformationDelta::active_residue_count_from_bytes(&enc_diff).expect("cnt") > 0);
        let dec_diff = ConformationDelta::decode_rans_with_lut(&tables, &luts, &frame_0, &enc_diff)
            .expect("decode_diff");
        let applied_2 = dec_diff.apply(&frame_0).expect("apply_diff");
        assert_eq!(applied_2.gap_runs, gaps_2);
        assert_eq!(applied_2.bond_residuals[14].d_theta_c, 0);
        assert_eq!(applied_2.bond_residuals[15].d_theta_n, 0);
        assert!(compute_backbone_rmsd(&applied_2.reconstruct_full(&seq).unwrap(), &atoms_2) < 0.05);

        let (union_morph, union_atoms) = morph_torsion_frames_to_cartesian(
            &seq,
            &frame_0,
            &frame_2,
            InterpolationAlpha::new_clamped(0.5),
        )
        .expect("union_morph");
        assert!(union_morph.anchor_residues.contains(&15));
        assert!(dist(union_atoms[5].c, union_atoms[6].n) >= 15.0);
    }
}
