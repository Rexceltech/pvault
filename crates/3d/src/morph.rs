//! Pass 4 of the In-Tree 3D `NeRF` Molecular Renderer (`pvault_3d::morph`).
//!
//! Implements 120 FPS Torsion-Space Conformational Morphing (`State 0 <-> State 1`):
//! Rather than linearly interpolating Cartesian coordinates (which crushes bond lengths and angles when
//! a loop or domain rotates), we interpolate the circular `QuantizedAngle` torsions ($\phi, \psi, \omega$)
//! along the shortest modular arc on $[-\pi, \pi)$ and propagate `NeRF` forward kinematics.
//! This guarantees 100% physically valid Engh & Huber bond lengths (`N-Ca = 1.458 Å`, `Ca-C = 1.525 Å`,
//! `C-N = 1.329 Å`) at every intermediate animation frame $t \in [0, 1]$.

use crate::nerf::{
    ANCHOR_STRIDE, AnchoredTorsionFrame, BackboneResidueAtoms, QuantizedAngle,
    QuantizedBondAngleResiduals, QuantizedResidueTorsion, RigidAnchor,
    classify_secondary_structure, quantize_rama_basin, synthesize_ideal_backbone,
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

/// Interpolates between `frame_a` (State 0) and `frame_b` (State 1) in internal torsion space at `alpha`
/// and reconstructs the Cartesian `BackboneResidueAtoms` via `NeRF` forward kinematics.
///
/// - At `alpha == 0.0`, returns the exact reconstruction of `frame_a`.
/// - At `alpha == 1.0`, returns the exact reconstruction of `frame_b`.
/// - For `0.0 < alpha < 1.0`, interpolates $(\phi, \psi, \omega)$ along the shortest modular arc and
///   propagates `NeRF` from anchor 0 across the chain so all backbone covalent bond lengths remain exact!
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
    if alpha.get() <= 0.0 {
        let atoms = frame_a.reconstruct_full(seq)?;
        return Ok((frame_a.clone(), atoms));
    }
    if alpha.get() >= 1.0 {
        let atoms = frame_b.reconstruct_full(seq)?;
        return Ok((frame_b.clone(), atoms));
    }

    let mut torsions = Vec::with_capacity(n);
    let mut angles_rad = Vec::with_capacity(n);
    for (ta, tb) in frame_a.torsions.iter().zip(frame_b.torsions.iter()) {
        let phi = slerp_quantized_angle(ta.phi, tb.phi, alpha);
        let psi = slerp_quantized_angle(ta.psi, tb.psi, alpha);
        let omega = slerp_quantized_angle(ta.omega, tb.omega, alpha);
        let phi_rad = phi.to_radians();
        let psi_rad = psi.to_radians();
        let omega_rad = omega.to_radians();
        angles_rad.push((phi_rad, psi_rad, omega_rad));
        let ss = classify_secondary_structure(phi_rad, psi_rad);
        let packed_meta = ta.packed_meta.with_secondary_structure(ss);
        let rama_basin = quantize_rama_basin(phi_rad, psi_rad);
        torsions.push(QuantizedResidueTorsion {
            phi,
            psi,
            omega,
            packed_meta,
            rama_basin,
        });
    }

    let atoms = synthesize_ideal_backbone(seq, &angles_rad);
    let num_anchors = n.div_ceil(ANCHOR_STRIDE);
    let mut anchors = Vec::with_capacity(num_anchors);
    for a_idx in 0..num_anchors {
        let r = a_idx * ANCHOR_STRIDE;
        anchors.push(RigidAnchor {
            n: atoms[r].n,
            ca: atoms[r].ca,
            c: atoms[r].c,
        });
    }

    let mut chi_slab = Vec::with_capacity(frame_a.chi_slab.len());
    for (&ca, &cb) in frame_a.chi_slab.iter().zip(frame_b.chi_slab.iter()) {
        chi_slab.push(slerp_quantized_angle(ca, cb, alpha));
    }

    let morphed = AnchoredTorsionFrame {
        anchors,
        torsions,
        chi_offsets: frame_a.chi_offsets.clone(),
        chi_slab,
        bond_residuals: vec![QuantizedBondAngleResiduals::ZERO; n],
    };
    Ok((morphed, atoms))
}
