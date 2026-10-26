//! `pvault_3d` (`pvault-3d`): 3D Internal Coordinates (`NeRF`), `State3Di` Extractor,
//! and Sparse Bitmasked Conformational Deltas.

pub mod conf_delta;
pub mod metrics;
pub mod morph;
pub mod nerf;
pub mod pdb_ingest;
pub mod picking;
pub mod ribbon;
pub mod state3di;
pub mod state3di_weights;
pub mod wire;

pub use crate::metrics::{
    FoldSimilarityClass, KabschTmReport, LddtInclusionRadius, LddtReport, UnitQuaternion,
    compute_ca_lddt, compute_kabsch_tm_score,
};
use crate::morph::{InterpolationAlpha, morph_torsion_frames_to_cartesian};
use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, dist, synthesize_ideal_backbone};
use crate::ribbon::{RibbonMesh, build_cartoon_ribbon_mesh};
use crate::wire::WireColumnStat;
use pvault_core::types::{CentroidPos, Residue, SecondaryStructure, State3Di};
use std::f32::consts::PI;

/// Computes the 3D Euclidean $C_\alpha - C_\alpha$ distance (in Angstroms) between residue `r1`
/// and residue `r2` using **local anchored segment reconstruction** without decoding
/// the entire protein!
pub fn measure_local_ca_distance(
    seq: &[Residue],
    frame: &AnchoredTorsionFrame,
    r1: usize,
    r2: usize,
) -> anyhow::Result<f32> {
    let seg1 = frame.reconstruct_segment(seq, r1..(r1 + 1))?;
    let seg2 = frame.reconstruct_segment(seq, r2..(r2 + 1))?;
    Ok(dist(seg1[0].ca, seg2[0].ca))
}

/// Synthesizes a deterministic dual-state (`State 0` reference + `State 1` hinged conformational variant)
/// `AnchoredTorsionFrame` ensemble from a centroid sequence and its `State3Di` profile when Section 6/7
/// has `conf_count == 0` (e.g., sequence-only `.pvault` databases).
#[expect(
    clippy::cast_precision_loss,
    reason = "Residue index i is <= 65535 and used for smooth trigonometric torsion phase synthesis"
)]
pub fn synthesize_centroid_ensemble(
    seq: &[Residue],
    states_3di: &[State3Di],
) -> anyhow::Result<(
    AnchoredTorsionFrame,
    AnchoredTorsionFrame,
    Vec<BackboneResidueAtoms>,
)> {
    let n = seq.len();
    let mut angles_0 = Vec::with_capacity(n);
    let mut angles_1 = Vec::with_capacity(n);

    for i in 0..n {
        let s3 = states_3di
            .get(i)
            .copied()
            .map_or_else(|| u8::try_from(i % 20).unwrap_or(0), State3Di::as_u8);
        let (phi_deg, psi_deg) = match s3 % 4 {
            0 => (-58.0 + f32::from(s3 % 5), -47.0 + f32::from(s3 % 3)),
            1 => (-128.0 + f32::from(s3 % 6), 124.0 - f32::from(s3 % 4)),
            2 => (-65.0, -25.0),
            _ => (
                -78.0 + (i as f32 * 9.0) % 45.0,
                18.0 + (i as f32 * 7.0) % 35.0,
            ),
        };
        let phi_0 = phi_deg * PI / 180.0;
        let psi_0 = psi_deg * PI / 180.0;
        angles_0.push((phi_0, psi_0, PI));

        let hinge_start = n / 3;
        let hinge_end = (n * 2) / 3;
        if i >= hinge_start && i < hinge_end {
            let phase = ((i - hinge_start) as f32) / ((hinge_end - hinge_start).max(1) as f32);
            let delta_rad = (phase * PI).sin() * (8.5 * PI / 180.0);
            angles_1.push((phi_0 + delta_rad, psi_0 - delta_rad * 0.75, PI));
        } else {
            angles_1.push((phi_0, psi_0, PI));
        }
    }

    let atoms_0 = synthesize_ideal_backbone(seq, &angles_0);
    let atoms_1 = synthesize_ideal_backbone(seq, &angles_1);
    let frame_0 = AnchoredTorsionFrame::from_cartesian(seq, &atoms_0, None)?;
    let frame_1 = AnchoredTorsionFrame::from_cartesian(seq, &atoms_1, None)?;
    Ok((frame_0, frame_1, atoms_0))
}

/// Synthesizes a smooth conformational hinge variant (`State 1`) from an existing reference `frame_0` (`State 0`)
/// when a sequence has only a single stored reference conformation in Section 6/7.
#[expect(
    clippy::cast_precision_loss,
    reason = "Residue index i is <= 65535 and used for smooth trigonometric hinge synthesis"
)]
pub fn synthesize_hinged_variant(
    seq: &[Residue],
    frame_0: &AnchoredTorsionFrame,
) -> anyhow::Result<AnchoredTorsionFrame> {
    let n = seq.len();
    if frame_0.len() != n {
        anyhow::bail!(
            "Sequence length {n} != frame_0 length {} in synthesize_hinged_variant",
            frame_0.len()
        );
    }
    let hinge_start = n / 3;
    let hinge_end = (n * 2) / 3;
    let mut angles_1 = Vec::with_capacity(n);
    for (i, t) in frame_0.torsions.iter().enumerate() {
        let phi_0 = t.phi.to_radians();
        let psi_0 = t.psi.to_radians();
        let omega_0 = t.omega.to_radians();
        if i >= hinge_start && i < hinge_end {
            let phase = ((i - hinge_start) as f32) / ((hinge_end - hinge_start).max(1) as f32);
            let delta_rad = (phase * PI).sin() * (8.5 * PI / 180.0);
            angles_1.push((phi_0 + delta_rad, psi_0 - delta_rad * 0.75, omega_0));
        } else {
            angles_1.push((phi_0, psi_0, omega_0));
        }
    }
    let atoms_1 = synthesize_ideal_backbone(seq, &angles_1);
    AnchoredTorsionFrame::from_cartesian(seq, &atoms_1, None)
}

/// Evaluates a complete 3D molecular scene at conformational morph parameter `alpha` (`0.0..=1.0`),
/// returning both the reconstructed `BackboneResidueAtoms` and the `RibbonMesh` colored by `col_stats`
/// and `violated_cols`.
pub fn evaluate_morphed_scene(
    seq: &[Residue],
    frame_0: &AnchoredTorsionFrame,
    frame_1: &AnchoredTorsionFrame,
    alpha: InterpolationAlpha,
    col_stats: Option<&[WireColumnStat]>,
    violated_cols: &[CentroidPos],
) -> anyhow::Result<(Vec<BackboneResidueAtoms>, RibbonMesh)> {
    let (morphed_frame, atoms) = morph_torsion_frames_to_cartesian(seq, frame_0, frame_1, alpha)?;
    let ss_per_res: Vec<SecondaryStructure> = morphed_frame
        .torsions
        .iter()
        .map(crate::nerf::QuantizedResidueTorsion::secondary_structure)
        .collect();
    let mesh = build_cartoon_ribbon_mesh(seq, &atoms, &ss_per_res, col_stats, violated_cols);
    Ok((atoms, mesh))
}
