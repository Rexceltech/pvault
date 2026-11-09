//! `pvault_3d` (`pvault-3d`): 3D Internal Coordinates (`NeRF`), `State3Di` Extractor,
//! and Sparse Bitmasked Conformational Deltas.

pub mod conf_delta;
pub mod constellation;
pub mod export;
pub mod hse;
pub mod metrics;
pub mod morph;
pub mod nerf;
pub mod pdb_ingest;
pub mod picking;
pub mod ribbon;
pub mod state3di;
pub mod state3di_weights;
pub mod wire;

pub use crate::constellation::{
    ConstellationConstraintMatchDto, ConstellationNodeSpec, ConstellationSpec,
    DistanceConstraintSpec, MAX_3D_CONSTELLATION_CANDIDATES, MAX_CONSTELLATION_CONSTRAINTS,
    MAX_CONSTELLATION_DIST_ANGSTROM, MAX_CONSTELLATION_NODES, ResidueAtomAnchor,
};

pub use crate::hse::{
    CysRedoxState, DisulfideCysPairDto, ELECTROSTATIC_PATCH_PHI_THRESHOLD, ElectrostaticPatchDto,
    ElectrostaticPatchPolarity, ExposedFreeCysDto, HotspotQuadrant, HotspotQuadrantCounts,
    HotspotResidueDto, HseSapInput, MAX_REPORTED_CYS_AUDIT_ENTRIES, MAX_REPORTED_HOTSPOTS,
    MAX_REPORTED_PROSS_MUTATIONS, MAX_REPORTED_SERP_PATCHES, ProssRescueMutationDto,
    ResidueEvolutionaryPrior, ResidueSpatialHotspot, SAP_8A_PATCH_THRESHOLD,
    SURFACE_LIABILITY_HSE_UP_MAX, SerpPatchDto, SpatialConservationSummaryDto,
    SpatialConservationTier, SurfaceAggregationPatchDto, compute_outward_sidechain_unit_vector,
    compute_spatial_conservation_and_hse, compute_spatial_conservation_hse_and_sap,
    compute_spatial_conservation_hse_sap_with_input, detect_serp_crystallization_patches,
    mark_interchain_3d_interface_pair, propose_pross_surface_rescue,
};
pub use crate::metrics::{
    FoldSimilarityClass, KabschTmReport, LddtInclusionRadius, LddtReport, UnitQuaternion,
    compute_ca_lddt, compute_kabsch_tm_score,
};
use crate::morph::{InterpolationAlpha, morph_torsion_frames_to_cartesian};
use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, dist, synthesize_ideal_backbone};
use crate::ribbon::{RibbonMesh, build_cartoon_ribbon_mesh};
use crate::wire::WireColumnStat;
use pvault_core::types::{CentroidPos, Residue, SecondaryStructure};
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
