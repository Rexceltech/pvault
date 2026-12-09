//! `pvault_3d` (`pvault-3d`): 3D Internal Coordinates (`NeRF`), All-Atom Heavy Sidechains,
//! SIMD Gaussian Surface Meshing, `State3Di` Extractor, and Sparse Conformational Deltas.

pub mod conf_delta;
pub mod constellation;
pub mod domak;
pub mod dssp;
pub mod export;
pub mod hse;
pub mod indel_3d;
pub mod math;
pub mod membrane_slab;
pub mod metrics;
pub mod morph;
pub mod mpnn;
pub mod nerf;
pub mod pdb_ingest;
pub mod pdb_residues;
pub mod picking;
pub mod projection;
#[cfg(test)]
mod proptest_se3;
pub mod ribbon;
#[cfg(feature = "schema")]
mod schema_impls;
pub mod sidechain;
pub mod state3di;
pub mod state3di_weights;
pub mod surface;

pub use crate::constellation::{
    ChiralTetradConstraint, ConstellationChirality, ConstellationConstraintMatchDto,
    ConstellationEvalFrame, ConstellationNodeSpec, ConstellationRankMode, ConstellationSpec,
    DEFAULT_CHIRAL_MIN_ABS_SIN_ELEVATION, DistanceConstraintSpec, MAX_3D_CONSTELLATION_CANDIDATES,
    MAX_CONSTELLATION_CONSTRAINTS, MAX_CONSTELLATION_DIST_ANGSTROM, MAX_CONSTELLATION_NODES,
    MAX_RANKED_CONSTELLATION_TOP_K, ResidueAtomAnchor,
};

pub use crate::domak::{
    Domak3dInput, DomakDsspProvider, DomakTemplateCompleteness, segment_domains_domak_3d,
};
pub use crate::dssp::{
    DsspAssignment, compute_dssp_secondary_structure, compute_dssp_secondary_structure_with_gaps,
};
pub use crate::hse::{
    ALKALINE_EARTH_MIN_CA_NEIGHBORS_10A, APO_METAL_CROSS_KNUCKLE_MAX_CB_SQ,
    APO_METAL_MONONUCLEAR3_MAX_CB_SQ, APO_METAL_TETRAD_MAX_CB_VARIANCE,
    APO_METAL_TETRAD_MAX_PAIRWISE_CB_SQ, ApoMetalSpanCandidates, ApoMetalSpanSelection,
    BrokenDisulfideCause, BrokenNativeDisulfidePartner, ClusterOrganicSupport, CompactShellFlags,
    CysAuditListLimit, CysRedoxState, DISULFIDE_SG_CONVERGENT_FALLBACK_MAX_A,
    DisulfideCandidateGeom, DisulfideCysPairDto, DisulfideEvidenceKind, DsspResidueContext,
    EXTREME_SAP_8A_WARNING_THRESHOLD, ExposedFreeCysDto, GlobularFoldAuthority,
    HoloCofactorMetalMaskInput, HoloCofactorMetalMasks, HotspotQuadrant, HotspotQuadrantCounts,
    HotspotResidueDto, HseCoordinateMode, HseSapInput, InterchainDisulfideChainInput,
    MAX_METAL_KNUCKLE_ANCHOR_SPAN_AA, MAX_PREDICTED_PLDDT_DIP_CLOSE_AA,
    MAX_PREDICTED_PLDDT_FLICKER_BRIDGE_AA, MAX_REPORTED_CYS_AUDIT_ENTRIES, MAX_REPORTED_HOTSPOTS,
    MAX_REPORTED_PROSS_MUTATIONS, MAX_REPORTED_SERP_PATCHES, MIN_FOLDED_CORE_AA, MetalClass,
    MetalCoordinationVerdict, MetalLigandClass, MetalShellGeometrySummary, PerResidue3dQuality,
    ProssBackboneFilter, ProssColloidalChargeSignPolicy, ProssGateRejectionCounts,
    ProssMpnnGuidance, ProssRescueMutationDto, ProssRescueOptions, ProssRescueOutcome,
    ProssRescueSource, ResidueEvolutionaryPrior, ResidueSpatialHotspot, SAP_8A_PATCH_THRESHOLD,
    SERP_TREVINO_GUARD_MEAN_SAP_THRESHOLD, SURFACE_LIABILITY_HSE_UP_MAX, SapGlobularStatus,
    SerpPatchDto, SiteFusionTrackInput, SpatialConservationSummaryDto, SpatialConservationTier,
    SurfacePatchScore, SurfaceSapProfile, WorkbenchHotspotItemDto, WorkbenchSpatialProfileInput,
    WorkbenchSpatialProfileReport, any_atom_is_covalent_sg_disulfide,
    build_camelid_vhh_fr2_protected_mask, build_holo_cofactor_metal_masks,
    build_site_fusion_reliability_track, classify_3d_globular_fold_authority,
    compute_circular_variance, compute_conserved_surface_patch_scores,
    compute_experimental_bfactor_z_scores, compute_hse_and_circular_variance,
    compute_hse_up_counts, compute_hse_up_down_counts, compute_long_range_ca_contact_mask,
    compute_outward_sidechain_unit_vector, compute_spatial_conservation_and_hse,
    compute_spatial_conservation_hse_and_sap, compute_spatial_conservation_hse_sap_in,
    compute_spatial_conservation_hse_sap_with_input, compute_surface_sap_profile,
    compute_workbench_spatial_profile, conservation_dms_proxy,
    count_convergent_backbone_carbonyl_donors, detect_3d_metal_and_disulfide_anchor_spans,
    detect_3d_metal_and_disulfide_anchor_spans_masked,
    detect_3d_metal_and_disulfide_anchor_spans_with_gaps, detect_serp_crystallization_patches,
    detect_serp_crystallization_patches_scored, detect_serp_crystallization_patches_with_gaps,
    evaluate_holo_metal_coordination, evaluate_subset_fold_authority,
    find_3d_third_metal_ligand_near_hx3h, find_3d_third_metal_ligand_near_hx3h_masked,
    find_3d_third_metal_ligand_near_hx3h_with_gaps, has_3d_third_metal_ligand_near_hx3h,
    is_alpha_helical_i_i4_segment, is_alpha_helical_i_i4_segment_with_gaps,
    is_helical_or_sheet_core, is_helical_or_sheet_core_with_gaps,
    is_helical_or_sheet_core_with_residues_and_gaps, is_positive_phi_glycine,
    is_residue_in_alpha_helix_3d, is_residue_in_alpha_helix_3d_with_gaps,
    is_trevino_forbidden_mutation, mark_conserved_surface_patch_protected_priors,
    mark_interchain_3d_disulfide_pair, mark_interchain_3d_interface_pair, max_pairwise_cb_dist_sq,
    min_cross_knuckle_cb_dist_sq, overlay_conserved_surface_patch_onto_reliability,
    parse_serp_substitution_token, partition_cofactor_contact_clusters,
    partition_metal_positions_into_knuckle_spans, propose_pross_surface_rescue,
    propose_pross_surface_rescue_ranked, propose_pross_surface_rescue_ranked_with_filter,
    propose_pross_surface_rescue_ranked_with_options, propose_pross_surface_rescue_with_filter,
    select_apo_metal_span_3d_atoms, smooth_predicted_plddt_modeled_mask, truncate_cys_audit_lists,
    valid_apo_metal_tetrad_cb_variance,
};
pub use crate::indel_3d::{
    BaseIndel3dAtomGeom, Indel3dProfileInput, build_base_indel_3d_geom, build_indel_3d_atom_sites,
    compute_mpnn_site_info_unit, finalize_indel_3d_atom_sites,
};
pub use crate::membrane_slab::{
    MEMBRANE_SLAB_INTERFACE_PAD_A, MembraneSlabClass, MembraneSlabInput, MembraneSlabResult,
    MembraneSlabSpan, detect_membrane_slab,
};
pub use crate::metrics::{
    FoldSimilarityClass, KabschTmReport, LddtInclusionRadius, LddtReport, UnitQuaternion,
    compute_ca_lddt, compute_kabsch_tm_score,
};
pub use crate::morph::MorphSeamPolicy;
use crate::morph::{InterpolationAlpha, morph_torsion_frames_to_cartesian};
pub use crate::mpnn::{
    AlignedWeightsBuf, MAX_MPNN_RESIDUES, MEMBRANE_INTERFACE_FLANK_RESIDUES, MEMBRANE_NUM_CLASSES,
    MPNN_ALPHABET, MPNN_CANONICAL_AA_COUNT, MPNN_VOCAB_SIZE, MembraneNodeWeights,
    MembraneResidueLabel, MpnnBackboneInput, MpnnCausalOutput, MpnnConfig, MpnnDtype,
    MpnnEncodedBackbone, MpnnFormatError, MpnnInputError, MpnnModelKind, MpnnScratch,
    MpnnSequenceInput, MpnnTiedDdgOutput, MpnnToken, MpnnUnconditionalOutput,
    MpnnWeightedCheckpoint, MpnnWeightsProof, MpnnWeightsView, PVMPNN_ALIGN, PVMPNN_HEADER_BYTES,
    PVMPNN_MAGIC, PVMPNN_VERSION, PreparedBackboneFeatures, RawMpnnHeader,
    build_atom_membrane_labels, build_atom_membrane_labels_from_slab, combine_tied_ddg_outputs,
    encode_backbone, encode_backbone_from_prepared, encode_backbone_with_scratch, forward_causal,
    forward_causal_from_encoded, prepare_backbone_features, score_sequence_causal_multi_order,
    score_sequence_causal_multi_order_from_encoded, score_single_mutants_tied_ddg,
    score_single_mutants_tied_ddg_ensemble, score_single_mutants_tied_ddg_from_encoded,
    score_single_mutants_tied_ddg_from_prepared, score_single_mutants_tied_ddg_weighted_ensemble,
    unconditional_probs, unconditional_probs_from_encoded, validate_mpnn_bytes,
};
use crate::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, dist};
pub use crate::nerf::{ChiModelState, PolymerGapRun};
pub use crate::pdb_ingest::assembly::{
    ParsedChainAssembly1Info, Se3Transform, compute_ca_bounding_sphere, fit_rigid_se3_kabsch,
};
pub use crate::projection::{
    SceneAtomMsaMap, SceneDomainBrick, SceneMsaProjectionSpec, project_3d_scene_to_msa,
};
use crate::ribbon::{RibbonMesh, build_cartoon_ribbon_mesh};
pub use crate::state3di::{extract_3di_descriptors_with_gaps, extract_3di_sequence_with_gaps};
pub use pvault_core::types::apply_se3_transform_coords;
use pvault_core::types::{ModelAtomIdx0, Residue, SecondaryStructure};
use pvault_core::wire::WireColumnStat;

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
pub fn synthesize_hinged_variant(
    seq: &[Residue],
    frame_0: &AnchoredTorsionFrame,
) -> anyhow::Result<AnchoredTorsionFrame> {
    frame_0.synthesize_hinged_variant(seq)
}

/// Evaluates a complete 3D molecular scene at conformational morph parameter `alpha` (`0.0..=1.0`),
/// returning both the reconstructed `BackboneResidueAtoms` and the `RibbonMesh` colored by `col_stats`
/// and `violated_atoms`.
pub fn evaluate_morphed_scene(
    seq: &[Residue],
    frame_0: &AnchoredTorsionFrame,
    frame_1: &AnchoredTorsionFrame,
    alpha: InterpolationAlpha,
    col_stats: Option<&[WireColumnStat]>,
    violated_atoms: &[ModelAtomIdx0],
) -> anyhow::Result<(Vec<BackboneResidueAtoms>, RibbonMesh)> {
    let (morphed_frame, atoms) = morph_torsion_frames_to_cartesian(seq, frame_0, frame_1, alpha)?;
    let ss_per_res: Vec<SecondaryStructure> = morphed_frame
        .torsions
        .iter()
        .map(crate::nerf::QuantizedResidueTorsion::secondary_structure)
        .collect();
    let mesh = build_cartoon_ribbon_mesh(seq, &atoms, &ss_per_res, col_stats, violated_atoms);
    Ok((atoms, mesh))
}
