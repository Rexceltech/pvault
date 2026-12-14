//! 3D Spatial Conservation Pooling ($\bar{H}_{8\text{\AA}}$ & Global Moran's $I_{8\text{\AA}}$),
//! Half-Sphere Exposure (`HSE-up` / `HSE-down`) × Clade Entropy 4-Quadrant Hotspot Discovery (`RM-44`),
//! `SAP-8Å` backbone `HSE-up` hydrophobic-exposure proxy (inspired by Chennamsetty et al., 2009),
//! 3D Cysteine Disulfide vs. Exposed Free-Thiol (`-SH`) & Metal Coordination Audit
//! (`INV-CYS-DISULFIDE-EXPOSED-3D-1`, `INV-WAVE3-METAL-COORD-3D-1`), and `PROSS` / `SERp` Surface
//! Rescue (`E16`, `E18`).
//!
//! Operates in a single fused upper-triangle $0 \le i < j < L$ distance pass over `BackboneResidueAtoms`
//! without `sqrt()` calls in the inner neighbor loop (`INV-CONTACT-ENTROPY-WELL-DEFINED`,
//! `INV-MORANS-I-FINITE-SYMMETRIC`, `INV-HSE-HEMISPHERE-ORTHONORMAL`).

mod apo_metal;
mod cmm;
mod contacts;
mod coord_mode;
mod cys_matching_and_sasa;
mod cys_metal;
mod cys_metal_solver;
mod disulfide_geom;
mod dto;
mod excised_disulfide;
mod exposure;
mod first_shell_verify;
mod fold_authority;
mod holo_metal;
mod holo_metal_sg;
mod interchain_disulfide;
mod quality;
mod rescue;
mod rescue_serp;
mod sap_electrostatics;
#[cfg(test)]
mod tests;
mod thiolate_cluster;
mod workbench_profile;

pub use self::cmm::{
    ALKALINE_EARTH_MIN_CA_NEIGHBORS_10A, ClusterOrganicSupport, CompactShellFlags, MetalClass,
    MetalCoordinationVerdict, MetalShellGeometrySummary,
    collect_convergent_backbone_carbonyl_donors, count_convergent_backbone_carbonyl_donors,
    evaluate_holo_metal_coordination,
};
pub use self::contacts::{
    CIRCULAR_VARIANCE_CUTOFF_A, CONSERVED_PATCH_CUTOFF_A, CONSERVED_SURFACE_PATCH_MIN_NEIGHBORS,
    CONSERVED_SURFACE_PATCH_PROTECTION_THRESHOLD, CONSERVED_SURFACE_PATCH_RESCUE_MIN_NEFF,
    OLIGOMER_INTERFACE_CONTACT_CUTOFF_A, SiteFusionTrackInput, SurfacePatchScore,
    build_site_fusion_reliability_track, compute_circular_variance,
    compute_conserved_surface_patch_scores, compute_hse_and_circular_variance,
    compute_hse_up_counts, compute_hse_up_down_counts,
    compute_interchain_interface_min_dist_tenths, compute_long_range_ca_contact_mask,
    mark_conserved_surface_patch_protected_priors, mark_interchain_interface_contacts,
    overlay_conserved_surface_patch_onto_reliability,
    overlay_oligomeric_interface_onto_reliability,
};
pub use self::coord_mode::HseCoordinateMode;
pub use self::cys_matching_and_sasa::{
    CYS_EXPOSED_BACKBONE_CB_CONTACTS_55A_MAX, CYS_EXPOSED_SG_SASA_MIN_A2, DISULFIDE_CB_IDEAL_A,
    DISULFIDE_FALLBACK_MIN_CA_A, DISULFIDE_FALLBACK_MIN_CB_A,
    DISULFIDE_SG_CONVERGENT_FALLBACK_MIN_A, DISULFIDE_SG_IDEAL_A,
};
pub use self::cys_metal::{
    APO_METAL_CROSS_KNUCKLE_MAX_CB_SQ, APO_METAL_MONONUCLEAR3_MAX_CB_SQ,
    APO_METAL_TETRAD_MAX_CB_VARIANCE, APO_METAL_TETRAD_MAX_PAIRWISE_CB_SQ, ApoMetalSpanCandidates,
    ApoMetalSpanSelection, DISULFIDE_SG_CONVERGENT_FALLBACK_MAX_A, DisulfideCandidateGeom,
    DisulfideEvidenceKind, any_atom_is_covalent_sg_disulfide,
    detect_3d_metal_and_disulfide_anchor_spans, detect_3d_metal_and_disulfide_anchor_spans_masked,
    detect_3d_metal_and_disulfide_anchor_spans_with_gaps,
    detect_3d_metal_and_disulfide_anchor_spans_with_input, detect_covalent_sg_disulfide_cys_mask,
    max_pairwise_cb_dist_sq, min_cross_knuckle_cb_dist_sq, select_apo_metal_span_3d_atoms,
    valid_apo_metal_tetrad_cb_variance,
};
pub use self::disulfide_geom::{
    CRYOEM_DISULFIDE_TWILIGHT_MIN_RES_A, CryoEmTwilightPolicy, CysPairGeometryVerdict,
    CysPairSeparation, DISULFIDE_CB_CRYOEM_TWILIGHT_MAX_A, DISULFIDE_CB_SG_SG_MAX_COS,
    DISULFIDE_CB_SG_SG_MIN_COS, DISULFIDE_CHI3_MAX_ABS_COS, DISULFIDE_SG_CRYOEM_TWILIGHT_MAX_A,
    DisulfidePairRankKey, evaluate_cys_pair_geometry,
};
pub use self::dto::{
    ApoMetalTrilaterationMode, CysAuditListLimit, CysRedoxState, DISULFIDE_CA_CUTOFF_A,
    DISULFIDE_CB_CUTOFF_A, DISULFIDE_CB_NERF_MAX_A, DISULFIDE_CB_SHORT_SEP_MAX_A,
    DISULFIDE_SG_CA_MAX_A, DISULFIDE_SG_CB_MAX_A, DISULFIDE_SG_MAX_A, DISULFIDE_SG_MIN_A,
    DisulfideCysPairDto, ExposedFreeCysDto, HOTSPOT_ENTROPY_THRESHOLD_BITS,
    HOTSPOT_HSE_UP_THRESHOLD, HotspotQuadrant, HotspotQuadrantCounts, HotspotResidueDto,
    HseSapInput, MAX_REPORTED_CYS_AUDIT_ENTRIES, MAX_REPORTED_HOTSPOTS,
    MAX_REPORTED_PROSS_MUTATIONS, MAX_REPORTED_SERP_PATCHES, MSA_METAL_CONSERVATION_MIN_COL_MEFF,
    MSA_METAL_CONSERVATION_MIN_COL_OCC, MSA_METAL_CONSERVATION_MIN_FREQ,
    MSA_METAL_CONSERVATION_MIN_NEFF, MsaMetalLigandConservation, PerResidue3dQuality,
    ProssRescueMutationDto, ProssRescueSource, ResidueEvolutionaryPrior, ResidueSpatialHotspot,
    SAP_8A_PATCH_THRESHOLD, SURFACE_LIABILITY_HSE_UP_MAX, SerpPatchDto,
    SpatialConservationSummaryDto, SpatialConservationTier, compute_experimental_bfactor_z_scores,
    truncate_cys_audit_lists,
};
pub use self::excised_disulfide::{
    BrokenDisulfideCause, BrokenNativeDisulfidePartner, ExcisedDisulfidePartnerInput,
    find_excised_native_disulfide_partners, solve_native_template_disulfide_pairs,
};
pub use self::exposure::{
    DsspResidueContext, compute_outward_sidechain_unit_vector,
    compute_spatial_conservation_and_hse, compute_spatial_conservation_hse_and_sap,
    compute_spatial_conservation_hse_sap_in, compute_spatial_conservation_hse_sap_with_input,
    find_3d_third_metal_ligand_near_hx3h, find_3d_third_metal_ligand_near_hx3h_masked,
    find_3d_third_metal_ligand_near_hx3h_with_gaps, has_3d_third_metal_ligand_near_hx3h,
    is_alpha_helical_i_i4_segment, is_alpha_helical_i_i4_segment_with_gaps,
    is_helical_or_sheet_core, is_helical_or_sheet_core_with_gaps,
    is_helical_or_sheet_core_with_residues_and_gaps, is_residue_in_alpha_helix_3d,
    is_residue_in_alpha_helix_3d_with_gaps,
};
pub use self::first_shell_verify::{
    METAL_FIRST_SHELL_CARBOXYLATE_MAX_A, verify_soft_ch_first_shell_excludes_carboxylates,
};
pub use self::fold_authority::{
    GlobularFoldAuthority, MIN_FOLDED_CORE_AA, classify_3d_globular_fold_authority,
    evaluate_subset_fold_authority,
};
pub use self::holo_metal::{
    HoloCofactorMetalMaskInput, HoloCofactorMetalMasks, MAX_METAL_KNUCKLE_ANCHOR_SPAN_AA,
    MetalLigandClass, build_holo_cofactor_metal_masks, partition_cofactor_contact_clusters,
    partition_metal_positions_into_knuckle_spans,
};
pub use self::holo_metal_sg::prune_holo_metal_component_by_sg_geometry;
pub use self::interchain_disulfide::{
    InterchainDisulfideChainInput, mark_interchain_3d_disulfide_pair,
};
pub use self::quality::{
    MAX_PREDICTED_PLDDT_DIP_CLOSE_AA, MAX_PREDICTED_PLDDT_FLICKER_BRIDGE_AA,
    smooth_predicted_plddt_modeled_mask,
};
pub use self::rescue::{
    PROSS_VEP_MODE_A_MIN_DDG_NATS, PROSS_VEP_MODE_B_MIN_DDG_NATS,
    PROSS_VEP_MODE_B_PARTIAL_MSA_MAX_ENTROPY_BITS, PROSS_VEP_MODE_B_PARTIAL_MSA_MIN_NEFF,
    PROSS_VEP_MODE_B_PARTIAL_MSA_MIN_OCC, ProssBackboneFilter, ProssColloidalChargeSignPolicy,
    ProssGateRejectionCounts, ProssRescueOptions, ProssRescueOutcome, ProssVepGuidance,
    is_positive_phi_glycine, propose_pross_surface_rescue, propose_pross_surface_rescue_ranked,
    propose_pross_surface_rescue_ranked_with_filter,
    propose_pross_surface_rescue_ranked_with_options, propose_pross_surface_rescue_with_filter,
};
pub use self::rescue_serp::{
    SERP_MAX_EXP_BFACTOR_Z, SERP_MAX_EXP_HALF_BFACTOR, SERP_MIN_PLDDT,
    SERP_TREVINO_GUARD_MEAN_SAP_THRESHOLD, build_camelid_vhh_fr2_protected_mask,
    detect_serp_crystallization_patches, detect_serp_crystallization_patches_scored,
    detect_serp_crystallization_patches_with_gaps, is_trevino_forbidden_mutation,
    parse_serp_substitution_token,
};
pub use self::sap_electrostatics::{
    EXTREME_SAP_8A_WARNING_THRESHOLD, SapGlobularStatus, SurfaceSapProfile,
    compute_surface_sap_profile, mark_interchain_3d_interface_pair,
};
pub use self::workbench_profile::{
    WorkbenchHotspotItemDto, WorkbenchSpatialProfileInput, WorkbenchSpatialProfileReport,
    compute_workbench_spatial_profile, conservation_dms_proxy,
};

#[inline]
pub(super) fn is_mask_set(mask: Option<&[bool]>, idx: usize) -> bool {
    mask.and_then(|m| m.get(idx).copied()).unwrap_or(false)
}

#[inline]
pub(super) fn saturating_1based_u16(idx_0based: usize) -> u16 {
    u16::try_from(idx_0based.saturating_add(1)).unwrap_or(u16::MAX)
}
