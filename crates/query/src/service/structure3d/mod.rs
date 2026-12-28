//! 3D Structural Resolution & Local `NeRF` Geometry Evaluation (`pvault_query::service::structure3d`).

mod constellation;
mod geometry_export;
mod interchain;
mod resolve;
mod search_3di;
pub mod staged;

#[cfg(test)]
mod tests;

pub(super) use super::p3d_join_builder::P3dSortedProbeSweepConfig;
pub use geometry_export::{
    measure_p3d_chain_geometry_with_options, measure_staged_chain_geometry,
    measure_staged_chain_geometry_with_partner,
};
pub use pvault_storage::p3d::{
    evaluate_3d_geometry_report, evaluate_3d_geometry_report_with_entropy,
};
pub use resolve::filter_biological_cofactors;
pub use resolve::{
    AfdbDisorderRankKey, AssemblyPartnerFilter, AssemblyPartnerSpeciesClass,
    BidirectionalCompleteTier, BioHoloPriority, DISULFIDE_TWILIGHT_RESOLUTION_MAX_HUNDREDTHS,
    DisulfideResolutionTier, ExactWtTier, FoldedCoreCompleteTier, MonomerAssemblyPreference,
    MonomerAuthorityTier, PARTNER_INTERFACE_CROP_CUTOFF_A, PreSpeciesAuthorityTier,
    Pv3dAsm2OligomerContext, SameFramePartnerChain, SameFrameSelfChain, StructuralAccuracyTier,
    TargetCompletenessTier, TemplateCoverageTier, TemplateIdentityTier, TemplatePostIdentityTieKey,
    TemplateRankKey, TemplateRankingPolicy, are_same_species_tax_ids,
    build_same_frame_oligomer_context, chain_has_cross_species_assembly1_partner_in_view,
    classify_assembly1_partner_species_in_view,
    compute_pv3dasm2_oligomer_interface_mask_with_filter, hash_oligomer_context_128,
    optimistic_target_cov_pct, order_service_refs_for_accession, order_services_for_accession,
    resolve_pv3dasm2_oligomer_context, resolve_pv3dasm2_oligomer_context_with_filter,
};
#[cfg(test)]
pub use resolve::{
    chain_has_cross_species_assembly1_partner, compute_pv3dasm2_oligomer_interface_mask,
};
pub use search_3di::{
    Resolved3DiQueryAnchor, Structural3DiEffectiveMode, Structural3DiQueryOptions,
    Structural3DiQueryServices, Structural3DiSearchOutcome,
    execute_3di_search_outcome_with_services_and_options, execute_3di_search_with_services,
    execute_3di_search_with_services_and_options,
};
pub use staged::{
    LAZY_CACHE_BYTES_PER_RESIDUE, LoadedLocalStructure, STAGED_SEQUENCE_PREVIEW_LEN,
    StagedChainEntry, StagedStructureBundle, StagedStructureRef, StagedStructureResolver,
    is_vault_domain_slice_token, looks_like_local_structure_path,
    looks_like_staged_structure_handle, merge_chain_selectors, parse_staged_structure_ref,
    read_local_structure_file_bounded,
};
