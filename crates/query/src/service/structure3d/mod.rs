//! 3D Structural Resolution & Local `NeRF` Geometry Evaluation (`pvault_query::service::structure3d`).

mod constellation;
mod geometry_export;
mod resolve;
mod search_3di;

#[cfg(test)]
mod tests;

pub(super) use super::p3d_join_builder::P3dSortedProbeSweepConfig;
pub use pvault_storage::p3d::{
    evaluate_3d_geometry_report, evaluate_3d_geometry_report_with_entropy,
};
pub(crate) use resolve::filter_biological_cofactors;
pub use resolve::{
    AfdbDisorderRankKey, AssemblyPartnerFilter, AssemblyPartnerSpeciesClass,
    BidirectionalCompleteTier, BioHoloPriority, DISULFIDE_TWILIGHT_RESOLUTION_MAX_HUNDREDTHS,
    DisulfideResolutionTier, ExactWtTier, FoldedCoreCompleteTier, MonomerAssemblyPreference,
    MonomerAuthorityTier, PARTNER_INTERFACE_CROP_CUTOFF_A, PreSpeciesAuthorityTier,
    Pv3dAsm2OligomerContext, StructuralAccuracyTier, TargetCompletenessTier, TemplateCoverageTier,
    TemplateIdentityTier, TemplatePostIdentityTieKey, TemplateRankKey, TemplateRankingPolicy,
    are_same_species_tax_ids, chain_has_cross_species_assembly1_partner_in_view,
    classify_assembly1_partner_species_in_view,
    compute_pv3dasm2_oligomer_interface_mask_with_filter, optimistic_target_cov_pct,
    order_service_refs_for_accession, order_services_for_accession,
    resolve_pv3dasm2_oligomer_context, resolve_pv3dasm2_oligomer_context_with_filter,
};
#[cfg(test)]
pub use resolve::{
    chain_has_cross_species_assembly1_partner, compute_pv3dasm2_oligomer_interface_mask,
};
pub use search_3di::{Structural3DiQueryServices, execute_3di_search_with_services};
